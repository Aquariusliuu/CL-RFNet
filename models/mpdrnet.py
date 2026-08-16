import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
# from fvcore.nn import FlopCountAnalysis, parameter_count_table
from models.utils import guess_best_alpha_torch,soft_BBS_loss_torch,get_geometric_structure
from models.warp import Warper2d
from models.Restormer import Restormer
import torchvision
from models.Geotransformer import TransformerModule
from models.RRB import RRAB
# from utils import pairwise_distance_batch, guess_best_alpha_torch,soft_BBS_loss_torch,SVDHead,get_geometric_structure
# from warp import Warper2d
# from transformer.transformer import LocalFeatureTransformer
# from Restormer import Restormer
# import torchvision
# from Geotransformer import TransformerModule
# from RRB import RRAB,RRAB2
# from utils import pairwise_distance_batch, guess_best_alpha_torch,soft_BBS_loss_torch,SVDHead,get_geometric_structure
# from warp import Warper2d
# from transformer.transformer import LocalFeatureTransformer
# from Restormer import Restormer
# import torchvision
# from Geotransformer import TransformerModule
# from RRB import RRAB,RRAB2
# from mpmath.identification import transforms as trans
shape = [256, 256]
# shape = [256, 320]
# shape = [240, 320]


def reg(flow, feature):
    feature = Warper2d()(flow, feature)
    return feature

class ConvBnLeakyRelu2d(nn.Module):
    '''Conv2d + BN + LeakyReLU'''
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(ConvBnLeakyRelu2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)
        self.bn   = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        return F.leaky_relu(self.bn(self.conv(x)), negative_slope=0.1)

class TransConvBnLeakyRelu2d(nn.Module):
    '''ConvTranspose2d + BN + LeakyReLU'''
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=0, dilation=1, groups=1):
        super(TransConvBnLeakyRelu2d, self).__init__()
        self.transconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)
        self.bn   = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        return F.leaky_relu(self.bn(self.transconv(x)), negative_slope=0.1)

class ConvSigmoid(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(ConvSigmoid, self).__init__()
        self.conv     = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)
        self.sigmoid  = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.conv(x))

def conv(in_channels, out_channels, kernel_size, bias=False, stride = 1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias, stride = stride)

def predict_flow(in_channels, dim=2, kernel_size=3, bias=False, stride = 1):
    return nn.Conv2d(
        in_channels, dim, kernel_size,
        padding=(kernel_size//2), bias=bias, stride = stride)

class SpatialTransformer(nn.Module):
    """
    [SpatialTransformer] represesents a spatial transformation block
    that uses the output from the UNet to preform an grid_sample
    https://pytorch.org/docs/stable/nn.functional.html#grid-sample
    """
    def __init__(self, volsize, mode='bilinear'):
        """
        Instiatiate the block
            :param size: size of input to the spatial transformer block
            :param mode: method of interpolation for grid_sampler
        """
        super(SpatialTransformer, self).__init__()

        # Create sampling grid
        size = volsize
        gpu_use = True
        vectors = [ torch.arange(0, s) for s in size ]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids) # y, x, z
        grid = torch.unsqueeze(grid, 0)  #add batch
        grid = grid.type(torch.FloatTensor).cuda() if gpu_use else grid.type(torch.FloatTensor)
        self.register_buffer('grid', grid)

        self.mode = mode

    def forward(self, src, flow):
        """
        Push the src and flow through the spatial transform block
            :param src: the original moving image
            :param flow: the output from the U-Net
        """
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # Need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...].clone() / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1,0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2,1,0]]

        return F.grid_sample(src, new_locs, mode=self.mode, padding_mode='zeros', align_corners=True), new_locs

class VecInt(nn.Module):
    """
    Integrates a vector field via scaling and squaring.
    """
    def __init__(self, inshape, nsteps):
        super().__init__()

        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(inshape)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)[0]
        return vec


class ResBlock(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, bias=True, bn=False, act=nn.ReLU(True)):
        super(ResBlock, self).__init__()
        m = []
        for i in range(2):
            m.append(conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn: m.append(nn.BatchNorm2d(n_feat))
            if i == 0: m.append(act)
        self.body = nn.Sequential(*m)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res


class Encoder(nn.Module):
    def __init__(self, in_channels=3, out_channels=8, kernel_size=3):
        super(Encoder, self).__init__()


        self.encoder_level_3 = [ConvBnLeakyRelu2d(in_channels, out_channels, kernel_size, stride=2) for _ in range(1)] # 3-> 8
        self.encoder_level_2 = [
            ConvBnLeakyRelu2d(out_channels, 2 * out_channels, kernel_size, stride=2), # 8 -> 16
            ResBlock(conv, 2 * out_channels, kernel_size, bias=True, bn=False, act=nn.LeakyReLU(0.1))
        ]
        self.encoder_level_1 = [
            ConvBnLeakyRelu2d(2 * out_channels, 4 * out_channels, kernel_size, stride=2),  # 16 -> 32
            ResBlock(conv, 4 * out_channels, kernel_size, bias=True, bn=False, act=nn.LeakyReLU(0.1))
        ]
        self.encoder_level_0 = [
            ConvBnLeakyRelu2d(4 * out_channels, 8 * out_channels, kernel_size, stride=2),  # 32 -> 64
            ResBlock(conv, 8 * out_channels, kernel_size, bias=True, bn=False, act=nn.LeakyReLU(0.1))
        ]

        self.encoder_level_0 = nn.Sequential(*self.encoder_level_0)
        self.encoder_level_1 = nn.Sequential(*self.encoder_level_1)
        self.encoder_level_2 = nn.Sequential(*self.encoder_level_2)
        self.encoder_level_3 = nn.Sequential(*self.encoder_level_3)

    def forward(self, x):
        enc3 = self.encoder_level_3(x)    # torch.Size([2, 8, 256, 256])
        enc2 = self.encoder_level_2(enc3) # torch.Size([2, 16, 128, 128])
        enc1 = self.encoder_level_1(enc2) # torch.Size([2, 32, 64, 64])
        enc0 = self.encoder_level_0(enc1) # torch.Size([2, 64, 32, 32])

        return [enc3, enc2, enc1, enc0]


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=8, bias=True):
        super(ChannelAttention, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.avg_fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias)
        )
        # global max pooling: feature --> point
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.max_fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.avg_fc(self.avg_pool(x))
        max_out = self.max_fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return out

class PFF(nn.Module):
    def __init__(self, in_channels):
        super(PFF, self).__init__()
        self.channels = in_channels

        self.downconv_1 = nn.Sequential(conv(3 * self.channels + 1 , self.channels, kernel_size=1),
                                        nn.ReLU(inplace=True))
        # self.downconv_1 = nn.Sequential(conv(3 * self.channels , self.channels, kernel_size=1),
        #                                 nn.ReLU(inplace=True))
        self.plainconv  = nn.Sequential(conv(self.channels, self.channels, kernel_size=3),
                                        nn.ReLU(inplace=True))

        self.downconv_2 = nn.Sequential(conv(self.channels, 3, kernel_size=3),
                                        nn.ReLU(inplace=True))
        self.softmax = nn.Softmax(dim=-1)

        # self.ca_layer = ChannelAttention(3 * self.channels + 1)
        self.ca_layer = ChannelAttention(3 * self.channels)



    def forward(self, dec, mov_warp, fix_enc,scores_enc):

        dec_feat_in = torch.cat([dec, mov_warp, fix_enc, scores_enc],dim=1)  # [B, 3*C, H, W] torch.Size([2, 96, 64, 64])

        dec_feat  = self.plainconv(self.downconv_1(dec_feat_in)) # [B, C, H, W] torch.Size([2, 32, 64, 64])
        down_feat_in = self.downconv_2(dec_feat) # [B, 3, H, W] torch.Size([2, 3, 64, 64])
        down_feat    = down_feat_in.view(down_feat_in.shape[0], down_feat_in.shape[1], -1) # [B, 3, H * W] torch.Size([2, 3, 4096])

        weight_maps = self.softmax(down_feat) # [B, 3, H * W] torch.Size([2, 3, 4096])
        weight_maps = weight_maps.view(down_feat_in.shape[0], down_feat_in.shape[1], down_feat_in.shape[2], down_feat_in.shape[3]) # [B, 3, H, W] torch.Size([2, 3, 64, 64])
        spatial_dec      = dec * weight_maps[:, :1, :, :]
        spatial_mov_warp = mov_warp * weight_maps[:, 1:2, :, :]
        spatial_fix_enc  = fix_enc * weight_maps[:, 2:3, :, :]
        # spatial_scores_enc = scores_enc * weight_maps[:, 3:, :, :]
        # spatial_fms = torch.cat([spatial_dec, spatial_mov_warp, spatial_fix_enc,spatial_scores_enc], dim=1) # torch.Size([2, 96, 64, 64])
        spatial_fms = torch.cat([spatial_dec, spatial_mov_warp, spatial_fix_enc],
                                dim=1)  # torch.Size([2, 96, 64, 64])

        channel_wise = self.ca_layer(spatial_fms) # torch.Size([2, 96, 1, 1])
        output = channel_wise * spatial_fms # torch.Size([2, 96, 64, 64])

        return output



class DFF(nn.Module):
    def __init__(self, in_channels=2, list_num=4):
        super(DFF, self).__init__()
        self.channels = in_channels
        self.num = list_num
        self.exp = 16
        self.step = 7
        self.conv_1 = nn.Sequential(conv(self.num * self.channels, self.exp * self.channels, kernel_size=3, stride=1),
                                    nn.ReLU(inplace=True)) # num*2 -> 16*2
        self.conv_2 = nn.Sequential(conv(self.exp * self.channels, self.exp * self.channels, kernel_size=3, stride=1),
                                    nn.ReLU(inplace=True))# 16*2 -> 16*2

        self.convsig = [ConvSigmoid(self.exp * self.channels, 2, kernel_size=3, stride=1) for _ in range(self.num)]
        self.convsig = nn.Sequential(*self.convsig)
        self.Restormer = Restormer(self.num * in_channels, self.num * in_channels)


    def forward(self, predict_flows): # torch.Size([2, 2, 32, 32])

        pred_cache = []
        for i, flow in enumerate(predict_flows):
            # 对每个上采样后的 flow 进行 softmax 操作
            pred_cache.append(F.interpolate(flow, scale_factor=(2**(self.num-i), 2**(self.num-i)), mode='bilinear', align_corners=True))

        pred_cat = torch.cat(pred_cache, dim=1) # torch.Size([2, 2, 64, 64])
        pred_cat = self.Restormer(pred_cat)
        weights_cat = self.conv_2(self.conv_1(pred_cat)) # torch.Size([2, 32, 64, 64])

        for i, flow in enumerate(pred_cache):
            weight_map = self.convsig[i](weights_cat) # torch.Size([2, 2, 64, 64])
            pred_cache[i] = flow * weight_map
            if i==0:
                progress_field = pred_cache[i] # torch.Size([2, 2, 64, 64])
            else:
                progress_field = progress_field + pred_cache[i] #
        self.integrate = VecInt([progress_field.shape[2], progress_field.shape[3]], self.step)
        progress_field = self.integrate(progress_field) # torch.Size([2, 2, 64, 64])

        return progress_field

class VGG19(torch.nn.Module):
    def __init__(self, requires_grad=False):
        super().__init__()
        vgg_pretrained_features = torchvision.models.vgg19(pretrained=True).features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h_relu1 = self.slice1(X) # torch.Size([1, 64, 256, 256])
        h_relu2 = self.slice2(h_relu1) # torch.Size([1, 128, 128, 128])
        h_relu3 = self.slice3(h_relu2) # torch.Size([1, 256, 64, 64])
        h_relu4 = self.slice4(h_relu3) # torch.Size([1, 512, 32, 32])
        h_relu5 = self.slice5(h_relu4) # torch.Size([1, 512, 16, 16])
        out = [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]
        return out


class ResizeTransform(nn.Module):
    """
    Resize a transform, which involves resizing the vector field *and* rescaling it.
    """

    def __init__(self, vel_resize, ndims):
        super().__init__()
        self.factor = 1.0 / vel_resize
        self.mode = 'linear'
        if ndims == 2:
            self.mode = 'bi' + self.mode
        elif ndims == 3:
            self.mode = 'tri' + self.mode

    def forward(self, x):
        if self.factor < 1:
            # resize first to save memory
            x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
            x = self.factor * x

        elif self.factor > 1:
            # multiply first to save memory
            x = self.factor * x
            x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)

        # don't do anything if resize is 1
        return x


class Conv1DBNLeakyReLU(nn.Module):
    def __init__(self, in_channel, out_channel, ksize):
        super(Conv1DBNLeakyReLU, self).__init__()
        self.conv = nn.Conv1d(in_channel, out_channel, ksize, bias=False)
        self.bn = nn.BatchNorm1d(out_channel)
        #self.relu = nn.ReLU()
        self.relu = nn.LeakyReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Conv1DBlock(nn.Module):
    def __init__(self, channels, ksize):
        super(Conv1DBlock, self).__init__()
        self.conv = nn.ModuleList()
        for i in range(len(channels)-2):
            self.conv.append(Conv1DBNLeakyReLU(channels[i], channels[i+1], ksize))
        self.conv.append(nn.Conv1d(channels[-2], channels[-1], ksize))

    def forward(self, x):
        for conv in self.conv:
            x = conv(x)
        return x


class BilinearUpsampler(nn.Module):
    def __init__(self):
        super(BilinearUpsampler, self).__init__()
        self.upsample = nn.Upsample(
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )

    def forward(self, x):
        """
        前向传播方法

        参数:
            x (torch.Tensor): 输入张量，形状为 [B, 2, 16, 16]

        返回:
            torch.Tensor: 上采样后的张量，形状为 [B, 2, 32, 32]
        """
        # 应用双线性插值上采样
        return self.upsample(x)


class GaussianBlur(nn.Module):
    def __init__(self, kernel_size=5, sigma=1.0):
        super().__init__()
        coords = torch.arange(kernel_size).float() - kernel_size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g = g / g.sum()
        kernel = g[:, None] * g[None, :]
        kernel = kernel[None, None, :, :]  # [1,1,K,K]
        self.register_buffer("kernel", kernel)

    def forward(self, x):
        C = x.shape[1]
        kernel = self.kernel.repeat(C, 1, 1, 1)
        return F.conv2d(x, kernel, padding=kernel.shape[-1]//2, groups=C)

class FusionLaplacian(nn.Module):
    def __init__(self, levels=3, kernel_size=5, sigma=1.0):
        """
        levels: pyramid levels for multi-scale extraction
        kernel_size, sigma: Gaussian blur params for single-scale high-res
        """
        super().__init__()
        self.levels = levels
        self.blur = GaussianBlur(kernel_size, sigma)

    def forward(self, x):
        """
        x: [B,C,H,W]
        returns:
          - detail_highres: single-scale Laplacian (high-frequency, original res)
          - pyr: list of [B,C,H,W], multi-scale Laplacian pyramid
        """
        # ---------- single-scale high-res detail ----------
        blurred = self.blur(x)
        detail_highres = x - blurred  # preserve original resolution

        # ---------- multi-scale Laplacian pyramid ----------
        pyr = []
        cur = x
        for _ in range(self.levels):
            down = F.avg_pool2d(cur, 2)
            up = F.interpolate(down, size=cur.shape[-2:], mode='bilinear', align_corners=False)
            lap = cur - up
            pyr.append(lap)
            cur = down

        return detail_highres, pyr

class Freprocess(nn.Module):
    def __init__(self, channels):
        super(Freprocess, self).__init__()
        self.pre1 = nn.Conv2d(channels,channels,1,1,0)
        self.pre2 = nn.Conv2d(channels,channels,1,1,0)
        self.amp_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.pha_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.post = nn.Conv2d(channels,channels,1,1,0)

    def forward(self, msf, panf):

        _, _, H, W = msf.shape
        msF = torch.fft.rfft2(self.pre1(msf)+1e-8, norm='backward')
        panF = torch.fft.rfft2(self.pre2(panf)+1e-8, norm='backward')
        msF_amp = torch.abs(msF)
        msF_pha = torch.angle(msF)
        panF_amp = torch.abs(panF)
        panF_pha = torch.angle(panF)
        amp_fuse = self.amp_fuse(torch.cat([msF_amp,panF_amp],1))
        pha_fuse = self.pha_fuse(torch.cat([msF_pha,panF_pha],1))

        real = amp_fuse * torch.cos(pha_fuse)+1e-8
        imag = amp_fuse * torch.sin(pha_fuse)+1e-8
        out = torch.complex(real, imag)+1e-8
        out = torch.abs(torch.fft.irfft2(out, s=(H, W), norm='backward'))

        return self.post(out)

class CLRFRegistrationNet(nn.Module):

    def __init__(self, init_channels=16):
        super(MPDRNet, self).__init__()
        self.in_channels = 1
        self.channels = init_channels
        self.kernel_size = 3

        # TODO: Encoder of the fixed image
        self.fix_encoder = Encoder(self.in_channels, self.channels, self.kernel_size)

        # TODO: Encoder of the moving image
        self.mov_encoder = Encoder(self.in_channels, self.channels, self.kernel_size)

        self.encoder1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=1, stride=1, padding=0)

        self.conv1d = nn.Conv1d(
            in_channels=128,  # 输入通道数（[B,128,256]中的128）
            out_channels=2,  # 输出通道数（[B,3,256]中的3）
            kernel_size=1,  # 1×1一维卷积（仅融合通道，不改变长度）
            stride=1,  # 步幅1（长度不变）
            padding=0  # 无填充（长度不变）
        )

        # TODO: Bottle neck
        self.bottle_1 = ConvBnLeakyRelu2d(16 * self.channels +1  , 8 * self.channels, self.kernel_size)
        # self.bottle_1 = ConvBnLeakyRelu2d(16 * self.channels, 8 * self.channels, self.kernel_size)
        self.bottle_2 = ConvBnLeakyRelu2d(8  * self.channels, 8 * self.channels, self.kernel_size)

        # TODO: TransposeConv2d of the Decoder
        self.upsample0 = TransConvBnLeakyRelu2d(8 * self.channels, 4 * self.channels, 4, 2, 1)
        # self.upsample1 = TransConvBnLeakyRelu2d(12 * self.channels + 1, 2 * self.channels, 4, 2, 1)
        # self.upsample2 = TransConvBnLeakyRelu2d(6 * self.channels + 1, self.channels, 4, 2, 1)
        self.upsample1 = TransConvBnLeakyRelu2d(12 * self.channels, 2 * self.channels, 4, 2, 1)
        self.upsample2 = TransConvBnLeakyRelu2d(6 * self.channels, self.channels, 4, 2, 1)

        # TODO: Predict flow-0/1/2/3
        self.predict_flow0 = predict_flow(8 * self.channels, 2)
        # self.predict_flow1 = predict_flow(12 * self.channels + 1, 2)
        # self.predict_flow2 = predict_flow(6 * self.channels + 1, 2)
        # self.predict_flow3 = predict_flow(3 * self.channels + 1, 2)
        self.predict_flow1 = predict_flow(16 * self.channels, 2)
        self.predict_flow2 = predict_flow(8 * self.channels, 2)
        self.predict_flow3 = predict_flow(4 * self.channels, 2)
        self.predict_flow4 = predict_flow(2 * self.channels, 2)
        self.alpha_factor = 1
        self.Lap = FusionLaplacian(levels=3, kernel_size=5, sigma=1.0).cuda()


        self.resize = ResizeTransform(2, 2)


        self.significance_fc = Conv1DBlock((128, 64, 32, 1), 1)
        self.emb_dims = 128

        self.eps = 1e-12
        self.weight_fc = Conv1DBlock((32, 32, 1), 1)
        # self.head = SVDHead(128)
        self.transformer1 = TransformerModule(self.emb_dims, self.emb_dims, self.emb_dims // 2, 4,
                                              ['self'])
        self.frequence0 = Freprocess(128)
        self.frequence1 = Freprocess(64)
        self.frequence2 = Freprocess(32)
        self.frequence3 = Freprocess(16)

        self.rrab0 = RRAB(128)
        self.rrab1 = RRAB(64)
        self.rrab2 = RRAB(32)
        self.rrab3 = RRAB(16)
        self.rrab4 = RRAB(8)
        # self.rrab5 = RRAB2()




    def load_state_dict(self, state_dict, strict=True):
        state_dict = dict(state_dict)
        for name in (
            "spatial_transform_f1.grid",
            "spatial_transform_f2.grid",
            "spatial_transform_f3.grid",
            "spatial_transform_im.grid",
        ):
            state_dict.pop(name, None)
        return super().load_state_dict(state_dict, strict)

    def forward(self, it,fix_img, mov_img_1,mov_img2,mov_img3,shape=shape):
        """
        source images pair ([Tensor(batch, c, height, weight)] or Tensor(batch, c, height, weight))
        :return: deformation fields
        """
        # # TODO: Warping phi-1/2/3 and mov_enc-1/2/3/
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if shape is not None:
            down_shape1 = [int(d / 8) for d in shape]
            down_shape2 = [int(d / 4) for d in shape]
            down_shape3 = [int(d / 2) for d in shape]
            self.spatial_transform_f1 = SpatialTransformer(volsize=down_shape1)
            self.spatial_transform_f2 = SpatialTransformer(volsize=down_shape2)
            self.spatial_transform_f3 = SpatialTransformer(volsize=down_shape3)
            self.spatial_transform_im = SpatialTransformer(volsize=shape)

        fix_img = fix_img.cuda()
        mov_img = mov_img3.cuda()
        mov_img2 = mov_img2.cuda()
        mov_img1 = mov_img_1.cuda()
        it = it.cuda()

        warp_mov = self.encoder1(mov_img)
        warp_mov2 = self.encoder1(mov_img2)
        warp_mov1 = self.encoder1(mov_img1)
        fix = self.encoder1(fix_img)
        it = self.encoder1(it)
        [mov_enc3, mov_enc2, mov_enc1, mov_enc0] = self.mov_encoder(mov_img)  #[B,128,16,16]
        [fix_enc3, fix_enc2, fix_enc1, fix_enc0] = self.fix_encoder(fix_img)

        mov_enc0 = rearrange(mov_enc0, 'b c h w -> b c (h w)') #[B,128,256]
        fix_enc0 = rearrange(fix_enc0, 'b c h w -> b c (h w)')


        batch_size = mov_enc0.shape[0]

        geo_src = get_geometric_structure(mov_enc0) #[B,256,256,3]
        geo_ref = get_geometric_structure(fix_enc0)

        mov_enc0, fix_enc0 = self.transformer1(mov_enc0.permute(0,2,1), fix_enc0.permute(0,2,1), geo_src, geo_ref)
        #
        mov_enc0 = mov_enc0.permute(0,2,1)
        fix_enc0 = fix_enc0.permute(0,2,1)


# #################SoftBBS##################
        x = self.alpha_factor * torch.tensor(
            [guess_best_alpha_torch(mov_enc0[i, :], dim_num=128, transpose=True) for i in range(batch_size)],
            device=device)
        #########outputs = torch.cat(inputs, dim=?) → Tensor#############
        scores = torch.cat(
            [soft_BBS_loss_torch(mov_enc0[i, :], fix_enc0[i, :], x[i], points_dim=128, return_mat=True,
                                 transpose=True).float().unsqueeze(0)
             for i in range(batch_size)], dim=0)  # [B,1024,1024]
        # scores = torch.randn(batch_size, 256, 256, device=device)
        scores_enc0 = scores / (scores.sum(dim=2, keepdim=True) + self.eps) # [B,B,256,256]
#
#
        distance_map = torch.softmax(scores_enc0, dim=2)  # [b, n, m]  Eq. (1)
        max_values, _ = torch.max((distance_map), dim=2)  # max_values 形状为 [B, 256]
        scores_enc0 = max_values.unsqueeze(1)
        mov_enc0 = rearrange(mov_enc0, 'b c (h w) -> b c h w', h=int(mov_enc0.shape[2] ** 0.5) ,w=int(mov_enc0.shape[2] ** 0.5)) #[B,128,16,16]
        fix_enc0 = rearrange(fix_enc0, 'b c (h w) -> b c h w', h=int(fix_enc0.shape[2] ** 0.5) ,w=int(fix_enc0.shape[2] ** 0.5))
        scores_enc0 = rearrange(scores_enc0, 'b c (h w) -> b c h w', h=int(scores_enc0.shape[2] ** 0.5) ,w=int(scores_enc0.shape[2] ** 0.5)) #[B,1,16,16]

        # bottle_feat = torch.cat([mov_enc0, fix_enc0], dim=1)
        bottle_feat = torch.cat([mov_enc0, fix_enc0, scores_enc0], dim=1)
        dec0 = self.bottle_2(self.bottle_1(bottle_feat)) #[B,128,16,16]

        # predict flow-0

        flow0 = self.predict_flow0(dec0)

        # mov_enc0 = self.rrab0(mov_enc0,fix_enc0)
        mov_enc0_raw = mov_enc0

        mov_enc0, _ = reg(flow0, mov_enc0) #[B,128,16,16]

        mov_enc0 = self.rrab0(mov_enc0, mov_enc0_raw)

        # mov_enc0 = self.frequence0(mov_enc0,fix_enc0)

        flow1 = self.predict_flow1(torch.cat([mov_enc0, fix_enc0], dim=1))

        flow1 = F.interpolate(flow1, scale_factor=(2, 2), mode='bilinear',
                              align_corners=True)



        mov_enc1_raw = mov_enc1
        mov_enc1, _ = reg(flow1, mov_enc1)

        mov_enc1 = self.rrab1(mov_enc1, mov_enc1_raw)

        # mov_enc1 = self.frequence1(mov_enc1, fix_enc1)


        flow2 = self.predict_flow2(torch.cat([mov_enc1, fix_enc1], dim=1))

        flow2 = F.interpolate(flow2, scale_factor=(2, 2), mode='bilinear',
                              align_corners=True)

        mov_enc2_raw = mov_enc2
        mov_enc2, _ = reg(flow2, mov_enc2)

        mov_enc2 = self.rrab2(mov_enc2, mov_enc2_raw)

        # mov_enc2 = self.frequence2(mov_enc2, fix_enc2)


        flow3 = self.predict_flow3(torch.cat([mov_enc2, fix_enc2], dim=1))

        flow3 = F.interpolate(flow3, scale_factor=(2, 2), mode='bilinear',align_corners=True)

        mov_enc3_raw =  mov_enc3
        mov_enc3, _ = reg(flow3, mov_enc3)

        mov_enc3 = self.rrab3(mov_enc3, mov_enc3_raw)

        # mov_enc3 = self.frequence3(mov_enc3, fix_enc3)


        flow4 = self.predict_flow4(torch.cat([mov_enc3, fix_enc3], dim=1))

        flow4 = F.interpolate(flow4, scale_factor=(2, 2), mode='bilinear', align_corners=True)

        final_flow = flow4

        # mov_img_raw = mov_img
        warped_mov,disp_pre = reg(final_flow, mov_img)
        # warped_mov = self.rrab5(warped_mov, mov_img_raw)

        warp_mov_raw = warp_mov
        warped_mov_enc,_ = reg(final_flow, warp_mov)
        warped_mov_enc = self.rrab4(warped_mov_enc, warp_mov_raw)

        # style_ir2vi,_ = reg(final_flow, style_ir2vi)
        # style_vi2ir,_ = reg(final_flow, style_vi2ir)
        # warped_fix, _ = self.spatial_transform_im(fix_img, (-final_flow))
        warped_fix, _ = reg((-final_flow), fix_img)

        detail_highres, pyr = self.Lap(mov_img)
        detail_highres,_ = reg(final_flow, detail_highres)

        # detail_highres, _ = reg(final_flow, detail_highres)

        # ir2vi,_ = reg(final_flow, ir2vi)
        # vi2ir,_ = reg(final_flow, vi2ir)


        # return warped_mov, warped_fix, final_flow, phi_3, phi_2, disp_pre, warped_mov_enc, warped_1, warped_2, warped_3, fix, fix_enc1, fix_enc2, fix_enc3,ir2vi, vi2ir,it,warp_mov,warp_mov2,warp_mov1
        return warped_mov, warped_fix, final_flow, disp_pre, warped_mov_enc, fix, it, warp_mov, warp_mov2, warp_mov1,detail_highres
        # return warped_mov, warped_fix, final_flow, disp_pre, warped_mov_enc, fix, it, warp_mov, warp_mov2, warp_mov1



class conv_block(nn.Module):
    """
    [conv_block] represents a single convolution block in the Unet which
    is a convolution based on the size of the input channel and output
    channels and then preforms a Leaky Relu with parameter 0.2.
    """
    def __init__(self, dim, in_channels, out_channels, stride=1):
        """
        Instiatiate the conv block
            :param dim: number of dimensions of the input
            :param in_channels: number of input channels
            :param out_channels: number of output channels
            :param stride: stride of the convolution
        """
        super(conv_block, self).__init__()

        conv_fn = getattr(nn, "Conv{0}d".format(dim))

        if stride == 1:
            ksize = 3
        elif stride == 2:
            ksize = 4
        else:
            raise Exception('stride must be 1 or 2')

        self.main = conv_fn(in_channels, out_channels, ksize, stride, 1)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, x):
        """
        Pass the input through the conv_block
        """
        out = self.main(x)
        out = self.activation(out)
        return out

class ConstuctmatrixLayer(nn.Module):
    def __init__(self):
        super(ConstuctmatrixLayer, self).__init__()

    def forward(self, angle, scale_x, scale_y, center_x, center_y):
        theta, matrix = construct_M(angle, scale_x, scale_y, center_x, center_y)
        return theta, matrix

def construct_M(angle, scale_x, scale_y, center_x, center_y):
    alpha = torch.cos(angle)
    beta = torch.sin(angle)
    tx = center_x
    ty = center_y
    tmp0 = torch.cat((scale_x * alpha, beta), 1)
    tmp1 = torch.cat((-beta, scale_y * alpha), 1)
    theta = torch.cat((tmp0, tmp1), 0)
    t = torch.cat((tx, ty), 0)
    matrix = torch.cat((theta, t), 1)
    return theta, matrix



# def params_count(model):
#   """
#   Compute the number of parameters.
#   Args:
#       model (model): model to count the number of parameters.
#   """
#   return np.sum([p.numel() for p in model.parameters()]).item()
#
# Backward-compatible name for older scripts and released checkpoints.
MPDRNet = CLRFRegistrationNet

# if __name__ == '__main__':
#     #
#     model = MPDRNet().cuda()
#     a = torch.randn(1, 1, 256, 256).cuda()
#     b = torch.randn(1, 1, 256, 256).cuda()
#     b1 = torch.randn(1, 1, 256, 256).cuda()
#     b2 = torch.randn(1, 1, 256, 256).cuda()
#     b3 = torch.randn(1, 1, 256, 256).cuda()
#     warped_mov, warped_fix, final_flow, disp_pre, warped_mov_enc, fix, it, warp_mov, warp_mov2, warp_mov1,detail_highres = model(a,b,b1,b3,b2)
#     print(warped_mov.shape, warped_fix.shape, final_flow.shape)
#     model.eval()
#     print("Params(M): %.2f" % (params_count(model) / (1000 ** 2)))
#     inputs = (a, b, b1, b3, b2)
#     flops = FlopCountAnalysis(model, inputs)
#     print(f"Total FLOPs: {flops.total() / 1e9:.2f} GFLOPs")

def count_parameters(model):
    return sum(p.numel() for p in model.parameters()) / 1e6

#
# def main():
#     # --- 配置参数 ---
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     input_shape = (256, 256)
#     init_channels = 16
#
#     print(f"正在初始化 MPDRNet (Device: {device})...")
#
#     # --- 实例化模型 ---
#     # 注意：确保你的 MPDRNet 类和所有子模块（Encoder, RRAB 等）都在作用域内
#     model = MPDRNet(init_channels=init_channels).to(device)
#     model.eval()
#
#     # --- 构造模拟输入 ---
#     # 根据你的 forward 定义: forward(self, it, fix_img, mov_img_1, mov_img2, mov_img3, shape=shape)
#     it = torch.randn(1, 1, *input_shape).to(device)
#     fix_img = torch.randn(1, 1, *input_shape).to(device)
#     mov_img_1 = torch.randn(1, 1, *input_shape).to(device)
#     mov_img2 = torch.randn(1, 1, *input_shape).to(device)
#     mov_img3 = torch.randn(1, 1, *input_shape).to(device)
#
#     # 将输入封装为元组，顺序必须与 forward 函数参数顺序一致
#     # 最后一个参数 shape 默认为 None 或传递 input_shape
#     inputs = (it, fix_img, mov_img_1, mov_img2, mov_img3, input_shape)
#
#     print("-" * 50)
#     print("开始计算性能指标...")
#
#     # --- 计算 FLOPs (GFLOPs) ---
#     try:
#         flops = FlopCountAnalysis(model, inputs)
#         total_flops = flops.total()
#         print(f"总计算量 FLOPs: {total_flops / 1e9:.3f} G")
#     except Exception as e:
#         print(f"FLOPs 计算出错: {e}")
#         print("提示：请检查自定义算子（如 SVD 或 BBS）是否包含非 Tensor 操作。")
#
#     # --- 计算参数量 (M) ---
#     params_m = count_parameters(model)
#     print(f"总参数量 Params: {params_m:.3f} M")
#
#     print("-" * 50)
#
#     # --- 可选：输出每一层的详细开销表格 ---
#     # 这对于分析 Transformer 模块和 Encoder 模块的开销比例非常有用
#     # print("层级详细参数统计:")
#     # print(parameter_count_table(model))
#
#     # --- 测试一次推理 ---
#     with torch.no_grad():
#         outputs = model(*inputs)
#         print("推理测试成功！输出维度如下：")
#         # 打印 warped_mov 和 final_flow 的形状
#         print(f"Warped Moving Shape: {outputs[0].shape}")
#         print(f"Final Flow Shape: {outputs[2].shape}")
#
#
# if __name__ == '__main__':
#     # 执行前请确保已安装 fvcore: pip install fvcore
#     main()
