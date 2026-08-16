import itertools

import torch
import torch.nn as nn
#from models.geo_attention import GeometryTransformer


class TransformerModule(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, num_head, blocks):
        super(TransformerModule, self).__init__()

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = GeometryTransformer(blocks, hidden_dim, num_head, dropout=None, activation_fn='relu')
        self.out_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, src_feats, ref_feats, src_geo, ref_geo, src_masks=None, ref_masks=None):
        src_feats = self.in_proj(src_feats)
        ref_feats = self.in_proj(ref_feats)

        src_feats, ref_feats = self.transformer(
            src_feats, ref_feats, src_geo, ref_geo, masks0=src_masks, masks1=ref_masks
        )
        src_feats = self.out_proj(src_feats)
        ref_feats = self.out_proj(ref_feats)
        return src_feats, ref_feats



# Attention layers for tensor shape (B, N, C).
# Implemented with `nn.Linear` and `nn.LayerNorm` (with affine).

import torch.nn as nn
import torch.nn.functional as F

#from models.vanilla_attention import AttentionOutput, TransformerLayer, get_dropout


class GeoMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_head, dropout=0.1):
        super(GeoMultiHeadAttention, self).__init__()
        if d_model % num_head != 0:
            raise ValueError('`d_model` ({}) must be a multiple of `num_head` ({}).'.format(d_model, num_head))

        self.d_model = d_model
        self.num_head = num_head
        self.d_model_per_head = d_model // num_head

        self.proj_q = nn.Linear(self.d_model, self.d_model)
        self.proj_k = nn.Linear(self.d_model, self.d_model)
        self.proj_v = nn.Linear(self.d_model, self.d_model)
        self.proj_p = nn.Linear(3, 1)

        self.dropout = get_dropout(dropout)

    def _transpose_for_scores(self, x):
        x = x.view(x.shape[0], x.shape[1], self.num_head, self.d_model_per_head)
        x = x.permute(0, 2, 1, 3)
        return x

    def forward(self, input_q, input_k, input_v, input_p, key_masks=None):
        """
        :param input_q: torch.Tensor (B, N, C)
        :param input_k: torch.Tensor (B, M, C)
        :param input_v: torch.Tensor (B, M, C)
        :param input_p: torch.Tensor (B, N, M, C), geometric relation embedding
        :param key_masks: torch.Tensor (B, M), True if ignored, False if preserved
        :return hidden_states: torch.Tensor (B, C, N)
        """
        endpoints = {}

        q = self.proj_q(input_q)
        k = self.proj_k(input_k)
        v = self.proj_v(input_v)

        q = self._transpose_for_scores(q)
        k = self._transpose_for_scores(k)
        v = self._transpose_for_scores(v)

        p = self.proj_p(input_p)
        attention_scores_p = p.repeat(1, 1, 1, self.num_head).permute(0, 3, 1, 2)
        attention_scores_e = torch.matmul(q, k.transpose(-1, -2))
        attention_scores = attention_scores_e + attention_scores_p
        attention_scores = attention_scores / self.d_model_per_head ** 0.5
        if key_masks is not None:
            attention_scores = attention_scores.masked_fill(key_masks.unsqueeze(1), float('-inf'))
        attention_scores = F.softmax(attention_scores, dim=-1)

        endpoints['attention_scores'] = attention_scores

        if self.dropout is not None:
            attention_scores = self.dropout(attention_scores)

        hidden_states = torch.matmul(attention_scores, v)

        hidden_states = hidden_states.permute(0, 2, 1, 3).contiguous()
        hidden_states = hidden_states.view(hidden_states.shape[0], hidden_states.shape[1], self.d_model)

        return hidden_states, endpoints


class GeoAttentionLayer(nn.Module):
    def __init__(self, d_model, num_head, dropout=0.1):
        super(GeoAttentionLayer, self).__init__()
        self.attention = GeoMultiHeadAttention(d_model, num_head, dropout=dropout)
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = get_dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_states, memory_states, position_states, memory_masks=None):
        hidden_states, endpoints = self.attention(
            input_states, memory_states, memory_states, position_states, key_masks=memory_masks
        )
        hidden_states = self.linear(hidden_states)
        if self.dropout is not None:
            hidden_states = self.dropout(hidden_states)
        output_states = self.norm(hidden_states + input_states)
        return output_states, endpoints


class GeoTransformerLayer(nn.Module):
    def __init__(self, d_model, num_head, dropout=0.1, activation_fn='gelu', **kwargs):
        super(GeoTransformerLayer, self).__init__()
        self.attention = GeoAttentionLayer(d_model, num_head, dropout=dropout)
        self.output = AttentionOutput(d_model, dropout=dropout, activation_fn=activation_fn, **kwargs)

    def forward(self, input_states, memory_states, position_states, memory_masks=None):
        hidden_states, endpoints = self.attention(
            input_states, memory_states, position_states, memory_masks=memory_masks
        )
        output_states = self.output(hidden_states)
        return output_states, endpoints


class GeometryTransformer(nn.Module):
    def __init__(self, blocks, d_model, num_head, dropout=0.1, activation_fn='gelu'):
        super(GeometryTransformer, self).__init__()
        self.blocks = blocks
        layers = []
        for i, block in enumerate(self.blocks):
            if block == 'self':
                layers.append(GeoTransformerLayer(d_model, num_head, dropout=dropout, activation_fn=activation_fn))
            elif block == 'cross':
                layers.append(TransformerLayer(d_model, num_head, dropout=dropout, activation_fn=activation_fn))
            else:
                raise ValueError('Unsupported block type "{}" in `GeoConditionalTransformer`.'.format(block))
        self.layers = nn.ModuleList(layers)

    def forward(self, feats0, feats1, embeddings0, embeddings1, masks0=None, masks1=None):
        for i, block in enumerate(self.blocks):
            if block == 'self':
                feats0, _ = self.layers[i](feats0, feats0, embeddings0, memory_masks=masks0)
                feats1, _ = self.layers[i](feats1, feats1, embeddings1, memory_masks=masks1)
            else:
                feats0, _ = self.layers[i](feats0, feats1, memory_masks=masks1)
                feats1, _ = self.layers[i](feats1, feats0, memory_masks=masks0)
        return feats0, feats1






# Attention layers for tensor shape (B, N, C).
# Implemented with `nn.Linear` and `nn.LayerNorm` (with affine).

import torch.nn as nn


def get_activation(activation, **kwargs):
    if activation == 'relu':
        return nn.ReLU(inplace=True)
    elif activation == 'lrelu':
        if 'negative_slope' in kwargs:
            negative_slope = kwargs['negative_slope']
        else:
            negative_slope = 0.01
        return nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
    elif activation == 'elu':
        return nn.ELU(inplace=True)
    elif activation == 'sigmoid':
        return nn.Sigmoid()
    elif activation == 'gelu':
        return nn.GELU()
    else:
        raise RuntimeError('Activation function {} is not supported.'.format(activation))


class MonteCarloDropout(nn.Module):
    def __init__(self, p=0.1):
        super(MonteCarloDropout, self).__init__()
        self.p = p

    def forward(self, x):
        out = nn.functional.dropout(x, p=self.p, training=True)
        return out


def get_dropout(p, monte_carlo_dropout=False):
    if p is not None and p > 0:
        if monte_carlo_dropout:
            return MonteCarloDropout(p)
        else:
            return nn.Dropout(p)
    else:
        return None


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_head, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        if d_model % num_head != 0:
            raise ValueError('`d_model` ({}) must be a multiple of `num_head` ({}).'.format(d_model, num_head))

        self.d_model = d_model
        self.num_head = num_head
        self.d_model_per_head = d_model // num_head

        self.proj_q = nn.Linear(self.d_model, self.d_model)
        self.proj_k = nn.Linear(self.d_model, self.d_model)
        self.proj_v = nn.Linear(self.d_model, self.d_model)

        self.dropout = get_dropout(dropout)

    def _transpose_for_scores(self, x):
        x = x.view(x.shape[0], x.shape[1], self.num_head, self.d_model_per_head)
        x = x.permute(0, 2, 1, 3)
        return x

    def forward(self, input_q, input_k, input_v, key_masks=None, attention_factors=None):
        '''
        :param input_q: torch.Tensor (B, N, C)
        :param input_k: torch.Tensor (B, M, C)
        :param input_v: torch.Tensor (B, M, C)
        :param key_masks: torch.Tensor (B, M), True if ignored, False if preserved
        :param attention_factors: torch.Tensor (B, N, M)
        :return: hidden_states: torch.Tensor (B, C, N)
        '''
        endpoints = {}

        q = self.proj_q(input_q)
        k = self.proj_k(input_k)
        v = self.proj_v(input_v)

        q = self._transpose_for_scores(q)
        k = self._transpose_for_scores(k)
        v = self._transpose_for_scores(v)

        attention_scores = torch.matmul(q, k.transpose(-1, -2))
        attention_scores = attention_scores / self.d_model_per_head ** 0.5
        if attention_factors is not None:
            attention_scores = attention_factors.unsqueeze(1) * attention_scores
        if key_masks is not None:
            attention_scores = attention_scores.masked_fill(key_masks.unsqueeze(1).unsqueeze(1), float('-inf'))
        attention_scores = F.softmax(attention_scores, dim=-1)

        endpoints['attention_scores'] = attention_scores

        if self.dropout is not None:
            attention_scores = self.dropout(attention_scores)

        hidden_states = torch.matmul(attention_scores, v)

        hidden_states = hidden_states.permute(0, 2, 1, 3).contiguous()
        hidden_states = hidden_states.view(hidden_states.shape[0], hidden_states.shape[1], self.d_model)

        return hidden_states, endpoints


class AttentionLayer(nn.Module):
    def __init__(self, d_model, num_head, dropout=0.1):
        super(AttentionLayer, self).__init__()
        self.attention = MultiHeadAttention(d_model, num_head, dropout=dropout)
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = get_dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_states, memory_states, memory_masks=None, attention_factors=None):
        hidden_states, endpoints = self.attention(
            input_states, memory_states, memory_states, key_masks=memory_masks, attention_factors=attention_factors
        )
        hidden_states = self.linear(hidden_states)
        if self.dropout is not None:
            hidden_states = self.dropout(hidden_states)
        output_states = self.norm(hidden_states + input_states)
        return output_states, endpoints


class AttentionOutput(nn.Module):
    def __init__(self, d_model, dropout=0.1, activation_fn='gelu', **kwargs):
        super(AttentionOutput, self).__init__()
        self.expand = nn.Linear(d_model, d_model * 2)
        self.activation = get_activation(activation_fn, **kwargs)
        self.squeeze = nn.Linear(d_model * 2, d_model)
        self.dropout = get_dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_states):
        hidden_states = self.expand(input_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.squeeze(hidden_states)
        if self.dropout is not None:
            hidden_states = self.dropout(hidden_states)
        output_states = self.norm(input_states + hidden_states)
        return output_states


class TransformerLayer(nn.Module):
    def __init__(self, d_model, num_head, dropout=0.1, activation_fn='gelu', **kwargs):
        super(TransformerLayer, self).__init__()
        self.attention = AttentionLayer(d_model, num_head, dropout=dropout)
        self.output = AttentionOutput(d_model, dropout=dropout, activation_fn=activation_fn, **kwargs)

    def forward(self, input_states, memory_states, memory_masks=None, attention_factors=None):
        hidden_states, endpoints = self.attention(
            input_states, memory_states, memory_masks=memory_masks, attention_factors=attention_factors
        )
        output_states = self.output(hidden_states)
        return output_states, endpoints


class VanillaConditionalTransformer(nn.Module):
    def __init__(self, blocks, d_model, num_head, dropout=0.1, activation_fn='gelu'):
        super(VanillaConditionalTransformer, self).__init__()
        self.blocks = blocks
        layers = []
        for block in self.blocks:
            if block not in ['self', 'cross']:
                raise ValueError('Unsupported block type "{}" in `VanillaConditionalTransformer`.'.format(block))
            layers.append(TransformerLayer(d_model, num_head, dropout=dropout, activation_fn=activation_fn))
        self.layers = nn.ModuleList(layers)

    def forward(self, feats0, feats1, embeddings0=None, embeddings1=None, masks0=None, masks1=None):
        if embeddings0 is not None:
            feats0 = feats0 + embeddings0
        if embeddings1 is not None:
            feats1 = feats1 + embeddings1
        for i, block in enumerate(self.blocks):
            if block == 'self':
                feats0, _ = self.layers[i](feats0, feats0, memory_masks=masks0)
                feats1, _ = self.layers[i](feats1, feats1, memory_masks=masks1)
            else:
                feats0, _ = self.layers[i](feats0, feats1, memory_masks=masks1)
                feats1, _ = self.layers[i](feats1, feats0, memory_masks=masks0)
        return feats0, feats1


def get_geometric_structure(self, points):
    with torch.no_grad():
        batch_size, num_point, _ = points.shape

        dist_map = torch.sqrt((torch.sum((points.unsqueeze(1) - points.unsqueeze(2)) ** 2, -1)))  # (B, N, N)
        dist_embedding = dist_map

        knn_indices = dist_map.topk(k=self.tri_k + 1, dim=2, largest=False)[1]  # (B, N, k)
        knn_indices = knn_indices[:, :, 1:]
        idx = knn_indices

        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_point, self.tri_k, 3)  # (B, N, k, 3)
        expanded_points = points.unsqueeze(1).expand(batch_size, num_point, num_point, 3)  # (B, N, N, 3)
        knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)
        ref_vectors = torch.sum(knn_points, dim=-2) - points  # (B, N, 3)
        anc_vectors = points.unsqueeze(1) - points.unsqueeze(2)  # (B, N, N, 3)
        ref_vectors = ref_vectors.unsqueeze(2).expand(batch_size, num_point, num_point, 3)  # (B, N, N, 3)
        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)  # (B, N, N)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)  # (B, N, N)
        angles = torch.atan2(sin_values, cos_values)  # (B, N, N)
        angle_embedding = angles

        index = torch.arange(num_point).reshape(1, -1, 1)
        index = index.repeat(batch_size, 1, self.tri_k * (self.tri_k - 1) // 2).unsqueeze(-1).cuda()
        pairs_index = list(itertools.combinations(torch.arange(0, self.tri_k), 2))
        idx_pairs = idx[:, :, pairs_index]
        pair = torch.cat((index, idx_pairs), dim=-1)
        tri_length = self.getTriLength(points, pair)  # (B, N, 3)
        tri_len_map = torch.sum(torch.sqrt((tri_length.unsqueeze(1) - tri_length.unsqueeze(2)) ** 2), dim=-1)
        tri_len_embedding = tri_len_map

    geo_embedding = torch.cat([dist_embedding[..., None], angle_embedding[..., None], tri_len_embedding[..., None]], dim=-1)

    return geo_embedding
