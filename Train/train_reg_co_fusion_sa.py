"""End-to-end training for CL-RFNet."""

import argparse
import logging
import sys
from pathlib import Path

import torch
import torchvision.transforms as transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader.joint_data import JointTrainData
from loss.fusion_SA_loss import FusionSALoss
from loss.reg_losses import LossFunction_Dense, VGGInfoNCE
from models.co_fusion_net import CLRFFusionNet
from models.mpdrnet import CLRFRegistrationNet


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train CL-RFNet for multimodal registration and fusion"
    )
    parser.add_argument(
        "--ir",
        type=Path,
        required=True,
        help="Fixed infrared image directory (I_f)",
    )
    parser.add_argument(
        "--it",
        type=Path,
        required=True,
        help="Aligned moving-image target directory",
    )
    parser.add_argument(
        "--vi",
        type=Path,
        required=True,
        help="Original moving visible image directory (I_m)",
    )
    parser.add_argument("--batch-size", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-step", type=int, default=1000)
    parser.add_argument("--start-epoch", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "outputs" / "train"
    )
    return parser.parse_args()


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("This training configuration requires a CUDA GPU.")
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda")


def adjust_learning_rate(optimizer, initial_lr, epoch, step):
    learning_rate = initial_lr * (0.1 ** (epoch // step))
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    return learning_rate


def save_checkpoint(model, prefix, epoch, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{prefix}_{epoch:04d}.pth"
    torch.save(model.state_dict(), path)
    print(f"Checkpoint saved to {path}")


def train_epoch(
    loader,
    reg_net,
    fuse_net,
    reg_criterion,
    fuse_criterion,
    contrastive_criterion,
    reg_optimizer,
    fuse_optimizer,
    device,
):
    reg_net.train()
    fuse_net.train()
    total_losses, registration_losses, fusion_losses = [], [], []

    for batch in tqdm(loader, leave=False):
        aligned_moving, _, fixed_image, negative_light, negative_middle, negative_heavy, _, _, _ = batch
        aligned_moving = aligned_moving.to(device, non_blocking=True)
        fixed_image = fixed_image.to(device, non_blocking=True)
        negative_light = negative_light.to(device, non_blocking=True)
        negative_middle = negative_middle.to(device, non_blocking=True)
        negative_heavy = negative_heavy.to(device, non_blocking=True)

        (
            registered_moving,
            registered_moving_feature,
            deformation_field,
            _,
            registered_moving_encoding,
            fixed_encoding,
            aligned_moving_feature,
            negative_heavy_feature,
            negative_middle_feature,
            negative_light_feature,
            source_high_frequency_prompt,
        ) = reg_net(
            aligned_moving, fixed_image, negative_light, negative_middle, negative_heavy
        )

        registration_loss, _, _, _ = reg_criterion(
            registered_moving,
            registered_moving_feature,
            fixed_image,
            negative_light,
            deformation_field,
        )

        moving_batch = torch.cat(
            (
                registered_moving_encoding,
                aligned_moving_feature,
                negative_heavy_feature,
                negative_middle_feature,
                negative_light_feature,
            ),
            dim=0,
        )
        fixed_batch = fixed_encoding.repeat(5, 1, 1, 1)
        prompt_batch = source_high_frequency_prompt.repeat(5, 1, 1, 1)
        fused_batch = fuse_net(moving_batch, fixed_batch, prompt_batch)

        batch_size = registered_moving_encoding.shape[0]
        (
            anchor_fusion,
            positive_fusion,
            negative_heavy_fusion,
            negative_middle_fusion,
            negative_light_fusion,
        ) = torch.split(fused_batch, batch_size, dim=0)

        contrastive_loss = contrastive_criterion(
            anchor_fusion.repeat(1, 3, 1, 1),
            positive_fusion.repeat(1, 3, 1, 1),
            [
                negative_light_fusion.repeat(1, 3, 1, 1),
                negative_middle_fusion.repeat(1, 3, 1, 1),
                negative_heavy_fusion.repeat(1, 3, 1, 1),
            ],
        )
        registration_loss = registration_loss + 5.0 * contrastive_loss
        fusion_loss, _, _ = fuse_criterion(
            anchor_fusion, registered_moving, fixed_image
        )
        total_loss = registration_loss + fusion_loss

        reg_optimizer.zero_grad()
        fuse_optimizer.zero_grad()
        total_loss.backward()
        reg_optimizer.step()
        fuse_optimizer.step()

        total_losses.append(total_loss.item())
        registration_losses.append(registration_loss.item())
        fusion_losses.append(fusion_loss.item())

    count = len(total_losses)
    if count == 0:
        raise RuntimeError("The training data loader is empty.")
    return {
        "total": sum(total_losses) / count,
        "registration": sum(registration_losses) / count,
        "fusion": sum(fusion_losses) / count,
    }


def main(args):
    device = require_cuda()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = JointTrainData(
        args.ir, args.it, args.vi, transforms.Resize((256, 256))
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=args.num_workers,
    )

    registration_network = CLRFRegistrationNet().to(device)
    fusion_network = CLRFFusionNet(feat_channels=16).to(device)

    reg_criterion = LossFunction_Dense().to(device)
    fuse_criterion = FusionSALoss().to(device)
    contrastive_criterion = VGGInfoNCE().to(device)
    reg_optimizer = torch.optim.RMSprop(registration_network.parameters(), lr=args.lr)
    fuse_optimizer = torch.optim.Adam(fusion_network.parameters(), lr=args.lr)

    for epoch in range(args.start_epoch, args.epochs + 1):
        reg_lr = adjust_learning_rate(reg_optimizer, args.lr, epoch - 1, args.lr_step)
        fuse_lr = adjust_learning_rate(
            fuse_optimizer, args.lr, epoch - 1, args.lr_step
        )
        metrics = train_epoch(
            loader,
            registration_network,
            fusion_network,
            reg_criterion,
            fuse_criterion,
            contrastive_criterion,
            reg_optimizer,
            fuse_optimizer,
            device,
        )
        logging.info(
            "epoch=%d/%d total=%.4f reg=%.4f fuse=%.4f lr_reg=%g lr_fuse=%g",
            epoch,
            args.epochs,
            metrics["total"],
            metrics["registration"],
            metrics["fusion"],
            reg_lr,
            fuse_lr,
        )
        if epoch % args.save_interval == 0:
            save_checkpoint(registration_network, "registration", epoch, args.output)
            save_checkpoint(fusion_network, "fusion", epoch, args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(parse_args())
