"""Registration and contrastive losses used by the third experiment."""

import torch
import torch.nn as nn
from torchvision import models


class VGGInfoNCE(nn.Module):
    """L1-ratio contrastive loss used by the joint training procedure.

    The original implementation constructed a pretrained VGG-19 although its
    forward path never used VGG features. This implementation keeps the active
    loss calculation and removes that redundant network allocation.
    """

    def forward(self, anchor, positive, negatives):
        positives = positive if isinstance(positive, list) else [positive]
        negatives = negatives if isinstance(negatives, list) else [negatives]

        negative_distance = torch.stack(
            [torch.abs(anchor - item).mean(dim=(-3, -2, -1)) / 0.02 for item in negatives],
            dim=1,
        ).mean(dim=1)
        losses = [
            torch.mean(
                (torch.abs(anchor - item).mean(dim=(-3, -2, -1)) / 0.02)
                / negative_distance
            )
            for item in positives
        ]
        return torch.stack(losses).mean()


class VGG19(nn.Module):
    def __init__(self):
        super().__init__()
        features = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        boundaries = ((0, 2), (2, 7), (7, 12), (12, 21), (21, 30))
        self.slices = nn.ModuleList(
            [nn.Sequential(*features[start:end]) for start, end in boundaries]
        )
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, image):
        outputs = []
        for feature_slice in self.slices:
            image = feature_slice(image)
            outputs.append(image)
        return outputs


class VGGLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.vgg = VGG19().eval()
        self.l1 = nn.L1Loss()

    def forward(self, prediction, target):
        if prediction.size(1) == 1:
            prediction = prediction.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        prediction_features = self.vgg(prediction)
        with torch.no_grad():
            target_features = self.vgg(target)
        return self.l1(prediction_features[3], target_features[3])


class GradientLoss(nn.Module):
    def forward(self, flow):
        vertical = flow[:, :, 1:, :] - flow[:, :, :-1, :]
        horizontal = flow[:, :, :, 1:] - flow[:, :, :, :-1]
        return (horizontal.square().mean() + vertical.square().mean()) / 2.0


class LossFunction_Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.gradient_loss = GradientLoss()
        self.feature_loss = VGGLoss()

    def forward(self, prediction, feature_warped, target, source, flow):
        target_l1 = nn.functional.l1_loss(target, prediction)
        source_l1 = nn.functional.l1_loss(source, feature_warped)
        similarity = target_l1 + 0.2 * source_l1

        target_feature = self.feature_loss(prediction, target)
        source_feature = self.feature_loss(feature_warped, source)
        feature = target_feature + 0.2 * source_feature

        gradient = self.gradient_loss(flow)
        total = feature + 10.0 * gradient
        return total, feature, similarity, gradient
