import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from LovaszSoftmax.pytorch.lovasz_losses import lovasz_hinge
except ImportError:
    lovasz_hinge = None

__all__ = ['BCEDiceLoss', 'LovaszHingeLoss']

class FocalLoss(nn.Module):
    """
    一个健壮的 Focal Loss 实现.
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # alpha 参数用于平衡正负样本的重要性
        self.gamma = gamma  # gamma 参数用于关注难分类样本
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 使用 BCEWithLogitsLoss 以保证数值稳定性
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # pt 是模型对正确类别的预测概率
        focal_loss = self.alpha * (1 - pt)**self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class BCEDiceLoss(nn.Module):
    """Historical loss name for the focal plus soft Dice objective."""

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.focal_loss = FocalLoss(alpha, gamma)

    def forward(self, input, target):
        focal = self.focal_loss(input, target)

        smooth = 1e-5
        input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return dice + focal

# class BCEDiceLoss(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, input, target):
#         bce = F.binary_cross_entropy_with_logits(input, target)
#         smooth = 1e-5
#         input = torch.sigmoid(input)
#         num = target.size(0)
#         input = input.view(num, -1)
#         target = target.view(num, -1)
#         intersection = (input * target)
#         dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
#         dice = 1 - dice.sum() / num
#         return bce + dice

class LovaszHingeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        if lovasz_hinge is None:
            raise ImportError("LovaszHingeLoss requires the optional LovaszSoftmax source package")

    def forward(self, input, target):
        input = input.squeeze(1)
        target = target.squeeze(1)
        loss = lovasz_hinge(input, target, per_image=True)

        return loss

