import torch
from torch import nn
from torchvision.transforms.functional import resize


def prepare_wrist(wrist):
    """把尾维为 RGB 的腕部图像转为 224×224、通道在前的字节张量。"""
    return resize(wrist.movedim(-1, -3), [224, 224], antialias=True).contiguous()


def residual_score(live_main, predicted_main):
    """在主视角有效区计算通道 L2 范数最大的 8 个位置的均值。"""
    residual = live_main[..., :13].float() - predicted_main[..., :13].float()
    return residual.square().sum(dim=-3).sqrt().flatten(-2).topk(8, dim=-1).values.mean(dim=-1)


class E006Fast(nn.Module):
    """逐帧根据腕部和同相位潜残差预测归一控制量的修正值。"""

    def __init__(self, group):
        super().__init__()
        if group not in ("C2", "D2", "D3"):
            raise ValueError(f"未知快环输入组：{group}")
        self.group = group
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(64, 112, 3, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(112, 256, 3, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
        )
        self.head = nn.Sequential(
            nn.Linear(367, 512), nn.SiLU(inplace=True),
            nn.Linear(512, 512), nn.SiLU(inplace=True),
            nn.Linear(512, 192), nn.SiLU(inplace=True), nn.Linear(192, 7),
        )

    def forward(self, wrist, proprio, base_action, reference, residual):
        dtype = self.stem[0].weight.dtype
        image = wrist.to(dtype=dtype, memory_format=torch.channels_last).mul_(2 / 255).sub_(1)
        image_feature = self.stem(image)
        if self.group != "D2":
            reference = torch.zeros_like(reference)
        if self.group == "C2":
            residual = torch.zeros_like(residual)
        return self.head(torch.cat((image_feature, proprio, base_action, reference, residual), dim=-1).to(dtype))
