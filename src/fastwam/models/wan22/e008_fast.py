"""E008 阶段 2 片上 < 3.5 MB 空间保位快环与腕部/主视角潜残差评分。"""

import math

import torch
from torch import nn
from torchvision.transforms.functional import resize


def prepare_wrist_112(wrist):
    """把尾维为 RGB 的腕部图像转为 112×112、通道在前的 uint8 张量。"""
    return resize(wrist.movedim(-1, -3), [112, 112], antialias=True).contiguous()


def residual_score(live_region, predicted_region):
    """在有效潜特征区域（如主视角 [:13] 或腕部 [15:]）计算通道 L2 范数最大的 8 个空间位置均值。"""
    residual = live_region.float() - predicted_region.float()
    return residual.square().sum(dim=-3).sqrt().flatten(-2).topk(8, dim=-1).values.mean(dim=-1)


def encode_chunk_offset(offset: torch.Tensor) -> torch.Tensor:
    """将 0..11 的块内控制步相位编码为 4 维 sin/cos 向量。"""
    angle1 = offset.float() * (2.0 * math.pi / 12.0)
    angle2 = offset.float() * (4.0 * math.pi / 12.0)
    return torch.stack((torch.sin(angle1), torch.cos(angle1), torch.sin(angle2), torch.cos(angle2)), dim=-1)


def _make_coord_grid(height: int, width: int) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height)
    xs = torch.linspace(-1.0, 1.0, width)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)  # (1, 2, H, W)


class SpatialSoftmaxPool2d(nn.Module):
    """保留二维空间期望坐标 (2C) 并拼接通道最大响应 (C)，总输出 3C 维。"""

    def __init__(self, height: int, width: int):
        super().__init__()
        grid = _make_coord_grid(height, width)  # (1, 2, H, W)
        self.register_buffer("pos_x", grid[:, 0].reshape(1, 1, height * width))
        self.register_buffer("pos_y", grid[:, 1].reshape(1, 1, height * width))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        flat = feat.float().reshape(b, c, h * w)
        attn = torch.softmax(flat, dim=-1)
        exp_x = (attn * self.pos_x).sum(dim=-1)
        exp_y = (attn * self.pos_y).sum(dim=-1)
        max_v = flat.max(dim=-1).values
        return torch.cat((exp_x, exp_y, max_v), dim=-1).to(feat.dtype)


class E008Fast(nn.Module):
    """严格 < 3.5 MB 片上空间保位快环：独立二维坐标编码腕部 14x14 与主视角 14x13 网格。"""

    def __init__(self, group: str):
        super().__init__()
        if group not in ("C2", "D2"):
            raise ValueError(f"E008 阶段 2 快环仅训练 C2（纯腕部）与 D2（双路空间网格），收到：{group}")
        self.group = group
        self.register_buffer("coord_112", _make_coord_grid(112, 112))
        self.register_buffer("coord_14x13", _make_coord_grid(14, 13))

        # 腕部 112x112x8 -> 56 -> 28 -> 14 -> 14 (96 通道) -> SpatialSoftmax+MaxPool (288 维)
        self.wrist_conv = nn.Sequential(
            nn.Conv2d(8, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=1, padding=1), nn.GroupNorm(8, 96), nn.SiLU(inplace=True),
        )
        self.wrist_pool = SpatialSoftmaxPool2d(14, 14)

        # 主视角潜参照 + 潜残差 + 坐标 (98x14x13) -> 48 通道 -> SpatialSoftmax+MaxPool (144 维)
        self.main_conv = nn.Sequential(
            nn.Conv2d(98, 48, 3, stride=1, padding=1), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
            nn.Conv2d(48, 48, 3, stride=1, padding=1), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
        )
        self.main_pool = SpatialSoftmaxPool2d(14, 13)

        self.wrist_ln = nn.LayerNorm(288)
        self.main_ln = nn.LayerNorm(144)
        self.lowdim_ln = nn.LayerNorm(27)

        self.mlp = nn.Sequential(
            nn.Linear(459, 384), nn.LayerNorm(384), nn.SiLU(inplace=True),
            nn.Linear(384, 384), nn.LayerNorm(384), nn.SiLU(inplace=True),
            nn.Linear(384, 192), nn.LayerNorm(192), nn.SiLU(inplace=True),
        )
        self.pose_head = nn.Linear(192, 6)
        self.grip_head = nn.Linear(192, 1)
        nn.init.zeros_(self.pose_head.weight)
        nn.init.zeros_(self.pose_head.bias)
        nn.init.zeros_(self.grip_head.weight)
        nn.init.zeros_(self.grip_head.bias)

    def forward(self, wrist_curr, wrist_prev, proprio, proprio_vel, base_action, offset, reference, residual):
        dtype = self.wrist_conv[0].weight.dtype
        b = wrist_curr.shape[0]
        curr = wrist_curr.to(dtype=dtype) * (2.0 / 255.0) - 1.0
        diff = (wrist_curr.to(dtype=dtype) - wrist_prev.to(dtype=dtype)) * (2.0 / 255.0)
        w_in = torch.cat((curr, diff, self.coord_112.to(dtype=dtype).expand(b, -1, -1, -1)), dim=1)
        w_feat = self.wrist_ln(self.wrist_pool(self.wrist_conv(w_in)))

        if self.group == "C2":
            m_feat = w_feat.new_zeros((b, 144))
        else:
            ref = reference.to(dtype=dtype)
            res = residual.to(dtype=dtype)
            m_in = torch.cat((ref, res, self.coord_14x13.to(dtype=dtype).expand(b, -1, -1, -1)), dim=1)
            m_feat = self.main_ln(self.main_pool(self.main_conv(m_in)))

        off_enc = encode_chunk_offset(offset).to(dtype=dtype)
        lowdim = torch.cat((
            proprio.to(dtype=dtype),
            proprio_vel.to(dtype=dtype).clamp(-0.5, 0.5),
            base_action.to(dtype=dtype),
            off_enc,
        ), dim=-1)
        lowdim_feat = self.lowdim_ln(lowdim)

        hidden = self.mlp(torch.cat((w_feat, m_feat, lowdim_feat), dim=-1))
        return self.pose_head(hidden), self.grip_head(hidden)


@torch.inference_mode()
def audit_onchip_bytes(model: E008Fast, device="cuda"):
    """按 BF16 实测片上总字节数：参数 + 峰值单步激活（相邻层双缓冲）+ 状态缓存。"""
    was_training = model.training
    bf16_model = E008Fast(model.group).to(device=device, dtype=torch.bfloat16).eval()
    bf16_model.load_state_dict({k: v.detach().to(device=device, dtype=torch.bfloat16) for k, v in model.state_dict().items()})
    weight_bytes = sum(p.numel() * p.element_size() for p in bf16_model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in bf16_model.buffers())

    peak_act = 0

    def hook(_module, inp, out):
        nonlocal peak_act
        inp_bytes = sum(t.numel() * t.element_size() for t in inp if isinstance(t, torch.Tensor))
        if isinstance(out, tuple):
            out_bytes = sum(t.numel() * t.element_size() for t in out if isinstance(t, torch.Tensor))
        else:
            out_bytes = out.numel() * out.element_size()
        peak_act = max(peak_act, inp_bytes + out_bytes)

    handles = [m.register_forward_hook(hook) for m in bf16_model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        w = torch.zeros((1, 3, 112, 112), dtype=torch.uint8, device=device)
        p = torch.zeros((1, 8), dtype=torch.float32, device=device)
        a = torch.zeros((1, 7), dtype=torch.float32, device=device)
        o = torch.zeros((1,), dtype=torch.long, device=device)
        z = torch.zeros((1, 48, 14, 13), dtype=torch.bfloat16, device=device)
        bf16_model(w, w, p, p, a, o, z, z)
    finally:
        for h in handles:
            h.remove()
    if was_training:
        model.train()

    # 状态缓存：上一帧 112x112x3 uint8 腕部图 + 上一步 8 维本体 + 主视角 reference & residual (48x14x13 bf16 x2)
    state_cache_bytes = (3 * 112 * 112) + (8 * 4) + (2 * 48 * 14 * 13 * 2)
    total_bytes = weight_bytes + buffer_bytes + peak_act + state_cache_bytes
    return dict(
        weight_bytes=weight_bytes,
        buffer_bytes=buffer_bytes,
        peak_activation_bytes=peak_act,
        state_cache_bytes=state_cache_bytes,
        total_bytes=total_bytes,
        total_mb=round(total_bytes / (1024 * 1024), 3),
        under_3_5_mb=total_bytes < int(3.5 * 1024 * 1024),
    )
