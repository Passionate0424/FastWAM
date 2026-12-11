"""E014 纯本体双头自运动门控网络与流场一致性解耦原语。

供阶段 1 离线验证、全量流场缓存导出、阶段 2 慢环训练与在线推理四端共享，
保证训练与推理逐元素一致。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE_TO_ID = {name: idx for idx, name in enumerate(SUITES)}


class _ProprioToMap(nn.Module):
    """纯本体向量 -> 空间特征图（严禁接收任何图像特征）。"""

    def __init__(self, in_dim: int, out_channels: int, out_hw: int = 56):
        super().__init__()
        if out_hw not in (14, 56):
            raise ValueError(f"仅支持 out_hw=14 或 56，收到 {out_hw}。")
        self.out_hw = out_hw
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 512),
            nn.SiLU(),
            nn.Linear(512, 64 * 7 * 7),
            nn.SiLU(),
        )
        if out_hw == 56:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
                nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(8, 32),
                nn.SiLU(),
                nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(4, 16),
                nn.SiLU(),
                nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
            )
        else:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
                nn.Conv2d(48, out_channels, kernel_size=3, padding=1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp(x).unflatten(1, (64, 7, 7))
        return self.decoder(h)


class EgoMotionNet(nn.Module):
    """免外参纯本体双头自运动网络：速度头 ψ_vel + 单帧静态臂位头 M_arm(s)。"""

    def __init__(self, state_dim: int = 8, num_suites: int = 4, out_hw: int = 56, out_channels: int = 2):
        super().__init__()
        self.state_dim = state_dim
        self.num_suites = num_suites
        self.out_hw = out_hw
        self.out_channels = out_channels
        # 速度头输入: [s_{m-1}, Δs_m, Δs_{m-1}, suite_onehot]
        self.vel_head = _ProprioToMap(3 * state_dim + num_suites, out_channels, out_hw=out_hw)
        # 静态臂位头输入: 仅单帧静态本体 [s_m, suite_onehot]，严禁输入 Δs 与图像
        self.arm_head = _ProprioToMap(state_dim + num_suites, 1, out_hw=out_hw)

    def predict_ego_flow(
        self,
        s_prev: torch.Tensor,
        ds_curr: torch.Tensor,
        ds_prev: torch.Tensor,
        suite_id: torch.Tensor,
    ) -> torch.Tensor:
        suite_oh = F.one_hot(suite_id.long(), num_classes=self.num_suites).to(dtype=s_prev.dtype)
        vel_in = torch.cat((s_prev, ds_curr, ds_prev, suite_oh), dim=-1)
        return self.vel_head(vel_in)

    def predict_arm_logits(self, s_curr: torch.Tensor, suite_id: torch.Tensor) -> torch.Tensor:
        suite_oh = F.one_hot(suite_id.long(), num_classes=self.num_suites).to(dtype=s_curr.dtype)
        arm_in = torch.cat((s_curr, suite_oh), dim=-1)
        return self.arm_head(arm_in)

    def predict_arm_mask(self, s_curr: torch.Tensor, suite_id: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.predict_arm_logits(s_curr, suite_id))


class NoSuiteEgoMotionNet(nn.Module):
    """根据本体状态和历史增量估计机械臂光流与当前掩码。"""

    def __init__(self, state_dim: int = 8, out_hw: int = 56, out_channels: int = 2):
        super().__init__()
        self.vel_head = _ProprioToMap(3 * state_dim, out_channels, out_hw=out_hw)
        self.arm_head = _ProprioToMap(state_dim, 1, out_hw=out_hw)

    def predict_ego_flow(self, s_prev: torch.Tensor, ds_curr: torch.Tensor, ds_prev: torch.Tensor) -> torch.Tensor:
        return self.vel_head(torch.cat((s_prev, ds_curr, ds_prev), dim=-1))

    def predict_arm_logits(self, s_curr: torch.Tensor) -> torch.Tensor:
        return self.arm_head(s_curr)

    def predict_arm_mask(self, s_curr: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.predict_arm_logits(s_curr))


def flow_consistency_gate(
    u_obs: torch.Tensor,
    u_ego: torch.Tensor,
    m_arm: torch.Tensor,
    sigma: float = 2.0,
    rel_alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """相对尺度自适应流场一致性门控：高速臂区按自运动幅值放宽容差，静止区保持紧阈值防误吞小目标。"""
    diff_sq = (u_obs - u_ego).square().sum(dim=1, keepdim=True)
    ego_mag = u_ego.norm(dim=1, keepdim=True)
    sigma_eff = sigma + rel_alpha * ego_mag
    consistency = torch.exp(-diff_sq / (2.0 * sigma_eff * sigma_eff))
    g_exo = 1.0 - m_arm * consistency
    return g_exo * u_obs, g_exo


def build_arm_pseudo_label(
    u_obs: torch.Tensor,
    u_ego: torch.Tensor,
    ds_curr: torch.Tensor,
    *,
    eps_s: float = 0.015,
    min_tau: float = 0.35,
    delta_u: float = 1.5,
    rel_tol: float = 0.6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """仅在机械臂运动帧按绝对自运动阈值 + 相对一致性 + 5x5 闭运算生成高召回静态臂位伪标签。"""
    with torch.no_grad():
        moving = ds_curr.norm(dim=-1) > eps_s
        ego_mag = u_ego.norm(dim=1, keepdim=True)
        obs_err = (u_obs - u_ego).norm(dim=1, keepdim=True)
        raw = ((ego_mag > min_tau) & (obs_err < delta_u + rel_tol * ego_mag)).float()
        # 5x5 形态学闭运算（膨胀后腐蚀）完整补齐近端大臂与随动阴影空洞
        dilated = F.max_pool2d(raw, kernel_size=5, stride=1, padding=2)
        closed = -F.max_pool2d(-dilated, kernel_size=5, stride=1, padding=2)
    return closed, moving


def pool_flow_to_14x14(flow_56: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """将 56x56 流场按能量加权池化对齐至主视角 14x14 潜槽网格。"""
    if flow_56.shape[-2:] == (14, 14):
        return flow_56
    if flow_56.shape[-2:] != (56, 56):
        flow_56 = F.interpolate(flow_56, size=(56, 56), mode="bilinear", align_corners=False)
    b, c, _, _ = flow_56.shape
    blocks = flow_56.unfold(2, 4, 4).unfold(3, 4, 4)  # (B, C, 14, 14, 4, 4)
    blocks = blocks.reshape(b, c, 14, 14, 16)
    mag = blocks.norm(dim=1, keepdim=True) + eps  # (B, 1, 14, 14, 16)
    weights = mag / mag.sum(dim=-1, keepdim=True)
    return (blocks * weights).sum(dim=-1)


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float = 2.0) -> torch.Tensor:
    pw = logits.new_tensor(pos_weight)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-5
    dice = 1.0 - (2.0 * inter + 1e-5) / denom
    return bce + dice.mean()
