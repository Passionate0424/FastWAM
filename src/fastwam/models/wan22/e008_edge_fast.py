"""E008 阶段 3 边缘 GPU 大容量快环（<= 32 MB）：
- E8.E1：预训练 ResNet-18（去 maxpool 输出 7×7 网格）+ 2 层 Cross-Attention + 单步确定性 6D 位姿与先验锚定夹爪头
- E8.E2：E8.E1 主干 + 2 步确定性零初值微型 1D-DiT 流匹配 4 步短窗 6D 位姿头（滚动执行第 0 步）
"""

import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .e008_fast import _make_coord_grid, encode_chunk_offset


POSE_FM_SCALE = 0.1


class CrossAttentionBlock(nn.Module):
    """Pre-LN 交叉注意力 + 前馈块：用低维状态查询视觉空间网格 token。"""

    def __init__(self, d_model: int = 256, nhead: int = 8, ffn_dim: int = 512):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(inplace=True),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, query: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = self.q_norm(query)
        k = self.kv_norm(kv)
        attn_out, _ = self.attn(q, k, k, need_weights=False)
        query = query + attn_out
        query = query + self.ffn(self.ffn_norm(query))
        return query


class AdaLNDiTBlock1D(nn.Module):
    """微型 1D-DiT 块（AdaLN-Zero 调制），用于 4 步短窗位姿流匹配。"""

    def __init__(self, d_model: int = 256, nhead: int = 4, ffn_dim: int = 512):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(inplace=True),
            nn.Linear(ffn_dim, d_model),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).unsqueeze(1).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale1) + shift1
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + gate1 * attn_out
        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.ffn(h2)
        return x


class Micro1DDiTFlowHead(nn.Module):
    """2 步确定性零初值微型 1D-DiT 流匹配 4 步短窗 6D 位姿头。"""

    def __init__(self, d_model: int = 256, chunk_len: int = 4):
        super().__init__()
        self.chunk_len = chunk_len
        self.in_proj = nn.Linear(6 + 7, d_model)
        self.step_pos = nn.Parameter(torch.randn(1, chunk_len, d_model) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(16, d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([AdaLNDiTBlock1D(d_model, nhead=4, ffn_dim=512) for _ in range(2)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, 6)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _time_embed(t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1] -> 16-dim sin/cos
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), 8, device=t.device, dtype=torch.float32))
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1).to(t.dtype)

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor, base_chunk: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = cond + self.time_mlp(self._time_embed(t))
        h = self.in_proj(torch.cat((x_t, base_chunk), dim=-1)) + self.step_pos
        for block in self.blocks:
            h = block(h, c)
        return self.out_proj(self.out_norm(h))

    def sample_1step(self, base_chunk: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b = base_chunk.shape[0]
        dtype = cond.dtype
        z = torch.zeros((b, self.chunk_len, 6), device=cond.device, dtype=dtype)
        t0 = torch.zeros((b,), device=cond.device, dtype=dtype)
        v0 = self.predict_velocity(z, t0, base_chunk, cond)
        return v0 * POSE_FM_SCALE

    def sample_2step(self, base_chunk: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b = base_chunk.shape[0]
        dtype = cond.dtype
        z = torch.zeros((b, self.chunk_len, 6), device=cond.device, dtype=dtype)
        t0 = torch.zeros((b,), device=cond.device, dtype=dtype)
        v0 = self.predict_velocity(z, t0, base_chunk, cond)
        z = z + 0.5 * v0
        t1 = torch.full((b,), 0.5, device=cond.device, dtype=dtype)
        v1 = self.predict_velocity(z, t1, base_chunk, cond)
        z = z + 0.5 * v1
        return z * POSE_FM_SCALE


class DetMLPActionHead(nn.Module):
    """单次前向确定性 MLP 4 步短窗 6D 位姿头（替代 2 步欧拉流匹配头）。"""

    def __init__(self, d_model: int = 256, chunk_len: int = 4, hidden_dim: int = 512):
        super().__init__()
        self.chunk_len = int(chunk_len)
        in_dim = int(d_model) + self.chunk_len * 7
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, self.chunk_len * 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_chunk: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        dtype = cond.dtype
        bc_flat = base_chunk.to(device=cond.device, dtype=dtype).reshape(cond.shape[0], -1)
        out = self.net(torch.cat((cond, bc_flat), dim=-1))
        return out.view(cond.shape[0], self.chunk_len, 6) * POSE_FM_SCALE


class E008EdgeFast(nn.Module):
    """E008 阶段 3 边缘 GPU（<= 32 MB）快环：预训练 ResNet-18（去 maxpool）+ 2 层 Cross-Attention。"""

    def __init__(
        self,
        group: str,
        pretrained: bool = True,
        *,
        use_gain_head: bool = False,
        use_hist_proj: bool = False,
        hist_dim: int = 26,
        head_type: str = "flow",
    ):
        super().__init__()
        if group not in ("E1", "E2"):
            raise ValueError(f"E008 阶段 3 仅支持 E1 与 E2，收到：{group}")
        if head_type not in ("flow", "det_mlp"):
            raise ValueError(f"不支持的 head_type：{head_type}，可选 ('flow', 'det_mlp')")
        self.group = group
        self.use_gain_head = bool(use_gain_head)
        self.use_hist_proj = bool(use_hist_proj)
        self.hist_dim = int(hist_dim)
        self.head_type = str(head_type)

        self.register_buffer("coord_112", _make_coord_grid(112, 112))
        self.register_buffer("coord_14x13", _make_coord_grid(14, 13))
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        old_conv1 = backbone.conv1
        new_conv1 = nn.Conv2d(8, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv1.weight.zero_()
            new_conv1.weight[:, :3].copy_(old_conv1.weight)
        backbone.conv1 = new_conv1
        backbone.maxpool = nn.Identity()

        self.wrist_stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.wrist_layers = nn.Sequential(backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4)
        self.wrist_proj = nn.Linear(512, 256)
        self.wrist_pos = nn.Parameter(torch.randn(1, 49, 256) * 0.02)

        self.main_conv = nn.Sequential(
            nn.Conv2d(98, 128, 3, stride=1, padding=1), nn.GroupNorm(8, 128), nn.SiLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=1, padding=1), nn.GroupNorm(16, 256), nn.SiLU(inplace=True),
        )
        self.main_pos = nn.Parameter(torch.randn(1, 182, 256) * 0.02)

        self.lowdim_proj = nn.Sequential(
            nn.LayerNorm(27),
            nn.Linear(27, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 256),
        )
        self.cross_blocks = nn.ModuleList([CrossAttentionBlock(256, nhead=8, ffn_dim=512) for _ in range(2)])
        self.cond_norm = nn.LayerNorm(256)

        self.grip_head = nn.Linear(256, 1)
        nn.init.zeros_(self.grip_head.weight)
        nn.init.zeros_(self.grip_head.bias)

        if group == "E1":
            self.pose_head = nn.Linear(256, 6)
            nn.init.zeros_(self.pose_head.weight)
            nn.init.zeros_(self.pose_head.bias)
            self.flow_head = None
            self.det_head = None
        elif self.head_type == "det_mlp":
            self.pose_head = None
            self.flow_head = None
            self.det_head = DetMLPActionHead(d_model=256, chunk_len=4)
        else:
            self.pose_head = None
            self.flow_head = Micro1DDiTFlowHead(d_model=256, chunk_len=4)
            self.det_head = None

        if self.use_hist_proj:
            self.hist_proj = nn.Linear(self.hist_dim, 256)
            nn.init.zeros_(self.hist_proj.weight)
            nn.init.zeros_(self.hist_proj.bias)
        else:
            self.hist_proj = None

        if self.use_gain_head:
            # 输入：[cond (256), chunk_offset sin/cos (4), score_main_norm (1), score_wrist_norm (1)]
            # 不含手写阈值公式，阶段 4 RL 可自由学习非线性门控与方向组合。
            self.gain_head = nn.Sequential(
                nn.Linear(256 + 4 + 2, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.gain_head[2].bias)
        else:
            self.gain_head = None

    def encode_gain(self, cond: torch.Tensor, offset: torch.Tensor, score_main: torch.Tensor, score_wrist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (gain_alpha ∈ (0,1), gain_logit)，形状均为 (B,)。"""
        if self.gain_head is None:
            ones = torch.ones((cond.shape[0],), device=cond.device, dtype=cond.dtype)
            return ones, torch.full_like(ones, 10.0)
        dtype = cond.dtype
        off_enc = encode_chunk_offset(offset).to(device=cond.device, dtype=dtype)
        sm = score_main.to(device=cond.device, dtype=dtype).clamp(0.0, 20.0) / 5.0 - 1.0
        sw = score_wrist.to(device=cond.device, dtype=dtype).clamp(0.0, 20.0) / 5.0 - 1.0
        gain_in = torch.cat((cond, off_enc, sm.unsqueeze(-1), sw.unsqueeze(-1)), dim=-1)
        logit = self.gain_head(gain_in).squeeze(-1)
        return torch.sigmoid(logit), logit

    def encode_context(self, wrist_curr, wrist_prev, proprio, proprio_vel, base_action, offset, reference, residual,
                       hist_feat=None):
        dtype = self.wrist_proj.weight.dtype
        b = wrist_curr.shape[0]
        mean = self.im_mean.to(dtype=dtype)
        std = self.im_std.to(dtype=dtype)
        curr = (wrist_curr.to(dtype=dtype) * (1.0 / 255.0) - mean) / std
        diff = (wrist_curr.to(dtype=dtype) - wrist_prev.to(dtype=dtype)) * (1.0 / 255.0) / std
        w_in = torch.cat((curr, diff, self.coord_112.to(dtype=dtype).expand(b, -1, -1, -1)), dim=1)
        w_map = self.wrist_layers(self.wrist_stem(w_in))  # (B, 512, 7, 7)
        w_tok = self.wrist_proj(w_map.flatten(2).transpose(1, 2)) + self.wrist_pos  # (B, 49, 256)

        m_in = torch.cat((reference.to(dtype=dtype), residual.to(dtype=dtype),
                          self.coord_14x13.to(dtype=dtype).expand(b, -1, -1, -1)), dim=1)
        m_map = self.main_conv(m_in)  # (B, 256, 14, 13)
        m_tok = m_map.flatten(2).transpose(1, 2) + self.main_pos  # (B, 182, 256)

        kv = torch.cat((w_tok, m_tok), dim=1)  # (B, 231, 256)
        off_enc = encode_chunk_offset(offset).to(dtype=dtype)
        lowdim = torch.cat((
            proprio.to(dtype=dtype),
            proprio_vel.to(dtype=dtype).clamp(-0.5, 0.5),
            base_action.to(dtype=dtype),
            off_enc,
        ), dim=-1)
        q_vec = self.lowdim_proj(lowdim)
        if self.hist_proj is not None and hist_feat is not None:
            q_vec = q_vec + self.hist_proj(hist_feat.to(device=q_vec.device, dtype=dtype))
        q = q_vec.unsqueeze(1)  # (B, 1, 256)
        for block in self.cross_blocks:
            q = block(q, kv)
        return self.cond_norm(q[:, 0])

    def predict_pose_chunk(self, base_chunk: torch.Tensor, cond: torch.Tensor, flow_steps: int = 2) -> torch.Tensor:
        """统一输出 (B, 4, 6) 门控前位姿修正（兼容 flow 与 det_mlp；flow 支持 1/2 步求解）。"""
        bc = base_chunk.to(device=cond.device, dtype=cond.dtype)
        if self.det_head is not None:
            return self.det_head(bc, cond)
        if self.flow_head is not None:
            if int(flow_steps) == 1:
                return self.flow_head.sample_1step(bc, cond)
            if int(flow_steps) == 2:
                return self.flow_head.sample_2step(bc, cond)
            raise ValueError(f"不支持的 flow_steps：{flow_steps}，仅支持 (1, 2)")
        raise RuntimeError(f"当前模型（group={self.group}, head_type={self.head_type}）缺少 4 步位姿动作头")

    def forward(self, wrist_curr, wrist_prev, proprio, proprio_vel, base_action, offset, reference, residual,
                base_chunk=None, score_main=None, score_wrist=None, hist_feat=None):
        cond = self.encode_context(
            wrist_curr, wrist_prev, proprio, proprio_vel, base_action, offset, reference, residual,
            hist_feat=hist_feat,
        )
        grip_delta = self.grip_head(cond)
        if self.group == "E1":
            pose_out = self.pose_head(cond)
            if self.use_gain_head and score_main is not None and score_wrist is not None:
                alpha, _ = self.encode_gain(cond, offset, score_main, score_wrist)
                pose_out = pose_out * alpha.unsqueeze(-1)
            return pose_out, grip_delta
        if base_chunk is None:
            raise ValueError("E8.E2 推理需要提供 (B, 4, 7) 的 base_chunk。")
        pose_chunk = self.predict_pose_chunk(base_chunk, cond)
        if self.use_gain_head and score_main is not None and score_wrist is not None:
            alpha, _ = self.encode_gain(cond, offset, score_main, score_wrist)
            pose_chunk = pose_chunk * alpha.view(-1, 1, 1)
        return pose_chunk, grip_delta


@torch.inference_mode()
def audit_edge_bytes(model: E008EdgeFast, device="cuda"):
    """按 BF16 实测边缘 GPU 权重 + 缓冲 + 单步峰值激活 + 状态缓存总字节数（目标 <= 32 MB）。"""
    bf16_model = E008EdgeFast(
        model.group,
        pretrained=False,
        use_gain_head=model.use_gain_head,
        use_hist_proj=model.use_hist_proj,
        hist_dim=model.hist_dim,
        head_type=model.head_type,
    ).to(device=device, dtype=torch.bfloat16).eval()
    bf16_model.load_state_dict({
        k: (v.detach().to(device=device, dtype=torch.bfloat16) if v.is_floating_point() else v.detach().to(device=device))
        for k, v in model.state_dict().items()
    })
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
        ac = torch.zeros((1, 4, 7), dtype=torch.float32, device=device)
        o = torch.zeros((1,), dtype=torch.long, device=device)
        z = torch.zeros((1, 48, 14, 13), dtype=torch.bfloat16, device=device)
        sm = torch.zeros((1,), dtype=torch.float32, device=device) if model.use_gain_head else None
        sw = torch.zeros((1,), dtype=torch.float32, device=device) if model.use_gain_head else None
        hf = torch.zeros((1, model.hist_dim), dtype=torch.float32, device=device) if model.use_hist_proj else None
        bf16_model(w, w, p, p, a, o, z, z, base_chunk=ac if model.group == "E2" else None,
                   score_main=sm, score_wrist=sw, hist_feat=hf)
    finally:
        for h in handles:
            h.remove()

    state_cache_bytes = (3 * 112 * 112) + (8 * 4) + (2 * 48 * 14 * 13 * 2)
    if model.use_hist_proj:
        state_cache_bytes += model.hist_dim * 4
    if model.use_gain_head:
        state_cache_bytes += 2 * 4
    total_bytes = weight_bytes + buffer_bytes + peak_act + state_cache_bytes
    return dict(
        weight_bytes=weight_bytes,
        buffer_bytes=buffer_bytes,
        peak_activation_bytes=peak_act,
        state_cache_bytes=state_cache_bytes,
        total_bytes=total_bytes,
        total_mb=round(total_bytes / (1024 * 1024), 3),
        under_32_mb=total_bytes <= int(32 * 1024 * 1024),
    )
