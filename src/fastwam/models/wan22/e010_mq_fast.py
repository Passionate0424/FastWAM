"""E010 边缘快环新架构（<= 32 MiB）：Step-Anchored MQ-Flow。
在 E008EdgeFast("E2") 基础上以近零增参（~+0.08 MiB → 29.28 MiB）打破单 Query 瓶颈：
1. 将单 Query 扩为 4 个步级位姿 Query + 1 个独立夹爪 Query（复用 2 层 CrossAttentionBlock，0 增参）；
2. 1D-DiT 的 AdaLN-Zero 改为接收步级视觉条件 (B, 4, 256)（0 增参）；
3. 从 ResNet-18 layer3 (14×14) 提取 32 组 Spatial Soft-Argmax 亚像素关键点，经 LayerNorm + 零初始化投影注入第 0 步位姿 Query 与夹爪 Query。
全部新增投影零初始化，加载 E9.M2 权重后第 0 步与 E9.M2 数学等价。
"""

import torch
from torch import nn
import torch.nn.functional as F

from .e008_edge_fast import E008EdgeFast, POSE_FM_SCALE
from .e008_fast import _make_coord_grid, encode_chunk_offset


class E010StepMQFast(E008EdgeFast):
    """Step-Anchored Multi-Query Flow Matching 边缘快环（严格 <= 32 MiB）。"""

    def __init__(self, pretrained: bool = False):
        super().__init__(group="E2", pretrained=pretrained)

        # 14×14 空间坐标网，用于 layer3 亚像素 Spatial Soft-Argmax
        self.register_buffer("coord_14x14", _make_coord_grid(14, 14))

        # 零初始化步级与夹爪 Query 偏置（第 0 步严格退化为 E008EdgeFast("E2")）
        self.base_step_proj = nn.Linear(7, 256)
        nn.init.zeros_(self.base_step_proj.weight)
        nn.init.zeros_(self.base_step_proj.bias)
        self.step_q_pos = nn.Parameter(torch.zeros(1, 4, 256))
        self.grip_q_pos = nn.Parameter(torch.zeros(1, 1, 256))

        # 腕部 layer3 (256, 14, 14) 亚像素关键点瓶颈（LayerNorm 对齐尺度 + 零初始化注入）
        self.kp_conv = nn.Conv2d(256, 32, kernel_size=1)
        self.kp_norm = nn.LayerNorm(96)
        self.kp_proj = nn.Linear(96, 256)
        nn.init.zeros_(self.kp_proj.weight)
        nn.init.zeros_(self.kp_proj.bias)

    NEW_MQ_KEYS = frozenset({
        "coord_14x14",
        "base_step_proj.weight", "base_step_proj.bias",
        "step_q_pos", "grip_q_pos",
        "kp_conv.weight", "kp_conv.bias",
        "kp_norm.weight", "kp_norm.bias",
        "kp_proj.weight", "kp_proj.bias",
    })

    def load_from_e008_checkpoint(self, state_dict: dict):
        """从 E8.E2 / E9.M2 权重热启动：强断言基础键 1-to-1 完整对齐，新增分支保持零初始化。"""
        own = self.state_dict()
        expected_base = set(own.keys()) - self.NEW_MQ_KEYS
        if set(state_dict.keys()) != expected_base:
            extra = sorted(set(state_dict.keys()) - expected_base)[:5]
            missing = sorted(expected_base - set(state_dict.keys()))[:5]
            raise ValueError(f"E008 检查点键集合不匹配：extra={extra}, missing={missing}")
        new_state = dict(own)
        for k, v in state_dict.items():
            new_state[k] = v.to(dtype=own[k].dtype) if v.is_floating_point() else v
        self.load_state_dict(new_state, strict=True)

    def _extract_subpixel_kp(self, h3: torch.Tensor) -> torch.Tensor:
        """从 layer3 特征 (B, 256, 14, 14) 提取 32 组 (x, y, peak) 亚像素关键点并映射至 256 维。"""
        dtype = h3.dtype
        logits = self.kp_conv(h3).float()  # (B, 32, 14, 14)
        b, c, h, w = logits.shape
        flat = logits.view(b, c, h * w)
        probs = F.softmax(flat, dim=-1).view(b, c, h, w)
        grid = self.coord_14x14.float()  # (1, 2, 14, 14)
        exp_x = (probs * grid[:, 0:1]).sum(dim=(-2, -1))  # (B, 32)
        exp_y = (probs * grid[:, 1:2]).sum(dim=(-2, -1))  # (B, 32)
        peak = flat.max(dim=-1).values  # (B, 32)
        kp_feat = torch.cat((exp_x, exp_y, peak), dim=-1).to(dtype=dtype)  # (B, 96)
        return self.kp_proj(self.kp_norm(kp_feat))  # (B, 256)

    def encode_step_context(
        self, wrist_curr, wrist_prev, proprio, proprio_vel, base_action, offset, reference, residual, base_chunk,
    ):
        """返回步级位姿条件 (B, 4, 256) 与独立夹爪条件 (B, 256)。"""
        dtype = self.wrist_proj.weight.dtype
        b = wrist_curr.shape[0]
        mean = self.im_mean.to(dtype=dtype)
        std = self.im_std.to(dtype=dtype)
        curr = (wrist_curr.to(dtype=dtype) * (1.0 / 255.0) - mean) / std
        diff = (wrist_curr.to(dtype=dtype) - wrist_prev.to(dtype=dtype)) * (1.0 / 255.0) / std
        w_in = torch.cat((curr, diff, self.coord_112.to(dtype=dtype).expand(b, -1, -1, -1)), dim=1)
        h3 = self.wrist_layers[:3](self.wrist_stem(w_in))  # (B, 256, 14, 14)
        w_map = self.wrist_layers[3](h3)                   # (B, 512, 7, 7)
        w_tok = self.wrist_proj(w_map.flatten(2).transpose(1, 2)) + self.wrist_pos  # (B, 49, 256)
        kp_emb = self._extract_subpixel_kp(h3)             # (B, 256)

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
        q_base = self.lowdim_proj(lowdim).unsqueeze(1)  # (B, 1, 256)

        # 构造 4 个步级位姿 Query + 1 个独立夹爪 Query；第 0 步位姿与夹爪注入亚像素关键点
        q_pose = q_base.expand(-1, 4, -1) + self.base_step_proj(base_chunk.to(dtype=dtype)) + self.step_q_pos
        kp_zero = torch.zeros_like(kp_emb)
        kp_pose_add = torch.stack((kp_emb, kp_zero, kp_zero, kp_zero), dim=1)  # 仅注入第 0 步近场抓握 Query
        q_pose = q_pose + kp_pose_add
        q_grip = q_base + self.grip_q_pos + kp_emb.unsqueeze(1)
        q = torch.cat((q_pose, q_grip), dim=1)  # (B, 5, 256)

        for block in self.cross_blocks:
            q = block(q, kv)
        q = self.cond_norm(q)
        return q[:, :4], q[:, 4]

    def predict_velocity_steps(
        self, x_t: torch.Tensor, t: torch.Tensor, base_chunk: torch.Tensor, cond_steps: torch.Tensor,
    ) -> torch.Tensor:
        """步级 AdaLN-Zero 调制 1D-DiT（0 增参）：cond_steps 形状 (B, 4, 256)。"""
        fh = self.flow_head
        t_emb = fh.time_mlp(fh._time_embed(t)).unsqueeze(1)  # (B, 1, 256)
        c = cond_steps + t_emb  # (B, 4, 256)
        h = fh.in_proj(torch.cat((x_t, base_chunk), dim=-1)) + fh.step_pos
        for block in fh.blocks:
            shift1, scale1, gate1, shift2, scale2, gate2 = block.ada(c).chunk(6, dim=-1)
            h1 = block.norm1(h) * (1.0 + scale1) + shift1
            attn_out, _ = block.attn(h1, h1, h1, need_weights=False)
            h = h + gate1 * attn_out
            h2 = block.norm2(h) * (1.0 + scale2) + shift2
            h = h + gate2 * block.ffn(h2)
        return fh.out_proj(fh.out_norm(h))

    def sample_2step_steps(self, base_chunk: torch.Tensor, cond_steps: torch.Tensor) -> torch.Tensor:
        b = base_chunk.shape[0]
        dtype = cond_steps.dtype
        z = torch.zeros((b, 4, 6), device=cond_steps.device, dtype=dtype)
        t0 = torch.zeros((b,), device=cond_steps.device, dtype=dtype)
        v0 = self.predict_velocity_steps(z, t0, base_chunk, cond_steps)
        z = z + 0.5 * v0
        t1 = torch.full((b,), 0.5, device=cond_steps.device, dtype=dtype)
        v1 = self.predict_velocity_steps(z, t1, base_chunk, cond_steps)
        z = z + 0.5 * v1
        return z * POSE_FM_SCALE

    def forward(
        self, wrist_curr, wrist_prev, proprio, proprio_vel, base_action, offset, reference, residual,
        base_chunk=None,
    ):
        if base_chunk is None:
            raise ValueError("E010StepMQFast 需要提供 (B, 4, 7) 的 base_chunk。")
        cond_steps, cond_grip = self.encode_step_context(
            wrist_curr, wrist_prev, proprio, proprio_vel, base_action, offset, reference, residual, base_chunk,
        )
        grip_delta = self.grip_head(cond_grip)
        pose_chunk = self.sample_2step_steps(base_chunk.to(dtype=cond_steps.dtype), cond_steps)
        return pose_chunk, grip_delta


@torch.inference_mode()
def audit_mq_bytes(model: E010StepMQFast, device="cuda"):
    """按 BF16 实测 E010StepMQFast 边缘 GPU 总字节数（目标 <= 32 MiB）。"""
    bf16_model = E010StepMQFast(pretrained=False).to(device=device, dtype=torch.bfloat16).eval()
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
        out_bytes = (
            sum(t.numel() * t.element_size() for t in out if isinstance(t, torch.Tensor))
            if isinstance(out, tuple) else out.numel() * out.element_size()
        )
        peak_act = max(peak_act, inp_bytes + out_bytes)

    handles = [m.register_forward_hook(hook) for m in bf16_model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        w = torch.zeros((1, 3, 112, 112), dtype=torch.uint8, device=device)
        p = torch.zeros((1, 8), dtype=torch.float32, device=device)
        a = torch.zeros((1, 7), dtype=torch.float32, device=device)
        ac = torch.zeros((1, 4, 7), dtype=torch.float32, device=device)
        o = torch.zeros((1,), dtype=torch.long, device=device)
        z = torch.zeros((1, 48, 14, 13), dtype=torch.bfloat16, device=device)
        bf16_model(w, w, p, p, a, o, z, z, base_chunk=ac)
    finally:
        for h in handles:
            h.remove()

    state_cache_bytes = (3 * 112 * 112) + (8 * 4) + (2 * 48 * 14 * 13 * 2)
    total_bytes = weight_bytes + buffer_bytes + peak_act + state_cache_bytes
    return dict(
        weight_bytes=weight_bytes,
        buffer_bytes=buffer_bytes,
        peak_activation_bytes=peak_act,
        state_cache_bytes=state_cache_bytes,
        total_bytes=total_bytes,
        total_mb=round(total_bytes / (1024 ** 2), 3),
        under_32_mb=total_bytes <= 32 * 1024 * 1024,
    )
