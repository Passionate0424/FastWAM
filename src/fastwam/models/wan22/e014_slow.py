"""E014 阶段 2 慢环模型：固定 17-token 免掩码外源速度单向注入 + KV 隔离 + 未来外源加权损失。"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn
from torch.utils.checkpoint import checkpoint

from fastwam.datasets.lerobot.e006_dataset import FUTURE_SLOTS

from .e006_slow import E006Slow, LoRALinear
from .wan_video_dit import flash_attention

# group -> (use_exo, use_raw_flow, mix_fm2)
E014_GROUPS = {
    "M0_W": (False, False, False),
    "M1_W": (True, False, False),
    "M2_W": (True, True, False),
    "M1_FM2": (True, False, True),
}


class ExoTokenEncoder(nn.Module):
    """将主视角 14x14 外源速度场编码为固定 17 个 token（Top-16 软门控 + 1 可学习 null_sink）。

    屏蔽第 13 列拼接接缝；采用固定长度输出以兼容 torch.compile(fullgraph=True, dynamic=False)
    并避免静止帧全 False 掩码触发 softmax NaN。
    """

    def __init__(self, hidden_dim: int, topk: int = 16, tau: float = 0.35, beta: float = 0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.topk = topk
        self.tau = tau
        self.beta = beta
        ys = torch.linspace(-1.0, 1.0, 14)
        xs = torch.linspace(-1.0, 1.0, 14)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(-1), persistent=False)
        self.register_buffer("grid_y", grid_y.reshape(-1), persistent=False)
        seam_mask = torch.zeros((14, 14), dtype=torch.bool)
        seam_mask[:, 13] = True
        self.register_buffer("seam_mask", seam_mask.reshape(-1), persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(5, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.null_sink = nn.Parameter(torch.randn(1, 1, 256) * 0.02)
        self.k_proj = nn.Linear(256, hidden_dim, bias=False)
        self.v_proj = nn.Linear(256, hidden_dim, bias=False)
        self.k_norm = nn.LayerNorm(hidden_dim)
        self.v_norm = nn.LayerNorm(hidden_dim)

    def forward(self, flow_14: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """flow_14: (B, 2, 14, 14) -> ek, ev: (B, 17, hidden_dim)。"""
        b = flow_14.shape[0]
        dtype = self.k_proj.weight.dtype
        fl = flow_14.float()
        ux = fl[:, 0].reshape(b, 196)
        uy = fl[:, 1].reshape(b, 196)
        mag = torch.sqrt(ux * ux + uy * uy + 1e-8)
        score = mag.masked_fill(self.seam_mask.unsqueeze(0), -1e4)
        _, idx = torch.topk(score, k=self.topk, dim=1)

        sel_ux = ux.gather(1, idx)
        sel_uy = uy.gather(1, idx)
        sel_m = mag.gather(1, idx)
        sel_x = self.grid_x.unsqueeze(0).expand(b, -1).gather(1, idx)
        sel_y = self.grid_y.unsqueeze(0).expand(b, -1).gather(1, idx)

        gate_w = torch.sigmoid((sel_m - self.tau) / self.beta).unsqueeze(-1)
        feat = torch.stack((sel_ux, sel_uy, sel_x, sel_y, sel_m), dim=-1) * gate_w
        tokens = self.mlp(feat.to(dtype=dtype))
        sink = self.null_sink.to(dtype=dtype).expand(b, -1, -1)
        all_tokens = torch.cat((tokens, sink), dim=1)  # (B, 17, 256)
        ek = self.k_norm(self.k_proj(all_tokens))
        ev = self.v_norm(self.v_proj(all_tokens))
        return ek, ev


def compute_future_exo_weights(
    exo_fut: torch.Tensor,
    exo_fut_prev: torch.Tensor,
    tau: float = 0.35,
    boost: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算未来槽真值外源加权图 W_{m+k} (B, 4, 14, 28) 及左半活跃区 ROI 掩码。"""
    b, f = exo_fut.shape[:2]
    mag_fut = exo_fut.float().norm(dim=2)  # (B, 4, 14, 14)
    mag_prev = exo_fut_prev.float().norm(dim=2)
    active = ((mag_fut > tau) | (mag_prev > tau)).float()
    active[..., 13] = 0.0  # 屏蔽第 13 列拼接接缝
    dilated = F.max_pool2d(active.reshape(b * f, 1, 14, 14), kernel_size=3, stride=1, padding=1)
    dilated = dilated.reshape(b, f, 14, 14)
    dilated[..., 13] = 0.0

    w_main = 1.0 + boost * dilated
    w_wrist = torch.ones_like(w_main)
    w_full = torch.cat((w_main, w_wrist), dim=-1)  # (B, 4, 14, 28)
    w_norm = w_full / w_full.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    roi_mask = torch.cat((dilated > 0.5, torch.zeros_like(w_wrist, dtype=torch.bool)), dim=-1)
    return w_norm, roi_mask


class E014Slow(E006Slow):
    """E014 慢环：继承 E006Slow(A0) 架构，新增单向无掩码外源速度注入与未来外源加权损失。"""

    def __init__(self, base, e014_group: str):
        if e014_group not in E014_GROUPS:
            raise ValueError(f"不支持的 E014 组别：{e014_group}")
        super().__init__(base, "A0")
        self.e014_group = e014_group
        self.use_exo, self.use_raw_flow, self.mix_fm2 = E014_GROUPS[e014_group]
        self.prefill_layer = self._prefill_layer_exo
        self.action_layer = self._action_layer

        if self.use_exo:
            hidden_dim = base.video_expert.hidden_dim
            device = base.device
            dtype = base.torch_dtype
            self.exo_encoder = ExoTokenEncoder(hidden_dim).to(device=device, dtype=dtype)
            for block in base.video_expert.blocks:
                block.exo_gate = nn.Parameter(block.modulation.new_zeros(()))
        else:
            self.exo_encoder = None

    def _video_attention_exo(self, block, video_parts, video_mask, history, exo_kv=None):
        vq, vk, vv = video_parts[:3]
        heads = self.base.mot.num_heads
        main = flash_attention(vq, vk, vv, heads, video_mask)
        if exo_kv is None:
            return main
        ek, ev = exo_kv
        future = main[:, history:]
        query = vq[:, history:]
        future = future + block.exo_gate * flash_attention(query, ek, ev, heads)
        return torch.cat((main[:, :history], future), dim=1)

    def _joint_layer_exo(self, video_block, action_block, video, action, masks, history, exo_kv, detach_future_kv: bool):
        vx, vf, vt, vc, vm = video
        ax, af, at, ac, am = action
        video_mask, action_mask = masks
        mot = self.base.mot
        vp = mot._build_expert_attention_io(self.base.video_expert, video_block, vx, vf, vt)
        ap = mot._build_expert_attention_io(self.base.action_expert, action_block, ax, af, at)
        vk, vv = vp[1:3]
        aq, ak, av = ap[:3]
        video_mixed = self._video_attention_exo(video_block, vp, video_mask, history, exo_kv)
        if detach_future_kv:
            vk_act = torch.cat((vk[:, :history], vk[:, history:].detach()), dim=1)
            vv_act = torch.cat((vv[:, :history], vv[:, history:].detach()), dim=1)
        else:
            vk_act, vv_act = vk, vv
        action_mixed = flash_attention(aq, torch.cat((vk_act, ak), dim=1), torch.cat((vv_act, av), dim=1), mot.num_heads, action_mask)
        return (
            self._post_block(video_block, vp, video_mixed, vc, vm),
            self._post_block(action_block, ap, action_mixed, ac, am),
        )

    def _joint_exo(self, video, action, clean, exo_kv, *, detach_future_kv: bool = False):
        vx, vf, vt, vc, vm = video[:5]
        ax, af, at, ac, am = action
        embeddings, history_tokens, h, fw = video[5:]
        masks = self._attention_mask(history_tokens, vx.shape[1], clean)
        for vb, ab in zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True):
            layer = partial(self._joint_layer_exo, vb, ab, detach_future_kv=detach_future_kv)
            inputs = ((vx, vf, vt, vc, vm), (ax, af, at, ac, am), masks, history_tokens, exo_kv)
            vx, ax = checkpoint(layer, *inputs, use_reentrant=False) if self.training else layer(*inputs)
        return self.base.video_expert.post(vx[:, history_tokens:], embeddings, FUTURE_SLOTS, h, fw), self.base.action_expert.post(ax)

    def forward(self, batch, state_normalizer=None, *, zero_baseline=False, detach_future_kv: bool = False):
        device, dtype = self.base.device, self.base.torch_dtype
        history = batch["history"].to(device, dtype=dtype, non_blocking=True)
        future = batch["future"].to(device, dtype=dtype, non_blocking=True)
        action = batch["action"].to(device, dtype=dtype, non_blocking=True)
        exo_fut = batch["exo_fut"].to(device, non_blocking=True)
        exo_fut_prev = batch["exo_fut_prev"].to(device, non_blocking=True)
        w_map, roi_mask = compute_future_exo_weights(exo_fut, exo_fut_prev)

        size = len(history)
        context, context_mask = self.base._append_proprio_to_context(
            batch["context"].to(device, dtype=dtype, non_blocking=True),
            batch["context_mask"].to(device, non_blocking=True),
            batch["proprio"],
        )

        video_sched, action_sched = self.base.train_video_scheduler, self.base.train_action_scheduler
        if self.mix_fm2:
            tv_rand = video_sched.sample_training_t(size, device, dtype)
            half = size // 2
            tv = torch.cat((torch.full((half,), float(video_sched.num_train_timesteps), device=device, dtype=dtype), tv_rand[half:]))
            tv = tv[torch.randperm(size, device=device)]
        else:
            tv = torch.full((size,), float(video_sched.num_train_timesteps), device=device, dtype=dtype)

        ta = action_sched.sample_training_t(size, device, dtype)
        ta[:min(4, size)] = action_sched.num_train_timesteps
        video_noise, action_noise = torch.randn_like(future), torch.randn_like(action)
        clean = torch.zeros((size, action.shape[1]), dtype=torch.bool, device=device)
        video_target = video_sched.training_target(future, video_noise, tv).float()
        action_target = action_sched.training_target(action, action_noise, ta).float()

        if zero_baseline:
            video_error = video_target.square().mean(dim=1)  # (B, 4, 14, 28)
            action_error = action_target.square().mean(dim=2)
        else:
            noisy_video = video_sched.add_noise(future, video_noise, tv) if self.mix_fm2 else video_noise
            noisy_action = action_sched.add_noise(action, action_noise, ta)
            exo_kv = None
            if self.use_exo:
                flow_key = "raw_curr" if self.use_raw_flow else "exo_curr"
                exo_kv = self.exo_encoder(batch[flow_key].to(device, non_blocking=True))
            video = self._video_inputs(history, noisy_video, tv, context, context_mask)
            encoded_action = self._action_inputs(noisy_action, ta[:, None].expand(-1, action.shape[1]), context, context_mask)
            pred_video, pred_action = self._joint_exo(video, encoded_action, clean, exo_kv, detach_future_kv=detach_future_kv)
            video_error = (pred_video.float() - video_target).square().mean(dim=1)
            action_error = (pred_action.float() - action_target).square().mean(dim=2)

        weighted_video_mse = (video_error * w_map).mean()
        roi_mse = video_error[roi_mask].mean() if roi_mask.any() else video_error.mean()
        action_mse = action_error.mean()
        video_loss = self.base.loss_lambda_video * weighted_video_mse
        action_loss = self.base.loss_lambda_action * action_mse
        return video_loss + action_loss, dict(
            video_loss=video_loss.detach(),
            action_loss=action_loss.detach(),
            video_mse=video_error.detach().mean(),
            weighted_video_mse=weighted_video_mse.detach(),
            exo_roi_video_loss=roi_mse.detach(),
            action_mse=action_mse.detach(),
        )

    def _prefill_layer_exo(self, video_block, video, video_mask, history, exo_kv):
        vx, vf, vt, vc, vm = video
        mot = self.base.mot
        video_parts = mot._build_expert_attention_io(self.base.video_expert, video_block, vx, vf, vt)
        vk, vv = video_parts[1:3]
        video_mixed = self._video_attention_exo(video_block, video_parts, video_mask, history, exo_kv)
        return self._post_block(video_block, video_parts, video_mixed, vc, vm), vk, vv

    def compile_inference(self):
        self.prefill_layer = torch.compile(self._prefill_layer_exo, fullgraph=True, dynamic=False)
        self.action_layer = torch.compile(self._action_layer, fullgraph=True, dynamic=False)

    @torch.inference_mode()
    def predict(self, history, prefix, proprio, context, context_mask, *, action_steps, seed=0, flow_14=None, video_steps=None):
        device, dtype = self.base.device, self.base.torch_dtype
        if prefix.shape[1]:
            raise ValueError("E014 慢环预测不得接收动作前缀。")
        if action_steps not in (1, 4):
            raise ValueError("E014 的动作推理只支持 1 步或 4 步。")
        v_steps = (2 if self.mix_fm2 else 1) if video_steps is None else int(video_steps)
        batch, channels, _, height, width = history.shape
        action_dim = self.base.action_expert.action_dim
        future = torch.randn((1, channels, FUTURE_SLOTS, height, width), generator=torch.Generator().manual_seed(seed)).expand(batch, -1, -1, -1, -1).clone().to(device, dtype=dtype)
        action = torch.randn((1, 16, action_dim), generator=torch.Generator().manual_seed(seed)).expand(batch, -1, -1).clone().to(device, dtype=dtype)
        context, context_mask = self.base._append_proprio_to_context(context, context_mask, proprio)
        vs, acs = self.base.infer_video_scheduler, self.base.infer_action_scheduler
        video_times, video_deltas = vs.build_inference_schedule(v_steps, device, dtype)
        action_times, action_deltas = acs.build_inference_schedule(action_steps, device, dtype)

        exo_kv = None
        if self.use_exo:
            if flow_14 is None:
                raise ValueError(f"{self.e014_group} 推理必须传入 flow_14。")
            exo_kv = self.exo_encoder(flow_14.to(device))

        clean = torch.zeros((batch, 16), dtype=torch.bool, device=device)
        keys, values = [], []
        for step_i, (v_t, v_d) in enumerate(zip(video_times, video_deltas, strict=True)):
            video = self._video_inputs(history, future, v_t.expand(batch), context, context_mask)
            vx, *fixed_video = video[:5]
            video_length, history_length = vx.shape[1], video[6]
            video_mask, action_mask = self._attention_mask(history_length, video_length, clean)
            step_keys, step_vals = [], []
            for vb in self.base.video_expert.blocks:
                vx, key, value = self.prefill_layer(vb, (vx, *fixed_video), video_mask, history_length, exo_kv)
                step_keys.append(key)
                step_vals.append(value)
            predicted_velocity = self.base.video_expert.post(vx[:, history_length:], video[5], FUTURE_SLOTS, video[7], video[8])
            future = vs.step(predicted_velocity, v_d, future)
            if step_i == v_steps - 1:
                keys, values = step_keys, step_vals

        for time, delta in zip(action_times, action_deltas, strict=True):
            action_inputs = self._action_inputs(action, time.expand(batch, 16), context, context_mask)
            ax, *fixed_action = action_inputs
            for block, key, value in zip(self.base.action_expert.blocks, keys, values, strict=True):
                ax = self.action_layer(block, (ax, *fixed_action), key, value, action_mask)
            action = acs.step(self.base.action_expert.post(ax), delta, action)
        return action, future


def load_e014_slow(
    config_dir: Path,
    base_checkpoint: Path,
    init_a0_checkpoint: Path,
    e014_group: str,
    *,
    text_encoder: bool,
    dataset_stats: Path | None = None,
):
    if base_checkpoint.resolve() != (config_dir.parents[3] / "weights/libero-dynamic/fastwam_joint/original_single_frame/step_034720.pt").resolve():
        raise ValueError("E014 的基座权重必须是官方原版单帧检查点 step_034720.pt。")
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_joint_2cam224_1e-4", "model=fastwam_joint", "model.skip_dit_load_from_pretrain=true",
            "model.action_dit_pretrained_path=null", f"model.load_text_encoder={str(text_encoder).lower()}",
        ])
    base = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    base.load_checkpoint(str(base_checkpoint))
    model = E014Slow(base, e014_group)
    if init_a0_checkpoint is not None:
        payload = torch.load(init_a0_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        a0_cfg = payload.get("config", {})
        if a0_cfg.get("group") != "A0":
            raise ValueError(f"起点检查点必须为 E8.A0，收到 group={a0_cfg.get('group')}。")
        if dataset_stats is not None and Path(a0_cfg.get("dataset_stats", "")).resolve() != Path(dataset_stats).resolve():
            raise ValueError(f"起点检查点统计量不一致：{a0_cfg.get('dataset_stats')} != {dataset_stats}")
        a0_state = payload["model"]
        expected_a0_keys = {
            k for k, p in model.named_parameters()
            if p.requires_grad and not k.startswith("exo_encoder.") and not k.endswith(".exo_gate")
        }
        if set(a0_state.keys()) != expected_a0_keys:
            extra = sorted(set(a0_state.keys()) - expected_a0_keys)[:5]
            missing = sorted(expected_a0_keys - set(a0_state.keys()))[:5]
            raise ValueError(f"E8.A0 权重键集合不匹配：extra={extra}, missing={missing}")
        model.load_state_dict(a0_state, strict=False)
    return model
