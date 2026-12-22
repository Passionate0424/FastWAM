"""E021 慢环模型：衰减加速度解析先验 + (u,v) 跨槽 Transformer + 底层 10 层视频注入 + 冻结 E8.A0 LoRA 叠加零初值增量 LoRA。"""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.datasets.lerobot.e006_dataset import DYNAMIC_STATS, FUTURE_SLOTS
from fastwam.datasets.lerobot.e020_dataset import EXO_HIST_SLOTS
from fastwam.models.wan22.e006_slow import LoRALinear
from fastwam.models.wan22.e018_slow import E018Slow
from fastwam.models.wan22.e020_slow import ExoCrossAttention, MOTION_WIDTH

# P0-B 独立标定的衰减加速度解析先验系数（零真值目标位置依赖）
DAMPED_ACC_SCALE = 2.8419
DAMPED_ACC_ALPHAS = (0.6445, 0.3579, 0.2140, 0.1375)
E021_VIDEO_ADAPTER_LAYERS = 10
E021_DELTA_LORA_RANK = 16
E021_DELTA_LORA_ALPHA = 32


class DualLoRALinear(nn.Module):
    """在冻结的 E8.A0 LoRALinear 上叠加零初始化动态增量 LoRA，保持原有 down/up 键名 100% 兼容。"""

    def __init__(
        self,
        orig_lora: LoRALinear,
        delta_rank: int = E021_DELTA_LORA_RANK,
        delta_alpha: int = E021_DELTA_LORA_ALPHA,
    ):
        super().__init__()
        self.linear = orig_lora.linear
        self.down = orig_lora.down
        self.up = orig_lora.up
        self.scale = orig_lora.scale
        self.down.requires_grad_(False)
        self.up.requires_grad_(False)
        kwargs = {"device": self.down.weight.device, "dtype": self.down.weight.dtype, "bias": False}
        self.delta_down = nn.Linear(self.linear.in_features, delta_rank, **kwargs)
        self.delta_up = nn.Linear(delta_rank, self.linear.out_features, **kwargs)
        self.delta_scale = float(delta_alpha) / float(delta_rank)
        nn.init.kaiming_uniform_(self.delta_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.delta_up.weight)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        base_out = self.linear(tokens) + self.up(self.down(tokens)) * self.scale
        return base_out + self.delta_up(self.delta_down(tokens)) * self.delta_scale


class ExoDampedAccEncoder(nn.Module):
    """A5 稠密运动编码器：14x14 衰减加速度 4 槽解析先验 + (u,v) 网格 + 2 层跨槽时序 Transformer。

    输入 exo_hist: (B, 3, 2, 14, 14)（因果 3 槽 [t-12..t-8, t-8..t-4, t-4..t]）。
    输出 64 个未来锚定运动 token (B, 64, width)（4 未来槽 × 4×4 空间格点）。
    """

    def __init__(
        self,
        num_slots: int = EXO_HIST_SLOTS,
        future_slots: int = FUTURE_SLOTS,
        width: int = MOTION_WIDTH,
        n_tf_layers: int = 2,
    ):
        super().__init__()
        self.num_slots = int(num_slots)
        self.future_slots = int(future_slots)
        self.width = int(width)

        # 历史 3 槽分支：[flow(2), mag(1), uv(2)] -> 5ch -> 4x4
        self.hist_spatial = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, self.width, kernel_size=3, stride=2, padding=1),
        )
        self.hist_spatial_pos = nn.Parameter(torch.empty(1, 1, 16, self.width))
        self.hist_temporal_pos = nn.Parameter(torch.empty(1, self.num_slots, 1, self.width))
        nn.init.normal_(self.hist_spatial_pos, std=0.02)
        nn.init.normal_(self.hist_temporal_pos, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.width,
            nhead=4,
            dim_feedforward=self.width * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_tf = nn.TransformerEncoder(enc_layer, num_layers=n_tf_layers)
        # 将跨槽时序特征映射为 4 个未来跨度的非线性残差特征
        self.res_proj = nn.Linear(self.width, self.future_slots * self.width)
        nn.init.normal_(self.res_proj.weight, std=0.02)
        nn.init.zeros_(self.res_proj.bias)

        # 解析衰减加速度先验分支（4 未来槽）：[D_k*0.1(2), mag(1), uv(2)] -> 5ch -> 4x4
        self.prior_spatial = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, self.width, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.prior_spatial_pos = nn.Parameter(torch.empty(1, 1, 16, self.width))
        self.prior_horizon_pos = nn.Parameter(torch.empty(1, self.future_slots, 1, self.width))
        nn.init.normal_(self.prior_spatial_pos, std=0.02)
        nn.init.normal_(self.prior_horizon_pos, std=0.02)

        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, 14), torch.linspace(-1.0, 1.0, 14), indexing="ij")
        self.register_buffer("uv_grid", torch.stack((xx, yy), dim=0)[None, None], persistent=False)  # (1, 1, 2, 14, 14)
        self.register_buffer("seam", torch.arange(14) == 13, persistent=False)
        ks = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        alphas = torch.tensor(DAMPED_ACC_ALPHAS, dtype=torch.float32)
        self.register_buffer("vel_coeff", (DAMPED_ACC_SCALE * ks).view(1, 4, 1, 1, 1), persistent=False)
        self.register_buffer("acc_coeff", (DAMPED_ACC_SCALE * alphas * 0.5 * ks * (ks + 1.0)).view(1, 4, 1, 1, 1), persistent=False)

    def _compute_damped_acc_prior(self, exo_clean: torch.Tensor) -> torch.Tensor:
        """在 14x14 网格逐像素计算 4 未来槽衰减加速度解析位移先验并缩放 0.1 归一化量纲。"""
        d_t = exo_clean[:, 2:3]                       # (B, 1, 2, 14, 14)
        d_tm1 = exo_clean[:, 1:2]                     # (B, 1, 2, 14, 14)
        acc = d_t - d_tm1
        prior = (self.vel_coeff * d_t + self.acc_coeff * acc) * 0.1  # (B, 4, 2, 14, 14)
        return prior.masked_fill(self.seam, 0.0)

    def forward_with_aux(self, exo_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if exo_hist.ndim != 5 or exo_hist.shape[1:3] != (self.num_slots, 2) or exo_hist.shape[3:] != (14, 14):
            raise ValueError(f"exo_hist 应为 (B, {self.num_slots}, 2, 14, 14)，实得 {tuple(exo_hist.shape)}")
        bsz = exo_hist.shape[0]
        target_dtype = self.hist_spatial_pos.dtype
        exo_f = exo_hist.float().masked_fill(self.seam, 0.0)

        # 1. 历史 3 槽 + (u,v) + 2 层跨槽 Transformer
        h_mag = (exo_f.square().sum(dim=2, keepdim=True) + 1e-8).sqrt()
        h_gate = torch.sigmoid((h_mag - 0.35) / 0.15)
        h_flow_gated = (exo_f * h_gate).masked_fill(self.seam, 0.0)
        h_mag_gated = (h_mag * h_gate).masked_fill(self.seam, 0.0)
        uv_h = self.uv_grid.expand(bsz, self.num_slots, -1, -1, -1)
        h_in = torch.cat((h_flow_gated, h_mag_gated, uv_h), dim=2).reshape(bsz * self.num_slots, 5, 14, 14)
        h_feat = self.hist_spatial(h_in.to(target_dtype))  # (B*3, D, 4, 4)
        h_tok = h_feat.flatten(2).transpose(1, 2).reshape(bsz, self.num_slots, 16, self.width)
        h_tok = h_tok + self.hist_spatial_pos + self.hist_temporal_pos
        t_in = h_tok.permute(0, 2, 1, 3).reshape(bsz * 16, self.num_slots, self.width)
        t_out = self.temporal_tf(t_in).reshape(bsz, 16, self.num_slots, self.width)[:, :, -1, :]  # (B, 16, D)
        res_tok = self.res_proj(t_out).view(bsz, 16, self.future_slots, self.width).permute(0, 2, 1, 3)  # (B, 4, 16, D)

        # 2. 4 未来槽衰减加速度解析先验 + (u,v)
        prior_f = self._compute_damped_acc_prior(exo_f)  # (B, 4, 2, 14, 14)
        p_mag = (prior_f.square().sum(dim=2, keepdim=True) + 1e-8).sqrt()
        uv_p = self.uv_grid.expand(bsz, self.future_slots, -1, -1, -1)
        p_in = torch.cat((prior_f, p_mag, uv_p), dim=2).reshape(bsz * self.future_slots, 5, 14, 14)
        p_feat = self.prior_spatial(p_in.to(target_dtype))  # (B*4, D, 4, 4)
        p_tok = p_feat.flatten(2).transpose(1, 2).reshape(bsz, self.future_slots, 16, self.width)
        p_tok = p_tok + self.prior_spatial_pos + self.prior_horizon_pos

        # 3. 解析先验表征 + 跨槽非线性残差 -> (B, 64, D) 与辅助读出特征 (B, 4, D, 4, 4)
        fused = p_tok + res_tok
        fused_4d = fused.permute(0, 1, 3, 2).reshape(bsz, self.future_slots, self.width, 4, 4)
        return fused.reshape(bsz, self.future_slots * 16, self.width), fused_4d, prior_f

    def forward(self, exo_hist: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(exo_hist)[0]


class E21Slow(E018Slow):
    """E021 精简架构：衰减加速度先验编码器 + 视频底层 10 层注入 + 冻结 E8.A0 视频骨干叠加增量 LoRA + 低 LR 动作专家。"""

    def __init__(
        self,
        base,
        *,
        roi_alpha: float = 4.0,
        diff_weight: float = 0.5,
        video_time_mode: str = "tv1000",
        video_adapter_layers: int = E021_VIDEO_ADAPTER_LAYERS,
        delta_lora_rank: int = E021_DELTA_LORA_RANK,
        delta_lora_alpha: int = E021_DELTA_LORA_ALPHA,
    ):
        if video_time_mode != "tv1000":
            raise ValueError(f"E021 锁定 tv1000 端点训练，不支持：{video_time_mode}")
        if int(video_adapter_layers) != E021_VIDEO_ADAPTER_LAYERS:
            raise ValueError(f"E021 锁定底层 {E021_VIDEO_ADAPTER_LAYERS} 层视频适配器，实得 {video_adapter_layers}")
        super().__init__(base, use_roi=True, diff_weight=diff_weight, video_time_mode=video_time_mode)
        if float(self.base.loss_lambda_video) != 1.0 or float(self.base.loss_lambda_action) != 1.0:
            raise ValueError(
                f"E021 锁定 loss_lambda_video=1.0, loss_lambda_action=1.0，实得 "
                f"{self.base.loss_lambda_video}, {self.base.loss_lambda_action}"
            )
        self.roi_alpha = float(roi_alpha)
        self.video_adapter_layers = int(video_adapter_layers)
        self.delta_lora_rank = int(delta_lora_rank)
        self.delta_lora_alpha = int(delta_lora_alpha)

        # 1. 冻结 E8.A0 全部既有视频权重（含 600 个原 LoRA + modulation + head + patch/time/proprio）
        self.base.video_expert.requires_grad_(False)
        self.base.proprio_encoder.requires_grad_(False)
        self.frozen_backfill_keys = frozenset(
            k for k in self.e006_allowed_keys
            if k.startswith(("base.video_expert.", "base.proprio_encoder."))
        )

        # 2. 在 30 层 300 个既有 LoRALinear 上叠加零初始化动态增量 LoRA（原 down/up 键名完全保留）
        n_dual = 0
        for block in self.base.video_expert.blocks:
            for idx in (0, 2):
                block.ffn[idx] = DualLoRALinear(block.ffn[idx], delta_rank=self.delta_lora_rank, delta_alpha=self.delta_lora_alpha)
                n_dual += 1
            for attn in (block.self_attn, block.cross_attn):
                for name in ("q", "k", "v", "o"):
                    setattr(attn, name, DualLoRALinear(getattr(attn, name), delta_rank=self.delta_lora_rank, delta_alpha=self.delta_lora_alpha))
                    n_dual += 1
        if n_dual != 300:
            raise RuntimeError(f"期望包装 300 个视频 LoRALinear，实得 {n_dual}")

        # 3. 挂载 A5 衰减加速度运动编码器与底层 10 层零初始化视频适配器（零动作适配器）
        device, dtype = self.base.device, self.base.torch_dtype
        self.exo_encoder = ExoDampedAccEncoder().to(device=device, dtype=dtype)
        self.video_adapters = nn.ModuleList(
            ExoCrossAttention(self.base.video_expert.hidden_dim)
            for _ in range(self.video_adapter_layers)
        ).to(device=device, dtype=dtype)

        self.exo_param_names = frozenset(
            name for name, _ in self.named_parameters()
            if name.startswith(("exo_encoder.", "video_adapters."))
        )
        self.delta_lora_param_names = frozenset(
            name for name, _ in self.named_parameters()
            if ".delta_down." in name or ".delta_up." in name
        )
        if len(self.delta_lora_param_names) != 600:
            raise RuntimeError(f"期望 600 个动态增量 LoRA 权重，实得 {len(self.delta_lora_param_names)}")
        self.e021_export_keys = frozenset(
            set(self.e006_allowed_keys) | set(self.exo_param_names) | set(self.delta_lora_param_names)
        )

    def encode_motion(self, exo_hist: torch.Tensor) -> torch.Tensor:
        return self.exo_encoder(exo_hist)

    def export_e021_state_dict(self, master_params: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """导出完整 E021 权重（原 E006Slow 键含冻结 E8.A0 回填 + 600 增量 LoRA + A5 编码器 + 10 层视频适配器）。"""
        out = self.export_e006_state_dict(master_params=master_params)
        param_map = dict(self.named_parameters())
        for k in (self.exo_param_names | self.delta_lora_param_names):
            if master_params is not None and k in master_params:
                out[k] = master_params[k].detach().to(dtype=param_map[k].dtype).cpu().clone()
            else:
                out[k] = param_map[k].detach().cpu().clone()
        if set(out.keys()) != set(self.e021_export_keys):
            raise RuntimeError("导出 E021 权重键集合不一致。")
        return out

    def load_e021_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        if set(state_dict.keys()) != set(self.e021_export_keys):
            missing = len(set(self.e021_export_keys) - set(state_dict.keys()))
            extra = len(set(state_dict.keys()) - set(self.e021_export_keys))
            raise RuntimeError(f"E021 权重键不匹配：missing={missing}, extra={extra}")
        self.load_state_dict(state_dict, strict=False)

    def _joint_layer_exo(
        self,
        video_block,
        action_block,
        v_adapter,
        video,
        action,
        masks,
        history,
        active_rows,
        prefix_mask,
        motion,
    ):
        vx, ax = self._joint_layer(video_block, action_block, video, action, masks, history, active_rows, prefix_mask)
        if v_adapter is not None:
            future = v_adapter(vx[:, history:], motion)
            vx = torch.cat((vx[:, :history], future), dim=1)
        return vx, ax

    def _joint_exo(self, video, action, clean, motion):
        vx, vf, vt, vc, vm = video[:5]
        ax, af, at, ac, am = action
        embeddings, history_tokens, h, fw = video[5:]
        masks = self._attention_mask(history_tokens, vx.shape[1], clean)
        active_rows = clean.any(dim=1).nonzero(as_tuple=True)[0]
        prefix_mask = clean[active_rows, None, None, :]
        n_v = len(self.video_adapters)
        for i, (vb, ab) in enumerate(zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True)):
            va = self.video_adapters[i] if i < n_v else None
            layer = partial(self._joint_layer_exo, vb, ab, va)
            inputs = ((vx, vf, vt, vc, vm), (ax, af, at, ac, am), masks, history_tokens, active_rows, prefix_mask, motion)
            vx, ax = checkpoint(layer, *inputs, use_reentrant=False) if self.training else layer(*inputs)
        return (
            self.base.video_expert.post(vx[:, history_tokens:], embeddings, FUTURE_SLOTS, h, fw),
            self.base.action_expert.post(ax),
        )

    def _build_additive_roi_intensity(
        self,
        exo_fut: torch.Tensor,
        exo_fut_next: torch.Tensor,
        exo_fut_next_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mag_prev = exo_fut[:, :, :, :, :13].float().norm(dim=2)
        mag_next = exo_fut_next[:, :, :, :, :13].float().norm(dim=2)
        valid = exo_fut_next_valid[:, :, None, None].to(device=mag_prev.device)
        mag = torch.where(valid, torch.maximum(mag_prev, mag_next), mag_prev)
        m_k = ((mag - 0.5) / 2.5).clamp(0.0, 1.0)
        return m_k, mag > 0.5

    def forward(
        self,
        batch: dict,
        state_normalizer=None,
        *,
        zero_baseline: bool = False,
        endpoint_only: bool = False,
        sampled: dict[str, torch.Tensor] | None = None,
        return_loss_terms: bool = False,
    ):
        device, dtype = self.base.device, self.base.torch_dtype
        history = batch["history"].to(device, dtype=dtype, non_blocking=True)
        future = batch["future"].to(device, dtype=dtype, non_blocking=True)
        action = batch["action"].to(device, dtype=dtype, non_blocking=True)
        exo_hist = batch["exo_hist"].to(device, non_blocking=True)
        exo_fut = batch["exo_fut"].to(device, non_blocking=True)
        exo_fut_next = batch["exo_fut_next"].to(device, non_blocking=True)
        exo_fut_next_valid = batch["exo_fut_next_valid"].to(device, non_blocking=True)

        size = len(history)
        if sampled is None:
            sampled = self.sample_batch_noise_and_times(
                size, tuple(future.shape[1:]), tuple(action.shape[1:]), endpoint_only=endpoint_only
            )
        tv = sampled["tv"]
        ta = sampled["ta"]
        delays = sampled["delays"]
        video_noise = sampled["video_noise"]
        action_noise = sampled["action_noise"]

        proprio = batch["proprio"]
        context, context_mask = self.base._append_proprio_to_context(
            batch["context"].to(device, dtype=dtype, non_blocking=True),
            batch["context_mask"].to(device, non_blocking=True),
            proprio,
        )

        video_sched, action_sched = self.base.train_video_scheduler, self.base.train_action_scheduler
        clean = torch.arange(action.shape[1], device=device)[None, :] < delays.to(device)[:, None]
        video_target = video_sched.training_target(future, video_noise, tv).float()
        action_target = action_sched.training_target(action, action_noise, ta).float()

        if zero_baseline:
            vel_err = -video_target
            action_error = action_target.square().mean(dim=2)
        else:
            is_v_endpoint = (tv >= float(video_sched.num_train_timesteps) - 1e-3)[:, None, None, None, None]
            noisy_video = torch.where(
                is_v_endpoint,
                video_noise,
                video_sched.add_noise(future, video_noise, tv).to(dtype=dtype),
            )
            noisy_action = torch.where(clean[..., None], action, action_sched.add_noise(action, action_noise, ta))
            motion = self.encode_motion(exo_hist)
            video = self._video_inputs(history, noisy_video, tv, context, context_mask)
            encoded_action = self._action_inputs(noisy_action, torch.where(clean, 0, ta[:, None]), context, context_mask)
            pred_video, pred_action = self._joint_exo(video, encoded_action, clean, motion)
            vel_err = pred_video.float() - video_target
            action_error = (pred_action.float() - action_target).square().mean(dim=2)

        sq_err = vel_err.square().mean(dim=1)  # (B, 4, 14, 28)
        main_err = sq_err[:, :, :, :13]
        wrist_err = sq_err[:, :, :, 15:]
        m_k, roi_mask = self._build_additive_roi_intensity(exo_fut, exo_fut_next, exo_fut_next_valid)
        if "arm_fut_mask" not in batch:
            raise KeyError("E021 前向必须提供与未来槽时间对齐的 arm_fut_mask。")
        arm_mask = batch["arm_fut_mask"].to(device=main_err.device, dtype=torch.bool)
        m_k = m_k.masked_fill(arm_mask, 0.0)
        roi_mask = roi_mask & (~arm_mask)

        l_uniform = 0.5 * main_err.mean() + 0.5 * wrist_err.mean()
        l_exo_roi = 0.5 * (m_k * main_err).mean()
        main_vel_err = vel_err[:, :, :, :, :13]
        l_diff = (main_vel_err[:, :, 1:] - main_vel_err[:, :, :-1]).square().mean()

        roi_err_sum = main_err[roi_mask].sum() if roi_mask.any() else main_err.new_zeros(())
        roi_err_count = roi_mask.sum().to(dtype=main_err.dtype)
        exo_roi_mse = roi_err_sum / roi_err_count.clamp_min(1.0)
        bg_mask = ~roi_mask
        bg_main_mse = main_err[bg_mask].mean() if bg_mask.any() else main_err.new_zeros(())
        arm_err_sum = main_err[arm_mask].sum() if arm_mask.any() else main_err.new_zeros(())
        arm_mask_count = arm_mask.sum().to(dtype=main_err.dtype)
        arm_mse = arm_err_sum / arm_mask_count.clamp_min(1.0)
        arm_roi_weight_max = m_k[arm_mask].max() if arm_mask.any() else m_k.new_zeros(())
        action_mse = ((action_error * ~clean).sum(dim=1) / (~clean).sum(dim=1)).mean()

        term_uniform = self.base.loss_lambda_video * l_uniform
        term_roi = self.base.loss_lambda_video * self.roi_alpha * l_exo_roi
        term_diff = self.base.loss_lambda_video * self.diff_weight * l_diff
        term_action = self.base.loss_lambda_action * action_mse
        video_loss = term_uniform + term_roi + term_diff
        total_loss = video_loss + term_action
        metrics = {
            "video_loss": video_loss.detach(),
            "action_loss": term_action.detach(),
            "video_mse": l_uniform.detach(),
            "full_canvas_mse": sq_err.detach().mean(),
            "l_uniform": l_uniform.detach(),
            "l_exo_roi": l_exo_roi.detach(),
            "l_diff": l_diff.detach(),
            "main_mse": main_err.detach().mean(),
            "wrist_mse": wrist_err.detach().mean(),
            "bg_main_mse": bg_main_mse.detach(),
            "arm_mse": arm_mse.detach(),
            "arm_err_sum": arm_err_sum.detach(),
            "arm_roi_weight_max": arm_roi_weight_max.detach(),
            "arm_mask_count": arm_mask_count.detach(),
            "exo_roi_video_loss": exo_roi_mse.detach(),
            "roi_err_sum": roi_err_sum.detach(),
            "roi_err_count": roi_err_count.detach(),
            "action_mse": action_mse.detach(),
        }
        if return_loss_terms:
            metrics["_terms"] = {
                "uniform": term_uniform,
                "roi": term_roi,
                "diff": term_diff,
                "action": term_action,
            }
        return total_loss, metrics

    @torch.inference_mode()
    def predict(
        self,
        history: torch.Tensor,
        prefix: torch.Tensor,
        proprio: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        action_steps: int,
        exo_hist: torch.Tensor,
        seed: int = 0,
        return_future_kv: bool = False,
        bypass_exo: bool = False,
    ):
        device, dtype = self.base.device, self.base.torch_dtype
        prefix = prefix.to(device, dtype=dtype)
        if not self.committed and prefix.shape[1]:
            raise ValueError("E021 关闭动作前缀，不得传入非空 prefix。")
        if action_steps not in (1, 4):
            raise ValueError("E021 动作推理仅支持 1 步或 4 步。")
        batch, channels, _, height, width = history.shape
        action_dim = self.base.action_expert.action_dim
        future = (
            torch.randn((1, channels, FUTURE_SLOTS, height, width), generator=torch.Generator().manual_seed(seed))
            .expand(batch, -1, -1, -1, -1)
            .clone()
            .to(device, dtype=dtype)
        )
        action = (
            torch.randn((1, 16, action_dim), generator=torch.Generator().manual_seed(seed))
            .expand(batch, -1, -1)
            .clone()
            .to(device, dtype=dtype)
        )
        context, context_mask = self.base._append_proprio_to_context(context, context_mask, proprio)
        vs, acs = self.base.infer_video_scheduler, self.base.infer_action_scheduler
        video_time, video_delta = vs.build_inference_schedule(1, device, dtype)
        action_times, action_deltas = acs.build_inference_schedule(action_steps, device, dtype)

        motion = None if bypass_exo else self.encode_motion(exo_hist.to(device=device))
        video = self._video_inputs(history, future, video_time.expand(batch), context, context_mask)
        vx, *fixed_video = video[:5]
        video_length, history_length = vx.shape[1], video[6]
        clean = torch.zeros((batch, 16), device=device, dtype=torch.bool)
        video_mask, action_mask = self._attention_mask(history_length, video_length, clean)
        prefill_masks = (video_mask, action_mask[:, :, :0, :video_length].contiguous())

        keys = []
        values = []
        n_v = len(self.video_adapters)
        for i, (vb, ab) in enumerate(zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True)):
            vx, _, key, value = self.prefill_layer(vb, ab, (vx, *fixed_video), None, prefill_masks, history_length)
            if (not bypass_exo) and i < n_v:
                vx = torch.cat((vx[:, :history_length], self.video_adapters[i](vx[:, history_length:], motion)), dim=1)
            keys.append(key)
            values.append(value)
        predicted_velocity = self.base.video_expert.post(vx[:, history_length:], video[5], FUTURE_SLOTS, video[7], video[8])
        future = vs.step(predicted_velocity, video_delta[0], future)

        for t_step, delta in zip(action_times, action_deltas, strict=True):
            ax, *fixed_action = self._action_inputs(action, t_step.expand(batch, 16), context, context_mask)
            for i, ab in enumerate(self.base.action_expert.blocks):
                ax = self.action_layer(ab, (ax, *fixed_action), keys[i], values[i], action_mask)
            action = acs.step(self.base.action_expert.post(ax), delta, action)
        if return_future_kv:
            fut_k = torch.stack([k[:, history_length:].float() for k in keys[20:]], dim=0)
            fut_v = torch.stack([v[:, history_length:].float() for v in values[20:]], dim=0)
            return action, future, fut_k, fut_v
        return action, future


def load_e21_slow(
    config_root: Path,
    base_checkpoint: Path,
    e8a0_checkpoint: Path,
    stats_path: Path = DYNAMIC_STATS,
    *,
    roi_alpha: float = 4.0,
    diff_weight: float = 0.5,
    text_encoder: bool = False,
) -> E21Slow:
    stats_resolved = Path(stats_path).resolve(strict=True)
    if not stats_resolved.is_file():
        raise FileNotFoundError(f"缺少动态统计量文件：{stats_resolved}")
    with initialize_config_dir(version_base="1.3", config_dir=str(config_root)):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_joint_2cam224_1e-4",
            "model=fastwam_joint",
            "model.skip_dit_load_from_pretrain=true",
            "model.action_dit_pretrained_path=null",
            f"model.load_text_encoder={str(text_encoder).lower()}",
        ])
    base = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    base.load_checkpoint(str(base_checkpoint))
    model = E21Slow(base, roi_alpha=roi_alpha, diff_weight=diff_weight, video_time_mode="tv1000").to(
        base.device, dtype=base.torch_dtype
    )
    model.load_e8a0_weights(e8a0_checkpoint)
    return model
