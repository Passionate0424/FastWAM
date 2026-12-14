"""E020 完整外源运动条件 WAM：全 30 层 LoRA + 29/30 层零初值外源适配器 + tv1000 + 加法 ROI 与差分。"""

from __future__ import annotations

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
from fastwam.models.wan22.e018_slow import E018Slow

MOTION_WIDTH = 64


class ExoMultiFrameEncoder(nn.Module):
    """将 3 槽因果 14x14 外源流 (B, 3, 2, 14, 14) 编为 48 个宽度 64 的时空运动 token。"""

    def __init__(self, num_slots: int = EXO_HIST_SLOTS, width: int = MOTION_WIDTH):
        super().__init__()
        self.num_slots = int(num_slots)
        self.width = int(width)
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, self.width, 3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.spatial_pos = nn.Parameter(torch.empty(1, 1, self.width, 4, 4))
        self.temporal_pos = nn.Parameter(torch.empty(1, self.num_slots, self.width, 1, 1))
        nn.init.normal_(self.spatial_pos, std=0.02)
        nn.init.normal_(self.temporal_pos, std=0.02)
        self.register_buffer("seam", torch.arange(14) == 13, persistent=False)

    def forward(self, exo_hist: torch.Tensor) -> torch.Tensor:
        if exo_hist.ndim != 5 or exo_hist.shape[1:3] != (self.num_slots, 2) or exo_hist.shape[3:] != (14, 14):
            raise ValueError(f"exo_hist 应为 (B, {self.num_slots}, 2, 14, 14)，实得 {tuple(exo_hist.shape)}")
        bsz = exo_hist.shape[0]
        flow = exo_hist.float().reshape(bsz * self.num_slots, 2, 14, 14).masked_fill(self.seam, 0.0)
        mag = (flow.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
        gate = torch.sigmoid((mag - 0.35) / 0.15)
        feats = (torch.cat((flow, mag), dim=1) * gate).masked_fill(self.seam, 0.0)
        spatial = self.spatial(feats.to(self.spatial_pos.dtype)).view(bsz, self.num_slots, self.width, 4, 4)
        spatial = spatial + self.spatial_pos + self.temporal_pos
        return spatial.permute(0, 1, 3, 4, 2).reshape(bsz, self.num_slots * 16, self.width)


class ExoCrossAttention(nn.Module):
    """零初始化输出投影的轻量跨注意力外源运动适配器（output.bias=False 保证 step=0 严格零偏移）。"""

    def __init__(self, hidden_dim: int, width: int = MOTION_WIDTH):
        super().__init__()
        self.query = nn.Linear(hidden_dim, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        q = self.query(hidden).unsqueeze(1)
        k = self.key(motion).unsqueeze(1)
        v = self.value(motion).unsqueeze(1)
        readout = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        return hidden + self.output(readout)


class E20Slow(E018Slow):
    """全 30 层 LoRA + 动作专家 + 3 槽多帧 RAFT+F1 逐层注入 + 加法外源 ROI + 潜空间差分。"""

    def __init__(
        self,
        base,
        *,
        roi_alpha: float = 4.0,
        diff_weight: float = 0.5,
        video_time_mode: str = "tv1000",
    ):
        if video_time_mode != "tv1000":
            raise ValueError(f"E020 锁定 tv1000 端点训练，不支持：{video_time_mode}")
        super().__init__(base, use_roi=True, diff_weight=diff_weight, video_time_mode=video_time_mode)
        if float(self.base.loss_lambda_video) != 1.0 or float(self.base.loss_lambda_action) != 1.0:
            raise ValueError(
                f"E020 锁定 loss_lambda_video=1.0, loss_lambda_action=1.0，实得 "
                f"{self.base.loss_lambda_video}, {self.base.loss_lambda_action}"
            )
        self.roi_alpha = float(roi_alpha)
        device, dtype = self.base.device, self.base.torch_dtype
        self.exo_encoder = ExoMultiFrameEncoder().to(device=device, dtype=dtype)
        self.video_adapters = nn.ModuleList(
            ExoCrossAttention(self.base.video_expert.hidden_dim)
            for _ in range(len(self.base.video_expert.blocks) - 1)
        ).to(device=device, dtype=dtype)
        self.action_adapters = nn.ModuleList(
            ExoCrossAttention(self.base.action_expert.hidden_dim)
            for _ in range(len(self.base.action_expert.blocks))
        ).to(device=device, dtype=dtype)
        if len(self.video_adapters) != 29 or len(self.action_adapters) != 30:
            raise ValueError(
                f"E020 主配置锁定 29 层视频适配器与 30 层动作适配器，实得 {len(self.video_adapters)}/{len(self.action_adapters)}"
            )
        self.exo_param_names = frozenset(
            name for name, _ in self.named_parameters()
            if name.startswith(("exo_encoder.", "video_adapters.", "action_adapters."))
        )
        self.e020_export_keys = frozenset(set(self.e006_allowed_keys) | set(self.exo_param_names))

    def encode_motion(self, exo_hist: torch.Tensor) -> torch.Tensor:
        return self.exo_encoder(exo_hist)

    def export_e020_state_dict(self, master_params: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """导出完整 E020 权重（含 E006Slow 原生键回填冻结项 + 外源编码器与 29/30 层适配器）。"""
        out = self.export_e006_state_dict(master_params=master_params)
        param_map = dict(self.named_parameters())
        for k in self.exo_param_names:
            if master_params is not None and k in master_params:
                out[k] = master_params[k].detach().to(dtype=param_map[k].dtype).cpu().clone()
            else:
                out[k] = param_map[k].detach().cpu().clone()
        if set(out.keys()) != set(self.e020_export_keys):
            raise RuntimeError("导出 E020 权重键集合不一致。")
        return out

    def load_e020_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        if set(state_dict.keys()) != set(self.e020_export_keys):
            missing = len(set(self.e020_export_keys) - set(state_dict.keys()))
            extra = len(set(state_dict.keys()) - set(self.e020_export_keys))
            raise RuntimeError(f"E020 权重键不匹配：missing={missing}, extra={extra}")
        self.load_state_dict(state_dict, strict=False)

    def _joint_layer_exo(
        self,
        video_block,
        action_block,
        v_adapter,
        a_adapter,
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
        ax = a_adapter(ax, motion)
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
            aa = self.action_adapters[i]
            layer = partial(self._joint_layer_exo, vb, ab, va, aa)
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
        """构造附录 D 连续外源强度 m_k in [0, 1] 与非空 ROI 掩码（臂屏蔽流场，越界槽仅取到达前）。"""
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
            raise KeyError("E020 前向必须提供与未来槽时间对齐的 arm_fut_mask。")
        arm_mask = batch["arm_fut_mask"].to(device=main_err.device, dtype=torch.bool)
        # 硬清零手臂区额外 ROI 权重，确保臂区额外权重严格 0.00%
        m_k = m_k.masked_fill(arm_mask, 0.0)
        roi_mask = roi_mask & (~arm_mask)

        # 附录 D 加法视频损失：L_uniform + alpha * L_exo_roi + beta * L_diff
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
            raise ValueError("E020 关闭动作前缀，不得传入非空 prefix。")
        if action_steps not in (1, 4):
            raise ValueError("E020 动作推理仅支持 1 步或 4 步。")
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
                if not bypass_exo:
                    ax = self.action_adapters[i](ax, motion)
            action = acs.step(self.base.action_expert.post(ax), delta, action)
        if return_future_kv:
            # 返回高层(20..29)未来槽 K/V 供方向反转诊断
            fut_k = torch.stack([k[:, history_length:].float() for k in keys[20:]], dim=0)
            fut_v = torch.stack([v[:, history_length:].float() for v in values[20:]], dim=0)
            return action, future, fut_k, fut_v
        return action, future


def load_e20_slow(
    config_root: Path,
    base_checkpoint: Path,
    e8a0_checkpoint: Path,
    stats_path: Path = DYNAMIC_STATS,
    *,
    roi_alpha: float = 4.0,
    diff_weight: float = 0.5,
    text_encoder: bool = False,
) -> E20Slow:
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
    model = E20Slow(base, roi_alpha=roi_alpha, diff_weight=diff_weight, video_time_mode="tv1000").to(
        base.device, dtype=base.torch_dtype
    )
    model.load_e8a0_weights(e8a0_checkpoint)
    return model
