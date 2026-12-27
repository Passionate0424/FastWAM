"""E023 慢环模型：在 E21Slow 基础上支持 224px 统一衰减加速度先验系数与可切换 ROI 监督模式（task_roi / uniform / exo_motion）。

严格边界：
- task_roi 仅用于未来视频损失监督权重，严禁进入 encode_motion / _video_inputs / _action_inputs / predict()。
- 部署输入仅使用双视角图像、本体状态、语言指令及 E022 new_f1 因果 3 槽外源流。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.datasets.lerobot.e006_dataset import DYNAMIC_STATS
from fastwam.models.wan22.e021_slow import (
    DAMPED_ACC_ALPHAS as LEGACY_DAMPED_ACC_ALPHAS,
    DAMPED_ACC_SCALE as LEGACY_DAMPED_ACC_SCALE,
    E021_DELTA_LORA_ALPHA,
    E021_DELTA_LORA_RANK,
    E021_VIDEO_ADAPTER_LAYERS,
    E21Slow,
)

# 来自 E021 e021_unified_224px_calib.json 的统一 224px 尺度标定系数
UNIFIED_224PX_SCALE = 0.6283
UNIFIED_224PX_ALPHAS = (0.4191, 0.2592, 0.1773, 0.1276)
ROI_MODES = ("task_roi", "uniform", "exo_motion")


def set_damped_acc_coeffs(encoder, scale: float, alphas: tuple[float, float, float, float]) -> None:
    """显式覆写 ExoDampedAccEncoder 的解析先验系数缓冲区，兼容统一 224px 与旧系数对照。"""
    if len(alphas) != 4:
        raise ValueError(f"prior_alphas 长度必须为 4，实得 {len(alphas)}")
    ks = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=encoder.vel_coeff.device)
    al = torch.tensor(alphas, dtype=torch.float32, device=encoder.acc_coeff.device)
    encoder.vel_coeff.copy_((float(scale) * ks).view(1, 4, 1, 1, 1))
    encoder.acc_coeff.copy_((float(scale) * al * 0.5 * ks * (ks + 1.0)).view(1, 4, 1, 1, 1))


class FreeMotionDispHead(nn.Module):
    """训练期自由运动段位移读出头（推理移除）。

    解析先验由 14x14 原网格 prior_f * 10.0 在 (min(floor(u/16), 12), min(floor(v/16), 13)) 查表取得；
    残差项由 4x4 学习特征 Z_k 经连续坐标双线性 grid_sample 拼接归一化 (u, v) 后经末层零初始化 2 层 MLP 预测。
    """

    def __init__(self, width: int, hidden_dim: int = 256):
        super().__init__()
        self.width = int(width)
        self.net = nn.Sequential(
            nn.Linear(self.width + 2, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 2),
        )
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(
        self,
        z_4d: torch.Tensor,
        prior_f: torch.Tensor,
        uv224: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_slots, dim, h4, w4 = z_4d.shape
        if n_slots != 4 or (h4, w4) != (4, 4) or dim != self.width:
            raise ValueError(f"z_4d 形状异常：{tuple(z_4d.shape)}")
        if uv224.ndim != 3 or uv224.shape[0] != bsz or uv224.shape[2] != 2:
            raise ValueError(f"uv224 形状异常：{tuple(uv224.shape)}")
        n_obj = uv224.shape[1]
        uv = uv224.float()

        # 14x14 原网格精确查表（单位还原为 224px 像素位移）
        cx = torch.floor(uv[..., 0] / 16.0).clamp(0.0, 12.0).long()  # (B, N)
        cy = torch.floor(uv[..., 1] / 16.0).clamp(0.0, 13.0).long()  # (B, N)
        b_idx = torch.arange(bsz, device=z_4d.device).unsqueeze(1).expand(bsz, n_obj)
        prior_px = prior_f.float() * 10.0  # (B, 4, 2, 14, 14)
        prior_duv = prior_px[b_idx, :, :, cy, cx]  # (B, N, 4, 2)

        # 4x4 特征图连续坐标双线性插值（align_corners=False）
        gx = (uv[..., 0] / 224.0) * 2.0 - 1.0
        gy = (uv[..., 1] / 224.0) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1).clamp(-1.0, 1.0).unsqueeze(2)  # (B, N, 1, 2)
        grid_rep = grid.unsqueeze(1).expand(bsz, n_slots, n_obj, 1, 2).reshape(bsz * n_slots, n_obj, 1, 2)
        z_rep = z_4d.float().reshape(bsz * n_slots, dim, h4, w4)
        sampled = F.grid_sample(z_rep, grid_rep, mode="bilinear", padding_mode="border", align_corners=False)
        sampled = sampled.squeeze(-1).permute(0, 2, 1).reshape(bsz, n_slots, n_obj, dim).permute(0, 2, 1, 3)  # (B, N, 4, D)
        coord_feat = torch.stack((gx, gy), dim=-1).clamp(-1.0, 1.0).unsqueeze(2).expand(bsz, n_obj, n_slots, 2)
        mlp_in = torch.cat((sampled, coord_feat), dim=-1).to(dtype=self.net[0].weight.dtype)
        res_duv = self.net(mlp_in).float()  # (B, N, 4, 2)
        return prior_duv + res_duv, prior_duv


class E23Slow(E21Slow):
    """复用 E21Slow 全部结构与冻结保护，支持 task_roi / uniform / exo_motion 与可选训练期自由段位移读出头。"""

    def __init__(
        self,
        base,
        *,
        roi_mode: str = "task_roi",
        roi_alpha: float = 4.0,
        diff_weight: float = 0.5,
        prior_scale: float = UNIFIED_224PX_SCALE,
        prior_alphas: tuple[float, float, float, float] = UNIFIED_224PX_ALPHAS,
        video_time_mode: str = "tv1000",
        video_adapter_layers: int = E021_VIDEO_ADAPTER_LAYERS,
        delta_lora_rank: int = E021_DELTA_LORA_RANK,
        delta_lora_alpha: int = E021_DELTA_LORA_ALPHA,
        motion_head_enabled: bool = False,
        motion_loss_weight: float = 0.05,
        motion_huber_delta: float = 4.0,
        detach_motion_head: bool = False,
    ):
        if roi_mode not in ROI_MODES:
            raise ValueError(f"未知 roi_mode：{roi_mode}，可选 {ROI_MODES}")
        super().__init__(
            base,
            roi_alpha=roi_alpha,
            diff_weight=diff_weight,
            video_time_mode=video_time_mode,
            video_adapter_layers=video_adapter_layers,
            delta_lora_rank=delta_lora_rank,
            delta_lora_alpha=delta_lora_alpha,
        )
        self.roi_mode = str(roi_mode)
        self.prior_scale = float(prior_scale)
        self.prior_alphas = tuple(float(x) for x in prior_alphas)
        set_damped_acc_coeffs(self.exo_encoder, self.prior_scale, self.prior_alphas)
        self.motion_head_enabled = bool(motion_head_enabled)
        self.motion_loss_weight = float(motion_loss_weight)
        self.motion_huber_delta = float(motion_huber_delta)
        self.detach_motion_head = bool(detach_motion_head)
        if self.motion_head_enabled:
            self.motion_head: FreeMotionDispHead | None = FreeMotionDispHead(width=self.exo_encoder.width)
            self.motion_head_param_names: set[str] = {f"motion_head.{n}" for n, _ in self.motion_head.named_parameters()}
        else:
            self.motion_head = None
            self.motion_head_param_names = set()

    def export_motion_head_state_dict(self, master_params: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        if self.motion_head is None:
            return {}
        out: dict[str, torch.Tensor] = {}
        pmap = dict(self.named_parameters())
        for k in sorted(self.motion_head_param_names):
            if master_params is not None and k in master_params:
                out[k] = master_params[k].detach().to(dtype=pmap[k].dtype).cpu().clone()
            else:
                out[k] = pmap[k].detach().cpu().clone()
        return out

    def load_motion_head_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        if self.motion_head is None:
            return
        if set(state_dict.keys()) != self.motion_head_param_names:
            raise RuntimeError(f"motion_head 权重键不匹配：{sorted(state_dict.keys())} != {sorted(self.motion_head_param_names)}")
        self.load_state_dict(state_dict, strict=False)

    def _compute_roi_weights(
        self,
        batch: dict,
        main_err: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """按 roi_mode 返回未来视频额外监督权重 m_k (B,4,14,13)、监控掩码 roi_mask 与可选 arm_mask。"""
        if self.roi_mode == "task_roi":
            if "task_roi_fut" not in batch:
                raise KeyError("roi_mode=task_roi 必须提供 task_roi_fut。")
            m_k = batch["task_roi_fut"].to(device=main_err.device, dtype=torch.float32)
            if m_k.shape != main_err.shape:
                raise ValueError(f"task_roi_fut 形状 {tuple(m_k.shape)} != main_err {tuple(main_err.shape)}")
            return m_k.clamp(0.0, 1.0), m_k > 0.05, None
        if self.roi_mode == "uniform":
            zeros = torch.zeros_like(main_err, dtype=torch.float32)
            return zeros, torch.zeros_like(main_err, dtype=torch.bool), None
        # exo_motion：用于同 E023 数据公平基线对照（不含旧 flow_14_arm_masked 独立分离掩码）
        exo_fut = batch["exo_fut"].to(main_err.device, non_blocking=True)
        exo_fut_next = batch["exo_fut_next"].to(main_err.device, non_blocking=True)
        exo_fut_next_valid = batch["exo_fut_next_valid"].to(main_err.device, non_blocking=True)
        m_k, roi_mask = self._build_additive_roi_intensity(exo_fut, exo_fut_next, exo_fut_next_valid)
        arm_mask = None
        if "arm_fut_mask" in batch and batch["arm_fut_mask"] is not None:
            arm_mask = batch["arm_fut_mask"].to(device=main_err.device, dtype=torch.bool)
            m_k = m_k.masked_fill(arm_mask, 0.0)
            roi_mask = roi_mask & (~arm_mask)
        return m_k, roi_mask, arm_mask

    def forward(
        self,
        batch: dict,
        state_normalizer=None,
        *,
        zero_baseline: bool = False,
        endpoint_only: bool = False,
        sampled: dict[str, torch.Tensor] | None = None,
        return_loss_terms: bool = False,
        motion_norm_denom: float | None = None,
        action_norm_denom: float | None = None,
    ):
        device, dtype = self.base.device, self.base.torch_dtype
        history = batch["history"].to(device, dtype=dtype, non_blocking=True)
        future = batch["future"].to(device, dtype=dtype, non_blocking=True)
        action = batch["action"].to(device, dtype=dtype, non_blocking=True)
        exo_hist = batch["exo_hist"].to(device, non_blocking=True)

        size = len(history)
        if sampled is None:
            sampled = self.sample_batch_noise_and_times(
                size, tuple(future.shape[1:]), tuple(action.shape[1:]), endpoint_only=endpoint_only
            )
        tv, ta = sampled["tv"], sampled["ta"]
        delays = sampled["delays"]
        video_noise, action_noise = sampled["video_noise"], sampled["action_noise"]

        context, context_mask = self.base._append_proprio_to_context(
            batch["context"].to(device, dtype=dtype, non_blocking=True),
            batch["context_mask"].to(device, non_blocking=True),
            batch["proprio"],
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
            motion, z_4d, prior_f = self.exo_encoder.forward_with_aux(exo_hist)
            video = self._video_inputs(history, noisy_video, tv, context, context_mask)
            encoded_action = self._action_inputs(noisy_action, torch.where(clean, 0, ta[:, None]), context, context_mask)
            pred_video, pred_action = self._joint_exo(video, encoded_action, clean, motion)
            vel_err = pred_video.float() - video_target
            action_error = (pred_action.float() - action_target).square().mean(dim=2)

        sq_err = vel_err.square().mean(dim=1)  # (B, 4, 14, 28)
        main_err = sq_err[:, :, :, :13]
        wrist_err = sq_err[:, :, :, 15:]
        m_k, roi_mask, arm_mask = self._compute_roi_weights(batch, main_err)

        l_uniform = 0.5 * main_err.mean() + 0.5 * wrist_err.mean()
        l_exo_roi = 0.5 * (m_k * main_err).mean()
        main_vel_err = vel_err[:, :, :, :, :13]
        l_diff = (main_vel_err[:, :, 1:] - main_vel_err[:, :, :-1]).square().mean()

        roi_err_sum = main_err[roi_mask].sum() if roi_mask.any() else main_err.new_zeros(())
        roi_err_count = roi_mask.sum().to(dtype=main_err.dtype)
        mode_roi_video_mse = roi_err_sum / roi_err_count.clamp_min(1.0)
        bg_mask = ~roi_mask
        bg_main_mse = main_err[bg_mask].mean() if bg_mask.any() else main_err.new_zeros(())

        # 固定分母诊断：全部三组 (uniform / exo_motion / task_roi) 均在同一 task_roi_fut > 0.05 掩码上评估，不参与反向传播
        if "task_roi_fut" not in batch:
            raise KeyError("E23Slow 前向必须提供 task_roi_fut 供跨组同分母诊断（不进入部署输入或梯度）。")
        task_eval_mask = batch["task_roi_fut"].to(device=main_err.device, dtype=torch.float32).detach() > 0.05
        if task_eval_mask.shape != main_err.shape:
            raise ValueError(f"task_roi_fut 形状 {tuple(task_eval_mask.shape)} != main_err {tuple(main_err.shape)}")
        task_bg_mask = ~task_eval_mask
        task_roi_err_sum = main_err[task_eval_mask].sum() if task_eval_mask.any() else main_err.new_zeros(())
        task_roi_err_count = task_eval_mask.sum().to(dtype=main_err.dtype)
        task_bg_err_sum = main_err[task_bg_mask].sum() if task_bg_mask.any() else main_err.new_zeros(())
        task_bg_err_count = task_bg_mask.sum().to(dtype=main_err.dtype)
        task_roi_video_loss = task_roi_err_sum / task_roi_err_count.clamp_min(1.0)
        task_bg_main_mse = task_bg_err_sum / task_bg_err_count.clamp_min(1.0)

        per_sample_act = (action_error * ~clean).sum(dim=1) / (~clean).sum(dim=1)
        act_mask = batch.get("action_loss_mask")
        if act_mask is not None:
            w = act_mask.to(device=per_sample_act.device, dtype=per_sample_act.dtype)
            if w.shape != (size,):
                raise ValueError(f"action_loss_mask 形状 {tuple(w.shape)} != ({size},)")
            w_sum = w.sum()
            if action_norm_denom is not None:
                denom_a = float(action_norm_denom)
                if denom_a <= 0.0:
                    raise ValueError(f"global action_norm_denom 必须 > 0，实得 {denom_a}")
                action_mse = (per_sample_act * w).sum() / denom_a if w_sum.item() > 0.0 else (per_sample_act.sum() * 0.0)
            else:
                action_mse = (per_sample_act * w).sum() / w_sum if w_sum.item() > 0.0 else (per_sample_act.sum() * 0.0)
            action_unmasked_mse = per_sample_act.detach().mean()
            action_mask_sum = w_sum.detach()
        else:
            action_mse = per_sample_act.mean()
            action_unmasked_mse = action_mse.detach()
            action_mask_sum = torch.tensor(float(size), device=per_sample_act.device, dtype=per_sample_act.dtype)

        eff_alpha = 0.0 if self.roi_mode == "uniform" else self.roi_alpha
        term_uniform = self.base.loss_lambda_video * l_uniform
        term_roi = self.base.loss_lambda_video * eff_alpha * l_exo_roi
        term_diff = self.base.loss_lambda_video * self.diff_weight * l_diff
        term_action = self.base.loss_lambda_action * action_mse
        video_loss = term_uniform + term_roi + term_diff

        z_zero = main_err.new_zeros(())
        l_motion = z_zero
        term_motion = z_zero
        m_cnt = z_zero
        orig_l2_sum, orig_cnt, orig_p_l2_sum = z_zero, z_zero, z_zero
        surf_l2_sum, surf_cnt, surf_p_l2_sum = z_zero, z_zero, z_zero
        if (not zero_baseline) and (self.motion_head is not None) and ("motion_gt_mask" in batch):
            uv224 = batch["motion_uv224"].to(device=device, non_blocking=True)
            gt_duv = batch["motion_gt_duv"].to(device=device, dtype=torch.float32, non_blocking=True)
            m_valid = batch["motion_gt_mask"].to(device=device, dtype=torch.float32, non_blocking=True)
            ps_id = batch["motion_point_source"].to(device=device, dtype=torch.long, non_blocking=True)  # (B, N)
            z_in = z_4d.detach() if self.detach_motion_head else z_4d
            pred_duv, prior_duv = self.motion_head(z_in, prior_f.detach(), uv224)
            huber = F.huber_loss(pred_duv, gt_duv, delta=self.motion_huber_delta, reduction="none").mean(dim=-1)
            m_cnt = m_valid.sum()
            denom = float(motion_norm_denom) if motion_norm_denom is not None else float(m_cnt.item())
            if m_cnt.item() > 0.0 and denom > 0.0:
                l_motion = (huber * m_valid).sum() / denom
            else:
                l_motion = pred_duv.sum() * 0.0
            term_motion = self.motion_loss_weight * l_motion
            with torch.no_grad():
                pred_l2 = (pred_duv - gt_duv).norm(dim=-1)
                prior_l2 = (prior_duv - gt_duv).norm(dim=-1)
                orig_m = m_valid * (ps_id == 0).unsqueeze(-1).float()
                surf_m = m_valid * (ps_id == 1).unsqueeze(-1).float()
                orig_l2_sum = (pred_l2 * orig_m).sum()
                orig_p_l2_sum = (prior_l2 * orig_m).sum()
                orig_cnt = orig_m.sum()
                surf_l2_sum = (pred_l2 * surf_m).sum()
                surf_p_l2_sum = (prior_l2 * surf_m).sum()
                surf_cnt = surf_m.sum()

        non_motion_loss = video_loss + term_action
        total_loss = non_motion_loss + term_motion

        metrics = {
            "non_motion_loss": non_motion_loss.detach(),
            "non_motion_loss_tensor": non_motion_loss,
            "video_loss_tensor": video_loss,
            "action_term_exact": term_action,
            "motion_term_exact": term_motion,
            "video_loss": video_loss.detach(),
            "action_loss": term_action.detach(),
            "motion_loss": term_motion.detach(),
            "l_motion": l_motion.detach(),
            "motion_mask_count": m_cnt.detach(),
            "motion_orig_l2_sum": orig_l2_sum.detach(),
            "motion_orig_prior_l2_sum": orig_p_l2_sum.detach(),
            "motion_orig_count": orig_cnt.detach(),
            "motion_surf_l2_sum": surf_l2_sum.detach(),
            "motion_surf_prior_l2_sum": surf_p_l2_sum.detach(),
            "motion_surf_count": surf_cnt.detach(),
            "video_mse": l_uniform.detach(),
            "full_canvas_mse": sq_err.detach().mean(),
            "l_uniform": l_uniform.detach(),
            "l_exo_roi": l_exo_roi.detach(),
            "l_diff": l_diff.detach(),
            "main_mse": main_err.detach().mean(),
            "wrist_mse": wrist_err.detach().mean(),
            "bg_main_mse": bg_main_mse.detach(),
            "exo_roi_video_loss": mode_roi_video_mse.detach(),
            "roi_err_sum": roi_err_sum.detach(),
            "roi_err_count": roi_err_count.detach(),
            "task_roi_video_loss": task_roi_video_loss.detach(),
            "task_roi_err_sum": task_roi_err_sum.detach(),
            "task_roi_err_count": task_roi_err_count.detach(),
            "task_bg_main_mse": task_bg_main_mse.detach(),
            "task_bg_err_sum": task_bg_err_sum.detach(),
            "task_bg_err_count": task_bg_err_count.detach(),
            "roi_weight_mean": m_k.detach().mean(),
            "action_mse": action_mse.detach(),
            "action_unmasked_mse": action_unmasked_mse,
            "action_mask_sum": action_mask_sum,
            "arm_mask_available": torch.tensor(arm_mask is not None, device=main_err.device),
            "arm_err_sum": (main_err[arm_mask].sum() if (arm_mask is not None and arm_mask.any()) else main_err.new_zeros(())).detach(),
            "arm_mask_count": (arm_mask.sum().to(dtype=main_err.dtype) if arm_mask is not None else main_err.new_zeros(())).detach(),
            "arm_roi_weight_max": (m_k[arm_mask].max() if (arm_mask is not None and arm_mask.any()) else m_k.new_zeros(())).detach(),
        }
        if return_loss_terms:
            terms = {
                "uniform": term_uniform,
                "roi": term_roi,
                "diff": term_diff,
                "action": term_action,
            }
            if self.motion_head is not None:
                terms["motion"] = term_motion
            metrics["_terms"] = terms
        return total_loss, metrics


def load_e23_slow(
    config_root: Path,
    base_checkpoint: Path,
    e8a0_checkpoint: Path,
    stats_path: Path = DYNAMIC_STATS,
    *,
    roi_mode: str = "task_roi",
    roi_alpha: float = 4.0,
    diff_weight: float = 0.5,
    prior_scale: float = UNIFIED_224PX_SCALE,
    prior_alphas: tuple[float, float, float, float] = UNIFIED_224PX_ALPHAS,
    motion_head_enabled: bool = False,
    motion_loss_weight: float = 0.05,
    motion_huber_delta: float = 4.0,
    detach_motion_head: bool = False,
    text_encoder: bool = False,
) -> E23Slow:
    Path(stats_path).resolve(strict=True)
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
    model = E23Slow(
        base,
        roi_mode=roi_mode,
        roi_alpha=roi_alpha,
        diff_weight=diff_weight,
        prior_scale=prior_scale,
        prior_alphas=prior_alphas,
        video_time_mode="tv1000",
        motion_head_enabled=motion_head_enabled,
        motion_loss_weight=motion_loss_weight,
        motion_huber_delta=motion_huber_delta,
        detach_motion_head=detach_motion_head,
    ).to(base.device, dtype=base.torch_dtype)
    model.load_e8a0_weights(e8a0_checkpoint)
    return model
