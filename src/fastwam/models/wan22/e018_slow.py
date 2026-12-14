"""E018 慢环模型：沿用 E8.A0 原生全 30 层 LoRA + modulation + action_expert，零推理延迟增量。

训练目标：
- 视频默认采用 tv1000（100% 锁定单步部署端点，消除真值加噪泄漏，保留 mix50 兼容对照开关）
- 全 4 未来槽（0-800 ms）均等守恒权重，拼缝列 13/14 置零，每槽主/腕 50%:50% 守恒
- 主视角 w<13 采用臂屏蔽 flow_14 连续 ROI（含尾部 exo_fut_next_valid 保护）与槽内均值 1.0 归一化
- 全 4 槽 3 对相邻槽间差分均值（0.5 * mean_{k=0..2}），空间权重取相邻两槽并集并独立归一化
"""

from __future__ import annotations

from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.datasets.lerobot.e006_dataset import FUTURE_SLOTS

from .e006_slow import E006Slow

FROZEN_BACKFILL_PREFIXES = (
    "base.video_expert.patch_embedding.",
    "base.video_expert.time_embedding.",
    "base.video_expert.time_projection.",
    "base.proprio_encoder.",
)


class E018Slow(E006Slow):
    """E018 慢环：结构与推理路径与 E8.A0 完全同构，导出权重 100% 兼容 serve_e006.py。"""

    def __init__(self, base, *, use_roi: bool = True, diff_weight: float = 0.5, video_time_mode: str = "tv1000"):
        super().__init__(base, group="A0")
        if video_time_mode not in ("tv1000", "mix50"):
            raise ValueError(f"不支持的 video_time_mode：{video_time_mode}")
        self.use_roi = bool(use_roi)
        self.diff_weight = float(diff_weight)
        self.video_time_mode = str(video_time_mode)
        # 记录 E006Slow 原生可训练键集合（serve_e006.py 强校验 allowed 集合）
        self.e006_allowed_keys = frozenset(
            name for name, param in self.named_parameters() if param.requires_grad
        )
        # 冻结 patch/time/proprio 四个模块，其余（30 层 LoRA + modulation + head + action_expert）保持可训练
        expert = self.base.video_expert
        for module in (expert.patch_embedding, expert.time_embedding, expert.time_projection, self.base.proprio_encoder):
            module.requires_grad_(False)
        self.frozen_backfill_keys = frozenset(
            k for k in self.e006_allowed_keys if k.startswith(FROZEN_BACKFILL_PREFIXES)
        )
        self._frozen_snapshot: dict[str, torch.Tensor] = {}

    def load_e8a0_weights(self, e8a0_path: Path) -> dict:
        """从 E8.A0 检查点严格加载全部键并缓存冻结模块初值供导出回填与零变动断言。"""
        ckpt = torch.load(e8a0_path, map_location="cpu", weights_only=True)
        model_sd = ckpt["model"]
        if set(model_sd.keys()) != set(self.e006_allowed_keys):
            missing = set(self.e006_allowed_keys) - set(model_sd.keys())
            extra = set(model_sd.keys()) - set(self.e006_allowed_keys)
            raise RuntimeError(f"E8.A0 权重键与 E006Slow(A0) 不匹配：missing={len(missing)}, extra={len(extra)}")
        self.load_state_dict(model_sd, strict=False)
        # 保存冻结键精确快照（用于导出回填与最大绝对差 == 0.0 断言）
        param_map = dict(self.named_parameters())
        self._frozen_snapshot = {
            k: param_map[k].detach().cpu().clone() for k in self.frozen_backfill_keys
        }
        return ckpt.get("config", {})

    def verify_frozen_unchanged(self) -> float:
        """核验全部冻结回填键有限且最大绝对变动严格为 0.0。"""
        if not self._frozen_snapshot:
            raise RuntimeError("尚未调用 load_e8a0_weights 初始化冻结快照。")
        param_map = dict(self.named_parameters())
        max_diff = 0.0
        for k, ref in self._frozen_snapshot.items():
            cur = param_map[k].detach().cpu().float()
            ref_f = ref.float()
            if not torch.isfinite(cur).all().item() or not torch.isfinite(ref_f).all().item():
                raise RuntimeError(f"冻结参数包含非有限值：{k}")
            diff = float((cur - ref_f).abs().max().item())
            if diff > max_diff:
                max_diff = diff
        if max_diff != 0.0:
            raise RuntimeError(f"冻结参数发生非零漂移：max_abs_diff={max_diff}")
        return max_diff

    def export_e006_state_dict(self, master_params: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """构建完整 E006Slow(A0) 推理权重（可训练键取 master/模型当前值，冻结键原样回填）。"""
        self.verify_frozen_unchanged()
        param_map = dict(self.named_parameters())
        out: dict[str, torch.Tensor] = {}
        for k in self.e006_allowed_keys:
            if k in self.frozen_backfill_keys:
                out[k] = self._frozen_snapshot[k].to(dtype=param_map[k].dtype).cpu().clone()
            elif master_params is not None and k in master_params:
                out[k] = master_params[k].detach().to(dtype=param_map[k].dtype).cpu().clone()
            else:
                out[k] = param_map[k].detach().cpu().clone()
        if set(out.keys()) != set(self.e006_allowed_keys):
            raise RuntimeError("导出权重键集合与 serve_e006.py allowed 不一致。")
        return out

    def sample_batch_noise_and_times(
        self,
        size: int,
        future_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        *,
        endpoint_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """按有效批大小（如 16）统一采样 tv/ta/delays/噪声与批内打乱顺序，确保微批累积与全批严格等价。"""
        device, dtype = self.base.device, self.base.torch_dtype
        video_sched, action_sched = self.base.train_video_scheduler, self.base.train_action_scheduler
        delays = self.sample_delays(size, self.committed)
        if endpoint_only:
            tv = torch.full((size,), float(video_sched.num_train_timesteps), device=device, dtype=dtype)
            ta = torch.full((size,), float(action_sched.num_train_timesteps), device=device, dtype=dtype)
        else:
            # 保持与 mix50 完全相同的 RNG 消耗顺序，使同 seed 下 tv1000 与 mix50 的 ta 与两路噪声逐元素一致
            n_end = size // 2
            tv_end = torch.full((n_end,), float(video_sched.num_train_timesteps), device=device, dtype=dtype)
            tv_cont = video_sched.sample_training_t(size - n_end, device, dtype)
            perm = torch.randperm(size, device=device)
            tv_mix50 = torch.cat((tv_end, tv_cont), dim=0)[perm]
            if self.video_time_mode == "tv1000":
                tv = torch.full((size,), float(video_sched.num_train_timesteps), device=device, dtype=dtype)
            else:
                tv = tv_mix50
            # 动作时间步严格沿用 E006Slow 采样并保持强制覆写比例为 4/16 = 25%（独立随机打乱防锚定批首及与 tv 绑定）
            ta_raw = action_sched.sample_training_t(size, device, dtype)
            ta_raw[:min(4, size)] = action_sched.num_train_timesteps
            ta = ta_raw[torch.randperm(size, device=device)]
        video_noise = torch.randn((size, *future_shape), device=device, dtype=dtype)
        action_noise = torch.randn((size, *action_shape), device=device, dtype=dtype)
        return {
            "tv": tv,
            "ta": ta,
            "delays": delays,
            "video_noise": video_noise,
            "action_noise": action_noise,
        }

    def _build_main_roi_weights(
        self,
        exo_fut: torch.Tensor,
        exo_fut_next: torch.Tensor,
        exo_fut_next_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """构造全 4 槽主视角 w<13 均值守恒连续 ROI 权重 (B, 4, 14, 13) 与非空 ROI 掩码。"""
        # exo_fut / exo_fut_next: (B, 4, 2, 14, 14)
        mag_prev = exo_fut[:, :, :, :, :13].float().norm(dim=2)        # (B, 4, 14, 13)
        mag_next = exo_fut_next[:, :, :, :, :13].float().norm(dim=2)   # (B, 4, 14, 13)
        valid = exo_fut_next_valid[:, :, None, None].to(device=mag_prev.device)
        # 尾部越界槽仅使用到达前有效光流，禁止用截断历史流场冒充到达区
        mag = torch.where(valid, torch.maximum(mag_prev, mag_next), mag_prev)
        roi_mask = mag > 0.5
        if not self.use_roi:
            w_main = torch.ones_like(mag)
        else:
            w_raw = 1.0 + 9.0 * ((mag - 0.5) / 2.5).clamp(0.0, 1.0)
            w_main = w_raw / w_raw.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return w_main, roi_mask

    def forward(
        self,
        batch: dict,
        state_normalizer=None,
        *,
        zero_baseline: bool = False,
        endpoint_only: bool = False,
        sampled: dict[str, torch.Tensor] | None = None,
    ):
        device, dtype = self.base.device, self.base.torch_dtype
        history = batch["history"].to(device, dtype=dtype, non_blocking=True)
        future = batch["future"].to(device, dtype=dtype, non_blocking=True)
        action = batch["action"].to(device, dtype=dtype, non_blocking=True)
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
        video_target = video_sched.training_target(future, video_noise, tv).float()    # (B, 48, 4, 14, 28)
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
            video = self._video_inputs(history, noisy_video, tv, context, context_mask)
            encoded_action = self._action_inputs(noisy_action, torch.where(clean, 0, ta[:, None]), context, context_mask)
            pred_video, pred_action = self._joint(video, encoded_action, clean)
            vel_err = pred_video.float() - video_target
            action_error = (pred_action.float() - action_target).square().mean(dim=2)

        # 全画布逐空间网格通道均方误差：(B, 4, 14, 28)，拼缝列 13/14 屏蔽置 0
        sq_err = vel_err.square().mean(dim=1)  # (B, 4, 14, 28)
        main_err = sq_err[:, :, :, :13]        # (B, 4, 14, 13)
        wrist_err = sq_err[:, :, :, 15:]       # (B, 4, 14, 13)

        w_main, roi_mask = self._build_main_roi_weights(exo_fut, exo_fut_next, exo_fut_next_valid)
        # 每槽主视角与腕部各自归一化均值 1.0，再按 50% : 50% 严格守恒汇总，全 4 槽均等 [1,1,1,1]
        main_slot_loss = (main_err * w_main).mean(dim=(2, 3))    # (B, 4)
        wrist_slot_loss = wrist_err.mean(dim=(2, 3))             # (B, 4)
        weighted_video_mse = (0.5 * main_slot_loss + 0.5 * wrist_slot_loss).mean()

        # 全 4 槽 3 对相邻槽间差分（显式取 3 对均值，空间权重取两槽并集独立归一化至均值 1.0）
        main_vel_err = vel_err[:, :, :, :, :13]                  # (B, 48, 4, 14, 13)
        diff_sq = (main_vel_err[:, :, 1:] - main_vel_err[:, :, :-1]).square().mean(dim=1)  # (B, 3, 14, 13)
        w_diff_raw = torch.maximum(w_main[:, :-1], w_main[:, 1:])  # (B, 3, 14, 13)
        w_diff = w_diff_raw / w_diff_raw.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        per_pair_diff = (diff_sq * w_diff).sum(dim=(2, 3)) / w_diff.sum(dim=(2, 3)).clamp_min(1e-6)  # (B, 3)
        diff_mse = per_pair_diff.mean()
        diff_loss = self.diff_weight * diff_mse

        roi_err_sum = main_err[roi_mask].sum() if roi_mask.any() else main_err.new_zeros(())
        roi_err_count = roi_mask.sum().to(dtype=main_err.dtype)
        exo_roi_mse = roi_err_sum / roi_err_count.clamp_min(1.0)
        action_mse = ((action_error * ~clean).sum(dim=1) / (~clean).sum(dim=1)).mean()
        video_loss = self.base.loss_lambda_video * (weighted_video_mse + diff_loss)
        action_loss = self.base.loss_lambda_action * action_mse
        return video_loss + action_loss, {
            "video_loss": video_loss.detach(),
            "action_loss": action_loss.detach(),
            "video_mse": sq_err.detach().mean(),
            "weighted_video_mse": weighted_video_mse.detach(),
            "exo_roi_video_loss": exo_roi_mse.detach(),
            "roi_err_sum": roi_err_sum.detach(),
            "roi_err_count": roi_err_count.detach(),
            "diff_mse": diff_mse.detach(),
            "diff_loss": diff_loss.detach(),
            "action_mse": action_mse.detach(),
        }


def load_e018_slow(
    config_dir: Path,
    base_checkpoint: Path,
    e8a0_checkpoint: Path,
    *,
    use_roi: bool = True,
    diff_weight: float = 0.5,
    video_time_mode: str = "tv1000",
    text_encoder: bool = False,
) -> tuple[E018Slow, dict]:
    """严格对齐 E006Slow(sim_libero, bfloat16, cuda) 加载官方底座 -> 构 E018Slow -> 加载 E8.A0 权重与冻结快照。"""
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_joint_2cam224_1e-4",
            "model=fastwam_joint",
            "model.skip_dit_load_from_pretrain=true",
            "model.action_dit_pretrained_path=null",
            f"model.load_text_encoder={str(text_encoder).lower()}",
        ])
    base = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    base.load_checkpoint(str(base_checkpoint))
    model = E018Slow(base, use_roi=use_roi, diff_weight=diff_weight, video_time_mode=video_time_mode).to(base.device, dtype=base.torch_dtype)
    e8a0_cfg = model.load_e8a0_weights(e8a0_checkpoint)
    return model, e8a0_cfg
