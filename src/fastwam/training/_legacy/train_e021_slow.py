"""E021 慢环训练与门控 4 脚本（A5 衰减加速度先验 + 底层 10 层视频注入 + 增量 LoRA + 低 LR 动作专家）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from fastwam.datasets.lerobot.e020_dataset import E020Dataset
from fastwam.models.wan22.e021_slow import (
    E021_DELTA_LORA_ALPHA,
    E021_DELTA_LORA_RANK,
    E021_VIDEO_ADAPTER_LAYERS,
    load_e21_slow,
)
from .train_e018_slow import (
    ICTGPU_BASE_CKPT,
    ICTGPU_STATS_JSON,
    DeterministicBatchSampler,
    build_all180_val_indices,
    restore_resume_state,
    save_resume_state,
    slice_batch,
    slice_sampled,
)
from .train_e020_slow import (
    DYNAMIC_STATS_SHA256,
    ICTGPU_A0_CKPT,
    _collate_e020_batch,
    diagnose_exo_direction_reversal,
    evaluate_endpoint_val_e020,
    lr_multiplier_e020,
)


def build_e021_optimizer(
    model,
    *,
    video_delta_lora_lr: float = 3e-5,
    action_lr: float = 1e-5,
    exo_lr: float = 1e-4,
    weight_decay: float = 1e-2,
) -> tuple[dict[str, torch.nn.Parameter], dict[str, torch.Tensor], torch.optim.Optimizer]:
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise RuntimeError("未找到任何可训练参数。")
    master = {k: p.detach().float().clone().requires_grad_(True) for k, p in trainable.items()}
    groups: dict[str, list[torch.Tensor]] = {
        "vdelta_decay": [], "vdelta_no_decay": [],
        "act_decay": [], "act_no_decay": [],
        "exo_decay": [], "exo_no_decay": [],
    }
    for k, p in trainable.items():
        m = master[k]
        is_exo = (k in model.exo_param_names) or (k in getattr(model, "motion_head_param_names", ()))
        is_vdelta = k in model.delta_lora_param_names
        no_wd = (
            (p.ndim < 2)
            or k.endswith(".modulation")
            or ("norm" in k)
            or k.endswith(("_spatial_pos", "_temporal_pos", "_horizon_pos", ".output.weight", ".delta_up.weight"))
            or k.endswith("motion_head.net.2.weight")
        )
        if is_exo:
            groups["exo_no_decay" if no_wd else "exo_decay"].append(m)
        elif is_vdelta:
            groups["vdelta_no_decay" if no_wd else "vdelta_decay"].append(m)
        elif k.startswith("base.action_expert."):
            groups["act_no_decay" if no_wd else "act_decay"].append(m)
        else:
            raise RuntimeError(f"E021 发现未归类的可训练参数（应已冻结）：{k}")

    param_groups = []
    for name, lr, wd in (
        ("vdelta_decay", video_delta_lora_lr, weight_decay),
        ("vdelta_no_decay", video_delta_lora_lr, 0.0),
        ("act_decay", action_lr, weight_decay),
        ("act_no_decay", action_lr, 0.0),
        ("exo_decay", exo_lr, weight_decay),
        ("exo_no_decay", exo_lr, 0.0),
    ):
        if groups[name]:
            param_groups.append({"name": name, "params": groups[name], "lr": lr, "base_lr": lr, "weight_decay": wd})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    return trainable, master, optimizer


def check_e021_gradients(
    model,
    trainable: dict[str, torch.nn.Parameter],
    zero_streaks: dict[str, int],
    *,
    opt_step: int,
    max_zero_streak: int = 50,
) -> dict:
    """逐层核验 10 层视频适配器、300 组增量 LoRA 与 A5 运动编码器梯度有限性与非零性。"""
    n_v_out_nz, n_v_qkv_nz, n_dup_nz, n_ddown_nz = 0, 0, 0, 0
    enc_sq = 0.0
    mh_sq = 0.0
    mh_last_nz = 0
    for k, p in trainable.items():
        if p.grad is None:
            raise RuntimeError(f"opt_step={opt_step} 可训练参数缺少梯度：{k}")
        g = p.grad.detach().float()
        if not torch.isfinite(g).all().item():
            raise RuntimeError(f"opt_step={opt_step} 参数梯度非有限：{k}")
        gn = float(g.norm().item())
        if k.startswith("exo_encoder."):
            enc_sq += gn * gn
            if opt_step >= 1:
                zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1
        elif k.startswith("motion_head."):
            mh_sq += gn * gn
            if k.endswith("net.2.weight"):
                mh_last_nz += int(gn > 0.0)
            if opt_step >= 1:
                zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1
        elif k.startswith("video_adapters."):
            if k.endswith(".output.weight"):
                n_v_out_nz += int(gn > 0.0)
                zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1
            else:
                n_v_qkv_nz += int(gn > 0.0)
                if opt_step >= 1:
                    zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1
        elif k in model.delta_lora_param_names:
            if ".delta_up." in k:
                n_dup_nz += int(gn > 0.0)
                zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1
            else:
                n_ddown_nz += int(gn > 0.0)
                if opt_step >= 1:
                    zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1

    expected_v = len(model.video_adapters)
    if opt_step == 0 and (n_v_out_nz != expected_v or n_dup_nz != 300):
        raise RuntimeError(
            f"opt_step=0 零初始化层梯度未全非零：v_out_nz={n_v_out_nz}/{expected_v}, delta_up_nz={n_dup_nz}/300"
        )
    for k, st in zero_streaks.items():
        if st >= max_zero_streak:
            raise RuntimeError(f"E021 参数连续 {st} 步零梯度熔断：{k}")
    return {
        "v_out_nz": n_v_out_nz,
        "v_qkv_nz": n_v_qkv_nz,
        "delta_up_nz": n_dup_nz,
        "delta_down_nz": n_ddown_nz,
        "exo_enc_grad_norm": math.sqrt(enc_sq),
        "motion_head_grad_norm": math.sqrt(mh_sq),
        "mh_last_nz": mh_last_nz,
        "max_zero_streak": max(zero_streaks.values(), default=0),
    }


def step_effective_batch_e021(
    model,
    batch: dict,
    trainable: dict[str, torch.nn.Parameter],
    master: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    zero_streaks: dict[str, int],
    *,
    opt_step: int,
    micro_batch_size: int,
    lr_mult: float,
    grad_clip: float = 1.0,
    sampled: dict[str, torch.Tensor] | None = None,
    dry_run_only_grad: bool = False,
    dry_run_grad_keys: tuple[str, ...] | None = None,
) -> dict:
    bs = int(batch["history"].shape[0])
    if bs % micro_batch_size != 0:
        raise RuntimeError(f"批大小 {bs} 不能被 micro_batch_size={micro_batch_size} 整除。")
    n_micro = bs // micro_batch_size
    if sampled is None:
        sampled = model.sample_batch_noise_and_times(
            bs, tuple(batch["future"].shape[1:]), tuple(batch["action"].shape[1:]), endpoint_only=False
        )
    for p in trainable.values():
        p.grad = None
    optimizer.zero_grad(set_to_none=True)

    keys = ("video_loss", "action_loss", "video_mse", "l_uniform", "l_exo_roi", "l_diff",
            "main_mse", "wrist_mse", "bg_main_mse", "action_mse")
    acc = {k: 0.0 for k in keys}
    acc["loss"] = 0.0
    acc["motion_loss"] = 0.0
    roi_sum_tot, roi_cnt_tot, arm_sum_tot, arm_cnt_tot, arm_w_max = 0.0, 0.0, 0.0, 0.0, 0.0
    mot_cnt_tot, mot_loss_weighted = 0.0, 0.0
    o_l2, o_p_l2, o_cnt, s_l2, s_p_l2, s_cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    batch_mot_denom = float(batch["motion_gt_mask"].sum().item()) if "motion_gt_mask" in batch else None
    batch_act_denom = float(batch["action_loss_mask"].sum().item()) if "action_loss_mask" in batch else None
    if batch_act_denom is not None and batch_act_denom <= 0.0:
        raise RuntimeError("整批有效动作窗口数 action_loss_mask 之和为 0，拒绝空动作反传。")
    for m_idx in range(n_micro):
        s, e = m_idx * micro_batch_size, (m_idx + 1) * micro_batch_size
        mb = slice_batch(batch, s, e)
        ms = slice_sampled(sampled, s, e)
        extra_kw = {}
        if batch_mot_denom is not None:
            extra_kw["motion_norm_denom"] = batch_mot_denom
        if batch_act_denom is not None:
            extra_kw["action_norm_denom"] = batch_act_denom
        loss, parts = model(mb, sampled=ms, **extra_kw)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"训练微批 {m_idx} 出现非有限损失：{loss.item()}")
        use_exact_act = (batch_act_denom is not None) and ("video_loss_tensor" in parts) and ("action_term_exact" in parts)
        use_exact_mot = (batch_mot_denom is not None) and ("motion_term_exact" in parts)
        if use_exact_act or use_exact_mot:
            # 精确整批有效窗口归一化：video 按微批等权，action 按全批有效窗口总数 W_total 归一化，motion 按全批有效槽总数归一化
            v_part = parts["video_loss_tensor"] / float(n_micro)
            a_part = parts["action_term_exact"] if use_exact_act else (parts["action_term_exact"] / float(n_micro))
            m_part = parts["motion_term_exact"] if use_exact_mot else (parts["motion_term_exact"] / float(n_micro))
            bw_loss = v_part + a_part + m_part
            bw_loss.backward()
            acc["loss"] += float(bw_loss.detach().item())
            acc["action_loss"] += float(a_part.detach().item())
            acc["action_mse"] += float(parts["action_mse"].item()) if use_exact_act else float(parts["action_mse"].item()) / n_micro
            acc["motion_loss"] += float(m_part.detach().item())
            if use_exact_mot:
                mot_loss_weighted += float(parts["l_motion"].item()) * batch_mot_denom
            for k in keys:
                if k not in ("action_loss", "action_mse"):
                    acc[k] += float(parts[k].item()) / n_micro
        else:
            (loss / float(n_micro)).backward()
            acc["loss"] += float(loss.detach().item()) / n_micro
            for k in keys:
                acc[k] += float(parts[k].item()) / n_micro
        roi_sum_tot += float(parts["roi_err_sum"].item())
        roi_cnt_tot += float(parts["roi_err_count"].item())
        arm_sum_tot += float(parts["arm_err_sum"].item())
        arm_cnt_tot += float(parts["arm_mask_count"].item())
        arm_w_max = max(arm_w_max, float(parts["arm_roi_weight_max"].item()))
        if "motion_mask_count" in parts:
            mc = float(parts["motion_mask_count"].item())
            mot_cnt_tot += mc
            if batch_mot_denom is None:
                mot_loss_weighted += float(parts["l_motion"].item()) * mc
                acc["motion_loss"] += float(parts["motion_loss"].item()) / n_micro
            o_l2 += float(parts["motion_orig_l2_sum"].item())
            o_p_l2 += float(parts["motion_orig_prior_l2_sum"].item())
            o_cnt += float(parts["motion_orig_count"].item())
            s_l2 += float(parts["motion_surf_l2_sum"].item())
            s_p_l2 += float(parts["motion_surf_prior_l2_sum"].item())
            s_cnt += float(parts["motion_surf_count"].item())
    acc["exo_roi_video_loss"] = roi_sum_tot / max(roi_cnt_tot, 1.0)
    acc["arm_mse"] = arm_sum_tot / max(arm_cnt_tot, 1.0)
    acc["arm_mask_count"] = arm_cnt_tot
    acc["arm_roi_weight_max"] = arm_w_max
    acc["l_motion"] = mot_loss_weighted / mot_cnt_tot if mot_cnt_tot > 0.0 else 0.0
    acc["motion_mask_count"] = mot_cnt_tot
    acc["motion_orig_l2"] = (o_l2 / o_cnt) if o_cnt > 0.0 else None
    acc["motion_orig_prior_l2"] = (o_p_l2 / o_cnt) if o_cnt > 0.0 else None
    acc["motion_surf_l2"] = (s_l2 / s_cnt) if s_cnt > 0.0 else None
    acc["motion_surf_prior_l2"] = (s_p_l2 / s_cnt) if s_cnt > 0.0 else None

    if dry_run_only_grad:
        keys_g = sorted(dry_run_grad_keys) if dry_run_grad_keys is not None else sorted(trainable)
        gvec = torch.cat([
            (trainable[k].grad.detach().float().reshape(-1) if trainable[k].grad is not None
             else torch.zeros(trainable[k].numel(), device=model.base.device, dtype=torch.float32))
            for k in keys_g
        ])
        for p in trainable.values():
            p.grad = None
        optimizer.zero_grad(set_to_none=True)
        acc["dry_run_grad_vec"] = gvec
        return acc

    ad_stats = check_e021_gradients(model, trainable, zero_streaks, opt_step=opt_step)
    v_sq, a_sq, e_sq = 0.0, 0.0, 0.0
    for k, p in trainable.items():
        g = p.grad.detach().float()
        master[k].grad = g
        gn2 = float(g.square().sum().item())
        if k in model.exo_param_names or k in getattr(model, "motion_head_param_names", ()):
            e_sq += gn2
        elif k.startswith("base.action_expert."):
            a_sq += gn2
        else:
            v_sq += gn2
        p.grad = None

    total_norm = float(torch.nn.utils.clip_grad_norm_(list(master.values()), grad_clip).item())
    if not math.isfinite(total_norm):
        raise RuntimeError(f"opt_step={opt_step} 裁剪前总梯度范数非有限：{total_norm}")
    for pg in optimizer.param_groups:
        pg["lr"] = pg["base_lr"] * lr_mult
    optimizer.step()
    with torch.no_grad():
        for k, p in trainable.items():
            if not torch.isfinite(master[k]).all().item():
                raise RuntimeError(f"opt_step={opt_step} 更新后 FP32 主权重非有限：{k}")
            p.copy_(master[k].to(dtype=p.dtype))

    acc["video_delta_grad_norm"] = math.sqrt(v_sq)
    acc["action_grad_norm"] = math.sqrt(a_sq)
    acc["exo_grad_norm"] = math.sqrt(e_sq)
    acc["total_grad_norm"] = total_norm
    acc["clipped"] = 1.0 if total_norm > grad_clip else 0.0
    acc.update(ad_stats)
    return acc


def diagnose_grad_terms_e021(model, batch: dict, trainable: dict[str, torch.nn.Parameter], micro_batch_size: int) -> dict:
    """在 600 个动态增量 LoRA 参数上计算四项裁剪前梯度范数与余弦夹角。"""
    shared_keys = sorted(k for k in trainable if k in model.delta_lora_param_names)
    if len(shared_keys) != 600:
        raise RuntimeError(f"期望 600 个增量 LoRA 共享参数，实得 {len(shared_keys)}")
    mb = slice_batch(batch, 0, min(micro_batch_size, int(batch["history"].shape[0])))
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(2021)
        sampled = model.sample_batch_noise_and_times(
            int(mb["history"].shape[0]), tuple(mb["future"].shape[1:]), tuple(mb["action"].shape[1:]), endpoint_only=True
        )
    grads: dict[str, torch.Tensor] = {}
    for term_name in ("uniform", "roi", "diff", "action"):
        for p in trainable.values():
            p.grad = None
        _, parts = model(mb, sampled=sampled, return_loss_terms=True)
        parts["_terms"][term_name].backward()
        vecs = [
            trainable[k].grad.detach().float().reshape(-1)
            if trainable[k].grad is not None
            else torch.zeros(trainable[k].numel(), device=model.base.device, dtype=torch.float32)
            for k in shared_keys
        ]
        gvec = torch.cat(vecs)
        if not torch.isfinite(gvec).all().item():
            raise RuntimeError(f"四项梯度诊断出现非有限值：{term_name}")
        grads[term_name] = gvec
        for p in trainable.values():
            p.grad = None
    norms = {k: float(v.norm().item()) for k, v in grads.items()}

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float | None:
        denom = float(a.norm().item() * b.norm().item())
        return float(torch.dot(a, b).item() / denom) if denom > 1e-12 else None

    return {
        "shared_param_count": len(shared_keys),
        "shared_grad_norms": norms,
        "cos_action_uniform": _cos(grads["action"], grads["uniform"]),
        "cos_action_roi": _cos(grads["action"], grads["roi"]),
        "cos_action_diff": _cos(grads["action"], grads["diff"]),
        "cos_roi_uniform": _cos(grads["roi"], grads["uniform"]),
    }


def save_e021_checkpoint(
    path: Path,
    model,
    master: dict[str, torch.Tensor] | None,
    *,
    step: int,
    args: argparse.Namespace,
    metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "model": model.export_e021_state_dict(master_params=master),
        "config": {
            "experiment": "E021",
            "group": "A5_Low10_DeltaLoRA",
            "base_checkpoint": ICTGPU_BASE_CKPT,
            "a0_checkpoint": ICTGPU_A0_CKPT,
            "dataset_stats": ICTGPU_STATS_JSON,
            "dataset_stats_sha256_prefix": DYNAMIC_STATS_SHA256,
            "video_time_mode": "tv1000",
            "roi_alpha": float(args.roi_alpha),
            "diff_weight": float(args.diff_weight),
            "video_delta_lora_lr": float(args.video_delta_lora_lr),
            "action_lr": float(args.action_lr),
            "exo_lr": float(args.exo_lr),
            "batch_size": int(args.batch_size),
            "steps": int(args.steps),
            "exo_hist_slots": 3,
            "video_adapter_layers": E021_VIDEO_ADAPTER_LAYERS,
            "action_adapter_layers": 0,
            "delta_lora_rank": E021_DELTA_LORA_RANK,
            "delta_lora_alpha": E021_DELTA_LORA_ALPHA,
            "fp32_master_weights": True,
        },
        "metrics": metrics,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-root", type=Path, required=True)
    p.add_argument("--base-checkpoint", type=Path, required=True)
    p.add_argument("--e8a0-checkpoint", type=Path, required=True)
    p.add_argument("--dataset-stats", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--latent-root", type=Path, required=True)
    p.add_argument("--text-root", type=Path, required=True)
    p.add_argument("--flow14-loss-root", type=Path, required=True)
    p.add_argument("--flow14-input-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--video-delta-lora-lr", type=float, default=3e-5)
    p.add_argument("--action-lr", type=float, default=1e-5)
    p.add_argument("--exo-lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--roi-alpha", type=float, default=4.0)
    p.add_argument("--diff-weight", type=float, default=0.5)
    p.add_argument("--sample-stride", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--gate4", action="store_true")
    p.add_argument("--gate4-steps", type=int, default=100)
    p.add_argument("--require-gate4", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    return p.parse_args()


def run_gate4_e021(args, model, tr_ds, va_ds, val_indices, trainable, master, optimizer, sampler, zero_streaks, cur_train_cfg, stats_sha, a0_sha, zero_val, step0_val, diag_batch, act_diff, vid_diff):
    save_e021_checkpoint(args.out_dir / "gate4_step0_export.pt", model, master, step=0, args=args, metrics=step0_val)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    step0_grad, step1_grad = None, None
    max_arm_w = float(step0_val["arm_roi_weight_max"])
    grad_anomalies: list[int] = []
    for step in range(args.gate4_steps):
        batch = _collate_e020_batch(tr_ds, sampler.next_batch_indices())
        row = step_effective_batch_e021(
            model, batch, trainable, master, optimizer, zero_streaks,
            opt_step=step, micro_batch_size=args.micro_batch_size,
            lr_mult=lr_multiplier_e020(step, args.warmup_steps),
        )
        max_arm_w = max(max_arm_w, float(row["arm_roi_weight_max"]))
        if max_arm_w != 0.0:
            raise RuntimeError(f"Gate 4 step={step} 检测到手臂区非零额外权重：{max_arm_w}")
        if step == 0:
            step0_grad = row
        else:
            if step == 1:
                step1_grad = row
            if (
                row["exo_enc_grad_norm"] <= 0.0
                or row["v_out_nz"] != E021_VIDEO_ADAPTER_LAYERS
                or row["v_qkv_nz"] != 3 * E021_VIDEO_ADAPTER_LAYERS
                or row["delta_up_nz"] != 300
                or row["delta_down_nz"] != 300
            ):
                grad_anomalies.append(step)
        if (step + 1) % 25 == 0:
            print(f"[E021 Gate4 {step+1}/{args.gate4_steps}] loss={row['loss']:.4f} act={row['action_mse']:.5f} exo_g={row['exo_grad_norm']:.4f} vd_g={row['video_delta_grad_norm']:.4f}", flush=True)

    short_val = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size)
    g_diag = diagnose_grad_terms_e021(model, diag_batch, trainable, args.micro_batch_size)
    d_diag = diagnose_exo_direction_reversal(model, diag_batch, args.micro_batch_size)

    resume_pt = args.out_dir / "gate4_resume.pt"
    save_resume_state(master, optimizer, args.gate4_steps, epoch=sampler.epoch, cursor=sampler.cursor, resume_cfg=cur_train_cfg, path=resume_pt)
    idx_a = sampler.next_batch_indices()
    step_effective_batch_e021(model, _collate_e020_batch(tr_ds, idx_a), trainable, master, optimizer, dict(zero_streaks), opt_step=args.gate4_steps, micro_batch_size=args.micro_batch_size, lr_mult=lr_multiplier_e020(args.gate4_steps, args.warmup_steps))
    master_a = {k: v.detach().cpu().clone() for k, v in master.items()}

    _, r_epoch, r_cursor = restore_resume_state(resume_pt, trainable, master, optimizer, expected_cfg=cur_train_cfg)
    sampler = DeterministicBatchSampler(len(tr_ds), args.batch_size, seed=args.seed, epoch=r_epoch, cursor=r_cursor)
    idx_b = sampler.next_batch_indices()
    if idx_a != idx_b:
        raise RuntimeError("断点恢复后采样器批索引序列不一致。")
    step_effective_batch_e021(model, _collate_e020_batch(tr_ds, idx_b), trainable, master, optimizer, dict(zero_streaks), opt_step=args.gate4_steps, micro_batch_size=args.micro_batch_size, lr_mult=lr_multiplier_e020(args.gate4_steps, args.warmup_steps))
    diff_pairs = [(k, float((master[k].detach().cpu() - master_a[k]).abs().max().item())) for k in master_a]
    resume_diff_param, resume_diff = max(diff_pairs, key=lambda kv: kv[1])
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    model.verify_frozen_unchanged()

    passed = (
        math.isfinite(short_val["loss"])
        and short_val["loss"] < zero_val["loss"]
        and act_diff == 0.0 and vid_diff == 0.0
        and max_arm_w == 0.0 and len(grad_anomalies) == 0
        and step1_grad is not None and resume_diff < 1e-5
    )
    report = {
        "passed": bool(passed), "gate4_steps": int(args.gate4_steps),
        "dataset_stats_sha256_prefix": stats_sha, "a0_sha256_prefix": a0_sha,
        "train_cfg": cur_train_cfg, "cross_node_verified": False, "f1_online_offline_passed": False,
        "e8a0_step0_act_diff": act_diff, "e8a0_step0_vid_diff": vid_diff,
        "max_arm_roi_weight": max_arm_w, "grad_anomaly_steps": grad_anomalies,
        "zero_baseline": zero_val, "step0_val": step0_val, "short_train_val": short_val,
        "step0_grad_stats": step0_grad, "step1_grad_stats": step1_grad,
        "grad_terms_diag": g_diag, "dir_rev_diag": d_diag,
        "resume_max_abs_diff": resume_diff, "resume_max_diff_param": resume_diff_param,
        "peak_vram_gib": peak_gib, "elapsed_sec": time.perf_counter() - t0,
    }
    (args.out_dir / "preflight_gate.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"local_gate4_passed": passed, "peak_vram_gib": round(peak_gib, 3), "resume_diff": resume_diff, "grad_anomalies": len(grad_anomalies), "step0_loss": round(step0_val["loss"], 5), "short_loss": round(short_val["loss"], 5)}, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit(2)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.enable_cudnn_sdp(False)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stats_sha = hashlib.sha256(args.dataset_stats.resolve(strict=True).read_bytes()).hexdigest()[:16]
    if stats_sha != DYNAMIC_STATS_SHA256:
        raise RuntimeError(f"dataset_stats SHA-256 校验失败：{stats_sha} != {DYNAMIC_STATS_SHA256}")
    a0_sha = hashlib.sha256(args.e8a0_checkpoint.resolve(strict=True).read_bytes()).hexdigest()[:16]
    a0_meta = torch.load(args.e8a0_checkpoint.resolve(strict=True), map_location="cpu", weights_only=True)
    if int(a0_meta.get("step", -1)) != 8000 or a0_meta.get("config", {}).get("group") != "A0":
        raise RuntimeError(f"初始化权重必须为 E8.A0 step=8000 group=A0，实得 step={a0_meta.get('step')}, group={a0_meta.get('config', {}).get('group')}")
    del a0_meta

    cur_train_cfg = {
        "roi_alpha": float(args.roi_alpha),
        "diff_weight": float(args.diff_weight),
        "video_delta_lora_lr": float(args.video_delta_lora_lr),
        "action_lr": float(args.action_lr),
        "exo_lr": float(args.exo_lr),
        "warmup_steps": int(args.warmup_steps),
        "batch_size": int(args.batch_size),
        "micro_batch_size": int(args.micro_batch_size),
        "sample_stride": int(args.sample_stride),
        "seed": int(args.seed),
    }

    if not args.gate4:
        if int(args.steps) != 1500 or int(args.sample_stride) != 1 or int(args.batch_size) != 16:
            raise RuntimeError(f"正式训练锁定 steps=1500, sample_stride=1, batch_size=16，实得 {args.steps}/{args.sample_stride}/{args.batch_size}")
        if args.require_gate4 is None:
            raise RuntimeError("正式训练必须通过 --require-gate4 传入完整过审的 Gate 4 验收报告。")
        g4_obj = json.loads(args.require_gate4.resolve(strict=True).read_text(encoding="utf-8"))
        bad_flags = [f for f in ("passed", "cross_node_verified", "f1_online_offline_passed") if g4_obj.get(f) is not True]
        if bad_flags:
            raise RuntimeError(f"Gate 4 报告未完整通过：{bad_flags}")
        if (
            int(g4_obj.get("gate4_steps", 0)) != 100
            or g4_obj.get("dataset_stats_sha256_prefix") != DYNAMIC_STATS_SHA256
            or g4_obj.get("a0_sha256_prefix") != a0_sha
            or g4_obj.get("train_cfg", {}) != cur_train_cfg
        ):
            raise RuntimeError("Gate 4 报告与当前 E021 训练配置、统计量或 A0 摘要不一致。")

    tr_ds = E020Dataset(args.dataset_root, args.latent_root, args.text_root, args.flow14_loss_root, args.flow14_input_root, args.dataset_stats, sample_stride=args.sample_stride, split="train")
    va_ds = E020Dataset(args.dataset_root, args.latent_root, args.text_root, args.flow14_loss_root, args.flow14_input_root, args.dataset_stats, sample_stride=args.sample_stride, split="val")
    for ep_idx in range(len(tr_ds.episodes)):
        st_ep = tr_ds._load_episode_arrays(ep_idx)[0] if hasattr(tr_ds, "_load_episode_arrays") else tr_ds[tr_ds.ends[ep_idx] - 1]["proprio"]
        st_t = torch.as_tensor(st_ep, dtype=torch.float32)
        if st_t.shape[-1] != 8 or not torch.isfinite(st_t).all().item() or float(st_t.min()) < -1.0 - 1e-5 or float(st_t.max()) > 1.0 + 1e-5:
            raise RuntimeError(f"训练轨迹 {ep_idx} 本体维度/范围异常。")

    val_indices = build_all180_val_indices(va_ds, per_ep=2)
    model = load_e21_slow(args.config_root, args.base_checkpoint, args.e8a0_checkpoint, args.dataset_stats, roi_alpha=args.roi_alpha, diff_weight=args.diff_weight).train()
    trainable, master, optimizer = build_e021_optimizer(model, video_delta_lora_lr=args.video_delta_lora_lr, action_lr=args.action_lr, exo_lr=args.exo_lr)
    sampler = DeterministicBatchSampler(len(tr_ds), args.batch_size, seed=args.seed)
    zero_streaks: dict[str, int] = {}

    zero_val = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size, zero_baseline=True)
    step0_val = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size, zero_baseline=False)
    stride_diag = max(1, len(val_indices) // args.batch_size)
    diag_batch = _collate_e020_batch(va_ds, [val_indices[(i * stride_diag) % len(val_indices)] for i in range(args.batch_size)])
    step0_dir = diagnose_exo_direction_reversal(model, diag_batch, args.micro_batch_size)

    with torch.no_grad():
        was_t = model.training
        model.eval()
        mb0 = slice_batch(diag_batch, 0, min(2, args.micro_batch_size))
        dev, dt = model.base.device, model.base.torch_dtype
        pref0 = torch.zeros((len(mb0["history"]), 0, model.base.action_expert.action_dim), device=dev, dtype=dt)
        a_ref, f_ref = model.predict(mb0["history"].to(dev, dtype=dt), pref0, mb0["proprio"], mb0["context"].to(dev, dtype=dt), mb0["context_mask"].to(dev), action_steps=1, exo_hist=mb0["exo_hist"].to(dev), seed=1701, bypass_exo=True)
        a_e21, f_e21 = model.predict(mb0["history"].to(dev, dtype=dt), pref0, mb0["proprio"], mb0["context"].to(dev, dtype=dt), mb0["context_mask"].to(dev), action_steps=1, exo_hist=mb0["exo_hist"].to(dev), seed=1701, bypass_exo=False)
        act_diff = float((a_e21.float() - a_ref.float()).abs().max().item())
        vid_diff = float((f_e21.float() - f_ref.float()).abs().max().item())
        model.train(was_t)
    if act_diff != 0.0 or vid_diff != 0.0:
        raise RuntimeError(f"opt_step=0 相对 E8.A0 非零偏移：act={act_diff}, vid={vid_diff}")

    if args.gate4:
        run_gate4_e021(args, model, tr_ds, va_ds, val_indices, trainable, master, optimizer, sampler, zero_streaks, cur_train_cfg, stats_sha, a0_sha, zero_val, step0_val, diag_batch, act_diff, vid_diff)
        return

    start_step, clipped_cnt, branch_grad_history = 0, 0, []
    if args.resume is not None:
        res_resolved = args.resume.resolve(strict=True)
        if res_resolved.parent != args.out_dir.resolve():
            raise RuntimeError("禁止跨目录恢复。")
        meta = json.loads(res_resolved.with_suffix(".meta.json").resolve(strict=True).read_text(encoding="utf-8"))
        start_step, r_epoch, r_cursor = restore_resume_state(res_resolved, trainable, master, optimizer, expected_cfg=cur_train_cfg)
        if int(meta.get("step", -1)) != start_step or meta.get("train_cfg") != cur_train_cfg:
            raise RuntimeError("断点元数据与权重步数或配置不一致。")
        sampler = DeterministicBatchSampler(len(tr_ds), args.batch_size, seed=args.seed, epoch=r_epoch, cursor=r_cursor)
        history = meta["history"]
        val_by_step = {int(k): v for k, v in meta["val_by_step"].items()}
        clipped_cnt = int(meta["clipped_cnt"])
        branch_grad_history = meta["branch_grad_history"]
        zero_streaks.update({k: int(v) for k, v in meta["zero_streaks"].items()})
    else:
        history = [{"step": 0, "val": step0_val, "grad_terms": diagnose_grad_terms_e021(model, diag_batch, trainable, args.micro_batch_size), "dir_rev": step0_dir}]
        val_by_step = {0: step0_val}

    t0 = time.perf_counter()
    for step in range(start_step, args.steps):
        row = step_effective_batch_e021(
            model, _collate_e020_batch(tr_ds, sampler.next_batch_indices()), trainable, master, optimizer, zero_streaks,
            opt_step=step, micro_batch_size=args.micro_batch_size, lr_mult=lr_multiplier_e020(step, args.warmup_steps),
        )
        if float(row["arm_roi_weight_max"]) != 0.0:
            raise RuntimeError(f"step={step} 检测到手臂区非零额外权重：{row['arm_roi_weight_max']}")
        clipped_cnt += int(row["clipped"])
        cur = step + 1
        if cur % 50 == 0 or cur == args.steps:
            branch_grad_history.append({
                "step": cur, "video_delta_grad_norm": row["video_delta_grad_norm"],
                "action_grad_norm": row["action_grad_norm"], "exo_grad_norm": row["exo_grad_norm"],
                "total_grad_norm": row["total_grad_norm"], "clip_rate": clipped_cnt / cur,
            })
            print(f"[E021 {cur}/{args.steps}] loss={row['loss']:.4f} v={row['video_loss']:.4f} a={row['action_mse']:.5f} vd_g={row['video_delta_grad_norm']:.4f} exo_g={row['exo_grad_norm']:.4f} clip={clipped_cnt/cur:.2%}", flush=True)
        if cur % args.eval_every == 0 or cur == args.steps:
            val_m = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size)
            g_diag = diagnose_grad_terms_e021(model, diag_batch, trainable, args.micro_batch_size)
            d_diag = diagnose_exo_direction_reversal(model, diag_batch, args.micro_batch_size)
            val_by_step[cur] = val_m
            history.append({"step": cur, "val": val_m, "grad_terms": g_diag, "dir_rev": d_diag, "clip_rate": clipped_cnt / cur})
            print(f"[E021 VAL @{cur}] loss={val_m['loss']:.4f} act={val_m['action_mse']:.5f} roi={val_m['exo_roi_video_loss']:.4f} dir_k={d_diag['fut_k_rms_pos_vs_neg']:.5f} dir_a={d_diag['act_200_600ms_rms_pos_vs_neg']:.5f}", flush=True)
        if cur % args.save_every == 0 or cur == args.steps:
            save_e021_checkpoint(args.out_dir / f"step_{cur:06d}.pt", model, master, step=cur, args=args, metrics=val_by_step.get(cur, history[-1]["val"]))
            res_pt = args.out_dir / f"resume_step_{cur:06d}.pt"
            save_resume_state(master, optimizer, cur, epoch=sampler.epoch, cursor=sampler.cursor, resume_cfg=cur_train_cfg, path=res_pt)
            res_pt.with_suffix(".meta.json").write_text(json.dumps({
                "step": cur, "train_cfg": cur_train_cfg, "history": history,
                "val_by_step": {str(k): v for k, v in val_by_step.items()},
                "clipped_cnt": clipped_cnt, "branch_grad_history": branch_grad_history, "zero_streaks": zero_streaks,
            }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    model.verify_frozen_unchanged()

    s0_act = float(val_by_step[0]["action_mse"])
    chosen_step = 1000 if float(val_by_step[args.steps]["action_mse"]) > 1.10 * s0_act else args.steps
    chosen_ckpt = args.out_dir / f"step_{chosen_step:06d}.pt"
    if not chosen_ckpt.is_file():
        raise FileNotFoundError(f"选定权重文件不存在：{chosen_ckpt}")
    selected = {
        "selected_step": chosen_step, "selected_checkpoint": chosen_ckpt.name,
        "step0_action_mse": s0_act, "selected_action_mse": float(val_by_step[chosen_step]["action_mse"]),
        "ratio_vs_step0": float(val_by_step[chosen_step]["action_mse"]) / max(s0_act, 1e-12),
        "within_110pct": float(val_by_step[chosen_step]["action_mse"]) <= 1.10 * s0_act,
    }
    (args.out_dir / "selected_checkpoint.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "e021_train_summary.json").write_text(json.dumps({
        "experiment": "E021", "zero_baseline": zero_val, "step0_val": val_by_step[0],
        "selected": selected, "history": history, "branch_grad_history": branch_grad_history,
        "elapsed_sec": time.perf_counter() - t0, "peak_vram_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[E021] TRAIN_DONE selected={chosen_ckpt.name}", flush=True)


if __name__ == "__main__":
    main()
