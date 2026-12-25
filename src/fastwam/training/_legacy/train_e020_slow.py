"""E020 完整外源运动条件 WAM 训练与门控 4 脚本（全 30 层 LoRA + 29/30 零初值适配器 + tv1000 + 加法 ROI）。"""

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
from fastwam.models.wan22.e020_slow import load_e20_slow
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


ICTGPU_A0_CKPT = "/home/zhaopuhan/project/VLA/LIBERO-Dynamic/runs/E008-fullcanvas-dual-loop/E8.A0/train/step_008000.pt"
DYNAMIC_STATS_SHA256 = "0b2624091bbe8ac3"


def _collate_e020_batch(ds, idxs: list[int]) -> dict:
    from torch.utils.data._utils.collate import default_collate
    return default_collate([ds[i] for i in idxs])


def lr_multiplier_e020(opt_step: int, warmup: int = 50) -> float:
    """前 warmup 步线性升温，之后保持恒定学习率 1.0。"""
    if opt_step < warmup:
        return float(opt_step + 1) / float(max(warmup, 1))
    return 1.0


def build_e020_optimizer(
    model,
    *,
    base_lr: float = 3e-5,
    exo_lr: float = 1e-4,
    weight_decay: float = 1e-2,
) -> tuple[dict[str, torch.nn.Parameter], dict[str, torch.Tensor], torch.optim.Optimizer]:
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise RuntimeError("未找到任何可训练参数。")
    master = {k: p.detach().float().clone().requires_grad_(True) for k, p in trainable.items()}
    groups: dict[str, list[torch.Tensor]] = {
        "base_decay": [], "base_no_decay": [],
        "exo_decay": [], "exo_no_decay": [],
    }
    for k, p in trainable.items():
        m = master[k]
        is_exo = k in model.exo_param_names
        no_wd = (
            (p.ndim < 2)
            or k.endswith(".modulation")
            or ("norm" in k)
            or k.endswith((".spatial_pos", ".temporal_pos"))
            or (is_exo and k.endswith(".output.weight"))
        )
        if is_exo:
            groups["exo_no_decay" if no_wd else "exo_decay"].append(m)
        else:
            groups["base_no_decay" if no_wd else "base_decay"].append(m)

    param_groups = []
    for name, lr, wd in (
        ("base_decay", base_lr, weight_decay),
        ("base_no_decay", base_lr, 0.0),
        ("exo_decay", exo_lr, weight_decay),
        ("exo_no_decay", exo_lr, 0.0),
    ):
        if groups[name]:
            param_groups.append({"name": name, "params": groups[name], "lr": lr, "base_lr": lr, "weight_decay": wd})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    return trainable, master, optimizer


def check_adapter_gradients(
    model,
    trainable: dict[str, torch.nn.Parameter],
    zero_streaks: dict[str, int],
    *,
    opt_step: int,
    max_zero_streak: int = 50,
) -> dict:
    """每次优化器更新前逐层检查 29 层视频适配器、30 层动作适配器与编码器梯度。"""
    n_v_out_nz, n_a_out_nz, n_v_qkv_nz, n_a_qkv_nz = 0, 0, 0, 0
    enc_sq = 0.0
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
        elif k.startswith(("video_adapters.", "action_adapters.")):
            is_out = k.endswith(".output.weight")
            if is_out:
                if gn > 0.0:
                    if k.startswith("video_adapters."):
                        n_v_out_nz += 1
                    else:
                        n_a_out_nz += 1
                zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1
            else:
                if gn > 0.0:
                    if k.startswith("video_adapters."):
                        n_v_qkv_nz += 1
                    else:
                        n_a_qkv_nz += 1
                if opt_step >= 1:
                    zero_streaks[k] = 0 if gn > 0.0 else zero_streaks.get(k, 0) + 1
    expected_v, expected_a = len(model.video_adapters), len(model.action_adapters)
    if opt_step == 0 and (n_v_out_nz != expected_v or n_a_out_nz != expected_a):
        raise RuntimeError(
            f"opt_step=0 零初始化 output.weight 梯度未全层非零：v_out_nz={n_v_out_nz}/{expected_v}, a_out_nz={n_a_out_nz}/{expected_a}"
        )
    for k, st in zero_streaks.items():
        if st >= max_zero_streak:
            raise RuntimeError(f"适配器参数连续 {st} 步零梯度熔断：{k}")
    return {
        "v_out_nz": n_v_out_nz,
        "a_out_nz": n_a_out_nz,
        "v_qkv_nz": n_v_qkv_nz,
        "a_qkv_nz": n_a_qkv_nz,
        "expected_v_out": expected_v,
        "expected_a_out": expected_a,
        "expected_v_qkv": 3 * expected_v,
        "expected_a_qkv": 3 * expected_a,
        "exo_enc_grad_norm": math.sqrt(enc_sq),
        "max_zero_streak": max(zero_streaks.values(), default=0),
    }


def step_effective_batch_e020(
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
    roi_sum_tot, roi_cnt_tot, arm_sum_tot, arm_cnt_tot, arm_w_max = 0.0, 0.0, 0.0, 0.0, 0.0
    for m_idx in range(n_micro):
        s, e = m_idx * micro_batch_size, (m_idx + 1) * micro_batch_size
        mb = slice_batch(batch, s, e)
        ms = slice_sampled(sampled, s, e)
        loss, parts = model(mb, sampled=ms)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"训练微批 {m_idx} 出现非有限损失：{loss.item()}")
        (loss / float(n_micro)).backward()
        acc["loss"] += float(loss.detach().item()) / n_micro
        for k in keys:
            acc[k] += float(parts[k].item()) / n_micro
        roi_sum_tot += float(parts["roi_err_sum"].item())
        roi_cnt_tot += float(parts["roi_err_count"].item())
        arm_sum_tot += float(parts["arm_err_sum"].item())
        arm_cnt_tot += float(parts["arm_mask_count"].item())
        arm_w_max = max(arm_w_max, float(parts["arm_roi_weight_max"].item()))
    acc["exo_roi_video_loss"] = roi_sum_tot / max(roi_cnt_tot, 1.0)
    acc["arm_mse"] = arm_sum_tot / max(arm_cnt_tot, 1.0)
    acc["arm_mask_count"] = arm_cnt_tot
    acc["arm_roi_weight_max"] = arm_w_max

    ad_stats = check_adapter_gradients(model, trainable, zero_streaks, opt_step=opt_step)
    v_sq, a_sq, e_sq = 0.0, 0.0, 0.0
    for k, p in trainable.items():
        g = p.grad.detach().float()
        master[k].grad = g
        gn2 = float(g.square().sum().item())
        if k in model.exo_param_names:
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

    acc["video_grad_norm"] = math.sqrt(v_sq)
    acc["action_grad_norm"] = math.sqrt(a_sq)
    acc["exo_grad_norm"] = math.sqrt(e_sq)
    acc["total_grad_norm"] = total_norm
    acc["clipped"] = 1.0 if total_norm > grad_clip else 0.0
    acc.update(ad_stats)
    return acc


def diagnose_grad_terms(model, batch: dict, trainable: dict[str, torch.nn.Parameter], micro_batch_size: int) -> dict:
    """低频诊断：在共享 Video DiT 参数上按固定顺序分别计算四项裁剪前梯度范数与余弦夹角（None 补零对齐）。"""
    shared_keys = sorted(
        k for k in trainable if k.startswith("base.video_expert.") and ("lora_" in k or k.endswith(".modulation"))
    )
    if not shared_keys:
        raise RuntimeError("未找到共享 Video DiT 可训练参数。")
    mb = slice_batch(batch, 0, min(micro_batch_size, int(batch["history"].shape[0])))
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(2020)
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

    dims = {len(v) for v in grads.values()}
    if len(dims) != 1:
        raise RuntimeError(f"四项共享梯度向量长度不一致：{dims}")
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


@torch.no_grad()
def diagnose_exo_direction_reversal(model, batch: dict, micro_batch_size: int) -> dict:
    """低频方向反转诊断：固定噪声，仅反转外源流方向 (+exo vs -exo vs 0)，报未来 K/V 与动作响应。"""
    was_train = model.training
    model.eval()
    try:
        mb = slice_batch(batch, 0, min(micro_batch_size, int(batch["history"].shape[0])))
        device, dtype = model.base.device, model.base.torch_dtype
        history = mb["history"].to(device, dtype=dtype)
        proprio = mb["proprio"]
        context = mb["context"].to(device, dtype=dtype)
        context_mask = mb["context_mask"].to(device)
        prefix = torch.zeros((len(history), 0, model.base.action_expert.action_dim), device=device, dtype=dtype)
        exo_pos = mb["exo_hist"].to(device)
        exo_neg = -exo_pos
        exo_zero = torch.zeros_like(exo_pos)
        a_pos, f_pos, k_pos, v_pos = model.predict(
            history, prefix, proprio, context, context_mask, action_steps=1, exo_hist=exo_pos, seed=1701, return_future_kv=True
        )
        a_neg, f_neg, k_neg, v_neg = model.predict(
            history, prefix, proprio, context, context_mask, action_steps=1, exo_hist=exo_neg, seed=1701, return_future_kv=True
        )
        a_zero, f_zero, k_zero, v_zero = model.predict(
            history, prefix, proprio, context, context_mask, action_steps=1, exo_hist=exo_zero, seed=1701, return_future_kv=True
        )
        # 诚实报告 200-600ms (action[4:12]) 与全窗动作及高层未来 K/V 响应（物理坐标系沿目标方向投影由独立离线 3D 探针完成）
        out = {
            "act_rms_pos_vs_neg": float((a_pos.float() - a_neg.float()).square().mean().sqrt().item()),
            "act_rms_pos_vs_zero": float((a_pos.float() - a_zero.float()).square().mean().sqrt().item()),
            "act_200_600ms_rms_pos_vs_neg": float((a_pos[:, 4:12, :3].float() - a_neg[:, 4:12, :3].float()).square().mean().sqrt().item()),
            "act_200_600ms_rms_pos_vs_zero": float((a_pos[:, 4:12, :3].float() - a_zero[:, 4:12, :3].float()).square().mean().sqrt().item()),
            "vid_rms_pos_vs_neg": float((f_pos.float() - f_neg.float()).square().mean().sqrt().item()),
            "vid_rms_pos_vs_zero": float((f_pos.float() - f_zero.float()).square().mean().sqrt().item()),
            "fut_k_rms_pos_vs_neg": float((k_pos - k_neg).square().mean().sqrt().item()),
            "fut_v_rms_pos_vs_neg": float((v_pos - v_neg).square().mean().sqrt().item()),
            "fut_k_rms_pos_vs_zero": float((k_pos - k_zero).square().mean().sqrt().item()),
            "fut_v_rms_pos_vs_zero": float((v_pos - v_zero).square().mean().sqrt().item()),
        }
        if not all(math.isfinite(float(val)) for val in out.values()):
            raise RuntimeError(f"方向反转诊断出现非有限值：{out}")
        return out
    finally:
        model.train(was_train)


@torch.no_grad()
def evaluate_endpoint_val_e020(
    model,
    va_ds: E020Dataset,
    val_indices: list[int],
    *,
    micro_batch_size: int = 8,
    zero_baseline: bool = False,
) -> dict:
    was_train = model.training
    model.eval()
    try:
        keys = ("loss", "video_loss", "action_loss", "video_mse", "l_uniform", "l_exo_roi", "l_diff",
                "main_mse", "wrist_mse", "bg_main_mse", "action_mse")
        sums = {k: 0.0 for k in keys}
        roi_sum, roi_cnt, arm_sum, arm_cnt, n_tot, arm_w_max = 0.0, 0.0, 0.0, 0.0, 0, 0.0
        from torch.utils.data._utils.collate import default_collate
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(1701)
            for s in range(0, len(val_indices), micro_batch_size):
                idxs = val_indices[s:s + micro_batch_size]
                batch = default_collate([va_ds[i] for i in idxs])
                bs = len(idxs)
                loss, parts = model(batch, zero_baseline=zero_baseline, endpoint_only=True)
                sums["loss"] += float(loss.item()) * bs
                for k in keys[1:]:
                    sums[k] += float(parts[k].item()) * bs
                roi_sum += float(parts["roi_err_sum"].item())
                roi_cnt += float(parts["roi_err_count"].item())
                arm_sum += float(parts["arm_err_sum"].item())
                arm_cnt += float(parts["arm_mask_count"].item())
                arm_w_max = max(arm_w_max, float(parts["arm_roi_weight_max"].item()))
                n_tot += bs
        out = {k: sums[k] / max(n_tot, 1) for k in keys}
        out["exo_roi_video_loss"] = roi_sum / max(roi_cnt, 1.0)
        out["arm_mse"] = arm_sum / max(arm_cnt, 1.0)
        out["arm_mask_count"] = arm_cnt
        out["arm_roi_weight_max"] = arm_w_max
        out["n_windows"] = n_tot
        if not all(math.isfinite(float(v)) for k, v in out.items() if k != "n_windows"):
            raise RuntimeError(f"留出验证指标包含非有限值：{out}")
        return out
    finally:
        model.train(was_train)


def save_e020_checkpoint(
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
        "model": model.export_e020_state_dict(master_params=master),
        "config": {
            "experiment": "E020",
            "group": "A0_ExoCondFull",
            "base_checkpoint": ICTGPU_BASE_CKPT,
            "a0_checkpoint": ICTGPU_A0_CKPT,
            "dataset_stats": ICTGPU_STATS_JSON,
            "dataset_stats_sha256_prefix": DYNAMIC_STATS_SHA256,
            "video_time_mode": "tv1000",
            "roi_alpha": float(args.roi_alpha),
            "diff_weight": float(args.diff_weight),
            "base_lr": float(args.base_lr),
            "exo_lr": float(args.exo_lr),
            "batch_size": int(args.batch_size),
            "steps": int(args.steps),
            "exo_hist_slots": 3,
            "fp32_master_weights": True,
        },
        "metrics": metrics,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main():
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
    p.add_argument("--base-lr", type=float, default=3e-5)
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
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.enable_cudnn_sdp(False)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 校验动态统计量 SHA-256 及 E8.A0 初始化权重身份（step == 8000 且 group == A0）
    stats_sha = hashlib.sha256(args.dataset_stats.resolve(strict=True).read_bytes()).hexdigest()[:16]
    if stats_sha != DYNAMIC_STATS_SHA256:
        raise RuntimeError(f"dataset_stats SHA-256 校验失败：{stats_sha} != {DYNAMIC_STATS_SHA256}")
    a0_bytes = args.e8a0_checkpoint.resolve(strict=True).read_bytes()
    a0_sha = hashlib.sha256(a0_bytes).hexdigest()[:16]
    del a0_bytes
    a0_meta = torch.load(args.e8a0_checkpoint.resolve(strict=True), map_location="cpu", weights_only=True)
    if int(a0_meta.get("step", -1)) != 8000 or a0_meta.get("config", {}).get("group") != "A0":
        raise RuntimeError(f"初始化权重必须为 E8.A0 step=8000 group=A0，实得 step={a0_meta.get('step')}, group={a0_meta.get('config', {}).get('group')}")
    del a0_meta

    cur_train_cfg = {
        "roi_alpha": float(args.roi_alpha),
        "diff_weight": float(args.diff_weight),
        "base_lr": float(args.base_lr),
        "exo_lr": float(args.exo_lr),
        "warmup_steps": int(args.warmup_steps),
        "batch_size": int(args.batch_size),
        "micro_batch_size": int(args.micro_batch_size),
        "sample_stride": int(args.sample_stride),
        "seed": int(args.seed),
    }

    # 正式训练强制锁定主配置终点 1500 步与完整 Gate 4 验收报告（布尔 true + 全量配置与权重摘要一致）
    if not args.gate4:
        if int(args.steps) != 1500 or int(args.sample_stride) != 1 or int(args.batch_size) != 16:
            raise RuntimeError(
                f"正式训练锁定 steps=1500, sample_stride=1, batch_size=16，实得 {args.steps}/{args.sample_stride}/{args.batch_size}"
            )
        if args.require_gate4 is None:
            raise RuntimeError("正式训练必须通过 --require-gate4 传入完整过审的 Gate 4 验收报告，禁止绕过。")
        g4_obj = json.loads(args.require_gate4.resolve(strict=True).read_text(encoding="utf-8"))
        req_flags = ("passed", "cross_node_verified", "f1_online_offline_passed")
        bad_flags = [f for f in req_flags if g4_obj.get(f) is not True]
        if bad_flags:
            raise RuntimeError(f"Gate 4 报告未完整通过（须为 JSON true）：{bad_flags} ({args.require_gate4})")
        if (
            int(g4_obj.get("gate4_steps", 0)) != 100
            or g4_obj.get("dataset_stats_sha256_prefix") != DYNAMIC_STATS_SHA256
            or g4_obj.get("a0_sha256_prefix") != a0_sha
        ):
            raise RuntimeError("Gate 4 报告短训步数、统计量或 A0 权重摘要不匹配。")
        g4_cfg = g4_obj.get("train_cfg", {})
        if g4_cfg != cur_train_cfg:
            raise RuntimeError(f"Gate 4 报告配置 {g4_cfg} 与当前训练参数 {cur_train_cfg} 不一致。")

    tr_ds = E020Dataset(
        args.dataset_root, args.latent_root, args.text_root,
        args.flow14_loss_root, args.flow14_input_root, args.dataset_stats,
        sample_stride=args.sample_stride, split="train",
    )
    va_ds = E020Dataset(
        args.dataset_root, args.latent_root, args.text_root,
        args.flow14_loss_root, args.flow14_input_root, args.dataset_stats,
        sample_stride=args.sample_stride, split="val",
    )
    # 覆盖全部 1,620 条训练轨迹核验 8 维本体有限性与 [-1, 1] 归一化范围（按轨迹直接读取，零加载视觉缓存）
    for ep_idx in range(len(tr_ds.episodes)):
        st_ep = tr_ds._load_episode_arrays(ep_idx)[0] if hasattr(tr_ds, "_load_episode_arrays") else tr_ds[tr_ds.ends[ep_idx] - 1]["proprio"]
        st_t = torch.as_tensor(st_ep, dtype=torch.float32)
        if st_t.shape[-1] != 8 or not torch.isfinite(st_t).all().item():
            raise RuntimeError(f"训练轨迹 {ep_idx} 本体维度或有限性异常：{tuple(st_t.shape)}")
        if float(st_t.min().item()) < -1.0 - 1e-5 or float(st_t.max().item()) > 1.0 + 1e-5:
            raise RuntimeError(f"训练轨迹 {ep_idx} 本体归一化越界：[{float(st_t.min()):.6f}, {float(st_t.max()):.6f}]")

    val_indices = build_all180_val_indices(va_ds, per_ep=2)
    model = load_e20_slow(
        args.config_root, args.base_checkpoint, args.e8a0_checkpoint, args.dataset_stats,
        roi_alpha=args.roi_alpha, diff_weight=args.diff_weight,
    ).train()
    trainable, master, optimizer = build_e020_optimizer(model, base_lr=args.base_lr, exo_lr=args.exo_lr)
    sampler = DeterministicBatchSampler(len(tr_ds), args.batch_size, seed=args.seed)
    zero_streaks: dict[str, int] = {}

    zero_val = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size, zero_baseline=True)
    step0_val = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size, zero_baseline=False)
    # 跨全 4 套 suite 等距抽样构造低频诊断批
    stride_diag = max(1, len(val_indices) // args.batch_size)
    diag_idxs = [val_indices[(i * stride_diag) % len(val_indices)] for i in range(args.batch_size)]
    diag_batch = _collate_e020_batch(va_ds, diag_idxs)
    step0_dir = diagnose_exo_direction_reversal(model, diag_batch, args.micro_batch_size)

    # 独立 E8.A0 (bypass_exo=True) vs E20Slow (bypass_exo=False) 在 opt_step=0 同输入同噪声精确零偏移核验
    with torch.no_grad():
        was_t = model.training
        model.eval()
        mb0 = slice_batch(diag_batch, 0, min(2, args.micro_batch_size))
        dev, dt = model.base.device, model.base.torch_dtype
        pref0 = torch.zeros((len(mb0["history"]), 0, model.base.action_expert.action_dim), device=dev, dtype=dt)
        a_ref, f_ref = model.predict(
            mb0["history"].to(dev, dtype=dt), pref0, mb0["proprio"],
            mb0["context"].to(dev, dtype=dt), mb0["context_mask"].to(dev),
            action_steps=1, exo_hist=mb0["exo_hist"].to(dev), seed=1701, bypass_exo=True,
        )
        a_e20, f_e20 = model.predict(
            mb0["history"].to(dev, dtype=dt), pref0, mb0["proprio"],
            mb0["context"].to(dev, dtype=dt), mb0["context_mask"].to(dev),
            action_steps=1, exo_hist=mb0["exo_hist"].to(dev), seed=1701, bypass_exo=False,
        )
        e8a0_step0_act_diff = float((a_e20.float() - a_ref.float()).abs().max().item())
        e8a0_step0_vid_diff = float((f_e20.float() - f_ref.float()).abs().max().item())
        model.train(was_t)
    if e8a0_step0_act_diff != 0.0 or e8a0_step0_vid_diff != 0.0:
        raise RuntimeError(f"opt_step=0 相对 E8.A0 非零偏移：act={e8a0_step0_act_diff}, vid={e8a0_step0_vid_diff}")

    if args.gate4:
        save_e020_checkpoint(args.out_dir / "gate4_step0_export.pt", model, master, step=0, args=args, metrics=step0_val)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        step0_grad_stats = None
        step1_grad_stats = None
        max_arm_w = float(step0_val["arm_roi_weight_max"])
        expected_v_out, expected_a_out = 29, 30
        expected_v_qkv, expected_a_qkv = 3 * 29, 3 * 30
        grad_anomaly_steps: list[int] = []
        for step in range(args.gate4_steps):
            batch = _collate_e020_batch(tr_ds, sampler.next_batch_indices())
            row = step_effective_batch_e020(
                model, batch, trainable, master, optimizer, zero_streaks,
                opt_step=step, micro_batch_size=args.micro_batch_size,
                lr_mult=lr_multiplier_e020(step, args.warmup_steps),
            )
            max_arm_w = max(max_arm_w, float(row["arm_roi_weight_max"]))
            if max_arm_w != 0.0:
                raise RuntimeError(f"Gate 4 step={step} 检测到手臂区非零额外权重：{max_arm_w}")
            if step == 0:
                step0_grad_stats = row
            else:
                if step == 1:
                    step1_grad_stats = row
                if (
                    row["exo_enc_grad_norm"] <= 0.0
                    or row["v_out_nz"] != expected_v_out
                    or row["a_out_nz"] != expected_a_out
                    or row["v_qkv_nz"] != expected_v_qkv
                    or row["a_qkv_nz"] != expected_a_qkv
                ):
                    grad_anomaly_steps.append(step)
            if (step + 1) % 25 == 0:
                print(f"[Gate4 step {step+1}/{args.gate4_steps}] loss={row['loss']:.4f} act={row['action_mse']:.5f} exo_g={row['exo_grad_norm']:.4f}", flush=True)
        # 严格在第 100 步完成时计算短训验证指标与诊断（不再错位到 101 步）
        short_val = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size)
        g_diag = diagnose_grad_terms(model, diag_batch, trainable, args.micro_batch_size)
        d_diag = diagnose_exo_direction_reversal(model, diag_batch, args.micro_batch_size)

        # 断点重载全闭环核验：自然推进第 101 步（采样器+RNG+AdamW 动量），比对更新后 FP32 主权重差 (< 1e-5)
        resume_pt = args.out_dir / "gate4_resume.pt"
        save_resume_state(master, optimizer, args.gate4_steps, epoch=sampler.epoch, cursor=sampler.cursor, resume_cfg=cur_train_cfg, path=resume_pt)
        idx_a = sampler.next_batch_indices()
        batch_a = _collate_e020_batch(tr_ds, idx_a)
        step_effective_batch_e020(
            model, batch_a, trainable, master, optimizer, dict(zero_streaks),
            opt_step=args.gate4_steps, micro_batch_size=args.micro_batch_size,
            lr_mult=lr_multiplier_e020(args.gate4_steps, args.warmup_steps),
        )
        master_a = {k: v.detach().cpu().clone() for k, v in master.items()}

        _, r_epoch, r_cursor = restore_resume_state(resume_pt, trainable, master, optimizer, expected_cfg=cur_train_cfg)
        sampler = DeterministicBatchSampler(len(tr_ds), args.batch_size, seed=args.seed, epoch=r_epoch, cursor=r_cursor)
        idx_b = sampler.next_batch_indices()
        if idx_a != idx_b:
            raise RuntimeError("断点恢复后采样器批索引序列不一致。")
        batch_b = _collate_e020_batch(tr_ds, idx_b)
        step_effective_batch_e020(
            model, batch_b, trainable, master, optimizer, dict(zero_streaks),
            opt_step=args.gate4_steps, micro_batch_size=args.micro_batch_size,
            lr_mult=lr_multiplier_e020(args.gate4_steps, args.warmup_steps),
        )
        diff_pairs = [(k, float((master[k].detach().cpu() - master_a[k]).abs().max().item())) for k in master_a]
        resume_diff_param, resume_diff = max(diff_pairs, key=lambda kv: kv[1])
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        model.verify_frozen_unchanged()

        passed = (
            math.isfinite(short_val["loss"])
            and short_val["loss"] < zero_val["loss"]
            and e8a0_step0_act_diff == 0.0
            and e8a0_step0_vid_diff == 0.0
            and max_arm_w == 0.0
            and len(grad_anomaly_steps) == 0
            and step1_grad_stats is not None
            and resume_diff < 1e-5
        )
        report = {
            "passed": bool(passed),
            "gate4_steps": int(args.gate4_steps),
            "dataset_stats_sha256_prefix": stats_sha,
            "a0_sha256_prefix": a0_sha,
            "train_cfg": cur_train_cfg,
            "cross_node_verified": False,
            "f1_online_offline_passed": False,
            "e8a0_step0_act_diff": e8a0_step0_act_diff,
            "e8a0_step0_vid_diff": e8a0_step0_vid_diff,
            "max_arm_roi_weight": max_arm_w,
            "grad_anomaly_steps": grad_anomaly_steps,
            "zero_baseline": zero_val,
            "step0_val": step0_val,
            "short_train_val": short_val,
            "step0_grad_stats": step0_grad_stats,
            "step1_grad_stats": step1_grad_stats,
            "grad_terms_diag": g_diag,
            "dir_rev_diag": d_diag,
            "resume_max_abs_diff": resume_diff,
            "resume_max_diff_param": resume_diff_param,
            "peak_vram_gib": peak_gib,
            "elapsed_sec": time.perf_counter() - t0,
        }
        (args.out_dir / "preflight_gate.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"local_gate4_passed": passed, "peak_vram_gib": round(peak_gib, 3), "resume_diff": resume_diff, "grad_anomalies": len(grad_anomaly_steps), "step0_loss": round(step0_val["loss"], 5), "short_loss": round(short_val["loss"], 5)}, ensure_ascii=False), flush=True)
        if not passed:
            raise SystemExit(2)
        return

    # 正式 1500 步训练（完整保存与恢复 history / val_by_step / clipped_cnt / branch_grad_history / zero_streaks）
    start_step = 0
    clipped_cnt = 0
    branch_grad_history: list[dict] = []
    if args.resume is not None:
        res_resolved = args.resume.resolve(strict=True)
        if res_resolved.parent != args.out_dir.resolve():
            raise RuntimeError(f"禁止跨目录恢复（防混用其他运行的同名权重）：resume={res_resolved.parent} vs out_dir={args.out_dir.resolve()}")
        meta_path = res_resolved.with_suffix(".meta.json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"缺少断点元数据文件，禁止不完整恢复：{meta_path}")
        start_step, r_epoch, r_cursor = restore_resume_state(res_resolved, trainable, master, optimizer, expected_cfg=cur_train_cfg)
        sampler = DeterministicBatchSampler(len(tr_ds), args.batch_size, seed=args.seed, epoch=r_epoch, cursor=r_cursor)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("step", -1)) != start_step:
            raise RuntimeError(f"断点元数据步数 {meta.get('step')} 与权重步数 {start_step} 不一致。")
        if meta.get("train_cfg") != cur_train_cfg:
            raise RuntimeError(f"断点训练配置 {meta.get('train_cfg')} 与当前配置 {cur_train_cfg} 不一致。")
        history = meta["history"]
        val_by_step = {int(k): v for k, v in meta["val_by_step"].items()}
        if start_step >= 1000 and (1000 not in val_by_step or not (args.out_dir / "step_001000.pt").is_file()):
            raise RuntimeError("从 >=1000 步恢复但缺少同次运行的 step_001000.pt 或验证记录。")
        clipped_cnt = int(meta["clipped_cnt"])
        branch_grad_history = meta["branch_grad_history"]
        zero_streaks.update({k: int(v) for k, v in meta["zero_streaks"].items()})
        print(f"[E020] Resumed from {res_resolved} at step={start_step} (val_keys={sorted(val_by_step)})", flush=True)
    else:
        history = [{"step": 0, "val": step0_val, "grad_terms": diagnose_grad_terms(model, diag_batch, trainable, args.micro_batch_size), "dir_rev": step0_dir}]
        val_by_step = {0: step0_val}

    t0 = time.perf_counter()
    for step in range(start_step, args.steps):
        batch = _collate_e020_batch(tr_ds, sampler.next_batch_indices())
        row = step_effective_batch_e020(
            model, batch, trainable, master, optimizer, zero_streaks,
            opt_step=step, micro_batch_size=args.micro_batch_size,
            lr_mult=lr_multiplier_e020(step, args.warmup_steps),
        )
        if float(row["arm_roi_weight_max"]) != 0.0:
            raise RuntimeError(f"正式训练 step={step} 检测到手臂区非零额外权重：{row['arm_roi_weight_max']}")
        clipped_cnt += int(row["clipped"])
        cur = step + 1
        if cur % 50 == 0 or cur == args.steps:
            branch_grad_history.append({
                "step": cur,
                "video_grad_norm": row["video_grad_norm"],
                "action_grad_norm": row["action_grad_norm"],
                "exo_grad_norm": row["exo_grad_norm"],
                "total_grad_norm": row["total_grad_norm"],
                "clip_rate": clipped_cnt / cur,
            })
            print(f"[E020 step {cur}/{args.steps}] loss={row['loss']:.4f} v={row['video_loss']:.4f} a={row['action_mse']:.5f} arm={row['arm_mse']:.4f} exo_g={row['exo_grad_norm']:.4f} clip_rate={clipped_cnt/cur:.2%}", flush=True)
        if cur % args.eval_every == 0 or cur == args.steps:
            val_m = evaluate_endpoint_val_e020(model, va_ds, val_indices, micro_batch_size=args.micro_batch_size)
            g_diag = diagnose_grad_terms(model, diag_batch, trainable, args.micro_batch_size)
            d_diag = diagnose_exo_direction_reversal(model, diag_batch, args.micro_batch_size)
            val_by_step[cur] = val_m
            history.append({"step": cur, "val": val_m, "grad_terms": g_diag, "dir_rev": d_diag, "clip_rate": clipped_cnt / cur})
            print(f"[E020 VAL @{cur}] loss={val_m['loss']:.4f} act={val_m['action_mse']:.5f} roi={val_m['exo_roi_video_loss']:.4f} arm={val_m['arm_mse']:.4f} dir_k={d_diag['fut_k_rms_pos_vs_neg']:.5f} dir_a={d_diag['act_200_600ms_rms_pos_vs_neg']:.5f}", flush=True)
        if cur % args.save_every == 0 or cur == args.steps:
            save_e020_checkpoint(args.out_dir / f"step_{cur:06d}.pt", model, master, step=cur, args=args, metrics=val_by_step.get(cur, history[-1]["val"]))
            res_pt = args.out_dir / f"resume_step_{cur:06d}.pt"
            save_resume_state(master, optimizer, cur, epoch=sampler.epoch, cursor=sampler.cursor, resume_cfg=cur_train_cfg, path=res_pt)
            meta_out = {
                "step": cur,
                "train_cfg": cur_train_cfg,
                "history": history,
                "val_by_step": {str(k): v for k, v in val_by_step.items()},
                "clipped_cnt": clipped_cnt,
                "branch_grad_history": branch_grad_history,
                "zero_streaks": zero_streaks,
            }
            res_pt.with_suffix(".meta.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    model.verify_frozen_unchanged()

    # 按 plan.md 唯一选点规则自动生成 selected_checkpoint.json（强制核验权重与验证记录存在）
    if 0 not in val_by_step or args.steps not in val_by_step:
        raise RuntimeError(f"缺少选点必需验证记录：keys={sorted(val_by_step)}")
    s0_act = float(val_by_step[0]["action_mse"])
    chosen_step = args.steps
    if float(val_by_step[args.steps]["action_mse"]) > 1.10 * s0_act:
        if 1000 not in val_by_step or not (args.out_dir / "step_001000.pt").is_file():
            raise RuntimeError("step_1500 触发回退但缺少 step_1000 权重或验证记录。")
        chosen_step = 1000
    chosen_ckpt = args.out_dir / f"step_{chosen_step:06d}.pt"
    if not chosen_ckpt.is_file():
        raise FileNotFoundError(f"选定权重文件不存在：{chosen_ckpt}")
    selected = {
        "selected_step": chosen_step,
        "selected_checkpoint": chosen_ckpt.name,
        "step0_action_mse": s0_act,
        "selected_action_mse": float(val_by_step[chosen_step]["action_mse"]),
        "ratio_vs_step0": float(val_by_step[chosen_step]["action_mse"]) / max(s0_act, 1e-12),
        "within_110pct": float(val_by_step[chosen_step]["action_mse"]) <= 1.10 * s0_act,
    }
    (args.out_dir / "selected_checkpoint.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "experiment": "E020",
        "zero_baseline": zero_val,
        "step0_val": val_by_step[0],
        "selected": selected,
        "history": history,
        "branch_grad_history": branch_grad_history,
        "elapsed_sec": time.perf_counter() - t0,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
    }
    (args.out_dir / "e020_train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[E020] TRAIN_DONE selected={chosen_ckpt.name}", flush=True)


if __name__ == "__main__":
    main()
