"""E018 慢环全 30 层全 4 槽臂屏蔽 ROI 训练与门控 4（完整 4 相位、全 180 轨固定验证、真动量续训校验与跨节点导出）。"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import DataLoader, Subset

from fastwam.datasets.lerobot.e014_dataset import E014Dataset
from fastwam.models.wan22.e018_slow import load_e018_slow

ICTGPU_BASE_CKPT = "/home/zhaopuhan/project/VLA/Fast-WAM/weights/libero-dynamic/fastwam_joint/original_single_frame/step_034720.pt"
ICTGPU_STATS_JSON = "/home/zhaopuhan/project/VLA/Fast-WAM/weights/libero-dynamic/fastwam_joint/history_frame/dynamic_ft3000/dataset_stats.json"


def lr_multiplier(step: int, total_steps: int, warmup: int = 150, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def build_e018_optimizer(
    model,
    *,
    video_lr: float = 3e-5,
    action_lr: float = 1e-5,
    weight_decay: float = 1e-2,
) -> tuple[dict[str, torch.nn.Parameter], dict[str, torch.Tensor], torch.optim.Optimizer]:
    """构建外层 FP32 主权重与四参数组 AdamW(fused=True)：video/action 分 LR，1D/norm/modulation 免 wd。"""
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise RuntimeError("未找到任何可训练参数。")
    master = {k: p.detach().float().clone().requires_grad_(True) for k, p in trainable.items()}
    groups: dict[str, list[torch.Tensor]] = {
        "video_decay": [], "video_no_decay": [],
        "action_decay": [], "action_no_decay": [],
    }
    for k, p in trainable.items():
        m = master[k]
        is_action = k.startswith("base.action_expert.")
        no_wd = (p.ndim < 2) or k.endswith(".modulation") or ("norm" in k)
        if is_action:
            groups["action_no_decay" if no_wd else "action_decay"].append(m)
        else:
            groups["video_no_decay" if no_wd else "video_decay"].append(m)

    param_groups = []
    for name, lr, wd in (
        ("video_decay", video_lr, weight_decay),
        ("video_no_decay", video_lr, 0.0),
        ("action_decay", action_lr, weight_decay),
        ("action_no_decay", action_lr, 0.0),
    ):
        if groups[name]:
            param_groups.append({"name": name, "params": groups[name], "lr": lr, "base_lr": lr, "weight_decay": wd})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    return trainable, master, optimizer


def slice_batch(batch: dict, start: int, end: int) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, (torch.Tensor, list)):
            out[k] = v[start:end]
        else:
            out[k] = v
    return out


def slice_sampled(sampled: dict[str, torch.Tensor], start: int, end: int) -> dict[str, torch.Tensor]:
    return {k: v[start:end] for k, v in sampled.items()}


def step_effective_batch(
    model,
    batch: dict,
    trainable: dict[str, torch.nn.Parameter],
    master: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    micro_batch_size: int,
    lr_mult: float,
    grad_clip: float = 1.0,
    sampled: dict[str, torch.Tensor] | None = None,
) -> dict:
    """按有效批大小 16 统一采样 tv/ta/噪声并切分微批累积，保证 micro_batch=8x2 与 bs=16 数学等价。"""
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

    acc_parts = {"loss": 0.0, "video_loss": 0.0, "action_loss": 0.0, "video_mse": 0.0,
                 "weighted_video_mse": 0.0, "diff_mse": 0.0, "diff_loss": 0.0, "action_mse": 0.0}
    roi_sum_tot, roi_cnt_tot = 0.0, 0.0
    for m_idx in range(n_micro):
        s, e = m_idx * micro_batch_size, (m_idx + 1) * micro_batch_size
        mb = slice_batch(batch, s, e)
        ms = slice_sampled(sampled, s, e)
        loss, parts = model(mb, sampled=ms)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"训练微批 {m_idx} 出现非有限损失：{loss.item()}")
        (loss / float(n_micro)).backward()
        acc_parts["loss"] += float(loss.detach().item()) / n_micro
        for k in ("video_loss", "action_loss", "video_mse", "weighted_video_mse", "diff_mse", "diff_loss", "action_mse"):
            acc_parts[k] += float(parts[k].item()) / n_micro
        roi_sum_tot += float(parts["roi_err_sum"].item())
        roi_cnt_tot += float(parts["roi_err_count"].item())
    acc_parts["exo_roi_video_loss"] = roi_sum_tot / max(roi_cnt_tot, 1.0)

    v_sq, a_sq = 0.0, 0.0
    for k, p in trainable.items():
        if p.grad is None:
            raise RuntimeError(f"可训练参数缺少梯度：{k}")
        g = p.grad.detach().float()
        if not torch.isfinite(g).all().item():
            raise RuntimeError(f"参数梯度出现非有限值：{k}")
        master[k].grad = g
        gn2 = float(g.square().sum().item())
        if k.startswith("base.action_expert."):
            a_sq += gn2
        else:
            v_sq += gn2
        p.grad = None

    total_norm = float(torch.nn.utils.clip_grad_norm_(list(master.values()), grad_clip).item())
    for pg in optimizer.param_groups:
        pg["lr"] = pg["base_lr"] * lr_mult
    optimizer.step()
    with torch.no_grad():
        for k, p in trainable.items():
            p.copy_(master[k].to(dtype=p.dtype))

    acc_parts["video_grad_norm"] = math.sqrt(v_sq)
    acc_parts["action_grad_norm"] = math.sqrt(a_sq)
    acc_parts["total_grad_norm"] = total_norm
    return acc_parts


def build_all180_val_indices(va_ds: E014Dataset, per_ep: int = 2) -> list[int]:
    """从全部 180 条验证轨迹各均匀抽取 per_ep 个窗口，保证 100% 覆盖全部 180 轨且与微批大小无关。"""
    indices: list[int] = []
    prev_end = 0
    for end in va_ds.ends:
        length = end - prev_end
        if length <= 0:
            raise RuntimeError("验证轨迹窗口数为 0。")
        if per_ep == 1 or length == 1:
            indices.append(prev_end + length // 2)
        else:
            for j in range(per_ep):
                pos = prev_end + int(round(j * (length - 1) / (per_ep - 1)))
                indices.append(pos)
        prev_end = end
    return indices


@torch.inference_mode()
def evaluate_endpoint_val(
    model,
    val_subset: Subset,
    *,
    micro_batch_size: int,
    zero_baseline: bool = False,
) -> dict:
    """在覆盖全部 180 轨的固定验证子集上按样本固定噪声评估 (tv=1000, ta=1000)，拆批完全等价。"""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state()
    was_training = model.training
    model.eval()
    try:
        device, dtype = model.base.device, model.base.torch_dtype
        v_sched, a_sched = model.base.train_video_scheduler, model.base.train_action_scheduler
        va_loader = DataLoader(val_subset, batch_size=micro_batch_size, shuffle=False, drop_last=False, num_workers=0, pin_memory=True)

        sums = {"loss": 0.0, "video_mse": 0.0, "weighted_video_mse": 0.0,
                "diff_mse": 0.0, "diff_loss": 0.0, "action_mse": 0.0}
        roi_sum_tot, roi_cnt_tot = 0.0, 0.0
        n_samples = 0
        seen_eps: set[int] = set()
        global_idx = 0
        for batch in va_loader:
            bs = int(batch["history"].shape[0])
            for ep_i in batch["episode_index"].tolist():
                seen_eps.add(int(ep_i))
            # 按全局样本索引逐样本生成确定性 CPU 噪声再搬 GPU，确保 micro_batch=8 与 16 结果逐位一致
            v_noises, a_noises = [], []
            for j in range(bs):
                g = torch.Generator(device="cpu").manual_seed(100000 + global_idx + j)
                v_noises.append(torch.randn(tuple(batch["future"].shape[1:]), generator=g, dtype=torch.float32))
                a_noises.append(torch.randn(tuple(batch["action"].shape[1:]), generator=g, dtype=torch.float32))
            global_idx += bs
            sampled = {
                "tv": torch.full((bs,), float(v_sched.num_train_timesteps), device=device, dtype=dtype),
                "ta": torch.full((bs,), float(a_sched.num_train_timesteps), device=device, dtype=dtype),
                "delays": torch.zeros(bs, dtype=torch.long),
                "video_noise": torch.stack(v_noises, dim=0).to(device=device, dtype=dtype),
                "action_noise": torch.stack(a_noises, dim=0).to(device=device, dtype=dtype),
            }
            loss, parts = model(batch, zero_baseline=zero_baseline, sampled=sampled)
            if not torch.isfinite(loss).item():
                raise RuntimeError("验证批出现非有限损失。")
            sums["loss"] += float(loss.item()) * bs
            for k in ("video_mse", "weighted_video_mse", "diff_mse", "diff_loss", "action_mse"):
                sums[k] += float(parts[k].item()) * bs
            roi_sum_tot += float(parts["roi_err_sum"].item())
            roi_cnt_tot += float(parts["roi_err_count"].item())
            n_samples += bs
        if n_samples == 0:
            raise RuntimeError("验证集样本为空。")
        raw = {k: sums[k] / n_samples for k in sums}
        raw["exo_roi_video_loss"] = roi_sum_tot / max(roi_cnt_tot, 1.0)
        return {
            **raw,
            "val_windows": n_samples,
            "val_trajs": len(seen_eps),
            "roi_elem_count": int(roi_cnt_tot),
        }
    finally:
        if was_training:
            model.train()
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)


def save_inference_checkpoint(
    model,
    master: dict[str, torch.Tensor],
    out_path: Path,
    *,
    step: int,
    export_base_ckpt: str,
    export_stats_json: str,
    extra_meta: dict,
) -> float:
    """导出 100% 兼容 serve_e006.py 的推理检查点（含完整冻结键回填与零漂移断言）。"""
    frozen_diff = model.verify_frozen_unchanged()
    sd = model.export_e006_state_dict(master)
    payload = {
        "step": int(step),
        "model": sd,
        "config": {
            "group": "A0",
            "checkpoint": export_base_ckpt,
            "dataset_stats": export_stats_json,
            "use_advance_proprio": False,
            "action_prefix_mode": "block_isolated",
            "fp32_master_weights": True,
            "experiment": "E018",
            **extra_meta,
        },
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return frozen_diff


def save_resume_state(
    master: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    step: int,
    *,
    epoch: int,
    cursor: int,
    resume_cfg: dict,
    path: Path,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "step": int(step),
        "epoch": int(epoch),
        "cursor": int(cursor),
        "resume_cfg": resume_cfg,
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "master": {k: v.detach().cpu() for k, v in master.items()},
        "optimizer": optimizer.state_dict(),
    }, tmp)
    tmp.replace(path)


def restore_resume_state(
    path: Path,
    trainable: dict[str, torch.nn.Parameter],
    master: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    expected_cfg: dict,
) -> tuple[int, int, int]:
    """严格核验训练配置并恢复 FP32 主权重、AdamW 动量、数据采样位点与 CPU/CUDA RNG 状态。"""
    if not path.is_file():
        raise FileNotFoundError(f"指定的断点文件不存在：{path}")
    rs = torch.load(path, map_location="cpu", weights_only=False)
    if rs.get("resume_cfg") != expected_cfg:
        raise RuntimeError(f"断点训练配置与当前参数不一致：saved={rs.get('resume_cfg')} != current={expected_cfg}")
    with torch.no_grad():
        for k, p in trainable.items():
            master[k].copy_(rs["master"][k].to(master[k].device))
            p.copy_(master[k].to(dtype=p.dtype))
    optimizer.load_state_dict(rs["optimizer"])
    torch.set_rng_state(rs["cpu_rng_state"])
    torch.cuda.set_rng_state(rs["cuda_rng_state"])
    step, epoch, cursor = int(rs["step"]), int(rs["epoch"]), int(rs["cursor"])
    del rs
    return step, epoch, cursor


class DeterministicBatchSampler:
    """按 (seed + epoch) 确定性置换索引并支持精确游标恢复，确保断点续训与连续训练样本序列逐批一致。"""

    def __init__(self, n_items: int, batch_size: int, seed: int, epoch: int = 0, cursor: int = 0):
        self.n_items = int(n_items)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.cursor = int(cursor)
        self._perm = self._make_perm(self.epoch)

    def _make_perm(self, epoch: int) -> list[int]:
        g = torch.Generator(device="cpu").manual_seed(self.seed + 1000003 * epoch)
        return torch.randperm(self.n_items, generator=g).tolist()

    def next_batch_indices(self) -> list[int]:
        if self.cursor + self.batch_size > self.n_items:
            self.epoch += 1
            self.cursor = 0
            self._perm = self._make_perm(self.epoch)
        idxs = self._perm[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return idxs

    def collate_batch(self, ds: E014Dataset, idxs: list[int]) -> dict:
        from torch.utils.data._utils.collate import default_collate
        return default_collate([ds[i] for i in idxs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("gate4", "train"), required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--e8a0-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--latent-root", type=Path, required=True)
    parser.add_argument("--text-root", type=Path, required=True)
    parser.add_argument("--flow14-root", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--video-lr", type=float, default=3e-5)
    parser.add_argument("--action-lr", type=float, default=1e-5)
    parser.add_argument("--diff-weight", type=float, default=0.5)
    parser.add_argument("--video-time-mode", choices=("tv1000", "mix50"), default="tv1000",
                        help="视频时间步采样模式：tv1000 全量锁定单步部署端点（零真值泄漏），mix50 为半量连续时间步对照")
    parser.add_argument("--no-roi", action="store_true", help="后置消融 E18.V0 均匀权重对照开关")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume-state", type=Path, default=None, help="断点续训 FP32 master+optimizer 状态文件")
    parser.add_argument("--export-base-checkpoint", type=str, default=ICTGPU_BASE_CKPT)
    parser.add_argument("--export-dataset-stats", type=str, default=ICTGPU_STATS_JSON)
    args = parser.parse_args()

    if args.sample_stride != 1:
        raise RuntimeError(f"E018 强制全 4 相位 sample_stride=1 以保证与 E8.A0 同分布公平，禁止 {args.sample_stride}。")
    if args.batch_size != 16:
        raise RuntimeError(f"E018 锁定有效批大小 batch_size=16（确保 ta=1000 强制覆写 4/16=25%），显存受限请调 --micro-batch-size，禁止 {args.batch_size}。")
    if args.micro_batch_size not in (8, 16):
        raise RuntimeError(f"micro_batch_size 仅支持 8 或 16，实测 {args.micro_batch_size}。")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    model, _ = load_e018_slow(
        args.config_dir, args.base_checkpoint, args.e8a0_checkpoint,
        use_roi=(not args.no_roi), diff_weight=args.diff_weight,
        video_time_mode=args.video_time_mode, text_encoder=False,
    )
    tr_ds = E014Dataset(
        args.dataset_root, args.latent_root, args.text_root, args.flow14_root,
        stats_path=args.dataset_stats, sample_stride=1, split="train",
    )
    va_ds = E014Dataset(
        args.dataset_root, args.latent_root, args.text_root, args.flow14_root,
        stats_path=args.dataset_stats, sample_stride=1, split="val",
    )
    if tr_ds.episode_keys & va_ds.episode_keys:
        raise RuntimeError("零泄漏硬断言失败：训练集与验证集存在重叠轨迹。")
    if len(va_ds.episode_keys) != 180:
        raise RuntimeError(f"留出验证集轨迹数应为 180，实测 {len(va_ds.episode_keys)}。")

    val_indices = build_all180_val_indices(va_ds, per_ep=2)  # 360 固定窗口，覆盖 180/180 全部验证轨
    val_subset = Subset(va_ds, val_indices)
    sampler = DeterministicBatchSampler(len(tr_ds), batch_size=16, seed=args.seed)

    trainable, master, optimizer = build_e018_optimizer(
        model, video_lr=args.video_lr, action_lr=args.action_lr, weight_decay=1e-2,
    )
    variant = f"{'E18_V0_Uniform' if args.no_roi else 'E18_Main'}_{args.video_time_mode}"
    extra_meta = {
        "variant": variant, "use_roi": not args.no_roi, "diff_weight": args.diff_weight,
        "video_time_mode": args.video_time_mode,
        "sample_stride": 1, "batch_size": 16, "forced_ta1000_count": 4,
        "micro_batch_size": args.micro_batch_size, "video_lr": args.video_lr, "action_lr": args.action_lr,
    }

    resume_cfg = {
        "seed": int(args.seed),
        "variant": variant,
        "use_roi": bool(not args.no_roi),
        "diff_weight": float(args.diff_weight),
        "video_time_mode": str(args.video_time_mode),
        "sample_stride": int(args.sample_stride),
        "batch_size": int(args.batch_size),
        "micro_batch_size": int(args.micro_batch_size),
        "steps": int(args.steps),
        "warmup": int(args.warmup),
        "video_lr": float(args.video_lr),
        "action_lr": float(args.action_lr),
        "config_dir": str(args.config_dir.resolve()),
        "loss_lambda_video": float(model.base.loss_lambda_video),
        "loss_lambda_action": float(model.base.loss_lambda_action),
        "video_num_train_timesteps": int(model.base.train_video_scheduler.num_train_timesteps),
        "action_num_train_timesteps": int(model.base.train_action_scheduler.num_train_timesteps),
        "video_scheduler_shift": float(getattr(model.base.train_video_scheduler, "shift", 0.0)),
        "action_scheduler_shift": float(getattr(model.base.train_action_scheduler, "shift", 0.0)),
        "action_prefix_mode": "block_isolated",
        "use_advance_proprio": False,
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "e8a0_checkpoint": str(args.e8a0_checkpoint.resolve()),
        "dataset_stats": str(args.dataset_stats.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "latent_root": str(args.latent_root.resolve()),
        "text_root": str(args.text_root.resolve()),
        "flow14_root": str(args.flow14_root.resolve()),
        "train_len": int(len(tr_ds)),
        "val_len": int(len(va_ds)),
    }
    zero_val = evaluate_endpoint_val(model, val_subset, micro_batch_size=args.micro_batch_size, zero_baseline=True)
    step0_val = evaluate_endpoint_val(model, val_subset, micro_batch_size=args.micro_batch_size, zero_baseline=False)
    assert step0_val["val_trajs"] == 180, f"验证集未覆盖全 180 轨：{step0_val['val_trajs']}"
    print(f"[{variant}] zero_baseline={zero_val}", flush=True)
    print(f"[{variant}] step0_val={step0_val}", flush=True)

    if args.mode == "gate4":
        # 先在 step=0 导出兼容检查点并做本地重载零步契约自检（保留 gate4_step0_export.pt 供 ictgpu 跨节点核验）
        step0_pt = args.output_dir / "gate4_step0_export.pt"
        save_inference_checkpoint(
            model, master, step0_pt, step=0,
            export_base_ckpt=args.export_base_checkpoint,
            export_stats_json=args.export_dataset_stats,
            extra_meta=extra_meta,
        )
        chk0 = torch.load(step0_pt, map_location="cpu", weights_only=True)
        cfg0 = chk0["config"]
        assert set(chk0["model"].keys()) == set(model.e006_allowed_keys), "step=0 导出键集不匹配 serve_e006.py allowed！"
        assert (cfg0["group"] == "A0" and cfg0["checkpoint"] == args.export_base_checkpoint
                and cfg0["dataset_stats"] == args.export_dataset_stats
                and cfg0["use_advance_proprio"] is False and cfg0["action_prefix_mode"] == "block_isolated"
                and cfg0["fp32_master_weights"] is True), "step=0 导出配置不满足 serve_e006.py 强校验契约！"
        del chk0

        model.train()
        short_steps = min(args.steps, 100)
        first_stats, last_stats = None, None
        for s in range(short_steps):
            batch = sampler.collate_batch(tr_ds, sampler.next_batch_indices())
            st = step_effective_batch(
                model, batch, trainable, master, optimizer,
                micro_batch_size=args.micro_batch_size,
                lr_mult=lr_multiplier(s, 1500, warmup=args.warmup),
            )
            if s == 0:
                first_stats = st
            last_stats = st
            if (s + 1) % 25 == 0 or s == 0:
                print(f"[Gate4 step {s+1}/{short_steps}] loss={st['loss']:.5f} act={st['action_mse']:.5f} "
                      f"gn_v={st['video_grad_norm']:.2f} gn_a={st['action_grad_norm']:.2f}", flush=True)

        short_val = evaluate_endpoint_val(model, val_subset, micro_batch_size=args.micro_batch_size, zero_baseline=False)
        frozen_diff = model.verify_frozen_unchanged()

        # 通过正式 save_resume_state / restore_resume_state 完整检验配置绑定 + 数据位点 + CPU/CUDA RNG + FP32 主权重 + AdamW 动量恢复
        resume_pt = args.output_dir / "gate4_resume_state.pt"
        save_resume_state(master, optimizer, short_steps, epoch=sampler.epoch, cursor=sampler.cursor,
                          resume_cfg=resume_cfg, path=resume_pt)

        # 路径 A：连续跑第 1 步与第 2 步（不传外部 sampled，真实依赖内部 RNG 与数据游标）
        b1_a = sampler.collate_batch(tr_ds, sampler.next_batch_indices())
        step_effective_batch(model, b1_a, trainable, master, optimizer, micro_batch_size=args.micro_batch_size,
                             lr_mult=lr_multiplier(short_steps, 1500, warmup=args.warmup))
        master_after_a = {k: v.detach().cpu().clone() for k, v in master.items()}
        b2_a = sampler.collate_batch(tr_ds, sampler.next_batch_indices())
        res_a2 = step_effective_batch(model, b2_a, trainable, master, optimizer, micro_batch_size=args.micro_batch_size,
                                      lr_mult=lr_multiplier(short_steps + 1, 1500, warmup=args.warmup))

        # 路径 B：调用正式 restore_resume_state 恢复全部状态并重建采样器游标，跑同 2 步
        r_step, r_epoch, r_cursor = restore_resume_state(resume_pt, trainable, master, optimizer, expected_cfg=resume_cfg)
        assert r_step == short_steps
        sampler_b = DeterministicBatchSampler(len(tr_ds), batch_size=16, seed=args.seed, epoch=r_epoch, cursor=r_cursor)
        b1_b = sampler_b.collate_batch(tr_ds, sampler_b.next_batch_indices())
        step_effective_batch(model, b1_b, trainable, master, optimizer, micro_batch_size=args.micro_batch_size,
                             lr_mult=lr_multiplier(short_steps, 1500, warmup=args.warmup))
        master_max_diff = max(
            float((master[k].detach().cpu() - master_after_a[k]).abs().max().item()) for k in master
        )
        del master_after_a
        b2_b = sampler_b.collate_batch(tr_ds, sampler_b.next_batch_indices())
        res_b2 = step_effective_batch(model, b2_b, trainable, master, optimizer, micro_batch_size=args.micro_batch_size,
                                      lr_mult=lr_multiplier(short_steps + 1, 1500, warmup=args.warmup))
        resume_step2_loss_diff = abs(res_a2["loss"] - res_b2["loss"])
        resume_pt.unlink(missing_ok=True)

        peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        local_gate4_passed = bool(
            first_stats["video_grad_norm"] > 0.0
            and first_stats["action_grad_norm"] > 0.0
            and short_val["loss"] < zero_val["loss"]
            and short_val["loss"] < step0_val["loss"]
            and short_val["action_mse"] <= 1.10 * step0_val["action_mse"]
            and frozen_diff == 0.0
            and master_max_diff < 1e-6
            and resume_step2_loss_diff < 1e-3
        )
        cross_node_verified = False
        gate_report = {
            "variant": variant,
            "zero_baseline": zero_val,
            "step0_val_loss": step0_val,
            "short_train_val_loss": short_val,
            "first_step_stats": first_stats,
            "last_step_stats": last_stats,
            "zero_init_gate_stats": None,
            "frozen_max_abs_diff": frozen_diff,
            "resume_master_max_abs_diff": master_max_diff,
            "resume_max_abs_diff": resume_step2_loss_diff,
            "step0_export_path": str(step0_pt),
            "step0_local_contract_ok": True,
            "cross_node_ictgpu_step0_verified": cross_node_verified,
            "peak_vram_gib": peak_vram_gib,
            "local_gate4_passed": local_gate4_passed,
            # 整体 passed 须同时满足本地门控与 ictgpu 跨节点 SlowPolicy 零步实测（补签前保持 False）
            "passed": bool(local_gate4_passed and cross_node_verified),
        }
        (args.output_dir / "preflight_gate.json").write_text(
            json.dumps(gate_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        print(json.dumps(gate_report, ensure_ascii=False, indent=2), flush=True)
        if not local_gate4_passed:
            raise SystemExit(2)
        return

    # 正式 1,500 步训练（支持 --resume-state 精确恢复配置、主权重、动量、数据游标与 RNG）
    start_step = 0
    if args.resume_state is not None:
        start_step, r_epoch, r_cursor = restore_resume_state(
            args.resume_state, trainable, master, optimizer, expected_cfg=resume_cfg,
        )
        if start_step > args.steps:
            raise RuntimeError(f"断点步数 {start_step} 超过目标训练步数 {args.steps}。")
        sampler = DeterministicBatchSampler(len(tr_ds), batch_size=16, seed=args.seed, epoch=r_epoch, cursor=r_cursor)
        print(f"[{variant}] Resumed FP32 master + AdamW + RNG + sampler(ep={r_epoch}, cur={r_cursor}) from step {start_step}", flush=True)

    t0 = time.perf_counter()
    model.train()
    history = []
    val_history = [{"step": 0, **step0_val}]
    if start_step == args.steps:
        val_m = evaluate_endpoint_val(model, val_subset, micro_batch_size=args.micro_batch_size, zero_baseline=False)
        val_history.append({"step": start_step, **val_m})
        ckpt_out = args.output_dir / f"step_{start_step:06d}.pt"
        # 已达目标步数恢复时始终同步重导出推理权重，将本次验证的动作误差写入检查点防与旧文件错配
        save_inference_checkpoint(
            model, master, ckpt_out, step=start_step,
            export_base_ckpt=args.export_base_checkpoint,
            export_stats_json=args.export_dataset_stats,
            extra_meta={**extra_meta, "step0_action_mse": float(step0_val["action_mse"]), "val_action_mse": float(val_m["action_mse"])},
        )
    else:
        for s in range(start_step, args.steps):
            batch = sampler.collate_batch(tr_ds, sampler.next_batch_indices())
            mult = lr_multiplier(s, args.steps, warmup=args.warmup)
            st = step_effective_batch(
                model, batch, trainable, master, optimizer,
                micro_batch_size=args.micro_batch_size, lr_mult=mult,
            )
            if (s + 1) % 50 == 0 or s == start_step:
                rec = {"step": s + 1, "lr_mult": round(mult, 5), **st, "elapsed_s": round(time.perf_counter() - t0, 1)}
                history.append(rec)
                print(f"[Train {s+1}/{args.steps}] loss={st['loss']:.4f} w_vid={st['weighted_video_mse']:.4f} "
                      f"diff_mse={st['diff_mse']:.4f} act={st['action_mse']:.4f} "
                      f"gn_v={st['video_grad_norm']:.2f} gn_a={st['action_grad_norm']:.2f} t={rec['elapsed_s']}s", flush=True)
            if (s + 1) % 500 == 0 or (s + 1) == args.steps:
                val_m = evaluate_endpoint_val(model, val_subset, micro_batch_size=args.micro_batch_size, zero_baseline=False)
                val_history.append({"step": s + 1, **val_m})
                print(f"[Val @{s+1}] loss={val_m['loss']:.5f} roi={val_m['exo_roi_video_loss']:.5f} "
                      f"diff_mse={val_m['diff_mse']:.5f} act={val_m['action_mse']:.5f}", flush=True)
                ckpt_out = args.output_dir / f"step_{s+1:06d}.pt"
                save_inference_checkpoint(
                    model, master, ckpt_out, step=s + 1,
                    export_base_ckpt=args.export_base_checkpoint,
                    export_stats_json=args.export_dataset_stats,
                    extra_meta={**extra_meta, "step0_action_mse": float(step0_val["action_mse"]), "val_action_mse": float(val_m["action_mse"])},
                )
                save_resume_state(
                    master, optimizer, s + 1,
                    epoch=sampler.epoch, cursor=sampler.cursor,
                    resume_cfg=resume_cfg,
                    path=args.output_dir / "latest_resume_state.pt",
                )

    final_val = val_history[-1]
    if int(final_val["step"]) != int(args.steps):
        raise RuntimeError(f"最终验证步数 {final_val['step']} != 目标步数 {args.steps}。")
    action_ratio = final_val["action_mse"] / step0_val["action_mse"]
    summary = {
        "variant": variant,
        "steps": args.steps,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "zero_baseline": zero_val,
        "step0_val": step0_val,
        "final_val": final_val,
        "val_history": val_history,
        "train_history_tail": history[-10:],
        "final_checkpoint": str(args.output_dir / f"step_{args.steps:06d}.pt"),
        "final_action_mse_ratio_vs_step0": action_ratio,
        "action_mse_within_110pct": bool(final_val["action_mse"] <= 1.10 * step0_val["action_mse"]),
    }
    (args.output_dir / "e018_train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
