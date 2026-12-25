"""E024 阶段 3 & 4：训练期特权低维物理 Critic V_ψ(s_phys) 与 Gate 3 无偏校准脚本。

用法：
  # 训练 V_ψ（输入 natural_phys.npz，严格按 source_id 轨迹级零泄漏切分）
  python scripts/train_e024_phys_critic.py --mode train --data-glob ".../*_phys.npz" --out-dir ...
  # Gate 3 离线校准（在 360 全终局分支上零额外仿真对比 Rand / Hand / Critic）
  python scripts/train_e024_phys_critic.py --mode calibrate --critic-ckpt .../critic_best.pt --branches-json .../branches_summary.json --out-dir ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

PHYS_STATE_DIM = 48


def _atomic_json_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class PrivilegedPhysCritic(nn.Module):
    """轻量特权低维物理价值网络（~23K 参数，仅训练期使用，部署期移除）。"""

    def __init__(self, in_dim: int = PHYS_STATE_DIM, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def load_phys_dataset(pattern: str, exclude_sources: set[str] | None = None) -> tuple[list[dict], int]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise RuntimeError(f"未匹配到物理状态文件：{pattern}")
    rows = []
    excluded = exclude_sources or set()
    excluded_count = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            sid = str(d["source_id"])
            if any(tok in sid for tok in ("_task00__", "_task01__", "_task02__")):
                raise RuntimeError(f"Critic 数据集发现盲测任务 task00-02：{sid} ({p})")
            if sid in excluded:
                excluded_count += 1
                continue
            s_phys = np.asarray(d["s_phys"], dtype=np.float32)
            succ = float(d["success"])
            if s_phys.ndim != 2 or s_phys.shape[1] != PHYS_STATE_DIM:
                raise RuntimeError(f"{p} s_phys 形状异常：{s_phys.shape}")
            if not bool(np.isfinite(s_phys).all()):
                raise RuntimeError(f"{p} s_phys 含非有限值")
            rows.append({
                "source_id": sid,
                "s_phys": s_phys,
                "success": succ,
            })
    if not rows:
        raise RuntimeError("过滤后数据集为空")
    return rows, excluded_count


def split_by_source(rows: list[dict], val_frac: float = 0.2, seed: int = 2026) -> tuple[list[dict], list[dict]]:
    sids = sorted({r["source_id"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(sids)
    n_val = max(1, int(round(len(sids) * val_frac)))
    val_sids = set(sids[:n_val])
    tr = [r for r in rows if r["source_id"] not in val_sids]
    va = [r for r in rows if r["source_id"] in val_sids]
    assert {r["source_id"] for r in tr}.isdisjoint({r["source_id"] for r in va})
    return tr, va


def _parse_exclude_sources(path: Path | None) -> set[str]:
    if path is None:
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "sources" not in raw or not isinstance(raw["sources"], list):
            raise ValueError(f"exclude_sources_json 字典格式须含 sources 列表：{path}")
        vals = raw["sources"]
    elif isinstance(raw, list):
        vals = raw
    else:
        raise ValueError(f"exclude_sources_json 格式不支持：{type(raw)}")
    out = {str(x) for x in vals}
    if not out:
        raise ValueError(f"exclude_sources_json 为空：{path}")
    return out


def train_critic(args) -> dict:
    exclude = _parse_exclude_sources(args.exclude_sources_json)
    rows, excluded_count = load_phys_dataset(args.data_glob, exclude_sources=exclude)
    if exclude and excluded_count == 0:
        raise RuntimeError(f"传入了 {len(exclude)} 个排除来源，但实际未过滤任何文件，请核对 source_id 命名")
    tr_rows, va_rows = split_by_source(rows, val_frac=args.val_frac, seed=args.seed)

    x_tr = np.concatenate([r["s_phys"] for r in tr_rows], axis=0)
    y_tr = np.concatenate([np.full(len(r["s_phys"]), r["success"], dtype=np.float32) for r in tr_rows], axis=0)
    x_va = np.concatenate([r["s_phys"] for r in va_rows], axis=0)
    y_va = np.concatenate([np.full(len(r["s_phys"]), r["success"], dtype=np.float32) for r in va_rows], axis=0)

    mean = x_tr.mean(axis=0, keepdims=True)
    std = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-4)
    x_tr_n = (x_tr - mean) / std
    x_va_n = (x_va - mean) / std

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = PrivilegedPhysCritic(PHYS_STATE_DIM, hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    xt_va = torch.from_numpy(x_va_n).to(device)
    best_brier = float("inf")
    best_state = None
    best_metrics = None
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(x_tr_n), size=args.batch_size)
        xb = torch.from_numpy(x_tr_n[idx]).to(device)
        yb = torch.from_numpy(y_tr[idx]).to(device)
        opt.zero_grad(set_to_none=True)
        logit = model(xb)
        loss = F.binary_cross_entropy_with_logits(logit, yb)
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(f"Critic 非有限损失：{loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.inference_mode():
                vl = model(xt_va)
                vp = torch.sigmoid(vl).cpu().numpy()
                bce = float(F.binary_cross_entropy_with_logits(vl, torch.from_numpy(y_va).to(device)).item())
            model.train()
            brier = float(((vp - y_va) ** 2).mean())
            auc = compute_auroc((y_va > 0.5).astype(np.int64), vp)
            if brier < best_brier:
                best_brier = brier
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"step": step, "val_bce": bce, "val_brier": brier, "val_auroc": auc}
            print(f"step {step:04d}/{args.steps} | tr_bce={float(loss.item()):.4f} | val_bce={bce:.4f} brier={brier:.4f} auc={auc:.4f} | {time.monotonic()-t0:.1f}s", flush=True)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "in_dim": PHYS_STATE_DIM,
        "hidden": args.hidden,
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "model": best_state,
        "best_metrics": best_metrics,
        "excluded_sources": sorted(exclude),
    }
    _atomic_torch_save(payload, out_dir / "critic_best.pt")
    summary = {
        "train_steps": int(len(x_tr)),
        "val_steps": int(len(x_va)),
        "train_sources": len({r["source_id"] for r in tr_rows}),
        "val_sources": len({r["source_id"] for r in va_rows}),
        "excluded_requested": len(exclude),
        "excluded_matched": int(excluded_count),
        "best_metrics": best_metrics,
    }
    _atomic_json_save(summary, out_dir / "critic_train_summary.json")
    return summary


def _score_subset(anchors: list[dict], model, mean: np.ndarray, std: np.ndarray, *, horizon: int, untruncated_only: bool = False) -> dict:
    pair_scores = {"hand": [], "critic": []}
    pair_labels = []
    top1_net = {"rand": 0.0, "hand": 0, "critic": 0}
    used_anchors = 0
    for anc in anchors:
        cands = [
            c for c in anc["branches"]
            if c.get("kind") != "ref"
            and int(c.get("horizon", -1)) == int(horizon)
            and (not untruncated_only or not bool(c.get("truncated", False)))
        ]
        if not cands:
            continue
        used_anchors += 1
        g_ref = int(anc["ref_success"])
        s_end = np.stack([np.asarray(c["s_phys_end"], dtype=np.float32) for c in cands], axis=0)
        s0 = np.asarray(anc["s_phys_anchor"], dtype=np.float32)[None, :]
        with torch.inference_mode():
            v_end = torch.sigmoid(model(torch.from_numpy((s_end - mean) / std))).numpy()
            v0 = float(torch.sigmoid(model(torch.from_numpy((s0 - mean) / std))).item())
        dv = v_end - v0
        hs = np.asarray([float(c["hand_progress_score"]) for c in cands], dtype=np.float64)
        gs = np.asarray([int(c["success"]) for c in cands], dtype=np.int64)
        top1_net["rand"] += float(gs.mean() - g_ref)
        top1_net["hand"] += int(gs[int(np.argmax(hs))] - g_ref)
        top1_net["critic"] += int(gs[int(np.argmax(dv))] - g_ref)
        if gs.min() != gs.max():
            for i in range(len(cands)):
                for j in range(len(cands)):
                    if gs[i] == 1 and gs[j] == 0:
                        pair_labels.append(1)
                        pair_scores["hand"].append(float(hs[i] - hs[j]))
                        pair_scores["critic"].append(float(dv[i] - dv[j]))

    def _pair_acc(diffs: list[float]) -> float:
        if not diffs:
            return float("nan")
        arr = np.asarray(diffs, dtype=np.float64)
        return float(((arr > 0).sum() + 0.5 * (arr == 0).sum()) / len(arr))

    c_auc = _pair_acc(pair_scores["critic"])
    return {
        "used_anchors": used_anchors,
        "mixed_outcome_pairs": len(pair_labels),
        "pair_auroc": {
            "rand": 0.5,
            "hand": _pair_acc(pair_scores["hand"]),
            "critic": c_auc,
        },
        "top1_net_rescues": top1_net,
        "critic_passes_gate3": bool(
            np.isfinite(c_auc)
            and c_auc >= 0.70
            and top1_net["critic"] > 0
            and top1_net["critic"] > top1_net["hand"]
        ),
    }


def calibrate_gate3(args) -> dict:
    """按 H=1 与 H=6 分别独立运行 Gate 3 零额外仿真校准（严格避免混池混淆干预时长）。"""
    ckpt = torch.load(args.critic_ckpt, weights_only=False, map_location="cpu")
    model = PrivilegedPhysCritic(ckpt["in_dim"], hidden=ckpt["hidden"]).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    mean = ckpt["mean"].astype(np.float32)
    std = ckpt["std"].astype(np.float32)

    data = json.loads(args.branches_json.read_text(encoding="utf-8"))
    anchors = data["anchors"]
    horizons = sorted({int(b["horizon"]) for a in anchors for b in a["branches"] if "horizon" in b})
    by_h = {}
    by_h_untrunc = {}
    for h in horizons:
        by_h[f"H{h}"] = _score_subset(anchors, model, mean, std, horizon=h, untruncated_only=False)
        by_h_untrunc[f"H{h}"] = _score_subset(anchors, model, mean, std, horizon=h, untruncated_only=True)
    report = {
        "early_stop": bool(data.get("early_stop", False)),
        "completed_anchors": len(anchors),
        "by_horizon": by_h,
        "by_horizon_untruncated_only": by_h_untrunc,
    }
    _atomic_json_save(report, args.out_dir.resolve() / "gate3_calibration.json")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data-glob", required=True)
    tr.add_argument("--out-dir", type=Path, required=True)
    tr.add_argument("--exclude-sources-json", type=Path, default=None)
    tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    tr.add_argument("--hidden", type=int, default=128)
    tr.add_argument("--steps", type=int, default=1500)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--eval-every", type=int, default=100)
    tr.add_argument("--val-frac", type=float, default=0.2)
    tr.add_argument("--seed", type=int, default=2026)

    cal = sub.add_parser("calibrate")
    cal.add_argument("--critic-ckpt", type=Path, required=True)
    cal.add_argument("--branches-json", type=Path, required=True)
    cal.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.mode == "train":
        train_critic(args)
    else:
        calibrate_gate3(args)


if __name__ == "__main__":
    main()
