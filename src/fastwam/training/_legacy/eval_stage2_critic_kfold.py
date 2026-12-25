"""E024 M2.2-V：严格 4 折来源分组零泄漏 Critic 校准（38D 交接无关主组 + 严格过滤 48D 同子集对照）。

关键约束：
1. 严禁窥视整局 success 覆盖短窗末态估值（纯末态 V_ψ(s_post_end)）；
2. 每折内部划分训练子集与内折选模子集，强断言 (train_sources | select_sources) ∩ eval_sources == ∅；
3. 主组 38D = s_phys[0:36] + step_frac(45) + has_target(47)，消除慢环换块交接时序错位；
4. 对照 48D 除排除 truncated=True 外，还显式过滤锚点或末态处换块边界（qlen=0, off=11, pending=1）的样本，
   并与 38D 在相同可验证子集上配对比较；
5. 复用 M2.2-A 产出的 ref_post_states.json 计算同时刻反事实优势 Â_i = V(s^i_post_end) - V(s^ref_post_end)，
   同步输出符号一致率、全胜/全败组虚假优势、同 4 折 step_frac 跨轨迹 AUROC 及分范围自举裁决。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .train_e024_phys_critic import PrivilegedPhysCritic, load_phys_dataset

IDX_38D = list(range(36)) + [45, 47]
IDX_48D = list(range(48))


def _align_m21_to_pre_decision(rows: list[dict]) -> list[dict]:
    """将 M2.1 v2 的 (physics@t_after, meta@t_before) 重排为严格决策前口径。"""
    aligned = []
    for r in rows:
        sp = r["s_phys"]
        if sp.shape[0] < 2 or sp.shape[1] != 48:
            raise RuntimeError(f"{r['source_id']} s_phys 形状异常：{sp.shape}")
        pre_sp = np.concatenate((sp[:-1, :36], sp[1:, 36:]), axis=1).astype(np.float32)
        aligned.append({**r, "s_phys": pre_sp})
    return aligned


def _flatten(rows: list[dict], feat_idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
    xs = [r["s_phys"][:, feat_idx] for r in rows]
    ys = [np.full(len(r["s_phys"]), float(r["success"]), dtype=np.float32) for r in rows]
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def _train_fold_with_inner_select(
    tr_rows: list[dict],
    sel_rows: list[dict],
    feat_idx: list[int],
    *,
    steps: int,
    hidden: int,
    device: torch.device,
    seed: int,
):
    x_tr, y_tr = _flatten(tr_rows, feat_idx)
    x_sel, y_sel = _flatten(sel_rows, feat_idx)
    mean = x_tr.mean(0, keepdims=True)
    std = np.maximum(x_tr.std(0, keepdims=True), 1e-4)
    xt = torch.from_numpy((x_tr - mean) / std).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    xs = torch.from_numpy((x_sel - mean) / std).to(device)
    ys = torch.from_numpy(y_sel).to(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PrivilegedPhysCritic(in_dim=len(feat_idx), hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_brier, best_state, best_step = 1e9, None, 0
    for st in range(1, steps + 1):
        idx = rng.integers(0, len(xt), size=256)
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx])
        loss.backward()
        opt.step()
        if st % 50 == 0 or st == steps:
            model.eval()
            with torch.inference_mode():
                pr = torch.sigmoid(model(xs))
                brier = float(((pr - ys) ** 2).mean().item())
            if brier < best_brier:
                best_brier = brier
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_step = st
            model.train()
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, mean.astype(np.float32), std.astype(np.float32), best_step, round(best_brier, 5)


def _score_vec(model, mean, std, vec48: np.ndarray, feat_idx: list[int], device: torch.device) -> float:
    x = ((np.asarray(vec48, dtype=np.float32)[feat_idx][None]) - mean) / std
    with torch.inference_mode():
        return float(torch.sigmoid(model(torch.from_numpy(x).to(device))).item())


def _is_clean_48d(anchor: dict, b: dict) -> bool:
    if bool(anchor.get("anchor_handoff_mismatch", False)):
        return False
    if bool(b.get("truncated", False)):
        return False
    if bool(b.get("handoff_boundary_end", False)):
        return False
    spe = np.asarray(b["s_phys_end"], dtype=np.float32)
    if (
        int(round(float(spe[44]) * 16.0)) == 0
        and int(round(float(spe[43]) * 12.0)) == 11
        and int(round(float(spe[46]))) == 1
    ):
        return False
    return True


def _eval_oof(
    scored_anchors: list[dict],
    *,
    horizon: int,
    dim_key: str,
    subset_mode: str,
    single_goal_only: bool,
) -> dict:
    """subset_mode: 'all' | 'untruncated' | 'clean_48d'."""
    pool = [a for a in scored_anchors if (not single_goal_only or not bool(a.get("is_multi_goal", False)))]
    pair_wins, pair_tot = {"rand": 0.0, "hand": 0.0, "critic": 0.0}, 0
    top1_net = {"rand": 0.0, "hand": 0.0, "critic": 0.0}
    top1_resc = {"hand": 0, "critic": 0}
    top1_harm = {"hand": 0, "critic": 0}
    mixed = 0
    eval_ancs = 0
    sign_hit, sign_tot = 0, 0
    nz_adv_abs = []
    nz_real_abs = []
    all_win_adv_abs, all_fail_adv_abs = [], []
    all_win_gt01, all_fail_gt01 = 0, 0

    for a in pool:
        ref = int(a["ref_success"])
        bs = [b for b in a["branches"] if int(b["horizon"]) == horizon and b["kind"] != "ref"]
        if subset_mode == "untruncated":
            bs = [b for b in bs if not bool(b.get("truncated", False))]
        elif subset_mode == "clean_48d":
            bs = [b for b in bs if _is_clean_48d(a, b)]
        if len(bs) < 2:
            continue
        eval_ancs += 1
        succs = [int(b["success"]) for b in bs]
        hs = [float(b["hand_progress_score"]) for b in bs]
        # 严格纯末态估值（严禁窥视整局 success）
        cs = [float(b[f"{dim_key}_v_end"]) for b in bs]
        ahas = [b[f"{dim_key}_adv_hat"] for b in bs]

        top1_net["rand"] += float(np.mean(succs) - ref)
        h_pick = succs[int(np.argmax(hs))]
        c_pick = succs[int(np.argmax(cs))]
        top1_net["hand"] += h_pick - ref
        top1_net["critic"] += c_pick - ref
        if ref == 0 and h_pick == 1:
            top1_resc["hand"] += 1
        if ref == 1 and h_pick == 0:
            top1_harm["hand"] += 1
        if ref == 0 and c_pick == 1:
            top1_resc["critic"] += 1
        if ref == 1 and c_pick == 0:
            top1_harm["critic"] += 1

        # 同时刻反事实优势 Â_i 符号与虚假优势统计
        is_all_win = (ref == 1 and all(s == 1 for s in succs))
        is_all_fail = (ref == 0 and all(s == 0 for s in succs))
        for s_val, ah in zip(succs, ahas):
            if ah is None:
                continue
            a_real = s_val - ref
            if a_real != 0:
                sign_tot += 1
                if (ah > 0 and a_real > 0) or (ah < 0 and a_real < 0):
                    sign_hit += 1
                nz_adv_abs.append(abs(float(ah)))
                nz_real_abs.append(abs(float(a_real)))
            if is_all_win:
                all_win_adv_abs.append(abs(float(ah)))
                if abs(float(ah)) > 0.1:
                    all_win_gt01 += 1
            elif is_all_fail:
                all_fail_adv_abs.append(abs(float(ah)))
                if abs(float(ah)) > 0.1:
                    all_fail_gt01 += 1

        if 0 in succs and 1 in succs:
            mixed += 1
            for i in range(len(bs)):
                for j in range(len(bs)):
                    if succs[i] == 1 and succs[j] == 0:
                        pair_tot += 1
                        pair_wins["rand"] += 0.5
                        pair_wins["hand"] += 1.0 if hs[i] > hs[j] else (0.5 if hs[i] == hs[j] else 0.0)
                        pair_wins["critic"] += 1.0 if cs[i] > cs[j] else (0.5 if cs[i] == cs[j] else 0.0)

    nz_mean = float(np.mean(nz_adv_abs)) if nz_adv_abs else None
    real_nz_mean = float(np.mean(nz_real_abs)) if nz_real_abs else None
    win_mean = float(np.mean(all_win_adv_abs)) if all_win_adv_abs else None
    fail_mean = float(np.mean(all_fail_adv_abs)) if all_fail_adv_abs else None
    return {
        "pool_anchors": len(pool),
        "evaluated_anchors": eval_ancs,
        "mixed_anchors": mixed,
        "pairs": pair_tot,
        "pair_auroc": {k: (round(float(v) / pair_tot, 4) if pair_tot else None) for k, v in pair_wins.items()},
        "top1_net": {k: round(float(v), 3) for k, v in top1_net.items()},
        "top1_rescued": top1_resc,
        "top1_harmed": top1_harm,
        "adv_hat_sign_acc": round(sign_hit / sign_tot, 4) if sign_tot else None,
        "adv_hat_nonzero_n": sign_tot,
        "adv_real_nonzero_abs_mean": round(real_nz_mean, 4) if real_nz_mean is not None else None,
        "adv_hat_nonzero_abs_mean": round(nz_mean, 4) if nz_mean is not None else None,
        "spurious_all_win_abs_mean": round(win_mean, 4) if win_mean is not None else None,
        "spurious_all_win_gt01_frac": round(all_win_gt01 / len(all_win_adv_abs), 4) if all_win_adv_abs else None,
        "spurious_all_fail_abs_mean": round(fail_mean, 4) if fail_mean is not None else None,
        "spurious_all_fail_gt01_frac": round(all_fail_gt01 / len(all_fail_adv_abs), 4) if all_fail_adv_abs else None,
    }


def _passes_bootstrap_gate(res: dict) -> dict:
    p_auc = res["pair_auroc"]["critic"]
    t_c, t_r, t_h = res["top1_net"]["critic"], res["top1_net"]["rand"], res["top1_net"]["hand"]
    s_acc = res["adv_hat_sign_acc"]
    # plan_m22.md 第四道门槛分母为非零真实优势均值 |A_real|（二元终局差即 1.0，阈值 0.5）
    real_nz_m = res["adv_real_nonzero_abs_mean"]
    sp_w, sp_f = res["spurious_all_win_abs_mean"], res["spurious_all_fail_abs_mean"]
    c1 = bool(t_c > 0 and t_c > t_r and t_c > t_h)
    c2 = bool(p_auc is not None and p_auc >= 0.70)
    c3 = bool(s_acc is not None and s_acc >= 0.65)
    c4_w = bool(real_nz_m is not None and (sp_w is None or sp_w < 0.5 * real_nz_m))
    c4_f = bool(real_nz_m is not None and (sp_f is None or sp_f < 0.5 * real_nz_m))
    c4 = c4_w and c4_f
    return {
        "passed": bool(c1 and c2 and c3 and c4),
        "top1_pos_gt_baselines": c1,
        "pair_auroc_ge_070": c2,
        "adv_sign_ge_065": c3,
        "spurious_lt_half_real_nz": c4,
        "spurious_threshold_real_nz_half": round(0.5 * real_nz_m, 4) if real_nz_m is not None else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-glob", required=True)
    p.add_argument("--branches-summary", type=Path, required=True)
    p.add_argument("--ref-post-states", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    rows, _ = load_phys_dataset(args.data_glob)
    rows = _align_m21_to_pre_decision(rows)
    anchors = json.loads(args.branches_summary.read_text(encoding="utf-8"))["anchors"]
    ref_post_all = json.loads(args.ref_post_states.read_text(encoding="utf-8"))["anchors"]
    anc_sids = sorted({str(a["item_id"]) for a in anchors})
    dev = torch.device(args.device)

    scored: list[dict] = []
    fold_audits = []
    step_frac_aurocs = []
    for fi in range(args.folds):
        eval_sids = set(anc_sids[fi::args.folds])
        avail_rows = sorted([r for r in rows if str(r["source_id"]) not in eval_sids], key=lambda r: str(r["source_id"]))
        # 每折内部留出 ~20% 来源做内折选模验证（与 eval_sids 交集硬断言为 0）
        sel_sids = {str(r["source_id"]) for r in avail_rows[::5]}
        tr_rows = [r for r in avail_rows if str(r["source_id"]) not in sel_sids]
        sel_rows = [r for r in avail_rows if str(r["source_id"]) in sel_sids]
        tr_sids = {str(r["source_id"]) for r in tr_rows}
        assert not ((tr_sids | sel_sids) & eval_sids), f"Fold {fi} 泄漏！"
        assert not (tr_sids & sel_sids), f"Fold {fi} 内折选模泄漏！"

        m38, mu38, sd38, st38, br38 = _train_fold_with_inner_select(tr_rows, sel_rows, IDX_38D, steps=args.steps, hidden=128, device=dev, seed=2026 + fi)
        m48, mu48, sd48, st48, br48 = _train_fold_with_inner_select(tr_rows, sel_rows, IDX_48D, steps=args.steps, hidden=128, device=dev, seed=3026 + fi)

        # 同 4 折 step_frac 跨轨迹捷径对照
        eval_nat = [r for r in rows if str(r["source_id"]) in eval_sids]
        if eval_nat:
            sf_x = np.concatenate([r["s_phys"][:, 45] for r in eval_nat], axis=0)
            sf_y = np.concatenate([np.full(len(r["s_phys"]), float(r["success"])) for r in eval_nat], axis=0)
            auc_sf = _binary_auroc(sf_x, sf_y)
            if auc_sf is not None:
                step_frac_aurocs.append(auc_sf)

        fold_ancs = [a for a in anchors if str(a["item_id"]) in eval_sids]
        for a in fold_ancs:
            aid_k = str(a["anchor_idx"])
            rp_doc = ref_post_all.get(aid_k, {})
            rp_states = rp_doc.get("states", {})
            new_bs = []
            for b in a["branches"]:
                s_end = np.asarray(b["s_phys_end"], dtype=np.float32)
                pes_k = str(int(b["post_end_step"]))
                v38_end = _score_vec(m38, mu38, sd38, s_end, IDX_38D, dev)
                v48_end = _score_vec(m48, mu48, sd48, s_end, IDX_48D, dev)
                a38, a48 = None, None
                if pes_k in rp_states:
                    s_ref = np.asarray(rp_states[pes_k], dtype=np.float32)
                    a38 = v38_end - _score_vec(m38, mu38, sd38, s_ref, IDX_38D, dev)
                    a48 = v48_end - _score_vec(m48, mu48, sd48, s_ref, IDX_48D, dev)
                new_bs.append({
                    **b,
                    "d38_v_end": v38_end, "d38_adv_hat": a38,
                    "d48_v_end": v48_end, "d48_adv_hat": a48,
                })
            scored.append({**a, "branches": new_bs})
        fold_audits.append({
            "fold": fi, "train_sources": len(tr_sids), "select_sources": len(sel_sids),
            "select_pos_sources": sum(1 for r in sel_rows if int(r["success"]) == 1),
            "select_neg_sources": sum(1 for r in sel_rows if int(r["success"]) == 0),
            "eval_anchor_sources": len(eval_sids), "overlap": 0,
            "d38_best_step": st38, "d38_sel_brier": br38,
            "d48_best_step": st48, "d48_sel_brier": br48,
        })

    def _pack_scope(single_goal_only: bool) -> dict:
        return {
            "d38_H1_all": _eval_oof(scored, horizon=1, dim_key="d38", subset_mode="all", single_goal_only=single_goal_only),
            "d38_H6_all": _eval_oof(scored, horizon=6, dim_key="d38", subset_mode="all", single_goal_only=single_goal_only),
            "d38_H6_untrunc": _eval_oof(scored, horizon=6, dim_key="d38", subset_mode="untruncated", single_goal_only=single_goal_only),
            "d38_H1_clean48": _eval_oof(scored, horizon=1, dim_key="d38", subset_mode="clean_48d", single_goal_only=single_goal_only),
            "d48_H1_clean48": _eval_oof(scored, horizon=1, dim_key="d48", subset_mode="clean_48d", single_goal_only=single_goal_only),
            "d38_H6_clean48": _eval_oof(scored, horizon=6, dim_key="d38", subset_mode="clean_48d", single_goal_only=single_goal_only),
            "d48_H6_clean48": _eval_oof(scored, horizon=6, dim_key="d48", subset_mode="clean_48d", single_goal_only=single_goal_only),
        }

    all_g = _pack_scope(False)
    sgl_g = _pack_scope(True)
    gates = {
        "all_goals_H1_38d": _passes_bootstrap_gate(all_g["d38_H1_all"]),
        "all_goals_H6_38d": _passes_bootstrap_gate(all_g["d38_H6_all"]),
        "single_goal_H1_38d": _passes_bootstrap_gate(sgl_g["d38_H1_all"]),
        "single_goal_H6_38d": _passes_bootstrap_gate(sgl_g["d38_H6_all"]),
    }
    if gates["all_goals_H1_38d"]["passed"] or gates["all_goals_H6_38d"]["passed"]:
        verdict = "enable_global_bootstrap"
    elif gates["single_goal_H1_38d"]["passed"] or gates["single_goal_H6_38d"]["passed"]:
        verdict = "enable_single_goal_only_bootstrap"
    else:
        verdict = "defer_bootstrap_keep_terminal_rl"

    import subprocess
    fw_sha = subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"], text=True).strip()
    sf_raw = round(float(np.mean(step_frac_aurocs)), 4) if step_frac_aurocs else None
    sf_max_dir = round(max(sf_raw, 1.0 - sf_raw), 4) if sf_raw is not None else None
    out = {
        "fast_wam_sha": fw_sha,
        "runtime_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "leakage_scope": "source_trajectory_level_zero_overlap (train+inner_select vs eval_anchors)",
        "s_phys_alignment": "pre_decision (M2.1 phys[t-1,:36] + meta[t,36:48]); no terminal-label peeking",
        "step_frac_only_oof_auroc_mean": sf_raw,
        "step_frac_only_oof_auroc_max_dir": sf_max_dir,
        "folds": fold_audits,
        "all_goals": all_g,
        "single_goal_only": sgl_g,
        "bootstrap_gates": gates,
        "verdict": verdict,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "step_frac_oof_auroc": out["step_frac_only_oof_auroc_mean"], "gates": gates}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
