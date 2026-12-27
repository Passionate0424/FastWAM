"""E024 阶段 2/3：AR(1) 精确闭式块级 PPO-Clip 训练器（贯通 V8 §4.3 hist_feat，含真实正负优势 preflight 门控）。"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .e024_ar1 import ar1_analytic_kl, ar1_sequence_log_prob, ppo_clip_surrogate
from fastwam.models.wan22.e008_edge_fast import E008EdgeFast, audit_edge_bytes
from torch.func import functional_call


class _DeployStepWrap(torch.nn.Module):
    """对齐 serve_dual_fast.py 的单步前向（供 functional_call 注入 BF16 可微权重视图，支持 flow_steps=1/2）。"""

    def __init__(self, inner: E008EdgeFast, flow_steps: int = 2):
        super().__init__()
        if int(flow_steps) not in (1, 2):
            raise ValueError(f"flow_steps 仅支持 (1, 2)，收到：{flow_steps}")
        self.inner = inner
        self.flow_steps = int(flow_steps)

    def forward(self, wc, wp, ns, pv, bc, off, ref, res, sm, sw, hf, *, context_only=False):
        cond = self.inner.encode_context(wc, wp, ns, pv, bc[:, 0], off, ref, res, hist_feat=hf)
        if context_only:
            return cond
        u = self.inner.predict_pose_chunk(bc, cond, flow_steps=self.flow_steps)
        a, _ = self.inner.encode_gain(cond, off, sm, sw)
        g = self.inner.grip_head(cond)
        return u[:, 0] * a.unsqueeze(-1), u, g


def _bf16_state_dict(wrap: _DeployStepWrap) -> dict[str, torch.Tensor]:
    """从 FP32 主参数生成可微 BF16 参数与缓冲区视图，反向梯度自动回写 FP32 主参数。"""
    out: dict[str, torch.Tensor] = {}
    for n, p in wrap.named_parameters():
        out[n] = p.to(torch.bfloat16) if p.is_floating_point() else p
    for n, b in wrap.named_buffers():
        out[n] = b.to(torch.bfloat16) if b.is_floating_point() else b
    return out


def _forward_branch_deploy_b1(
    wrap: _DeployStepWrap,
    state_bf16: dict[str, torch.Tensor],
    s: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """与 serve_e019_policy.py 完全一致的 BF16 权重、B=1 逐步、无 autocast 部署前向。"""
    inner = wrap.inner
    if inner.use_hist_proj:
        if s["hist_feat"] is None or s["hist_feat"].shape[-1] != inner.hist_dim:
            raise RuntimeError(
                f"模型启用了 use_hist_proj (hist_dim={inner.hist_dim})，但分支缺少匹配 hist_feat："
                f"{None if s['hist_feat'] is None else s['hist_feat'].shape}"
            )
        if not bool(np.isfinite(s["hist_feat"]).all()):
            raise RuntimeError("hist_feat 含非有限值")
    k_len = int(s["wrist_curr_112"].shape[0])
    mus, us, gs = [], [], []
    for k in range(k_len):
        inputs = _snapshot_inputs(s, k, device, inner.use_hist_proj)
        mu_k, u_k, g_k = functional_call(wrap, state_bf16, inputs, strict=True)
        mus.append(mu_k.float())
        us.append(u_k.float())
        gs.append(g_k.float())
    return torch.cat(mus, dim=0), torch.cat(us, dim=0), torch.cat(gs, dim=0)


def _snapshot_inputs(sample, step, device, use_hist_proj):
    keys = (
        "wrist_curr_112", "wrist_prev_112", "norm_state", "proprio_vel", "base_chunk",
        "chunk_offset", "reference", "residual", "last_score_main", "last_score_wrist",
    )
    inputs = [
        torch.from_numpy(
            sample[key][step:step+1].astype(np.float32) if key in ("reference", "residual")
            else sample[key][step:step+1]
        ).to(device)
        for key in keys
    ]
    history = torch.from_numpy(sample["hist_feat"][step:step+1]).to(device) if use_hist_proj else None
    return (*inputs, history)


def _forward_branch_mu(
    model: E008EdgeFast,
    s: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """保留兼容入口（供外部复用脚本按需调用）：直接走纯 BF16 B=1 无 autocast 部署前向。"""
    wrap = _DeployStepWrap(model)
    return _forward_branch_deploy_b1(wrap, _bf16_state_dict(wrap), s, device)


def _atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_stage2_branches(
    summary_json: Path,
    allowed_item_ids: set[str] | None = None,
) -> list[dict]:
    """从 branches_summary.json 加载全部带 ar1_window_inputs.npz 的有效 AR(1) 分支并计算同锚点对称优势。

    当提供 allowed_item_ids（来自统一全 40 任务非评测清单与 SHA256）时，按清单成员资格校验；
    否则保留旧 E024 的 task00-02 隔离校验。严格分离真实终局 ep_success 与短窗自举 bootstrap_value。
    """
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    if data.get("diagnostic_only") is True:
        raise ValueError("诊断分支不可用于 PPO 训练")
    samples: list[dict] = []
    for anc in data["anchors"]:
        sid = str(anc["item_id"])
        if allowed_item_ids is not None:
            if sid not in allowed_item_ids:
                raise RuntimeError(f"PPO 训练集包含非评测统一清单之外的条件：{sid}")
        elif any(tok in sid for tok in ("_task00__", "_task01__", "_task02__")):
            raise RuntimeError(f"PPO 训练集混入盲测任务 task00-02：{sid}")
        ref_val = anc.get("ref_success")
        if ref_val is None:
            ref_val = anc.get("ref_bootstrap_value")
        if ref_val is None:
            raise ValueError(f"锚点缺少 ref_success 或 ref_bootstrap_value：{sid}")
        ref_succ = float(ref_val)
        phys = np.asarray(anc["s_phys_anchor"], dtype=np.float32) if anc.get("s_phys_anchor") is not None else None
        aligned = bool(anc.get("s_phys_anchor_after_handoff", False))
        weight = float(anc["w_nat"]) if aligned else 1.0
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(f"无效的自然分布权重：{sid}")
        ar1_bs = [b for b in anc["branches"] if b["kind"] == "ar1" and b.get("window_inputs_path")]
        if not ar1_bs:
            continue
        # 按 horizon 分组计算组内去均值/对称优势（同锚点相对 ref 与组均值，严格区分真实终局与自举估值）
        for h in sorted({int(b["horizon"]) for b in ar1_bs}):
            grp = [b for b in ar1_bs if int(b["horizon"]) == h]
            rs_list = []
            for b in grp:
                ep_s = b.get("ep_success", b.get("success"))
                if ep_s is not None:
                    rs_list.append(float(ep_s))
                elif b.get("bootstrap_value") is not None:
                    rs_list.append(float(b["bootstrap_value"]))
                else:
                    raise ValueError(f"分支缺少 ep_success 或 bootstrap_value：{sid}")
            rs = np.array(rs_list, dtype=np.float32)
            mean_r = float(rs.mean())
            for b, r_val in zip(grp, rs_list):
                win_p = Path(b["window_inputs_path"])
                if not win_p.is_file():
                    raise FileNotFoundError(f"缺少 ar1_window_inputs.npz：{win_p}")
                adv = (r_val - ref_succ) + 0.5 * (r_val - mean_r)
                is_full_terminal = b.get("ep_success", b.get("success")) is not None
                with np.load(win_p, allow_pickle=False) as w:
                    valid_len = int(w["valid_len"])
                    if valid_len < 1:
                        raise RuntimeError(f"窗口长度异常：{win_p}")
                    if is_full_terminal and int(w["success"]) != int(round(r_val)):
                        raise RuntimeError(f"全终局窗口标签异常：{win_p}")
                    if aligned and not np.array_equal(w["s_phys"][0], phys):
                        raise ValueError(f"分叉首步物理状态和锚点不一致：{win_p}")
                    rec = {
                        "source_id": sid,
                        "anchor": int(anc["anchor"]),
                        "horizon": h,
                        "beta": float(b["beta"]),
                        "valid_len": valid_len,
                        "ref_success": ref_succ,
                        "success": r_val,
                        "is_full_terminal": is_full_terminal,
                        "adv": float(adv),
                        "s_phys_anchor": phys,
                        "s_phys_anchor_after_handoff": aligned,
                        "w_nat": weight,
                        "source_group": str(anc.get("source_group", sid)),
                        "wrist_curr_112": np.asarray(w["wrist_curr_112"], dtype=np.uint8),
                        "wrist_prev_112": np.asarray(w["wrist_prev_112"], dtype=np.uint8),
                        "norm_state": np.asarray(w["norm_state"], dtype=np.float32),
                        "proprio_vel": np.asarray(w["proprio_vel"], dtype=np.float32),
                        "base_chunk": np.asarray(w["base_chunk"], dtype=np.float32),
                        "chunk_offset": np.asarray(w["chunk_offset"], dtype=np.int64),
                        "reference": np.asarray(w["reference"], dtype=np.float16),
                        "residual": np.asarray(w["residual"], dtype=np.float16),
                        "last_score_main": np.asarray(w["last_score_main"], dtype=np.float32),
                        "last_score_wrist": np.asarray(w["last_score_wrist"], dtype=np.float32),
                        "hist_feat": np.asarray(w["hist_feat"], dtype=np.float32) if "hist_feat" in w.files else None,
                        "mu_srv": np.asarray(w["mu"], dtype=np.float32),
                        "delta_raw": np.asarray(w["delta_raw"], dtype=np.float32),
                    }
                samples.append(rec)
    if not samples:
        raise RuntimeError(f"未在 {summary_json} 找到有效 AR(1) PPO 分支")
    return samples


def load_win_protect_states(summary_json: Path, *, allowed_item_ids: set[str] | None = None) -> list[dict]:
    """提取全部重标 ref_success==1 锚点的无扰动 ref 分支，构成独立赢局均值保护池。"""
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    if data.get("diagnostic_only") is True:
        raise ValueError("诊断分支不可用于 PPO 训练")
    out: list[dict] = []
    for anc in data["anchors"]:
        sid = str(anc["item_id"])
        if allowed_item_ids is not None:
            if sid not in allowed_item_ids:
                raise RuntimeError(f"赢局保护池混入统一非评测清单之外的条件：{sid}")
        elif any(tok in sid for tok in ("_task00__", "_task01__", "_task02__")):
            raise RuntimeError(f"赢局保护池混入盲测任务 task00-02：{sid}")
        if int(anc["ref_success"]) != 1:
            continue
        ref_b = next((b for b in anc["branches"] if b["kind"] == "ref" and b.get("window_inputs_path")), None)
        if ref_b is None:
            continue
        win_p = Path(ref_b["window_inputs_path"])
        with np.load(win_p, allow_pickle=False) as w:
            if int(w["success"]) != 1:
                raise RuntimeError(f"赢局保护分支 success != 1：{win_p}")
            out.append({
                "source_id": sid,
                "anchor": int(anc["anchor"]),
                "horizon": 1,
                "valid_len": int(w["valid_len"]),
                "wrist_curr_112": np.asarray(w["wrist_curr_112"], dtype=np.uint8),
                "wrist_prev_112": np.asarray(w["wrist_prev_112"], dtype=np.uint8),
                "norm_state": np.asarray(w["norm_state"], dtype=np.float32),
                "proprio_vel": np.asarray(w["proprio_vel"], dtype=np.float32),
                "base_chunk": np.asarray(w["base_chunk"], dtype=np.float32),
                "chunk_offset": np.asarray(w["chunk_offset"], dtype=np.int64),
                "reference": np.asarray(w["reference"], dtype=np.float16),
                "residual": np.asarray(w["residual"], dtype=np.float16),
                "last_score_main": np.asarray(w["last_score_main"], dtype=np.float32),
                "last_score_wrist": np.asarray(w["last_score_wrist"], dtype=np.float32),
                "hist_feat": np.asarray(w["hist_feat"], dtype=np.float32) if "hist_feat" in w.files else None,
                "mu_srv": np.asarray(w["mu"], dtype=np.float32),
            })
    return out


def _freeze_bn_eval(model: E008EdgeFast) -> None:
    for mod in model.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            mod.eval()


def _forward_branch_mu(
    model: E008EdgeFast,
    s: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wc = torch.from_numpy(s["wrist_curr_112"]).to(device)
    wp = torch.from_numpy(s["wrist_prev_112"]).to(device)
    ns = torch.from_numpy(s["norm_state"]).to(device)
    pv = torch.from_numpy(s["proprio_vel"]).to(device)
    bc = torch.from_numpy(s["base_chunk"]).to(device)
    off = torch.from_numpy(s["chunk_offset"]).to(device)
    ref = torch.from_numpy(s["reference"].astype(np.float32)).to(device)
    res = torch.from_numpy(s["residual"].astype(np.float32)).to(device)
    sm = torch.from_numpy(s["last_score_main"]).to(device)
    sw = torch.from_numpy(s["last_score_wrist"]).to(device)
    hf = None
    if model.use_hist_proj:
        if s["hist_feat"] is None or s["hist_feat"].shape[-1] != model.hist_dim:
            raise RuntimeError(
                f"模型启用了 use_hist_proj (hist_dim={model.hist_dim})，但分支缺少匹配 hist_feat："
                f"{None if s['hist_feat'] is None else s['hist_feat'].shape}"
            )
        hf = torch.from_numpy(s["hist_feat"]).to(device)
        if not bool(torch.isfinite(hf).all().item()):
            raise RuntimeError("hist_feat 含非有限值")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.enable_grad():
        cond = model.encode_context(wc, wp, ns, pv, bc[:, 0], off, ref, res, hist_feat=hf)
        u_chunk = model.predict_pose_chunk(bc.to(dtype=cond.dtype), cond)
        alpha, _ = model.encode_gain(cond, off, sm, sw)
        mu = (u_chunk[:, 0] * alpha.unsqueeze(-1)).float()
        grip = model.grip_head(cond).float()
    return mu, u_chunk.float(), grip


def _build_model(ckpt_path: Path, device: torch.device) -> tuple[E008EdgeFast, dict]:
    ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    model = E008EdgeFast(
        "E2", pretrained=False,
        use_gain_head=bool(ckpt.get("use_gain_head", True)),
        use_hist_proj=bool(ckpt.get("use_hist_proj", False)),
        hist_dim=int(ckpt.get("hist_dim", 34)),
        head_type=str(ckpt.get("head_type", "flow")),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.train()
    _freeze_bn_eval(model)
    return model, ckpt


def run_ppo(args) -> dict:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    samples = load_stage2_branches(args.branches_summary)
    protect_pool = load_win_protect_states(args.branches_summary) if args.protect_coef > 0.0 else []
    active = [s for s in samples if abs(s["adv"]) > 1e-6]
    pos_cnt = sum(1 for s in active if s["adv"] > 0)
    neg_cnt = sum(1 for s in active if s["adv"] < 0)
    if pos_cnt == 0 or neg_cnt == 0:
        raise RuntimeError(f"需要同时包含正/负真实优势分支才能运行 PPO（当前 pos={pos_cnt}, neg={neg_cnt}, total={len(samples)}）")
    if args.protect_coef > 0.0 and not protect_pool:
        raise RuntimeError("启用 protect_coef > 0 但未找到 ref_success==1 的赢局保护分支")

    model, src_ckpt = _build_model(args.ckpt, device)
    frozen_names: list[str] = []
    frozen_init: dict[str, torch.Tensor] = {}
    if args.freeze_wrist_backbone:
        for name, p in model.named_parameters():
            if name.startswith("wrist_stem.") or name.startswith("wrist_layers."):
                p.requires_grad = False
                frozen_names.append(name)
                frozen_init[name] = p.detach().cpu().clone()
        if not frozen_names:
            raise RuntimeError("启用 --freeze-wrist-backbone 但未匹配到任何 wrist_stem/wrist_layers 参数")

    # 冻结参考教师（用于函数空间输出锚定 ||u - u_ref||^2、夹爪蒸馏与赢局均值保护 ||αu - α_old u_old||^2）
    ref_model, _ = _build_model(args.ckpt, device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    out_dir = args.out_dir.resolve()
    if args.mode == "preflight" and (out_dir / "ppo_preflight.json").is_file():
        raise RuntimeError(f"拒绝覆盖既有 preflight 证据：{out_dir / 'ppo_preflight.json'}")
    if args.mode == "train" and ((out_dir / "ppo_train_summary.json").is_file() or (out_dir / "fast_bf16.pt").is_file()):
        raise RuntimeError(f"拒绝覆盖既有训练产物：{out_dir}")

    # 第 0 步全池校验（186/186）：FP32 主参数 + 可微 BF16 B=1 无 autocast 部署前向必须逐位对齐真实 mu_srv
    wrap = _DeployStepWrap(model)
    ref_wrap = _DeployStepWrap(ref_model)
    ref_state0 = _bf16_state_dict(ref_wrap)
    model_state0 = _bf16_state_dict(wrap)
    srv_mu_all: list[torch.Tensor] = []
    ref_u_all: list[torch.Tensor] = []
    ref_g_all: list[torch.Tensor] = []
    srv_lp_all: list[torch.Tensor] = []
    srv_pos_diffs, srv_rot_diffs, srv_kls, srv_worst = [], [], [], []
    ph8_pos_diffs, ph8_rot_diffs, ph8_kls = [], [], []
    ph8_clip0_cnt = 0
    self_max_mu_diff = 0.0
    self_max_kl = 0.0
    self_max_cf = 0.0
    srv_clip0_cnt = 0
    max_protect0 = 0.0
    ref_mu_prot: list[torch.Tensor] = []
    with torch.no_grad():
        for i, s in enumerate(active):
            mu_r, u_r, g_r = _forward_branch_deploy_b1(ref_wrap, ref_state0, s, device)
            mu_m, _, _ = _forward_branch_deploy_b1(wrap, model_state0, s, device)
            if not (bool(torch.isfinite(mu_r).all().item()) and bool(torch.isfinite(mu_m).all().item())):
                raise RuntimeError(f"第 0 步前向含非有限值：idx={i} {s['source_id']}")
            m_vs_r = float((mu_m - mu_r).abs().max().item())
            self_max_mu_diff = max(self_max_mu_diff, m_vs_r)
            if m_vs_r > 1e-6:
                raise RuntimeError(f"第 0 步 model 与 ref_model 输出不一致：idx={i} diff={m_vs_r}")
            mu_srv = torch.from_numpy(s["mu_srv"]).to(device)
            dr = torch.from_numpy(s["delta_raw"]).to(device)
            lp_m = ar1_sequence_log_prob(dr.unsqueeze(0), mu_m.unsqueeze(0), sigma=args.sigma, beta=s["beta"])
            lp_ref = ar1_sequence_log_prob(dr.unsqueeze(0), mu_r.unsqueeze(0), sigma=args.sigma, beta=s["beta"])
            _, st_self = ppo_clip_surrogate(lp_m, lp_ref, torch.tensor([1.0], device=device), torch.tensor([1.0], device=device))
            self_max_kl = max(self_max_kl, float(st_self["approx_kl"]))
            self_max_cf = max(self_max_cf, float(st_self["clip_frac"]))
            lp_srv = ar1_sequence_log_prob(dr.unsqueeze(0), mu_srv.unsqueeze(0), sigma=args.sigma, beta=s["beta"])
            _, st_srv = ppo_clip_surrogate(lp_m, lp_srv, torch.tensor([1.0], device=device), torch.tensor([1.0], device=device))
            dp = float((mu_m[:, :3] - mu_srv[:, :3]).abs().max().item())
            drot = float((mu_m[:, 3:] - mu_srv[:, 3:]).abs().max().item())
            srv_pos_diffs.append(dp)
            srv_rot_diffs.append(drot)
            srv_kls.append(float(st_srv["approx_kl"]))
            if st_srv["clip_frac"] > 0.0:
                srv_clip0_cnt += 1
            hf_i = s.get("hist_feat")
            if hf_i is not None and hf_i.shape[-1] >= 34 and round(float(hf_i[0, 32]) * 16.0) >= 8:
                ph8_pos_diffs.append(dp)
                ph8_rot_diffs.append(drot)
                ph8_kls.append(float(st_srv["approx_kl"]))
                if st_srv["clip_frac"] > 0.0:
                    ph8_clip0_cnt += 1
            srv_worst.append((abs(float(st_srv["log_ratio_raw_max"])), float(st_srv["log_ratio_raw_max"]), dp, drot, i, s["source_id"], int(s["anchor"]), int(s["horizon"])))
            srv_mu_all.append(mu_srv.detach())
            ref_u_all.append(u_r.detach())
            ref_g_all.append(g_r.detach())
            srv_lp_all.append(lp_srv.detach())
        for sp in protect_pool:
            mu_p, _, _ = _forward_branch_deploy_b1(wrap, model_state0, sp, device)
            mu_o, _, _ = _forward_branch_deploy_b1(ref_wrap, ref_state0, sp, device)
            ref_mu_prot.append(mu_o.detach())
            max_protect0 = max(max_protect0, float(F.mse_loss(mu_p, mu_o, reduction="sum").item() / max(1, mu_p.shape[0])))

    srv_worst.sort(reverse=True)
    srv_audit = {
        "checked_branches": len(active),
        "max_pos_diff": round(max(srv_pos_diffs), 8),
        "max_rot_diff": round(max(srv_rot_diffs), 8),
        "mean_kl": round(float(np.mean(srv_kls)), 8),
        "max_kl": round(max(srv_kls), 8),
        "clip_gt02_count": srv_clip0_cnt,
        "lp_old_anchor": "saved_online_mu_srv_and_delta_raw",
        "forward_path": "fp32_master_diff_bf16_b1_no_autocast_deploy_exact",
        "worst5": [
            {"idx": r[4], "source_id": r[5], "anchor": r[6], "H": r[7], "log_ratio": round(r[1], 6), "pos_diff": round(r[2], 6), "rot_diff": round(r[3], 6)}
            for r in srv_worst[:5]
        ],
    }
    ph8_audit = {
        "checked_branches": len(ph8_pos_diffs),
        "max_pos_diff": round(max(ph8_pos_diffs), 8) if ph8_pos_diffs else None,
        "max_rot_diff": round(max(ph8_rot_diffs), 8) if ph8_rot_diffs else None,
        "mean_kl": round(float(np.mean(ph8_kls)), 8) if ph8_kls else None,
        "max_kl": round(max(ph8_kls), 8) if ph8_kls else None,
        "clip_gt02_count": ph8_clip0_cnt,
    }
    self_consistency_step0 = {
        "max_mu_diff": self_max_mu_diff,
        "max_kl": self_max_kl,
        "max_clip_frac": self_max_cf,
    }
    if srv_audit["max_pos_diff"] > 1e-6 or srv_audit["max_rot_diff"] > 1e-6 or srv_audit["max_kl"] > 1e-6 or srv_clip0_cnt != 0 or max_protect0 > 1e-6:
        raise RuntimeError(f"第 0 步部署一致性硬断言失败：srv_audit={srv_audit}, max_protect0={max_protect0}")
    long_ph_samples = [
        s for s in active
        if (s.get("hist_feat") is not None and s["hist_feat"].shape[-1] >= 34 and round(float(s["hist_feat"][0, 32]) * 16.0) >= 8)
    ]

    # 分组优化器（过滤冻结参数；1D/bias/norm/零投影免 weight_decay）
    decay, no_decay = [], []
    trainable_cnt = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        trainable_cnt += 1
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name or "hist_proj" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": args.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr)

    def _eval_fixed_pool(cur_model: E008EdgeFast) -> dict:
        was_train = cur_model.training
        cur_model.eval()
        ew = _DeployStepWrap(cur_model)
        est = _bf16_state_dict(ew)
        pos_d, neg_d = [], []
        pos_h1, pos_h6, neg_h1, neg_h6 = [], [], [], []
        kls_h1, kls_h6, kls_all = [], [], []
        lrs_raw = []
        prot_vals = []
        with torch.no_grad():
            for i, s in enumerate(active):
                mu_v, _, _ = _forward_branch_deploy_b1(ew, est, s, device)
                dr = torch.from_numpy(s["delta_raw"]).to(device)
                lp_new = ar1_sequence_log_prob(dr.unsqueeze(0), mu_v.unsqueeze(0), sigma=args.sigma, beta=s["beta"])
                dl = float((lp_new - srv_lp_all[i]).item())
                kl_a = float(ar1_analytic_kl(mu_v.unsqueeze(0), srv_mu_all[i].unsqueeze(0), sigma=args.sigma, beta=s["beta"]).item())
                lrs_raw.append(dl)
                kls_all.append(kl_a)
                if int(s["horizon"]) == 1:
                    kls_h1.append(kl_a)
                else:
                    kls_h6.append(kl_a)
                if s["adv"] > 0:
                    pos_d.append(dl)
                    (pos_h1 if int(s["horizon"]) == 1 else pos_h6).append(dl)
                else:
                    neg_d.append(dl)
                    (neg_h1 if int(s["horizon"]) == 1 else neg_h6).append(dl)
            for j, sp in enumerate(protect_pool):
                mu_p, _, _ = _forward_branch_deploy_b1(ew, est, sp, device)
                prot_vals.append(float(((mu_p - ref_mu_prot[j]) ** 2).sum(dim=-1).mean().item()))
        if was_train:
            cur_model.train()
            _freeze_bn_eval(cur_model)
        return {
            "kl_analytic_all": round(float(np.mean(kls_all)), 6),
            "kl_analytic_h1": round(float(np.mean(kls_h1)), 6) if kls_h1 else 0.0,
            "kl_analytic_h6": round(float(np.mean(kls_h6)), 6) if kls_h6 else 0.0,
            "kl_analytic_max": round(float(max(kls_all)), 6),
            "log_ratio_raw_min": round(float(min(lrs_raw)), 6),
            "log_ratio_raw_max": round(float(max(lrs_raw)), 6),
            "pos_lp_delta_mean": round(float(np.mean(pos_d)), 6),
            "pos_lp_delta_median": round(float(np.median(pos_d)), 6),
            "neg_lp_delta_mean": round(float(np.mean(neg_d)), 6),
            "neg_lp_delta_median": round(float(np.median(neg_d)), 6),
            "pos_lp_delta_h1_mean": round(float(np.mean(pos_h1)), 6) if pos_h1 else None,
            "pos_lp_delta_h6_mean": round(float(np.mean(pos_h6)), 6) if pos_h6 else None,
            "neg_lp_delta_h1_mean": round(float(np.mean(neg_h1)), 6) if neg_h1 else None,
            "neg_lp_delta_h6_mean": round(float(np.mean(neg_h6)), 6) if neg_h6 else None,
            "protect_loss_pool_mean": round(float(np.mean(prot_vals)), 8) if prot_vals else 0.0,
        }

    kl_lim_h1 = float(args.target_kl_h1 if args.target_kl_h1 is not None else args.target_kl_h)
    kl_lim_h6 = float(args.target_kl_h6 if args.target_kl_h6 is not None else args.target_kl_h)
    steps = 10 if args.mode == "preflight" else int(args.steps)
    eval_every = 1 if args.mode == "preflight" else max(1, int(args.eval_every))
    t0 = time.monotonic()
    last_stats = {}
    last_protect_loss = 0.0
    step2_train_protect_loss = None
    step2_probe_protect_loss = None
    step2_protect_grad_norm = None
    step2_loss_grad_norms = None
    hist_proj_grad_max = 0.0
    resume_loss_diff = None
    resume_param_diff = None
    early_stopped_kl = False
    rejected_step_info = None
    accepted_steps = 0
    if args.max_accepted_steps > 0 and args.mode == "train":
        steps = min(steps, int(args.max_accepted_steps))
    pool_eval = _eval_fixed_pool(model)
    best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_opt_state = copy.deepcopy(opt.state_dict())
    best_pool_eval = pool_eval
    for step in range(1, steps + 1):
        batch_idx = np.arange(len(active)) if args.full_batch else rng.integers(0, len(active), size=min(args.batch_size, len(active)))
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0
        kls, cfs = [], []
        b_inv = 1.0 / float(len(batch_idx))
        for bi in batch_idx:
            bi_i = int(bi)
            s = active[bi_i]
            state_bf16 = _bf16_state_dict(wrap)
            mu_new, u_new, g_new = _forward_branch_deploy_b1(wrap, state_bf16, s, device)
            u_ref = ref_u_all[bi_i]
            g_ref = ref_g_all[bi_i]
            dr = torch.from_numpy(s["delta_raw"]).to(device)
            lp_old = srv_lp_all[bi_i]
            lp_new = ar1_sequence_log_prob(dr.unsqueeze(0), mu_new.unsqueeze(0), sigma=args.sigma, beta=s["beta"])
            adv_t = torch.tensor([s["adv"]], device=device, dtype=torch.float32)
            l_ppo, st = ppo_clip_surrogate(lp_new, lp_old, adv_t, torch.tensor([1.0], device=device))
            l_ref = F.mse_loss(u_new, u_ref)
            l_grip = F.mse_loss(g_new, g_ref)
            loss_i = (l_ppo + args.ref_coef * l_ref + args.grip_coef * l_grip) * b_inv
            if not bool(torch.isfinite(loss_i).item()):
                raise RuntimeError(f"PPO 出现非有限损失：{loss_i} (idx={bi_i})")
            loss_i.backward()
            tot_loss_val += float(loss_i.detach().item())
            kls.append(float(st["approx_kl"]))
            cfs.append(float(st["clip_frac"]))

        l_prot_val = 0.0
        if args.protect_coef > 0.0 and protect_pool:
            p_idx = np.arange(len(protect_pool)) if args.full_batch else rng.integers(0, len(protect_pool), size=min(args.protect_batch_size, len(protect_pool)))
            p_inv = 1.0 / float(len(p_idx))
            for pi in p_idx:
                pi_i = int(pi)
                sp = protect_pool[pi_i]
                state_bf16 = _bf16_state_dict(wrap)
                mu_p, _, _ = _forward_branch_deploy_b1(wrap, state_bf16, sp, device)
                mu_o = ref_mu_prot[pi_i]
                lp_i = ((mu_p - mu_o) ** 2).sum(dim=-1).mean() * p_inv
                if not bool(torch.isfinite(lp_i).item()):
                    raise RuntimeError(f"L_protect 出现非有限损失：{lp_i}")
                (args.protect_coef * lp_i).backward()
                l_prot_val += float(lp_i.detach().item())
            tot_loss_val += args.protect_coef * l_prot_val

        if model.hist_proj is not None and model.hist_proj.weight.grad is not None:
            hist_proj_grad_max = max(hist_proj_grad_max, float(model.hist_proj.weight.grad.abs().max().item()))
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if not bool(torch.isfinite(gnorm).item()):
            raise RuntimeError(f"PPO 梯度非有限：{gnorm}")
        opt.step()
        last_protect_loss = l_prot_val

        # preflight：step=2 分开检验四项损失各自梯度范数，并做真实优化器+RNG 恢复续训 1 步校验
        if args.mode == "preflight" and step == 2:
            step2_train_protect_loss = last_protect_loss
            def _grad_norm_of(loss_t: torch.Tensor) -> float:
                opt.zero_grad(set_to_none=True)
                loss_t.backward()
                gs = [p.grad.detach().float().norm().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
                opt.zero_grad(set_to_none=True)
                return float(np.sqrt(sum(g * g for g in gs))) if gs else 0.0
            n_a = min(8, len(active))
            lp_l = torch.zeros((), device=device)
            st_p = _bf16_state_dict(wrap)
            for j in range(n_a):
                sj = active[j]
                mn, _, _ = _forward_branch_deploy_b1(wrap, st_p, sj, device)
                dv = torch.from_numpy(sj["delta_raw"]).to(device)
                ln = ar1_sequence_log_prob(dv.unsqueeze(0), mn.unsqueeze(0), sigma=args.sigma, beta=sj["beta"])
                lpj, _ = ppo_clip_surrogate(ln, srv_lp_all[j], torch.tensor([sj["adv"]], device=device, dtype=torch.float32), torch.tensor([1.0], device=device))
                lp_l = lp_l + lpj / float(n_a)
            gn_ppo = _grad_norm_of(lp_l)
            st_p = _bf16_state_dict(wrap)
            lr_l = sum(F.mse_loss(_forward_branch_deploy_b1(wrap, st_p, active[j], device)[1], ref_u_all[j]) for j in range(n_a)) / float(n_a)
            gn_ref = _grad_norm_of(lr_l)
            st_p = _bf16_state_dict(wrap)
            lg_l = sum(F.mse_loss(_forward_branch_deploy_b1(wrap, st_p, active[j], device)[2], ref_g_all[j]) for j in range(n_a)) / float(n_a)
            gn_grip = _grad_norm_of(lg_l)
            gn_prot = 0.0
            if args.protect_coef > 0.0 and protect_pool:
                n_chk = min(4, len(protect_pool))
                st_p = _bf16_state_dict(wrap)
                p_loss_chk = sum(((_forward_branch_deploy_b1(wrap, st_p, protect_pool[j], device)[0] - ref_mu_prot[j]) ** 2).sum(dim=-1).mean() for j in range(n_chk)) / float(n_chk)
                step2_probe_protect_loss = float(p_loss_chk.detach().item())
                gn_prot = _grad_norm_of(p_loss_chk)
                step2_protect_grad_norm = round(gn_prot, 6)
                if not (step2_probe_protect_loss > 0.0 and gn_prot > 0.0 and np.isfinite(gn_prot)):
                    raise RuntimeError(f"step=2 L_protect 校验失败：loss={step2_probe_protect_loss}, gnorm={gn_prot}")
            step2_loss_grad_norms = {"ppo": round(gn_ppo, 6), "ref": round(gn_ref, 6), "grip": round(gn_grip, 6), "protect": round(gn_prot, 6)}

            saved_m = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            saved_o = copy.deepcopy(opt.state_dict())
            saved_trng = torch.get_rng_state()
            saved_crng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            probe_s = active[0]

            def _one_step_clone(mod, optimizer):
                optimizer.zero_grad(set_to_none=True)
                w_loc = _DeployStepWrap(mod)
                st_loc = _bf16_state_dict(w_loc)
                mu_n, u_n, g_n = _forward_branch_deploy_b1(w_loc, st_loc, probe_s, device)
                dv = torch.from_numpy(probe_s["delta_raw"]).to(device)
                ln = ar1_sequence_log_prob(dv.unsqueeze(0), mu_n.unsqueeze(0), sigma=args.sigma, beta=probe_s["beta"])
                lp, _ = ppo_clip_surrogate(ln, srv_lp_all[0], torch.tensor([probe_s["adv"]], device=device, dtype=torch.float32), torch.tensor([1.0], device=device))
                tot = lp + args.ref_coef * F.mse_loss(u_n, ref_u_all[0]) + args.grip_coef * F.mse_loss(g_n, ref_g_all[0])
                tot.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                optimizer.step()
                return float(tot.detach().item())

            loss_cont = _one_step_clone(model, opt)
            after_cont = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            m2, _ = _build_model(args.ckpt, device)
            m2.load_state_dict({k: v.to(device) for k, v in saved_m.items()}, strict=True)
            _freeze_bn_eval(m2)
            if args.freeze_wrist_backbone:
                for n2, p2 in m2.named_parameters():
                    if n2.startswith("wrist_stem.") or n2.startswith("wrist_layers."):
                        p2.requires_grad = False
            d2, nd2 = [], []
            for n2, p2 in m2.named_parameters():
                if not p2.requires_grad:
                    continue
                (nd2 if (p2.ndim <= 1 or n2.endswith(".bias") or "norm" in n2 or "hist_proj" in n2) else d2).append(p2)
            g2 = ([{"params": d2, "weight_decay": args.weight_decay}] if d2 else []) + ([{"params": nd2, "weight_decay": 0.0}] if nd2 else [])
            opt2 = torch.optim.AdamW(g2, lr=args.lr)
            opt2.load_state_dict(copy.deepcopy(saved_o))
            torch.set_rng_state(saved_trng)
            if saved_crng is not None:
                torch.cuda.set_rng_state(saved_crng, device)
            loss_res = _one_step_clone(m2, opt2)
            resume_loss_diff = abs(loss_cont - loss_res)
            resume_param_diff = max(float((after_cont[k] - m2.state_dict()[k].detach().cpu()).abs().max().item()) for k in after_cont)
            if resume_loss_diff >= 1e-3 or resume_param_diff >= 1e-3:
                raise RuntimeError(f"断点续训 1 步一致性失败：loss_diff={resume_loss_diff}, param_diff={resume_param_diff}")
            model.load_state_dict({k: v.to(device) for k, v in saved_m.items()}, strict=True)
            _freeze_bn_eval(model)
            opt.load_state_dict(saved_o)
            torch.set_rng_state(saved_trng)
            if saved_crng is not None:
                torch.cuda.set_rng_state(saved_crng, device)
            del m2, opt2, after_cont

        if step % eval_every == 0 or step == steps:
            cur_eval = _eval_fixed_pool(model)
            if cur_eval["kl_analytic_h1"] > kl_lim_h1 or cur_eval["kl_analytic_h6"] > kl_lim_h6:
                rejected_step_info = {
                    "rejected_step": step,
                    "kl_analytic_h1": cur_eval["kl_analytic_h1"],
                    "kl_analytic_h6": cur_eval["kl_analytic_h6"],
                    "target_kl_h1": kl_lim_h1,
                    "target_kl_h6": kl_lim_h6,
                    "rollback_to_step": accepted_steps,
                }
                print(f"[PPO {step:04d}/{steps}] KL_BUDGET_HIT h1={cur_eval['kl_analytic_h1']:.5f}/{kl_lim_h1} h6={cur_eval['kl_analytic_h6']:.5f}/{kl_lim_h6} -> ROLLBACK to step {accepted_steps}", flush=True)
                model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()}, strict=True)
                _freeze_bn_eval(model)
                opt.load_state_dict(best_opt_state)
                pool_eval = best_pool_eval
                early_stopped_kl = True
                break
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_opt_state = copy.deepcopy(opt.state_dict())
            best_pool_eval = cur_eval
            pool_eval = cur_eval
            accepted_steps = step

        last_stats = {
            "step": step,
            "loss": round(float(tot_loss_val), 5),
            "l_protect": round(last_protect_loss, 6),
            "gnorm": round(float(gnorm.item()), 4),
            "approx_kl_batch": round(float(np.mean(kls)), 6),
            "clip_frac_batch": round(float(np.mean(cfs)), 4),
            "kl_analytic_h1": pool_eval["kl_analytic_h1"],
            "kl_analytic_h6": pool_eval["kl_analytic_h6"],
        }
        if step == 1 or step % args.log_every == 0 or step == steps:
            print(f"[PPO {step:04d}/{steps}] loss={last_stats['loss']:.5f} l_prot={last_stats['l_protect']:.6f} kl_h1={pool_eval['kl_analytic_h1']:.5f} kl_h6={pool_eval['kl_analytic_h6']:.5f} pos_d={pool_eval['pos_lp_delta_mean']:+.4f} neg_d={pool_eval['neg_lp_delta_mean']:+.4f} gnorm={last_stats['gnorm']:.3f}", flush=True)

    frozen_max_delta = 0.0
    for name, p in model.named_parameters():
        if name in frozen_init:
            d = float((p.detach().cpu() - frozen_init[name]).abs().max().item())
            frozen_max_delta = max(frozen_max_delta, d)
    if frozen_names and frozen_max_delta != 0.0:
        raise RuntimeError(f"冻结腕部骨干发生参数变化：frozen_max_param_delta={frozen_max_delta}")
    if model.use_hist_proj and not (hist_proj_grad_max > 0.0 and np.isfinite(hist_proj_grad_max)):
        raise RuntimeError(f"hist_proj 梯度异常：hist_proj_grad_max={hist_proj_grad_max}")

    pos_lp_mean = pool_eval["pos_lp_delta_mean"]
    neg_lp_mean = pool_eval["neg_lp_delta_mean"]
    edge = audit_edge_bytes(model, device=str(device))

    import subprocess
    fw_root = Path(__file__).resolve().parents[1]
    fw_sha = subprocess.check_output(["git", "-C", str(fw_root), "rev-parse", "--short", "HEAD"], text=True).strip()
    fw_src_sha = subprocess.check_output(["git", "-C", str(fw_root / "source"), "rev-parse", "--short", "HEAD"], text=True).strip()

    all_finite = all(
        (v is None or np.isfinite(float(v)))
        for v in (pos_lp_mean, neg_lp_mean, pool_eval["kl_analytic_h1"], pool_eval["kl_analytic_h6"], pool_eval["log_ratio_raw_min"], pool_eval["log_ratio_raw_max"])
    )
    direction_ok = bool(all_finite and pos_lp_mean > 0.0 and neg_lp_mean < 0.0)
    kl_ok = bool(pool_eval["kl_analytic_h1"] <= kl_lim_h1 and pool_eval["kl_analytic_h6"] <= kl_lim_h6)
    gate_passed = bool(direction_ok and kl_ok and accepted_steps > 0)

    summary = {
        "mode": args.mode,
        "fast_wam_sha": fw_sha,
        "fast_wam_source_sha": fw_src_sha,
        "runtime_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "base_ckpt": str(args.ckpt.resolve()),
        "freeze_wrist_backbone": bool(args.freeze_wrist_backbone),
        "frozen_tensor_count": len(frozen_names),
        "trainable_tensor_count": trainable_cnt,
        "frozen_max_param_delta": frozen_max_delta,
        "protect_coef": float(args.protect_coef),
        "protect_pool_size": len(protect_pool),
        "step0_self_consistency": self_consistency_step0,
        "step0_srv_vs_ref_audit": srv_audit,
        "ph8_12_srv_vs_ref_audit": ph8_audit,
        "step0_max_protect_loss": max_protect0,
        "step2_train_protect_loss": round(step2_train_protect_loss, 8) if step2_train_protect_loss is not None else None,
        "step2_probe_protect_loss": round(step2_probe_protect_loss, 8) if step2_probe_protect_loss is not None else None,
        "step2_protect_grad_norm": step2_protect_grad_norm,
        "step2_loss_grad_norms": step2_loss_grad_norms,
        "hist_proj_grad_max": round(hist_proj_grad_max, 6),
        "resume_max_abs_diff": resume_loss_diff,
        "resume_param_max_diff": resume_param_diff,
        "long_ph_checked": len(long_ph_samples),
        "total_branches": len(samples),
        "active_branches": len(active),
        "pos_branches": pos_cnt,
        "neg_branches": neg_cnt,
        "accepted_steps": accepted_steps,
        "early_stopped_kl": early_stopped_kl,
        "rejected_step_info": rejected_step_info,
        "target_kl_h": float(args.target_kl_h),
        "target_kl_h1": kl_lim_h1,
        "target_kl_h6": kl_lim_h6,
        "full_batch": bool(args.full_batch),
        "fixed_pool_eval": pool_eval,
        "pos_lp_delta_mean": pos_lp_mean,
        "pos_lp_delta_median": pool_eval["pos_lp_delta_median"],
        "neg_lp_delta_mean": neg_lp_mean,
        "neg_lp_delta_median": pool_eval["neg_lp_delta_median"],
        "direction_ok": direction_ok,
        "kl_ok": kl_ok,
        "gate_passed": gate_passed,
        "last_stats": last_stats,
        "edge_audit": edge,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "preflight":
        _atomic_json_save(summary, out_dir / "ppo_preflight.json")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if not gate_passed:
            raise RuntimeError(f"PPO preflight 门控未通过：pos_d={pos_lp_mean}, neg_d={neg_lp_mean}, kl_h1={pool_eval['kl_analytic_h1']}, kl_h6={pool_eval['kl_analytic_h6']}, accepted={accepted_steps}")
    else:
        if not gate_passed:
            _atomic_json_save(summary, out_dir / "ppo_train_failed.json")
            raise RuntimeError(f"PPO 正式训练未通过双侧方向/KL 门控，拒绝导出 fast_bf16.pt：pos_d={pos_lp_mean}, neg_d={neg_lp_mean}, kl_h1={pool_eval['kl_analytic_h1']}, kl_h6={pool_eval['kl_analytic_h6']}, accepted={accepted_steps}")
        payload = {
            "group": "E2",
            "head_type": model.head_type,
            "use_gain_head": bool(model.use_gain_head),
            "use_hist_proj": bool(model.use_hist_proj),
            "hist_dim": int(model.hist_dim),
            "bounded_grip": bool(src_ckpt.get("bounded_grip", True)),
            "source": copy.deepcopy(src_ckpt["source"]),
            "base_fast_checkpoint": str(args.ckpt.resolve()),
            "ppo_summary": summary,
            "model": {
                k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
                for k, v in model.state_dict().items()
            },
        }
        _atomic_torch_save(payload, out_dir / "fast_bf16.pt")
        # 按真实部署方式（纯 BF16 权重、B=1、无 autocast）重载导出权重复算方向与分 H 解析 KL
        rb_ck = torch.load(out_dir / "fast_bf16.pt", weights_only=True, map_location="cpu")
        rb_model = E008EdgeFast(
            "E2", pretrained=False,
            use_gain_head=bool(rb_ck.get("use_gain_head", True)),
            use_hist_proj=bool(rb_ck.get("use_hist_proj", False)),
            hist_dim=int(rb_ck.get("hist_dim", 34)),
            head_type=str(rb_ck.get("head_type", "flow")),
        ).to(device=device, dtype=torch.bfloat16).eval()
        rb_model.load_state_dict(rb_ck["model"], strict=True)
        rb_eval = _eval_fixed_pool(rb_model)
        rb_ok = bool(
            rb_eval["pos_lp_delta_mean"] > 0.0
            and rb_eval["neg_lp_delta_mean"] < 0.0
            and rb_eval["kl_analytic_h1"] <= kl_lim_h1
            and rb_eval["kl_analytic_h6"] <= kl_lim_h6
        )
        summary["bf16_export_readback_eval"] = rb_eval
        summary["bf16_export_readback_ok"] = rb_ok
        payload["ppo_summary"] = summary
        _atomic_torch_save(payload, out_dir / "fast_bf16.pt")
        _atomic_json_save(summary, out_dir / "ppo_train_summary.json")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if not rb_ok:
            raise RuntimeError(f"BF16 导出回读未通过方向/KL 断言：{rb_eval}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "train"), required=True)
    p.add_argument("--branches-summary", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sigma", type=float, nargs=6, default=[0.08, 0.08, 0.08, 0.005, 0.005, 0.005])
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--max-accepted-steps", type=int, default=0, help=">0 时在 train 模式下限制最多接受步数以做等步数冻结对照")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--full-batch", action="store_true", help="每步使用全部活跃分支与全部赢局保护样本做确定性梯度累积")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--target-kl-h", type=float, default=0.02, help="固定活跃池分 H 平均整窗 AR(1) 解析 KL 默认上限")
    p.add_argument("--target-kl-h1", type=float, default=None, help="可选覆盖 H=1 平均整窗解析 KL 上限")
    p.add_argument("--target-kl-h6", type=float, default=None, help="可选覆盖 H=6 平均整窗解析 KL 上限")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ref-coef", type=float, default=1.0)
    p.add_argument("--grip-coef", type=float, default=0.5)
    p.add_argument("--protect-coef", type=float, default=2.0)
    p.add_argument("--protect-batch-size", type=int, default=8)
    p.add_argument("--freeze-wrist-backbone", action="store_true", help="冻结 wrist_stem 与 wrist_layers 骨干")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run_ppo(args)


if __name__ == "__main__":
    main()
