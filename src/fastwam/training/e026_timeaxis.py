"""E026 time-axis conditioning training utilities.

Restores the E025 decoupled parent snapshot (step=1000) with strict config and
optimizer-state validation; keeps all FP32 masters, parent optimizer state and
RNG; adds independent time-axis parameter groups with empty optimizer state.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path

import torch

from ._legacy.train_e018_slow import slice_batch, slice_sampled

PARENT_GROUP_SPEC = (
    ("vdelta_decay", 300, 3e-5, 1e-2),
    ("vdelta_no_decay", 300, 3e-5, 0.0),
    ("act_decay", 307, 3e-6, 1e-2),
    ("act_no_decay", 517, 3e-6, 0.0),
    ("exo_decay", 43, 1e-4, 1e-2),
    ("exo_no_decay", 35, 1e-4, 0.0),
)

PARENT_EXPECTED_CFG = {
    "experiment": "E025",
    "roi_mode": "task_roi",
    "f1_status": "original_e022_epoch30_unretrained_verified",
    "prior_scale": 0.628,
    "prior_alphas": [0.4264, 0.2798, 0.1979, 0.1417],
    "roi_alpha": 4.0,
    "diff_weight": 0.5,
    "video_delta_lora_lr": 3e-5,
    "action_lr": 3e-6,
    "exo_lr": 1e-4,
    "warmup_steps": 50,
    "steps": 1500,
    "batch_size": 16,
    "micro_batch_size": 8,
    "sample_stride": 1,
    "val_per_episode": 2,
    "val_max_samples": 192,
    "seed": 0,
    "unified_manifest_sha256": "8b4fa1ce576a662d087cae151801a6b63ddd9fab257a2bd735ea0c29d1fca7fb",
    "base_checkpoint_sha256": "2d6a0e7e957744215f49578d12338144ba468271153c085810436a8c7883c8f8",
    "e8a0_checkpoint_sha256": "47b418e3de99dc3604e2da427461f909c7e6f1c15f1eed3ec5f28b0ca7c5edcc",
    "dataset_stats_sha256": "0b2624091bbe8ac3e35402f57781ff9b9d8fcb6db2f059b2333d66f311afb6e3",
    "new_f1_sha256": "887903be4a643863b7e64d14e13b41895e646fdbbfa60de7945654d7986089b3",
    "train_jsonl": None,
    "val_jsonl": None,
    "coldstart_dir": None,
    "coldstart_per_batch": 0,
    "eval_orig_probes_sha256": "c739d473b37b05c8e3e1e227fe0dd3657f9aed3d9edc9b0caae2e4dff49a168e",
    "git_commit": {
        "outer": "57e636e7175e933936ce73f7f95bf034f1f05bca",
        "outer_dirty": False,
        "source": "9a74ad6cdef7f07b680b80cff56b6f6557f2b205",
        "source_dirty": False,
    },
    "dual_pool": True,
    "official_include_opening_0to3": True,
    "official_opening_root": None,
    "official_per_batch": 8,
    "e023_per_batch": 8,
    "e023_split": "unified_all",
    "self_action_mode": "none",
    "mask_e023_action_loss": True,
    "motion_head_enabled": False,
    "motion_gt_pt": None,
    "motion_max_objects": 4,
    "motion_loss_weight": 0.05,
    "motion_huber_delta": 4.0,
    "detach_motion_head": False,
    "motion_eval_pt": None,
}

PARENT_PATH_FIELDS = {
    "new_f1_checkpoint": "/new_f1.pt",
    "base_checkpoint": "/step_034720.pt",
    "e8a0_checkpoint": "/step_008000.pt",
    "dataset_stats": "/dynamic_ft3000/dataset_stats.json",
    "unified_manifest": "/e025_unified_manifest.jsonl",
    "eval_orig_probes": "/eval_orig_probes.pt",
    "official_root": "/E006-asymmetric-dual-loop/data/fastwam_gripperfixed",
    "official_latents_root": "/E006-asymmetric-dual-loop/E6.0/latents",
    "official_flow14_root": "/official_dynamic_1800/flow_14_e022_f1",
}
PARENT_PATH_ALIAS_SUFFIXES = {
    "e8a0_checkpoint": ("/s_base_off_8k/step_008000.pt", "/s_base_off_8k_ictgpu/step_008000.pt"),
    "new_f1_checkpoint": ("/new_f1.pt",),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


E025_MANIFEST_CANONICAL_SHA256 = "5457feb08941f1e4215a4c5d940b038e5ddc938f8422fc9c414c3a87c758fbcc"
HOST_ROOTS = ("/home/wumeng/zph/", "/home/zhaopuhan/")


def canonical_manifest_sha256(path: Path) -> tuple[str, int]:
    """Hash the E025 unified manifest with host-specific path roots normalized."""
    h = hashlib.sha256()
    n = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)

            def _norm(v):
                if isinstance(v, str):
                    out = v
                    for root in HOST_ROOTS:
                        out = out.replace(root, "/HOSTROOT/")
                    return out
                if isinstance(v, list):
                    return [_norm(x) for x in v]
                if isinstance(v, dict):
                    return {k: _norm(x) for k, x in v.items()}
                return v

            s = json.dumps(_norm(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            h.update((s + "\n").encode("utf-8"))
            n += 1
    return h.hexdigest(), n


def validate_parent_cfg(parent_cfg: dict, *, local_paths: dict[str, Path]) -> None:
    expected_keys = set(PARENT_EXPECTED_CFG) | set(PARENT_PATH_FIELDS)
    if set(parent_cfg) != expected_keys:
        raise ValueError(
            f"parent resume_cfg keys mismatch: extra={sorted(set(parent_cfg)-expected_keys)}, "
            f"missing={sorted(expected_keys-set(parent_cfg))}"
        )
    for k, exp in PARENT_EXPECTED_CFG.items():
        if parent_cfg.get(k) != exp:
            raise ValueError(f"parent resume_cfg[{k}]={parent_cfg.get(k)!r} != expected {exp!r}")
    for k, suffix in PARENT_PATH_FIELDS.items():
        got = str(parent_cfg.get(k))
        al = PARENT_PATH_ALIAS_SUFFIXES.get(k, (suffix,))
        if not any(got.endswith(s) for s in al):
            raise ValueError(f"parent resume_cfg[{k}]={got!r} missing expected suffix {al}")
    required_sha = {
        "new_f1_checkpoint": parent_cfg["new_f1_sha256"],
        "base_checkpoint": parent_cfg["base_checkpoint_sha256"],
        "e8a0_checkpoint": parent_cfg["e8a0_checkpoint_sha256"],
        "dataset_stats": parent_cfg["dataset_stats_sha256"],
        "unified_manifest": parent_cfg["unified_manifest_sha256"],
        "eval_orig_probes": parent_cfg["eval_orig_probes_sha256"],
    }
    for key, exp_sha in required_sha.items():
        path = Path(local_paths[key]).resolve(strict=True)
        if key == "unified_manifest":
            got_sha = sha256_file(path)
            canon_sha, canon_n = canonical_manifest_sha256(path)
            if got_sha != exp_sha and (canon_sha != E025_MANIFEST_CANONICAL_SHA256 or canon_n != 1785):
                raise ValueError(
                    f"local manifest sha256={got_sha} != parent recorded {exp_sha} and canonical {canon_sha} "
                    f"(n={canon_n}) mismatches verified E025 manifest"
                )
        else:
            got_sha = sha256_file(path)
            if got_sha != exp_sha:
                raise ValueError(f"local {key} sha256={got_sha} != parent recorded {exp_sha}: {path}")
    for key in ("official_root", "official_latents_root", "official_flow14_root"):
        Path(local_paths[key]).resolve(strict=True)
    # technical check: manifest/path fields must exist and be distinct
    if local_paths["unified_manifest"].resolve() == local_paths["base_checkpoint"].resolve():
        raise ValueError("unified_manifest and base_checkpoint unexpectedly identical")


def _no_wd_parent(k: str, p: torch.nn.Parameter) -> bool:
    return (
        (p.ndim < 2)
        or k.endswith(".modulation")
        or ("norm" in k)
        or k.endswith(("_spatial_pos", "_temporal_pos", "_horizon_pos", ".output.weight", ".delta_up.weight"))
        or k.endswith("motion_head.net.2.weight")
    )


def build_e026_optimizer(
    model,
    *,
    video_delta_lora_lr: float = 3e-5,
    action_lr: float = 3e-6,
    exo_lr: float = 1e-4,
    timeaxis_lr: float = 1e-4,
    weight_decay: float = 1e-2,
):
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise RuntimeError("no trainable parameters found")
    master = {k: p.detach().float().clone().requires_grad_(True) for k, p in trainable.items()}
    new_names = set(model.timeaxis_param_names)
    groups: dict[str, list[torch.Tensor]] = {
        "vdelta_decay": [], "vdelta_no_decay": [],
        "act_decay": [], "act_no_decay": [],
        "exo_decay": [], "exo_no_decay": [],
        "action_cond_decay": [],
        "seq_enc_decay": [], "seq_enc_no_decay": [],
        "seq_attn_decay": [], "seq_attn_no_decay": [],
    }
    for k, p in trainable.items():
        m = master[k]
        if k in new_names:
            if k.startswith("action_cond_proj."):
                if p.ndim < 2:
                    raise RuntimeError(f"unexpected low-dim action_cond_proj param: {k}")
                groups["action_cond_decay"].append(m)
            elif k.startswith(("video_seq_encoder.", "video_seq_pos")):
                no_wd = (p.ndim < 2) or ("norm" in k) or k.endswith("res_gate")
                groups["seq_enc_no_decay" if no_wd else "seq_enc_decay"].append(m)
            elif k.startswith("timeaxis_attns."):
                no_wd = (p.ndim < 2) or ("norm" in k) or k.endswith("res_gate")
                groups["seq_attn_no_decay" if no_wd else "seq_attn_decay"].append(m)
            else:
                raise RuntimeError(f"unclassified time-axis param: {k}")
            continue
        is_exo = (k in model.exo_param_names) or (k in getattr(model, "motion_head_param_names", ()))
        is_vdelta = k in model.delta_lora_param_names
        no_wd = _no_wd_parent(k, p)
        if is_exo:
            groups["exo_no_decay" if no_wd else "exo_decay"].append(m)
        elif is_vdelta:
            groups["vdelta_no_decay" if no_wd else "vdelta_decay"].append(m)
        elif k.startswith("base.action_expert."):
            groups["act_no_decay" if no_wd else "act_decay"].append(m)
        else:
            raise RuntimeError(f"unclassified parent trainable param: {k}")

    spec = (
        ("vdelta_decay", video_delta_lora_lr, weight_decay),
        ("vdelta_no_decay", video_delta_lora_lr, 0.0),
        ("act_decay", action_lr, weight_decay),
        ("act_no_decay", action_lr, 0.0),
        ("exo_decay", exo_lr, weight_decay),
        ("exo_no_decay", exo_lr, 0.0),
        ("action_cond_decay", timeaxis_lr, weight_decay),
        ("seq_enc_decay", timeaxis_lr, weight_decay),
        ("seq_enc_no_decay", timeaxis_lr, 0.0),
        ("seq_attn_decay", timeaxis_lr, weight_decay),
        ("seq_attn_no_decay", timeaxis_lr, 0.0),
    )
    param_groups = []
    for name, lr, wd in spec:
        if groups[name]:
            param_groups.append({"name": name, "params": groups[name], "lr": lr, "base_lr": lr, "weight_decay": wd})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    parent_counts = tuple(len(groups[n]) for n, _, _, _ in PARENT_GROUP_SPEC)
    expected_counts = tuple(c for _, c, _, _ in PARENT_GROUP_SPEC)
    if parent_counts != expected_counts:
        raise RuntimeError(f"parent param group counts {parent_counts} != expected {expected_counts}")
    if len(trainable) != 1502 + 134:
        raise RuntimeError(f"expected 1636 trainable params, got {len(trainable)}")
    return trainable, master, optimizer


def _parent_master_keys_exact(trainable: dict[str, torch.nn.Parameter], model) -> list[str]:
    new_names = set(model.timeaxis_param_names)
    keys = [k for k in trainable if k not in new_names]
    if len(keys) != 1502:
        raise RuntimeError(f"parent trainable subset count {len(keys)} != 1502")
    return keys


def restore_parent_snapshot(
    path: Path,
    model,
    trainable: dict[str, torch.nn.Parameter],
    master: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    local_paths: dict[str, Path],
    expected_parent_sha256: str | None = None,
) -> dict:
    path = Path(path).resolve(strict=True)
    if expected_parent_sha256 is not None:
        got = sha256_file(path)
        if got != expected_parent_sha256:
            raise ValueError(f"parent snapshot sha256={got} != expected {expected_parent_sha256}")
    rs = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    required_top = {
        "step", "epoch", "cursor", "off_epoch", "off_cursor", "resume_cfg",
        "cpu_rng_state", "cuda_rng_state", "master", "optimizer", "meta",
    }
    if not required_top.issubset(set(rs)):
        raise ValueError(f"parent snapshot missing keys: {sorted(required_top-set(rs))}")
    parent_cfg = rs["resume_cfg"]
    validate_parent_cfg(parent_cfg, local_paths=local_paths)
    if int(rs["step"]) != 1000 or int(rs["epoch"]) != 0 or int(rs["cursor"]) != 8000 or int(rs["off_epoch"]) != 0 or int(rs["off_cursor"]) != 8000:
        raise ValueError(
            f"parent cursor/step mismatch: step={rs['step']} epoch={rs['epoch']} cursor={rs['cursor']} "
            f"off_epoch={rs['off_epoch']} off_cursor={rs['off_cursor']}"
        )
    meta = rs.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("parent snapshot meta missing")
    for k in ("step", "train_cfg", "git_commit", "zero_baseline", "history", "val_by_step", "clipped_cnt", "zero_streaks", "last_open_ok", "consecutive_open_fail"):
        if k not in meta:
            raise ValueError(f"parent meta missing {k}")
    if int(meta["step"]) != 1000 or meta["train_cfg"] != parent_cfg or meta["git_commit"] != parent_cfg["git_commit"]:
        raise ValueError("parent meta step/train_cfg/git_commit mismatch")
    if meta.get("last_open_ok") is not True or int(meta.get("consecutive_open_fail", 0)) != 0:
        raise ValueError("parent snapshot is not opening-handoff eligible")

    parent_keys = _parent_master_keys_exact(trainable, model)
    snap_master = rs["master"]
    if len(snap_master) != 1502 or set(snap_master.keys()) != set(parent_keys):
        raise ValueError(
            f"parent master keys mismatch: snapshot={len(snap_master)}, model={len(parent_keys)}, "
            f"extra={len(set(snap_master)-set(parent_keys))}, missing={len(set(parent_keys)-set(snap_master))}"
        )
    for k in parent_keys:
        src = snap_master[k]
        if tuple(src.shape) != tuple(trainable[k].shape):
            raise ValueError(f"parent parameter shape mismatch {k}: {tuple(src.shape)} != {tuple(trainable[k].shape)}")
        if not torch.isfinite(src).all().item():
            raise ValueError(f"parent master non-finite: {k}")

    opt_sd = rs["optimizer"]
    pgs = opt_sd.get("param_groups", [])
    if len(pgs) != 6:
        raise ValueError(f"parent optimizer group count {len(pgs)} != 6")
    for i, (name, count, lr, wd) in enumerate(PARENT_GROUP_SPEC):
        pg = pgs[i]
        if str(pg.get("name")) != name or len(pg["params"]) != count:
            raise ValueError(f"parent optimizer group {i} {pg.get('name')} count={len(pg['params'])} != {name}/{count}")
        if abs(float(pg["lr"]) - lr) > 1e-12 or abs(float(pg["base_lr"]) - lr) > 1e-12 or abs(float(pg["weight_decay"]) - wd) > 1e-12:
            raise ValueError(f"parent optimizer group {i} lr/base_lr/wd mismatch")
        if tuple(pg.get("betas", ())) != (0.9, 0.95):
            raise ValueError(f"parent optimizer group {i} betas mismatch: {pg.get('betas')}")
    state = opt_sd.get("state", {})
    if set(int(x) for x in state) != set(range(1502)):
        raise ValueError("parent optimizer state indices are not 0..1501")

    # Build E026 optimizer state dict; first six groups keep exact parent indices 0..1501.
    trainable_to_master = master
    ptr_to_key = {v.data_ptr(): k for k, v in trainable_to_master.items()}
    flat_parent_keys: list[str] = []
    for g in optimizer.param_groups[:6]:
        for t in g["params"]:
            flat_parent_keys.append(ptr_to_key[t.data_ptr()])
    if len(flat_parent_keys) != 1502:
        raise ValueError(f"E026 first six optimizer groups hold {len(flat_parent_keys)} != 1502 params")
    for idx, k in enumerate(flat_parent_keys):
        st = state[idx]
        if "exp_avg" not in st or "exp_avg_sq" not in st:
            raise ValueError(f"parent optimizer state missing exp_avg/exp_avg_sq at {idx}")
        if tuple(st["exp_avg"].shape) != tuple(trainable_to_master[k].shape) or st["exp_avg"].dtype != torch.float32:
            raise ValueError(f"parent optimizer state shape/dtype mismatch at {idx} ({k})")
        if not torch.isfinite(st["exp_avg"]).all().item() or not torch.isfinite(st["exp_avg_sq"]).all().item():
            raise ValueError(f"parent optimizer state non-finite at {idx} ({k})")

    new_sd = optimizer.state_dict()
    for i in range(6):
        our_pg = new_sd["param_groups"][i]
        ppg = pgs[i]
        if our_pg["params"] != list(ppg["params"]):
            raise ValueError(f"E026 optimizer group {i} param indices differ from parent")
        for k, v in ppg.items():
            if k != "params" and our_pg.get(k) != v:
                raise ValueError(f"E026 optimizer group {i} metadata {k}={our_pg.get(k)!r} != parent {v!r}")
    new_sd["state"] = {int(k): v for k, v in state.items()}
    optimizer.load_state_dict(new_sd)

    with torch.no_grad():
        for k in parent_keys:
            master[k].copy_(snap_master[k].to(device=master[k].device, dtype=torch.float32))
            trainable[k].copy_(master[k].to(dtype=trainable[k].dtype))
    # keep a small validation fingerprint before releasing mmap snapshot
    fingerprint = sum(
        float(snap_master[k].float().abs().mean().item()) for k in parent_keys[:8]
    )
    info = {
        "parent_snapshot": str(path),
        "parent_snapshot_sha256": sha256_file(path),
        "parent_step": int(rs["step"]),
        "parent_cursor": int(rs["cursor"]),
        "parent_off_cursor": int(rs["off_cursor"]),
        "parent_master_keys": len(parent_keys),
        "parent_optimizer_groups": len(pgs),
        "parent_optimizer_state_entries": len(state),
        "parent_fingerprint": fingerprint,
        "parent_cfg": parent_cfg,
        "manifest_provenance": {
            "parent_recorded_sha256": parent_cfg["unified_manifest_sha256"],
            "local_sha256": sha256_file(local_paths["unified_manifest"]),
            "canonical_sha256": canonical_manifest_sha256(local_paths["unified_manifest"])[0],
            "canonical_lines": canonical_manifest_sha256(local_paths["unified_manifest"])[1],
            "host_path_normalized": sha256_file(local_paths["unified_manifest"]) != parent_cfg["unified_manifest_sha256"],
        },
        "parent_meta_summary": {
            "step": meta["step"],
            "last_open_ok": meta["last_open_ok"],
            "consecutive_open_fail": meta["consecutive_open_fail"],
            "clipped_cnt": meta["clipped_cnt"],
            "history_len": len(meta["history"]),
        },
    }
    cpu_rng = rs["cpu_rng_state"].clone()
    cuda_rng = rs["cuda_rng_state"].clone() if "cuda_rng_state" in rs else None
    del rs, snap_master, state, opt_sd, new_sd
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(cuda_rng.cpu().to(torch.uint8))
    return info


def save_e026_resume_state(
    master: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    step: int,
    *,
    e23_epoch: int,
    e23_cursor: int,
    off_epoch: int,
    off_cursor: int,
    resume_cfg: dict,
    path: Path,
    meta: dict | None = None,
) -> None:
    tmp = Path(path).with_suffix(".pt.tmp")
    payload = {
        "step": int(step),
        "epoch": int(e23_epoch),
        "cursor": int(e23_cursor),
        "off_epoch": int(off_epoch),
        "off_cursor": int(off_cursor),
        "resume_cfg": resume_cfg,
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "master": {k: v.detach().cpu() for k, v in master.items()},
        "optimizer": optimizer.state_dict(),
    }
    if meta is not None:
        payload["meta"] = meta
    torch.save(payload, tmp)
    tmp.replace(path)
    if meta is not None:
        meta_path = Path(path).with_suffix(".meta.json")
        meta_tmp = Path(path).with_suffix(".meta.json.tmp")
        import json
        meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        meta_tmp.replace(meta_path)


def restore_e026_resume_state(
    path: Path,
    trainable: dict[str, torch.nn.Parameter],
    master: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    expected_cfg: dict,
    require_meta: bool = False,
) -> tuple[int, int, int, int, int, dict | None]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"resume checkpoint missing: {path}")
    rs = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if rs.get("resume_cfg") != expected_cfg:
        raise RuntimeError("resume_cfg differs from expected E026 config")
    meta = rs.get("meta")
    if require_meta and not isinstance(meta, dict):
        raise RuntimeError(f"resume checkpoint missing embedded meta: {path}")
    if set(rs["master"].keys()) != set(master.keys()):
        raise RuntimeError("resume master key set mismatch")
    if len(rs["master"]) != 1636:
        raise RuntimeError(f"resume master count {len(rs['master'])} != 1636")
    with torch.no_grad():
        for k, p in trainable.items():
            src = rs["master"][k]
            if tuple(src.shape) != tuple(master[k].shape):
                raise RuntimeError(f"resume shape mismatch {k}")
            master[k].copy_(src.to(device=master[k].device, dtype=torch.float32))
            p.copy_(master[k].to(dtype=p.dtype))
    opt_sd = rs["optimizer"]
    if len(opt_sd.get("param_groups", [])) != 11:
        raise RuntimeError(f"resume optimizer group count {len(opt_sd.get('param_groups', []))} != 11")
    # Free live optimizer tensors before loading the checkpoint copy; otherwise
    # load_state_dict keeps both sets on GPU and doubles optimizer memory.
    # torch.save/state_dict leaves the old state behind a reference cycle, so
    # clear() alone keeps GPU storage alive until an explicit GC pass.
    optimizer.state.clear()
    gc.collect()
    optimizer.load_state_dict(opt_sd)
    torch.set_rng_state(rs["cpu_rng_state"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(rs["cuda_rng_state"].cpu().to(torch.uint8))
    vals = (int(rs["step"]), int(rs["epoch"]), int(rs["cursor"]), int(rs["off_epoch"]), int(rs["off_cursor"]), meta)
    del rs
    return vals


def check_e026_gradients(
    model,
    trainable: dict[str, torch.nn.Parameter],
    zero_streaks: dict[str, int],
    *,
    opt_step: int,
    max_zero_streak: int = 50,
) -> dict:
    n_v_out_nz = n_v_qkv_nz = n_dup_nz = n_ddown_nz = 0
    n_res_gate_nz = 0
    enc_sq = exo_sq = ac_sq = seq_sq = attn_sq = 0.0
    new_names = set(model.timeaxis_param_names)
    for k, p in trainable.items():
        if p.grad is None:
            raise RuntimeError(f"opt_step={opt_step} missing grad: {k}")
        g = p.grad.detach().float()
        if not torch.isfinite(g).all().item():
            raise RuntimeError(f"opt_step={opt_step} non-finite grad: {k}")
        gn = float(g.norm().item())
        if k.startswith("exo_encoder."):
            exo_sq += gn * gn
        elif k.startswith("video_adapters."):
            if k.endswith(".output.weight"):
                n_v_out_nz += int(gn > 0.0)
            else:
                n_v_qkv_nz += int(gn > 0.0)
        elif k in model.delta_lora_param_names:
            if ".delta_up." in k:
                n_dup_nz += int(gn > 0.0)
            else:
                n_ddown_nz += int(gn > 0.0)
        elif k in new_names:
            if k.startswith("action_cond_proj."):
                ac_sq += gn * gn
            elif k.startswith(("video_seq_encoder.", "video_seq_pos")):
                seq_sq += gn * gn
            elif k.startswith("timeaxis_attns."):
                attn_sq += gn * gn
                if k.endswith(".res_gate"):
                    n_res_gate_nz += int(gn > 0.0)
        if opt_step >= 1:
            if gn == 0.0:
                zero_streaks[k] = zero_streaks.get(k, 0) + 1
            else:
                zero_streaks[k] = 0
        elif gn > 0.0:
            zero_streaks[k] = 0
        if zero_streaks.get(k, 0) >= max_zero_streak:
            raise RuntimeError(f"E026 zero-grad fuse {zero_streaks[k]} steps on {k}")

    if opt_step == 0:
        if n_v_out_nz != len(model.video_adapters) or n_dup_nz != 300:
            raise RuntimeError(f"opt_step=0 parent zero-init grads not all nonzero: v_out={n_v_out_nz}, delta_up={n_dup_nz}")
        if n_res_gate_nz != len(model.timeaxis_attns):
            raise RuntimeError(f"opt_step=0 timeaxis res_gate grads nonzero {n_res_gate_nz} != {len(model.timeaxis_attns)}")
        if ac_sq <= 0.0 or exo_sq <= 0.0:
            raise RuntimeError(f"opt_step=0 action_cond/exo grads must be nonzero: ac={ac_sq}, exo={exo_sq}")
    return {
        "v_out_nz": n_v_out_nz,
        "v_qkv_nz": n_v_qkv_nz,
        "delta_up_nz": n_dup_nz,
        "delta_down_nz": n_ddown_nz,
        "exo_enc_grad_norm": math.sqrt(exo_sq),
        "action_cond_grad_norm": math.sqrt(ac_sq),
        "res_gate_nz": n_res_gate_nz,
        "seq_grad_norm": math.sqrt(seq_sq),
        "attn_grad_norm": math.sqrt(attn_sq),
        "max_zero_streak": max(zero_streaks.values(), default=0),
    }


def step_effective_batch_e026(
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
        raise RuntimeError(f"batch size {bs} not divisible by micro_batch_size={micro_batch_size}")
    n_micro = bs // micro_batch_size
    if sampled is None:
        sampled = model.sample_batch_noise_and_times(
            bs, tuple(batch["future"].shape[1:]), tuple(batch["action"].shape[1:]), endpoint_only=False
        )
    for p in trainable.values():
        p.grad = None
    optimizer.zero_grad(set_to_none=True)
    batch_act_denom = float(batch["action_loss_mask"].sum().item()) if "action_loss_mask" in batch else None
    if batch_act_denom is not None and batch_act_denom <= 0.0:
        raise RuntimeError("empty action_loss_mask batch")

    acc: dict[str, float] = {"loss": 0.0, "action_loss": 0.0}
    n_metrics = 0
    for m_idx in range(n_micro):
        s, e = m_idx * micro_batch_size, (m_idx + 1) * micro_batch_size
        mb = slice_batch(batch, s, e)
        ms = slice_sampled(sampled, s, e)
        loss, parts = model(mb, sampled=ms, action_norm_denom=batch_act_denom)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"micro batch {m_idx} non-finite loss: {loss.item()}")
        exact = ("video_loss_tensor" in parts) and ("action_term_exact" in parts) and batch_act_denom is not None
        if exact:
            v_part = parts["video_loss_tensor"] / float(n_micro)
            a_part = parts["action_term_exact"]
            bw_loss = v_part + a_part
            bw_loss.backward()
            acc["loss"] += float(bw_loss.detach().item())
            acc["action_loss"] += float(a_part.detach().item())
        else:
            (loss / float(n_micro)).backward()
            acc["loss"] += float(loss.detach().item()) / n_micro
        for k, v in parts.items():
            if k == "_terms" or k in ("video_loss_tensor", "non_motion_loss_tensor", "action_term_exact"):
                continue
            if torch.is_tensor(v) and v.numel() == 1:
                acc.setdefault(k, 0.0)
                acc[k] += float(v.detach().item()) / n_micro
                n_metrics += 1
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                acc.setdefault(k, 0.0)
                acc[k] += float(v) / n_micro
                n_metrics += 1
        del loss, parts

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

    ad_stats = check_e026_gradients(model, trainable, zero_streaks, opt_step=opt_step)
    new_names = set(model.timeaxis_param_names)
    sq = {"vdelta": 0.0, "action": 0.0, "exo": 0.0, "timeaxis": 0.0}
    for k, p in trainable.items():
        g = p.grad.detach().float()
        master[k].grad = g
        gn2 = float(g.square().sum().item())
        if k in new_names:
            sq["timeaxis"] += gn2
        elif k in model.exo_param_names or k in getattr(model, "motion_head_param_names", ()):
            sq["exo"] += gn2
        elif k.startswith("base.action_expert."):
            sq["action"] += gn2
        else:
            sq["vdelta"] += gn2
        p.grad = None
    total_norm = float(torch.nn.utils.clip_grad_norm_(list(master.values()), grad_clip).item())
    if not math.isfinite(total_norm):
        raise RuntimeError(f"opt_step={opt_step} non-finite grad norm: {total_norm}")
    for pg in optimizer.param_groups:
        pg["lr"] = float(pg["base_lr"]) * float(lr_mult)
    optimizer.step()
    with torch.no_grad():
        for k, p in trainable.items():
            if not torch.isfinite(master[k]).all().item():
                raise RuntimeError(f"opt_step={opt_step} non-finite master after step: {k}")
            p.copy_(master[k].to(dtype=p.dtype))
    acc["video_delta_grad_norm"] = math.sqrt(sq["vdelta"])
    acc["action_grad_norm"] = math.sqrt(sq["action"])
    acc["exo_grad_norm"] = math.sqrt(sq["exo"])
    acc["timeaxis_grad_norm"] = math.sqrt(sq["timeaxis"])
    acc["total_grad_norm"] = total_norm
    acc["clipped"] = 1.0 if total_norm > grad_clip else 0.0
    acc["lr_mult"] = float(lr_mult)
    acc.update(ad_stats)
    return acc


def save_e026_checkpoint(
    path: Path,
    model,
    master: dict[str, torch.Tensor] | None,
    *,
    step: int,
    config: dict,
    metrics: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "model": model.export_e026_state_dict(master_params=master),
        "config": config,
        "metrics": metrics,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
