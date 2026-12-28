"""Fixed capture time-axis proprioceptive condition utilities (E026).

Pure NumPy reference implementation shared by data preparation, serving, model
inputs and CPU evidence. No learned forward dynamics and no future observations.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

D_LEVELS = (0, 2, 4, 6)
MAX_D = 6
ACTION_HORIZON = 16
OBSERVATION_TIMING = {"official": "post_action", "self": "pre_action"}
COND_DIM = 9
ACTION_COND_DIM = 10  # [r/6, zero9 or z_*]
TRANSLATION_SCALE_M = 0.01
ROTATION_SCALE_RAD = 0.10
GRIPPER_STEP = 0.25
GRIPPER_OPEN_M = 0.02
REL_POS_SCALE_M = 0.06
REL_ROT_SCALE_RAD = 0.6
REL_GRIPPER_SCALE_M = 0.04
D_TABLE_SEED = 20261229


# ---------------------------------------------------------------------------
# Quaternion helpers (w, x, y, z)
# ---------------------------------------------------------------------------

def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    v = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = v / angle
    s = math.sin(0.5 * angle)
    return np.array([math.cos(0.5 * angle), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_to_rotvec_short(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(np.asarray(q, dtype=np.float64))
    if q[0] < 0.0:
        q = -q
    v = q[1:]
    vn = float(np.linalg.norm(v))
    if vn < 1e-9:
        return 2.0 * v
    angle = 2.0 * math.atan2(vn, q[0])
    return v * (angle / vn)


def axis_angle_to_quat(axis_angle: np.ndarray) -> np.ndarray:
    return rotvec_to_quat(axis_angle)


# ---------------------------------------------------------------------------
# Gripper target and bounds
# ---------------------------------------------------------------------------

def raw_gripper_code_to_env(code: np.ndarray) -> np.ndarray:
    """Dataset gripper code (0=close,1=open) -> environment command (+1 close,-1 open)."""
    arr = np.asarray(code, dtype=np.float64)
    if not np.all((arr == 0.0) | (arr == 1.0) | (np.abs(arr) < 1e-9) | (np.abs(arr - 1.0) < 1e-9)):
        # Allow arbitrary [0,1] codes with the documented 0.5 boundary.
        if np.any(arr < -1e-6) or np.any(arr > 1.0 + 1e-6):
            raise ValueError("raw gripper code outside [0,1]")
    return np.where(arr <= 0.5, 1.0, -1.0)


def raw_action_to_env_commands(raw: np.ndarray) -> np.ndarray:
    """Convert raw LIBERO action (T,7) to environment commands (T,7).

    First six axes are dimensionless OSC increments in [-1,1]; the last axis is
    converted from dataset code (0 close / 1 open) to env command (+1/-1).
    """
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 7:
        raise ValueError(f"raw action shape {arr.shape} != (T,7)")
    if not np.isfinite(arr).all():
        raise ValueError("raw action contains non-finite values")
    out = np.empty_like(arr)
    out[:, :6] = np.clip(arr[:, :6], -1.0, 1.0)
    out[:, 6] = raw_gripper_code_to_env(arr[:, 6])
    return out


def validate_env_commands(
    env: np.ndarray,
    *,
    allow_any_len: bool = True,
    allow_zero_gripper: bool = False,
) -> np.ndarray:
    arr = np.asarray(env, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 7:
        raise ValueError(f"env commands shape {arr.shape} != (T,7)")
    if not allow_any_len and arr.shape[0] == 0:
        raise ValueError("empty env commands")
    if not np.isfinite(arr).all():
        raise ValueError("env commands contain non-finite values")
    if np.any(arr[:, :6] < -1.0 - 1e-6) or np.any(arr[:, :6] > 1.0 + 1e-6):
        raise ValueError("env axis commands outside [-1,1]")
    g = arr[:, 6]
    allowed = (np.abs(g - 1.0) < 1e-6) | (np.abs(g + 1.0) < 1e-6)
    if allow_zero_gripper:
        allowed = allowed | (np.abs(g) < 1e-6)
    if not np.all(allowed):
        raise ValueError(f"env gripper commands must be +1/-1, got {np.unique(g)}")
    return arr


def update_u(u: np.ndarray | float, g_env: np.ndarray | float) -> np.ndarray | float:
    return np.clip(np.asarray(u, dtype=np.float64) - GRIPPER_STEP * np.sign(g_env), -1.0, 1.0)


def gripper_q_target(u: float) -> np.ndarray:
    return np.array([GRIPPER_OPEN_M * (1.0 + u), -GRIPPER_OPEN_M * (1.0 + u)], dtype=np.float64)


def propagate_u_bounds(
    g_env: Sequence[float],
    *,
    reset_verified: bool = False,
    initial_bounds: tuple[float, float] = (-1.0, 1.0),
    allow_zero_gripper: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate lower/upper bounds of gripper target state u before each action.

    Returns arrays (T+1,) where index t is the state *before* executing g_env[t];
    index T is the state after all T actions. With a verified hard reset the
    bounds collapse to (0,0) from index 0. Executed histories may contain
    hold zero commands (g=0 is a no-op) when allow_zero_gripper=True.
    """
    T = len(g_env)
    lo = np.empty(T + 1, dtype=np.float64)
    hi = np.empty(T + 1, dtype=np.float64)
    if reset_verified:
        lo[0] = 0.0
        hi[0] = 0.0
    else:
        lo[0], hi[0] = float(initial_bounds[0]), float(initial_bounds[1])
    for i, g in enumerate(g_env):
        g = float(g)
        if abs(g - 1.0) < 1e-6:
            lo[i + 1] = clip_u(lo[i] - GRIPPER_STEP)
            hi[i + 1] = clip_u(hi[i] - GRIPPER_STEP)
        elif abs(g + 1.0) < 1e-6:
            lo[i + 1] = clip_u(lo[i] + GRIPPER_STEP)
            hi[i + 1] = clip_u(hi[i] + GRIPPER_STEP)
        elif allow_zero_gripper and abs(g) < 1e-6:
            lo[i + 1] = lo[i]
            hi[i + 1] = hi[i]
        else:
            raise ValueError(f"unexpected gripper env command {g}")
    return lo, hi


def clip_u(x: float) -> float:
    return float(np.clip(x, -1.0, 1.0))


def bounds_merged(lo: float, hi: float, tol: float = 1e-9) -> bool:
    return abs(float(hi) - float(lo)) <= tol


def merged_u_at(g_env: Sequence[float], t_before_action: int, *, reset_verified: bool = False) -> float | None:
    lo, hi = propagate_u_bounds(g_env[:t_before_action], reset_verified=reset_verified)
    if bounds_merged(lo[-1], hi[-1]):
        return float(0.5 * (lo[-1] + hi[-1]))
    return None


# ---------------------------------------------------------------------------
# Deterministic pose and gripper target prediction from future commands
# ---------------------------------------------------------------------------

def compute_condition_sequence_env(
    env_commands: np.ndarray,
    state8_capture: np.ndarray,
    u_capture: float,
    *,
    return_trace: bool = False,
):
    """Deterministically propagate future env commands from capture state.

    env_commands: (d,7), rows are ordered future commands i=1..d, gripper ±1.
    state8_capture: [pos3 (m), axisangle3 (rad), gripper_qpos2 (m)].
    u_capture: gripper target scalar u_t at capture time.
    Returns z_seq (d,9) and optionally a trace dict.
    """
    env = validate_env_commands(env_commands, allow_any_len=True)
    st = np.asarray(state8_capture, dtype=np.float64).reshape(-1)
    if st.shape != (8,) or not np.isfinite(st).all():
        raise ValueError(f"state8_capture invalid: {st.shape}")
    d = env.shape[0]
    z_seq = np.zeros((MAX_D, COND_DIM), dtype=np.float64)
    pos0 = st[:3].copy()
    q0 = quat_normalize(axis_angle_to_quat(st[3:6]))
    u0 = float(np.clip(u_capture, -1.0, 1.0))
    q_tgt0 = gripper_q_target(u0)

    pos = pos0.copy()
    q = q0.copy()
    u = u0
    pos_trace = [pos0.copy()]
    q_trace = [q0.copy()]
    u_trace = [u0]
    q_tgt_trace = [q_tgt0.copy()]
    for i in range(d):
        cmd = env[i, :6]
        pos = pos + TRANSLATION_SCALE_M * cmd[:3]
        q_delta = rotvec_to_quat(ROTATION_SCALE_RAD * cmd[3:6])
        q_next = quat_normalize(quat_mul(q_delta, q))
        if float(np.dot(q_next, q)) < 0.0:
            q_next = -q_next
        q = q_next
        u = float(update_u(u, env[i, 6]))
        q_tgt = gripper_q_target(u)
        rel_pos = (pos - pos0) / REL_POS_SCALE_M
        q_rel = quat_normalize(quat_mul(q, quat_conj(q0)))
        rel_rot = quat_to_rotvec_short(q_rel) / REL_ROT_SCALE_RAD
        d_grip = (q_tgt - q_tgt0) / REL_GRIPPER_SCALE_M
        z_seq[i] = np.concatenate([rel_pos, rel_rot, d_grip, [env[i, 6]]])
        pos_trace.append(pos.copy())
        q_trace.append(q.copy())
        u_trace.append(u)
        q_tgt_trace.append(q_tgt.copy())
    if not np.isfinite(z_seq).all():
        raise ValueError("computed condition sequence is non-finite")
    z_seq_out = z_seq.astype(np.float32)
    if return_trace:
        trace = {
            "pos": np.stack(pos_trace),
            "quat": np.stack(q_trace),
            "u": np.asarray(u_trace, dtype=np.float64),
            "gripper_q_target": np.stack(q_tgt_trace),
            "u_capture": u0,
            "state8_capture": st,
            "env_commands": env,
            "z_seq_full": z_seq,
        }
        return z_seq_out, trace
    return z_seq_out


# ---------------------------------------------------------------------------
# Window-level history (dataset wrappers)
# ---------------------------------------------------------------------------

def capture_future_actions(
    raw_actions: np.ndarray,
    window_step: int,
    pool: str,
    *,
    capture_pose_state: np.ndarray,
    u_capture: float,
    d: int,
) -> np.ndarray:
    """Slice future commands for a capture window and compute z_seq (6,9).

    Official rows store (obs_after[t], a[t]): future commands are actions[t+1..].
    Self-collected files use pre-action observations: future commands are actions[t..].
    Only the first d rows are semantically valid (the rest are zero).
    """
    if pool not in OBSERVATION_TIMING:
        raise ValueError(f"unknown pool {pool}")
    raw = np.asarray(raw_actions, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7:
        raise ValueError("raw_actions must be (T,7)")
    start = int(window_step) + (1 if pool == "official" else 0)
    if d < 0 or d > MAX_D:
        raise ValueError(f"d={d} outside [0,{MAX_D}]")
    if start + MAX_D > raw.shape[0]:
        raise ValueError(f"window step {window_step} lacks {MAX_D} future actions (T={raw.shape[0]})")
    env_future = raw_action_to_env_commands(raw[start : start + MAX_D])
    z_seq = compute_condition_sequence_env(env_future[:d], capture_pose_state, u_capture) if d > 0 else np.zeros((MAX_D, COND_DIM), dtype=np.float32)
    return z_seq


def capture_u(
    raw_actions: np.ndarray,
    window_step: int,
    pool: str,
    *,
    reset_verified: bool = False,
    require_merged: bool = True,
) -> tuple[float | None, dict]:
    """Compute gripper target state u at capture for a window.

    Official capture after a[t] -> state after first t+1 actions.
    Self capture before a[t] -> state after first t actions.
    """
    raw = np.asarray(raw_actions, dtype=np.float64)
    env_all = raw_action_to_env_commands(raw)
    n_hist = int(window_step) + (1 if pool == "official" else 0)
    if n_hist < 0 or n_hist > env_all.shape[0]:
        raise ValueError(f"invalid history count {n_hist} for T={env_all.shape[0]}")
    lo, hi = propagate_u_bounds(env_all[:n_hist, 6], reset_verified=reset_verified)
    merged = bounds_merged(lo[-1], hi[-1])
    info = {
        "n_hist": n_hist,
        "lo": float(lo[-1]),
        "hi": float(hi[-1]),
        "merged": bool(merged),
        "first_merge_hist_step": None,
    }
    for idx in range(n_hist + 1):
        if bounds_merged(lo[idx], hi[idx]):
            info["first_merge_hist_step"] = idx
            break
    if not merged:
        if require_merged:
            return None, info
        return None, info
    return float(0.5 * (lo[-1] + hi[-1])), info


def precompute_episode_commands(
    raw_actions: np.ndarray,
    pool: str,
    *,
    reset_verified: bool = False,
    allow_zero_gripper: bool = False,
) -> dict:
    """Precompute env commands and gripper target bounds for a whole trajectory.

    Returned arrays have length T+1 for bounds/u/merged (index t is before
    executing action t); env_all has shape (T,7). This makes per-window
    queries O(1) instead of re-propagating the full prefix.
    """
    if pool not in OBSERVATION_TIMING:
        raise ValueError(f"unknown pool {pool}")
    raw = np.asarray(raw_actions, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7:
        raise ValueError("raw_actions must be (T,7)")
    env_all = raw_action_to_env_commands(raw)
    g = env_all[:, 6]
    lo, hi = propagate_u_bounds(
        g,
        reset_verified=reset_verified,
        allow_zero_gripper=allow_zero_gripper,
    )
    merged = np.abs(hi - lo) <= 1e-9
    first_merge = int(np.argmax(merged)) if bool(merged.any()) else None
    u = np.where(merged, 0.5 * (lo + hi), np.nan)
    return {
        "pool": pool,
        "raw_actions": raw,
        "env_all": env_all,
        "lo": lo,
        "hi": hi,
        "merged": merged,
        "u": u,
        "first_merge_hist_step": first_merge,
        "T": int(env_all.shape[0]),
        "reset_verified": bool(reset_verified),
        "allow_zero_gripper": bool(allow_zero_gripper),
    }


def window_condition_info_from_precomp(
    precomp: dict,
    window_step: int,
    *,
    opening_slot: bool = False,
) -> dict:
    """O(1) per-window condition diagnostics from a precomputed episode."""
    pool = precomp["pool"]
    step = int(window_step)
    T = int(precomp["T"])
    if step < 0 or step >= T:
        raise ValueError(f"window_step {step} outside [0,{T})")
    n_hist = step + (1 if pool == "official" else 0)
    start = step + (1 if pool == "official" else 0)
    has_future6 = bool(start + MAX_D <= T)
    merged = bool(precomp["merged"][n_hist])
    u_val = float(precomp["u"][n_hist]) if merged else None
    first_merge = precomp["first_merge_hist_step"]
    env = precomp["env_all"]
    future_g = env[start : start + MAX_D, 6] if has_future6 else np.zeros((0,), dtype=np.float64)
    info = {
        "n_hist": int(n_hist),
        "lo": float(precomp["lo"][n_hist]),
        "hi": float(precomp["hi"][n_hist]),
        "merged": merged,
        "first_merge_hist_step": (int(first_merge) if first_merge is not None else None),
        "has_future6": has_future6,
        "available_positive_d": bool(
            has_future6 and merged and not opening_slot and pool == "official"
        ),
        "u": u_val,
        "g_open": int((future_g < -0.5).sum()),
        "g_close": int((future_g > 0.5).sum()),
        "g_zero": int((np.abs(future_g) < 1e-6).sum()),
    }
    return info


def capture_u_from_precomp(
    precomp: dict,
    window_step: int,
) -> tuple[float | None, dict]:
    info = window_condition_info_from_precomp(precomp, window_step)
    return info["u"], info


def window_available_for_d(
    raw_actions: np.ndarray,
    window_step: int,
    pool: str,
    *,
    reset_verified: bool = False,
    opening_slot: bool = False,
) -> tuple[bool, dict]:
    """Whether a window can host positive d, plus diagnostics.

    Opening-copy slots (official first visual slot) and all self windows are
    restricted to d=0 by the caller; availability reports only gripper-merged
    status and future action coverage.
    """
    raw = np.asarray(raw_actions, dtype=np.float64)
    start = int(window_step) + (1 if pool == "official" else 0)
    has_future = start + MAX_D <= raw.shape[0]
    u_val, info = capture_u(raw, window_step, pool, reset_verified=reset_verified, require_merged=False)
    info["has_future6"] = bool(has_future)
    info["available_positive_d"] = bool(has_future and info["merged"] and not opening_slot and pool == "official")
    info["u"] = u_val
    return info["available_positive_d"], info


# ---------------------------------------------------------------------------
# Shared uniform d table
# ---------------------------------------------------------------------------

def make_window_key(pool: str, suite: str, episode_index: int, window_step: int) -> str:
    return f"{pool}:{suite}:{int(episode_index)}:{int(window_step)}"


def generate_shared_d_table(keys: Iterable[str], *, seed: int = D_TABLE_SEED) -> dict:
    """Assign d in {0,2,4,6} uniformly to available windows via fixed shuffle."""
    unique = sorted(set(str(k) for k in keys))
    rng = np.random.RandomState(seed)
    order = np.arange(len(unique))
    rng.shuffle(order)
    assigned = {}
    counts = {str(x): 0 for x in D_LEVELS}
    for rank, idx in enumerate(order):
        d = D_LEVELS[rank % len(D_LEVELS)]
        assigned[unique[int(idx)]] = d
        counts[str(d)] += 1
    return {
        "seed": int(seed),
        "d_levels": list(D_LEVELS),
        "n_available_windows": len(unique),
        "counts": counts,
        "assignments": assigned,
    }


def save_shared_d_table(table: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(table, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_shared_d_table(path: str | Path) -> dict:
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    if table.get("d_levels") != list(D_LEVELS):
        raise ValueError(f"unexpected d_levels in {path}: {table.get('d_levels')}")
    if set(table.get("assignments", {}).values()) - set(D_LEVELS):
        raise ValueError("d table contains invalid d values")
    return table


# ---------------------------------------------------------------------------
# Model input builders (torch optional)
# ---------------------------------------------------------------------------

def build_condition_feature_arrays(d: int, z_seq: np.ndarray, group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build action cond feature (10,), video seq features (6,10), valid mask (6,).

    group C: action length+zeros, video length+zeros.
    group V: action length+z_d, video length+z_i.
    group P: action length+z_d, video length+zeros.
    """
    if group not in ("C", "V", "P"):
        raise ValueError(f"unknown group {group}")
    if d < 0 or d > MAX_D:
        raise ValueError(f"d={d} invalid")
    z = np.zeros((MAX_D, COND_DIM), dtype=np.float32)
    if d > 0:
        if z_seq.shape != (MAX_D, COND_DIM):
            raise ValueError(f"z_seq shape {z_seq.shape} != ({MAX_D},{COND_DIM})")
        z[:d] = z_seq[:d]
    action = np.zeros((ACTION_COND_DIM,), dtype=np.float32)
    action[0] = d / float(MAX_D)
    if group in ("V", "P") and d > 0:
        action[1:] = z[d - 1]
    # Main path uses r=min(d,4); V feature content for slot positions 0..5 is
    # generated separately per path by build_video_path_features.
    video, valid = build_video_path_features(d, z, group, path_r=min(d, 4))
    return action, video, valid


def build_video_path_features(d: int, z: np.ndarray, group: str, *, path_r: int) -> tuple[np.ndarray, np.ndarray]:
    """Build per-path video sequence input [6,10] and valid mask [6]."""
    if path_r < 0 or path_r > MAX_D:
        raise ValueError(f"path_r={path_r} invalid")
    r = min(d, 4) if path_r is None else int(path_r)
    video = np.zeros((MAX_D, ACTION_COND_DIM), dtype=np.float32)
    valid = np.zeros((MAX_D,), dtype=np.float32)
    if r <= 0:
        return video, valid
    video[:r, 0] = r / float(MAX_D)
    if group == "V":
        video[:r, 1:] = z[:r]
    valid[:r] = 1.0
    return video, valid


# ---------------------------------------------------------------------------
# Coverage summary helpers
# ---------------------------------------------------------------------------

def summarize_coverage(records: Sequence[dict]) -> dict:
    """Aggregate window records by pool, task-progress third and phase step%4.

    Each record keys: pool, suite, episode, window_step, total_frames,
    available, merged, first_merge, d, g_open, g_close, opening_slot.
    """
    out: dict = {
        "n_windows": 0,
        "n_available_positive_d": 0,
        "n_merged": 0,
        "n_opening_slot": 0,
        "by_pool": {},
        "by_pool_phase": {},
        "by_pool_progress": {},
        "d_counts": {str(x): 0 for x in D_LEVELS},
        "first_merge_counts": {},
        "gripper_cmd_counts": {"open": 0, "close": 0},
    }
    for r in records:
        pool = str(r["pool"])
        phase = int(r["window_step"]) % 4
        T = max(int(r.get("total_frames", 1)), 1)
        frac = float(r["window_step"]) / float(T)
        progress = "early" if frac < 1 / 3 else ("mid" if frac < 2 / 3 else "late")
        out["n_windows"] += 1
        out["n_available_positive_d"] += int(bool(r.get("available")))
        out["n_merged"] += int(bool(r.get("merged")))
        out["n_opening_slot"] += int(bool(r.get("opening_slot")))
        dkey = str(int(r.get("d", 0)))
        out["d_counts"][dkey] = out["d_counts"].get(dkey, 0) + 1
        out["gripper_cmd_counts"]["open"] += int(r.get("g_open", 0))
        out["gripper_cmd_counts"]["close"] += int(r.get("g_close", 0))
        fm = r.get("first_merge")
        fmkey = "none" if fm is None else str(int(fm))
        out["first_merge_counts"][fmkey] = out["first_merge_counts"].get(fmkey, 0) + 1
        pp = out["by_pool"].setdefault(
            pool,
            {
                "n_windows": 0,
                "n_available": 0,
                "n_merged": 0,
                "first_merge_min": None,
                "first_merge_counts": {},
                "d_counts": {str(x): 0 for x in D_LEVELS},
            },
        )
        pp["n_windows"] += 1
        pp["n_available"] += int(bool(r.get("available")))
        pp["n_merged"] += int(bool(r.get("merged")))
        pp["d_counts"][dkey] = pp["d_counts"].get(dkey, 0) + 1
        pp["first_merge_counts"][fmkey] = pp["first_merge_counts"].get(fmkey, 0) + 1
        if fm is not None:
            pp["first_merge_min"] = int(fm) if pp["first_merge_min"] is None else min(int(pp["first_merge_min"]), int(fm))
        for bucket, name in ((out["by_pool_phase"], f"{pool}|phase{phase}"), (out["by_pool_progress"], f"{pool}|{progress}")):
            bb = bucket.setdefault(name, {"n_windows": 0, "n_available": 0, "n_merged": 0, "d_counts": {str(x): 0 for x in D_LEVELS}})
            bb["n_windows"] += 1
            bb["n_available"] += int(bool(r.get("available")))
            bb["n_merged"] += int(bool(r.get("merged")))
            bb["d_counts"][dkey] = bb["d_counts"].get(dkey, 0) + 1
    return out
