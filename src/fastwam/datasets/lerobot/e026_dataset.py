"""E026 time-axis condition dataset wrappers.

Official windows use the shared uniform d table over verified-merged, non-opening
windows. Self-collected windows always use d=0. Wrappers preserve every original
field/label/provenance and only attach condition targets computed from commands.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as parquet
import torch

from fastwam.timeaxis_condition import (
    COND_DIM,
    D_LEVELS,
    MAX_D,
    capture_future_actions,
    load_shared_d_table,
    make_window_key,
    precompute_episode_commands,
    summarize_coverage,
    window_condition_info_from_precomp,
)
from fastwam.datasets.lerobot.e023_dataset import (
    E023Official1800Dataset,
    E025UnifiedSlowDataset,
)


def read_official_actions_states(episode: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    path = str(episode["data_path"])
    return _read_official_actions_states_cached(path, int(episode["steps"]))


@lru_cache(maxsize=256)
def _read_official_actions_states_cached(path: str, steps: int) -> tuple[np.ndarray, np.ndarray]:
    tbl = parquet.read_table(path, columns=["frame_index", "action", "observation.state"])
    if tbl["frame_index"].to_pylist() != list(range(steps)):
        raise ValueError(f"{path} control steps not contiguous")
    actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)
    states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)
    if actions.shape != (steps, 7) or states.shape != (steps, 8):
        raise ValueError(f"{path} shapes actions={actions.shape} states={states.shape}")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError(f"{path} non-finite action/state")
    if (actions[:, 6] < 0.0).any() or (actions[:, 6] > 1.0).any():
        raise ValueError(f"{path} gripper code out of [0,1]")
    return actions, states


def scan_official_availability(
    base_ds: E023Official1800Dataset,
    *,
    reset_verified: bool = False,
    max_episodes: int | None = None,
    assignments: dict[str, int] | None = None,
) -> tuple[list[str], dict]:
    """Scan official windows, returning shared-table keys and coverage stats.

    Positive d is allowed only at step >= 4 (opening-copy slots excluded) and
    when gripper target bounds have merged under a conservative unknown initial
    state (or a verified hard reset). Per-episode bounds are propagated once.
    """
    keys: list[str] = []
    records: list[dict] = []
    assign = dict(assignments or {})
    if set(assign.values()) - set(D_LEVELS):
        raise ValueError("assignments contain invalid d levels")
    episodes = base_ds.episodes if max_episodes is None else base_ds.episodes[:max_episodes]
    start_step = 0 if base_ds.include_opening_0to3 else 4
    stride = int(base_ds.sample_stride)
    for episode_idx, e in enumerate(episodes):
        raw, _states = read_official_actions_states(e)
        T = int(e["steps"])
        if raw.shape[0] != T:
            raise ValueError(f"official {e['suite']}/{e['episode_index']} actions T={raw.shape[0]} != steps={T}")
        precomp = precompute_episode_commands(raw, "official", reset_verified=reset_verified)
        for step in range(start_step, T - 16, stride):
            opening_slot = int(step // 4) == 0
            info = window_condition_info_from_precomp(precomp, step, opening_slot=opening_slot)
            key = make_window_key("official", str(e["suite"]), int(e["episode_index"]), int(step))
            if key in assign:
                d = int(assign[key])
                if opening_slot and d != 0:
                    raise ValueError(f"opening window {key} must have d=0, table gives {d}")
                if d > 0 and not info["available_positive_d"]:
                    raise ValueError(f"unavailable window {key} assigned d={d}")
            else:
                d = 0
            if info["available_positive_d"]:
                keys.append(key)
            records.append(
                {
                    "pool": "official",
                    "suite": str(e["suite"]),
                    "episode": int(e["episode_index"]),
                    "window_step": int(step),
                    "total_frames": T,
                    "available": bool(info["available_positive_d"]),
                    "merged": bool(info["merged"]),
                    "first_merge": info["first_merge_hist_step"],
                    "opening_slot": bool(opening_slot),
                    "d": d,
                    "g_open": int(info["g_open"]),
                    "g_close": int(info["g_close"]),
                }
            )
    coverage = summarize_coverage(records)
    return sorted(set(keys)), coverage


def scan_unified_coverage(
    base_ds: E025UnifiedSlowDataset,
    *,
    reset_verified: bool = False,
    max_episodes: int | None = None,
) -> dict:
    """Report all self-collected windows as fixed d=0 with merged diagnostics."""
    records: list[dict] = []
    episodes = base_ds.episodes if max_episodes is None else base_ds.episodes[:max_episodes]
    stride = int(base_ds.sample_stride)
    for episode_idx, e in enumerate(episodes):
        meta = base_ds._load_meta(episode_idx)
        raw = meta["actions"].detach().cpu().numpy().astype(np.float64)
        T = int(e["steps"])
        if raw.shape[0] != T:
            raise ValueError(f"self {e.get('item_id', episode_idx)} actions T={raw.shape[0]} != steps={T}")
        precomp = precompute_episode_commands(raw, "self", reset_verified=reset_verified)
        for step in range(0, T - 16 + 1, stride):
            opening_slot = int(step) < 4
            info = window_condition_info_from_precomp(precomp, step, opening_slot=opening_slot)
            records.append(
                {
                    "pool": "self",
                    "suite": str(e["suite"]),
                    "episode": int(episode_idx),
                    "window_step": int(step),
                    "total_frames": T,
                    "available": False,
                    "merged": bool(info["merged"]),
                    "first_merge": info["first_merge_hist_step"],
                    "opening_slot": bool(opening_slot),
                    "d": 0,
                    "g_open": int(info["g_open"]),
                    "g_close": int(info["g_close"]),
                }
            )
    return summarize_coverage(records)


class E026OfficialDataset(E023Official1800Dataset):
    """Official dynamic windows with shared d table and command-derived conditions."""

    def __init__(
        self,
        *args,
        d_table: dict | None = None,
        d_table_path: Path | None = None,
        reset_verified: bool = False,
        strict_d_table: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if d_table is not None and d_table_path is not None:
            raise ValueError("pass either d_table or d_table_path, not both")
        if d_table_path is not None:
            d_table = load_shared_d_table(d_table_path)
            self.d_table_path = str(Path(d_table_path).resolve())
        else:
            self.d_table_path = None
        self.d_table = d_table
        self.assignments = dict((d_table or {}).get("assignments", {}))
        self.reset_verified = bool(reset_verified)
        self.strict_d_table = bool(strict_d_table)
        if self.assignments and (set(self.assignments.values()) - set(D_LEVELS)):
            raise ValueError("d table contains invalid levels")
        self._precomp_cache: dict[int, dict] = {}

    def _episode_precomp(self, episode_idx: int) -> dict:
        pre = self._precomp_cache.get(int(episode_idx))
        if pre is None:
            e = self.episodes[int(episode_idx)]
            raw, _states = read_official_actions_states(e)
            T = int(e["steps"])
            if raw.shape[0] != T:
                raise ValueError(f"official episode {episode_idx} actions T={raw.shape[0]} != steps={T}")
            pre = precompute_episode_commands(raw, "official", reset_verified=self.reset_verified)
            self._precomp_cache[int(episode_idx)] = pre
        return pre

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        episode_idx = int(item["episode_index"])
        step = int(item["control_step"])
        e = self.episodes[episode_idx]
        precomp = self._episode_precomp(episode_idx)
        opening_slot = int(step // 4) == 0
        info = window_condition_info_from_precomp(precomp, step, opening_slot=opening_slot)
        available = bool(info["available_positive_d"])
        key = make_window_key("official", str(e["suite"]), int(e["episode_index"]), step)
        if self.d_table is not None:
            if key in self.assignments:
                d = int(self.assignments[key])
                if opening_slot and d != 0:
                    raise ValueError(f"opening window {key} must have d=0, table gives {d}")
                if d > 0 and not available:
                    raise ValueError(f"unavailable window {key} assigned d={d}")
            else:
                if self.strict_d_table and available:
                    raise ValueError(f"available official window absent from d table: {key}")
                d = 0
        else:
            d = 0
        if d not in D_LEVELS:
            raise ValueError(f"invalid d={d} for {key}")
        z_seq = np.zeros((MAX_D, COND_DIM), dtype=np.float32)
        if d > 0:
            u_val = info.get("u")
            if u_val is None:
                raise ValueError(f"merged u missing for positive d window {key}")
            _raw_a, states_np = read_official_actions_states(e)
            z_seq = capture_future_actions(
                precomp["raw_actions"],
                step,
                "official",
                capture_pose_state=states_np[step],
                u_capture=float(u_val),
                d=d,
            )
            if not np.isfinite(z_seq).all():
                raise ValueError(f"non-finite z_seq for {key}")
        z_last = z_seq[d - 1].copy() if d > 0 else np.zeros((COND_DIM,), dtype=np.float32)
        out = dict(item)
        out.update(
            {
                "d": torch.tensor(d, dtype=torch.long),
                "z_seq": torch.from_numpy(z_seq),
                "z_last": torch.from_numpy(z_last),
                "cond_available": torch.tensor(available, dtype=torch.bool),
                "cond_merged": torch.tensor(bool(info["merged"]), dtype=torch.bool),
                "cond_opening_slot": torch.tensor(bool(opening_slot), dtype=torch.bool),
                "cond_first_merge": torch.tensor(
                    int(info["first_merge_hist_step"]) if info["first_merge_hist_step"] is not None else -1,
                    dtype=torch.long,
                ),
                "cond_u": torch.tensor(
                    float(info["u"]) if info.get("u") is not None else float("nan"), dtype=torch.float32
                ),
            }
        )
        return out

    def summary(self) -> dict[str, Any]:
        out = super().summary()
        out.update(
            {
                "timeaxis_pool": "official",
                "reset_verified": self.reset_verified,
                "d_table_loaded": self.d_table is not None,
                "d_table_path": self.d_table_path,
                "d_table_available_windows": len(self.assignments),
                "d_table_counts": (self.d_table or {}).get("counts"),
            }
        )
        return out


class E026UnifiedDataset(E025UnifiedSlowDataset):
    """Self-collected windows, preserving all samples with fixed d=0 conditions."""

    def __init__(self, *args, reset_verified: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_verified = bool(reset_verified)
        self._precomp_cache: dict[int, dict] = {}

    def _episode_precomp(self, episode_idx: int) -> dict:
        pre = self._precomp_cache.get(int(episode_idx))
        if pre is None:
            meta = self._load_meta(int(episode_idx))
            raw = meta["actions"].detach().cpu().numpy().astype(np.float64)
            T = int(self.episodes[int(episode_idx)]["steps"])
            if raw.shape[0] != T:
                raise ValueError(f"self episode {episode_idx} actions T={raw.shape[0]} != steps={T}")
            pre = precompute_episode_commands(raw, "self", reset_verified=self.reset_verified)
            self._precomp_cache[int(episode_idx)] = pre
        return pre

    def _attach_zero_cond(self, item: dict[str, Any]) -> dict[str, Any]:
        episode_idx = int(item["episode_index"])
        step = int(item["control_step"])
        precomp = self._episode_precomp(episode_idx)
        opening_slot = int(step) < 4
        info = window_condition_info_from_precomp(precomp, step, opening_slot=opening_slot)
        out = dict(item)
        out.update(
            {
                "d": torch.tensor(0, dtype=torch.long),
                "z_seq": torch.zeros((MAX_D, COND_DIM), dtype=torch.float32),
                "z_last": torch.zeros((COND_DIM,), dtype=torch.float32),
                "cond_available": torch.tensor(False, dtype=torch.bool),
                "cond_merged": torch.tensor(bool(info["merged"]), dtype=torch.bool),
                "cond_opening_slot": torch.tensor(bool(opening_slot), dtype=torch.bool),
                "cond_first_merge": torch.tensor(
                    int(info["first_merge_hist_step"]) if info["first_merge_hist_step"] is not None else -1,
                    dtype=torch.long,
                ),
                "cond_u": torch.tensor(
                    float(info["u"]) if info.get("u") is not None else float("nan"), dtype=torch.float32
                ),
            }
        )
        return out

    def get_episode_step(self, episode_idx: int, step: int) -> dict[str, Any]:
        return self._attach_zero_cond(super().get_episode_step(episode_idx, step))

    def dataset_summary(self) -> dict[str, Any]:
        out = super().dataset_summary()
        out.update({"timeaxis_pool": "self", "timeaxis_fixed_d": 0, "reset_verified": self.reset_verified})
        return out

    def summary(self) -> dict[str, Any]:
        return self.dataset_summary()
