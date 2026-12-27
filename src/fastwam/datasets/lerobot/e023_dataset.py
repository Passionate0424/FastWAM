"""E023 慢环数据集：按 sync_obs/split_v1/{train,val}.jsonl 逐行真实路径读取。

对齐内容：
- 四相位 StreamingWanVAE 潜槽（latents_path + latents_phases_path）
- E022 真值新 F1（仅验证版，待修复）因果 3 槽外源流（flow_14_path）
- 动作后观测对应下一动作（roi_path 中的 proprio[t] 与 next_actions[t:t+16]，夹爪 {0,1}）
- 未来任务目标实例掩码（roi_path 中的 masks，仅作未来视频损失监督权重，绝不进入部署输入）
- 保留全部 679/86 样本与原有权重（含 sync90 6 个重复簇），硬断言来源组/基础条件零泄漏与 55 份 bodypos_fix/roi 路径一致。
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as parquet
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ...paths import (
    OFFICIAL_FASTWAM_ROOT as DEFAULT_OFFICIAL_ROOT,
    OFFICIAL_FLOW14_ROOT as DEFAULT_OFFICIAL_FLOW14_ROOT,
    OFFICIAL_LATENTS_ROOT as DEFAULT_OFFICIAL_LATENTS_ROOT,
    OFFICIAL_OPENING_ROOT as DEFAULT_OFFICIAL_OPENING_ROOT,
    OFFICIAL_TEXT_CACHE as DEFAULT_TEXT_ROOT,
    SYNC_GT_1800_ROOT,
)
from .e006_dataset import ACTION_HORIZON, DYNAMIC_STATS, FUTURE_SLOTS, SLOT_STRIDE, SUITES
from .e020_dataset import build_causal_3slot_exo
from .robot_video_dataset import DEFAULT_PROMPT
from .utils.normalizer import LinearNormalizer, load_dataset_stats_from_json

DEFAULT_E023_RUN_ROOT = SYNC_GT_1800_ROOT / "collection_root"
DEFAULT_SPLIT_V1_DIR = DEFAULT_E023_RUN_ROOT / "sync_obs/split_v1"
DEFAULT_TRAIN_JSONL = DEFAULT_SPLIT_V1_DIR / "train.jsonl"
DEFAULT_VAL_JSONL = DEFAULT_SPLIT_V1_DIR / "val.jsonl"
BODYPOS_FIX_ROI_DIR = DEFAULT_E023_RUN_ROOT / "sync_obs/bodypos_fix/roi"
EXPECTED_NEW_F1_CONTRACT = {
    "suite_id": False,
    "flow_interval_steps": 4,
    "pixel_units": 256,
}
F1_STATUS_VALIDATION_ONLY = "validation_only_pending_fix"
F1_STATUS_ORIGINAL_E022 = "original_e022_epoch30_unretrained_verified"
F1_STATUS_FIXED = "fixed_verified"
ALL_F1_STATUSES = (
    F1_STATUS_VALIDATION_ONLY,
    F1_STATUS_ORIGINAL_E022,
    F1_STATUS_FIXED,
)
FORMAL_F1_STATUSES = (
    F1_STATUS_ORIGINAL_E022,
    F1_STATUS_FIXED,
)
ORIGINAL_E022_F1_ORIGIN = (
    "wumeng:E022-physical-gt-dataset/f1_gt_train_20261217_230723/best.pt "
    "(epoch=30, no_id, unretrained, bitwise equal to ictgpu E022 new_f1.pt)"
)
ORIGINAL_E022_F1_SHA256 = "887903be4a643863b7e64d14e13b41895e646fdbbfa60de7945654d7986089b3"


@lru_cache(maxsize=16)
def _cached_file_sha256(path_str: str) -> str:
    h = hashlib.sha256()
    with open(path_str, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

REQUIRED_ROW_KEYS = (
    "item_id",
    "suite",
    "steps",
    "windows",
    "subset",
    "split",
    "source_group",
    "roi_fixed_body_pos",
    "duplicate_cluster_id",
    "duplicate_cluster_size",
    "hdf5_path",
    "roi_path",
    "latents_path",
    "latents_phases_path",
    "flow_14_path",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    resolved = Path(path).resolve(strict=True)
    rows = [json.loads(line) for line in resolved.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"清单为空：{resolved}")
    return rows


def _validate_row_schema_and_paths(
    row: dict[str, Any],
    expected_split: str,
    bodypos_dir_resolved: Path,
) -> dict[str, Any]:
    missing = [k for k in REQUIRED_ROW_KEYS if k not in row]
    if missing:
        raise ValueError(f"{expected_split} 行缺少字段 {missing}：{row.get('item_id')}")
    if str(row["split"]) != expected_split:
        raise ValueError(f"{row['item_id']} 的 split={row['split']} 与期望 {expected_split} 不符。")
    steps = int(row["steps"])
    expected_wins = len(range(SLOT_STRIDE, steps - ACTION_HORIZON, 1))
    if expected_wins <= 0 or int(row["windows"]) != expected_wins:
        raise ValueError(f"{row['item_id']} windows={row['windows']} != 期望 {expected_wins}（steps={steps}）。")

    roi_path = Path(row["roi_path"])
    hdf5_path = Path(row["hdf5_path"])
    lat0_path = Path(row["latents_path"])
    latp_path = Path(row["latents_phases_path"])
    fl14_path = Path(row["flow_14_path"])
    for key_name, req in (
        ("hdf5_path", hdf5_path),
        ("roi_path", roi_path),
        ("latents_path", lat0_path),
        ("latents_phases_path", latp_path),
        ("flow_14_path", fl14_path),
    ):
        if not req.is_file():
            raise FileNotFoundError(f"{row['item_id']} 缺少 {key_name}：{req}")

    in_bodypos_fix = roi_path.resolve().parent == bodypos_dir_resolved
    if row.get("roi_source") != "p2v3_replay" and bool(row["roi_fixed_body_pos"]) != in_bodypos_fix:
        raise ValueError(
            f"{row['item_id']} 的 roi_fixed_body_pos={row['roi_fixed_body_pos']} "
            f"与 roi_path={roi_path} 不一致（期望位于 {bodypos_dir_resolved}）。"
        )

    return {
        "item_id": str(row["item_id"]),
        "suite": str(row["suite"]),
        "subset": str(row["subset"]),
        "split": str(row["split"]),
        "source_group": str(row["source_group"]),
        "dynamic_role": str(row.get("dynamic_role", "")),
        "dynamic_eval_route": str(row.get("dynamic_eval_route", "")),
        "roi_fixed_body_pos": bool(row["roi_fixed_body_pos"]),
        "duplicate_cluster_id": None if row["duplicate_cluster_id"] is None else str(row["duplicate_cluster_id"]),
        "duplicate_cluster_size": int(row["duplicate_cluster_size"]),
        "steps": steps,
        "windows_stride1": expected_wins,
        "hdf5_path": hdf5_path,
        "roi_npz": roi_path,
        "lat0": lat0_path,
        "latp": latp_path,
        "fl14": fl14_path,
    }


def validate_flow14_provenance(
    obj: dict[str, Any],
    path: Path,
    *,
    expected_f1_checkpoint: Path,
    expected_f1_status: str = F1_STATUS_ORIGINAL_E022,
) -> dict[str, Any]:
    """强校验 flow_14 .pt 内嵌溯源元数据，防止手填 --f1-status 或将旧无溯源缓存直接改标使用。"""
    if expected_f1_status not in ALL_F1_STATUSES:
        raise ValueError(f"非法 expected_f1_status={expected_f1_status!r}，允许：{ALL_F1_STATUSES}")
    prov = obj.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError(
            f"{path} 缺少 provenance 溯源元数据（实际键：{sorted(obj.keys())}），"
            "严禁将旧无溯源缓存直接视作已验证缓存启动正式训练。"
        )
    got_status = prov.get("f1_status")
    if got_status != expected_f1_status:
        raise ValueError(f"{path} 的 f1_status={got_status!r} != 期望 {expected_f1_status!r}")
    if expected_f1_status == F1_STATUS_ORIGINAL_E022 and prov.get("retrained") is not False:
        raise ValueError(
            f"{path} 声明 {F1_STATUS_ORIGINAL_E022}，必须显式标注 retrained=False（实得：{prov.get('retrained')!r}）。"
        )
    if expected_f1_status == F1_STATUS_FIXED and prov.get("retrained") is False:
        raise ValueError(f"{path} 声明 {F1_STATUS_FIXED}，但 retrained=False，严禁冒用已重训状态。")
    got_ckpt = prov.get("f1_checkpoint")
    exp_resolved = Path(expected_f1_checkpoint).resolve()
    exp_sha = _cached_file_sha256(str(exp_resolved))
    got_sha = prov.get("f1_sha256")
    if got_sha:
        if got_sha != exp_sha:
            raise ValueError(f"{path} 的 f1_sha256={got_sha!r} != 期望 {exp_sha!r}")
    elif not got_ckpt or Path(got_ckpt).resolve() != exp_resolved:
        # Cross-host ictgpu <-> wumeng match for verified E022 new_f1.pt when legacy cache lacks f1_sha256
        cross_host_ok = (
            expected_f1_status == F1_STATUS_ORIGINAL_E022
            and prov.get("f1_origin") == ORIGINAL_E022_F1_ORIGIN
            and bool(got_ckpt)
            and Path(got_ckpt).name == exp_resolved.name == "new_f1.pt"
            and exp_sha == ORIGINAL_E022_F1_SHA256
        )
        if not cross_host_ok:
            raise ValueError(
                f"{path} 的 f1_checkpoint={got_ckpt!r} 与期望 {str(exp_resolved)!r} 不一致。"
            )
    got_contract = prov.get("input_contract")
    if got_contract != EXPECTED_NEW_F1_CONTRACT:
        raise ValueError(f"{path} 的 input_contract={got_contract!r} != 期望 {EXPECTED_NEW_F1_CONTRACT!r}")
    return prov


def validate_zero_source_leakage(
    train_groups: set[str],
    val_groups: set[str],
    *,
    train_ids: set[str],
    val_ids: set[str],
) -> None:
    """硬断言训练与验证在 item_id、source_group 及基础条件（__p 前缀）上零交集。"""
    id_overlap = train_ids & val_ids
    if id_overlap:
        raise ValueError(f"训练与验证存在轨迹泄漏（{len(id_overlap)} 条）：{sorted(id_overlap)[:5]}")
    sg_overlap = train_groups & val_groups
    if sg_overlap:
        raise ValueError(f"训练与验证存在来源组泄漏（{len(sg_overlap)} 组）：{sorted(sg_overlap)[:5]}")
    tr_base = {i.split("__p", 1)[0] for i in train_ids}
    va_base = {i.split("__p", 1)[0] for i in val_ids}
    base_overlap = tr_base & va_base
    if base_overlap:
        raise ValueError(f"训练与验证存在基础条件泄漏（{len(base_overlap)} 组）：{sorted(base_overlap)[:5]}")


def load_split_v1_rows(
    train_jsonl: Path,
    val_jsonl: Path,
    *,
    split: str,
    suites: tuple[str, ...] = SUITES,
    bodypos_fix_roi_dir: Path = BODYPOS_FIX_ROI_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取并校验 split_v1/{train,val}.jsonl，返回选定分折条目与全量隔离核验摘要。"""
    if split not in ("train", "val", "all"):
        raise ValueError(f"split 必须为 train、val 或 all，实得：{split}")
    bodypos_resolved = Path(bodypos_fix_roi_dir).resolve(strict=True)
    raw_tr = _read_jsonl(train_jsonl)
    raw_va = _read_jsonl(val_jsonl)

    tr_entries: list[dict[str, Any]] = []
    va_entries: list[dict[str, Any]] = []
    tr_seen: set[str] = set()
    va_seen: set[str] = set()

    for r in raw_tr:
        e = _validate_row_schema_and_paths(r, "train", bodypos_resolved)
        if e["item_id"] in tr_seen:
            raise ValueError(f"train.jsonl 存在重复 item_id：{e['item_id']}")
        tr_seen.add(e["item_id"])
        tr_entries.append(e)

    for r in raw_va:
        e = _validate_row_schema_and_paths(r, "val", bodypos_resolved)
        if e["item_id"] in va_seen:
            raise ValueError(f"val.jsonl 存在重复 item_id：{e['item_id']}")
        va_seen.add(e["item_id"])
        va_entries.append(e)

    validate_zero_source_leakage(
        {e["source_group"] for e in tr_entries},
        {e["source_group"] for e in va_entries},
        train_ids=tr_seen,
        val_ids=va_seen,
    )

    suite_set = set(suites)
    if split == "all":
        selected_all = tr_entries + va_entries
    else:
        selected_all = tr_entries if split == "train" else va_entries
    selected = [e for e in selected_all if e["suite"] in suite_set]
    if not selected:
        raise RuntimeError(f"按 suites={suites} 过滤后 {split} 集为空。")

    audit = {
        "train_total": len(tr_entries),
        "val_total": len(va_entries),
        "train_bodypos_fix": sum(e["roi_fixed_body_pos"] for e in tr_entries),
        "val_bodypos_fix": sum(e["roi_fixed_body_pos"] for e in va_entries),
        "train_source_groups": len({e["source_group"] for e in tr_entries}),
        "val_source_groups": len({e["source_group"] for e in va_entries}),
        "train_dup_episodes": sum(e["duplicate_cluster_id"] is not None for e in tr_entries),
        "val_dup_episodes": sum(e["duplicate_cluster_id"] is not None for e in va_entries),
    }
    return selected, audit


def pool_task_roi_to_14x13(masks_56: np.ndarray, step: int) -> torch.Tensor:
    """将未来 4 个 StreamingWanVAE 潜槽覆盖帧的任务目标掩码汇聚至 (4, 14, 13) 的 [0, 1] 权重。

    第 j 个未来槽 (j=1..4) 覆盖帧区间 [step + 4*(j-1) + 1 .. step + 4*j]。
    对多目标取并集、对槽内 4 帧取最大值，再用 avg_pool2d(4, 4) 池化到 14x14 并裁去拼缝列 13。
    仅用于未来视频损失监督，严禁进入任何模型前向输入或部署路径。
    """
    if masks_56.ndim != 4 or masks_56.shape[2:] != (56, 56):
        raise ValueError(f"masks_56 形状应为 (T, N_obj, 56, 56)，实得 {masks_56.shape}")
    T = masks_56.shape[0]
    if step < SLOT_STRIDE or step + ACTION_HORIZON >= T:
        raise IndexError(f"step={step} 越界（需要 end={step + ACTION_HORIZON} < T={T}）")
    slots = []
    for j in range(1, FUTURE_SLOTS + 1):
        start_f = step + SLOT_STRIDE * (j - 1) + 1
        end_f = step + SLOT_STRIDE * j + 1
        slots.append(masks_56[start_f:end_f].max(axis=(0, 1)))
    arr = np.stack(slots, axis=0).astype(np.float32) / 255.0
    pooled = F.avg_pool2d(torch.from_numpy(arr).unsqueeze(1), kernel_size=4, stride=4).squeeze(1)
    return pooled[:, :, :13].clamp(0.0, 1.0)


def pool_task_roi_to_14x13_cold(masks_56: np.ndarray) -> torch.Tensor:
    """将 t=0 冷启动样本未来 4 槽（帧 0..15）的任务目标掩码汇聚至 (4, 14, 13)。"""
    if masks_56.ndim != 4 or masks_56.shape[2:] != (56, 56):
        raise ValueError(f"masks_56 形状应为 (T, N_obj, 56, 56)，实得 {masks_56.shape}")
    if masks_56.shape[0] < ACTION_HORIZON:
        raise IndexError(f"masks_56 长度 {masks_56.shape[0]} < {ACTION_HORIZON}")
    slots = [
        masks_56[SLOT_STRIDE * j:SLOT_STRIDE * (j + 1)].max(axis=(0, 1))
        for j in range(FUTURE_SLOTS)
    ]
    arr = np.stack(slots, axis=0).astype(np.float32) / 255.0
    pooled = F.avg_pool2d(torch.from_numpy(arr).unsqueeze(1), kernel_size=4, stride=4).squeeze(1)
    return pooled[:, :, :13].clamp(0.0, 1.0)


POINT_SOURCE_TO_ID = {
    "body_origin": 0,
    "surface_dt_center": 1,
}


def load_motion_gt_index(
    motion_gt_pt: Path,
    max_objects: int = 4,
) -> tuple[dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]], dict[str, Any]]:
    """加载多物体全 4 相位自由段位移 GT，按 (item_id, step) -> 物体列表索引（严禁单值覆盖）。"""
    resolved = Path(motion_gt_pt).resolve(strict=True)
    gt = torch.load(resolved, map_location="cpu", weights_only=False)
    gt_duv = gt["gt_duv"].numpy().astype(np.float32)  # (M, 4, 2)
    gt_mask = gt["gt_mask"].numpy().astype(np.float32)  # (M, 4)
    meta = gt["meta"]
    index: dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {}
    max_seen = 0
    by_ps: Counter[str] = Counter()
    valid_slots = 0
    for i, m in enumerate(meta):
        key = (str(m["item_id"]), int(m["step"]))
        uv = np.asarray(m["anchor_uv224"], dtype=np.float32)
        ps_name = str(m["point_source"])
        if ps_name not in POINT_SOURCE_TO_ID:
            raise ValueError(f"未知 point_source={ps_name!r}，允许：{sorted(POINT_SOURCE_TO_ID)}")
        ps_id = POINT_SOURCE_TO_ID[ps_name]
        lst = index.setdefault(key, [])
        lst.append((uv, gt_duv[i], gt_mask[i], ps_id))
        if len(lst) > max_seen:
            max_seen = len(lst)
        by_ps[ps_name] += 1
        valid_slots += int(gt_mask[i].sum())
    if max_seen > int(max_objects):
        raise ValueError(f"同一 (item_id, step) 最大物体数 {max_seen} > motion_max_objects={max_objects}")
    summary = {
        "path": str(resolved),
        "rows": len(meta),
        "unique_item_steps": len(index),
        "max_objects_per_step": max_seen,
        "max_objects_cap": int(max_objects),
        "valid_slots_total": valid_slots,
        "by_point_source": dict(sorted(by_ps.items())),
    }
    return index, summary


def make_empty_motion_targets(max_objects: int) -> dict[str, torch.Tensor]:
    n = int(max_objects)
    return {
        "motion_uv224": torch.zeros((n, 2), dtype=torch.float32),
        "motion_gt_duv": torch.zeros((n, FUTURE_SLOTS, 2), dtype=torch.float32),
        "motion_gt_mask": torch.zeros((n, FUTURE_SLOTS), dtype=torch.float32),
        "motion_point_source": torch.full((n,), -1, dtype=torch.long),
    }


def pack_motion_targets(
    entries: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] | None,
    max_objects: int,
) -> dict[str, torch.Tensor]:
    out = make_empty_motion_targets(max_objects)
    if not entries:
        return out
    if len(entries) > int(max_objects):
        raise ValueError(f"物体列表长度 {len(entries)} > motion_max_objects={max_objects}")
    for j, (uv, duv, m, ps_id) in enumerate(entries):
        out["motion_uv224"][j] = torch.from_numpy(uv)
        out["motion_gt_duv"][j] = torch.from_numpy(duv)
        out["motion_gt_mask"][j] = torch.from_numpy(m)
        out["motion_point_source"][j] = int(ps_id)
    return out


class E023SlowDataset(Dataset):
    """E023 慢环训练/验证数据集：严格按 split_v1 JSONL 真实路径读取，保留全部样本与原有权重。"""

    def __init__(
        self,
        train_jsonl: Path = DEFAULT_TRAIN_JSONL,
        val_jsonl: Path = DEFAULT_VAL_JSONL,
        text_root: Path = DEFAULT_TEXT_ROOT,
        stats_path: Path = DYNAMIC_STATS,
        *,
        split: str = "train",
        suites: tuple[str, ...] = SUITES,
        history_offsets: tuple[int, int, int] = (2, 1, 0),
        sample_stride: int = 1,
        bodypos_fix_roi_dir: Path = BODYPOS_FIX_ROI_DIR,
        require_flow_provenance: bool = False,
        expected_f1_checkpoint: Path | None = None,
        expected_f1_status: str = F1_STATUS_ORIGINAL_E022,
        coldstart_dir: Path | None = None,
        mask_action_loss: bool = False,
        motion_gt_pt: Path | None = None,
        motion_max_objects: int = 4,
    ):
        if sample_stride not in (1, SLOT_STRIDE):
            raise ValueError(f"仅支持 sample_stride in (1, 4)，实得 {sample_stride}")
        if require_flow_provenance and expected_f1_checkpoint is None:
            raise ValueError("启用 require_flow_provenance=True 时必须显式指定 expected_f1_checkpoint。")
        self.text_root = Path(text_root)
        self.history_offsets = torch.tensor(history_offsets)
        self.sample_stride = int(sample_stride)
        self.split = split
        self.train_jsonl = Path(train_jsonl).resolve(strict=True)
        self.val_jsonl = Path(val_jsonl).resolve(strict=True)
        self.require_flow_provenance = bool(require_flow_provenance)
        self.expected_f1_checkpoint = Path(expected_f1_checkpoint).resolve() if expected_f1_checkpoint is not None else None
        self.expected_f1_status = str(expected_f1_status)
        self.coldstart_dir = Path(coldstart_dir).resolve(strict=True) if coldstart_dir is not None else None
        self.mask_action_loss = bool(mask_action_loss)
        self.motion_max_objects = int(motion_max_objects)
        if motion_gt_pt is not None:
            self.motion_gt_index, self.motion_gt_summary = load_motion_gt_index(
                Path(motion_gt_pt), max_objects=self.motion_max_objects
            )
        else:
            self.motion_gt_index = None
            self.motion_gt_summary = None

        self.episodes, self.split_audit = load_split_v1_rows(
            self.train_jsonl,
            self.val_jsonl,
            split=split,
            suites=suites,
            bodypos_fix_roi_dir=bodypos_fix_roi_dir,
        )
        if self.coldstart_dir is not None:
            missing_cs = [
                e["item_id"] for e in self.episodes
                if not (self.coldstart_dir / e["suite"] / f"{e['item_id']}.pt").is_file()
            ]
            if missing_cs:
                raise FileNotFoundError(f"coldstart_dir 缺少 {len(missing_cs)} 条 {split} 缓存：{missing_cs[:5]}")
        if self.require_flow_provenance:
            for e in self.episodes:
                obj = torch.load(e["fl14"], map_location="cpu", weights_only=True)
                validate_flow14_provenance(
                    obj,
                    e["fl14"],
                    expected_f1_checkpoint=self.expected_f1_checkpoint,
                    expected_f1_status=self.expected_f1_status,
                )
        self.ends: list[int] = []
        num_samples = 0
        for e in self.episodes:
            windows = len(range(SLOT_STRIDE, e["steps"] - ACTION_HORIZON, self.sample_stride))
            num_samples += windows
            self.ends.append(num_samples)

        stats = load_dataset_stats_from_json(str(Path(stats_path).resolve(strict=True)))
        shapes = {key: [{"key": "default"}] for key in ("action", "state")}
        normalizer = LinearNormalizer(shapes, False, "min/max", None, stats)
        self.action_normalizer = normalizer.normalizers["action"]["default"]
        self.state_normalizer = normalizer.normalizers["state"]["default"]

    def split_summary(self) -> dict[str, Any]:
        dup_eps = [e for e in self.episodes if e["duplicate_cluster_id"] is not None]
        dup_wins = sum(e["windows_stride1"] for e in dup_eps)
        total_wins_s1 = sum(e["windows_stride1"] for e in self.episodes)
        return {
            "split": self.split,
            "episodes": len(self.episodes),
            "windows": self.ends[-1],
            "sample_stride": self.sample_stride,
            "source_groups": len({e["source_group"] for e in self.episodes}),
            "bodypos_fix_count": sum(e["roi_fixed_body_pos"] for e in self.episodes),
            "duplicate_cluster_episodes": len(dup_eps),
            "duplicate_cluster_windows_stride1": dup_wins,
            "duplicate_cluster_window_ratio_stride1": dup_wins / max(total_wins_s1, 1),
            "by_suite": dict(sorted(Counter(e["suite"] for e in self.episodes).items())),
            "by_subset": dict(sorted(Counter(e["subset"] for e in self.episodes).items())),
            "flow14_parent_dirs": dict(sorted(Counter(str(e["fl14"].parents[2]) for e in self.episodes).items())),
            "flow_provenance_verified": self.require_flow_provenance,
            "split_audit": self.split_audit,
        }

    def __len__(self) -> int:
        return self.ends[-1]

    @lru_cache(maxsize=256)
    def _load_npz(self, episode_idx: int) -> dict[str, Any]:
        e = self.episodes[episode_idx]
        T = e["steps"]
        with np.load(e["roi_npz"], allow_pickle=False) as d:
            proprio = np.asarray(d["proprio"], dtype=np.float32)
            next_actions = np.asarray(d["next_actions"], dtype=np.float32)
            masks = np.asarray(d["masks"], dtype=np.uint8)
            language = str(d["language"])
            demo_key = str(d["demo_key"])
        if proprio.shape != (T, 8):
            raise ValueError(f"{e['item_id']} proprio 形状异常：{proprio.shape} != ({T}, 8)")
        if next_actions.shape != (T - 1, 7):
            raise ValueError(f"{e['item_id']} next_actions 形状异常：{next_actions.shape} != ({T - 1}, 7)")
        if masks.ndim != 4 or masks.shape[0] != T or masks.shape[2:] != (56, 56):
            raise ValueError(f"{e['item_id']} masks 形状异常：{masks.shape}")
        if not np.isfinite(proprio).all() or not np.isfinite(next_actions).all():
            raise ValueError(f"{e['item_id']} proprio/next_actions 存在非有限值。")
        uniq_grip = np.unique(next_actions[:, 6])
        if not np.isin(uniq_grip, [0.0, 1.0]).all():
            raise ValueError(f"{e['item_id']} next_actions 夹爪取值非法（期望 0/1）：{uniq_grip}")
        return {
            "proprio": torch.from_numpy(proprio),
            "next_actions": torch.from_numpy(next_actions),
            "masks": masks,
            "language": language,
            "demo_key": demo_key,
        }

    @lru_cache(maxsize=256)
    def _load_latents0(self, episode_idx: int) -> torch.Tensor:
        e = self.episodes[episode_idx]
        obj = torch.load(e["lat0"], map_location="cpu", weights_only=True)
        expected = torch.arange(SLOT_STRIDE, e["steps"], SLOT_STRIDE)
        if obj["num_frames"] != e["steps"] or not torch.equal(obj["frame_indices"], expected):
            raise ValueError(f"{e['lat0']} 潜槽帧索引未对齐。")
        return obj["latents"]

    @lru_cache(maxsize=256)
    def _load_shifted(self, episode_idx: int) -> dict[int, dict[str, torch.Tensor]]:
        e = self.episodes[episode_idx]
        obj = torch.load(e["latp"], map_location="cpu", weights_only=True)
        if obj["num_frames"] != e["steps"] or set(obj["phases"]) != {1, 2, 3}:
            raise ValueError(f"{e['latp']} 相移潜槽不完整。")
        for offset, phase in obj["phases"].items():
            expected = torch.arange(offset + SLOT_STRIDE, e["steps"], SLOT_STRIDE)
            if not torch.equal(phase["frame_indices"], expected) or phase["latents"].shape != (len(expected), 48, 14, 28):
                raise ValueError(f"{e['latp']} 相位 {offset} 潜槽未对齐。")
        return obj["phases"]

    @lru_cache(maxsize=256)
    def _load_opening(self, episode_idx: int) -> torch.Tensor:
        e = self.episodes[episode_idx]
        obj = torch.load(e["lat_open"], map_location="cpu", weights_only=True, mmap=True)
        expected = torch.arange(SLOT_STRIDE, dtype=torch.long)
        if int(obj["num_frames"]) != e["steps"] or not torch.equal(obj["frame_indices"], expected):
            raise ValueError(f"{e['lat_open']} 开局 0..3 潜槽帧索引未对齐。")
        lat = obj["latents"]
        if lat.shape != (SLOT_STRIDE, 48, 14, 28):
            raise ValueError(f"{e['lat_open']} 开局 0..3 潜槽形状异常：{lat.shape}")
        return lat

    @lru_cache(maxsize=256)
    def _load_flow14(self, episode_idx: int) -> torch.Tensor:
        e = self.episodes[episode_idx]
        obj = torch.load(e["fl14"], map_location="cpu", weights_only=True)
        exo = obj["exo_14"]
        if obj["num_frames"] != e["steps"] or exo.shape != (e["steps"] - SLOT_STRIDE, 2, 14, 14) or exo.dtype != torch.float16:
            raise ValueError(f"{e['fl14']} exo_14 形状或类型异常：{exo.shape}, {exo.dtype}")
        return exo

    @lru_cache(maxsize=64)
    def _load_context(self, language: str) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = DEFAULT_PROMPT.format(task=language)
        filename = f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()}.t5_len128.wan22ti2v5b.pt"
        path = self.text_root / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少 T5 文本缓存：{path}（task={language}）")
        encoded = torch.load(path, map_location="cpu", weights_only=True)
        mask = encoded["mask"].bool()
        return encoded["context"].masked_fill(~mask.unsqueeze(1), 0), torch.ones_like(mask)

    @lru_cache(maxsize=256)
    def _load_coldstart(self, episode_idx: int) -> dict[str, Any]:
        if self.coldstart_dir is None:
            raise RuntimeError("未配置 coldstart_dir，无法读取 t=0 冷启动缓存。")
        e = self.episodes[episode_idx]
        p = self.coldstart_dir / e["suite"] / f"{e['item_id']}.pt"
        obj = torch.load(p, map_location="cpu", weights_only=True)
        if obj.get("item_id") != e["item_id"] or obj.get("suite") != e["suite"] or obj.get("split") not in ("train", "val"):
            raise ValueError(f"{p} 元信息与清单不符：{obj.get('item_id')}/{obj.get('suite')}/{obj.get('split')} != {e['split']}")
        slot = obj["slot_cold"]
        fut = obj["fut_cold"]
        pr = obj["proprio_init"]
        act = obj["actions_0_15"]
        if slot.shape != (48, 14, 28) or fut.shape != (FUTURE_SLOTS, 48, 14, 28):
            raise ValueError(f"{p} 潜槽形状异常：{slot.shape}, {fut.shape}")
        if pr.shape != (8,) or act.shape != (ACTION_HORIZON, 7):
            raise ValueError(f"{p} 本体或动作形状异常：{pr.shape}, {act.shape}")
        if not torch.isfinite(slot).all() or not torch.isfinite(fut).all() or not torch.isfinite(pr).all() or not torch.isfinite(act).all():
            raise ValueError(f"{p} 存在非有限值。")
        uniq_g = torch.unique(act[:, 6])
        if not torch.isin(uniq_g, torch.tensor([0.0, 1.0], dtype=act.dtype)).all():
            raise ValueError(f"{p} actions_0_15 夹爪取值非法（期望 0/1）：{uniq_g}")
        return obj

    def get_coldstart_item(self, episode_idx: int) -> dict[str, Any]:
        """构造与 eval_orig 首拍完全对齐的 t=0 冷启动样本（[slot_cold]*3、gq~0.02、exo_hist=0、actions[0:16]）。"""
        npz = self._load_npz(episode_idx)
        cs = self._load_coldstart(episode_idx)
        history = cs["slot_cold"].unsqueeze(1).expand(48, len(self.history_offsets), 14, 28).contiguous()
        future = cs["fut_cold"].transpose(0, 1).contiguous()
        raw_action = cs["actions_0_15"]
        action_norm = self.action_normalizer.forward(raw_action).clamp(-1.0, 1.0)
        proprio_raw = cs["proprio_init"]
        proprio_norm = self.state_normalizer.forward(proprio_raw)
        zeros_hist = torch.zeros((3, 2, 14, 14), dtype=torch.float16)
        zeros_fut = torch.zeros((FUTURE_SLOTS, 2, 14, 14), dtype=torch.float16)
        context, context_mask = self._load_context(npz["language"])
        return {
            "history": history,
            "future": future,
            "action": action_norm,
            "action_raw": raw_action,
            "proprio": proprio_norm,
            "proprio_raw": proprio_raw,
            "context": context,
            "context_mask": context_mask,
            "exo_hist": zeros_hist,
            "exo_fut": zeros_fut,
            "exo_fut_next": zeros_fut.clone(),
            "exo_fut_next_valid": torch.zeros(FUTURE_SLOTS, dtype=torch.bool),
            "task_roi_fut": pool_task_roi_to_14x13_cold(npz["masks"]),
            "action_loss_mask": torch.tensor(1.0, dtype=torch.float32),
            "episode_index": episode_idx,
            "control_step": 0,
            **(make_empty_motion_targets(self.motion_max_objects) if self.motion_gt_index is not None else {}),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_idx = bisect_right(self.ends, index)
        first_index = self.ends[episode_idx - 1] if episode_idx else 0
        step = SLOT_STRIDE + self.sample_stride * (index - first_index)
        slot, offset = divmod(step - SLOT_STRIDE, SLOT_STRIDE)

        npz = self._load_npz(episode_idx)
        latents = self._load_shifted(episode_idx)[offset]["latents"] if offset else self._load_latents0(episode_idx)
        history = latents[(slot - self.history_offsets).clamp_min(0)].transpose(0, 1)
        future = latents[slot + 1:slot + 1 + FUTURE_SLOTS].transpose(0, 1)

        raw_action = npz["next_actions"][step:step + ACTION_HORIZON]
        if raw_action.shape != (ACTION_HORIZON, 7):
            raise RuntimeError(f"窗口动作形状异常：{raw_action.shape}")
        action_norm = self.action_normalizer.forward(raw_action).clamp(-1.0, 1.0)
        proprio_raw = npz["proprio"][step]
        proprio_norm = self.state_normalizer.forward(proprio_raw)

        if self.load_exo:
            exo_in = self._load_flow14(episode_idx)
            exo_hist = build_causal_3slot_exo(exo_in, step)
            max_idx = exo_in.shape[0] - 1
            raw_fut = [step + SLOT_STRIDE * (k - 1) for k in range(1, FUTURE_SLOTS + 1)]
            raw_fut_next = [step + SLOT_STRIDE * k for k in range(1, FUTURE_SLOTS + 1)]
            exo_fut = exo_in[[min(max(i, 0), max_idx) for i in raw_fut]]
            exo_fut_next = exo_in[[min(max(i, 0), max_idx) for i in raw_fut_next]]
            exo_fut_next_valid = torch.tensor([0 <= i <= max_idx for i in raw_fut_next], dtype=torch.bool)
        else:
            exo_hist = torch.zeros((3, 2, 14, 14), dtype=torch.float16)
            exo_fut = torch.zeros((FUTURE_SLOTS, 2, 14, 14), dtype=torch.float16)
            exo_fut_next = torch.zeros((FUTURE_SLOTS, 2, 14, 14), dtype=torch.float16)
            exo_fut_next_valid = torch.zeros((FUTURE_SLOTS,), dtype=torch.bool)

        task_roi_fut = pool_task_roi_to_14x13(npz["masks"], step)
        context, context_mask = self._load_context(npz["language"])
        mot = (
            pack_motion_targets(self.motion_gt_index.get((self.episodes[episode_idx]["item_id"], step)), self.motion_max_objects)
            if self.motion_gt_index is not None
            else {}
        )

        return {
            "history": history,
            "future": future,
            "action": action_norm,
            "action_raw": raw_action,
            "proprio": proprio_norm,
            "proprio_raw": proprio_raw,
            "context": context,
            "context_mask": context_mask,
            "exo_hist": exo_hist,
            "exo_fut": exo_fut,
            "exo_fut_next": exo_fut_next,
            "exo_fut_next_valid": exo_fut_next_valid,
            "task_roi_fut": task_roi_fut,
            "action_loss_mask": torch.tensor(
                1.0 if (self.self_action_mode == "all" or (self.self_action_mode == "t0_only" and step == 0)) else 0.0,
                dtype=torch.float32,
            ),
            "episode_index": episode_idx,
            "control_step": step,
            **mot,
        }


class E023Official1800Dataset(Dataset):
    """官方 1,800 条规范动态集（全量无 val 切分）：提供多源动作与基础视频监督，task_roi_fut 置零。"""

    def __init__(
        self,
        dataset_root: Path = DEFAULT_OFFICIAL_ROOT,
        latent_root: Path = DEFAULT_OFFICIAL_LATENTS_ROOT,
        flow14_root: Path = DEFAULT_OFFICIAL_FLOW14_ROOT,
        text_root: Path = DEFAULT_TEXT_ROOT,
        stats_path: Path = DYNAMIC_STATS,
        *,
        suites: tuple[str, ...] = SUITES,
        history_offsets: tuple[int, int, int] = (2, 1, 0),
        sample_stride: int = 1,
        require_flow_provenance: bool = False,
        expected_f1_checkpoint: Path | None = None,
        expected_f1_status: str = F1_STATUS_ORIGINAL_E022,
        include_empty_motion: bool = False,
        motion_max_objects: int = 4,
        load_exo: bool = True,
        include_opening_0to3: bool = False,
        opening_root: Path | None = None,
    ):
        if sample_stride not in (1, SLOT_STRIDE):
            raise ValueError(f"仅支持 sample_stride in (1, 4)，实得 {sample_stride}")
        self.load_exo = bool(load_exo)
        self.include_opening_0to3 = bool(include_opening_0to3)
        if require_flow_provenance and not self.load_exo:
            require_flow_provenance = False
        if require_flow_provenance and expected_f1_checkpoint is None:
            raise ValueError("启用 require_flow_provenance=True 时必须显式指定 expected_f1_checkpoint。")
        self.dataset_root = Path(dataset_root).resolve(strict=True)
        self.latent_root = Path(latent_root).resolve(strict=True)
        self.phase_root = self.latent_root.parent / "latents_phases"
        self.opening_root = (
            (Path(opening_root) if opening_root is not None else DEFAULT_OFFICIAL_OPENING_ROOT).resolve(strict=True)
            if self.include_opening_0to3
            else None
        )
        self.flow14_root = Path(flow14_root).resolve(strict=True) if self.load_exo else Path(flow14_root)
        self.text_root = Path(text_root).resolve(strict=True)
        self.history_offsets = torch.tensor(history_offsets)
        self.sample_stride = int(sample_stride)
        self.require_flow_provenance = bool(require_flow_provenance)
        self.expected_f1_checkpoint = Path(expected_f1_checkpoint).resolve() if expected_f1_checkpoint is not None else None
        self.expected_f1_status = str(expected_f1_status)
        self.include_empty_motion = bool(include_empty_motion)
        self.motion_max_objects = int(motion_max_objects)

        self.episodes: list[dict[str, Any]] = []
        self.ends: list[int] = []
        num_samples = 0
        for suite in suites:
            suite_dir = self.dataset_root / suite
            info = json.loads((suite_dir / "meta/info.json").read_text(encoding="utf-8"))
            rows = [json.loads(line) for line in (suite_dir / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            rows.sort(key=lambda item: int(item["episode_index"]))
            for row in rows:
                ep_idx = int(row["episode_index"])
                steps = int(row["length"])
                start_step = 0 if self.include_opening_0to3 else SLOT_STRIDE
                windows = len(range(start_step, steps - ACTION_HORIZON, self.sample_stride))
                if windows <= 0:
                    raise ValueError(f"{suite}/{ep_idx} 不足以生成一个 16 步动作窗口（steps={steps}）。")
                data_path = suite_dir / info["data_path"].format(
                    episode_chunk=ep_idx // int(info["chunks_size"]),
                    episode_index=ep_idx,
                )
                lat0 = self.latent_root / suite / f"episode_{ep_idx:06d}.pt"
                latp = self.phase_root / suite / f"episode_{ep_idx:06d}.pt"
                lat_open = (self.opening_root / suite / f"episode_{ep_idx:06d}.pt") if self.include_opening_0to3 else None
                fl14 = self.flow14_root / suite / f"episode_{ep_idx:06d}.pt"
                reqs = (("data_path", data_path), ("lat0", lat0)) + ((("fl14", fl14),) if self.load_exo else ())
                if lat_open is not None:
                    reqs = reqs + (("lat_open", lat_open),)
                for key_name, req in reqs:
                    if not req.is_file():
                        raise FileNotFoundError(f"official {suite}/{ep_idx} 缺少 {key_name}：{req}")
                if self.sample_stride == 1 and not latp.is_file():
                    raise FileNotFoundError(f"official {suite}/{ep_idx} 缺少 latp：{latp}")
                if self.require_flow_provenance:
                    obj = torch.load(fl14, map_location="cpu", weights_only=True)
                    validate_flow14_provenance(
                        obj,
                        fl14,
                        expected_f1_checkpoint=self.expected_f1_checkpoint,
                        expected_f1_status=self.expected_f1_status,
                    )
                self.episodes.append({
                    "suite": suite,
                    "episode_index": ep_idx,
                    "steps": steps,
                    "language": str(row["tasks"][0]),
                    "data_path": data_path,
                    "lat0": lat0,
                    "latp": latp,
                    "lat_open": lat_open,
                    "fl14": fl14,
                })
                num_samples += windows
                self.ends.append(num_samples)
        if not self.episodes:
            raise RuntimeError(f"E023Official1800Dataset 未加载到任何轨迹：{self.dataset_root}")

        stats = load_dataset_stats_from_json(str(Path(stats_path).resolve(strict=True)))
        shapes = {key: [{"key": "default"}] for key in ("action", "state")}
        normalizer = LinearNormalizer(shapes, False, "min/max", None, stats)
        self.action_normalizer = normalizer.normalizers["action"]["default"]
        self.state_normalizer = normalizer.normalizers["state"]["default"]

    def summary(self) -> dict[str, Any]:
        return {
            "episodes": len(self.episodes),
            "windows": self.ends[-1],
            "sample_stride": self.sample_stride,
            "by_suite": dict(sorted(Counter(e["suite"] for e in self.episodes).items())),
            "flow_provenance_verified": self.require_flow_provenance,
            "dataset_root": str(self.dataset_root),
            "latent_root": str(self.latent_root),
            "include_opening_0to3": self.include_opening_0to3,
            "opening_root": (str(self.opening_root) if self.opening_root is not None else None),
            "flow14_root": str(self.flow14_root),
        }

    def __len__(self) -> int:
        return self.ends[-1]

    @lru_cache(maxsize=256)
    def _load_episode(self, episode_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.episodes[episode_idx]
        T = e["steps"]
        tbl = parquet.read_table(e["data_path"], columns=["frame_index", "action", "observation.state"])
        if tbl["frame_index"].to_pylist() != list(range(T)):
            raise ValueError(f"{e['data_path']} 控制步不连续或帧数不匹配。")
        actions = torch.tensor(tbl["action"].to_pylist(), dtype=torch.float32)
        states = torch.tensor(tbl["observation.state"].to_pylist(), dtype=torch.float32)
        if actions.shape != (T, 7) or states.shape != (T, 8):
            raise ValueError(f"{e['data_path']} 形状异常：actions={actions.shape}, states={states.shape}")
        if not torch.isfinite(actions).all() or not torch.isfinite(states).all():
            raise ValueError(f"{e['data_path']} 存在非有限动作或本体状态。")
        if (actions[:, 6] < 0.0).any() or (actions[:, 6] > 1.0).any():
            raise ValueError(
                f"{e['data_path']} 夹爪取值越界（期望 [0, 1]）：min={actions[:, 6].min().item():.4f}, max={actions[:, 6].max().item():.4f}"
            )
        enc = torch.load(e["lat0"], map_location="cpu", weights_only=True, mmap=True)
        expected = torch.arange(SLOT_STRIDE, T, SLOT_STRIDE)
        if enc["num_frames"] != T or not torch.equal(enc["frame_indices"], expected):
            raise ValueError(f"{e['lat0']} 潜槽帧索引未对齐。")
        return actions, states, enc["latents"]

    @lru_cache(maxsize=256)
    def _load_shifted(self, episode_idx: int) -> dict[int, dict[str, torch.Tensor]]:
        e = self.episodes[episode_idx]
        obj = torch.load(e["latp"], map_location="cpu", weights_only=True, mmap=True)
        if obj["num_frames"] != e["steps"] or set(obj["phases"]) != {1, 2, 3}:
            raise ValueError(f"{e['latp']} 相移潜槽不完整。")
        for offset, phase in obj["phases"].items():
            expected = torch.arange(offset + SLOT_STRIDE, e["steps"], SLOT_STRIDE)
            if not torch.equal(phase["frame_indices"], expected) or phase["latents"].shape != (len(expected), 48, 14, 28):
                raise ValueError(f"{e['latp']} 相位 {offset} 潜槽未对齐。")
        return obj["phases"]

    @lru_cache(maxsize=256)
    def _load_opening(self, episode_idx: int) -> torch.Tensor:
        e = self.episodes[episode_idx]
        obj = torch.load(e["lat_open"], map_location="cpu", weights_only=True, mmap=True)
        expected = torch.arange(SLOT_STRIDE, dtype=torch.long)
        if int(obj["num_frames"]) != e["steps"] or not torch.equal(obj["frame_indices"], expected):
            raise ValueError(f"{e['lat_open']} 开局 0..3 潜槽帧索引未对齐。")
        lat = obj["latents"]
        if lat.shape != (SLOT_STRIDE, 48, 14, 28):
            raise ValueError(f"{e['lat_open']} 开局 0..3 潜槽形状异常：{lat.shape}")
        return lat

    @lru_cache(maxsize=256)
    def _load_flow14(self, episode_idx: int) -> torch.Tensor:
        e = self.episodes[episode_idx]
        obj = torch.load(e["fl14"], map_location="cpu", weights_only=True)
        exo = obj["exo_14"]
        if obj["num_frames"] != e["steps"] or exo.shape != (e["steps"] - SLOT_STRIDE, 2, 14, 14) or exo.dtype != torch.float16:
            raise ValueError(f"{e['fl14']} exo_14 形状或类型异常：{exo.shape}, {exo.dtype}")
        return exo

    @lru_cache(maxsize=64)
    def _load_context(self, language: str) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = DEFAULT_PROMPT.format(task=language)
        filename = f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()}.t5_len128.wan22ti2v5b.pt"
        path = self.text_root / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少 T5 文本缓存：{path}（task={language}）")
        encoded = torch.load(path, map_location="cpu", weights_only=True)
        mask = encoded["mask"].bool()
        return encoded["context"].masked_fill(~mask.unsqueeze(1), 0), torch.ones_like(mask)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_idx = bisect_right(self.ends, index)
        first_index = self.ends[episode_idx - 1] if episode_idx else 0
        actions, states, latents = self._load_episode(episode_idx)
        if self.include_opening_0to3:
            step = self.sample_stride * (index - first_index)
            slot, offset = divmod(step, SLOT_STRIDE)
            if offset:
                latents = self._load_shifted(episode_idx)[offset]["latents"]
            open_slot = self._load_opening(episode_idx)[offset : offset + 1]
            latents = torch.cat((open_slot, latents), dim=0)
            # 严格对齐自采统一读取器与线上 StreamingWanVAE 主缓存：
            # slot==0 (step in 0..3) 取 3 份首帧复制槽 [0,0,0]；
            # slot>=1 (step>=4) 强制 clamp_min(1)，绝不把索引 0 的复制首帧混入 step>=4 历史。
            if slot == 0:
                hist_idxs = torch.zeros_like(self.history_offsets)
            else:
                hist_idxs = (slot - self.history_offsets).clamp_min(1)
            history = latents[hist_idxs].transpose(0, 1)
        else:
            step = SLOT_STRIDE + self.sample_stride * (index - first_index)
            slot, offset = divmod(step - SLOT_STRIDE, SLOT_STRIDE)
            if offset:
                latents = self._load_shifted(episode_idx)[offset]["latents"]
            history = latents[(slot - self.history_offsets).clamp_min(0)].transpose(0, 1)
        future = latents[slot + 1:slot + 1 + FUTURE_SLOTS].transpose(0, 1)
        if future.shape[1] != FUTURE_SLOTS:
            raise RuntimeError(f"official ep={episode_idx} step={step} (slot={slot}, offset={offset}): future shape {future.shape}")

        # 官方 Parquet 第 t 行存 (obs_after[t], a[t])，a[t] 已在 obs_after[t] 之前执行完毕；
        # 与 E023SlowDataset 的 next_actions[step:step+16] 统一，从 obs_after[step] 出发的下一步动作是 actions[step+1:step+1+16]。
        if step + 1 + ACTION_HORIZON > actions.shape[0]:
            raise IndexError(
                f"official window step={step} 越界：需要 {step + 1 + ACTION_HORIZON} <= T={actions.shape[0]}"
            )
        raw_action = actions[step + 1:step + 1 + ACTION_HORIZON]
        if raw_action.shape != (ACTION_HORIZON, 7):
            raise RuntimeError(f"窗口动作形状异常：{raw_action.shape}")
        action_norm = self.action_normalizer.forward(raw_action).clamp(-1.0, 1.0)
        proprio_raw = states[step]
        proprio_norm = self.state_normalizer.forward(proprio_raw)

        if self.load_exo:
            exo_in = self._load_flow14(episode_idx)
            exo_hist = build_causal_3slot_exo(exo_in, step)
            max_idx = exo_in.shape[0] - 1
            raw_fut = [step + SLOT_STRIDE * (k - 1) for k in range(1, FUTURE_SLOTS + 1)]
            raw_fut_next = [step + SLOT_STRIDE * k for k in range(1, FUTURE_SLOTS + 1)]
            exo_fut = exo_in[[min(max(i, 0), max_idx) for i in raw_fut]]
            exo_fut_next = exo_in[[min(max(i, 0), max_idx) for i in raw_fut_next]]
            exo_fut_next_valid = torch.tensor([0 <= i <= max_idx for i in raw_fut_next], dtype=torch.bool)
        else:
            exo_hist = torch.zeros((3, 2, 14, 14), dtype=torch.float16)
            exo_fut = torch.zeros((FUTURE_SLOTS, 2, 14, 14), dtype=torch.float16)
            exo_fut_next = torch.zeros((FUTURE_SLOTS, 2, 14, 14), dtype=torch.float16)
            exo_fut_next_valid = torch.zeros((FUTURE_SLOTS,), dtype=torch.bool)

        context, context_mask = self._load_context(self.episodes[episode_idx]["language"])
        return {
            "history": history,
            "future": future,
            "action": action_norm,
            "action_raw": raw_action,
            "proprio": proprio_norm,
            "proprio_raw": proprio_raw,
            "context": context,
            "context_mask": context_mask,
            "exo_hist": exo_hist,
            "exo_fut": exo_fut,
            "exo_fut_next": exo_fut_next,
            "exo_fut_next_valid": exo_fut_next_valid,
            "task_roi_fut": torch.zeros((FUTURE_SLOTS, 14, 13), dtype=torch.float32),
            "action_loss_mask": torch.tensor(1.0, dtype=torch.float32),
            "episode_index": episode_idx,
            "control_step": step,
            **(make_empty_motion_targets(self.motion_max_objects) if self.include_empty_motion else {}),
        }



def pool_task_roi_unified_to_14x13(masks_all: np.ndarray, step: int) -> torch.Tensor:
    """将统一时间轴 x[0..T] 的未来 4 槽任务目标掩码汇聚至 (4, 14, 13) 的 [0, 1] 权重。

    masks_all: (T+1, N_obj, 56, 56) uint8，索引 0 为全零占位，索引 1..T 为 masks_after[0..T-1]。
    对任意决策步 step in [0, T-16]，未来第 j 槽 (j=1..4) 覆盖索引 [step + 4*(j-1) + 1 .. step + 4*j]。
    保留 /255 归一化、4x4 平均池化与裁去拼缝列 13，彻底消除 _cold 特判分支。
    """
    if masks_all.ndim != 4 or masks_all.shape[2:] != (56, 56):
        raise ValueError(f"masks_all 形状应为 (T+1, N_obj, 56, 56)，实得 {masks_all.shape}")
    N = masks_all.shape[0]  # T + 1
    if step < 0 or step + ACTION_HORIZON >= N:
        raise IndexError(f"step={step} 越界（需要 0 <= step 且 step + {ACTION_HORIZON} < N={N}）")
    slots = []
    for j in range(1, FUTURE_SLOTS + 1):
        start_f = step + SLOT_STRIDE * (j - 1) + 1
        end_f = step + SLOT_STRIDE * j + 1
        slots.append(masks_all[start_f:end_f].max(axis=(0, 1)))
    arr = np.stack(slots, axis=0).astype(np.float32) / 255.0
    pooled = F.avg_pool2d(torch.from_numpy(arr).unsqueeze(1), kernel_size=4, stride=4).squeeze(1)
    return pooled[:, :, :13].clamp(0.0, 1.0)


class E025UnifiedSlowDataset(Dataset):
    """E025 统一决策时刻 x[0..T] 慢环数据集（零外挂冷启动池、零额外加权、全量无验证拆分）。

    窗口范围：step in range(0, T - 15, sample_stride)，即 t = 0 .. T - 16。
    统一相位索引：slot, r = divmod(step, 4)：
      - history: slot == 0 取 [0, 0, 0]；slot >= 1 取 (slot - [2, 1, 0]).clamp_min(1)
      - future:  latents[r][slot + 1 : slot + 5]（严格覆盖 x[t+1..t+16]）
      - action:  actions[t : t+16]，经 action_normalizer.forward(...).clamp(-1.0, 1.0)
      - proprio: proprio_all[t]，经 state_normalizer.forward(...)（与线上一致不单边裁剪）
      - exo_hist: build_causal_3slot_exo(exo_14, t)（t < 4 全零，t >= 4 严格因果 3 槽）
      - task_roi_fut: pool_task_roi_unified_to_14x13(masks_all, t)
    """

    def __init__(
        self,
        manifest_jsonl: Path,
        *,
        text_root: Path = DEFAULT_TEXT_ROOT,
        stats_path: Path = DYNAMIC_STATS,
        suites: tuple[str, ...] = SUITES,
        history_offsets: tuple[int, int, int] = (2, 1, 0),
        sample_stride: int = 1,
        load_exo: bool = True,
        load_roi: bool = True,
        require_flow_provenance: bool = False,
        expected_f1_checkpoint: Path | None = None,
        expected_f1_status: str = F1_STATUS_ORIGINAL_E022,
        mask_action_loss: bool = False,
        self_action_mode: str | None = None,
    ):
        if sample_stride not in (1, SLOT_STRIDE):
            raise ValueError(f"仅支持 sample_stride in (1, 4)，实得 {sample_stride}")
        if self_action_mode is None:
            resolved_act_mode = "none" if mask_action_loss else "all"
        else:
            if self_action_mode not in ("all", "t0_only", "none"):
                raise ValueError(f"不支持的 self_action_mode={self_action_mode!r}，期望 all/t0_only/none")
            if mask_action_loss and self_action_mode != "none":
                raise ValueError(f"mask_action_loss=True 与 self_action_mode={self_action_mode!r} 冲突")
            resolved_act_mode = self_action_mode
        self.manifest_path = Path(manifest_jsonl).resolve(strict=True)
        self.text_root = Path(text_root).resolve(strict=True)
        self.history_offsets = torch.tensor(history_offsets)
        self.sample_stride = int(sample_stride)
        self.load_exo = bool(load_exo)
        self.load_roi = bool(load_roi)
        self.self_action_mode = resolved_act_mode
        self.mask_action_loss = (resolved_act_mode == "none")
        if require_flow_provenance and not self.load_exo:
            require_flow_provenance = False
        if require_flow_provenance and expected_f1_checkpoint is None:
            raise ValueError("启用 require_flow_provenance=True 时必须显式指定 expected_f1_checkpoint。")
        self.require_flow_provenance = bool(require_flow_provenance)
        self.expected_f1_checkpoint = Path(expected_f1_checkpoint).resolve() if expected_f1_checkpoint is not None else None
        self.expected_f1_status = str(expected_f1_status)

        rows = _read_jsonl(self.manifest_path)
        seen_ids: set[str] = set()
        self.episodes: list[dict[str, Any]] = []
        self.ends: list[int] = []
        num_samples = 0
        for row in rows:
            suite = str(row["suite"])
            if suite not in suites:
                continue
            iid = str(row["item_id"])
            if iid in seen_ids:
                raise ValueError(f"清单存在重复 item_id：{iid}")
            seen_ids.add(iid)
            if row.get("terminal_verified") is not True:
                raise ValueError(f"{iid} 的 terminal_verified={row.get('terminal_verified')!r}，拒绝入训。")
            T = int(row["steps"])
            if T < ACTION_HORIZON:
                raise ValueError(f"{iid} steps={T} < {ACTION_HORIZON}")
            lat_p = Path(row["latents_unified_path"])
            meta_p = Path(row["meta_unified_path"])
            exo_p = Path(row["exo_14_unified_path"])
            for label, req in (("latents_unified", lat_p), ("meta_unified", meta_p)):
                if not req.is_file():
                    raise FileNotFoundError(f"{iid} 缺少 {label}：{req}")
            if self.load_exo:
                if not exo_p.is_file():
                    raise FileNotFoundError(f"{iid} 缺少 exo_14_unified：{exo_p}")
                if self.require_flow_provenance:
                    obj = torch.load(exo_p, map_location="cpu", weights_only=True)
                    validate_flow14_provenance(
                        obj,
                        exo_p,
                        expected_f1_checkpoint=self.expected_f1_checkpoint,
                        expected_f1_status=self.expected_f1_status,
                    )
            windows = len(range(0, T - ACTION_HORIZON + 1, self.sample_stride))
            ep = {
                "item_id": iid,
                "cond_key": str(row.get("cond_key", iid)),
                "suite": suite,
                "steps": T,
                "windows": windows,
                "source_group": str(row.get("source_group", "")),
                "repaired_posthoc": bool(row.get("repaired_posthoc", False)),
                "hdf5_path": str(row.get("hdf5_path", "")),
                "obs_init_path": str(row.get("obs_init_path", "")),
                "roi_path": str(row.get("roi_path", "")),
                "lat_p": lat_p,
                "meta_p": meta_p,
                "exo_p": exo_p,
            }
            self.episodes.append(ep)
            num_samples += windows
            self.ends.append(num_samples)

        if not self.episodes:
            raise RuntimeError(f"E025UnifiedSlowDataset 未加载到任何轨迹：{self.manifest_path}")

        stats = load_dataset_stats_from_json(str(Path(stats_path).resolve(strict=True)))
        shapes = {key: [{"key": "default"}] for key in ("action", "state")}
        normalizer = LinearNormalizer(shapes, False, "min/max", None, stats)
        self.action_normalizer = normalizer.normalizers["action"]["default"]
        self.state_normalizer = normalizer.normalizers["state"]["default"]

    def dataset_summary(self) -> dict[str, Any]:
        speed_wins: Counter[str] = Counter()
        for e in self.episodes:
            for tag in ("__s003__", "__s006__", "__s009__"):
                if tag in e["item_id"]:
                    speed_wins[tag.strip("_")] += e["windows"]
                    break
        total_w = self.ends[-1]
        return {
            "manifest": str(self.manifest_path),
            "episodes": len(self.episodes),
            "windows": total_w,
            "sample_stride": self.sample_stride,
            "source_groups": len({e["source_group"] for e in self.episodes if e["source_group"]}),
            "by_suite": dict(sorted(Counter(e["suite"] for e in self.episodes).items())),
            "speed_windows": dict(sorted(speed_wins.items())),
            "natural_t0_window_ratio": round(len(self.episodes) / max(total_w, 1), 6),
            "repaired_posthoc_count": sum(1 for e in self.episodes if e["repaired_posthoc"]),
            "load_exo": self.load_exo,
            "load_roi": self.load_roi,
            "self_action_mode": self.self_action_mode,
            "mask_action_loss": self.mask_action_loss,
        }

    def __len__(self) -> int:
        return self.ends[-1]

    @lru_cache(maxsize=256)
    def _load_meta(self, episode_idx: int) -> dict[str, Any]:
        e = self.episodes[episode_idx]
        T = e["steps"]
        with np.load(e["meta_p"], allow_pickle=False) as d:
            proprio_all = np.asarray(d["proprio_all"], dtype=np.float32)
            actions = np.asarray(d["actions"], dtype=np.float32)
            masks_all = np.asarray(d["masks_all"], dtype=np.uint8) if self.load_roi else None
            language = str(d["language"])
            demo_key = str(d["demo_key"])
        if proprio_all.shape != (T + 1, 8) or actions.shape != (T, 7):
            raise ValueError(f"{e['item_id']} meta 形状异常：proprio={proprio_all.shape}, actions={actions.shape}, T={T}")
        if masks_all is not None and (masks_all.ndim != 4 or masks_all.shape[0] != T + 1 or masks_all.shape[2:] != (56, 56)):
            raise ValueError(f"{e['item_id']} masks_all 形状异常：{masks_all.shape}")
        return {
            "proprio_all": torch.from_numpy(proprio_all),
            "actions": torch.from_numpy(actions),
            "masks_all": masks_all,
            "language": language,
            "demo_key": demo_key,
        }

    @lru_cache(maxsize=256)
    def _load_latents(self, episode_idx: int) -> dict[int, dict[str, torch.Tensor]]:
        obj = torch.load(self.episodes[episode_idx]["lat_p"], map_location="cpu", weights_only=True)
        return obj["phases"]

    @lru_cache(maxsize=256)
    def _load_exo14(self, episode_idx: int) -> torch.Tensor:
        obj = torch.load(self.episodes[episode_idx]["exo_p"], map_location="cpu", weights_only=True)
        return obj["exo_14"]

    @lru_cache(maxsize=128)
    def _load_context(self, language: str) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = DEFAULT_PROMPT.format(task=language)
        filename = f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()}.t5_len128.wan22ti2v5b.pt"
        path = self.text_root / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少 T5 文本缓存：{path}（task={language}）")
        encoded = torch.load(path, map_location="cpu", weights_only=True)
        mask = encoded["mask"].bool()
        return encoded["context"].masked_fill(~mask.unsqueeze(1), 0), torch.ones_like(mask)

    def get_episode_step(self, episode_idx: int, step: int) -> dict[str, Any]:
        e = self.episodes[episode_idx]
        T = e["steps"]
        if step < 0 or step > T - ACTION_HORIZON:
            raise IndexError(f"{e['item_id']}: step={step} out of [0, {T - ACTION_HORIZON}]")
        slot, r = divmod(step, SLOT_STRIDE)

        meta = self._load_meta(episode_idx)
        latents = self._load_latents(episode_idx)[r]["latents"]
        if slot == 0:
            hist_idx = torch.zeros_like(self.history_offsets)
        else:
            hist_idx = (slot - self.history_offsets).clamp_min(1)
        history = latents[hist_idx].transpose(0, 1)
        future = latents[slot + 1 : slot + 1 + FUTURE_SLOTS].transpose(0, 1)
        if future.shape[1] != FUTURE_SLOTS:
            raise RuntimeError(f"{e['item_id']} step={step} (slot={slot}, r={r}): future shape {future.shape}")

        raw_action = meta["actions"][step : step + ACTION_HORIZON]
        action_norm = self.action_normalizer.forward(raw_action).clamp(-1.0, 1.0)
        proprio_raw = meta["proprio_all"][step]
        proprio_norm = self.state_normalizer.forward(proprio_raw)

        if self.load_exo:
            exo_in = self._load_exo14(episode_idx)
            exo_hist = build_causal_3slot_exo(exo_in, step)
            max_idx = exo_in.shape[0] - 1
            raw_fut = [step + SLOT_STRIDE * (k - 1) for k in range(1, FUTURE_SLOTS + 1)]
            raw_fut_next = [step + SLOT_STRIDE * k for k in range(1, FUTURE_SLOTS + 1)]
            exo_fut = exo_in[[min(max(i, 0), max_idx) for i in raw_fut]]
            exo_fut_next = exo_in[[min(max(i, 0), max_idx) for i in raw_fut_next]]
            exo_fut_next_valid = torch.tensor([0 <= i <= max_idx for i in raw_fut_next], dtype=torch.bool)
        else:
            exo_hist = torch.zeros((3, 2, 14, 14), dtype=torch.float16)
            exo_fut = torch.zeros((FUTURE_SLOTS, 2, 14, 14), dtype=torch.float16)
            exo_fut_next = torch.zeros((FUTURE_SLOTS, 2, 14, 14), dtype=torch.float16)
            exo_fut_next_valid = torch.zeros((FUTURE_SLOTS,), dtype=torch.bool)

        if self.load_roi and meta["masks_all"] is not None:
            task_roi_fut = pool_task_roi_unified_to_14x13(meta["masks_all"], step)
        else:
            task_roi_fut = torch.zeros((FUTURE_SLOTS, 14, 13), dtype=torch.float32)

        context, context_mask = self._load_context(meta["language"])
        return {
            "history": history,
            "future": future,
            "action": action_norm,
            "action_raw": raw_action,
            "proprio": proprio_norm,
            "proprio_raw": proprio_raw,
            "context": context,
            "context_mask": context_mask,
            "exo_hist": exo_hist,
            "exo_fut": exo_fut,
            "exo_fut_next": exo_fut_next,
            "exo_fut_next_valid": exo_fut_next_valid,
            "task_roi_fut": task_roi_fut,
            "action_loss_mask": torch.tensor(
                1.0 if (self.self_action_mode == "all" or (self.self_action_mode == "t0_only" and step == 0)) else 0.0,
                dtype=torch.float32,
            ),
            "episode_index": episode_idx,
            "control_step": step,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_idx = bisect_right(self.ends, index)
        first_index = self.ends[episode_idx - 1] if episode_idx else 0
        step = self.sample_stride * (index - first_index)
        return self.get_episode_step(episode_idx, step)
