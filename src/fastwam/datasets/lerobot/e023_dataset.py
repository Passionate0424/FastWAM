"""E023 慢环数据集：统一索引三处 E023 导出目录，对齐四相位潜槽、新 F1 因果 3 槽流、动作后下一动作与未来任务 ROI。"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .e006_dataset import ACTION_HORIZON, DYNAMIC_STATS, FUTURE_SLOTS, SLOT_STRIDE, SUITES
from .e020_dataset import build_causal_3slot_exo
from .robot_video_dataset import DEFAULT_PROMPT
from .utils.normalizer import LinearNormalizer, load_dataset_stats_from_json

DEFAULT_E023_RUN_ROOT = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E023-forward-dynamic-collection"
DEFAULT_TEXT_ROOT = Path.home() / "project/VLA/LIBERO-Dynamic/runs/E006-asymmetric-dual-loop/E6.0/text-cache"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_e023_entries(
    e023_root: Path = DEFAULT_E023_RUN_ROOT,
    *,
    suites: tuple[str, ...] = SUITES,
) -> list[dict[str, Any]]:
    """汇总 E023 官方训练相位严格成功轨迹（preview597 / sync90 / new78）的统一绝对路径索引。"""
    root = Path(e023_root)
    m1 = _read_jsonl(root / "slow_data/batch01/manifest.jsonl")
    m90 = _read_jsonl(root / "sync_obs/audit90/manifest.jsonl")
    m78 = _read_jsonl(root / "sync_obs/candidate_inventory/new_official_train_matched.jsonl")
    s90 = {str(x["item_id"]) for x in m90}
    suite_set = set(suites)
    seen: set[str] = set()
    entries: list[dict[str, Any]] = []

    def _append(source: str, row: dict[str, Any], feat_root: Path, roi_npz: Path, hdf5_path: Path) -> None:
        item_id = str(row["item_id"])
        suite = str(row["suite"])
        if suite not in suite_set:
            return
        if item_id in seen:
            raise ValueError(f"E023 清单存在重复 item_id：{item_id}")
        seen.add(item_id)
        entries.append({
            "source": source,
            "suite": suite,
            "item_id": item_id,
            "steps": int(row["steps"]),
            "feat_root": feat_root,
            "roi_npz": roi_npz,
            "hdf5_path": hdf5_path,
        })

    for row in m1:
        iid = str(row["item_id"])
        if iid in s90:
            _append(
                "sync90", row,
                root / "sync_obs/features_pilot_v2",
                root / "sync_obs/grid" / iid / "sync_roi.npz",
                root / "sync_obs/grid" / iid / "final_600.hdf5",
            )
        else:
            _append(
                "preview597", row,
                root / "slow_data",
                root / "slow_data" / f"{iid}.npz",
                root / "official_manifest_grid" / iid / "final_600.hdf5",
            )
    for row in m78:
        iid = str(row["item_id"])
        _append(
            "new78", row,
            root / "sync_obs/candidate_inventory/features",
            root / "sync_obs/candidate_inventory/roi" / f"{iid}.npz",
            root / "official_manifest_grid" / iid / "final_600.hdf5",
        )
    return entries


def read_source_group(item_id: str, roi_npz: Path) -> str:
    """读取轨迹的示范来源组键 `task_prefix:demo_key`，用于按来源整组隔离训练与验证。"""
    with np.load(roi_npz, allow_pickle=False) as d:
        demo_key = str(d["demo_key"])
    return f"{item_id.split('__l', 1)[0]}:{demo_key}"


def validate_zero_source_leakage(
    train_groups: set[str],
    val_groups: set[str],
    *,
    train_ids: set[str] | None = None,
    val_ids: set[str] | None = None,
) -> None:
    """硬断言训练与验证在来源组（及轨迹编号）上零交集。"""
    overlap = train_groups & val_groups
    if overlap:
        raise ValueError(f"训练与验证存在来源组泄漏（{len(overlap)} 组）：{sorted(overlap)[:5]}")
    if train_ids is not None and val_ids is not None:
        id_overlap = train_ids & val_ids
        if id_overlap:
            raise ValueError(f"训练与验证存在轨迹泄漏（{len(id_overlap)} 条）：{sorted(id_overlap)[:5]}")


def load_frozen_split_ids(split_json: Path, split: str) -> tuple[set[str], set[str], set[str]]:
    """读取冻结分折 JSON，要求同时提供 train/val item_id 列表并校验两者零重叠。"""
    obj = json.loads(Path(split_json).resolve(strict=True).read_text(encoding="utf-8"))
    if "train" not in obj or "val" not in obj:
        raise ValueError(f"分折文件缺少 train/val 字段：{split_json}")
    train_ids = {str(x) for x in obj["train"]}
    val_ids = {str(x) for x in obj["val"]}
    if not train_ids or not val_ids:
        raise ValueError(f"分折文件 train/val 不能为空：{split_json}")
    if train_ids & val_ids:
        raise ValueError(f"分折文件 train/val 存在重复 item_id：{sorted(train_ids & val_ids)[:5]}")
    if split == "train":
        selected = train_ids
    elif split == "val":
        selected = val_ids
    else:
        raise ValueError(f"使用分折文件时 split 必须为 train 或 val，实得：{split}")
    return selected, train_ids, val_ids


def pool_task_roi_to_14x13(masks_56: np.ndarray, step: int) -> torch.Tensor:
    """将未来 4 个 StreamingWanVAE 潜槽覆盖帧的任务目标掩码汇聚至 (4, 14, 13) 的 [0, 1] 权重。

    StreamingWanVAE 在控制步 step 对应的第 j 个未来槽 (j=1..4) 覆盖帧区间
    [step + 4*(j-1) + 1 .. step + 4*j]。此处对多目标取并集、对槽内 4 帧取最大值，
    再用 avg_pool2d(4, 4) 池化到 14x14 并裁去拼缝列 13，保留主视角 14x13 网格。
    仅用于未来视频损失监督，严禁进入任何模型前向输入或部署路径。
    """
    if masks_56.ndim != 4 or masks_56.shape[2:] != (56, 56):
        raise ValueError(f"masks_56 形状应为 (T, N_obj, 56, 56)，实得 {masks_56.shape}")
    T = masks_56.shape[0]
    end_needed = step + ACTION_HORIZON
    if step < SLOT_STRIDE or end_needed >= T:
        raise IndexError(f"step={step} 越界（需要 end={end_needed} < T={T}）")
    slots = []
    for j in range(1, FUTURE_SLOTS + 1):
        start_f = step + SLOT_STRIDE * (j - 1) + 1
        end_f = step + SLOT_STRIDE * j + 1
        # (4, N_obj, 56, 56) -> (56, 56) in [0, 1]
        slot_u8 = masks_56[start_f:end_f].max(axis=(0, 1))
        slots.append(slot_u8)
    arr = np.stack(slots, axis=0).astype(np.float32) / 255.0  # (4, 56, 56)
    pooled = F.avg_pool2d(torch.from_numpy(arr).unsqueeze(1), kernel_size=4, stride=4).squeeze(1)
    return pooled[:, :, :13].clamp(0.0, 1.0)


class E023SlowDataset(Dataset):
    """E023 慢环训练/验证数据集：复用 E021 的 4 相位潜槽与因果 3 槽流接口，适配新 F1、next_actions 与任务 ROI。"""

    def __init__(
        self,
        e023_root: Path = DEFAULT_E023_RUN_ROOT,
        text_root: Path = DEFAULT_TEXT_ROOT,
        stats_path: Path = DYNAMIC_STATS,
        *,
        split: str = "all",
        split_json: Path | None = None,
        suites: tuple[str, ...] = SUITES,
        history_offsets: tuple[int, int, int] = (2, 1, 0),
        sample_stride: int = 1,
        allowed_item_ids: set[str] | None = None,
    ):
        if sample_stride not in (1, SLOT_STRIDE):
            raise ValueError(f"仅支持 sample_stride in (1, 4)，实得 {sample_stride}")
        if split not in ("all", "train", "val"):
            raise ValueError(f"不支持的 split：{split}")
        if split in ("train", "val") and split_json is None and allowed_item_ids is None:
            raise ValueError("split 为 train/val 时必须显式传入冻结的 --split-json，禁止隐式猜测分折。")
        self.text_root = Path(text_root)
        self.history_offsets = torch.tensor(history_offsets)
        self.sample_stride = int(sample_stride)
        self.split = split

        all_entries = build_e023_entries(e023_root, suites=suites)
        if split_json is not None:
            selected_ids, train_ids, val_ids = load_frozen_split_ids(split_json, split)
            by_id = {e["item_id"]: e for e in all_entries}
            unknown = (train_ids | val_ids) - set(by_id)
            if unknown:
                raise ValueError(f"分折文件含 E023 清单外 item_id：{sorted(unknown)[:5]}")
            tr_groups = {read_source_group(i, by_id[i]["roi_npz"]) for i in train_ids}
            va_groups = {read_source_group(i, by_id[i]["roi_npz"]) for i in val_ids}
            validate_zero_source_leakage(tr_groups, va_groups, train_ids=train_ids, val_ids=val_ids)
            entries = [e for e in all_entries if e["item_id"] in selected_ids]
        elif allowed_item_ids is not None:
            entries = [e for e in all_entries if e["item_id"] in allowed_item_ids]
        else:
            entries = all_entries

        if not entries:
            raise RuntimeError("筛选后 E023 数据集为空。")

        self.episodes: list[dict[str, Any]] = []
        self.ends: list[int] = []
        num_samples = 0
        for e in entries:
            su, iid, T, froot = e["suite"], e["item_id"], e["steps"], e["feat_root"]
            lat0 = froot / "latents" / su / f"{iid}.pt"
            latp = froot / "latents_phases" / su / f"{iid}.pt"
            fl14 = froot / "flow_14" / su / f"{iid}.pt"
            for req in (lat0, latp, fl14, e["roi_npz"]):
                if not req.is_file():
                    raise FileNotFoundError(f"缺少 E023 必需文件：{req}")
            # step + 16 <= T - 1（因 next_actions 长度为 T-1，索引 0..T-2）
            windows = len(range(SLOT_STRIDE, T - ACTION_HORIZON, self.sample_stride))
            if windows <= 0:
                raise ValueError(f"{iid} 帧数 T={T} 不足以生成一个 16 步窗口。")
            self.episodes.append({**e, "lat0": lat0, "latp": latp, "fl14": fl14})
            num_samples += windows
            self.ends.append(num_samples)

        stats = load_dataset_stats_from_json(str(Path(stats_path).resolve(strict=True)))
        shapes = {key: [{"key": "default"}] for key in ("action", "state")}
        normalizer = LinearNormalizer(shapes, False, "min/max", None, stats)
        self.action_normalizer = normalizer.normalizers["action"]["default"]
        self.state_normalizer = normalizer.normalizers["state"]["default"]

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

        exo_in = self._load_flow14(episode_idx)
        exo_hist = build_causal_3slot_exo(exo_in, step)
        max_idx = exo_in.shape[0] - 1
        raw_fut = [step + SLOT_STRIDE * (k - 1) for k in range(1, FUTURE_SLOTS + 1)]
        raw_fut_next = [step + SLOT_STRIDE * k for k in range(1, FUTURE_SLOTS + 1)]
        exo_fut = exo_in[[min(max(i, 0), max_idx) for i in raw_fut]]
        exo_fut_next = exo_in[[min(max(i, 0), max_idx) for i in raw_fut_next]]
        exo_fut_next_valid = torch.tensor([0 <= i <= max_idx for i in raw_fut_next], dtype=torch.bool)

        task_roi_fut = pool_task_roi_to_14x13(npz["masks"], step)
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
            "exo_hist": exo_hist,
            "exo_fut": exo_fut,
            "exo_fut_next": exo_fut_next,
            "exo_fut_next_valid": exo_fut_next_valid,
            "task_roi_fut": task_roi_fut,
            "episode_index": episode_idx,
            "control_step": step,
        }
