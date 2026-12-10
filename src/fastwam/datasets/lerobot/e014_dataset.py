"""E014 阶段 2 数据集：在 E006Dataset 基础上按控制步 O(1) 对齐 14x14 FP16 外源/原始流场缓存。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from .e006_dataset import ACTION_HORIZON, DYNAMIC_STATS, FUTURE_SLOTS, SLOT_STRIDE, SUITES, E006Dataset


class E014Dataset(E006Dataset):
    """对齐预提流式潜槽与 14x14 FP16 光流缓存（覆盖全部 4 相位，严格零相位错位）。"""

    def __init__(
        self,
        dataset_root: Path,
        latent_root: Path,
        text_root: Path,
        flow14_root: Path,
        stats_path: Path = DYNAMIC_STATS,
        history_offsets: tuple[int, int, int] = (2, 1, 0),
        suites: tuple[str, ...] = SUITES,
        *,
        sample_stride: int = 1,
        split: str = "train",
    ):
        super().__init__(
            dataset_root,
            latent_root,
            text_root,
            stats_path,
            history_offsets,
            suites=suites,
            sample_stride=sample_stride,
            split=split,
        )
        self.flow14_root = Path(flow14_root)
        # 校验全部轨迹的 flow_14 缓存存在
        for _, latent_path, _, _ in self.episodes:
            fp = self.flow14_root / latent_path.parent.name / latent_path.name
            if not fp.is_file():
                raise FileNotFoundError(f"缺少 E014 14x14 流场缓存：{fp}")

    @lru_cache(maxsize=2000)
    def _load_flow14(self, episode_idx: int):
        _, latent_path, expected_frames, _ = self.episodes[episode_idx]
        fp = self.flow14_root / latent_path.parent.name / latent_path.name
        obj = torch.load(fp, map_location="cpu", weights_only=True)
        if obj["num_frames"] != expected_frames:
            raise ValueError(f"{fp} 帧数 {obj['num_frames']} != {expected_frames}。")
        return obj["raw_14"], obj["exo_14"]  # (T - 4, 2, 14, 14) fp16, index k -> step t = k + 4

    def __getitem__(self, index: int):
        item = super().__getitem__(index)
        episode_idx = item["episode_index"]
        step = item["control_step"]  # >= SLOT_STRIDE (4), <= T - ACTION_HORIZON - 1
        raw_14, exo_14 = self._load_flow14(episode_idx)
        max_idx = raw_14.shape[0] - 1

        # 当前槽控制步 step 对应 flow 索引 step - 4（RAFT(step-4 -> step)，支撑在 step-4）
        curr_idx = min(max(step - SLOT_STRIDE, 0), max_idx)
        # 未来 4 槽 (k = 1..4) 控制步为 t_k = step + 4*k：
        # exo_fut 取 t_k - 4（离开区，RAFT(t_k-4 -> t_k)），exo_fut_next 取 t_k（到达区，RAFT(t_k -> t_k+4)）
        fut_indices = [min(max(step + SLOT_STRIDE * (k - 1), 0), max_idx) for k in range(1, FUTURE_SLOTS + 1)]
        fut_next_indices = [min(max(step + SLOT_STRIDE * k, 0), max_idx) for k in range(1, FUTURE_SLOTS + 1)]

        item["exo_curr"] = exo_14[curr_idx]  # (2, 14, 14) fp16
        item["raw_curr"] = raw_14[curr_idx]  # (2, 14, 14) fp16
        item["exo_fut"] = exo_14[fut_indices]  # (4, 2, 14, 14) fp16
        item["exo_fut_next"] = exo_14[fut_next_indices]  # (4, 2, 14, 14) fp16
        return item
