"""E014/E018 慢环数据集：按控制步 O(1) 对齐 14x14 FP16 外源/原始流场缓存，并显式返回尾部越界掩码。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from .e006_dataset import ACTION_HORIZON, DYNAMIC_STATS, FUTURE_SLOTS, SLOT_STRIDE, SUITES, E006Dataset


class E014Dataset(E006Dataset):
    """对齐预提流式潜槽与 14x14 FP16 光流缓存（覆盖全部 4 相位，严格零相位错位与尾部越界保护）。"""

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
        for _, latent_path, _, _ in self.episodes:
            fp = self.flow14_root / latent_path.parent.name / latent_path.name
            if not fp.is_file():
                raise FileNotFoundError(f"缺少 14x14 流场缓存：{fp}")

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
        step = item["control_step"]
        raw_14, exo_14 = self._load_flow14(episode_idx)
        max_idx = raw_14.shape[0] - 1

        curr_idx = min(max(step - SLOT_STRIDE, 0), max_idx)
        raw_fut = [step + SLOT_STRIDE * (k - 1) for k in range(1, FUTURE_SLOTS + 1)]
        raw_fut_next = [step + SLOT_STRIDE * k for k in range(1, FUTURE_SLOTS + 1)]
        fut_indices = [min(max(idx, 0), max_idx) for idx in raw_fut]
        fut_next_indices = [min(max(idx, 0), max_idx) for idx in raw_fut_next]
        # 显式标记到达区光流是否真实落在轨迹范围内，防止第 4 槽尾部用截断历史流场冒充到达区
        fut_next_valid = torch.tensor([0 <= idx <= max_idx for idx in raw_fut_next], dtype=torch.bool)

        item["exo_curr"] = exo_14[curr_idx]
        item["raw_curr"] = raw_14[curr_idx]
        item["exo_fut"] = exo_14[fut_indices]
        item["exo_fut_next"] = exo_14[fut_next_indices]
        item["exo_fut_next_valid"] = fut_next_valid
        return item
