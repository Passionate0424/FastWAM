"""E020 慢环数据集：分离因果 3 槽输入流 (flow_14) 与未来臂屏蔽损失流 (flow_14_arm_masked)。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import torch

from .e006_dataset import DYNAMIC_STATS, FUTURE_SLOTS, SLOT_STRIDE, SUITES
from .e014_dataset import E014Dataset

EXO_HIST_SLOTS = 3


def build_causal_3slot_exo(
    exo_seq: torch.Tensor,
    step: int,
    *,
    slot_stride: int = SLOT_STRIDE,
) -> torch.Tensor:
    """在线与离线共用的严格因果 3 槽历史外源流构造纯函数。

    exo_seq: (N, 2, 14, 14)，其中 exo_seq[k] 表示帧区间 [k, k + slot_stride] 的去臂外源光流。
    在控制步 step：
      - step < 4: 返回全零 (3, 2, 14, 14)
      - 4 <= step < 8: [exo[step-4], exo[step-4], exo[step-4]]
      - 8 <= step < 12: [exo[step-8], exo[step-8], exo[step-4]]
      - step >= 12: [exo[step-12], exo[step-8], exo[step-4]]
    """
    if step < slot_stride or exo_seq.shape[0] == 0:
        return torch.zeros((EXO_HIST_SLOTS, 2, 14, 14), dtype=exo_seq.dtype, device=exo_seq.device)
    max_idx = exo_seq.shape[0] - 1
    raw_idxs = [step - slot_stride * offset for offset in (3, 2, 1)]
    valid_idxs = [idx for idx in raw_idxs if idx >= 0]
    if not valid_idxs:
        return torch.zeros((EXO_HIST_SLOTS, 2, 14, 14), dtype=exo_seq.dtype, device=exo_seq.device)
    earliest = min(valid_idxs[0], max_idx)
    clamped = [min(idx, max_idx) if idx >= 0 else earliest for idx in raw_idxs]
    return torch.stack([exo_seq[idx] for idx in clamped], dim=0)


def build_causal_3slot_exo_from_list(
    slot_flows: Sequence[torch.Tensor],
    *,
    dtype: torch.dtype = torch.float16,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """在线按每 4 步视觉槽缓存的流列表构造严格等价的 3 槽历史张量。

    slot_flows 按时间升序存储已计算的 200 ms 槽光流（每个形状为 (2, 14, 14) 或 (1, 2, 14, 14)）：
      - 0 槽 (t=0): [0, 0, 0]
      - 1 槽 (t=4): [f0, f0, f0]
      - 2 槽 (t=8): [f0, f0, f1]
      - >=3 槽 (t>=12): [f[-3], f[-2], f[-1]]
    """
    if not slot_flows:
        return torch.zeros((EXO_HIST_SLOTS, 2, 14, 14), dtype=dtype, device=device)
    normed = [f.squeeze(0).to(device=device, dtype=dtype) for f in slot_flows[-EXO_HIST_SLOTS:]]
    while len(normed) < EXO_HIST_SLOTS:
        normed.insert(0, normed[0])
    return torch.stack(normed, dim=0)


class E020Dataset(E014Dataset):
    """在 E014Dataset 基础上，用独立 flow14_input_root (flow_14) 提供严格因果 3 槽输入流。"""

    def __init__(
        self,
        dataset_root: Path,
        latent_root: Path,
        text_root: Path,
        flow14_loss_root: Path,
        flow14_input_root: Path,
        stats_path: Path = DYNAMIC_STATS,
        history_offsets: tuple[int, int, int] = (2, 1, 0),
        suites: tuple[str, ...] = SUITES,
        *,
        sample_stride: int = 1,
        split: str = "train",
    ):
        super().__init__(
            dataset_root=dataset_root,
            latent_root=latent_root,
            text_root=text_root,
            flow14_root=flow14_loss_root,
            stats_path=stats_path,
            history_offsets=history_offsets,
            suites=suites,
            sample_stride=sample_stride,
            split=split,
        )
        self.flow14_input_root = Path(flow14_input_root)
        if self.flow14_input_root.resolve(strict=True) == self.flow14_root.resolve(strict=True):
            raise ValueError("因果输入流 flow14_input_root 与未来臂屏蔽损失流 flow14_loss_root 不得指向同一目录。")
        for _, latent_path, _, _ in self.episodes:
            fp = self.flow14_input_root / latent_path.parent.name / latent_path.name
            if not fp.is_file():
                raise FileNotFoundError(f"缺少因果输入 flow_14 缓存：{fp}")

    @lru_cache(maxsize=2000)
    def _load_input_flow14(self, episode_idx: int) -> torch.Tensor:
        _, latent_path, expected_frames, _ = self.episodes[episode_idx]
        fp = self.flow14_input_root / latent_path.parent.name / latent_path.name
        obj = torch.load(fp, map_location="cpu", weights_only=True)
        if obj["num_frames"] != expected_frames:
            raise ValueError(f"{fp} 帧数 {obj['num_frames']} != {expected_frames}。")
        exo = obj["exo_14"]
        if exo.shape != (expected_frames - SLOT_STRIDE, 2, 14, 14) or exo.dtype != torch.float16:
            raise ValueError(f"{fp} 的 exo_14 形状或类型不匹配：{exo.shape}, {exo.dtype}")
        return exo

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        exo_in = self._load_input_flow14(item["episode_index"])
        step = int(item["control_step"])
        item["exo_hist"] = build_causal_3slot_exo(exo_in, step)
        # 与 m_k 严格同时间支撑：到达前与有效到达后 (unmasked - masked) 差异并集构造手臂监控掩码
        max_idx = exo_in.shape[0] - 1
        fut_indices = [min(max(step + SLOT_STRIDE * (k - 1), 0), max_idx) for k in range(1, FUTURE_SLOTS + 1)]
        fut_next_indices = [min(max(step + SLOT_STRIDE * k, 0), max_idx) for k in range(1, FUTURE_SLOTS + 1)]
        diff_prev = (exo_in[fut_indices][..., :13].float() - item["exo_fut"][..., :13].float()).abs().amax(dim=1) > 1e-3
        diff_next = (exo_in[fut_next_indices][..., :13].float() - item["exo_fut_next"][..., :13].float()).abs().amax(dim=1) > 1e-3
        valid_next = item["exo_fut_next_valid"][:, None, None]
        item["arm_fut_mask"] = torch.where(valid_next, diff_prev | diff_next, diff_prev)  # (4, 14, 13)
        return item
