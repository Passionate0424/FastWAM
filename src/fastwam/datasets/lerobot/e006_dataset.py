import hashlib
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as parquet
import torch
from torch.utils.data import Dataset

from .robot_video_dataset import DEFAULT_PROMPT
from .utils.normalizer import LinearNormalizer, load_dataset_stats_from_json


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ACTION_HORIZON = 16
SLOT_STRIDE = 4
FUTURE_SLOTS = ACTION_HORIZON // SLOT_STRIDE
DYNAMIC_STATS = Path(__file__).resolve().parents[7] / "weights/libero-dynamic/fastwam_joint/history_frame/dynamic_ft3000/dataset_stats.json"


class E006Dataset(Dataset):
    """把预提潜槽与同一条轨迹的动作和本体状态按控制步对齐。"""

    def __init__(
        self,
        dataset_root: Path,
        latent_root: Path,
        text_root: Path,
        stats_path: Path,
        history_offsets: tuple[int, int, int],
        suites: tuple[str, ...] = SUITES,
        *,
        sample_stride: int = 1,
        split: str = "all",
    ):
        if sample_stride not in (1, SLOT_STRIDE):
            raise ValueError("E008 只支持逐帧训练或固定第 0 相位的离线闭环预测。")
        if split not in ("all", "train", "val"):
            raise ValueError(f"不支持的数据集划分：{split}。")
        self.sample_stride = sample_stride
        self.split = split
        self.phase_root = latent_root.parent / "latents_phases"
        self.history_offsets = torch.tensor(history_offsets)
        self.text_root = text_root
        self.episodes = []
        self.episode_keys = set()
        self.ends = []
        num_samples = 0
        for suite in suites:
            suite_dir = dataset_root / suite
            info = json.loads((suite_dir / "meta/info.json").read_text())
            rows = [json.loads(line) for line in (suite_dir / "meta/episodes.jsonl").read_text().splitlines()]
            rows.sort(key=lambda item: item["episode_index"])
            val_positions = set(range(9, len(rows), 10))
            for pos, row in enumerate(rows):
                if split == "val" and pos not in val_positions:
                    continue
                if split == "train" and pos in val_positions:
                    continue
                episode = row["episode_index"]
                length = row["length"]
                windows = len(range(SLOT_STRIDE, length - ACTION_HORIZON, sample_stride))
                if windows <= 0:
                    raise ValueError(f"{suite}/{episode} 不足以生成一个 16 步动作窗口。")
                action_path = info["data_path"].format(
                    episode_chunk=episode // info["chunks_size"], episode_index=episode,
                )
                latent_path = latent_root / suite / f"episode_{episode:06d}.pt"
                if not latent_path.is_file():
                    raise FileNotFoundError(latent_path)
                phase_path = self.phase_root / suite / latent_path.name
                if sample_stride == 1 and not phase_path.is_file():
                    raise FileNotFoundError(phase_path)
                self.episodes.append((suite_dir / action_path, latent_path, length, row["tasks"][0]))
                self.episode_keys.add((suite, episode))
                num_samples += windows
                self.ends.append(num_samples)

        stats = load_dataset_stats_from_json(str(stats_path))
        shapes = {key: [{"key": "default"}] for key in ("action", "state")}
        normalizer = LinearNormalizer(shapes, False, "min/max", None, stats)
        self.action_normalizer = normalizer.normalizers["action"]["default"]
        self.state_normalizer = normalizer.normalizers["state"]["default"]

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=64)
    def _load_episode(self, episode_idx):
        data_path, latent_path, expected_frames, _ = self.episodes[episode_idx]
        table = parquet.read_table(data_path, columns=["frame_index", "action", "observation.state"])
        frame_indices = table["frame_index"].to_pylist()
        if frame_indices != list(range(expected_frames)):
            raise ValueError(f"{data_path} 的控制步不连续或帧数不匹配。")
        encoded = torch.load(latent_path, map_location="cpu", weights_only=True, mmap=True)
        expected_indices = torch.arange(SLOT_STRIDE, expected_frames, SLOT_STRIDE)
        if encoded["num_frames"] != expected_frames or not torch.equal(encoded["frame_indices"], expected_indices):
            raise ValueError(f"{latent_path} 的潜槽未与控制步对齐。")
        return (
            torch.tensor(table["action"].to_pylist(), dtype=torch.float32),
            torch.tensor(table["observation.state"].to_pylist(), dtype=torch.float32),
            encoded["latents"],
        )

    @lru_cache(maxsize=64)
    def _load_shifted(self, episode_idx):
        _, path, frames, _ = self.episodes[episode_idx]
        shifted = torch.load(self.phase_root / path.parent.name / path.name, map_location="cpu", weights_only=True, mmap=True)
        if shifted["num_frames"] != frames or set(shifted["phases"]) != {1, 2, 3}:
            raise ValueError(f"{path} 的相移潜槽与轨迹不匹配。")
        for offset, phase in shifted["phases"].items():
            expected = torch.arange(offset + SLOT_STRIDE, frames, SLOT_STRIDE)
            if not torch.equal(phase["frame_indices"], expected) or phase["latents"].shape != (len(expected), 48, 14, 28):
                raise ValueError(f"{path} 的第 {offset} 相位控制步或潜槽形状不匹配。")
        return shifted["phases"]

    @lru_cache(maxsize=40)
    def _load_context(self, task):
        prompt = DEFAULT_PROMPT.format(task=task)
        filename = f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()}.t5_len128.wan22ti2v5b.pt"
        encoded = torch.load(self.text_root / filename, map_location="cpu", weights_only=True)
        mask = encoded["mask"].bool()
        return encoded["context"].masked_fill(~mask.unsqueeze(1), 0), torch.ones_like(mask)

    def __getitem__(self, index):
        episode_idx = bisect_right(self.ends, index)
        first_index = self.ends[episode_idx - 1] if episode_idx else 0
        step = SLOT_STRIDE + self.sample_stride * (index - first_index)
        slot, offset = divmod(step - SLOT_STRIDE, SLOT_STRIDE)
        actions, states, latents = self._load_episode(episode_idx)
        if offset:
            latents = self._load_shifted(episode_idx)[offset]["latents"]
        history = latents[(slot - self.history_offsets).clamp_min(0)].transpose(0, 1)
        future = latents[slot + 1:slot + 1 + FUTURE_SLOTS].transpose(0, 1)
        raw_action = actions[step:step + ACTION_HORIZON]
        context, context_mask = self._load_context(self.episodes[episode_idx][3])
        return {
            "history": history,
            "future": future,
            "action": self.action_normalizer.forward(raw_action),
            "action_raw": raw_action,
            "proprio": self.state_normalizer.forward(states[step]),
            "proprio_raw": states[step],
            "context": context,
            "context_mask": context_mask,
            "episode_index": episode_idx,
            "control_step": step,
        }
