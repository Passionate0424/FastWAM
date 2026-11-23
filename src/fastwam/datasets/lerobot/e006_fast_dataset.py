from bisect import bisect_right
from functools import lru_cache

import torch
from torch.utils.data import Dataset

from .e006_dataset import ACTION_HORIZON, SLOT_STRIDE


EXECUTABLE_STEPS = ACTION_HORIZON - SLOT_STRIDE


class E006ResidualDataset(Dataset):
    """从慢环预测、同相位实拍和动态专家动作构造逐控制步残差。"""

    def __init__(self, trajectories, forecasts, wrists, *, validation=False, episode=None):
        self.trajectories = trajectories
        self.forecasts = forecasts
        self.wrists = wrists
        self.rows = []
        self.ends = []
        size = 0
        episodes = range(len(trajectories.episodes)) if episode is None else (episode,)
        for index in episodes:
            start = trajectories.ends[index - 1] if index else 0
            windows = trajectories.ends[index] - start
            check = windows // 2
            if validation:
                chosen = [check] if windows >= 6 else []
            else:
                chosen = [slot for slot in range(windows) if windows < 6 or abs(slot - check) >= 3]
            if chosen:
                self.rows.append((index, chosen))
                size += len(chosen) * EXECUTABLE_STEPS
                self.ends.append(size)

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=8)
    def _load(self, episode):
        actions, states, latents = self.trajectories._load_episode(episode)
        path = self.trajectories.episodes[episode][1]
        relative = path.parent.name + "/" + path.name
        predicted = torch.load(self.forecasts / relative, map_location="cpu", weights_only=True, mmap=True)
        wrists = torch.load(self.wrists / relative, map_location="cpu", weights_only=True, mmap=True)
        start = self.trajectories.ends[episode - 1] if episode else 0
        windows = self.trajectories.ends[episode] - start
        if not torch.equal(predicted["control_steps"], SLOT_STRIDE * torch.arange(1, windows + 1)):
            raise ValueError(f"{relative} 的预测控制步和训练窗口不一致。")
        if wrists.shape != (len(states), 3, 224, 224) or wrists.dtype != torch.uint8:
            raise ValueError(f"{relative} 的腕部图像与控制步不一致。")
        covered = EXECUTABLE_STEPS // SLOT_STRIDE
        future = predicted["future_main"][:, :covered].float()
        indexes = torch.arange(windows)[:, None] + torch.arange(1, covered + 1)
        live = latents[indexes, :, :, :13].float()
        reference = future.mean(dim=(-2, -1))
        residual = (live - future).mean(dim=(-2, -1))
        target = actions.clone()
        target[:, -1] = 1 - 2 * target[:, -1]
        state = self.trajectories.state_normalizer.forward(states)
        return wrists, target, state, predicted["base_action"], reference, residual

    def __getitem__(self, index):
        row = bisect_right(self.ends, index)
        start = self.ends[row - 1] if row else 0
        window, offset = divmod(index - start, EXECUTABLE_STEPS)
        episode, chosen = self.rows[row]
        slot = chosen[window]
        step = SLOT_STRIDE * (slot + 2) + offset
        phase = offset // SLOT_STRIDE
        wrists, target, state, baseline, reference, residual = self._load(episode)
        base_action = baseline[slot, offset]
        return dict(wrist=wrists[step], target=target[step] - base_action, proprio=state[step], base_action=base_action,
                    reference=reference[slot, phase], residual=residual[slot, phase])
