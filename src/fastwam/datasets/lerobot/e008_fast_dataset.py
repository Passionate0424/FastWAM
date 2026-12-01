"""E008 阶段 2/3 内存驻留快环数据集：保留 14×13 空间网格，支持全集 randperm 真随机混洗与独立轨迹验证。"""

import torch
from torch.utils.data import Dataset

from .e006_dataset import ACTION_HORIZON, SLOT_STRIDE

EXECUTABLE_STEPS = ACTION_HORIZON - SLOT_STRIDE  # 12
PHASES_PER_WINDOW = EXECUTABLE_STEPS // SLOT_STRIDE  # 3


class E008FastDataset(Dataset):
    """一次性将 ~16.3 GiB 的 112x112 腕部图与 bfloat16 主视角潜特征网格常驻主机内存，零 I/O 抖动。"""

    def __init__(self, trajectories, forecasts_root, wrists_112_root):
        self.episode_keys = set(trajectories.episode_keys)
        all_wrists = []
        all_states = []
        all_prev_states = []
        all_targets = []
        all_refs = []
        all_ress = []
        all_bases = []

        # 样本索引映射表（全局帧号、上一帧号、潜槽索引、窗口索引、窗口内 offset 0..11、物理阶段 0/1/2）
        frame_idx = []
        prev_frame_idx = []
        latent_idx = []
        base_idx = []
        offsets = []
        phase_ids = []

        frame_cursor = 0
        latent_cursor = 0
        base_cursor = 0

        for ep_idx in range(len(trajectories.episodes)):
            actions, states, latents = trajectories._load_episode(ep_idx)
            path = trajectories.episodes[ep_idx][1]
            rel = path.parent.name + "/" + path.name
            pred = torch.load(forecasts_root / rel, map_location="cpu", weights_only=True, mmap=True)
            wrists = torch.load(wrists_112_root / rel, map_location="cpu", weights_only=True, mmap=True)

            start = trajectories.ends[ep_idx - 1] if ep_idx else 0
            windows = trajectories.ends[ep_idx] - start
            if not torch.equal(pred["control_steps"], SLOT_STRIDE * torch.arange(1, windows + 1)):
                raise ValueError(f"{rel} 的预测控制步和训练窗口不一致。")
            if wrists.shape != (len(states), 3, 112, 112) or wrists.dtype != torch.uint8:
                raise ValueError(f"{rel} 的 112x112 腕部图像形状或类型异常：{wrists.shape}, {wrists.dtype}")

            norm_states = trajectories.state_normalizer.forward(states).float()
            prev_norm_states = torch.cat((norm_states[:1], norm_states[:-1]), dim=0)
            target_env = actions.clone().float()
            target_env[:, -1] = 1.0 - 2.0 * target_env[:, -1]

            future = pred["future_main"][:, :PHASES_PER_WINDOW].to(torch.bfloat16)  # (W, 3, 48, 14, 13)
            slot_indexes = torch.arange(windows)[:, None] + torch.arange(1, PHASES_PER_WINDOW + 1)
            live = latents[slot_indexes, :, :, :13].to(torch.bfloat16)
            ref = future.reshape(-1, 48, 14, 13).contiguous()
            res = (live - future).reshape(-1, 48, 14, 13).contiguous()
            base = pred["base_action"].float().contiguous()  # (W, 12, 7)

            all_wrists.append(wrists)
            all_states.append(norm_states)
            all_prev_states.append(prev_norm_states)
            all_targets.append(target_env)
            all_refs.append(ref)
            all_ress.append(res)
            all_bases.append(base)

            # 物理阶段标注：0=approach（张爪接近/移动），1=grasp（闭爪切换 [-4,+8] 窗），2=carry（持续闭爪搬运）
            closed = target_env[:, 6] > 0.0
            ep_phase = torch.where(closed, torch.full((len(states),), 2, dtype=torch.int64), torch.zeros(len(states), dtype=torch.int64))
            close_edges = torch.nonzero(closed[1:] & (~closed[:-1]), as_tuple=False).flatten() + 1
            for edge in close_edges.tolist():
                ep_phase[max(0, edge - 4): min(len(states), edge + 9)] = 1

            for w in range(windows):
                exec_start = SLOT_STRIDE * (w + 2)
                for off in range(EXECUTABLE_STEPS):
                    step = exec_start + off
                    phase = off // SLOT_STRIDE
                    frame_idx.append(frame_cursor + step)
                    prev_frame_idx.append(frame_cursor + max(0, step - 1))
                    latent_idx.append(latent_cursor + w * PHASES_PER_WINDOW + phase)
                    base_idx.append(base_cursor + w)
                    offsets.append(off)
                    phase_ids.append(int(ep_phase[step].item()))

            frame_cursor += len(states)
            latent_cursor += windows * PHASES_PER_WINDOW
            base_cursor += windows

        self.wrists = torch.cat(all_wrists, dim=0)
        self.states = torch.cat(all_states, dim=0)
        self.prev_states = torch.cat(all_prev_states, dim=0)
        self.targets = torch.cat(all_targets, dim=0)
        self.references = torch.cat(all_refs, dim=0)
        self.residuals = torch.cat(all_ress, dim=0)
        self.bases = torch.cat(all_bases, dim=0)

        self.frame_idx = torch.tensor(frame_idx, dtype=torch.int64)
        self.prev_frame_idx = torch.tensor(prev_frame_idx, dtype=torch.int64)
        self.latent_idx = torch.tensor(latent_idx, dtype=torch.int64)
        self.base_idx = torch.tensor(base_idx, dtype=torch.int64)
        self.offsets = torch.tensor(offsets, dtype=torch.int64)
        self.phase_ids = torch.tensor(phase_ids, dtype=torch.int64)

    def __len__(self):
        return len(self.frame_idx)

    def get_batch(self, indices: torch.Tensor):
        f = self.frame_idx[indices]
        pf = self.prev_frame_idx[indices]
        li = self.latent_idx[indices]
        bi = self.base_idx[indices]
        off = self.offsets[indices]
        base_act = self.bases[bi, off]
        target_env = self.targets[f]
        return dict(
            wrist_curr=self.wrists[f],
            wrist_prev=self.wrists[pf],
            proprio=self.states[f],
            proprio_vel=(self.states[f] - self.prev_states[f]).clamp(-0.5, 0.5),
            base_action=base_act,
            offset=off,
            reference=self.references[li],
            residual=self.residuals[li],
            target_pose=target_env[:, :6] - base_act[:, :6],
            target_grip=(target_env[:, 6] > 0.0).float(),
            phase_id=self.phase_ids[indices],
        )

    def __getitem__(self, index):
        idx = torch.tensor([index], dtype=torch.int64)
        batch = self.get_batch(idx)
        return {k: v[0] for k, v in batch.items()}
