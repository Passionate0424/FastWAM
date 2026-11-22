from collections import deque

import torch

from .wan_video_vae import WanVideoVAE38, count_conv3d, patchify


class StreamingWanVAE:
    """按控制步输入双视角帧，第 0 帧仅初始化因果缓存。"""

    def __init__(self, vae: WanVideoVAE38):
        self.vae = vae
        self.reset()

    def reset(self):
        self._features = [None] * count_conv3d(self.vae.model.encoder)
        self._frames = []
        self._started = False
        self._slots = deque(maxlen=50)

    def _encode_chunk(self, frames):
        model = self.vae.model
        patches = patchify(torch.stack(frames, dim=2), patch_size=2)
        encoded, self._features, _ = model.encoder(
            patches, feat_cache=self._features, feat_idx=[0]
        )
        mean = model.conv1(encoded).chunk(2, dim=1)[0]
        shift, scale = self.vae.scale
        return (mean - shift.to(mean).view(1, -1, 1, 1, 1)) * scale.to(mean).view(1, -1, 1, 1, 1)

    @torch.inference_mode()
    def push(self, frame: torch.Tensor) -> torch.Tensor | None:
        """输入 `[B, C, H, W]`，每收到 4 帧返回一个 `[B, 48, 1, H/16, W/16]` 潜槽。"""
        if not self._started:
            self._encode_chunk([frame])
            self._started = True
            return None

        self._frames.append(frame)
        if len(self._frames) < 4:
            return None

        slot = self._encode_chunk(self._frames)
        self._frames.clear()
        self._slots.append(slot)
        return slot

    def history(self, offsets: tuple[int, int, int]) -> torch.Tensor:
        """按从旧到新的相对距离取历史，早期缺项用首个完整潜槽填充。"""
        if not self._slots:
            raise RuntimeError("流式 VAE 尚未收到第一个完整的 4 帧块。")
        newest = len(self._slots) - 1
        return torch.cat([self._slots[max(0, newest - offset)] for offset in offsets], dim=2)
