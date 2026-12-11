"""在 E8.A0 的 Action Expert 输入端注入 F1 外源运动。"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from fastwam.datasets.lerobot.e006_dataset import ACTION_HORIZON, DYNAMIC_STATS, FUTURE_SLOTS

from .e006_slow import load_slow

GROUP = "E15_Exo1B"
CONTROL = "E15_Exo1B_ZeroFlow"


class Exo1BEncoder(nn.Module):
    """把 F1 编成 16 个空间 token，并以零初始化残差调节动作 token。"""

    def __init__(self, hidden_dim: int):
        super().__init__()
        width = 64
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, width, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.position = nn.Parameter(torch.empty(1, width, 4, 4))
        nn.init.normal_(self.position, std=0.02)
        self.query = nn.Linear(hidden_dim, width, bias=False)
        self.projection = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.register_buffer("seam", torch.arange(14) == 13, persistent=False)

    def forward(self, flow_14: torch.Tensor) -> torch.Tensor:
        flow = flow_14.float().masked_fill(self.seam, 0)
        magnitude = (flow.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
        features = torch.cat((flow, magnitude), dim=1) * torch.sigmoid((magnitude - 0.35) / 0.15)
        features = features.masked_fill(self.seam, 0)
        spatial = self.spatial(features.to(self.position.dtype)) + self.position
        return spatial.flatten(2).transpose(1, 2)

    def condition(self, action: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        query = self.query(action).unsqueeze(1)
        tokens = motion.unsqueeze(1)
        motion_readout = F.scaled_dot_product_attention(query, tokens, tokens).squeeze(1)
        return action + self.projection(motion_readout)


class E15Exo1BSlow(nn.Module):
    def __init__(self, a0, training_windows):
        super().__init__()
        self.a0 = a0
        self.a0_training_windows = training_windows
        self.a0.requires_grad_(False)
        self.base.video_expert.requires_grad_(False)
        self.base.vae.requires_grad_(False)
        self.base.proprio_encoder.requires_grad_(False)
        self.base.action_expert.requires_grad_(True)
        self.exo_encoder = Exo1BEncoder(self.base.action_expert.hidden_dim).to(
            device=self.base.device, dtype=self.base.torch_dtype,
        )
        self.encode_motion = self.exo_encoder.forward
        self.action_inputs = self._action_inputs

    @property
    def base(self):
        return self.a0.base

    @property
    def history_offsets(self):
        return self.a0.history_offsets

    def _action_inputs(self, action, time, context, context_mask, motion):
        tokens, *fixed = self.a0._action_inputs(action, time, context, context_mask)
        return (self.exo_encoder.condition(tokens, motion), *fixed)

    def _video_layers(self, video, clean):
        x, *fixed = video[:5]
        history = video[6]
        video_mask, action_mask = self.a0._attention_mask(history, x.shape[1], clean)
        masks = (video_mask, action_mask[:, :, :0, :x.shape[1]].contiguous())
        return x, fixed, history, masks, action_mask

    def forward(self, batch, *, zero_baseline=False):
        device, dtype = self.base.device, self.base.torch_dtype
        history, future, action, context = (
            batch[key].to(device, dtype=dtype, non_blocking=True)
            for key in ("history", "future", "action", "context")
        )
        video_sched, action_sched = self.base.train_video_scheduler, self.base.train_action_scheduler
        count, horizon = action.shape[:2]
        tv = torch.full((count,), float(video_sched.num_train_timesteps), device=device, dtype=dtype)
        ta = action_sched.sample_training_t(count, device, dtype)
        ta[:min(4, count)] = action_sched.num_train_timesteps
        video_noise, action_noise = torch.randn_like(future), torch.randn_like(action)
        target = action_sched.training_target(action, action_noise, ta).float()
        if zero_baseline:
            error = target
        else:
            clean = torch.zeros((count, horizon), device=device, dtype=torch.bool)
            with torch.no_grad():
                context, context_mask = self.base._append_proprio_to_context(
                    context, batch["context_mask"].to(device, non_blocking=True), batch["proprio"],
                )
                video = self.a0._video_inputs(history, video_noise, tv, context, context_mask)
                vx, fixed_video, history_len, masks, action_mask = self._video_layers(video, clean)
            noisy = action_sched.add_noise(action, action_noise, ta)
            motion = self.encode_motion(batch["exo_curr"].to(device, non_blocking=True))
            ax, *fixed_action = self.action_inputs(noisy, ta[:, None].expand_as(clean), context, context_mask, motion)
            for vb, ab in zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True):
                # 每层复用 A0 的视频 prefill，动作分支读取同层的历史和未来 KV。
                with torch.no_grad():
                    vx, _, key, value = self.a0.prefill_layer(vb, ab, (vx, *fixed_video), None, masks, history_len)
                args = (ab, (ax, *fixed_action), key, value, action_mask)
                ax = checkpoint(self.a0.action_layer, *args, use_reentrant=False) if self.training else self.a0.action_layer(*args)
            error = self.base.action_expert.post(ax).float() - target
        mse = error.square().mean(dim=2).mean(dim=1).mean()
        loss = self.base.loss_lambda_action * mse
        return loss, {"action_loss": loss.detach(), "action_mse": mse.detach()}

    def compile_inference(self):
        self.a0.compile_inference()
        self.encode_motion = torch.compile(self.exo_encoder.forward, fullgraph=True, dynamic=False)
        self.action_inputs = torch.compile(self._action_inputs, fullgraph=True, dynamic=False)

    @torch.inference_mode()
    def predict(self, history, prefix, proprio, context, context_mask, *, action_steps, seed=0, flow_14):
        if prefix.shape[1] or action_steps not in (1, 4):
            raise ValueError("E15 只支持无前缀的 1 步或 4 步动作推理。")
        device, dtype = self.base.device, self.base.torch_dtype
        batch, channels, _, height, width = history.shape
        action_dim = self.base.action_expert.action_dim
        future = torch.randn((1, channels, FUTURE_SLOTS, height, width), generator=torch.Generator().manual_seed(seed))
        future = future.expand(batch, -1, -1, -1, -1).clone().to(device, dtype=dtype)
        action = torch.randn((1, ACTION_HORIZON, action_dim), generator=torch.Generator().manual_seed(seed))
        action = action.expand(batch, -1, -1).clone().to(device, dtype=dtype)
        context, context_mask = self.base._append_proprio_to_context(context, context_mask, proprio)
        vs, acs = self.base.infer_video_scheduler, self.base.infer_action_scheduler
        video_time, video_delta = vs.build_inference_schedule(1, device, dtype)
        action_times, action_deltas = acs.build_inference_schedule(action_steps, device, dtype)
        clean = torch.zeros((batch, ACTION_HORIZON), dtype=torch.bool, device=device)
        video = self.a0._video_inputs(history, future, video_time.expand(batch), context, context_mask)
        vx, fixed_video, history_len, masks, action_mask = self._video_layers(video, clean)
        cache = []
        for vb, ab in zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True):
            vx, _, key, value = self.a0.prefill_layer(vb, ab, (vx, *fixed_video), None, masks, history_len)
            cache.append((key, value))
        velocity = self.base.video_expert.post(vx[:, history_len:], video[5], FUTURE_SLOTS, video[7], video[8])
        future = vs.step(velocity, video_delta[0], future)

        motion = self.encode_motion(flow_14.to(device))
        for time, delta in zip(action_times, action_deltas, strict=True):
            ax, *fixed_action = self.action_inputs(action, torch.where(clean, 0, time), context, context_mask, motion)
            for block, (key, value) in zip(self.base.action_expert.blocks, cache, strict=True):
                ax = self.a0.action_layer(block, (ax, *fixed_action), key, value, action_mask)
            action = acs.step(self.base.action_expert.post(ax), delta, action)
        return action, future


def load_e015_exo1b(config_dir, checkpoint, a0_checkpoint, dataset_stats=DYNAMIC_STATS):
    stats = str(dataset_stats.resolve(strict=True))
    if stats != str(DYNAMIC_STATS.resolve()):
        raise ValueError("E15 必须使用 E8.A0 的 DYNAMIC_STATS。")
    payload = torch.load(a0_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = payload["config"]
    expected = {
        "group": "A0", "split": "all", "checkpoint": str(checkpoint.resolve()), "dataset_stats": stats,
        "use_advance_proprio": False, "action_prefix_mode": "block_isolated", "fp32_master_weights": True,
    }
    if payload["step"] != 8000 or any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{a0_checkpoint} 与 E8.A0 step_008000.pt 的配置不一致。")
    a0 = load_slow(config_dir, checkpoint, "A0", text_encoder=False)
    allowed = {name for name, p in a0.named_parameters() if p.requires_grad}
    if payload["model"].keys() != allowed:
        raise ValueError(f"{a0_checkpoint} 的可训练参数键与 E8.A0 不一致。")
    a0.load_state_dict(payload["model"], strict=False)
    return E15Exo1BSlow(a0, cfg["windows"])
