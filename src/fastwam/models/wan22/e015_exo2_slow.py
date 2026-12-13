"""让 E8.A0 的动作块和未来视频 token 逐层读取 F1 外源运动。"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

ACTION = "E15_ExoAL"
WORLD = "E15_ExoWAL"
ZERO_FLOW = "E15_ExoWAL_ZeroFlow"
GROUPS = (ACTION, WORLD, ZERO_FLOW)
MOTION_WIDTH = 64
CHECKPOINT_LAYERS = 3


class ExoCrossAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query = nn.Linear(hidden_dim, MOTION_WIDTH, bias=False)
        self.key = nn.Linear(MOTION_WIDTH, MOTION_WIDTH, bias=False)
        self.value = nn.Linear(MOTION_WIDTH, MOTION_WIDTH, bias=False)
        self.output = nn.Linear(MOTION_WIDTH, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden, motion):
        query = self.query(hidden).unsqueeze(1)
        key = self.key(motion).unsqueeze(1)
        value = self.value(motion).unsqueeze(1)
        readout = F.scaled_dot_product_attention(query, key, value).squeeze(1)
        return hidden + self.output(readout)


class E15Exo2Slow(nn.Module):
    """逐层读取外源运动。WAL 的 29 个视频适配器只影响下一层 KV，第 30 层之后没有供动作读取的 KV。"""

    def __init__(self, exo1b, group):
        super().__init__()
        self.a0 = exo1b.a0
        self.a0_training_windows = exo1b.a0_training_windows
        self.exo_encoder = exo1b.exo_encoder
        del self.exo_encoder.query, self.exo_encoder.projection
        self.zero_flow = group == ZERO_FLOW
        self.world = group != ACTION
        device, dtype = self.base.device, self.base.torch_dtype
        self.action_adapters = nn.ModuleList(
            ExoCrossAttention(self.base.action_expert.hidden_dim) for _ in self.base.action_expert.blocks
        ).to(device=device, dtype=dtype)
        self.video_adapters = nn.ModuleList(
            ExoCrossAttention(self.base.video_expert.hidden_dim)
            for _ in range(len(self.base.video_expert.blocks) - 1 if self.world else 0)
        ).to(device=device, dtype=dtype)
        self.encode_motion = self._encode_motion
        self.video_layer = self._video_layer
        self.action_layer = self._action_layer

    @property
    def base(self):
        return self.a0.base

    @property
    def history_offsets(self):
        return self.a0.history_offsets

    def _encode_motion(self, flow):
        return self.exo_encoder(torch.zeros_like(flow) if self.zero_flow else flow)

    def _video_layers(self, video, clean):
        hidden, *fixed = video[:5]
        history = video[6]
        video_mask, action_mask = self.a0._attention_mask(history, hidden.shape[1], clean)
        masks = (video_mask, action_mask[:, :, :0, :hidden.shape[1]].contiguous())
        return hidden, fixed, history, masks, action_mask

    def _video_layer(self, block, action_block, adapter, video, masks, history, motion):
        hidden, _, key, value = self.a0.prefill_layer(block, action_block, video, None, masks, history)
        if adapter is not None:
            future = adapter(hidden[:, history:], motion)
            hidden = torch.cat((hidden[:, :history], future), dim=1)
        return hidden, key, value

    def _action_layer(self, block, adapter, action, key, value, mask, motion):
        return adapter(self.a0.action_layer(block, action, key, value, mask), motion)

    def _world_segment(self, start, stop, vx, ax, fixed_video, fixed_action, masks, history, action_mask, motion):
        vb, ab = self.base.video_expert.blocks, self.base.action_expert.blocks
        for i in range(start, stop):
            adapter = self.video_adapters[i] if i < len(self.video_adapters) else None
            vx, key, value = self.video_layer(vb[i], ab[i], adapter, (vx, *fixed_video), masks, history, motion)
            ax = self.action_layer(ab[i], self.action_adapters[i], (ax, *fixed_action), key, value, action_mask, motion)
        return vx, ax

    def forward(self, batch, *, zero_baseline=False, video_weight=0.0, video_only=False):
        if video_only and not video_weight:
            raise ValueError("单独检查视频梯度需要正的视频损失权重。")
        if not 0.0 <= video_weight < float("inf") or (video_weight and not self.world):
            raise ValueError("视频监督只适用于带视频适配器的 ExoWAL。")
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
        if video_weight:
            video_target = video_sched.training_target(future, video_noise, tv).float()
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
            ax, *fixed_action = self.a0._action_inputs(noisy, ta[:, None].expand_as(clean), context, context_mask)
            if self.world:
                # 分段重算，同时保留动作损失经未来 KV 回到视频适配器的梯度。
                depth = len(self.action_adapters)
                for start in range(0, depth, CHECKPOINT_LAYERS):
                    args = (start, min(start + CHECKPOINT_LAYERS, depth), vx, ax, fixed_video, fixed_action,
                            masks, history_len, action_mask, motion)
                    vx, ax = (checkpoint(self._world_segment, *args, use_reentrant=False)
                              if self.training else self._world_segment(*args))
            else:
                for vb, ab, adapter in zip(self.base.video_expert.blocks, self.base.action_expert.blocks,
                                           self.action_adapters, strict=True):
                    with torch.no_grad():
                        vx, key, value = self.video_layer(vb, ab, None, (vx, *fixed_video), masks, history_len, motion)
                    args = (ab, adapter, (ax, *fixed_action), key, value, action_mask, motion)
                    ax = (checkpoint(self.action_layer, *args, use_reentrant=False)
                          if self.training else self.action_layer(*args))
            error = self.base.action_expert.post(ax).float() - target
        mse = error.square().mean(dim=2).mean(dim=1).mean()
        loss = self.base.loss_lambda_action * mse
        metrics = {"action_loss": loss.detach(), "action_mse": mse.detach()}
        if video_weight:
            from fastwam.datasets.lerobot.e006_dataset import FUTURE_SLOTS

            if zero_baseline:
                video_error = -video_target
            else:
                prediction = self.base.video_expert.post(
                    vx[:, history_len:], video[5], FUTURE_SLOTS, video[7], video[8],
                )
                if prediction.shape != video_target.shape:
                    raise ValueError("视频预测与训练目标的形状不一致。")
                video_error = prediction.float() - video_target
            video_mse = video_error.square().mean()
            video_loss = video_weight * video_mse
            loss = video_loss if video_only else loss + video_loss
            metrics.update(video_mse=video_mse.detach(), video_loss=video_loss.detach())
        return loss, metrics

    def compile_inference(self):
        self.encode_motion = torch.compile(self._encode_motion, fullgraph=True, dynamic=False)
        self.video_layer = torch.compile(self._video_layer, fullgraph=True, dynamic=False)
        self.action_layer = torch.compile(self._action_layer, fullgraph=True, dynamic=False)

    @torch.inference_mode()
    def predict(self, history, prefix, proprio, context, context_mask, *, action_steps, seed=0, flow_14):
        from fastwam.datasets.lerobot.e006_dataset import ACTION_HORIZON, FUTURE_SLOTS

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
        motion = self.encode_motion(flow_14.to(device))
        cache = []
        for i, (vb, ab) in enumerate(zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True)):
            adapter = self.video_adapters[i] if i < len(self.video_adapters) else None
            vx, key, value = self.video_layer(vb, ab, adapter, (vx, *fixed_video), masks, history_len, motion)
            cache.append((key, value))
        velocity = self.base.video_expert.post(vx[:, history_len:], video[5], FUTURE_SLOTS, video[7], video[8])
        future = vs.step(velocity, video_delta[0], future)

        for time, delta in zip(action_times, action_deltas, strict=True):
            ax, *fixed_action = self.a0._action_inputs(action, torch.where(clean, 0, time), context, context_mask)
            for block, adapter, (key, value) in zip(self.base.action_expert.blocks, self.action_adapters, cache,
                                                    strict=True):
                ax = self.action_layer(block, adapter, (ax, *fixed_action), key, value, action_mask, motion)
            action = acs.step(self.base.action_expert.post(ax), delta, action)
        return action, future


def load_e015_exo2(config_dir, checkpoint, a0_checkpoint, dataset_stats, group):
    from .e015_exo1b_slow import load_e015_exo1b

    if group not in GROUPS:
        raise ValueError(f"未知 E15 组别 {group}。")
    exo1b = load_e015_exo1b(config_dir, checkpoint, a0_checkpoint, dataset_stats)
    depth = (len(exo1b.base.video_expert.blocks), len(exo1b.base.action_expert.blocks))
    if depth != (30, 30):
        raise ValueError(f"E15 需要 30 层视频块和 30 层动作块，实得 {depth}。")
    return E15Exo2Slow(exo1b, group)
