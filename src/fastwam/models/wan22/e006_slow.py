import math
from functools import partial
from pathlib import Path

import torch
from fastwam.datasets.lerobot.e006_dataset import FUTURE_SLOTS
from fastwam.paths import ORIGINAL_SINGLE_FRAME_CKPT
from einops import rearrange
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn
from torch.utils.checkpoint import checkpoint

from .wan_video_dit import flash_attention, sinusoidal_embedding_1d


GROUPS = {
    "A0": ((2, 1, 0), (0, 1, 2, 3, 4, 5, 6), False, False),
    "A1": ((2, 1, 0), (0, 1, 2, 3, 4, 5, 6), False, True),
}

DELAY_TA1000_POOL = (0, 2, 4, 6)
DELAY_POOL = (0, 2, 4, 4, 4, 6, 6, 6)


def load_slow(config_dir, checkpoint_path, group, *, text_encoder):
    if Path(checkpoint_path).resolve() != ORIGINAL_SINGLE_FRAME_CKPT.resolve():
        raise ValueError("E008/Clean-A0 的起点必须是官方原版单帧检查点 step_034720.pt。")
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_joint_2cam224_1e-4", "model=fastwam_joint", "model.skip_dit_load_from_pretrain=true",
            "model.action_dit_pretrained_path=null", f"model.load_text_encoder={str(text_encoder).lower()}",
        ])
    base = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    base.load_checkpoint(str(checkpoint_path))
    return E006Slow(base, group)


class LoRALinear(nn.Module):
    def __init__(self, linear, rank=32, alpha=64):
        super().__init__()
        self.linear = linear
        kwargs = {"device": linear.weight.device, "dtype": linear.weight.dtype, "bias": False}
        self.down = nn.Linear(linear.in_features, rank, **kwargs)
        self.up = nn.Linear(rank, linear.out_features, **kwargs)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, tokens):
        return self.linear(tokens) + self.up(self.down(tokens)) * self.scale


class E006Slow(nn.Module):
    """全画布双视角慢环：保持分块隔离掩码，将前 d 步在途动作经 cond_gate 单向注入视频 FDM。"""

    def __init__(self, base, group):
        super().__init__()
        self.base = base
        self.group = group
        self.history_offsets, self.rope_times, self.main_only, self.committed = GROUPS[group]
        self.prefill_layer = self._prefill_layer
        self.action_layer = self._action_layer
        self.base.requires_grad_(False)
        expert = base.video_expert
        for module in (expert.patch_embedding, expert.time_embedding, expert.time_projection, expert.head):
            module.requires_grad_(True)
        for block in expert.blocks:
            block.modulation.requires_grad_(True)
            if self.committed:
                block.cond_gate = nn.Parameter(block.modulation.new_zeros(()))
            for index in (0, 2):
                block.ffn[index] = LoRALinear(block.ffn[index])
            for attention in (block.self_attn, block.cross_attn):
                for name in ("q", "k", "v", "o"):
                    setattr(attention, name, LoRALinear(getattr(attention, name)))
        base.action_expert.requires_grad_(True)
        base.proprio_encoder.requires_grad_(True)

    def _video_inputs(self, history, future, time, context, context_mask):
        expert = self.base.video_expert
        past = expert.patchify(history)
        upcoming = expert.patchify(future)
        _, _, _, h, w = past.shape
        fw = upcoming.shape[-1]
        history_tokens = 3 * h * w
        future_tokens = FUTURE_SLOTS * h * fw
        timesteps = torch.cat((time.new_zeros((time.shape[0], history_tokens)), time[:, None].expand(-1, future_tokens)), dim=1)
        embeddings = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, timesteps.flatten())).unflatten(0, timesteps.shape)
        modulations = expert.time_projection(embeddings).unflatten(-1, (6, expert.hidden_dim))
        patches = torch.cat((rearrange(past, "b c t h w -> b (t h w) c"), rearrange(upcoming, "b c t h w -> b (t h w) c")), dim=1)
        freqs = expert.get_freqs(self.rope_times[-1] + 1, h, w).unflatten(0, (-1, h, w))
        past_freqs = freqs[list(self.rope_times[:3])].flatten(0, 2)
        future_freqs = freqs[list(self.rope_times[3:]), :, :fw].flatten(0, 2)
        return (
            patches, torch.cat((past_freqs, future_freqs)), modulations,
            expert.text_embedding(context), context_mask[:, None].expand(-1, history_tokens + future_tokens, -1),
            embeddings[:, history_tokens:], history_tokens, h, fw,
        )

    def _action_inputs(self, action, time, context, context_mask):
        expert = self.base.action_expert
        embeddings = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, time.flatten())).unflatten(0, time.shape)
        return (
            expert.action_encoder(action), expert.get_freqs(action.shape[1]),
            expert.time_projection(embeddings).unflatten(-1, (6, expert.hidden_dim)),
            expert.text_embedding(context), context_mask[:, None].expand(-1, action.shape[1], -1),
        )

    @staticmethod
    def _attention_mask(history, video, clean_action):
        batch, horizon = clean_action.shape
        video_mask = torch.ones((video, video), dtype=torch.bool, device=clean_action.device)
        video_mask[:history, history:] = False
        action_mask = torch.ones((batch, 1, horizon, video + horizon), dtype=torch.bool, device=clean_action.device)
        # 所有动作均可读历史。干净前缀只与干净前缀互看并供视频前向动力学读取；
        # 待生成动作只与待生成动作互看并读取未来视频，保持训练与推理掩码一致。
        action_mask[:, :, :, history:video] = (~clean_action)[:, None, :, None]
        action_mask[:, :, :, video:] = (clean_action[:, :, None] == clean_action[:, None, :])[:, None]
        return video_mask, action_mask

    def _video_attention(self, block, video_parts, video_mask, history, prefix_kv=None, active_rows=None, prefix_mask=None):
        vq, vk, vv = video_parts[:3]
        heads = self.base.mot.num_heads
        main = flash_attention(vq, vk, vv, heads, video_mask)
        if prefix_kv is None:
            return main
        ak, av = prefix_kv
        future = main[:, history:]
        query = vq[:, history:]
        if active_rows is None:
            future = future + block.cond_gate * flash_attention(query, ak, av, heads)
        else:
            conditioned = flash_attention(query[active_rows], ak[active_rows], av[active_rows], heads, prefix_mask)
            future = future.index_add(0, active_rows, block.cond_gate * conditioned)
        return torch.cat((main[:, :history], future), dim=1)

    def _joint_layer(self, video_block, action_block, video, action, masks, history, active_rows, prefix_mask):
        vx, vf, vt, vc, vm = video
        ax, af, at, ac, am = action
        video_mask, action_mask = masks
        mot = self.base.mot
        vp = mot._build_expert_attention_io(self.base.video_expert, video_block, vx, vf, vt)
        ap = mot._build_expert_attention_io(self.base.action_expert, action_block, ax, af, at)
        vk, vv = vp[1:3]
        aq, ak, av = ap[:3]
        prefix_kv = (ak, av) if len(active_rows) else None
        video_mixed = self._video_attention(video_block, vp, video_mask, history, prefix_kv, active_rows, prefix_mask)
        action_mixed = flash_attention(aq, torch.cat((vk, ak), dim=1), torch.cat((vv, av), dim=1), mot.num_heads, action_mask)
        return (self._post_block(video_block, vp, video_mixed, vc, vm),
                self._post_block(action_block, ap, action_mixed, ac, am))

    def _joint(self, video, action, clean):
        vx, vf, vt, vc, vm = video[:5]
        ax, af, at, ac, am = action
        embeddings, history_tokens, h, fw = video[5:]
        masks = self._attention_mask(history_tokens, vx.shape[1], clean)
        active_rows = clean.any(dim=1).nonzero(as_tuple=True)[0]
        prefix_mask = clean[active_rows, None, None, :]
        for vb, ab in zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True):
            layer = partial(self._joint_layer, vb, ab)
            inputs = ((vx, vf, vt, vc, vm), (ax, af, at, ac, am), masks, history_tokens, active_rows, prefix_mask)
            vx, ax = checkpoint(layer, *inputs, use_reentrant=False) if self.training else layer(*inputs)
        return self.base.video_expert.post(vx[:, history_tokens:], embeddings, FUTURE_SLOTS, h, fw), self.base.action_expert.post(ax)

    @staticmethod
    def sample_delays(size, committed):
        if not committed:
            return torch.zeros(size, dtype=torch.long)
        ta_choices = torch.tensor(DELAY_TA1000_POOL, dtype=torch.long)
        pool = torch.tensor(DELAY_POOL, dtype=torch.long)
        head = min(len(ta_choices), size)
        first = ta_choices[torch.randperm(len(ta_choices))[:head]]
        rest_count = size - head
        if rest_count <= 0:
            return first
        repeats = (rest_count + len(pool) - 1) // len(pool)
        rest = pool.repeat(repeats)[torch.randperm(repeats * len(pool))[:rest_count]]
        return torch.cat((first, rest))

    def sample_clean_a0_ta(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample full-batch action timesteps with strictly min(4, size) forced pure-noise endpoints.

        Returns (ta, forced_endpoint_mask) after random permutation so callers verify the forced-endpoint
        count via the boolean mask (immune to BF16 rounding of continuous samples to 1000.0).
        """
        device, dtype = self.base.device, self.base.torch_dtype
        action_sched = self.base.train_action_scheduler
        n_forced = min(4, size)
        ta = action_sched.sample_training_t(size, device, dtype)
        forced = torch.zeros((size,), dtype=torch.bool, device=device)
        ta[:n_forced] = action_sched.num_train_timesteps
        forced[:n_forced] = True
        perm = torch.randperm(size, device=device)
        return ta[perm], forced[perm]

    def forward(self, batch, state_normalizer=None, *, zero_baseline=False, ta=None):
        device, dtype = self.base.device, self.base.torch_dtype
        history = batch["history"].to(device, dtype=dtype, non_blocking=True)
        future = batch["future"].to(device, dtype=dtype, non_blocking=True)
        action = batch["action"].to(device, dtype=dtype, non_blocking=True)
        if self.main_only:
            future = future[..., :future.shape[-1] // 2]

        size = len(history)
        delays = self.sample_delays(size, self.committed)
        proprio = batch["proprio"]
        context, context_mask = self.base._append_proprio_to_context(
            batch["context"].to(device, dtype=dtype, non_blocking=True),
            batch["context_mask"].to(device, non_blocking=True),
            proprio,
        )

        video_sched, action_sched = self.base.train_video_scheduler, self.base.train_action_scheduler
        tv = torch.full((size,), float(video_sched.num_train_timesteps), device=device, dtype=dtype)
        if ta is None:
            ta, _ = self.sample_clean_a0_ta(size)
        else:
            ta = ta.to(device=device, dtype=dtype)
        video_noise, action_noise = torch.randn_like(future), torch.randn_like(action)
        clean = torch.arange(action.shape[1], device=device)[None, :] < delays.to(device)[:, None]
        video_target = video_sched.training_target(future, video_noise, tv).float()
        action_target = action_sched.training_target(action, action_noise, ta).float()
        if zero_baseline:
            video_error = video_target.square().mean(dim=1)
            action_error = action_target.square().mean(dim=2)
        else:
            noisy_action = torch.where(clean[..., None], action, action_sched.add_noise(action, action_noise, ta))
            video = self._video_inputs(history, video_noise, tv, context, context_mask)
            encoded_action = self._action_inputs(noisy_action, torch.where(clean, 0, ta[:, None]), context, context_mask)
            pred_video, pred_action = self._joint(video, encoded_action, clean)
            video_error = (pred_video.float() - video_target).square().mean(dim=1)
            action_error = (pred_action.float() - action_target).square().mean(dim=2)
        action_mse = (action_error * ~clean).sum(dim=1) / (~clean).sum(dim=1)
        video_loss = self.base.loss_lambda_video * video_error.mean()
        action_loss = self.base.loss_lambda_action * action_mse.mean()
        return video_loss + action_loss, dict(video_loss=video_loss.detach(), action_loss=action_loss.detach(),
                                              video_mse=video_error.detach().mean(), action_mse=action_mse.detach().mean())

    def compile_inference(self):
        self.prefill_layer = torch.compile(self._prefill_layer, fullgraph=True, dynamic=False)
        self.action_layer = torch.compile(self._action_layer, fullgraph=True, dynamic=False)

    def _post_block(self, block, parts, mixed, context, mask):
        residual, gate, shift, scale, mlp_gate = parts[3:8]
        return self.base.mot._apply_expert_post_block_tensor(
            block, residual, mixed, gate, shift, scale, mlp_gate, context, mask,
        )

    def _prefill_layer(self, video_block, action_block, video, prefix, masks, history):
        vx, vf, vt, vc, vm = video
        mot = self.base.mot
        video_parts = mot._build_expert_attention_io(self.base.video_expert, video_block, vx, vf, vt)
        vk, vv = video_parts[1:3]
        video_mask, action_mask = masks
        if prefix is None:
            video_mixed = self._video_attention(video_block, video_parts, video_mask, history)
            return self._post_block(video_block, video_parts, video_mixed, vc, vm), None, vk, vv

        ax, af, at, ac, am = prefix
        action_parts = mot._build_expert_attention_io(self.base.action_expert, action_block, ax, af, at)
        aq, ak, av = action_parts[:3]
        video_mixed = self._video_attention(video_block, video_parts, video_mask, history, (ak, av))
        action_mixed = flash_attention(aq, torch.cat((vk, ak), dim=1), torch.cat((vv, av), dim=1), mot.num_heads, action_mask)
        return (self._post_block(video_block, video_parts, video_mixed, vc, vm),
                self._post_block(action_block, action_parts, action_mixed, ac, am), vk, vv)

    def _action_layer(self, block, action, key, value, mask):
        ax, af, at, ac, am = action
        mot = self.base.mot
        parts = mot._build_expert_attention_io(self.base.action_expert, block, ax, af, at)
        aq, ak, av = parts[:3]
        mixed = flash_attention(aq, torch.cat((key, ak), dim=1), torch.cat((value, av), dim=1), mot.num_heads, mask)
        return self._post_block(block, parts, mixed, ac, am)

    @torch.inference_mode()
    def predict(self, history, prefix, proprio, context, context_mask, *, action_steps, seed=0):
        """预测未来四个潜槽和十六步动作，批内广播单样本初始噪声以保证在线与离线逐元素一致。"""
        device, dtype = self.base.device, self.base.torch_dtype
        prefix = prefix.to(device, dtype=dtype)
        if not self.committed and prefix.shape[1]:
            raise ValueError("A0 的预测不得接收动作前缀。")
        if action_steps not in (1, 4):
            raise ValueError("E008 的动作推理只支持 1 步或 4 步。")
        batch, channels, _, height, width = history.shape
        width = width // 2 if self.main_only else width
        action_dim = self.base.action_expert.action_dim
        future = torch.randn((1, channels, FUTURE_SLOTS, height, width), generator=torch.Generator().manual_seed(seed)).expand(batch, -1, -1, -1, -1).clone().to(device, dtype=dtype)
        action = torch.randn((1, 16, action_dim), generator=torch.Generator().manual_seed(seed)).expand(batch, -1, -1).clone().to(device, dtype=dtype)
        context, context_mask = self.base._append_proprio_to_context(context, context_mask, proprio)
        vs, acs = self.base.infer_video_scheduler, self.base.infer_action_scheduler
        video_time, video_delta = vs.build_inference_schedule(1, device, dtype)
        action_times, action_deltas = acs.build_inference_schedule(action_steps, device, dtype)

        video = self._video_inputs(history, future, video_time.expand(batch), context, context_mask)
        vx, *fixed_video = video[:5]
        video_length, history_length = vx.shape[1], video[6]
        prefix_len = prefix.shape[1]
        clean = torch.arange(16, device=device)[None, :] < torch.full((batch, 1), prefix_len, device=device)
        video_mask, action_mask = self._attention_mask(history_length, video_length, clean)
        prefill_masks = (video_mask, action_mask[:, :, :prefix_len, :video_length + prefix_len].contiguous())
        prefix_inputs = None
        if prefix_len:
            prefix_inputs = self._action_inputs(prefix, prefix.new_zeros((batch, prefix_len)), context, context_mask)
        keys = []
        values = []
        for vb, ab in zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True):
            vx, px, key, value = self.prefill_layer(vb, ab, (vx, *fixed_video), prefix_inputs, prefill_masks, history_length)
            if prefix_inputs is not None:
                prefix_inputs = (px, *prefix_inputs[1:])
            keys.append(key)
            values.append(value)
        predicted_velocity = self.base.video_expert.post(vx[:, history_length:], video[5], FUTURE_SLOTS, video[7], video[8])
        future = vs.step(predicted_velocity, video_delta[0], future)

        for time, delta in zip(action_times, action_deltas, strict=True):
            action[:, :prefix_len] = prefix
            action_inputs = self._action_inputs(action, torch.where(clean, 0, time), context, context_mask)
            ax, *fixed_action = action_inputs
            for block, key, value in zip(self.base.action_expert.blocks, keys, values, strict=True):
                ax = self.action_layer(block, (ax, *fixed_action), key, value, action_mask)
            action = acs.step(self.base.action_expert.post(ax), delta, action)
        action[:, :prefix_len] = prefix
        return action, future
