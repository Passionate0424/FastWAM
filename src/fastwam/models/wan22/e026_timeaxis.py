"""E026 time-axis condition model (groups C/V/P).

Adds two new time-axis pathways on top of E025 (E23Slow):
- action condition projection Linear(10, 6*H_action), zero-initialized, gated by d>0;
- video sequence encoder + position embedding (0..5) + 10 cross-attention layers
  after exo adapters, with zero-initialized scalar residual gates.

d>4 rows run an auxiliary video path with r=d while the main path uses
r=min(d,4). Per-layer action K/V uses main history/+4 and auxiliary +8/+12/+16.
C/V/P share identical shape, seed, and initialization stream.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.checkpoint import checkpoint

from fastwam.datasets.lerobot.e006_dataset import DYNAMIC_STATS, FUTURE_SLOTS
from fastwam.models.wan22.e021_slow import E021_VIDEO_ADAPTER_LAYERS
from fastwam.models.wan22.e023_slow import E23Slow
from fastwam.models.wan22.wan_video_dit import flash_attention
from fastwam.timeaxis_condition import ACTION_COND_DIM, COND_DIM, MAX_D

TIMEAXIS_INIT_SEED = 20261229
TIMEAXIS_GROUPS = ("C", "V", "P")


class TimeAxisCrossAttention(nn.Module):
    """Future-slot query cross-attention over the encoded condition sequence."""

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} not divisible by num_heads={num_heads}")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.k_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.res_gate = nn.Parameter(torch.zeros(()))

    def forward(self, queries: torch.Tensor, seq: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        if queries.ndim != 3 or seq.ndim != 3 or seq_mask.ndim != 2:
            raise ValueError("unexpected TimeAxisCrossAttention input ranks")
        if seq.shape[1] != MAX_D or seq_mask.shape != seq.shape[:2]:
            raise ValueError(f"seq/seq_mask shape mismatch: {tuple(seq.shape)} vs {tuple(seq_mask.shape)}")
        if not bool(seq_mask.any().item()):
            return queries
        q = self.q_proj(self.q_norm(queries))
        k = self.k_proj(self.k_norm(seq))
        v = self.v_proj(seq)
        mask = seq_mask[:, None, None, :].to(torch.bool)
        out = flash_attention(q, k, v, self.num_heads, mask)
        return queries + self.res_gate * self.o_proj(out)


class E026TimeAxisSlow(E23Slow):
    """E025 model with deterministic time-axis condition pathways."""

    def __init__(self, base, *, condition_group: str, **kwargs):
        if condition_group not in TIMEAXIS_GROUPS:
            raise ValueError(f"condition_group must be in {TIMEAXIS_GROUPS}, got {condition_group!r}")
        kwargs.pop("motion_head_enabled", None)
        super().__init__(base, motion_head_enabled=False, **kwargs)
        self.condition_group = str(condition_group)
        self.timeaxis_init_seed = int(TIMEAXIS_INIT_SEED)
        device, dtype = self.base.device, self.base.torch_dtype
        if isinstance(device, str):
            device = torch.device(device)
        action_hidden = int(self.base.action_expert.hidden_dim)
        video_hidden = int(self.base.video_expert.hidden_dim)
        self.video_hidden = video_hidden
        self.action_hidden = action_hidden
        self.timeaxis_layers = int(len(self.video_adapters))
        if self.timeaxis_layers != E021_VIDEO_ADAPTER_LAYERS:
            raise RuntimeError(
                f"expected {E021_VIDEO_ADAPTER_LAYERS} video adapter layers, got {self.timeaxis_layers}"
            )

        # Identical initialization stream for C/V/P, isolated from parent RNG.
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.timeaxis_init_seed)
            self.action_cond_proj = nn.Linear(ACTION_COND_DIM, 6 * action_hidden, bias=False)
            nn.init.zeros_(self.action_cond_proj.weight)
            self.video_seq_encoder = nn.Linear(ACTION_COND_DIM, video_hidden)
            self.video_seq_pos = nn.Parameter(torch.empty(MAX_D, video_hidden))
            nn.init.normal_(self.video_seq_pos, mean=0.0, std=0.02)
            self.timeaxis_attns = nn.ModuleList(
                [TimeAxisCrossAttention(video_hidden, int(self.base.mot.num_heads)) for _ in range(self.timeaxis_layers)]
            )
        self.action_cond_proj = self.action_cond_proj.to(device=device, dtype=dtype)
        self.video_seq_encoder = self.video_seq_encoder.to(device=device, dtype=dtype)
        self.video_seq_pos = nn.Parameter(self.video_seq_pos.detach().to(device=device, dtype=dtype))
        self.timeaxis_attns = self.timeaxis_attns.to(device=device, dtype=dtype)

        self.timeaxis_param_names = frozenset(
            name
            for name, _ in self.named_parameters()
            if name.startswith(("action_cond_proj.", "video_seq_encoder.", "video_seq_pos", "timeaxis_attns."))
        )
        self.e026_export_keys = frozenset(set(self.e021_export_keys) | set(self.timeaxis_param_names))
        self.timeaxis_contract = {
            "max_d": MAX_D,
            "d_levels": [0, 2, 4, 6],
            "dual_path_threshold": 4,
            "action_steps_assert": 1,
            "video_seq_layers": self.timeaxis_layers,
            "condition_group": self.condition_group,
            "init_seed": self.timeaxis_init_seed,
        }

    # ------------------------------------------------------------------
    # Condition features
    # ------------------------------------------------------------------
    def _condition_tensors(self, d, z_seq, z_last, *, device, dtype):
        d = d.to(device=device, dtype=torch.long).reshape(-1)
        if d.shape[0] < 1:
            raise ValueError("empty condition batch")
        if (d < 0).any() or (d > MAX_D).any():
            raise ValueError(f"d out of range [0,{MAX_D}]: {d.tolist()}")
        bsz = d.shape[0]
        if z_seq.shape != (bsz, MAX_D, COND_DIM):
            raise ValueError(f"z_seq shape {tuple(z_seq.shape)} != ({bsz},{MAX_D},{COND_DIM})")
        if z_last.shape != (bsz, COND_DIM):
            raise ValueError(f"z_last shape {tuple(z_last.shape)} != ({bsz},{COND_DIM})")
        z_seq = z_seq.to(device=device, dtype=torch.float32)
        z_last = z_last.to(device=device, dtype=torch.float32)
        if not torch.isfinite(z_seq).all().item() or not torch.isfinite(z_last).all().item():
            raise ValueError("condition features contain non-finite values")
        from fastwam.timeaxis_condition import D_LEVELS
        bad = sorted(set(int(x) for x in d.tolist()) - set(D_LEVELS))
        if bad:
            raise ValueError(f"d levels must be in {D_LEVELS}, got {bad}")
        return d, z_seq, z_last

    def _seq_features(self, r_vec, z_rows, *, device, dtype):
        n = int(r_vec.shape[0])
        if n == 0:
            return (
                torch.empty((0, MAX_D, self.video_hidden), device=device, dtype=dtype),
                torch.empty((0, MAX_D), device=device, dtype=torch.bool),
                torch.empty((0, MAX_D, ACTION_COND_DIM), device=device, dtype=torch.float32),
            )
        valid = torch.arange(MAX_D, device=device)[None, :] < r_vec[:, None]
        seq_input = torch.zeros((n, MAX_D, ACTION_COND_DIM), device=device, dtype=torch.float32)
        seq_input[:, :, 0] = (r_vec.to(torch.float32)[:, None] / float(MAX_D)) * valid.to(torch.float32)
        if self.condition_group == "V":
            seq_input[:, :, 1:] = z_rows.to(torch.float32) * valid[:, :, None].to(torch.float32)
        tokens = self.video_seq_encoder(seq_input.to(device=device, dtype=dtype))
        tokens = tokens + self.video_seq_pos[None, :, :]
        return tokens, valid, seq_input

    def _action_cond_delta(self, d, z_last, *, device, dtype):
        bsz = d.shape[0]
        act = torch.zeros((bsz, ACTION_COND_DIM), device=device, dtype=torch.float32)
        act[:, 0] = d.to(torch.float32) / float(MAX_D)
        if self.condition_group in ("V", "P"):
            act[:, 1:] = z_last.to(device=device, dtype=torch.float32)
        proj = self.action_cond_proj(act.to(dtype=dtype)).view(bsz, 1, 6, self.action_hidden)
        active = (d > 0).to(dtype=dtype)[:, None, None, None]
        return proj * active

    def _action_inputs_timeaxis(self, action, time, context, context_mask, action_delta):
        ax, af, at, ac, am = self._action_inputs(action, time, context, context_mask)
        if action_delta is not None:
            at = at + action_delta
        return ax, af, at, ac, am

    # ------------------------------------------------------------------
    # Layer computation
    # ------------------------------------------------------------------
    def _video_path_update(
        self,
        video_block,
        v_adapter,
        timeaxis_attn,
        is_seq_layer: bool,
        history_tokens: int,
        vx,
        vf,
        vt,
        vc,
        vm,
        video_mask,
        motion,
        seq_tokens,
        seq_mask,
        use_all_rows: bool,
    ):
        mot = self.base.mot
        vp = mot._build_expert_attention_io(self.base.video_expert, video_block, vx, vf, vt)
        pre_k, pre_v = vp[1], vp[2]
        video_mixed = self._video_attention(video_block, vp, video_mask, history_tokens)
        new_vx = self._post_block(video_block, vp, video_mixed, vc, vm)
        if v_adapter is not None and motion is not None:
            new_vx = torch.cat(
                (new_vx[:, :history_tokens], v_adapter(new_vx[:, history_tokens:], motion)), dim=1
            )
        if is_seq_layer:
            active = (
                torch.ones((new_vx.shape[0],), device=new_vx.device, dtype=torch.bool)
                if use_all_rows
                else seq_mask.any(dim=1)
            )
            if bool(active.any().item()):
                rows = active.nonzero(as_tuple=True)[0]
                future = new_vx[:, history_tokens:]
                out = timeaxis_attn(
                    future.index_select(0, rows),
                    seq_tokens.index_select(0, rows),
                    seq_mask.index_select(0, rows),
                )
                future = future.index_copy(0, rows, out)
                new_vx = torch.cat((new_vx[:, :history_tokens], future), dim=1)
        return new_vx, pre_k, pre_v

    @staticmethod
    def _merge_hybrid_kv(main_k, main_v, aux_k, aux_v, aux_idx, tail_start):
        tail_k = main_k[:, tail_start:].index_copy(0, aux_idx, aux_k[:, tail_start:])
        tail_v = main_v[:, tail_start:].index_copy(0, aux_idx, aux_v[:, tail_start:])
        return (
            torch.cat((main_k[:, :tail_start], tail_k), dim=1),
            torch.cat((main_v[:, :tail_start], tail_v), dim=1),
        )

    def _layer_core(
        self,
        video_block,
        action_block,
        v_adapter,
        timeaxis_attn,
        has_aux: bool,
        is_seq_layer: bool,
        history_tokens: int,
        slot_tokens: int,
        main_vx,
        main_vf,
        main_vt,
        main_vc,
        main_vm,
        aux_vx,
        aux_vf,
        aux_vt,
        aux_vc,
        aux_vm,
        ax,
        af,
        at,
        ac,
        am,
        video_mask,
        action_mask,
        motion,
        seq_main,
        seq_mask_main,
        seq_aux,
        seq_mask_aux,
        aux_idx,
        active_main,
    ):
        main_new, main_k, main_v = self._video_path_update(
            video_block, v_adapter, timeaxis_attn, is_seq_layer, history_tokens,
            main_vx, main_vf, main_vt, main_vc, main_vm,
            video_mask, motion, seq_main, seq_mask_main, False,
        )
        aux_new = aux_vx
        hyb_k, hyb_v = main_k, main_v
        if has_aux:
            motion_aux = motion.index_select(0, aux_idx) if motion is not None else None
            aux_new, aux_k, aux_v = self._video_path_update(
                video_block, v_adapter, timeaxis_attn, is_seq_layer, history_tokens,
                aux_vx, aux_vf, aux_vt, aux_vc, aux_vm,
                video_mask, motion_aux, seq_aux, seq_mask_aux, True,
            )
            tail_start = history_tokens + slot_tokens
            hyb_k, hyb_v = self._merge_hybrid_kv(main_k, main_v, aux_k, aux_v, aux_idx, tail_start)

        mot = self.base.mot
        parts = mot._build_expert_attention_io(self.base.action_expert, action_block, ax, af, at)
        aq, ak, av = parts[:3]
        mixed = flash_attention(
            aq,
            torch.cat((hyb_k, ak), dim=1),
            torch.cat((hyb_v, av), dim=1),
            mot.num_heads,
            action_mask,
        )
        action_new = self._post_block(action_block, parts, mixed, ac, am)
        return main_new, aux_new, action_new, hyb_k, hyb_v

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------
    def forward(
        self,
        batch: dict,
        state_normalizer=None,
        *,
        zero_baseline: bool = False,
        endpoint_only: bool = False,
        sampled: dict[str, torch.Tensor] | None = None,
        return_loss_terms: bool = False,
        motion_norm_denom: float | None = None,
        action_norm_denom: float | None = None,
    ):
        device, dtype = self.base.device, self.base.torch_dtype
        history = batch["history"].to(device, dtype=dtype, non_blocking=True)
        future = batch["future"].to(device, dtype=dtype, non_blocking=True)
        action = batch["action"].to(device, dtype=dtype, non_blocking=True)
        exo_hist = batch["exo_hist"].to(device, non_blocking=True)
        if "d" not in batch or "z_seq" not in batch or "z_last" not in batch:
            raise KeyError("E026 forward requires d, z_seq, z_last in batch")
        d, z_seq, z_last = self._condition_tensors(
            batch["d"], batch["z_seq"], batch["z_last"], device=device, dtype=dtype
        )
        size = len(history)
        if d.shape[0] != size:
            raise ValueError(f"d batch size {d.shape[0]} != history batch {size}")

        if sampled is None:
            sampled = self.sample_batch_noise_and_times(
                size, tuple(future.shape[1:]), tuple(action.shape[1:]), endpoint_only=endpoint_only
            )
        tv, ta = sampled["tv"], sampled["ta"]
        video_noise, action_noise = sampled["video_noise"], sampled["action_noise"]

        context, context_mask = self.base._append_proprio_to_context(
            batch["context"].to(device, dtype=dtype, non_blocking=True),
            batch["context_mask"].to(device, non_blocking=True),
            batch["proprio"],
        )
        video_sched, action_sched = self.base.train_video_scheduler, self.base.train_action_scheduler
        prefix_mask = torch.arange(action.shape[1], device=device)[None, :] < d[:, None]
        clean = torch.zeros((size, 16), device=device, dtype=torch.bool)
        suffix_mask = ~prefix_mask
        video_target = video_sched.training_target(future, video_noise, tv).float()
        action_target = action_sched.training_target(action, action_noise, ta).float()

        if zero_baseline:
            vel_err = -video_target
            action_error = action_target.square().mean(dim=2)
        else:
            is_v_endpoint = (tv >= float(video_sched.num_train_timesteps) - 1e-3)[:, None, None, None, None]
            noisy_video = torch.where(
                is_v_endpoint,
                video_noise,
                video_sched.add_noise(future, video_noise, tv).to(dtype=dtype),
            )
            noisy_action = torch.where(
                prefix_mask[..., None],
                action_noise,
                action_sched.add_noise(action, action_noise, ta),
            )
            action_time = torch.where(
                prefix_mask,
                torch.full_like(ta[:, None], float(action_sched.num_train_timesteps)),
                ta[:, None].expand(-1, action.shape[1]),
            )
            motion, _z4d, _prior_f = self.exo_encoder.forward_with_aux(exo_hist)
            video = self._video_inputs(history, noisy_video, tv, context, context_mask)
            action_delta = self._action_cond_delta(d, z_last, device=device, dtype=dtype)
            encoded_action = self._action_inputs_timeaxis(
                noisy_action, action_time, context, context_mask, action_delta
            )

            main_vx, main_vf, main_vt, main_vc, main_vm = video[:5]
            embeddings, history_tokens, h, fw = video[5:]
            slot_tokens = int(h * fw)
            total_tokens = main_vx.shape[1]
            video_mask, action_mask = self._attention_mask(history_tokens, total_tokens, clean)

            r_main = torch.clamp(d, max=4)
            seq_main_tokens, seq_mask_main, _ = self._seq_features(
                r_main, z_seq, device=device, dtype=dtype
            )
            active_main = seq_mask_main.any(dim=1)
            aux_idx = (d > 4).nonzero(as_tuple=True)[0]
            has_aux = bool(aux_idx.numel() > 0)
            if has_aux:
                aux_video = self._video_inputs(
                    history.index_select(0, aux_idx),
                    noisy_video.index_select(0, aux_idx),
                    tv.index_select(0, aux_idx),
                    context.index_select(0, aux_idx),
                    context_mask.index_select(0, aux_idx),
                )
                aux_vx, aux_vf, aux_vt, aux_vc, aux_vm = aux_video[:5]
                aux_seq_tokens, seq_mask_aux, _ = self._seq_features(
                    d.index_select(0, aux_idx), z_seq.index_select(0, aux_idx),
                    device=device, dtype=dtype,
                )
            else:
                aux_vx = main_vx[:0]
                aux_vf, aux_vt, aux_vc, aux_vm = main_vf[:0], main_vt[:0], main_vc[:0], main_vm[:0]
                aux_seq_tokens = seq_main_tokens[:0]
                seq_mask_aux = seq_mask_main[:0]
                aux_idx = torch.empty((0,), device=device, dtype=torch.long)

            ax, af, at, ac, am = encoded_action
            keys, values = [], []
            attns = self.timeaxis_attns
            for i, (vb, ab) in enumerate(
                zip(self.base.video_expert.blocks, self.base.action_expert.blocks, strict=True)
            ):
                va = self.video_adapters[i] if i < len(self.video_adapters) else None
                cross = attns[i] if i < len(attns) else None
                layer_fn = partial(
                    self._layer_core,
                    vb, ab, va, cross, has_aux, cross is not None, history_tokens, slot_tokens,
                )
                layer_inputs = (
                    main_vx, main_vf, main_vt, main_vc, main_vm,
                    aux_vx, aux_vf, aux_vt, aux_vc, aux_vm,
                    ax, af, at, ac, am,
                    video_mask, action_mask, motion,
                    seq_main_tokens, seq_mask_main, aux_seq_tokens, seq_mask_aux,
                    aux_idx, active_main,
                )
                if self.training:
                    main_vx, aux_vx, ax, hk, hv = checkpoint(layer_fn, *layer_inputs, use_reentrant=False)
                else:
                    main_vx, aux_vx, ax, hk, hv = layer_fn(*layer_inputs)
                keys.append(hk)
                values.append(hv)

            future_final = main_vx[:, history_tokens:]
            if has_aux:
                tail = future_final[:, slot_tokens:].index_copy(
                    0, aux_idx, aux_vx[:, history_tokens + slot_tokens:]
                )
                future_final = torch.cat((future_final[:, :slot_tokens], tail), dim=1)
            pred_video = self.base.video_expert.post(future_final, embeddings, FUTURE_SLOTS, h, fw)
            pred_action = self.base.action_expert.post(ax)
            vel_err = pred_video.float() - video_target
            action_error = (pred_action.float() - action_target).square().mean(dim=2)

        sq_err = vel_err.square().mean(dim=1)
        main_err = sq_err[:, :, :, :13]
        wrist_err = sq_err[:, :, :, 15:]
        m_k, roi_mask, arm_mask = self._compute_roi_weights(batch, main_err)
        l_uniform = 0.5 * main_err.mean() + 0.5 * wrist_err.mean()
        l_exo_roi = 0.5 * (m_k * main_err).mean()
        main_vel_err = vel_err[:, :, :, :, :13]
        l_diff = (main_vel_err[:, :, 1:] - main_vel_err[:, :, :-1]).square().mean()
        roi_err_sum = main_err[roi_mask].sum() if roi_mask.any() else main_err.new_zeros(())
        roi_err_count = roi_mask.sum().to(dtype=main_err.dtype)
        mode_roi_video_mse = roi_err_sum / roi_err_count.clamp_min(1.0)
        bg_mask = ~roi_mask
        bg_main_mse = main_err[bg_mask].mean() if bg_mask.any() else main_err.new_zeros(())
        if "task_roi_fut" not in batch:
            raise KeyError("E026 forward requires task_roi_fut for same-denominator diagnostics")
        task_eval_mask = batch["task_roi_fut"].to(device=main_err.device, dtype=torch.float32).detach() > 0.05
        if task_eval_mask.shape != main_err.shape:
            raise ValueError(
                f"task_roi_fut shape {tuple(task_eval_mask.shape)} != main_err {tuple(main_err.shape)}"
            )
        task_bg_mask = ~task_eval_mask
        task_roi_err_sum = main_err[task_eval_mask].sum() if task_eval_mask.any() else main_err.new_zeros(())
        task_roi_err_count = task_eval_mask.sum().to(dtype=main_err.dtype)
        task_bg_err_sum = main_err[task_bg_mask].sum() if task_bg_mask.any() else main_err.new_zeros(())
        task_bg_err_count = task_bg_mask.sum().to(dtype=main_err.dtype)
        task_roi_video_loss = task_roi_err_sum / task_roi_err_count.clamp_min(1.0)
        task_bg_main_mse = task_bg_err_sum / task_bg_err_count.clamp_min(1.0)

        per_sample_act = (action_error * suffix_mask).sum(dim=1) / suffix_mask.sum(dim=1)
        act_mask = batch.get("action_loss_mask")
        if act_mask is not None:
            w = act_mask.to(device=per_sample_act.device, dtype=per_sample_act.dtype)
            if w.shape != (size,):
                raise ValueError(f"action_loss_mask shape {tuple(w.shape)} != ({size},)")
            w_sum = w.sum()
            if action_norm_denom is not None:
                denom_a = float(action_norm_denom)
                if denom_a <= 0.0:
                    raise ValueError(f"global action_norm_denom must be > 0, got {denom_a}")
                action_mse = (per_sample_act * w).sum() / denom_a if w_sum.item() > 0.0 else per_sample_act.sum() * 0.0
            else:
                action_mse = (per_sample_act * w).sum() / w_sum if w_sum.item() > 0.0 else per_sample_act.sum() * 0.0
            action_unmasked_mse = per_sample_act.detach().mean()
            action_mask_sum = w_sum.detach()
        else:
            action_mse = per_sample_act.mean()
            action_unmasked_mse = action_mse.detach()
            action_mask_sum = torch.tensor(float(size), device=per_sample_act.device, dtype=per_sample_act.dtype)

        eff_alpha = 0.0 if self.roi_mode == "uniform" else self.roi_alpha
        loss_lambda_video = float(self.base.loss_lambda_video)
        loss_lambda_action = float(self.base.loss_lambda_action)
        term_uniform = loss_lambda_video * l_uniform
        term_roi = loss_lambda_video * eff_alpha * l_exo_roi
        term_diff = loss_lambda_video * self.diff_weight * l_diff
        term_action = loss_lambda_action * action_mse
        video_loss = term_uniform + term_roi + term_diff
        total_loss = video_loss + term_action

        z_zero = main_err.new_zeros(())
        d_valid = d if not zero_baseline else torch.zeros_like(d)
        metrics = {
            "non_motion_loss": total_loss.detach(),
            "non_motion_loss_tensor": total_loss,
            "video_loss_tensor": video_loss,
            "action_term_exact": term_action,
            "video_loss": video_loss.detach(),
            "action_loss": term_action.detach(),
            "video_mse": l_uniform.detach(),
            "full_canvas_mse": sq_err.detach().mean(),
            "l_uniform": l_uniform.detach(),
            "l_exo_roi": l_exo_roi.detach(),
            "l_diff": l_diff.detach(),
            "main_mse": main_err.detach().mean(),
            "wrist_mse": wrist_err.detach().mean(),
            "bg_main_mse": bg_main_mse.detach(),
            "exo_roi_video_loss": mode_roi_video_mse.detach(),
            "roi_err_sum": roi_err_sum.detach(),
            "roi_err_count": roi_err_count.detach(),
            "task_roi_video_loss": task_roi_video_loss.detach(),
            "task_roi_err_sum": task_roi_err_sum.detach(),
            "task_roi_err_count": task_roi_err_count.detach(),
            "task_bg_main_mse": task_bg_main_mse.detach(),
            "task_bg_err_sum": task_bg_err_sum.detach(),
            "task_bg_err_count": task_bg_err_count.detach(),
            "roi_weight_mean": m_k.detach().mean(),
            "action_mse": action_mse.detach(),
            "action_unmasked_mse": action_unmasked_mse,
            "action_mask_sum": action_mask_sum,
            "arm_mask_available": torch.tensor(arm_mask is not None, device=main_err.device),
            "arm_err_sum": (
                main_err[arm_mask].sum().detach()
                if (arm_mask is not None and arm_mask.any())
                else z_zero.detach()
            ),
            "arm_mask_count": (
                arm_mask.sum().to(dtype=main_err.dtype).detach()
                if arm_mask is not None
                else z_zero.detach()
            ),
            "arm_roi_weight_max": (
                m_k[arm_mask].max().detach()
                if (arm_mask is not None and arm_mask.any())
                else z_zero.detach()
            ),
            "cond_d_mean": d_valid.float().mean().detach(),
            "cond_d_positive_frac": (d_valid > 0).float().mean().detach(),
            "cond_aux_frac": (d_valid > 4).float().mean().detach(),
            "cond_suffix_tokens_mean": suffix_mask.float().sum(dim=1).mean().detach(),
        }
        if return_loss_terms:
            metrics["_terms"] = {
                "uniform": term_uniform,
                "roi": term_roi,
                "diff": term_diff,
                "action": term_action,
            }
        return total_loss, metrics

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def predict(
        self,
        history,
        prefix,
        proprio,
        context,
        context_mask,
        *,
        action_steps: int,
        exo_hist,
        seed: int = 0,
        return_future_kv: bool = False,
        bypass_exo: bool = False,
        d=None,
        z_seq=None,
        z_last=None,
        return_debug: bool = False,
    ):
        if int(action_steps) != 1:
            raise ValueError("E026 predict hard-asserts action_steps == 1")
        device, dtype = self.base.device, self.base.torch_dtype
        prefix = prefix.to(device, dtype=dtype)
        if prefix.shape[1] != 0:
            raise ValueError("E026 predict rejects non-empty action prefix")
        batch = history.shape[0]
        if d is None:
            d = torch.zeros((batch,), device=device, dtype=torch.long)
        elif not torch.is_tensor(d):
            d = torch.tensor(d, device=device, dtype=torch.long)
        d = d.to(device=device, dtype=torch.long).reshape(-1)
        if d.shape[0] == 1 and batch > 1:
            d = d.expand(batch).clone()
        if z_seq is None:
            z_seq = torch.zeros((batch, MAX_D, COND_DIM), device=device, dtype=torch.float32)
        elif not torch.is_tensor(z_seq):
            z_seq = torch.as_tensor(z_seq, device=device, dtype=torch.float32)
        z_seq = z_seq.to(device=device, dtype=torch.float32)
        if z_seq.ndim == 2 and z_seq.shape == (MAX_D, COND_DIM):
            z_seq = z_seq.unsqueeze(0).expand(batch, -1, -1).clone()
        if z_last is None:
            z_last = torch.zeros((batch, COND_DIM), device=device, dtype=torch.float32)
            for i in range(batch):
                di = int(d[i].item())
                if di > 0:
                    z_last[i] = z_seq[i, di - 1]
        elif not torch.is_tensor(z_last):
            z_last = torch.as_tensor(z_last, device=device, dtype=torch.float32)
        z_last = z_last.to(device=device, dtype=torch.float32)
        if z_last.ndim == 1 and z_last.shape == (COND_DIM,):
            z_last = z_last.unsqueeze(0).expand(batch, -1).clone()
        d, z_seq, z_last = self._condition_tensors(d, z_seq, z_last, device=device, dtype=dtype)

        channels, _, height, width = history.shape[1:]
        action_dim = self.base.action_expert.action_dim
        future = (
            torch.randn((1, channels, FUTURE_SLOTS, height, width), generator=torch.Generator().manual_seed(seed))
            .expand(batch, -1, -1, -1, -1)
            .clone()
            .to(device, dtype=dtype)
        )
        action = (
            torch.randn((1, 16, action_dim), generator=torch.Generator().manual_seed(seed))
            .expand(batch, -1, -1)
            .clone()
            .to(device, dtype=dtype)
        )
        context, context_mask = self.base._append_proprio_to_context(context, context_mask, proprio)
        vs, acs = self.base.infer_video_scheduler, self.base.infer_action_scheduler
        video_time, video_delta = vs.build_inference_schedule(1, device, dtype)
        action_times, action_deltas = acs.build_inference_schedule(action_steps, device, dtype)
        vtime = video_time.expand(batch)

        motion = None if bypass_exo else self.encode_motion(exo_hist.to(device=device))
        video = self._video_inputs(history, future, vtime, context, context_mask)
        main_vx, main_vf, main_vt, main_vc, main_vm = video[:5]
        embeddings, history_tokens, h, fw = video[5:]
        slot_tokens = int(h * fw)
        total_tokens = main_vx.shape[1]
        video_mask, action_mask = self._attention_mask(
            history_tokens, total_tokens, torch.zeros((batch, 16), device=device, dtype=torch.bool)
        )

        r_main = torch.clamp(d, max=4)
        seq_main_tokens, seq_mask_main, _ = self._seq_features(r_main, z_seq, device=device, dtype=dtype)
        aux_idx = (d > 4).nonzero(as_tuple=True)[0]
        has_aux = bool(aux_idx.numel() > 0)
        if has_aux:
            aux_video = self._video_inputs(
                history.index_select(0, aux_idx),
                future.index_select(0, aux_idx),
                vtime.index_select(0, aux_idx),
                context.index_select(0, aux_idx),
                context_mask.index_select(0, aux_idx),
            )
            aux_vx, aux_vf, aux_vt, aux_vc, aux_vm = aux_video[:5]
            aux_seq_tokens, seq_mask_aux, _ = self._seq_features(
                d.index_select(0, aux_idx), z_seq.index_select(0, aux_idx), device=device, dtype=dtype
            )
        else:
            aux_vx = main_vx[:0]
            aux_vf, aux_vt, aux_vc, aux_vm = main_vf[:0], main_vt[:0], main_vc[:0], main_vm[:0]
            aux_seq_tokens = seq_main_tokens[:0]
            seq_mask_aux = seq_mask_main[:0]
            aux_idx = torch.empty((0,), device=device, dtype=torch.long)

        keys, values = [], []
        dbg_hidden, dbg_k, dbg_v = [], [], []
        for i, vb in enumerate(self.base.video_expert.blocks):
            va = self.video_adapters[i] if i < len(self.video_adapters) else None
            cross = self.timeaxis_attns[i] if i < len(self.timeaxis_attns) else None
            main_vx, main_k, main_v = self._video_path_update(
                vb, va, cross, cross is not None, history_tokens,
                main_vx, main_vf, main_vt, main_vc, main_vm,
                video_mask, motion, seq_main_tokens, seq_mask_main, False,
            )
            if has_aux:
                motion_aux = motion.index_select(0, aux_idx) if motion is not None else None
                aux_vx, aux_k, aux_v = self._video_path_update(
                    vb, va, cross, cross is not None, history_tokens,
                    aux_vx, aux_vf, aux_vt, aux_vc, aux_vm,
                    video_mask, motion_aux, aux_seq_tokens, seq_mask_aux, True,
                )
                tail_start = history_tokens + slot_tokens
                hk, hv = self._merge_hybrid_kv(main_k, main_v, aux_k, aux_v, aux_idx, tail_start)
            else:
                hk, hv = main_k, main_v
            keys.append(hk)
            values.append(hv)
            if return_debug:
                dbg_hidden.append(main_vx[:, history_tokens:history_tokens + slot_tokens].detach().cpu())
                dbg_k.append(hk[:, history_tokens:history_tokens + slot_tokens].detach().cpu())
                dbg_v.append(hv[:, history_tokens:history_tokens + slot_tokens].detach().cpu())

        future_final = main_vx[:, history_tokens:]
        if has_aux:
            tail = future_final[:, slot_tokens:].index_copy(
                0, aux_idx, aux_vx[:, history_tokens + slot_tokens:]
            )
            future_final = torch.cat((future_final[:, :slot_tokens], tail), dim=1)
        predicted_velocity = self.base.video_expert.post(future_final, embeddings, FUTURE_SLOTS, h, fw)
        future = vs.step(predicted_velocity, video_delta[0], future)

        action_delta = self._action_cond_delta(d, z_last, device=device, dtype=dtype)
        for t_step, delta in zip(action_times, action_deltas, strict=True):
            ax, *fixed_action = self._action_inputs_timeaxis(
                action, t_step.expand(batch, 16), context, context_mask, action_delta
            )
            for block, key, value in zip(self.base.action_expert.blocks, keys, values, strict=True):
                ax = self.action_layer(block, (ax, *fixed_action), key, value, action_mask)
            action = acs.step(self.base.action_expert.post(ax), delta, action)

        if return_debug:
            debug = {
                "layer_slot0_hidden": torch.stack(dbg_hidden, dim=0),
                "layer_slot0_k": torch.stack(dbg_k, dim=0),
                "layer_slot0_v": torch.stack(dbg_v, dim=0),
                "history_tokens": history_tokens,
                "slot_tokens": slot_tokens,
                "d": d.detach().cpu(),
                "has_aux": has_aux,
                "aux_rows": aux_idx.detach().cpu(),
                "prediction_future": future.detach().cpu(),
                "prediction_action": action.detach().cpu(),
            }
            if return_future_kv:
                debug["keys"] = [k.detach().cpu() for k in keys]
                debug["values"] = [v.detach().cpu() for v in values]
            return action, future, debug
        if return_future_kv:
            fut_k = torch.stack([k[:, history_tokens:].float() for k in keys], dim=0)
            fut_v = torch.stack([v[:, history_tokens:].float() for v in values], dim=0)
            return action, future, fut_k, fut_v
        return action, future

    # ------------------------------------------------------------------
    # Checkpoint export/load
    # ------------------------------------------------------------------
    def export_e026_state_dict(self, master_params: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        out = self.export_e021_state_dict(master_params=master_params)
        param_map = dict(self.named_parameters())
        for k in self.timeaxis_param_names:
            if master_params is not None and k in master_params:
                out[k] = master_params[k].detach().to(dtype=param_map[k].dtype).cpu().clone()
            else:
                out[k] = param_map[k].detach().cpu().clone()
        if set(out.keys()) != set(self.e026_export_keys):
            raise RuntimeError("E026 export weight key set mismatch")
        return out

    def load_e026_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        if set(state_dict.keys()) != set(self.e026_export_keys):
            missing = len(set(self.e026_export_keys) - set(state_dict.keys()))
            extra = len(set(state_dict.keys()) - set(self.e026_export_keys))
            raise RuntimeError(f"E026 weight key mismatch: missing={missing}, extra={extra}")
        self.load_state_dict(state_dict, strict=False)


def load_e026_slow(
    config_root: Path,
    base_checkpoint: Path,
    e8a0_checkpoint: Path,
    stats_path: Path = DYNAMIC_STATS,
    *,
    condition_group: str,
    roi_mode: str = "task_roi",
    roi_alpha: float = 4.0,
    diff_weight: float = 0.5,
    prior_scale: float = 0.628,
    prior_alphas: tuple[float, float, float, float] = (0.4264, 0.2798, 0.1979, 0.1417),
    text_encoder: bool = False,
) -> E026TimeAxisSlow:
    stats_resolved = Path(stats_path).resolve(strict=True)
    if not stats_resolved.is_file():
        raise FileNotFoundError(f"missing dataset stats: {stats_resolved}")
    config_root = Path(config_root).resolve(strict=True)
    with initialize_config_dir(version_base="1.3", config_dir=str(config_root)):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_joint_2cam224_1e-4",
            "model=fastwam_joint",
            "model.skip_dit_load_from_pretrain=true",
            "model.action_dit_pretrained_path=null",
            f"model.load_text_encoder={str(text_encoder).lower()}",
        ])
    base = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    base.load_checkpoint(str(base_checkpoint))
    model = E026TimeAxisSlow(
        base,
        condition_group=condition_group,
        roi_mode=roi_mode,
        roi_alpha=roi_alpha,
        diff_weight=diff_weight,
        prior_scale=prior_scale,
        prior_alphas=prior_alphas,
        video_time_mode="tv1000",
    ).to(base.device, dtype=base.torch_dtype)
    model.load_e8a0_weights(e8a0_checkpoint)
    return model
