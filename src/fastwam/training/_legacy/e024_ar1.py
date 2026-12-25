"""E024 AR(1) 时间相关高斯闭环探索与精确块级对数概率计算（采集端与 PPO 训练端单一事实来源）。"""

from __future__ import annotations

import math

import numpy as np
import torch


def _sigma_vec(sigma) -> np.ndarray:
    arr = np.asarray(sigma, dtype=np.float32)
    if arr.ndim == 0:
        arr = np.full((6,), float(arr), dtype=np.float32)
    if arr.shape != (6,) or not bool(np.isfinite(arr).all()) or not bool((arr > 0.0).all()):
        raise ValueError(f"sigma 必须为正有限标量或 (6,) 向量，实得 {sigma}")
    return arr


def ar1_sample_step(
    mu: np.ndarray,
    prev_raw_err: np.ndarray | None,
    *,
    sigma,
    beta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """在当前步均值 mu(6,) 上采样限幅前残差 delta_raw，并返回本步偏差 e_k = delta_raw - mu。"""
    mu_f = np.asarray(mu, dtype=np.float32).reshape(6)
    sig = _sigma_vec(sigma)
    if prev_raw_err is None:
        noise = rng.normal(0.0, 1.0, size=6).astype(np.float32) * sig
    else:
        e_prev = np.asarray(prev_raw_err, dtype=np.float32).reshape(6)
        innov_scale = sig * math.sqrt(max(1.0 - float(beta) ** 2, 1e-8))
        noise = float(beta) * e_prev + rng.normal(0.0, 1.0, size=6).astype(np.float32) * innov_scale
    delta_raw = (mu_f + noise).astype(np.float32)
    return delta_raw, noise


def ar1_sequence_log_prob(
    delta_raw: torch.Tensor,
    mu: torch.Tensor,
    *,
    sigma,
    beta: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """计算 (B, K, 6) 限幅前 AR(1) 探索序列的精确闭式联合对数概率，支持标量或 (6,) 对角 sigma。

    公式：
      k = 0:   delta_0 ~ N(mu_0, diag(sigma^2))
      k >= 1:  delta_k | (s_{<=k}, delta_{<k}) ~ N(mu_k + beta * (delta_{k-1} - mu_{k-1}), (1-beta^2) * diag(sigma^2))
    当 K=1 或 beta=0 时无缝退化为独立高斯。
    """
    if delta_raw.shape != mu.shape or delta_raw.ndim != 3 or delta_raw.shape[-1] != 6:
        raise ValueError(f"期望形状 (B, K, 6)，实得 delta_raw={delta_raw.shape}, mu={mu.shape}")
    sig_np = _sigma_vec(sigma).astype(np.float64)
    s2_0 = torch.from_numpy(sig_np ** 2).to(device=delta_raw.device, dtype=torch.float64)  # (6,)
    b = float(beta)
    if not (0.0 <= b < 1.0):
        raise ValueError(f"beta 必须落在 [0, 1)，实得 {beta}")

    # 小 sigma（如 0.015）下整窗 log_prob 量级约 110，统一在 float64 中累加避免 float32 末位舍入与相减抵消
    diff = delta_raw.to(dtype=torch.float64) - mu.to(dtype=torch.float64)  # (B, K, 6)
    const = -0.5 * 6.0 * math.log(2.0 * math.pi)
    lp0 = const - 0.5 * torch.log(s2_0).sum() - 0.5 * ((diff[:, 0] ** 2) / s2_0).sum(dim=-1)  # (B,)
    if valid_mask is not None:
        lp0 = lp0 * valid_mask[:, 0].to(dtype=torch.float64)

    if delta_raw.shape[1] == 1:
        return lp0

    s2_k = max(1.0 - b * b, 1e-8) * s2_0
    innov = diff[:, 1:] - b * diff[:, :-1]  # (B, K-1, 6)
    lpk = const - 0.5 * torch.log(s2_k).sum() - 0.5 * ((innov ** 2) / s2_k).sum(dim=-1)  # (B, K-1)
    if valid_mask is not None:
        # 仅当 k-1 与 k 均有效时纳入条件步对数概率
        pair_mask = (valid_mask[:, 1:] * valid_mask[:, :-1]).to(dtype=torch.float64)
        lpk = lpk * pair_mask
    return lp0 + lpk.sum(dim=-1)


def ar1_analytic_kl(
    mu_new: torch.Tensor,
    mu_old: torch.Tensor,
    *,
    sigma,
    beta: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """计算两套等协方差 AR(1) 高斯序列策略之间的解析整窗 KL：D_KL(N(mu_old, Σ) || N(mu_new, Σ))。"""
    if mu_new.shape != mu_old.shape or mu_new.ndim != 3 or mu_new.shape[-1] != 6:
        raise ValueError(f"期望形状 (B, K, 6)，实得 mu_new={mu_new.shape}, mu_old={mu_old.shape}")
    sig_np = _sigma_vec(sigma)
    s2_0 = torch.from_numpy(sig_np ** 2).to(device=mu_new.device, dtype=torch.float32)
    b = float(beta)
    if not (0.0 <= b < 1.0):
        raise ValueError(f"beta 必须落在 [0, 1)，实得 {beta}")
    d = (mu_new - mu_old).float()
    kl0 = 0.5 * ((d[:, 0] ** 2) / s2_0).sum(dim=-1)
    if valid_mask is not None:
        kl0 = kl0 * valid_mask[:, 0].float()
    if mu_new.shape[1] == 1:
        return kl0
    s2_k = max(1.0 - b * b, 1e-8) * s2_0
    innov = d[:, 1:] - b * d[:, :-1]
    klk = 0.5 * ((innov ** 2) / s2_k).sum(dim=-1)
    if valid_mask is not None:
        klk = klk * (valid_mask[:, 1:] * valid_mask[:, :-1]).float()
    return kl0 + klk.sum(dim=-1)


def ppo_clip_surrogate(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantage: torch.Tensor,
    sample_weight: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    max_log_ratio: float = 10.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算自然先验加权的 PPO-Clip 代理损失及监控统计（含未截断 log_ratio 诊断）。"""
    log_ratio_raw = (logp_new - logp_old).float()
    log_ratio = log_ratio_raw.clamp(-max_log_ratio, max_log_ratio)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * advantage
    surr2 = clipped * advantage
    w = sample_weight.float()
    loss = -(torch.minimum(surr1, surr2) * w).sum() / w.sum().clamp_min(1e-6)
    with torch.no_grad():
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
        clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
        lr_min = float(log_ratio_raw.min().item())
        lr_max = float(log_ratio_raw.max().item())
        lr_abs_max = float(log_ratio_raw.abs().max().item())
    return loss, {
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
        "ratio_mean": float(ratio.mean().item()),
        "log_ratio_raw_min": lr_min,
        "log_ratio_raw_max": lr_max,
        "log_ratio_raw_abs_max": lr_abs_max,
    }

