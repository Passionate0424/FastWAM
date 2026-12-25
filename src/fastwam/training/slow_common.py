"""Slow-loop dual-pool training shared utilities (decoupled facade)."""

from ._legacy.train_e018_slow import (
    ICTGPU_BASE_CKPT,
    ICTGPU_STATS_JSON,
    DeterministicBatchSampler,
    restore_resume_state,
    save_resume_state,
    slice_batch,
)
from ._legacy.train_e020_slow import (
    ICTGPU_A0_CKPT,
    _collate_e020_batch,
    diagnose_exo_direction_reversal,
    lr_multiplier_e020,
)
from ._legacy.train_e021_slow import (
    build_e021_optimizer,
    diagnose_grad_terms_e021,
    step_effective_batch_e021,
)

__all__ = [
    "ICTGPU_BASE_CKPT",
    "ICTGPU_STATS_JSON",
    "ICTGPU_A0_CKPT",
    "DeterministicBatchSampler",
    "restore_resume_state",
    "save_resume_state",
    "slice_batch",
    "_collate_e020_batch",
    "diagnose_exo_direction_reversal",
    "lr_multiplier_e020",
    "build_e021_optimizer",
    "diagnose_grad_terms_e021",
    "step_effective_batch_e021",
]
