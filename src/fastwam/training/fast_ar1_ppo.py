"""Fast-loop AR(1) counterfactual PPO & critic shared utilities (decoupled facade)."""

from ._legacy.e024_ar1 import ar1_analytic_kl, ar1_sequence_log_prob, ppo_clip_surrogate
from ._legacy.eval_stage2_critic_kfold import IDX_38D, IDX_48D
from ._legacy.train_e024_counterfactual_ppo import (
    _DeployStepWrap,
    _atomic_json_save,
    _atomic_torch_save,
    _bf16_state_dict,
    _build_model,
    _forward_branch_deploy_b1,
    _freeze_bn_eval,
    _snapshot_inputs,
    load_stage2_branches,
    load_win_protect_states,
)
from ._legacy.train_e024_phys_critic import PrivilegedPhysCritic, load_phys_dataset

__all__ = [
    "ar1_analytic_kl",
    "ar1_sequence_log_prob",
    "ppo_clip_surrogate",
    "IDX_38D",
    "IDX_48D",
    "_DeployStepWrap",
    "_atomic_json_save",
    "_atomic_torch_save",
    "_bf16_state_dict",
    "_build_model",
    "_forward_branch_deploy_b1",
    "_freeze_bn_eval",
    "_snapshot_inputs",
    "load_stage2_branches",
    "load_win_protect_states",
    "PrivilegedPhysCritic",
    "load_phys_dataset",
]
