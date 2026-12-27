"""跨机（ictgpu / wumeng）与跨 worktree 统一的仓根与共享只读数据路径解析模块。"""
from __future__ import annotations

import os
from pathlib import Path

_DYNAMIC_STATS_REL = Path("weights/libero-dynamic/fastwam_joint/history_frame/dynamic_ft3000/dataset_stats.json")
_ORIG_BASE_REL = Path("weights/libero-dynamic/fastwam_joint/original_single_frame/step_034720.pt")


def find_fastwam_root(anchor: Path | str | None = None) -> Path:
    """从指定文件或模块位置向上查找最近的 Fast-WAM 仓根或 worktree 根（包含 source/configs）。"""
    here = Path(anchor).resolve() if anchor is not None else Path(__file__).resolve()
    candidates = [here] if here.is_dir() else []
    candidates.extend(here.parents)
    for parent in candidates:
        if (parent / "source" / "configs").is_dir():
            return parent
    raise FileNotFoundError(f"无法从 {here} 向上定位包含 source/configs 的 Fast-WAM 根目录。")


def find_vla_root(anchor: Path | str | None = None) -> Path:
    """定位 VLA 工作根目录，兼容环境变量、ictgpu（~/project/VLA）与 wumeng（~/zph/project/VLA）。"""
    env_root = os.environ.get("VLA_ROOT")
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if p.is_dir():
            return p
    here = Path(anchor).resolve() if anchor is not None else Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Fast-WAM").is_dir() and (parent / "LIBERO-Dynamic").is_dir():
            return parent
    for fallback in (Path.home() / "project/VLA", Path.home() / "zph/project/VLA"):
        if fallback.is_dir():
            return fallback.resolve()
    raise FileNotFoundError(f"无法定位 VLA 根目录（请检查 ~/project/VLA、~/zph/project/VLA 或设置 VLA_ROOT）。")


def resolve_fastwam_asset(rel_path: Path | str, anchor: Path | str | None = None) -> Path:
    """优先从当前 Fast-WAM 仓根/祖先目录查找权重或统计量文件，否则回落至 VLA_ROOT/Fast-WAM。"""
    rel = Path(rel_path)
    here = Path(anchor).resolve() if anchor is not None else Path(__file__).resolve()
    for parent in [here, *here.parents]:
        cand = parent / rel
        if cand.exists():
            return cand
    return find_vla_root(anchor) / "Fast-WAM" / rel


VLA_ROOT = find_vla_root()
FASTWAM_ROOT = find_fastwam_root()
LIBERO_DYNAMIC_ROOT = VLA_ROOT / "LIBERO-Dynamic"
DATASETS_ROOT = LIBERO_DYNAMIC_ROOT / "datasets"

# 官方 1,800 动态集标准只读入口
OFFICIAL_DYNAMIC_1800_ROOT = DATASETS_ROOT / "official_dynamic_1800"
OFFICIAL_FASTWAM_ROOT = OFFICIAL_DYNAMIC_1800_ROOT / "fastwam_gripperfixed"
OFFICIAL_LATENTS_ROOT = OFFICIAL_DYNAMIC_1800_ROOT / "latents"
OFFICIAL_OPENING_ROOT = OFFICIAL_DYNAMIC_1800_ROOT / "latents_opening_0to3"
OFFICIAL_TEXT_CACHE = OFFICIAL_DYNAMIC_1800_ROOT / "text-cache"
OFFICIAL_FLOW14_ROOT = OFFICIAL_DYNAMIC_1800_ROOT / "flow_14_e022_f1"

# 自采同步真值 1,798 动态集标准只读入口
SYNC_GT_1800_ROOT = DATASETS_ROOT / "sync_gt_dynamic_1800"
FULL_1798_MANIFEST = SYNC_GT_1800_ROOT / "full_1798_manifest.jsonl"

# 自运动扣除网络真值与权重标准只读入口
F1_ROBOT_GT_ROOT = DATASETS_ROOT / "f1_robot_gt"
E022_NEW_F1_CKPT = F1_ROBOT_GT_ROOT / "new_f1.pt"

# 公共权重与动态归一化统计量
DYNAMIC_STATS = resolve_fastwam_asset(_DYNAMIC_STATS_REL)
ORIGINAL_SINGLE_FRAME_CKPT = resolve_fastwam_asset(_ORIG_BASE_REL)
E8_A0_CKPT = LIBERO_DYNAMIC_ROOT / "runs/E008-fullcanvas-dual-loop/E8.A0/train/step_008000.pt"
