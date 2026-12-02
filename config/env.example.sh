#!/usr/bin/env bash
# Portable environment template for the CURRENT BEST system.
# No hardcoded absolute paths, no GPU/EGL/disk assumptions from the old server.
#
# Usage: source this file after setting REPO to the repository root, or rely on
# the auto-detection below. Then point PYTHONPATH at your simulator and
# shared-hybrid-system module tree yourself (see README "External dependencies").

export REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# --- 14 weights actually used by the current system (ACT is NOT used) ---
export A3_CAPACITY_WEIGHTS="$REPO/models/capacity.pt"
export A3_PREFILLED_TARGET_WEIGHTS="$REPO/models/prefilled_target.pt"
export A3_REFERENCE_HELD_WEIGHTS="$REPO/models/reference_held.pt"
export A3_SOURCE_ANCHOR_WEIGHTS="$REPO/models/source_anchor.pt"
export A3_SOURCE_CONDITIONAL_UPRIGHT_WEIGHTS="$REPO/models/source_conditional_upright.pt"
export A3_SOURCE_DENSE_WEIGHTS="$REPO/models/source_dense.pt"
export A3_SOURCE_GRID_WEIGHTS="$REPO/models/source_grid.pt"
export A3_SOURCE_OCCUPANCY_WEIGHTS="$REPO/models/source_occupancy.pt"
export A3_SOURCE_SLOT_WEIGHTS="$REPO/models/source_slot.pt"
export A3_SOURCE_UPRIGHT_GRID_WEIGHTS="$REPO/models/source_upright_grid.pt"
export A3_TARGET_FRONT_WEIGHTS="$REPO/models/target_front.pt"
export A3_TARGET_ORIGIN_WEIGHTS="$REPO/models/target_origin.pt"
export A3_TARGET_SCENE_WEIGHTS="$REPO/models/target_scene.pt"
export A3_WINDOW_TARGET_ANCHOR_WEIGHTS="$REPO/models/window_target_anchor.pt"

export A3_RL_STOCHASTIC=0

# --- Module path: ORDER MATTERS (duplicate module names resolve by order) ---
# config/pythonpath.txt holds the 84 active module dirs in their effective
# order; the current-best policy dir goes first, as on the original system.
export PYTHONPATH="$REPO/src/placement-ledger-continuity-r1"
while IFS= read -r d; do
  [ -n "$d" ] && export PYTHONPATH="$PYTHONPATH:$REPO/src/$d"
done < "$REPO/config/pythonpath.txt"

# --- Set these for YOUR machine; nothing below is a reusable default ---
# export PYTHONPATH="$PYTHONPATH:/path/to/shared-hybrid-system/modules:/path/to/a3_dual_arm_sim"
# export MUJOCO_GL=<your backend>
# export CUDA_VISIBLE_DEVICES=<your device selection>
# export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
#
# GPU count/model, EGL device mapping, concurrency, step budgets, disk
# headroom policy and all paths must be determined on the new server.
# Do NOT copy the old server's 20 GiB disk admission or 8 GiB dev bypass.
