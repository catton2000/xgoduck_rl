#!/usr/bin/env bash
# Pinned 8000-iteration baseline for the fixed reference/reset.
#
# DO NOT RUN until the re-review passes. The baseline must differ from the
# previous cp_8k run ONLY by the reference/reset fix: height deficit off,
# trunk min 0.095, soft limit 0.9, assist curriculum on, lift curriculum
# default, delay ramp on.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

RUN_NAME="${RUN_NAME:-base_8k_rootfix}"

XGODUCK_ACTION_DELAY_RAMP=1 \
XGODUCK_HEIGHT_DEFICIT=0 \
XGODUCK_TRUNK_MIN=0.095 \
XGODUCK_SOFT_LIMIT=0.9 \
XGODUCK_ASSIST=1 \
uv run --frozen train Mjlab-SingleLeg-Flat-XgoDuck \
  --env.scene.num-envs 4096 \
  --env.seed 42 \
  --agent.seed 42 \
  --agent.max-iterations 8000 \
  --agent.save-interval 500 \
  --agent.run-name "$RUN_NAME"

# After the run, verify the config diff against the stopped 8000-iteration
# baseline run (it exists on disk):
#
# NEW=$(ls -d logs/rsl_rl/xgoduck_single_leg/*_"$RUN_NAME" | tail -1)
# OLD=logs/rsl_rl/xgoduck_single_leg/2026-12-23_14-45-17_base_8k_fixedreset
# diff "$OLD/params/agent.yaml" "$NEW/params/agent.yaml"
# diff "$OLD/params/env.yaml" "$NEW/params/env.yaml"
# Only the reference values (joint override blocks, left/right trunk z and
# swing-knee seeds) and num_envs/seed dump defaults may differ.
