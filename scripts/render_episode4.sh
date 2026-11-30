#!/usr/bin/env bash
# Use an existing Isaac Sim Python; never install or upgrade dependencies.
set -euo pipefail
replay_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$replay_repo_root"
replay_python="${ISAAC_PYTHON:-${ENV_PYTHON:-$HOME/miniconda3/envs/isaaclab/bin/python}}"
if [[ ! -x "$replay_python" ]]; then
  echo 'Set ISAAC_PYTHON to your existing Isaac Sim python.sh or Python executable.' >&2
  exit 2
fi
if [[ "$(id -u)" == 0 ]]; then export OMNI_KIT_ALLOW_ROOT=1; fi
exec "$replay_python" -u isaac/render_attempt.py \
  --input "$replay_repo_root/replay/episode_000004" \
  --output "$replay_repo_root/outputs/episode4_kitchen_1600" \
  --appearance kitchen --scene-scale 1.10 --camera-rig front-wrist \
  --resolution 1600 1200 --samples 256 --stride 1 --images-only --resume "$@"
