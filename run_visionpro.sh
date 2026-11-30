#!/usr/bin/env bash
set -euo pipefail
teleop_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$teleop_repo_root"
exec "${ENV_PYTHON:-$HOME/miniconda3/envs/isaaclab/bin/python}" -u isaac/teleop_visionpro.py "$@"
