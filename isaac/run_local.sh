#!/usr/bin/env bash
set -euo pipefail
local_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$local_root/local.py" "$@"
