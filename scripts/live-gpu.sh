#!/usr/bin/env bash
# Evolution on the GPU with a window onto it at http://localhost:8766. Run from Windows with:
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/live-gpu.sh
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec ~/sporeling-gpu/bin/python -c "
from sporeling import live
live.OPEN_BROWSER = False  # there is no browser inside WSL
live.run_live()"
