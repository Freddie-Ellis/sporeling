#!/usr/bin/env bash
# Teach one spore base skills on the GPU, all five or only those named. See src/sporeling/practice.py. Run from Windows with:
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/practice.sh ["swim fast" ...]
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=src
exec ~/sporeling-gpu/bin/python -m sporeling.practice "$@"
