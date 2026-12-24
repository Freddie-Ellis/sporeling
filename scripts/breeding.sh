#!/usr/bin/env bash
# Breed spores that swim efficiently, on the GPU. See src/sporeling/breeding.py. Run from Windows with:
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/breeding.sh [name=value ...]
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=src
exec ~/sporeling-gpu/bin/python -m sporeling.breeding "$@"
