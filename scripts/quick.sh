#!/usr/bin/env bash
# Quick test of the rules on the GPU, about a minute. See scripts/quick.py. Run from Windows with:
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/sporeling/scripts/quick.sh [src=runs/some-copy/src] [setting=value ...]
cd "$(dirname "$0")/.."
rules=src; rest=()
for pair in "$@"; do case $pair in src=*) rules=${pair#src=} ;; *) rest+=("$pair") ;; esac; done
[ -f "$rules/sporeling/world.py" ] || { echo "no rules in $rules"; exit 2; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$(realpath "$rules")"
exec ~/sporeling-gpu/bin/python scripts/quick.py "${rest[@]}"
