#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/hoangu/paper-reproduction/obf-experiments
mkdir -p "$ROOT/logs" "$ROOT/results"
# Optional SAMPLES, SEEDS, METHODS, OUT are inherited by Slurm.
sbatch --parsable --account=hpc --partition=gpu --qos=batch-short \
  --gres=gpu:l40s:1 --cpus-per-task=4 --mem=32G --time=02:00:00 \
  --array=0-4%2 --job-name=obf-paper-pilot --output="$ROOT/logs/obf-%A_%a.out" \
  "$ROOT/run_pilot.sh"
