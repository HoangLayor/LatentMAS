#!/usr/bin/env bash
set -euo pipefail
module load Anaconda3
source activate base
source /scratch/hoangu/latentmas-repro-4803113/venv/bin/activate
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python -u "$script_dir/transfer_benchmark.py" "$@"
