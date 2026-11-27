#!/usr/bin/env bash
#SBATCH --job-name=c2c-kv-quant
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-c2c-quant-%j.out
set -Eeuo pipefail
HERE=${C2C_CODE_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
: "${C2C_REPO:?Set C2C_REPO to the clean official checkout}"
: "${C2C_ASSETS:?Set C2C_ASSETS to the output of prepare.py}"
: "${CODEC_DIR:?Set CODEC_DIR to scripts/SuperCon/kv_compression}"
: "${C2C_PYTHON:?Set C2C_PYTHON to the isolated C2C environment Python}"
: "${RUN_DIR:?Set RUN_DIR to a new experiment directory}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$RUN_DIR"
nvidia-smi > "$RUN_DIR/gpu.txt"
"$C2C_PYTHON" -m pip freeze > "$RUN_DIR/environment.txt"
"$C2C_PYTHON" -u "$HERE/pilot.py" --repo "$C2C_REPO" --assets "$C2C_ASSETS" \
    --codec-dir "$CODEC_DIR" --output "$RUN_DIR/results" --samples "${SAMPLES:-16}" --repeats "${REPEATS:-3}"
"$C2C_PYTHON" "$HERE/report.py" "$RUN_DIR/results" > "$RUN_DIR/report_console.json"
