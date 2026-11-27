#!/bin/bash -l
set -euo pipefail
set +u
module load Anaconda3
source activate base
source /scratch/hoangu/latentmas-repro-4803113/venv/bin/activate
set -u
export HF_HOME=/scratch/hoangu/latentmas-repro-4803113/hf
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
RUN_DIR=${RUN_DIR:?Set RUN_DIR}
SAMPLES=${SAMPLES:-16}
PROFILE_SAMPLES=${PROFILE_SAMPLES:-1}
python -m pip freeze > "$RUN_DIR/environment.txt"
nvidia-smi > "$RUN_DIR/gpu.txt"
trap 'python "$SCRIPT_DIR/report.py" --run-dir "$RUN_DIR" || true' EXIT
python -u "${SCRIPT_DIR:?Set SCRIPT_DIR}/run.py" --run-dir "$RUN_DIR" --samples "$SAMPLES" --profile-samples "$PROFILE_SAMPLES"
