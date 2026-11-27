#!/bin/bash -l
#SBATCH --job-name=kv-full
#SBATCH --partition=gpu
#SBATCH --account=hpc
#SBATCH --qos=batch-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --signal=B:TERM@120
set -Eeuo pipefail
config=${1:?Pass absolute config.json}
phase=${2:?Pass validate, quality, replay or report}
shift 2
run_dir=$(dirname -- "$config")
source "$run_dir/runtime.env"
if [[ $phase == report ]]; then
    exec python3 "$ABLATION_CODE_DIR/full_report.py" "$run_dir"
fi
set +u
module load Anaconda3
source activate base
source "$VENV_DIR/bin/activate"
set -u
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
job_key=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}-${SLURM_ARRAY_TASK_ID:-0}-$phase
python -m pip freeze > "$run_dir/submission/environment-$job_key.txt"
nvidia-smi > "$run_dir/submission/gpu-$job_key.txt"
exec python -u "$ABLATION_CODE_DIR/full_benchmark.py" worker --config "$config" --phase "$phase" "$@"
