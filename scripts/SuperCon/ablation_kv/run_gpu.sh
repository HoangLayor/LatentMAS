#!/bin/bash -l
#SBATCH --job-name=latentmas-kv-ablation
#SBATCH --partition=gpu
#SBATCH --qos=batch-short
#SBATCH --account=hpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%x-%j.out
set -Eeuo pipefail
config=${1:?Pass an absolute config.json path}
run_dir=$(dirname -- "$config")
source "$run_dir/runtime.env"
set +u
module load Anaconda3
source activate base
source "$VENV_DIR/bin/activate"
set -u
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
python -m pip freeze > "$run_dir/environment.txt"
nvidia-smi > "$run_dir/gpu.txt"
exec python "$ABLATION_CODE_DIR/experiment.py" --config "$config"
