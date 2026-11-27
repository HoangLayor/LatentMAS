#!/bin/bash -l
#SBATCH --job-name=kv-full-report
#SBATCH --partition=cpu
#SBATCH --account=hpc
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
set -Eeuo pipefail
config=${1:?Pass absolute config.json}
run_dir=$(dirname -- "$config")
source "$run_dir/runtime.env"
exec python3 "$ABLATION_CODE_DIR/full_report.py" "$run_dir"
