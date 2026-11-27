#!/bin/bash -l
#SBATCH --job-name=latentmas-kv-statistics
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --account=hpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -Eeuo pipefail
code_dir=${1:?Pass the frozen code directory}
shift
exec python3 "$code_dir/summarize.py" "$@"
