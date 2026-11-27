#!/bin/bash -l
#SBATCH --job-name=latentmas-latent
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%x-%j.out
set -Eeuo pipefail
script_dir=${LATENTMAS_SCRIPT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}
if [[ ! -f $script_dir/run_common.sh ]]; then
    script_dir=${SLURM_SUBMIT_DIR:-$PWD}/scripts/SuperCon
fi
if [[ ! -f $script_dir/run_common.sh ]]; then script_dir=/home/hoangu/scripts/SuperCon; fi
exec /bin/bash "$script_dir/run_common.sh" latent_mas "$@"
