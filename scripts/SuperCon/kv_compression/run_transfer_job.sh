#!/usr/bin/env bash
#SBATCH --job-name=kv-transfer-p2p
#SBATCH --account=hpc
#SBATCH --partition=gpu
#SBATCH --qos=batch-short
#SBATCH --gres=gpu:v100:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/hoangu/latentmas-ablation-runs/slurm-transfer-%j.out
#SBATCH --error=/home/hoangu/latentmas-ablation-runs/slurm-transfer-%j.err
set -euo pipefail
: "${RUN_DIR:?Use the command from prepare_transfer.sh}"
cd "$RUN_DIR"
sha256sum -c SHA256SUMS
module load Anaconda3
source activate base
source /scratch/hoangu/latentmas-repro-4803113/venv/bin/activate
python -u transfer_benchmark.py --transport auto --output "$RUN_DIR/results.json" \
  --layers 36 --heads 8 --length 629 --head-dim 128 \
  --latent-count 120 --prefix-length 415 --repeats 3 --warmups 1 --seed 42
