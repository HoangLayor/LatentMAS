#!/bin/bash
#SBATCH --job-name=qkvcomm-chat
#SBATCH --account=hpc
#SBATCH --partition=gpu
#SBATCH --qos=batch-short
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=/home/hoangu/paper-reproduction/qkvcomm/logs/%x-%j.out
#SBATCH --error=/home/hoangu/paper-reproduction/qkvcomm/logs/%x-%j.err
set -euo pipefail
module load Anaconda3
source activate base
source /scratch/hoangu/latentmas-repro-4803113/venv/bin/activate
export HF_HOME=/scratch/hoangu/paper-reproduction/hf
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
python /home/hoangu/paper-reproduction/qkvcomm/pilot_chat.py
