#!/bin/bash
#SBATCH --job-name=polykv-agents
#SBATCH --account=hpc
#SBATCH --partition=gpu
#SBATCH --qos=batch-short
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/home/hoangu/paper-reproduction/polykv/run/slurm-%j.out
set -euo pipefail
module load Anaconda3
source activate base
source /scratch/hoangu/latentmas-repro-4803113/venv/bin/activate
export HF_HOME=/scratch/hoangu/polykv-hf
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4
export POLYKV_OUTPUT=/home/hoangu/paper-reproduction/polykv/run/agents
export PYTHONPATH=/home/hoangu/paper-reproduction/polykv/upstream${PYTHONPATH:+:$PYTHONPATH}
python -u /home/hoangu/paper-reproduction/polykv/run/reproduce_agents.py
