#!/bin/bash
#SBATCH --job-name=polykv-report
#SBATCH --account=hpc
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/home/hoangu/paper-reproduction/polykv/run/report-%j.out
set -euo pipefail
python3 /home/hoangu/paper-reproduction/polykv/run/report_agents.py
