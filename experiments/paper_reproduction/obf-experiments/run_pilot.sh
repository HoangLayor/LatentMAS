#!/usr/bin/env bash
# Submit via submit_pilot.sh. One process per method avoids RNG state carryover.
# Each completed run retains its paper code config, raw predictions and metrics.
set -euo pipefail
ROOT=/home/hoangu/paper-reproduction/obf-experiments
REPO=/home/hoangu/paper-reproduction/obf
PY=/scratch/hoangu/obf-paper-env/bin/python
export HF_HOME=/scratch/hoangu/latentmas-repro-4803113/hf
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
SAMPLES=${SAMPLES:-16}
SEEDS=${SEEDS:-4}
METHODS=${METHODS:-full layerwise lobf headwise hobf}
OUT=${OUT:-$ROOT/results/pilot-${SLURM_JOB_ID}}
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  choices=(full layerwise lobf headwise hobf)
  METHODS=${choices[$SLURM_ARRAY_TASK_ID]}
fi
mkdir -p "$OUT"
cd "$REPO"
git rev-parse HEAD > "$OUT/source_commit.txt"
git status --porcelain > "$OUT/source_status.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
for seed in $SEEDS; do
  for method in $METHODS; do
    rank=4
    [[ "$method" == hobf* ]] && rank=2
    folder="$OUT/seed-$seed/$method"
    mkdir -p "$folder"
    echo "Starting seed=$seed method=$method samples=$SAMPLES rank=$rank $(date -u +%FT%TZ)"
    "$PY" -u "$ROOT/launch_offline.py" --method latent_mas --prompt sequential \
      --model_name Qwen/Qwen3-4B --task arc_challenge --split test \
      --compressor "$method" --pca_rank "$rank" --kv_budget 32 --sink_size 4 \
      --latent_steps 40 --generate_bs 4 --max_samples "$SAMPLES" \
      --max_new_tokens 2048 --temperature 0.6 --top_p 0.95 --seed "$seed" \
      --output_folder "$folder" 2>&1 | tee "$folder/console.log"
    touch "$folder/DONE"
  done
done
touch "$OUT/DONE"
