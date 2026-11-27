#!/bin/bash -l
set -e -o pipefail
ROOT=/home/hoangu/latentmas-repro-4803113
cd "$ROOT"
trap 'rc=$?; if [ "$rc" -ne 0 ]; then date -u +%FT%TZ > "$ROOT/FAILED"; fi' EXIT
module load Anaconda3
source activate
source /scratch/hoangu/latentmas-repro-4803113/venv/bin/activate
export HF_HOME=/scratch/hoangu/latentmas-repro-4803113/hf
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=4 MPLBACKEND=Agg
date -u +%FT%TZ > "$ROOT/STARTED"
test -f "$ROOT/READY"
nvidia-smi > "$ROOT/gpu.txt"
python -m pip freeze > "$ROOT/environment.txt"
python - <<'PY'
import json,torch
from pathlib import Path
if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
p=Path('/home/hoangu/latentmas-repro-4803113/gpu-info.json')
p.write_text(json.dumps({'name':torch.cuda.get_device_name(),'memory':torch.cuda.get_device_properties(0).total_memory,'capability':torch.cuda.get_device_capability(),'bf16_supported':torch.cuda.is_bf16_supported()},indent=2))
PY
for method in latent_mas baseline text_mas; do
    output="$ROOT/results/$method"
    if [ -f "$output/metrics.json" ]; then continue; fi
    mkdir -p "$output"
    python "$ROOT/evaluate_original.py" --method "$method" --samples 128 --output "$output" > "$output/run.log" 2>&1
done
python "$ROOT/summarize.py"
date -u +%FT%TZ > "$ROOT/DONE"
