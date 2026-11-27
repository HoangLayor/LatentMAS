#!/usr/bin/env bash
# Freeze sources and produce a reviewable sbatch command, without submitting it.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
run_root=${RUN_ROOT:-/home/hoangu/latentmas-ablation-runs}
mkdir -p "$run_root"
run_dir=$(mktemp -d "$run_root/kv-transfer-p2p-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
cp "$script_dir/codec.py" "$script_dir/transfer_benchmark.py" "$script_dir/run_transfer_job.sh" "$run_dir/"
(
  cd "$run_dir"
  sha256sum codec.py transfer_benchmark.py run_transfer_job.sh > SHA256SUMS
)
cat > "$run_dir/config.json" <<'JSON'
{
  "transport": "auto: p2p when CUDA peer access is supported, otherwise staged loopback",
  "data": "synthetic independent standard normal BF16 tensors; not real model KV",
  "layers": 36,
  "kv_heads": 8,
  "cache_length": 629,
  "head_dimension": 128,
  "latent_count": 120,
  "latent_positions": "last 120 positions, synthetic placeholder",
  "synchronized_prefix_length": 415,
  "repeats": 3,
  "warmups": 1,
  "seed": 42,
  "gpus": "2 V100 on one Slurm node",
  "limitations": "P2P on one node only; delta assumes exact cached BF16 prefix already present on receiver. No inference, no inter-node network."
}
JSON
printf 'Prepared: %s\nSubmit: sbatch --export=ALL,RUN_DIR=%q %q\n' "$run_dir" "$run_dir" "$run_dir/run_transfer_job.sh"
