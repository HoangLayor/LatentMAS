# KV payload transfer benchmark

`transfer_benchmark.py` transfers actual tensor payloads and a JSON header, including scales and, for latent-preserving INT4, indices. It measures CUDA-synchronized wall time for encode, transfer and decode; it does not perform inference. BF16, INT8, INT4, latent-preserving INT4, delta BF16 and delta INT4 are compared. The delta modes require the receiver to already possess the *exact* BF16 prefix, and the benchmark measures one prefix initialization separately. The report includes the initialization cost for one handoff and a 10-handoff amortization illustration; it assumes that prefix remains valid. This is not evidence that separate model agents naturally share a synchronized prefix.

The default test is synthetic independent Gaussian BF16 tensors in Qwen3-4B KV shape; it does not have the statistical distribution or layer-specific correlations of actual KV. `--input-cache` accepts a trusted PyTorch file containing a list/tuple of `(key, value)` tensors of equal shape, with explicit `--latent-positions` for latent-preserving mode. Verify positions and input provenance independently.

For a two-GPU run, `auto` requests device-to-device peer transfer on one node. If CUDA reports fewer than two GPUs or unavailable peer access, the report records why and switches to pinned CPU staging with **D2H and H2D on the same GPU**. That fallback is a loopback microbenchmark, not inter-node network transfer or two-GPU communication. Each timing synchronizes the participating GPUs. Pinned host allocation is included for the fallback; no overlap/pipelining is modeled. Input generation and one-off receiver-prefix setup are reported separately. The D2D path has not yet been verified in a two-GPU allocation.

Prepare a frozen 30-minute, 2x V100 Slurm run (this command never submits a job):

```bash
/home/hoangu/scripts/SuperCon/kv_compression/prepare_transfer.sh
```

Inspect the generated `config.json` and execute the printed `sbatch` command when ready. The frozen job verifies SHA256 before execution and records all individual measurements plus medians in `results.json`. Standard output and error are written to `slurm-transfer-<jobid>.out` and `.err` in the run root. A single-GPU functional smoke already passed on synthetic 2-layer tensors; its values are not a performance claim.
