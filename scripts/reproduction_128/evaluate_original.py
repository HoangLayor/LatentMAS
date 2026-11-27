"""Observe the unchanged upstream CLI; never alter model inputs or outputs."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'upstream'
sys.path.insert(0, str(SOURCE))
os.chdir(SOURCE)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [c-h, c+h]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True)
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--output', required=True)
    cfg = parser.parse_args()
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=SOURCE).strip():
        raise RuntimeError('Upstream tracked files changed; refusing evaluation')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    spec = importlib.util.spec_from_file_location('upstream_run', SOURCE / 'run.py')
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    # Save exact generation lengths, including EOS. The original return value is preserved.
    original_init = run.ModelWrapper.__init__
    generation_events = []

    def observed_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        original_generate = self.model.generate

        def observed_generate(*args, **kwargs):
            result = original_generate(*args, **kwargs)
            prompt_width = kwargs['input_ids'].shape[-1]
            new_ids = result.sequences[:, prompt_width:]
            if new_ids.shape[0] != 1:
                raise RuntimeError('This observer requires batch size 1')
            ids = new_ids[0].tolist()
            generation_events.append({
                'output_tokens_including_eos': len(ids),
                'hit_token_cap': len(ids) >= kwargs['max_new_tokens'],
            })
            return result

        self.model.generate = observed_generate

    run.ModelWrapper.__init__ = observed_init
    original_process = run.process_batch
    records = []
    torch.cuda.reset_peak_memory_stats()
    trace_path = out / 'predictions.jsonl'

    def observed_process(method, batch, processed, preds, progress, max_samples, args):
        event_start = len(generation_events)
        before = len(preds)
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = original_process(method, batch, processed, preds, progress, max_samples, args)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        added = preds[before:]
        if len(added) != 1:
            raise RuntimeError('Unexpected batch/result count')
        events = generation_events[event_start:]
        row = dict(added[0])
        row['sample_index'] = processed
        row['question_sha256'] = hashlib.sha256(row['question'].encode()).hexdigest()
        row['inference_wall_sec'] = elapsed
        row['generation_events'] = events
        row['output_tokens_including_eos'] = sum(e['output_tokens_including_eos'] for e in events)
        row['hit_token_cap'] = any(e['hit_token_cap'] for e in events)
        with trace_path.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
        records.append(row)
        return value

    run.process_batch = observed_process
    argv = ['run.py', '--method', cfg.method, '--model_name', 'Qwen/Qwen3-4B',
            '--task', 'arc_challenge', '--split', 'test', '--prompt', 'sequential',
            '--max_samples', str(cfg.samples), '--generate_bs', '1',
            '--max_new_tokens', '2048', '--latent_steps', '40',
            '--temperature', '0.6', '--top_p', '0.95', '--seed', '42', '--device', 'cuda']
    if cfg.method == 'latent_mas':
        argv += ['--latent_space_realign']
    (out / 'command.json').write_text(json.dumps(argv, indent=2))
    # Each invocation has a new attempt directory, so records never mix across retries.
    if trace_path.exists():
        raise RuntimeError('Predictions already exist; refusing overwrite')
    sys.argv = argv
    start = time.perf_counter()
    run.main()
    total = time.perf_counter() - start
    if len(records) != cfg.samples:
        raise RuntimeError(f'Only {len(records)}/{cfg.samples} samples completed')
    manifest = json.loads((ROOT / 'samples.json').read_text())
    expected = [r['question_sha256'] for r in manifest]
    if [r['question_sha256'] for r in records] != expected[:cfg.samples]:
        raise RuntimeError('Dataset order/content differs from frozen manifest')
    k = sum(bool(r.get('correct')) for r in records)
    n = len(records)
    result = {
        'method': cfg.method, 'samples': n, 'correct': k, 'accuracy': k/n,
        'wilson_95_interval': wilson(k, n), 'seed': 42,
        'output_tokens_including_eos': sum(r['output_tokens_including_eos'] for r in records),
        'token_cap_samples': sum(r['hit_token_cap'] for r in records),
        'parse_failure_samples': sum(r.get('prediction') not in ['a','b','c','d'] for r in records),
        'inference_wall_sec': sum(r['inference_wall_sec'] for r in records),
        'process_wall_sec_including_model_load': total,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
        'gpu': torch.cuda.get_device_name(),
        'source_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=SOURCE,text=True).strip(),
        'model': json.loads((ROOT/'model.json').read_text()),
        'protocol': '128 first ARC-Challenge test samples, sequential, HF, 40 aligned latent steps; pilot, not a full paper reproduction',
    }
    (out / 'metrics.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
