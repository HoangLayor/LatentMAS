#!/usr/bin/env python3
"""Small handoff-compression pilot against a verified V100 reference run."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiment_support import load_environment, restore_rng, read_rows, atomic, now

REF = Path('/home/hoangu/latentmas-ablation-runs/kv-ablation-arc256-20261126T052914Z')
COMPRESSED = ('int8', 'int4', 'latent_int4')
MODES = ('original',) + COMPRESSED
FIELDS = ('question', 'gold', 'prediction', 'raw_prediction', 'agents', 'correct')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--samples', type=int, default=16)
    ap.add_argument('--profile-samples', type=int, default=1)
    args = ap.parse_args()
    if not (1 <= args.samples <= 256 and 0 <= args.profile_samples <= args.samples):
        raise ValueError('Expected 1..256 samples and a valid profile count.')
    root = args.run_dir.resolve(); root.mkdir(parents=True, exist_ok=True)
    refconfig = json.loads((REF/'config.json').read_text())
    refs = read_rows(REF/'quality/original/predictions.jsonl')
    if len(refs) < args.samples or [x['sample_index'] for x in refs[:args.samples]] != list(range(args.samples)):
        raise RuntimeError('Reference sample prefix incomplete')
    configuration = {'schema': 1, 'samples': args.samples, 'profile_samples': args.profile_samples,
                     'modes': MODES, 'reference': str(REF), 'reference_config_sha256': digest(REF/'config.json'),
                     'baseline_predictions_sha256': digest(REF/'quality/original/predictions.jsonl'),
                     'reference_rng_sha256': {str(i): digest(REF/'reference_rng'/f'{i:04d}.before.pt') for i in range(args.samples)},
                     'code_sha256': {p.name: digest(p) for p in HERE.glob('*.py')},
                     'storage': 'same-GPU encode, actual uint8 packed tensors, BF16 scales and preserved KV + serialized JSON header and int32 indices; no network',
                     'dataset_order': 'first contiguous samples of ARC-Challenge test',
                     'seed': 42, 'started_at_utc': now()}
    if (root/'config.json').exists():
        old=json.loads((root/'config.json').read_text())
        for key in ('samples', 'profile_samples', 'modes', 'reference_rng_sha256', 'code_sha256'):
            value = list(configuration[key]) if isinstance(configuration[key], tuple) else configuration[key]
            if old[key] != value: raise RuntimeError('Resume config differs: '+key)
    else:
        atomic(root/'config.json', configuration)
    import torch
    torch, wrapper, engine, items, upstream_args, set_seed, info = load_environment(refconfig)
    atomic(root/'environment.json', info)
    existing = {}
    for mode in MODES:
        p = root/mode/'predictions.jsonl'
        rows = read_rows(p)
        if [r['sample_index'] for r in rows] != list(range(len(rows))) or len(rows) > args.samples:
            raise RuntimeError('Invalid quality checkpoint for '+mode)
        existing[mode] = len(rows)
    for i in range(args.samples):
        # Rotate to mitigate order effects; same RNG state restored for each sample/mode.
        shift = i % len(COMPRESSED)
        for mode in ('original',) + COMPRESSED[shift:]+COMPRESSED[:shift]:
            if i < existing[mode]: continue
            restore_rng(torch, torch.load(REF/'reference_rng'/f'{i:04d}.before.pt', weights_only=True))
            engine.profile_handoffs = mode != 'original' and i < args.profile_samples
            row, _ = engine.run_sample(items[i], mode)
            row.update(sample_index=i, question_sha256=hashlib.sha256(items[i]['question'].encode()).hexdigest(),
                       profiled=engine.profile_handoffs, reference_correct=refs[i]['correct'],
                       reference_prediction=refs[i]['prediction'],
                       matches_saved_baseline={k: row[k] == refs[i][k] for k in FIELDS} if mode == 'original' else None)
            out = root/mode; out.mkdir(exist_ok=True)
            with (out/'predictions.jsonl').open('a') as handle:
                handle.write(json.dumps(row, ensure_ascii=False)+'\n'); handle.flush(); os.fsync(handle.fileno())
            existing[mode] += 1
            atomic(root/'progress.json', {'updated_at_utc': now(), 'target': args.samples, 'counts': existing})
            print(json.dumps({'mode':mode, 'sample':i+1, 'target':args.samples, 'correct':row['correct'],
                              'inference_wall_sec':row['inference_wall_sec'], 'profiled':row['profiled']}), flush=True)
    engine.close()
    atomic(root/'DONE', {'at_utc': now(), 'samples': args.samples})

if __name__ == '__main__': main()
