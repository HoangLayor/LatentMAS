#!/usr/bin/env python3
"""Run the ARC-Challenge KV suite in one allocation, with checkpointed pilots."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def read_rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_environment(config):
    import torch
    source = Path(config['source_dir'])
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(source), 'diff', 'HEAD', '--name-only'], text=True).strip()
    if commit != config['source_commit'] or dirty:
        raise RuntimeError('Original source changed; stopping rather than changing the baseline.')
    for name, expected in config['source_file_sha256'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Source hash mismatch: '+name)
    sys.path.insert(0, str(source))
    from models import ModelWrapper
    from methods import default_agents
    from prompts import build_agent_message_sequential_latent_mas
    from utils import set_seed, extract_gsm8k_answer, normalize_answer
    from data import load_arc_challenge
    from engine import Engine
    if not torch.cuda.is_available():
        raise RuntimeError('A GPU allocation is required.')
    if 'V100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected a V100 GPU for comparable measurements.')
    if torch.cuda.get_device_properties(0).total_memory < 30*1024**3:
        raise RuntimeError('Expected a 32GB GPU.')
    args = SimpleNamespace(**config['upstream_arguments'])
    set_seed(args.seed)
    load_start = time.perf_counter()
    wrapper = ModelWrapper(args.model_name, torch.device('cuda'), use_vllm=False, args=args)
    model_info = {'repo_id': args.model_name, 'revision': wrapper.model.config._commit_hash,
                  'dtype': str(wrapper.model.dtype), 'gpu': torch.cuda.get_device_name(0),
                  'torch': torch.__version__, 'cuda': torch.version.cuda,
                  'transformers': __import__('transformers').__version__,
                  'load_model_sec': time.perf_counter()-load_start}
    if model_info['revision'] != config['model_revision']:
        raise RuntimeError('Model revision differs from the verified benchmark.')
    items = list(load_arc_challenge(split='test'))
    dataset_samples = config.get('dataset_samples', config['expected_samples'])
    if len(items) != dataset_samples:
        raise RuntimeError(f'Expected {dataset_samples} dataset samples, got {len(items)}')
    expected = json.loads((Path(config['run_dir'])/'submission'/'expected_samples.json').read_text())
    if [(hashlib.sha256(x['question'].encode()).hexdigest(), x['gold']) for x in items] != [(x['question_sha256'], x['gold']) for x in expected]:
        raise RuntimeError('Dataset order/content differs from the preflight manifest.')
    engine = Engine(wrapper, args, default_agents(), build_agent_message_sequential_latent_mas,
                    extract_gsm8k_answer, normalize_answer)
    return torch, wrapper, engine, items, args, set_seed, model_info


def rng_state(torch):
    return {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}


def restore_rng(torch, state):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])


def compare_logits(torch, reference, candidate):
    if set(reference) != set(candidate):
        raise RuntimeError('Logit checkpoints are not aligned.')
    entries = []
    for key in reference:
        a, b = reference[key].double(), candidate[key].double()
        difference = b-a
        entries.append({'checkpoint': key, 'max_absolute_error': float(difference.abs().max()),
                        'relative_l2_error': float(difference.norm()/a.norm().clamp_min(1e-12)),
                        'top1_equal': int(a.argmax()) == int(b.argmax())})
    return {'checkpoints': entries,
            'max_relative_l2_error': max(x['relative_l2_error'] for x in entries),
            'top1_agreement': sum(x['top1_equal'] for x in entries)/len(entries)}


def validation(config):
    torch, wrapper, engine, items, args, set_seed, info = load_environment(config)
    sample_index = config.get('validation_sample_index', 0)
    item = items[sample_index]
    from methods.latent_mas import LatentMASMethod
    from engine import replay
    root = Path(config['run_dir'])
    out = root/'validation'
    out.mkdir(exist_ok=True)
    atomic(out/'model.json', info)
    # This original upstream call is the oracle: prompts, traces, parser and RNG.
    engine.close()
    native = LatentMASMethod(wrapper, latent_steps=args.latent_steps,
                             judger_max_new_tokens=args.max_new_tokens,
                             temperature=args.temperature, top_p=args.top_p,
                             generate_bs=1, args=args)
    set_seed(args.seed)
    expected = native.run_batch([item])[0]
    del native
    from engine import Engine
    from methods import default_agents
    from prompts import build_agent_message_sequential_latent_mas
    from utils import extract_gsm8k_answer, normalize_answer
    engine = Engine(wrapper, args, default_agents(), build_agent_message_sequential_latent_mas,
                    extract_gsm8k_answer, normalize_answer)
    set_seed(args.seed)
    actual, tape = engine.run_sample(item, 'original', save_tape=True)
    fields = ('question', 'gold', 'solution', 'prediction', 'raw_prediction', 'agents', 'correct')
    equality = {key: expected[key] == actual[key] for key in fields}
    atomic(out/'native_comparison.json', {'fields_equal': equality, 'expected': expected, 'actual': actual})
    if not all(equality.values()):
        raise RuntimeError('Instrumented original differs from native upstream.')
    engine.close()
    del actual, expected, engine
    gc.collect()
    reference_result, logits = replay(wrapper, tape, 'original', max_decode_steps=8, capture_logits=True)
    validations = {}
    for mode in ('rebuild_handoff', 'full_recompute'):
        result, other = replay(wrapper, tape, mode, max_decode_steps=8, capture_logits=True)
        comparison = compare_logits(torch, logits, other)
        comparison['forward_stats'] = result['forward_stats']
        comparison['peak_kv_bytes'] = result['peak_kv_bytes']
        comparison['within_bf16_diagnostic_tolerance'] = comparison['max_relative_l2_error'] <= config['validation_relative_l2_tolerance']
        validations[mode] = comparison
    # Full-prefix and incremental BF16 GEMMs need not round identically. Check
    # structure using the SAME (BF16-quantized) parameters and tape, promoted to
    # FP32 arithmetic. This is a diagnostic process, not a production dtype change.
    atomic(out/'bf16_diagnostic.json', validations)
    atomic(out/'phase.json', {'phase': 'fp32_structural_control', 'started_at_utc': now()})
    gc.collect()
    torch.cuda.empty_cache()
    wrapper.model.float()
    _, fp32_reference = replay(wrapper, tape, 'original', max_decode_steps=8, capture_logits=True)
    fp32_validations = {}
    for mode in ('rebuild_handoff', 'full_recompute'):
        _, fp32_other = replay(wrapper, tape, mode, max_decode_steps=8, capture_logits=True)
        comparison = compare_logits(torch, fp32_reference, fp32_other)
        comparison['passed'] = (comparison['max_relative_l2_error'] <= config['validation_fp32_relative_l2_tolerance']
                                and comparison['top1_agreement'] >= config['validation_top1_agreement_min'])
        fp32_validations[mode] = comparison
    report = {'checked_at_utc': now(), 'sample_index': sample_index, 'native_fields_equal': equality,
              'numeric_replay_bf16': validations, 'numeric_replay_fp32': fp32_validations,
              'reference_forward_stats': reference_result['forward_stats'],
              'relative_l2_tolerance': config['validation_relative_l2_tolerance'],
              'fp32_relative_l2_tolerance': config['validation_fp32_relative_l2_tolerance'],
              'top1_agreement_min': config['validation_top1_agreement_min'],
              'protocol_revision': config.get('validation_protocol_revision'),
              'note': 'Native A must be exact. FP32 arithmetic is the structural equivalence gate; BF16 L2 differences are reported, with a separate BF16 top1 guard. Production and timing runs remain BF16. A/B answer differences may reflect rounding and sampling, rather than lost information.'}
    atomic(out/'validation.json', report)
    if not (all(x['passed'] for x in fp32_validations.values()) and
            all(x['top1_agreement'] >= config['validation_top1_agreement_min'] for x in validations.values())):
        raise RuntimeError('Numerical validation failed; inspect validation.json before running the suite.')
    atomic(out/'DONE', {'at_utc': now()})


def quality(config, mode, limit):
    torch, wrapper, engine, items, args, set_seed, info = load_environment(config)
    root = Path(config['run_dir'])
    out = root/'quality'/mode
    out.mkdir(parents=True, exist_ok=True)
    atomic(out/'model.json', info)
    rows = read_rows(out/'predictions.jsonl')
    if limit > config['expected_samples']:
        raise RuntimeError('Requested phase exceeds the configured experiment sample limit.')
    count = min(limit, len(items), config['expected_samples'])
    if [r['sample_index'] for r in rows] != list(range(len(rows))):
        raise RuntimeError('Checkpoint is not a continuous prefix.')
    if len(rows) > count:
        raise RuntimeError('Existing checkpoint is larger than the requested stage.')
    # Warm up before restoring the reference RNG; warmup is excluded from metrics.
    set_seed(args.seed)
    engine.run_sample(items[0], mode)
    set_seed(args.seed)
    rng_dir, tapes = root/'reference_rng', root/'tapes'
    rng_dir.mkdir(exist_ok=True)
    tapes.mkdir(exist_ok=True)
    if mode == 'original' and rows:
        restore_rng(torch, torch.load(rng_dir/f'{len(rows)-1:04d}.after.pt', weights_only=True))
    for index in range(len(rows), count):
        if mode == 'original':
            torch.save(rng_state(torch), rng_dir/f'{index:04d}.before.pt')
        else:
            restore_rng(torch, torch.load(rng_dir/f'{index:04d}.before.pt', weights_only=True))
        row, tape = engine.run_sample(items[index], mode,
                                      save_tape=(mode == 'original' and index < config['replay_samples']))
        row.update(sample_index=index, question_sha256=hashlib.sha256(items[index]['question'].encode()).hexdigest())
        if mode == 'original':
            torch.save(rng_state(torch), rng_dir/f'{index:04d}.after.pt')
        if tape is not None:
            tape.update(sample_index=index, question_sha256=row['question_sha256'])
            torch.save(tape, tapes/f'{index:04d}.pt')
        with (out/'predictions.jsonl').open('a') as handle:
            handle.write(json.dumps(row, ensure_ascii=False)+'\n')
            handle.flush()
        rows.append(row)
        atomic(out/'progress.json', {'updated_at_utc': now(), 'mode': mode, 'samples': len(rows),
                                     'expected_samples': config['expected_samples'], 'correct': sum(r['correct'] for r in rows)})
        print(json.dumps({'phase': 'quality', 'mode': mode, 'sample': index+1, 'target': count,
                          'correct': row['correct'], 'sec': round(row['inference_wall_sec'], 3)}), flush=True)
    if len(rows) == config['expected_samples']:
        atomic(out/'DONE', {'at_utc': now(), 'samples': len(rows)})
    else:
        atomic(out/'PILOT_DONE', {'at_utc': now(), 'samples': len(rows)})
    engine.close()


def benchmark(config):
    torch, wrapper, engine, items, args, set_seed, info = load_environment(config)
    engine.close()
    del engine
    from engine import replay
    root = Path(config['run_dir'])
    out = root/'replay'
    out.mkdir(exist_ok=True)
    atomic(out/'model.json', info)
    path = out/'measurements.jsonl'
    if path.exists():
        raise RuntimeError('Replay output already exists; no duplicate benchmark measurements will be appended.')
    modes = ('original', 'rebuild_handoff', 'full_recompute')
    first = torch.load(root/'tapes'/'0000.pt', weights_only=True)
    for mode in modes:
        replay(wrapper, first, mode, max_decode_steps=min(8, config['replay_max_decode_steps']))
    for index in range(config['replay_samples']):
        tape = torch.load(root/'tapes'/f'{index:04d}.pt', weights_only=True)
        for repeat in range(config['replay_repeats']):
            # Counterbalance ordering so original is not always the coldest mode.
            shift = (index+repeat) % len(modes)
            order = modes[shift:]+modes[:shift]
            for position, mode in enumerate(order):
                row, _ = replay(wrapper, tape, mode, max_decode_steps=config['replay_max_decode_steps'])
                row.update(sample_index=index, question_sha256=tape['question_sha256'],
                           repeat=repeat, order_position=position)
                with path.open('a') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False)+'\n')
                print(json.dumps({'phase': 'replay', 'mode': mode, 'sample': index+1,
                                  'repeat': repeat, 'sec': round(row['inference_wall_sec'], 3)}), flush=True)
    atomic(out/'DONE', {'at_utc': now(), 'samples': config['replay_samples'], 'repeats': config['replay_repeats']})


def stage_plan(config):
    target = config['expected_samples']
    pilot = min(config['pilot_samples'], target)
    stages = [('validation', ['--phase', 'validate'])]
    for mode in ('original', 'rebuild_handoff', 'no_communication'):
        stages.append(('pilot_'+mode, ['--phase', 'quality', '--mode', mode, '--limit', str(pilot)]))
    stages.append(('replay', ['--phase', 'replay']))
    # Full-scope phases exist only when the caller explicitly configures a
    # larger experiment target. Successful pilots do not expand that target.
    if target > pilot:
        for mode in ('original', 'rebuild_handoff', 'no_communication'):
            stages.append(('full_'+mode, ['--phase', 'quality', '--mode', mode, '--limit', str(target)]))
    return stages


def stage_complete(root, name, arguments, config):
    """Resume completed phases, including a reference prefix larger than pilot."""
    root = Path(root)
    if name == 'validation':
        return (root/'validation/DONE').exists()
    if name == 'replay':
        rows = read_rows(root/'replay/measurements.jsonl')
        required = {(mode, index, repeat) for mode in config['replay_modes']
                    for index in range(config['replay_samples']) for repeat in range(config['replay_repeats'])}
        return ((root/'replay/DONE').exists() and len(rows) == len(required)
                and {(r['mode'], r['sample_index'], r['repeat']) for r in rows} == required)
    if '--mode' in arguments:
        mode = arguments[arguments.index('--mode')+1]
        limit = int(arguments[arguments.index('--limit')+1])
        rows = read_rows(root/'quality'/mode/'predictions.jsonl')
        if [row['sample_index'] for row in rows] != list(range(len(rows))):
            raise RuntimeError('Non-contiguous resume checkpoint: '+mode)
        if len(rows) > config['expected_samples']:
            raise RuntimeError('Resume checkpoint exceeds configured scope: '+mode)
        return len(rows) >= limit
    return False


def suite(config, config_path):
    root = Path(config['run_dir'])
    logs = root/'logs'
    logs.mkdir(exist_ok=True)
    frozen = Path(__file__).resolve().parent
    atomic(root/'STARTED', {'at_utc': now(), 'job_id': os.environ.get('SLURM_JOB_ID')})
    stages = stage_plan(config)
    child = None

    def terminate(number, frame):
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
        raise SystemExit(128+number)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        for name, args in stages:
            if stage_complete(root, name, args, config):
                print('SKIP_COMPLETED', name, now(), flush=True)
                continue
            atomic(root/'current_stage.json', {'stage': name, 'started_at_utc': now()})
            print('START', name, now(), flush=True)
            with (logs/(name+'.log')).open('w') as handle:
                child = subprocess.Popen([sys.executable, str(frozen/'experiment.py'), '--config', str(config_path), *args],
                                         stdout=handle, stderr=subprocess.STDOUT)
                code = child.wait()
            child = None
            if code:
                raise RuntimeError(f'Stage {name} failed with exit code {code}; inspect logs/{name}.log')
            print('DONE', name, now(), flush=True)
            subprocess.run([sys.executable, str(frozen/'summarize.py'), '--run-dir', str(root)], check=True)
        atomic(root/'DONE', {'at_utc': now()})
        subprocess.run([sys.executable, str(frozen/'summarize.py'), '--run-dir', str(root)], check=True)
    except BaseException as error:
        atomic(root/'FAILED', {'at_utc': now(), 'error': repr(error)})
        subprocess.run([sys.executable, str(frozen/'summarize.py'), '--run-dir', str(root)], check=False)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--phase', choices=('suite', 'validate', 'quality', 'replay'), default='suite')
    parser.add_argument('--mode', choices=('original', 'rebuild_handoff', 'no_communication'), default='original')
    parser.add_argument('--limit', type=int, default=128)
    ns = parser.parse_args()
    config = json.loads(ns.config.read_text())
    if ns.phase == 'suite':
        suite(config, ns.config)
    elif ns.phase == 'validate':
        validation(config)
    elif ns.phase == 'quality':
        quality(config, ns.mode, ns.limit)
    else:
        benchmark(config)


if __name__ == '__main__':
    main()
