#!/usr/bin/env python3
"""Resolve the original CLI; optionally observe HF outputs without changing them."""
import argparse
import ast
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


def stamp():
    return datetime.now(timezone.utc).isoformat()


def stop_on_signal(number, frame):
    raise SystemExit(128 + number)


def atomic_json(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def git(source, *args):
    result = subprocess.run(['git', '-C', str(source), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def original_parser(source):
    """Build only argparse declarations, without importing torch/vLLM/model code."""
    parser = argparse.ArgumentParser(prog='upstream/run.py')
    for node in ast.walk(ast.parse((source / 'run.py').read_text())):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'parser'
                and node.func.attr == 'add_argument'):
            positional = [ast.literal_eval(arg) for arg in node.args]
            keywords = {}
            for keyword in node.keywords:
                if keyword.arg == 'type':
                    keywords['type'] = {'str': str, 'int': int, 'float': float}[keyword.value.id]
                else:
                    keywords[keyword.arg] = ast.literal_eval(keyword.value)
            parser.add_argument(*positional, **keywords)
    return parser


def resolve(source, cli, mode, allow_dirty, expected_commit):
    source = source.expanduser().resolve()
    if not (source / 'run.py').is_file():
        raise ValueError(f'Không có upstream/run.py tại {source}')
    commit = git(source, 'rev-parse', 'HEAD')
    clean = git(source, 'diff', 'HEAD', '--name-only') == ''
    if not allow_dirty and (commit is None or not clean):
        raise ValueError('Source không phải Git checkout sạch. Chọn SOURCE_DIR sạch hoặc đặt ALLOW_DIRTY_SOURCE=1 rõ ràng.')
    if expected_commit and commit != expected_commit:
        raise ValueError(f'Commit {commit} khác EXPECTED_COMMIT={expected_commit}')
    args = vars(original_parser(source).parse_args(cli))
    if mode == 'observe' and args.get('use_vllm'):
        raise ValueError('Observer đếm token cho HF. Để dùng vLLM CLI gốc, đặt RUN_MODE=native.')
    source_files = {}
    paths = [source / name for name in ['run.py', 'models.py', 'data.py', 'prompts.py', 'utils.py']]
    paths += sorted((source / 'methods').glob('*.py'))
    for path in paths:
        if path.is_file():
            source_files[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
    source_digest = hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest()
    # These differ by method and are recorded separately in each method/config.json.
    method_specific = {'method', 'latent_steps', 'latent_space_realign', 'think',
                       'text_mas_context_length', 'enable_prefix_caching', 'use_second_HF_model', 'device2'}
    common = {key: value for key, value in args.items() if key not in method_specific}
    common.update(source_commit=commit, source_digest=source_digest, run_mode=mode)
    signature = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()[:12]
    slug = lambda value: ''.join(c if c.isalnum() or c in '._-' else '-' for c in str(value))
    tag = slug(os.environ.get('RUN_TAG', 'repro'))
    output_root = Path(os.environ.get('OUTPUT_ROOT', str(Path.home() / 'latentmas-batch-runs'))).expanduser()
    name = f"{tag}-{slug(args['task'])}-{slug(args['model_name'])}-{args['prompt']}-n{args['max_samples']}-s{args['seed']}-{signature}"
    run_dir = Path(os.environ['RUN_DIR']).expanduser() if os.environ.get('RUN_DIR') else output_root / name
    return {'source_dir': str(source), 'source_commit': commit, 'source_clean': clean,
            'source_file_sha256': source_files, 'common_configuration': common,
            'configuration_signature': signature, 'run_dir': str(run_dir.resolve()),
            'method': args['method'], 'mode': mode, 'arguments': args, 'argv': ['run.py', *cli],
            'python_executable': sys.executable, 'python_version': sys.version,
            'runtime_environment': {key: os.environ.get(key) for key in [
                'HF_HOME', 'HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'PYTHONHASHSEED', 'OMP_NUM_THREADS',
                'MPLBACKEND', 'CONDA_PREFIX', 'VIRTUAL_ENV', 'CUDA_VISIBLE_DEVICES']}}


def prepare_group(root, plan):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        group = root / 'run_config.json'
        if group.exists():
            previous = json.loads(group.read_text())
            if previous['configuration_signature'] != plan['configuration_signature']:
                raise ValueError('RUN_DIR chứa cấu hình chung khác. Chọn RUN_DIR/RUN_TAG mới.')
        else:
            atomic_json(group, {'configuration_signature': plan['configuration_signature'],
                               'common_configuration': plan['common_configuration'], 'created_at_utc': stamp()})
            atomic_json(root / 'dataset.json', {'task': plan['arguments']['task'],
                                               'requested_split': plan['arguments']['split'],
                                               'requested_max_samples': plan['arguments']['max_samples'],
                                               'selection': 'original upstream loader order; observed without changing the loader'})


def merge_manifest(root, rows):
    with (root / '.manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / 'samples.json'
        manifest = json.loads(path.read_text()) if path.exists() else []
        for row in rows:
            entry = {key: row[key] for key in ['question', 'gold', 'sample_index', 'question_sha256']}
            entry['solution'] = row.get('solution', '')
            index = entry['sample_index']
            if index < len(manifest):
                if any(manifest[index][key] != entry[key] for key in ['question', 'gold', 'question_sha256']):
                    raise ValueError(f'Dataset khác giữa các methods tại sample {index}')
            elif index == len(manifest):
                manifest.append(entry)
            else:
                raise ValueError('Manifest không phải prefix liên tục')
        atomic_json(path, manifest)


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p, d = k/n, 1 + z*z/n
    center = (p + z*z/(2*n))/d
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [center-radius, center+radius]


def observe(run, torch, root, output, plan):
    generation_events, records = [], []
    original_init = run.ModelWrapper.__init__

    def observed_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        original_generate = self.model.generate
        config = self.model.generation_config
        model_config = getattr(self.model, 'config', None)
        model_info = {'repo_id': plan['arguments']['model_name'],
                      'revision': getattr(model_config, '_commit_hash', None),
                      'dtype': str(getattr(self.model, 'dtype', 'unknown'))}
        atomic_json(output / 'model.json', model_info)
        with (root / '.manifest.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            model_path = root / 'model.json'
            if model_path.exists():
                previous = json.loads(model_path.read_text())
                if previous != model_info:
                    raise ValueError('Model revision/dtype khác giữa các methods trong cùng RUN_DIR')
            else:
                atomic_json(model_path, model_info)

        def observed_generate(*args, **kwargs):
            result = original_generate(*args, **kwargs)
            width = kwargs['input_ids'].shape[-1]
            new_ids = result.sequences[:, width:].tolist()
            eos = kwargs.get('eos_token_id', config.eos_token_id)
            eos = set(eos if isinstance(eos, (tuple, list)) else [eos]) if eos is not None else set()
            event = []
            for ids in new_ids:
                length = next((i+1 for i, token in enumerate(ids) if token in eos), len(ids))
                event.append({'output_tokens_including_eos': length,
                              'hit_token_cap': length >= kwargs['max_new_tokens']})
            generation_events.append(event)
            return result

        self.model.generate = observed_generate

    run.ModelWrapper.__init__ = observed_init
    original_process = run.process_batch
    batch_number = 0

    def synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def observed_process(method, batch, processed, preds, progress, max_samples, args):
        nonlocal batch_number
        before, event_start = len(preds), len(generation_events)
        synchronize()
        start = time.perf_counter()
        result = original_process(method, batch, processed, preds, progress, max_samples, args)
        synchronize()
        elapsed = time.perf_counter() - start
        added = preds[before:]
        events = generation_events[event_start:]
        if not added:
            return result
        if any(len(event) != len(added) for event in events):
            raise RuntimeError('Không thể gán generation events cho batch; giữ log và dừng thay vì ghi sai số đo.')
        batch_rows = []
        for index, original in enumerate(added):
            row = dict(original)
            row.update(sample_index=processed+index,
                       question_sha256=hashlib.sha256(row['question'].encode()).hexdigest(),
                       inference_wall_sec=elapsed/len(added), batch_wall_sec=elapsed,
                       batch_id=batch_number, batch_size=len(added),
                       timing_attribution='whole_sample' if len(added) == 1 else 'batch_wall_time_divided_by_batch_size')
            row['generation_events'] = [event[index] for event in events]
            row['output_tokens_including_eos'] = sum(event['output_tokens_including_eos'] for event in row['generation_events'])
            row['hit_token_cap'] = any(event['hit_token_cap'] for event in row['generation_events'])
            batch_rows.append(row)
        merge_manifest(root, batch_rows)
        with (output / 'predictions.jsonl').open('a') as handle:
            for row in batch_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            handle.flush()
        records.extend(batch_rows)
        batch_number += 1
        return result

    run.process_batch = observed_process
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    run.main()
    total = time.perf_counter() - started
    expected = plan['arguments']['max_samples']
    if expected >= 0 and len(records) > expected:
        raise RuntimeError(f'Có {len(records)} records vượt giới hạn {expected}')
    n, correct = len(records), sum(bool(row.get('correct')) for row in records)
    task = plan['arguments']['task']
    choice_task = task in {'arc_easy', 'arc_challenge', 'gpqa', 'medqa'}
    invalid = sum(row.get('prediction') not in ['a', 'b', 'c', 'd'] for row in records) if choice_task else None
    metrics = {'method': plan['method'], 'samples': n, 'requested_max_samples': expected,
               'correct': correct, 'accuracy': correct/n if n else 0,
               'wilson_95_interval': wilson(correct, n), 'seed': plan['arguments']['seed'],
               'output_tokens_including_eos': sum(row['output_tokens_including_eos'] for row in records),
               'token_cap_samples': sum(row['hit_token_cap'] for row in records), 'parse_failure_samples': invalid,
               'inference_wall_sec': sum(row['inference_wall_sec'] for row in records),
               'process_wall_sec_including_model_load': total,
               'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
               'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               'source_commit': plan['source_commit'], 'arguments': plan['arguments'],
               'timing_note': 'Batch size >1 uses equal allocation of batch wall time, not individually measured sample latency.'}
    atomic_json(output / 'metrics.json', metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=['observe', 'native'], default='observe')
    parser.add_argument('--allow-dirty-source', action='store_true')
    parser.add_argument('--expected-commit', default='')
    parser.add_argument('--plan', action='store_true', help='Resolve original CLI without loading model or creating output files')
    parser.add_argument('cli', nargs=argparse.REMAINDER)
    cfg = parser.parse_args()
    cli = cfg.cli[1:] if cfg.cli[:1] == ['--'] else cfg.cli
    plan = resolve(cfg.source_dir, cli, cfg.mode, cfg.allow_dirty_source, cfg.expected_commit)
    if cfg.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    root = Path(plan['run_dir'])
    prepare_group(root, plan)
    output = root / 'results' / plan['method']
    # Bash creates this directory atomically before the child starts.
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ['predictions.jsonl', 'metrics.json', 'config.json']):
        raise FileExistsError(f'Kết quả đã tồn tại tại {output}; dùng RUN_DIR/RUN_TAG mới')
    atomic_json(output / 'config.json', plan)
    atomic_json(output / 'command.json', plan['argv'])
    atomic_json(output / 'slurm.json', {key: os.environ.get(key) for key in [
        'SLURM_JOB_ID', 'SLURM_JOB_NODELIST', 'SLURM_CPUS_PER_TASK', 'SLURM_JOB_PARTITION',
        'SLURM_MEM_PER_NODE', 'SLURM_GPUS', 'SLURM_GPUS_PER_NODE', 'CUDA_VISIBLE_DEVICES']})
    (output / 'STARTED').write_text(stamp() + '\n')
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop_on_signal)
    try:
        source = Path(plan['source_dir'])
        sys.path.insert(0, str(source))
        os.chdir(source)
        sys.argv = plan['argv']
        spec = importlib.util.spec_from_file_location('latentmas_original_run', source / 'run.py')
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        if cfg.mode == 'native':
            run.main()
        else:
            import torch
            if plan['arguments']['device'].startswith('cuda') and not torch.cuda.is_available():
                raise RuntimeError('CUDA không sẵn sàng; không tự fallback sang CPU')
            observe(run, torch, root, output, plan)
        (output / 'DONE').write_text(stamp() + '\n')
        if all((root / 'results' / method / 'DONE').exists() for method in ['baseline', 'text_mas', 'latent_mas']):
            (root / 'DONE').write_text(stamp() + '\n')
    except BaseException as error:
        atomic_json(output / 'failure.json', {'time_utc': stamp(), 'type': type(error).__name__, 'message': str(error)})
        (output / 'FAILED').write_text(stamp() + '\n')
        raise


if __name__ == '__main__':
    main()
