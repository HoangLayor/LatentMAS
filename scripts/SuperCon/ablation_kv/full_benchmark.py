"""Full ARC ablation orchestration; the validated inference engine is unchanged.

Reuse audited free-generation prefixes. Fresh paired replay covers every sample;
individual questions are committed atomically so interrupted jobs can resume.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from summarize import atomic

HERE = Path(__file__).resolve().parent
QUALITY = ('original', 'rebuild_handoff', 'no_communication')
REPLAY = ('original', 'rebuild_handoff', 'full_recompute')
NATIVE_FIELDS = ('question', 'gold', 'solution', 'prediction', 'raw_prediction', 'agents', 'correct')
FILES = ('engine.py', 'experiment.py', 'summarize.py', 'full_benchmark.py',
         'full_report.py', 'run_full_job.sh', 'run_full_report.sh')


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def validate_rows(rows, manifest, prefix=True):
    ids = [r['sample_index'] for r in rows]
    if len(ids) != len(set(ids)) or (prefix and ids != list(range(len(rows)))):
        raise ValueError('Duplicate or non-contiguous sample checkpoint')
    for row in rows:
        index = row['sample_index']
        if not 0 <= index < len(manifest):
            raise ValueError('Sample outside configured benchmark')
        expected = manifest[index]
        if (row['question_sha256'] != hashlib.sha256(row['question'].encode()).hexdigest()
                or row['question_sha256'] != expected['question_sha256'] or row['gold'] != expected['gold']):
            raise ValueError('Question/order/gold differs from frozen benchmark')
        if bool(row['correct']) != bool(row['prediction'] and row['prediction'] == row['gold']):
            raise ValueError('Stored correctness does not match prediction/gold')


def quality_rows(root, mode, manifest):
    folder = Path(root)/'quality'/mode
    rows = read_rows(folder/'imported_predictions.jsonl')
    validate_rows(rows, manifest)
    indexed = {r['sample_index']: r for r in rows}
    for path in sorted((folder/'records').glob('*.json')):
        row = json.loads(path.read_text())
        if row['sample_index'] in indexed:
            raise ValueError('New record duplicates an imported sample')
        indexed[row['sample_index']] = row
    result = [indexed[i] for i in sorted(indexed)]
    validate_rows(result, manifest)
    return result


def shard_indices(total, shards, task):
    if total < 1 or shards < 1 or not 0 <= task < shards:
        raise ValueError('Invalid replay shard')
    return list(range(task, total, shards))


def validate_replay_case(rows, index, config, question_sha=None):
    expected = {(mode, repeat) for mode in REPLAY for repeat in range(config['replay_repeats'])}
    keys = [(r['mode'], r['repeat']) for r in rows]
    if len(rows) != len(expected) or set(keys) != expected:
        raise ValueError('Incomplete or duplicate replay case')
    signatures = set()
    for row in rows:
        if row['sample_index'] != index or (question_sha and row['question_sha256'] != question_sha):
            raise ValueError('Replay question does not match manifest')
        signatures.add((row['decode_tokens'], row['latent_steps'], row['history_positions']))
        if row['mode'] == 'full_recompute' and row['peak_kv_bytes'] != 0:
            raise ValueError('No-cache replay returned a KV cache')
        if row['inference_wall_sec'] <= 0:
            raise ValueError('Invalid replay duration')
    if len(signatures) != 1:
        raise ValueError('Replay workloads are not equal')


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save_torch(torch, value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    torch.save(value, temp)
    temp.replace(path)


def verify_frozen(config):
    for name, expected in config['code_sha256'].items():
        if digest(Path(config['code_dir'])/name) != expected:
            raise ValueError('Frozen experiment code changed: '+name)


def prepare(args):
    reference, a_source, bd_source = args.reference.resolve(), args.original_prefix.resolve(), args.candidate_prefix.resolve()
    previous = json.loads((reference/'results/latent_mas/config.json').read_text())
    manifest = json.loads((reference/'submission/expected_samples.json').read_text())
    native = read_rows(reference/'results/latent_mas/predictions.jsonl')
    if len(manifest) != 1172 or len(native) != 1172:
        raise ValueError('Require the completed 1172-question reference')
    validate_rows(native, manifest)
    source = Path(previous['source_dir'])
    if subprocess.check_output(['git', '-C', str(source), 'diff', 'HEAD', '--name-only'], text=True).strip():
        raise ValueError('Baseline source must remain unchanged')
    for name, expected in previous['source_file_sha256'].items():
        if digest(source/name) != expected:
            raise ValueError('Baseline source hash mismatch: '+name)
    if not 1 <= args.shards <= 1172 or not 1 <= args.concurrency <= args.shards:
        raise ValueError('Invalid shard/concurrency count')
    if args.repeats < 1 or not 1 <= args.decode_tokens <= 2048:
        raise ValueError('Invalid replay workload')
    model = json.loads((reference/'results/latent_mas/model.json').read_text())
    config = {'schema_version': 3, 'created_at_utc': now(), 'expected_samples': 1172,
              'dataset_samples': 1172, 'scope': 'explicit_full_benchmark', 'automatic_scope_expansion': False,
              'reference_full_benchmark': str(reference), 'source_dir': str(source),
              'source_commit': previous['source_commit'], 'source_file_sha256': previous['source_file_sha256'],
              'upstream_arguments': previous['arguments'], 'model_revision': model['revision'],
              'quality_modes': list(QUALITY), 'replay_modes': list(REPLAY),
              'replay_samples': 1172, 'replay_repeats': args.repeats,
              'replay_max_decode_steps': args.decode_tokens, 'replay_shards': args.shards,
              'array_concurrency': args.concurrency, 'validation_indices': [0, 585, 1171],
              'validation_relative_l2_tolerance': .02, 'validation_top1_agreement_min': .85,
              'validation_fp32_relative_l2_tolerance': .0001,
              'validation_protocol_revision': 'Same FP32 structural/BF16 diagnostic gates as subset; fresh validation at three fixed dataset positions.',
              'sampling_protocol': 'Seed42 original global stream; B/D restore original Torch CPU/CUDA RNG before each question.',
              'replay_protocol': 'Fresh A/B/C on all questions; same BF16 embeddings and original output IDs; rotate modes each question/repeat; same GPU within each paired triplet.',
              'resources': {'partition': args.partition, 'account': args.account, 'qos': args.qos,
                            'gres': 'gpu:v100:1', 'cpus': 4, 'memory': '24G',
                            'quality_time': args.quality_time, 'replay_time': args.replay_time}}
    if config['upstream_arguments']['seed'] != 42 or config['upstream_arguments']['generate_bs'] != 1:
        raise ValueError('This protocol extends the seed42 batch1 reference only')
    sources, selections = {}, {}
    for mode in QUALITY:
        origin = a_source if mode == 'original' else bd_source
        old = json.loads((origin/'config.json').read_text())
        for key in ('source_commit', 'source_file_sha256', 'model_revision', 'upstream_arguments'):
            if old[key] != config[key]:
                raise ValueError('Incompatible historical checkpoint: '+key)
        if old.get('measurement_code_sha256', old['code_sha256'])['engine.py'] != digest(HERE/'engine.py'):
            raise ValueError('Different historical inference engine')
        if json.loads((origin/'submission/expected_samples.json').read_text()) != manifest:
            raise ValueError('Historical dataset manifest differs')
        path = origin/'quality'/mode/'predictions.jsonl'
        rows = read_rows(path)
        validate_rows(rows, manifest)
        if mode == 'original' and any(any(row[k] != native[i][k] for k in NATIVE_FIELDS) for i, row in enumerate(rows)):
            raise ValueError('Original prefix differs from native full benchmark')
        for i in range(len(rows)):
            if mode == 'original' and any(not (origin/'reference_rng'/f'{i:04d}.{phase}.pt').is_file() for phase in ('before', 'after')):
                raise ValueError('Original prefix lacks required RNG states')
        sources[mode] = {'run_dir': str(origin), 'rows': len(rows), 'predictions_sha256': digest(path)}
        selections[mode] = (origin, rows)
    if any(len(selections[m][1]) > len(selections['original'][1]) for m in QUALITY[1:]):
        raise ValueError('Candidate prefix is longer than available original RNG')
    tag = args.tag or 'kv-ablation-full-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root = args.output_root.resolve()/tag
    code = root/'submission/code'
    code.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        shutil.copy2(HERE/name, code/name)
    config.update(run_dir=str(root), code_dir=str(code), imported=sources,
                  code_sha256={name: digest(code/name) for name in FILES})
    (root/'submission/expected_samples.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    provenance = []
    for mode, (origin, rows) in selections.items():
        folder = root/'quality'/mode
        (folder/'records').mkdir(parents=True)
        shutil.copy2(origin/'quality'/mode/'predictions.jsonl', folder/'imported_predictions.jsonl')
        for name in ('model.json',):
            shutil.copy2(origin/'quality'/mode/name, folder/('imported_'+name))
        if mode == 'original':
            for i in range(len(rows)):
                for phase in ('before', 'after'):
                    src = origin/'reference_rng'/f'{i:04d}.{phase}.pt'
                    dest = root/'reference_rng'/src.name
                    dest.parent.mkdir(exist_ok=True)
                    shutil.copy2(src, dest)
                    provenance.append({'path': str(dest.relative_to(root)), 'source': str(src), 'sha256': digest(src)})
            for src in sorted((origin/'tapes').glob('*.pt')):
                dest = root/'tapes'/src.name
                dest.parent.mkdir(exist_ok=True)
                shutil.copy2(src, dest)
                provenance.append({'path': str(dest.relative_to(root)), 'source': str(src), 'sha256': digest(src)})
    atomic(root/'submission/import_provenance.json', {'created_at_utc': now(), 'quality': sources, 'artifacts': provenance,
           'old_replay_reused': False, 'note': 'Old 16-question replay is not mixed into the new full-benchmark measurements.'})
    atomic(root/'config.json', config)
    runtime = {'ABLATION_CODE_DIR': str(code), 'VENV_DIR': str(args.venv.resolve()), 'HF_HOME': str(args.hf_home.resolve()),
               'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'OMP_NUM_THREADS': '4', 'MPLBACKEND': 'Agg'}
    (root/'runtime.env').write_text('\n'.join('export '+k+'='+shlex.quote(v) for k,v in runtime.items())+'\n')
    atomic(root/'submission/launch_plan.json', launch_plan(config))
    from full_report import report
    report(root)
    print(json.dumps({'run_dir': str(root), 'imported': sources, 'plan': str(root/'submission/launch_plan.json')}, indent=2))
    return root


def launch_plan(config):
    root, code = Path(config['run_dir']), Path(config['code_dir'])
    r = config['resources']
    common = ['--account='+r['account'], '--partition='+r['partition'], '--qos='+r['qos'],
              '--gres='+r['gres'], '--cpus-per-task=4', '--mem=24G']
    wrapper = [str(code/'run_full_job.sh'), str(root/'config.json')]
    def job(name, phase, flags=(), extra=(), dependencies=()):
        return {'name': name, 'dependencies': list(dependencies), 'command':
                ['sbatch','--parsable','--export=ALL','--job-name='+name,*common,
                 '--output='+str(root/'submission'/f'{name}-%A_%a.out'), *flags, *wrapper, phase, *extra]}
    jobs = [job('validation','validate', ['--time=01:00:00']),
            job('quality_A','quality',['--time='+r['quality_time']],['--mode','original'],['validation']),
            job('quality_B','quality',['--time='+r['quality_time']],['--mode','rebuild_handoff'],['quality_A']),
            job('quality_D','quality',['--time='+r['quality_time']],['--mode','no_communication'],['quality_A']),
            job('paired_replay','replay',['--time='+r['replay_time'],
                f"--array=0-{config['replay_shards']-1}%{config['array_concurrency']}"],[],['quality_A'])]
    for name, deps in [('report_after_A',['quality_A']), ('final_report',['validation','quality_A','quality_B','quality_D','paired_replay'])]:
        jobs.append({'name':name,'dependencies':deps,'dependency_type':'afterany','command':
           ['sbatch','--parsable','--export=ALL','--job-name='+name,'--partition=cpu','--qos=cpu','--account='+r['account'],
            '--cpus-per-task=1','--mem=4G','--time=01:00:00','--kill-on-invalid-dep=yes',
            '--output='+str(root/'submission'/f'{name}-%j.out'),str(code/'run_full_report.sh'),str(root/'config.json')]})
    return {'jobs': jobs, 'ordering': 'afterok validation → A; B/D/replay depend on A; reports afterany',
            'resume': 'A/B/D commit each question atomically; replay commits all repeats/modes per question atomically.'}


def submit(root, dry_run=False):
    root = Path(root).resolve()
    config = json.loads((root/'config.json').read_text())
    verify_frozen(config)
    path = root/'submission/jobs.json'
    if path.exists():
        raise ValueError('A submission manifest already exists; use its commands for an explicit resume, not duplicate submission')
    plan, ids, record = launch_plan(config), {}, {'created_at_utc': now(), 'jobs': []}
    for entry in plan['jobs']:
        command = list(entry['command'])
        if entry['dependencies']:
            kind = entry.get('dependency_type','afterok')
            command.insert(1, '--dependency='+kind+':'+':'.join(ids[d] for d in entry['dependencies']))
            if kind == 'afterok':
                command.insert(1, '--kill-on-invalid-dep=yes')
        item = {'name': entry['name'], 'command': command}
        if dry_run:
            ids[entry['name']] = 'DRY_'+entry['name']
            item['state'] = 'DRY_RUN'
        else:
            proc = subprocess.run(command, cwd=root, text=True, capture_output=True)
            item.update(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
            job_id = proc.stdout.strip().split(';')[0]
            if proc.returncode or not job_id.isdigit():
                record['jobs'].append(item)
                atomic(path, record)
                raise RuntimeError('sbatch failed; inspect '+str(path))
            ids[entry['name']] = job_id
            item['job_id'] = job_id
        record['jobs'].append(item)
        if not dry_run:
            atomic(path, record)
    print(json.dumps(record, indent=2))


def quality(config, mode):
    from experiment import load_environment, rng_state, restore_rng
    root = Path(config['run_dir'])
    manifest = json.loads((root/'submission/expected_samples.json').read_text())
    folder = root/'quality'/mode
    with lock(folder/'worker.lock'):
        rows = quality_rows(root, mode, manifest)
        if len(rows) == config['expected_samples']:
            atomic(folder/'DONE', {'samples':len(rows),'at_utc':now()})
            return
        torch, wrapper, engine, items, args, set_seed, info = load_environment(config)
        atomic(folder/'model.json', {**info,'job_id':os.environ.get('SLURM_JOB_ID')})
        native = read_rows(Path(config['reference_full_benchmark'])/'results/latent_mas/predictions.jsonl')
        set_seed(args.seed)
        engine.run_sample(items[0], mode)
        set_seed(args.seed)
        if mode == 'original' and rows:
            restore_rng(torch, torch.load(root/'reference_rng'/f'{len(rows)-1:04d}.after.pt', weights_only=True))
        for index in range(len(rows), config['expected_samples']):
            if mode == 'original':
                save_torch(torch, rng_state(torch), root/'reference_rng'/f'{index:04d}.before.pt')
            else:
                restore_rng(torch, torch.load(root/'reference_rng'/f'{index:04d}.before.pt', weights_only=True))
            row, tape = engine.run_sample(items[index], mode, save_tape=mode=='original')
            row.update(sample_index=index, question_sha256=manifest[index]['question_sha256'],
                       job_id=os.environ.get('SLURM_JOB_ID'))
            if mode == 'original':
                save_torch(torch, rng_state(torch), root/'reference_rng'/f'{index:04d}.after.pt')
                tape.update(sample_index=index, question_sha256=row['question_sha256'])
                save_torch(torch, tape, root/'tapes'/f'{index:04d}.pt')
                row['native_fields_equal'] = {key:row[key]==native[index][key] for key in NATIVE_FIELDS}
            # Commit record last: interrupted uncommitted RNG/tapes are safely recomputed.
            atomic(folder/'records'/f'{index:04d}.json', row)
            rows.append(row)
            atomic(folder/'progress.json', {'mode':mode,'samples':len(rows),'target':config['expected_samples'],'at_utc':now()})
            print(json.dumps({'mode':mode,'sample':index+1,'target':config['expected_samples'],'sec':row['inference_wall_sec']}),flush=True)
            if mode == 'original' and not all(row['native_fields_equal'].values()):
                raise RuntimeError('New original answer/trace differs from native full benchmark at '+str(index))
        engine.close()
        atomic(folder/'DONE', {'samples':len(rows),'at_utc':now()})


def validate(config):
    root = Path(config['run_dir'])
    with lock(root/'validation/worker.lock'):
        for index in config['validation_indices']:
            folder = root/'validation_anchors'/f'{index:04d}'
            marker = folder/'validation/DONE'
            if marker.exists():
                continue
            (folder/'submission').mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/'submission/expected_samples.json',folder/'submission/expected_samples.json')
            anchor = {**config,'run_dir':str(folder),'validation_sample_index':index}
            atomic(folder/'config.json',anchor)
            subprocess.run([sys.executable,str(Path(config['code_dir'])/'experiment.py'),
                            '--config',str(folder/'config.json'),'--phase','validate'],check=True)
        atomic(root/'validation/DONE',{'at_utc':now(),'indices':config['validation_indices']})


def replay_shard(config, task):
    from experiment import load_environment, restore_rng
    from engine import replay
    root = Path(config['run_dir'])
    assigned = shard_indices(config['expected_samples'], config['replay_shards'],task)
    folder = root/'replay_shards'/f'{task:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    with lock(folder/'worker.lock'):
        torch, wrapper, engine, items, args, set_seed, info = load_environment(config)
        manifest = json.loads((root/'submission/expected_samples.json').read_text())
        originals = quality_rows(root,'original',manifest)
        if len(originals) != config['expected_samples'] or not (root/'quality/original/DONE').exists():
            raise ValueError('Original quality/RNG stream is not complete')
        atomic(folder/'model.json',{**info,'job_id':os.environ.get('SLURM_JOB_ID'),'array_task':task})
        # Recreate missing historical tapes before measuring. Remove observer
        # hooks afterwards so all timing uses the unchanged legacy replay path.
        for index in assigned:
            case_path = folder/'cases'/f'{index:04d}.json'
            if case_path.exists():
                validate_replay_case(json.loads(case_path.read_text()),index,config,manifest[index]['question_sha256'])
                continue
            tape_path = root/'tapes'/f'{index:04d}.pt'
            if not tape_path.exists():
                restore_rng(torch,torch.load(root/'reference_rng'/f'{index:04d}.before.pt',weights_only=True))
                observed,tape = engine.run_sample(items[index],'original',save_tape=True)
                fields = {key: observed[key]==originals[index][key] for key in NATIVE_FIELDS}
                atomic(folder/'capture_checks'/f'{index:04d}.json',{'sample_index':index,'fields_equal':fields})
                if not all(fields.values()):
                    raise RuntimeError('Replay tape regeneration differs from stored original at '+str(index))
                tape.update(sample_index=index,question_sha256=manifest[index]['question_sha256'])
                save_torch(torch,tape,tape_path)
        engine.close()
        warmed = False
        for index in assigned:
            case_path = folder/'cases'/f'{index:04d}.json'
            if case_path.exists():
                continue
            tape_path = root/'tapes'/f'{index:04d}.pt'
            tape = torch.load(tape_path,weights_only=True)
            if tape['sample_index']!=index or tape['question_sha256']!=manifest[index]['question_sha256']:
                raise ValueError('Wrong replay tape')
            if not warmed:
                for mode in REPLAY:
                    replay(wrapper,tape,mode,max_decode_steps=min(8,config['replay_max_decode_steps']))
                warmed=True
            measurements=[]
            for repeat in range(config['replay_repeats']):
                offset=(index+repeat)%len(REPLAY)
                for position,mode in enumerate(REPLAY[offset:]+REPLAY[:offset]):
                    row,_=replay(wrapper,tape,mode,max_decode_steps=config['replay_max_decode_steps'])
                    row.update(sample_index=index,question_sha256=manifest[index]['question_sha256'],repeat=repeat,
                               order_position=position,shard=task,job_id=os.environ.get('SLURM_JOB_ID'),
                               gpu=info['gpu'],tape_sha256=digest(tape_path))
                    measurements.append(row)
            validate_replay_case(measurements,index,config,manifest[index]['question_sha256'])
            case_path.parent.mkdir(exist_ok=True)
            atomic(case_path,measurements)
            atomic(folder/'progress.json',{'at_utc':now(),'completed_cases':len(list((folder/'cases').glob('*.json'))),'assigned_cases':len(assigned)})
            print(json.dumps({'phase':'replay','shard':task,'sample':index+1,'measurements':len(measurements)}),flush=True)
        atomic(folder/'DONE',{'at_utc':now(),'samples':len(assigned)})


def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--reference',type=Path,default=Path('/home/hoangu/latentmas-batch-runs/arc-challenge-full-20261124T171255Z'))
    p.add_argument('--original-prefix',type=Path,default=Path('/home/hoangu/latentmas-ablation-runs/kv-ablation-arc-20261125T095343Z'))
    p.add_argument('--candidate-prefix',type=Path,default=Path('/home/hoangu/latentmas-ablation-runs/kv-ablation-arc256-20261126T052914Z'))
    p.add_argument('--output-root',type=Path,default=Path('/home/hoangu/latentmas-ablation-runs'))
    p.add_argument('--tag')
    p.add_argument('--shards',type=int,default=16)
    p.add_argument('--concurrency',type=int,default=4)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--decode-tokens',type=int,default=128)
    p.add_argument('--partition',default='gpu');p.add_argument('--account',default='hpc');p.add_argument('--qos',default='batch-short')
    p.add_argument('--quality-time',default='48:00:00');p.add_argument('--replay-time',default='36:00:00')
    p.add_argument('--venv',type=Path,default=Path('/scratch/hoangu/latentmas-repro-4803113/venv'))
    p.add_argument('--hf-home',type=Path,default=Path('/scratch/hoangu/latentmas-repro-4803113/hf'))
    p=sub.add_parser('submit');p.add_argument('root',type=Path);p.add_argument('--dry-run',action='store_true')
    p=sub.add_parser('worker');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--phase',choices=('validate','quality','replay'),required=True)
    p.add_argument('--mode',choices=QUALITY);p.add_argument('--task',type=int)
    args=ap.parse_args()
    if args.command=='prepare':prepare(args)
    elif args.command=='submit':submit(args.root,args.dry_run)
    else:
        config=json.loads(args.config.read_text());verify_frozen(config)
        if args.phase=='validate':validate(config)
        elif args.phase=='quality':
            if args.mode is None:ap.error('--mode is required for quality')
            quality(config,args.mode)
        else:
            task=args.task if args.task is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
            replay_shard(config,task)


if __name__=='__main__':main()
