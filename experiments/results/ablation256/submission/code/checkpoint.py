"""Import an audited prefix without regenerating predictions or RNG states."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_checkpoint(root, source, config):
    root, source = Path(root), Path(source).resolve()
    previous = json.loads((source/'config.json').read_text())
    for key in ('source_commit', 'source_file_sha256', 'model_revision', 'upstream_arguments',
                'sampling_protocol', 'replay_samples', 'replay_repeats', 'replay_max_decode_steps'):
        if previous[key] != config[key]:
            raise ValueError('Incompatible resume configuration: '+key)
    measured_engine = previous.get('measurement_code_sha256', previous['code_sha256'])['engine.py']
    if measured_engine != config['code_sha256']['engine.py']:
        raise ValueError('Resume would mix different inference engines.')
    expected = json.loads((root/'submission/expected_samples.json').read_text())
    if expected != json.loads((source/'submission/expected_samples.json').read_text()):
        raise ValueError('Resume dataset manifest differs.')
    validation = json.loads((source/'validation/validation.json').read_text())
    if (not (source/'validation/DONE').exists()
            or not all(validation['native_fields_equal'].values())
            or not all(v['passed'] for v in validation['numeric_replay_fp32'].values())
            or not all(v['top1_agreement'] >= config['validation_top1_agreement_min']
                       for v in validation['numeric_replay_bf16'].values())):
        raise ValueError('Cannot reuse failed or incomplete validation.')
    replay_file = source/'replay/measurements.jsonl'
    replay = [json.loads(line) for line in replay_file.read_text().splitlines() if line.strip()]
    required = {(mode, index, repeat) for mode in config['replay_modes']
                for index in range(config['replay_samples']) for repeat in range(config['replay_repeats'])}
    if (not (source/'replay/DONE').exists() or len(replay) != len(required)
            or {(r['mode'], r['sample_index'], r['repeat']) for r in replay} != required):
        raise ValueError('Cannot reuse incomplete or duplicate replay.')
    selections, provenance = {}, []
    for mode in config['quality_modes']:
        path = source/'quality'/mode/'predictions.jsonl'
        data = path.read_bytes()
        lines = [line for line in data.splitlines(keepends=True) if line.strip()]
        rows = [json.loads(line) for line in lines]
        if [r['sample_index'] for r in rows] != list(range(len(rows))):
            raise ValueError('Non-contiguous source checkpoint: '+mode)
        count = min(len(rows), config['expected_samples'])
        for index, row in enumerate(rows[:count]):
            manifest = expected[index]
            if (row['question_sha256'] != hashlib.sha256(row['question'].encode()).hexdigest()
                    or row['question_sha256'] != manifest['question_sha256'] or row['gold'] != manifest['gold']):
                raise ValueError('Source sample differs from manifest: '+mode)
        selections[mode] = (b''.join(lines[:count]), rows[:count])
        provenance.append({'mode': mode, 'source_file': str(path),
                           'source_sha256': hashlib.sha256(data).hexdigest(), 'source_rows': len(rows),
                           'selected_rows': count,
                           'selected_sha256': hashlib.sha256(selections[mode][0]).hexdigest()})
    original_count = len(selections['original'][1])
    for mode, (_, rows) in selections.items():
        if len(rows) > original_count:
            raise ValueError('Candidate checkpoint extends beyond reference RNG: '+mode)
    # Check every required artifact before writing any imported predictions.
    artifacts = [(source/'reference_rng'/f'{i:04d}.{phase}.pt', root/'reference_rng'/f'{i:04d}.{phase}.pt')
                 for i in range(original_count) for phase in ('before', 'after')]
    artifacts += [(source/'tapes'/f'{i:04d}.pt', root/'tapes'/f'{i:04d}.pt')
                  for i in range(config['replay_samples'])]
    if any(not old.is_file() for old, _ in artifacts):
        raise ValueError('Missing RNG checkpoint or replay tape.')
    for old, new in artifacts:
        new.parent.mkdir(exist_ok=True)
        shutil.copy2(old, new)
    artifact_hashes = [{'file': str(new.relative_to(root)), 'sha256': digest(new)} for _, new in artifacts]
    for name in ('validation', 'replay'):
        shutil.copytree(source/name, root/name)
    counts = {}
    for mode, (data, rows) in selections.items():
        out = root/'quality'/mode
        out.mkdir(parents=True)
        (out/'predictions.jsonl').write_bytes(data)
        shutil.copy2(source/'quality'/mode/'model.json', out/'model.json')
        counts[mode] = len(rows)
        record = {'samples': len(rows), 'expected_samples': config['expected_samples'],
                  'correct': sum(r['correct'] for r in rows), 'source_run_dir': str(source)}
        (out/'progress.json').write_text(json.dumps(record, indent=2)+'\n')
        marker = 'DONE' if len(rows) == config['expected_samples'] else 'PILOT_DONE'
        (out/marker).write_text(json.dumps(record, indent=2)+'\n')
    archive = root/'submission/imported_environment'
    archive.mkdir()
    for name in ('environment.txt', 'gpu.txt', 'config.json'):
        if (source/name).exists():
            shutil.copy2(source/name, archive/name)
    provenance_record = {'imported_at_utc': datetime.now(timezone.utc).isoformat(),
                         'source_run_dir': str(source), 'quality': provenance,
                         'replay_sha256': digest(replay_file), 'replay_records': len(replay),
                         'artifacts': artifact_hashes,
                         'measurement_engine_sha256': measured_engine,
                         'policy': 'Copy original-order prefix; no regeneration, answer-based selection, or source mutation.'}
    (root/'submission/resume_provenance.json').write_text(json.dumps(provenance_record, ensure_ascii=False, indent=2)+'\n')
    return counts
