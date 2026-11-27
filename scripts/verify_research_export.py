"""Verify exported artifact hashes, unchanged core, and matched prediction counts."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    core = json.loads((ROOT/'experiments/BASELINE_SOURCE.json').read_text())
    for item in core['files']:
        assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest() == item['sha256'], item['path']
    checksum_file = ROOT/'experiments/ARTIFACTS_SHA256.json'
    if checksum_file.exists():
        for name, digest in json.loads(checksum_file.read_text()).items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    checked = {}
    for run, n, totals in (
        ('baseline128', 128, [113,118,116]),
        ('baseline256', 256, [230,236,225]),
        ('arc_challenge_full', 1172, [1072,1107,1036]),
    ):
        ids = None
        for mode, correct in zip(('baseline','text_mas','latent_mas'), totals):
            path = ROOT/f'experiments/results/{run}/results/{mode}/predictions.jsonl.gz'
            with gzip.open(path, 'rt') as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            assert len(rows) == n and sum(r['correct'] for r in rows) == correct, str(path)
            current = [(r['sample_index'],r['question'],r['gold']) for r in rows]
            assert len({r[0] for r in current}) == n
            assert ids is None or current == ids, f'Unmatched questions: {run}/{mode}'
            ids = current
        checked[run] = {'samples_per_mode': n, 'correct': totals, 'questions_match': True}
    c2c = ROOT/'experiments/c2c/results/pilot16'
    records = json.loads((c2c/'records.json').read_text())
    replay = json.loads((c2c/'replay.json').read_text())
    manifest = json.loads((c2c/'manifest.json').read_text())
    assert (c2c/'DONE').is_file() and manifest['native_baseline_tokens_match']
    assert len(records) == 48 and len(replay) == 144
    for mode in ('original','int8','int4'):
        rows = [r for r in records if r['mode']==mode]
        assert len(rows)==16 and sum(r['correct'] for r in rows)==8
    for index in range(16):
        baseline = next(r for r in records if r['sample_index']==index and r['mode']=='original')
        for row in records:
            if row['sample_index']==index:
                assert row['prediction']==baseline['prediction']
        for mode in ('original','int8','int4'):
            group = [r for r in replay if r['sample_index']==index and r['mode']==mode]
            assert len(group)==3 and {r['repeat'] for r in group}=={0,1,2}
            assert all(r['reference_output_tokens']==baseline['output_tokens'] for r in group)
    checked['c2c'] = {'samples_per_mode': 16, 'correct': [8,8,8], 'native_baseline_tokens_match': True, 'fixed_work_replays': 144}
    print(json.dumps({'core_unchanged':True,'verified':checked}, indent=2))


if __name__ == '__main__':
    main()
