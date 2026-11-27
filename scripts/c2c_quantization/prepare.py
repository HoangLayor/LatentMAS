"""Download pinned official C2C assets; prepare a small MMLU-Redux pilot."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from datasets import load_dataset

MODELS = {
    'base': ('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca'),
    'sharer': ('Qwen/Qwen2.5-0.5B-Instruct', '7ae557604adf67be50417f59c2c2f167def9a775'),
    'fuser': ('nics-efc/C2C_Fuser', 'f01fc3258b305e280e04c7238f4f2cf31b7dc70d'),
}


def gold(example):
    # Same label corrections and exclusions as C2C unified_evaluator.py.
    kind = example.get('error_type', '')
    if kind in ('no_correct_answer', 'expert'):
        return None
    answer = example['answer']
    if kind == 'wrong_groundtruth' and example.get('correct_answer') is not None:
        answer = example['correct_answer']
    answer = str(answer)
    return chr(65 + int(answer)) if answer in ('0', '1', '2', '3') else answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--samples', type=int, default=16)
    ap.add_argument('--subject', default='nutrition')
    ap.add_argument('--dataset-revision', default='372ea425445d51e1ba1188c56e5e893f8138621f')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {'models': {}, 'subject': args.subject, 'samples_requested': args.samples}
    for name, (repo, revision) in MODELS.items():
        patterns = ['qwen3_0.6b+qwen2.5_0.5b_Fuser/final/*'] if name == 'fuser' else ['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', 'merges.txt']
        path = snapshot_download(repo, revision=revision, cache_dir=str(args.cache / 'hub'), allow_patterns=patterns)
        if name == 'fuser':
            path = str(Path(path) / 'qwen3_0.6b+qwen2.5_0.5b_Fuser/final')
        manifest['models'][name] = {'repo_id': repo, 'revision': revision, 'path': path}
        print(f'{name}: downloaded {repo}@{revision}', flush=True)
    dataset = 'edinburgh-dawg/mmlu-redux-2.0'
    revision = args.dataset_revision
    test = load_dataset(dataset, args.subject, revision=revision, split='test', cache_dir=str(args.cache / 'datasets'))
    samples = []
    for index, example in enumerate(test):
        label = gold(example)
        if label is None:
            continue
        if label not in 'ABCD' or len(label) != 1:
            raise ValueError(f'Invalid corrected label: {label}')
        samples.append({'dataset_index': index, 'question': example['question'], 'choices': example['choices'], 'gold': label, 'error_type': example.get('error_type')})
        if len(samples) == args.samples:
            break
    if len(samples) != args.samples:
        raise ValueError('Insufficient valid examples')
    payload = (json.dumps(samples, ensure_ascii=False, indent=2) + '\n').encode()
    (args.output / 'samples.json').write_bytes(payload)
    manifest['dataset'] = {'repo_id': dataset, 'revision': revision, 'split': 'test', 'subject': args.subject,
                           'selection': 'first N valid rows after upstream label exclusions/corrections',
                           'samples_sha256': hashlib.sha256(payload).hexdigest()}
    # Weights are external; config and SHA256 make their provenance reviewable.
    fuser = Path(manifest['models']['fuser']['path'])
    manifest['fuser_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(fuser.iterdir()) if p.is_file()}
    (args.output / 'assets.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
