"""CPU-only launcher/observer checks. Does not call sbatch or load a real model."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]


def shell_plan(number, arguments=(), variables=None):
    env = dict(os.environ)
    for key in ['CONFIG_FILE', 'RUN_DIR', 'RUN_TAG', 'MAX_SAMPLES', 'LATENT_SPACE_REALIGN', 'SOURCE_DIR',
                'DRY_RUN', 'USE_VLLM', 'RUN_MODE', 'EXPECTED_COMMIT']:
        env.pop(key, None)
    env.update(variables or {})
    result = subprocess.run(['bash', str(HERE / f'train_{number}.sh'), '--dry-run', *arguments],
                            env=env, capture_output=True, text=True, cwd=str(SOURCE))
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.JSONDecoder().raw_decode(result.stdout.lstrip())[0]


class LauncherChecks(unittest.TestCase):
    def test_three_defaults_share_run_and_keep_method_flags(self):
        plans = [shell_plan(number) for number in [1, 2, 3]]
        self.assertEqual([p['method'] for p in plans], ['baseline', 'text_mas', 'latent_mas'])
        self.assertEqual(len({p['run_dir'] for p in plans}), 1)
        self.assertEqual([p['arguments']['latent_space_realign'] for p in plans], [False, False, True])
        self.assertTrue(all(p['arguments']['max_samples'] == 256 for p in plans))

    def test_env_and_cli_override(self):
        plan = shell_plan(3, ['--max_samples', '64', '--seed', '11'],
                          {'MAX_SAMPLES': '128', 'SEED': '7', 'LATENT_SPACE_REALIGN': '0'})
        self.assertEqual(plan['arguments']['max_samples'], 64)
        self.assertEqual(plan['arguments']['seed'], 11)
        self.assertFalse(plan['arguments']['latent_space_realign'])

    def test_quoted_configuration_and_explicit_dry_run_priority(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / 'config with spaces.env'
            config.write_text('MAX_SAMPLES=7\nDRY_RUN=0\nRUN_TAG="test tag"\n')
            plan = shell_plan(2, ['--max_samples', '9'], {'CONFIG_FILE': str(config)})
            self.assertEqual(plan['arguments']['max_samples'], 9)
            self.assertIn('test-tag', plan['run_dir'])
            self.assertFalse(Path(plan['run_dir']).exists())

    def test_slurm_spooled_script_finds_shared_launcher(self):
        with tempfile.TemporaryDirectory() as temp:
            spool = Path(temp) / 'slurm_script'
            spool.write_bytes((HERE / 'train_2.sh').read_bytes())
            env = dict(os.environ, SLURM_SUBMIT_DIR='/home/hoangu')
            env.pop('CONFIG_FILE', None)
            output = subprocess.check_output(['bash', str(spool), '--dry-run'], env=env, text=True, cwd=temp)
            plan = json.JSONDecoder().raw_decode(output)[0]
            self.assertEqual(plan['method'], 'text_mas')

    def test_original_model_choices_are_preserved(self):
        result = subprocess.run(['bash', str(HERE / 'train_1.sh'), '--dry-run', '--model_name', 'Qwen/Qwen3-8B'],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('invalid choice', result.stderr)

    def test_submit_helper_dry_run_never_calls_sbatch(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = Path(temp) / 'sbatch'
            fake.write_text('#!/bin/bash\necho UNEXPECTED_SUBMISSION >&2\nexit 91\n')
            fake.chmod(0o755)
            env = dict(os.environ, PATH=temp + os.pathsep + os.environ['PATH'], DRY_RUN='true')
            env.pop('CONFIG_FILE', None)
            result = subprocess.run(['bash', str(HERE / 'submit_all.sh')], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn('UNEXPECTED_SUBMISSION', result.stderr)
            self.assertEqual(result.stdout.count('Upstream command:'), 3)


FAKE_RUNTIME = r'''
import json
from types import SimpleNamespace

class Tensor:
    def __init__(self, rows): self.rows=rows; self.shape=(len(rows), len(rows[0]))
    def __getitem__(self, key):
        row_selector, column_selector=key
        return Tensor([row[column_selector] for row in self.rows[row_selector]])
    def tolist(self): return self.rows

class Model:
    generation_config=SimpleNamespace(eos_token_id=[99])
    config=SimpleNamespace(_commit_hash='fixture-model')
    dtype='float32'
    def generate(self, input_ids, max_new_tokens, **kwargs):
        rows=[]
        for ids in input_ids.rows:
            new=[42,99,99] if ids[0]%2==0 else [42,43,99]
            rows.append(ids+new)
        self.last_result=SimpleNamespace(sequences=Tensor(rows), original_identity=True)
        return self.last_result

class ModelWrapper:
    def __init__(self): self.model=Model()

def process_batch(method,batch,processed,preds,progress,max_samples,args):
    for unused in range(4 if args.method=='text_mas' else 1):
        result=method.model.generate(input_ids=Tensor([[i,1] for i in batch]),max_new_tokens=args.max_new_tokens)
        assert result is method.model.last_result and result.original_identity
    for i in batch:
        preds.append({'question':f'Question {i}', 'gold':'a', 'solution':'a', 'prediction':'a',
                      'raw_prediction':r'\boxed{A}', 'correct':True, 'agents':[]})
    return processed+len(batch),preds
'''


class ObserverChecks(unittest.TestCase):
    def test_outputs_batch_tokens_manifest_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp) / 'upstream'
            fixture.mkdir()
            tree = ast.parse((SOURCE / 'run.py').read_text())
            declarations = []
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == 'parser'
                        and node.func.attr == 'add_argument'):
                    declarations.append(ast.unparse(node))
            parser_code = '\n'.join('    '+line for line in declarations)
            main_code = '\n'.join([
                'def main():', '    import argparse', '    parser=argparse.ArgumentParser()', parser_code,
                '    args=parser.parse_args()', '    model=ModelWrapper()', '    preds=[]',
                '    target=min(4,args.max_samples) if args.max_samples>=0 else 4',
                '    for start in range(0,target,args.generate_bs):',
                '        batch=list(range(start,min(start+args.generate_bs,target)))',
                '        process_batch(model,batch,start,preds,None,target,args)',
                '    print(json.dumps({"correct":sum(r["correct"] for r in preds),"samples":len(preds)}))',
            ])
            source_file = fixture / 'run.py'
            source_file.write_text(FAKE_RUNTIME + '\n' + main_code)
            (fixture / 'torch.py').write_text('class Cuda:\n    def is_available(self): return False\ncuda=Cuda()\n')
            before = hashlib.sha256(source_file.read_bytes()).hexdigest()
            output = Path(temp) / 'output'
            env = dict(os.environ, RUN_DIR=str(output))
            for method in ['baseline', 'text_mas', 'latent_mas']:
                cmd = [sys.executable, str(HERE / 'job_runner.py'), '--source-dir', str(fixture), '--allow-dirty-source', '--',
                       '--method', method, '--model_name', 'Qwen/Qwen3-4B', '--task', 'arc_challenge',
                       '--max_samples', '4', '--generate_bs', '2', '--max_new_tokens', '3', '--device', 'cpu']
                result = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), {'correct': 4, 'samples': 4})
                folder = output / 'results' / method
                rows = [json.loads(s) for s in (folder / 'predictions.jsonl').read_text().splitlines()]
                self.assertEqual([r['sample_index'] for r in rows], list(range(4)))
                self.assertTrue(all(r['raw_prediction'] == r'\boxed{A}' for r in rows))
                multiplier = 4 if method == 'text_mas' else 1
                self.assertEqual([r['output_tokens_including_eos'] for r in rows], [2*multiplier,3*multiplier,2*multiplier,3*multiplier])
                metric = json.loads((folder / 'metrics.json').read_text())
                self.assertEqual(metric['output_tokens_including_eos'], 10*multiplier)
                self.assertEqual(metric['token_cap_samples'], 2)
                snapshot = (folder / 'predictions.jsonl').read_bytes()
                repeat = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(repeat.returncode, 0)
                self.assertEqual(snapshot, (folder / 'predictions.jsonl').read_bytes())
            self.assertTrue((output / 'DONE').is_file())
            self.assertEqual(len(json.loads((output / 'samples.json').read_text())), 4)
            self.assertEqual(hashlib.sha256(source_file.read_bytes()).hexdigest(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
