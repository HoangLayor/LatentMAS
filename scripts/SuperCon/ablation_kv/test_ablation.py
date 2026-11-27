"""Causal-model tests: catch lost history, inadvertent caching, and false reports."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
from typing import List, Optional, Tuple
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine import Engine, cache_length, replay
from summarize import paired_quality, summarize, full_benchmark
from experiment import stage_plan, stage_complete
from checkpoint import import_checkpoint


SOURCE = Path('/home/hoangu/latentmas-repro-4868195/upstream')


class Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, **kwargs):
        roles = {'planner': [1, 2, 3], 'critic': [4, 5], 'refiner': [6, 7, 8], 'judger': [9, 10]}
        ids = torch.tensor([roles[texts[0]]])
        return {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}

    def convert_ids_to_tokens(self, ids):
        return [str(x) for x in ids]

    def decode(self, ids, **kwargs):
        return '\\boxed{A}'


def wrapper():
    torch.manual_seed(1)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=2, num_attention_heads=4,
                                       num_key_value_heads=2, head_dim=8,
                                       eos_token_id=31, pad_token_id=0, attention_dropout=0)).eval()
    w = SimpleNamespace(model=model, device=torch.device('cpu'), tokenizer=Tokenizer())
    w._apply_latent_realignment = lambda hidden, source: hidden
    w.prepare_chat_batch = lambda messages, **kw: ([messages[0]], None, None, None)
    # Execute the actual upstream method definitions without importing vLLM.
    tree = ast.parse((SOURCE/'models.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelWrapper')
    namespace = {'torch': torch, 'Optional': Optional, 'Tuple': Tuple, 'List': List, '_past_length': cache_length}
    for name in ('generate_latent_batch', 'generate_text_batch'):
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE/'models.py'), 'exec'), namespace)
        setattr(w, name, MethodType(namespace[name], w))
    return w


def engine(w):
    args = SimpleNamespace(think=False, latent_steps=2, max_new_tokens=3, temperature=.6, top_p=.95)
    agents = [SimpleNamespace(role=r, name=r.capitalize()) for r in ('planner', 'critic', 'refiner', 'judger')]
    return Engine(w, args, agents, lambda role, **kwargs: role,
                  lambda text: 'A', lambda text: text.lower())


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_tape(self):
        w = wrapper()
        e = engine(w)
        torch.manual_seed(42)
        row, tape = e.run_sample({'question': 'fixture', 'gold': 'a'}, 'original', save_tape=True)
        e.close()
        return w, tape

    def test_recompute_and_rebuild_preserve_logits_without_reusing_kv(self):
        w, tape = self.make_tape()
        a, original = replay(w, tape, 'original', max_decode_steps=3, capture_logits=True)
        b, rebuilt = replay(w, tape, 'rebuild_handoff', max_decode_steps=3, capture_logits=True)
        c, recomputed = replay(w, tape, 'full_recompute', max_decode_steps=3, capture_logits=True)
        self.assertEqual(c['peak_kv_bytes'], 0)
        self.assertGreater(a['peak_kv_bytes'], 0)
        self.assertEqual(b['forward_stats']['handoff_rebuild']['calls'], 3)
        self.assertGreater(sum(x['input_positions'] for x in c['forward_stats'].values()),
                           sum(x['input_positions'] for x in a['forward_stats'].values()))
        for key, logits in original.items():
            torch.testing.assert_close(logits, rebuilt[key], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(logits, recomputed[key], atol=1e-5, rtol=1e-5)

    def test_latent_embeddings_actually_contribute_to_replay(self):
        w, tape = self.make_tape()
        _, expected = replay(w, tape, 'original', max_decode_steps=3, capture_logits=True)
        corrupted = copy.deepcopy(tape)
        for event in corrupted['events']:
            if event['kind'] == 'latent':
                event['embeds'].zero_()
        _, changed = replay(w, corrupted, 'full_recompute', max_decode_steps=3, capture_logits=True)
        last = list(expected)[-1]
        self.assertGreater(float((expected[last]-changed[last]).abs().max()), 1e-4)

    def test_fp32_control_promotes_saved_bf16_latents(self):
        w, tape = self.make_tape()
        for event in tape['events']:
            if event['kind'] == 'latent':
                event['embeds'] = event['embeds'].bfloat16()
        _, expected = replay(w, tape, 'original', max_decode_steps=3, capture_logits=True)
        _, actual = replay(w, tape, 'full_recompute', max_decode_steps=3, capture_logits=True)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], atol=1e-5, rtol=1e-5)

    def test_no_communication_clears_all_three_handoffs(self):
        w = wrapper()
        e = engine(w)
        row, _ = e.run_sample({'question': 'fixture', 'gold': 'a'}, 'no_communication')
        self.assertEqual(len(row['handoffs']), 3)
        self.assertEqual([h['received_length'] for h in row['handoffs']], [0, 0, 0])
        self.assertEqual(len(row['agents']), 4)
        self.assertEqual([a['latent_steps'] for a in row['agents'][:3]], [2, 2, 2])
        e.close()

    def test_rebuild_quality_keeps_prefix_length(self):
        w = wrapper()
        e = engine(w)
        row, _ = e.run_sample({'question': 'fixture', 'gold': 'a'}, 'rebuild_handoff')
        for handoff in row['handoffs']:
            self.assertEqual(handoff['before_length'], handoff['received_length'])
            self.assertGreater(handoff['received_length'], 0)
        self.assertEqual(row['forward_stats']['handoff_rebuild']['calls'], 3)
        e.close()

    def test_paired_statistics_and_alignment(self):
        def row(i, correct):
            return {'question_sha256': str(i), 'gold': 'a', 'correct': correct,
                    'raw_prediction': str(correct), 'inference_wall_sec': 1}
        a = [row(0, True), row(1, True), row(2, False), row(3, False)]
        b = [row(0, True), row(1, False), row(2, True), row(3, True)]
        stats = paired_quality(a, b)
        self.assertEqual((stats['gained_correct'], stats['lost_correct']), (2, 1))
        self.assertEqual(stats['accuracy_difference_percentage_points'], 25)
        self.assertEqual(stats['mcnemar_exact_two_sided_p'], 1)
        b[0]['question_sha256'] = 'wrong_question'
        with self.assertRaises(ValueError):
            paired_quality(a, b)

    def test_reports_do_not_mark_empty_or_partial_as_complete(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config.json').write_text(json.dumps({'expected_samples': 1172, 'replay_samples': 16,
                'replay_repeats': 3, 'reference_full_benchmark': str(root/'old')}))
            (root/'DONE').write_text('{}')
            report = summarize(root)
            self.assertFalse(report['all_complete'])
            self.assertIsNone(report['quality'][0]['accuracy'])
            old = full_benchmark(root/'old')
            self.assertFalse(old['all_complete'])
            self.assertTrue((root/'report'/'REPORT_VI.html').exists())

    def test_small_scope_never_schedules_full_extension(self):
        stages = stage_plan({'expected_samples': 128, 'pilot_samples': 128})
        self.assertFalse(any(name.startswith('full_') for name, _ in stages))
        quality = [args for name, args in stages if name.startswith('pilot_')]
        self.assertEqual(len(quality), 3)
        self.assertTrue(all(args[-1] == '128' for args in quality))
        full = stage_plan({'expected_samples': 1172, 'pilot_samples': 128})
        self.assertEqual(sum(name.startswith('full_') for name, _ in full), 3)

    def test_small_complete_report_uses_subset_denominator(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'expected_samples': 2, 'dataset_samples': 1172, 'pilot_samples': 2,
                      'replay_samples': 1, 'replay_repeats': 1, 'reference_full_benchmark': str(root/'old')}
            (root/'config.json').write_text(json.dumps(config))
            for mode in ('original', 'rebuild_handoff', 'no_communication'):
                out = root/'quality'/mode
                out.mkdir(parents=True)
                rows = [{'sample_index': i, 'question_sha256': str(i), 'question': 'q'+str(i), 'gold': 'a',
                         'correct': True, 'prediction': 'a', 'raw_prediction': 'answer', 'inference_wall_sec': 1}
                        for i in range(2)]
                (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (root/'replay').mkdir()
            measurements = [{'mode': mode, 'sample_index': 0, 'repeat': 0, 'question_sha256': '0',
                             'decode_tokens': 1, 'latent_steps': 120, 'history_positions': 100,
                             'inference_wall_sec': 1, 'phase_sec': {}, 'forward_stats': {},
                             'peak_cuda_allocated_bytes': 0, 'peak_kv_bytes': 0}
                            for mode in ('original', 'rebuild_handoff', 'full_recompute')]
            (root/'replay/measurements.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in measurements))
            (root/'DONE').write_text('{}')
            result = summarize(root)
            self.assertTrue(result['all_complete'])
            self.assertEqual(result['expected_samples_per_quality_mode'], 2)
            self.assertTrue(all(r['accuracy'] == 1 for r in result['quality']))

    def test_resume_skips_larger_reference_without_restarting_pilot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root/'quality/original'
            out.mkdir(parents=True)
            (out/'predictions.jsonl').write_text(''.join(json.dumps({'sample_index': i})+'\n' for i in range(256)))
            config = {'expected_samples': 256}
            args = ['--phase','quality','--mode','original','--limit','128']
            self.assertTrue(stage_complete(root, 'pilot_original', args, config))
            self.assertTrue(stage_complete(root, 'full_original', args[:-1]+['256'], config))
            self.assertFalse(stage_complete(root, 'full_rebuild_handoff',
                                           ['--mode','rebuild_handoff','--limit','256'], config))
            with self.assertRaises(RuntimeError):
                stage_complete(root, 'pilot_original', args, {'expected_samples': 128})

    def resume_fixture(self, directory):
        source, root = Path(directory)/'source', Path(directory)/'new'
        for base in (source, root):
            (base/'submission').mkdir(parents=True)
        config = {'source_commit':'commit', 'source_file_sha256':{'run.py':'hash'},
                  'model_revision':'model', 'upstream_arguments':{'seed':42},
                  'sampling_protocol':'rng', 'replay_samples':1, 'replay_repeats':1,
                  'replay_max_decode_steps':2, 'validation_top1_agreement_min':.85,
                  'expected_samples':2, 'quality_modes':['original','rebuild_handoff','no_communication'],
                  'replay_modes':['original','rebuild_handoff','full_recompute'],
                  'code_sha256':{'engine.py':'same_engine'}}
        (source/'config.json').write_text(json.dumps(config))
        manifest = [{'question_sha256':hashlib.sha256(('q'+str(i)).encode()).hexdigest(), 'gold':'a'} for i in range(3)]
        for base in (source, root):
            (base/'submission/expected_samples.json').write_text(json.dumps(manifest))
        validation = source/'validation'
        validation.mkdir()
        (validation/'DONE').write_text('{}')
        (validation/'validation.json').write_text(json.dumps({'native_fields_equal':{'answer':True},
            'numeric_replay_fp32':{'B':{'passed':True},'C':{'passed':True}},
            'numeric_replay_bf16':{'B':{'top1_agreement':1},'C':{'top1_agreement':1}}}))
        (source/'replay').mkdir()
        (source/'replay/DONE').write_text('{}')
        (source/'replay/measurements.jsonl').write_text(''.join(json.dumps({'mode':mode,'sample_index':0,'repeat':0})+'\n' for mode in config['replay_modes']))
        for mode in config['quality_modes']:
            out = source/'quality'/mode
            out.mkdir(parents=True)
            count = 3 if mode == 'original' else 1
            rows = [dict(manifest[i], sample_index=i, question='q'+str(i), correct=True) for i in range(count)]
            (out/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            (out/'model.json').write_text('{}')
        (source/'reference_rng').mkdir()
        for i in range(2):
            for phase in ('before','after'):
                (source/'reference_rng'/f'{i:04d}.{phase}.pt').write_bytes(f'{i}-{phase}'.encode())
        (source/'tapes').mkdir()
        (source/'tapes/0000.pt').write_bytes(b'tape')
        return source, root, config

    def test_resume_import_preserves_prefix_rng_and_source(self):
        with TemporaryDirectory() as directory:
            source, root, config = self.resume_fixture(directory)
            raw = (source/'quality/original/predictions.jsonl').read_bytes()
            counts = import_checkpoint(root, source, config)
            self.assertEqual(counts, {'original':2,'rebuild_handoff':1,'no_communication':1})
            self.assertEqual((root/'quality/original/predictions.jsonl').read_bytes(), b''.join(raw.splitlines(keepends=True)[:2]))
            self.assertEqual((source/'quality/original/predictions.jsonl').read_bytes(), raw)
            self.assertEqual((root/'reference_rng/0001.after.pt').read_bytes(), b'1-after')
            self.assertTrue((root/'quality/original/DONE').exists())
            self.assertFalse((root/'quality/rebuild_handoff/DONE').exists())
            self.assertTrue((root/'submission/resume_provenance.json').exists())

    def test_resume_rejects_missing_rng_or_changed_engine_before_import(self):
        with TemporaryDirectory() as directory:
            source, root, config = self.resume_fixture(directory)
            config['code_sha256']['engine.py'] = 'changed_engine'
            with self.assertRaisesRegex(ValueError, 'different inference engines'):
                import_checkpoint(root, source, config)
            config['code_sha256']['engine.py'] = 'same_engine'
            (source/'reference_rng/0001.before.pt').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing RNG'):
                import_checkpoint(root, source, config)
            self.assertFalse((root/'quality').exists())


if __name__ == '__main__':
    unittest.main()
