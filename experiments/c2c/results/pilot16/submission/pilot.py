"""C2C pre-projector INT8/INT4 pilot. Upstream models/projectors stay unchanged.

The sharer forward hook round-trips each source cache once, before Rosetta clones
it and calls the released projectors. No eviction, alignment or latent segments.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

import torch


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def relative_error(a, b):
    return float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-12))


class SourceRoundtrip:
    def __init__(self, model, compressor):
        self.model, self.compressor = model, compressor
        self.original_forwards = []
        self.source_layers = {}
        for target, pairs in model.projector_dict[0][1].items():
            for source, projector in pairs:
                if projector in self.source_layers:
                    raise ValueError('Pilot requires one target mapping per projector')
                self.source_layers[projector] = (source, target)
        for i, projector in enumerate(model.projector_list):
            original = projector.forward
            self.original_forwards.append(original)

            def forward(module, source_kv, target_kv, _i=i, _original=original):
                self.projector_calls += 1
                result = _original(source_kv, target_kv)
                if self.profile and self.mode != 'original':
                    source_layer, target_layer = self.source_layers[_i]
                    full_source = self.full_source[source_layer]
                    expected = _original(full_source, target_kv)
                    for j, name in enumerate(('key', 'value')):
                        self.projected_errors.append({
                            'projector': _i, 'source_layer': source_layer, 'target_layer': target_layer,
                            'tensor': name,
                            'source_relative_l2': relative_error(full_source[j], source_kv[j]),
                            'projected_relative_l2': relative_error(expected[j], result[j]),
                        })
                return result

            projector.forward = types.MethodType(forward, projector)
        self.handle = model.model_list[1].register_forward_hook(self.hook)
        self.reset('original')

    def reset(self, mode, profile=False):
        self.mode, self.profile = mode, profile
        self.calls, self.projector_calls = 0, 0
        self.metrics, self.projected_errors = [], []
        self.full_source = None

    def hook(self, module, inputs, output):
        self.calls += 1
        cache = output.past_key_values
        if self.mode == 'original':
            byte_count = sum(t.numel() * t.element_size() for pair in cache for t in pair[:2])
            self.metrics.append({'original_kv_bytes': byte_count, 'wire_bytes': byte_count,
                                 'encode_sec': 0., 'decode_sec': 0.})
        else:
            if self.profile:
                self.full_source = cache.to_legacy_cache()
            restored, metrics = self.compressor(cache, self.mode, [], profile=False)
            output.past_key_values = restored
            self.metrics.append(metrics)
        return output

    def check(self):
        if self.calls != 1 or self.projector_calls != len(self.model.projector_list):
            raise RuntimeError(f'Unexpected communication: sharer calls={self.calls}, projector calls={self.projector_calls}')

    def close(self):
        self.handle.remove()
        for projector, forward in zip(self.model.projector_list, self.original_forwards):
            projector.forward = forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--assets', type=Path, required=True)
    ap.add_argument('--codec-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--samples', type=int, default=16)
    ap.add_argument('--repeats', type=int, default=3)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    status = subprocess.check_output(['git', '-C', str(args.repo), 'status', '--porcelain'], text=True).strip()
    if status:
        raise RuntimeError('C2C upstream must be clean')
    sys.path[:0] = [str(args.repo), str(args.codec_dir)]
    from codec import compress_handoff
    from script.playground.inference_example import load_rosetta_model
    from rosetta.utils.evaluate import build_prompt, extract_answer_from_content
    import transformers

    assets = json.loads((args.assets / 'assets.json').read_text())
    samples = json.loads((args.assets / 'samples.json').read_text())[:args.samples]
    if len(samples) != args.samples:
        raise ValueError('Missing requested samples')
    config = {'rosetta_config': {'base_model': assets['models']['base']['path'],
                                'teacher_model': assets['models']['sharer']['path'],
                                'checkpoints_dir': assets['models']['fuser']['path']}}
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model, tokenizer = load_rosetta_model(config, {}, torch.device('cuda'))
    assert len(model.projector_list) == 28 and not model.include_response
    # The upstream example loads strict=False. Verify every released key explicitly.
    for i, projector in enumerate(model.projector_list):
        state = torch.load(Path(config['rosetta_config']['checkpoints_dir']) / f'projector_{i}.pt', map_location='cpu', weights_only=True)
        projector.load_state_dict(state, strict=True)
    model.eval()
    hook = None
    manifest = {'schema_version': 1, 'source_commit': source_commit, 'source_status': status,
                'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), args.codec_dir / 'codec.py')},
                'assets': assets, 'samples': len(samples), 'seed': 42,
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16',
                'generation': {'do_sample': False, 'max_new_tokens': 64, 'enable_thinking': False},
                'include_response': model.include_response, 'projector_count': len(model.projector_list),
                'codec': {'group': 32, 'scale_dtype': 'bfloat16', 'modes': ['original', 'int8', 'int4']},
                'replay': {'repeats': args.repeats, 'tokens': 'teacher-force original greedy answer; same work per sample/mode',
                           'mode_order': 'rotate by sample and repetition', 'timing': 'synchronized wall time, excludes tokenization/loading/profiling'},
                'limitations': ['one subject, small ordered pilot', 'same GPU round-trip; no network transfer',
                                'decoded BF16 before existing projector; no persistent GPU KV reduction',
                                'PyTorch prototype timings; not a fused quantized kernel']}
    atomic(args.output / 'manifest.json', manifest)
    atomic(args.output / 'samples.json', samples)

    def inputs_for(sample):
        choices = ''.join(f'{chr(65+i)}. {choice}\n' for i, choice in enumerate(sample['choices']))
        prompt = build_prompt('mmlu-redux', '', sample['question'], choices, False, True)
        chat = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(chat, return_tensors='pt').to('cuda')
        length = inputs.input_ids.shape[1]
        inputs['position_ids'] = inputs.attention_mask.long().cumsum(-1) - 1
        inputs['kv_cache_index'] = [torch.tensor([1, 0], device='cuda').repeat(length-1, 1)[None],
                                    torch.tensor([[[-1, 0]]], device='cuda')]
        return inputs

    @torch.inference_mode()
    def generate(inputs, mode, profile=False):
        hook.reset(mode, profile)
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
        hook.check()
        tokens = output[:, inputs.input_ids.shape[1]:]
        return tokens, duration

    @torch.inference_mode()
    def replay(inputs, tokens, mode):
        hook.reset(mode)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model.forward(**inputs, use_cache=True)
        past = output.past_key_values
        mask = inputs.attention_mask
        for t in range(max(0, tokens.shape[1]-1)):
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=-1)
            output = model.forward(input_ids=tokens[:, t:t+1], attention_mask=mask, position_ids=None,
                                   kv_cache_index=[torch.tensor([[[-1, 0]]], device='cuda')],
                                   past_key_values=past, use_cache=True)
            past = output.past_key_values
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
        hook.check()
        return {'seconds': duration, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'communication': hook.metrics}

    modes = ['original', 'int8', 'int4']
    warmup = inputs_for(samples[0])
    with torch.inference_mode():
        native_tokens = model.generate(**warmup, max_new_tokens=64, do_sample=False)[:, warmup.input_ids.shape[1]:].clone()
    hook = SourceRoundtrip(model, compress_handoff)
    for mode in modes:
        warmup_tokens, _ = generate(warmup, mode)
        if mode == 'original' and not torch.equal(native_tokens, warmup_tokens):
            raise RuntimeError('Observer changed native C2C baseline output')
    manifest['native_baseline_tokens_match'] = True
    atomic(args.output / 'manifest.json', manifest)
    rows, performance, profile_rows = [], [], []
    try:
        for i, sample in enumerate(samples):
            inputs = inputs_for(sample)
            reference = None
            for mode in modes:
                tokens, duration = generate(inputs, mode, profile=(i == 0))
                if mode == 'original':
                    reference = tokens.clone()
                text = tokenizer.decode(tokens[0], skip_special_tokens=True)
                pred = extract_answer_from_content(text)
                row = {'sample_index': i, 'dataset_index': sample['dataset_index'], 'mode': mode,
                       'gold': sample['gold'], 'prediction': pred, 'correct': pred == sample['gold'],
                       'answer': text, 'tokens': tokens[0].tolist(), 'input_tokens': inputs.input_ids.shape[1],
                       'output_tokens': tokens.shape[1], 'generation_seconds': duration, 'profiled': i == 0,
                       'communication': hook.metrics}
                rows.append(row)
                for metric in hook.projected_errors:
                    profile_rows.append({'sample_index': i, 'mode': mode, **metric})
            for repeat in range(args.repeats):
                offset = (i + repeat) % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    performance.append({'sample_index': i, 'mode': mode, 'repeat': repeat,
                                        'reference_output_tokens': reference.shape[1], **replay(inputs, reference, mode)})
            atomic(args.output / 'records.json', rows)
            atomic(args.output / 'replay.json', performance)
            atomic(args.output / 'projector_profile.json', profile_rows)
            print(json.dumps({'completed': i+1, 'total': len(samples), 'correct': dict(Counter(r['mode'] for r in rows if r['correct']))}), flush=True)
        end_status = subprocess.check_output(['git', '-C', str(args.repo), 'status', '--porcelain'], text=True).strip()
        if end_status != status:
            raise RuntimeError('Upstream source changed during pilot')
        (args.output / 'DONE').write_text('complete\n')
    finally:
        hook.close()


if __name__ == '__main__':
    main()
