#!/usr/bin/env python3
"""Derive expected C2C shapes from downloaded configs. No model inference."""
import argparse
import ast
import csv
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def parameter_shapes(args):
    """Match C2CProjector + RegularMLP/StandardFFNLayer at the pinned commit."""
    h = args['hidden_dim']
    m = args['intermediate_dim']
    out = args['target_dim'] * args['target_num_heads']
    inp = args['source_dim'] * args['source_num_heads'] + out
    shapes = {}
    for side in ('key', 'value'):
        shapes[f'{side}_in.weight'] = [h, inp]
        shapes[f'{side}_in.bias'] = [h]
        for name, depth, intermediate in (
            ('mlp1', 1, m), ('scalar_mlp2', 1, h),
            ('proj_mlp2', args['num_layers'] - 2, m),
        ):
            for block in range(depth):
                prefix = f'{side}_{name}.blocks.{block}'
                shapes[f'{prefix}.norm.weight'] = [h]
                shapes[f'{prefix}.w1.weight'] = [intermediate, h]
                shapes[f'{prefix}.w2.weight'] = [h, intermediate]
        shapes[f'{side}_scalar_head.weight'] = [args['target_num_heads'], h]
        shapes[f'{side}_scalar_head.bias'] = [args['target_num_heads']]
        shapes[f'{side}_proj_out.weight'] = [out, h]
        shapes[f'{side}_proj_out.bias'] = [out]
        shapes[f'{side}_gate_logit'] = []
    return shapes


def inspect_mapping_function(repo, target_layers, source_layers):
    """Execute only the pure mapping function extracted from source with AST."""
    path = repo / 'rosetta/train/model_utils.py'
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == 'last_aligned_sources')
    fn.returns = None
    for arg in fn.args.args:
        arg.annotation = None
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = {'Dict': dict, 'List': list}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['last_aligned_sources'](target_layers, source_layers, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/home/hoangu/C2C'))
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--prompt-tokens', type=int, default=128)
    parser.add_argument('--decode-steps', type=int, default=4)
    args = parser.parse_args()
    if args.batch < 1 or args.prompt_tokens < 2 or args.decode_steps < 0:
        parser.error('batch >= 1, prompt-tokens >= 2 and decode-steps >= 0 required')
    root = Path(__file__).resolve().parent
    cfg = root / 'configs'
    outdir = root / 'derived'
    outdir.mkdir(exist_ok=True)
    receiver = load(cfg / 'qwen3_0.6b_config.json')
    sharer = load(cfg / 'qwen2.5_0.5b_config.json')
    rdim = receiver['head_dim']
    sdim = sharer.get('head_dim', sharer['hidden_size'] // sharer['num_attention_heads'])
    rh, sh = receiver['num_key_value_heads'], sharer['num_key_value_heads']
    rl, sl = receiver['num_hidden_layers'], sharer['num_hidden_layers']
    mapping = load(cfg / 'fuser_projector_config.json')['0']['1']
    actual_mapping = {int(t): [pair[0] for pair in pairs] for t, pairs in mapping.items()}
    code_mapping = inspect_mapping_function(args.repo, rl, sl)
    assert code_mapping == actual_mapping, 'Code and checkpoint mappings differ'
    all_shapes = {}
    for i in range(rl):
        pcfg = load(cfg / f'fuser_projector_{i}.json')
        p = pcfg['init_args']
        assert pcfg['class'] == 'C2CProjector'
        assert (p['source_dim'], p['source_num_heads']) == (sdim, sh)
        assert (p['target_dim'], p['target_num_heads']) == (rdim, rh)
        all_shapes[i] = parameter_shapes(p)
    numel = {i: sum(math.prod(s) for s in shapes.values()) for i, shapes in all_shapes.items()}
    for t, pairs in mapping.items():
        for source_layer, projector_idx in pairs:
            assert 0 <= source_layer < sl and projector_idx in all_shapes
    with (outdir / 'parameter_shapes.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['projector', 'name', 'shape', 'numel', 'kind'])
        for i, shapes in all_shapes.items():
            for name, shape in shapes.items():
                writer.writerow([i, name, json.dumps(shape), math.prod(shape), 'parameter'])
            writer.writerow([i, 'gate_temperature', '[]', 1, 'buffer'])
    b, prompt, n = args.batch, args.prompt_tokens, args.prompt_tokens - 1
    p = load(cfg / 'fuser_projector_0.json')['init_args']
    byte_per_element = 2  # Configured BF16 cache storage; NOT a runtime observation.
    def cache_bytes(layers, heads, dim, tokens):
        return 2 * b * layers * heads * tokens * dim * byte_per_element
    audit = {
        'measurement_kind': 'static_derived', 'runtime_inference_executed': False,
        'scenario': {'batch': b, 'prompt_tokens': prompt, 'fusion_tokens': n},
        'receiver': {'layers': rl, 'query_heads': receiver['num_attention_heads'],
                     'kv_heads': rh, 'head_dim': rdim,
                     'per_layer_cache_shape_after_prompt': [b, rh, prompt, rdim],
                     'cache_bytes_after_prompt': cache_bytes(rl, rh, rdim, prompt)},
        'sharer': {'layers': sl, 'query_heads': sharer['num_attention_heads'],
                   'kv_heads': sh, 'head_dim': sdim,
                   'per_layer_cache_shape_after_prefix': [b, sh, n, sdim],
                   'cache_bytes_after_prefix': cache_bytes(sl, sh, sdim, n),
                   'cache_bytes_if_full_prompt': cache_bytes(sl, sh, sdim, prompt)},
        'mapping_matches_code': True, 'checkpoint_mapping': mapping,
        'fuser_parameters_per_projector': numel,
        'fuser_parameters_total': sum(numel.values()),
        'fuser_parameter_bytes_if_bf16': sum(numel.values()) * byte_per_element,
        'fuser_shape_derivation': {
            'source_key_or_value': [b, sh, n, sdim],
            'target_key_or_value': [b, rh, n, rdim],
            'source_flat': [b, n, sh * sdim], 'target_flat': [b, n, rh * rdim],
            'concat': [b, n, sh * sdim + rh * rdim],
            'hidden': [b, n, p['hidden_dim']],
            'projected_flat': [b, n, rh * rdim],
            'scalar_before_permute': [b, n, rh], 'scalar_after_permute': [b, rh, n, 1],
            'inference_gate': [1, 1, 1, 1], 'training_noise': [b, rh, n, 1],
            'fused_key_or_value': [b, rh, n, rdim],
        },
        'limitations': ['No tokenization or forward pass executed.',
                        'Parameter shapes derived from code and JSON, not loaded tensors.',
                        'Configured BF16 cache storage; intermediate dtypes must be traced.',
                        'Illustrative prompt length, not a measured prompt.',
                        'Only default include_response=False path represented.'],
    }
    (outdir / 'static_audit.json').write_text(json.dumps(audit, indent=2))
    events = []
    def emit(stage, **fields):
        events.append({'measurement_kind': 'static_expected', 'runtime_inference_executed': False,
                       'event_id': len(events), 'stage': stage, **fields})
    emit('inputs', input_ids_shape=[b, prompt], attention_mask_shape=[b, prompt],
         kv_cache_index_shapes=[[b, n, 2], [b, 1, 2]], include_response=False)
    emit('receiver.prefix', layers=rl, key_shape=[b, rh, n, rdim], value_shape=[b, rh, n, rdim])
    emit('sharer.prefix', layers=sl, key_shape=[b, sh, n, sdim], value_shape=[b, sh, n, sdim])
    for t, pairs in sorted(mapping.items(), key=lambda item: int(item[0])):
        source_layer, projector_idx = pairs[0]
        emit('fuser.layer', target_layer=int(t), source_layer=source_layer,
             projector=projector_idx, **audit['fuser_shape_derivation'])
    emit('receiver.last_prompt_token', input_shape=[b, 1],
         key_shape=[b, rh, prompt, rdim], logits_shape=[b, 1, receiver['vocab_size']])
    for step in range(1, args.decode_steps + 1):
        emit('receiver.decode_consumed_token', step=step, input_shape=[b, 1],
             key_shape=[b, rh, prompt + step, rdim],
             value_shape=[b, rh, prompt + step, rdim],
             logits_shape=[b, 1, receiver['vocab_size']], sharer_called=False)
    (outdir / 'expected_trace.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    print(json.dumps({'runtime_inference_executed': False, 'mapping_matches_code': True,
                      'receiver_cache_shape': [b, rh, prompt, rdim],
                      'sharer_cache_shape': [b, sh, n, sdim],
                      'fuser_parameter_count': sum(numel.values()),
                      'generated_files': [str(outdir / x) for x in
                          ['static_audit.json', 'parameter_shapes.csv', 'expected_trace.jsonl']]}, indent=2))


if __name__ == '__main__':
    main()
