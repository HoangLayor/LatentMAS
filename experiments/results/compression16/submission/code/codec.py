"""Reference handoff codecs. Payload is genuinely integer packed, then decoded.

The compressed representation is a Python collection of tensors on the same GPU.
No network traffic or fused attention kernel is simulated or measured.
"""
import json
import time
import torch
from transformers.cache_utils import DynamicCache


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def nbytes(t):
    return t.numel() * t.element_size()


def pack(x, bits, group=32):
    if bits not in (4, 8):
        raise ValueError(f'Unsupported quantization bits: {bits}')
    if x.shape[-1] % group:
        raise ValueError(f'head dimension {x.shape[-1]} not divisible by {group}')
    g = x.float().reshape(*x.shape[:-1], -1, group)
    qmax = 127 if bits == 8 else 7
    scale = (g.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12).to(torch.bfloat16)
    q = torch.round(g / scale.float()).clamp(-qmax, qmax).to(torch.int8)
    if bits == 8:
        data = q.contiguous()
    else:
        u = (q.to(torch.int16) + 8).to(torch.uint8)
        data = (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()
    return {'data': data, 'scale': scale.contiguous(), 'shape': list(x.shape), 'bits': bits}


def unpack(obj, dtype):
    q = obj['data']
    if obj['bits'] == 4:
        a = (q & 15).to(torch.int16) - 8
        b = (q >> 4).to(torch.int16) - 8
        q = torch.stack((a, b), dim=-1).reshape(*q.shape[:-1], -1)
    return (q.float() * obj['scale'].float()).reshape(obj['shape']).to(dtype)


def stats(x):
    a = x.float().abs()
    rms = (a.square().mean()).sqrt()
    return {'count': a.numel(), 'mean_abs': float(a.mean()), 'rms': float(rms),
            'max_abs': float(a.max()), 'fraction_above_6rms': float((a > 6*rms).float().mean())}


def compress_handoff(cache, mode, latent_positions, profile=False):
    if mode not in ('int8', 'int4', 'latent_int4'):
        raise ValueError(mode)
    pairs = cache.to_legacy_cache() if hasattr(cache, 'to_legacy_cache') else tuple(cache)
    length = pairs[0][0].shape[-2]
    if len(set(latent_positions)) != len(latent_positions) or any(i < 0 or i >= length for i in latent_positions):
        raise ValueError('Invalid latent index list')
    device = pairs[0][0].device
    sync(); start = time.perf_counter()
    latent_index = torch.tensor(latent_positions, dtype=torch.long, device=device)
    mask = torch.ones(length, dtype=torch.bool, device=device)
    mask[latent_index] = False
    prompt_index = mask.nonzero().reshape(-1)
    # Wire representation includes position indices once, as int32, for mixed mode.
    wire_indices = latent_index.to(torch.int32) if mode == 'latent_int4' else None
    payload = []
    layer_profiles = []
    original_bytes = sum(nbytes(t) for pair in pairs for t in pair[:2])
    for layer, pair in enumerate(pairs):
        encoded_pair = []
        for name, x in zip(('key', 'value'), pair[:2]):
            if mode == 'latent_int4':
                lossy = x.index_select(-2, prompt_index)
                preserved = x.index_select(-2, latent_index).contiguous()
            else:
                lossy, preserved = x, None
            obj = pack(lossy, 8 if mode == 'int8' else 4)
            obj['preserved'] = preserved
            obj['name'] = name
            encoded_pair.append(obj)
        payload.append(encoded_pair)
    tensor_bytes = sum(nbytes(o['data'])+nbytes(o['scale'])+(nbytes(o['preserved']) if o['preserved'] is not None else 0) for pair in payload for o in pair)
    index_bytes = nbytes(wire_indices) if wire_indices is not None else 0
    # Explicit serialized header, in addition to the actual packed tensor bytes.
    header = json.dumps({'version': 1, 'mode': mode, 'group': 32, 'sequence_length': int(length), 'cache_type': 'dynamic' if hasattr(cache, 'to_legacy_cache') else 'legacy',
                         'tensors': [{'shape': o['shape'], 'name': o['name'], 'bits': o['bits'],
                                      'scale_dtype': 'bfloat16', 'dtype': str(pairs[i//2][i%2].dtype).split('.')[-1], 'original_shape': list(pairs[i//2][i%2].shape)} for i,o in enumerate(o for pair in payload for o in pair)],
                         'latent_index_dtype': 'int32' if wire_indices is not None else None}, separators=(',', ':')).encode()
    wire_bytes = tensor_bytes + index_bytes + len(header)
    sync(); encode_sec = time.perf_counter()-start
    sync(); start = time.perf_counter()
    received_header = json.loads(header.decode())
    if received_header['version'] != 1 or received_header['mode'] != mode:
        raise ValueError('Invalid wire header')
    received_length = received_header['sequence_length']
    if received_length <= 0:
        raise ValueError('Invalid received sequence length')
    if wire_indices is not None:
        # Receiver reconstructs selection from transmitted int32 indices.
        receive_latent = wire_indices.to(torch.long)
        receive_mask = torch.ones(received_length, dtype=torch.bool, device=device)
        receive_mask[receive_latent] = False
        receive_prompt = receive_mask.nonzero().reshape(-1)
    else:
        receive_latent = receive_prompt = None
    decoded = []
    for layer, pair in enumerate(payload):
        restored_pair = []
        for j, obj in enumerate(pair):
            metadata = received_header['tensors'][2*layer+j]
            if metadata['name'] != obj['name'] or metadata['bits'] != obj['bits']:
                raise ValueError('Corrupt tensor metadata')
            wire_obj = {**obj, 'shape': metadata['shape'], 'bits': metadata['bits']}
            target_dtype = getattr(torch, metadata['dtype'])
            y = unpack(wire_obj, target_dtype)
            if mode == 'latent_int4':
                restored_shape = list(metadata['shape']); restored_shape[-2] = received_length
                full = torch.empty(restored_shape, dtype=target_dtype, device=device)
                full.index_copy_(-2, receive_prompt, y)
                full.index_copy_(-2, receive_latent, obj['preserved'])
                y = full
            if list(y.shape) != metadata['original_shape']:
                raise ValueError('Decoded tensor shape differs from original KV')
            restored_pair.append(y)
        decoded.append(tuple(restored_pair))
    if received_header['cache_type'] not in ('dynamic', 'legacy'):
        raise ValueError('Invalid cache type')
    result = DynamicCache.from_legacy_cache(tuple(decoded)) if received_header['cache_type'] == 'dynamic' else tuple(decoded)
    sync(); decode_sec = time.perf_counter()-start
    if profile:
        for layer, pair in enumerate(pairs):
            for j, name in enumerate(('key', 'value')):
                x, y = pair[j], decoded[layer][j]
                for segment, idx in (('prompt', prompt_index), ('latent', latent_index)):
                    if idx.numel() == 0: continue
                    source = x.index_select(-2, idx).float()
                    target = y.index_select(-2, idx).float()
                    diff = (target-source).flatten()
                    norm = source.norm().clamp_min(1e-12)
                    row = {'layer': layer, 'tensor': name, 'segment': segment,
                           'relative_l2_error': float(diff.norm()/norm),
                           'cosine': float(torch.nn.functional.cosine_similarity(source.flatten(), target.flatten(), dim=0)),
                           **stats(source)}
                    layer_profiles.append(row)
    return result, {'before_length': length, 'received_length': length, 'prompt_positions': int(prompt_index.numel()),
                    'latent_positions': int(latent_index.numel()), 'original_kv_bytes': original_bytes,
                    'packed_tensor_bytes': tensor_bytes, 'index_bytes': index_bytes, 'header_bytes': len(header),
                    'wire_bytes': wire_bytes, 'wire_ratio': wire_bytes/original_bytes,
                    'encode_sec': encode_sec, 'decode_sec': decode_sec,
                    'profile': layer_profiles}
