#!/usr/bin/env python3
"""Measure packed KV payload movement, encoder and decoder on CUDA.

Two-GPU mode measures a same-node CUDA device-to-device copy. One-GPU staged
mode measures D2H + H2D on the *same GPU*, simulating host staging only. It is
not a measurement of inter-node network communication or model inference.
Payload tensors, position indices and the serialized header are all copied.
"""
import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch
from codec import pack, unpack


def sync(*devices):
    for device in set(devices):
        torch.cuda.synchronize(device)


def size(x):
    return x.numel() * x.element_size()


def encode(pairs, mode, positions):
    dev = pairs[0][0].device
    length = pairs[0][0].shape[-2]
    idx = torch.tensor(positions, device=dev, dtype=torch.int32)
    mask = torch.ones(length, device=dev, dtype=torch.bool)
    mask[idx.long()] = False
    prompt = mask.nonzero().flatten()
    chunks, meta = [], []
    for pair in pairs:
        for x in pair:
            if mode == 'bf16':
                chunks.append(x.contiguous())
                meta.append({'shape': list(x.shape), 'parts': 1})
                continue
            source = x.index_select(-2, prompt) if mode == 'latent_int4' else x
            obj = pack(source, 8 if mode == 'int8' else 4)
            chunks.extend((obj['data'], obj['scale']))
            parts = 2
            if mode == 'latent_int4':
                chunks.append(x.index_select(-2, idx.long()).contiguous())
                parts = 3
            meta.append({'shape': list(x.shape), 'packed_shape': obj['shape'],
                         'bits': obj['bits'], 'parts': parts})
    if mode == 'latent_int4':
        chunks.append(idx)
    header = json.dumps({'version': 1, 'mode': mode, 'tensors': meta,
                         'latent_index_count': len(positions) if mode == 'latent_int4' else 0},
                        separators=(',', ':')).encode('utf-8')
    # Header is actually copied alongside data and consumed by the decoder.
    head = torch.tensor(list(header), dtype=torch.uint8, device=dev)
    return [head] + chunks


def decode(chunks):
    header = json.loads(bytes(chunks[0].cpu().tolist()).decode('utf-8'))
    mode, rows = header['mode'], header['tensors']
    data = chunks[1:]
    idx = data[-1].long() if mode == 'latent_int4' else None
    result, offset = [], 0
    for m in rows:
        if mode == 'bf16':
            y = data[offset]
        else:
            obj = {'data': data[offset], 'scale': data[offset+1],
                   'shape': m['packed_shape'], 'bits': m['bits']}
            y = unpack(obj, torch.bfloat16)
            if mode == 'latent_int4':
                mask = torch.ones(m['shape'][-2], dtype=torch.bool, device=y.device)
                mask[idx] = False
                prompt = mask.nonzero().flatten()
                full = torch.empty(m['shape'], dtype=torch.bfloat16, device=y.device)
                full.index_copy_(-2, prompt, y)
                full.index_copy_(-2, idx, data[offset+2])
                y = full
        result.append(y)
        offset += m['parts']
    return result


def do_transfer(chunks, target, transport):
    if transport == 'p2p':
        return [x.to(target, non_blocking=True, copy=True) for x in chunks]
    # D2H and H2D are both real copies. Host buffers are pinned and allocated
    # per measurement; staging is sequential and intentionally not pipelined.
    host = [torch.empty_like(x, device='cpu', pin_memory=True) for x in chunks]
    for h, x in zip(host, chunks):
        h.copy_(x, non_blocking=True)
    sync(chunks[0].device)
    out = [torch.empty_like(x, device=target) for x in chunks]
    for y, h in zip(out, host):
        y.copy_(h, non_blocking=True)
    sync(target)
    return out


def one(pairs, mode, positions, source, target, transport, prefix_length=0, receiver_prefix=None):
    sync(source, target)
    start = time.perf_counter()
    if mode.startswith('delta_'):
        active_pairs = tuple(tuple(x[..., prefix_length:, :].contiguous() for x in pair) for pair in pairs)
        codec = mode.removeprefix('delta_')
    else:
        active_pairs, codec = pairs, mode
    chunks = encode(active_pairs, codec, positions if not mode.startswith('delta_') else [])
    sync(source, target)
    t1 = time.perf_counter()
    received = do_transfer(chunks, target, transport)
    sync(source, target)
    t2 = time.perf_counter()
    restored = decode(received)
    if mode.startswith('delta_'):
        # Receiver must already hold the exact synchronized prefix, in order.
        restored = [torch.cat((p, suffix), dim=-2) for p, suffix in zip(receiver_prefix, restored)]
    sync(source, target)
    t3 = time.perf_counter()
    original = [x for pair in pairs for x in pair]
    squared = sum(float((a.float() - b.to(source).float()).square().sum()) for a, b in zip(original, restored))
    norm = sum(float(a.float().square().sum()) for a in original)
    return {'mode': mode, 'encode_s': t1-start, 'transfer_s': t2-t1,
            'decode_s': t3-t2, 'total_s': t3-start,
            'original_bytes': sum(size(x) for x in original),
            'payload_bytes': sum(size(x) for x in chunks),
            'header_bytes': size(chunks[0]), 'relative_l2': (squared/max(norm, 1e-30))**0.5,
            'transport': transport}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--transport', choices=['p2p', 'staged', 'auto'], default='staged',
                   help='auto uses P2P with two peer-accessible GPUs, otherwise explicitly records staged fallback')
    p.add_argument('--input-cache', help='Optional .pt list/tuple of (key,value) tensor pairs; trusted local files only')
    p.add_argument('--layers', type=int, default=36)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--length', type=int, default=256)
    p.add_argument('--head-dim', type=int, default=128)
    p.add_argument('--latent-count', type=int, default=40)
    p.add_argument('--latent-positions', help='Comma-separated explicit indices; required with --input-cache for latent_int4')
    p.add_argument('--modes', nargs='+', choices=['bf16','int8','int4','latent_int4','delta_bf16','delta_int4'], default=['bf16','int8','int4','latent_int4','delta_bf16','delta_int4'])
    p.add_argument('--prefix-length', type=int, default=128, help='Tokens already synchronized at receiver for delta modes')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if not torch.cuda.is_available(): p.error('CUDA is required')
    if args.repeats < 1 or args.warmups < 0: p.error('repeats must be positive and warmups nonnegative')
    requested_transport, fallback_reason = args.transport, None
    if args.transport == 'auto':
        if torch.cuda.device_count() < 2:
            fallback_reason = 'fewer than two visible CUDA devices'
        elif not torch.cuda.can_device_access_peer(0, 1):
            fallback_reason = 'CUDA reports that device 0 cannot access device 1 as a peer'
        args.transport = 'staged' if fallback_reason else 'p2p'
    if args.transport == 'p2p' and torch.cuda.device_count() < 2:
        p.error('p2p requires two CUDA devices in the allocation')
    if args.transport == 'p2p' and not torch.cuda.can_device_access_peer(0, 1):
        p.error('devices do not support peer access; use staged')
    source = torch.device('cuda:0')
    target = torch.device('cuda:1' if args.transport == 'p2p' else 'cuda:0')
    torch.manual_seed(args.seed)
    if args.input_cache:
        raw = torch.load(args.input_cache, map_location='cpu', weights_only=True)
        pairs = tuple(tuple(t.to(source, dtype=torch.bfloat16) for t in pair) for pair in raw)
        kind = 'real_saved_cache'
        if 'latent_int4' in args.modes and args.latent_positions is None:
            p.error('--latent-positions is required when using saved cache with latent_int4')
    else:
        shape = (1,args.heads,args.length,args.head_dim)
        pairs = tuple(tuple(torch.randn(shape, device=source, dtype=torch.bfloat16) for _ in range(2)) for _ in range(args.layers))
        kind = 'synthetic_standard_normal'
    if not pairs or any(len(pair) != 2 for pair in pairs): p.error('cache must contain key,value pairs')
    shapes = {tuple(x.shape) for pair in pairs for x in pair}
    if len(shapes) != 1: p.error('all cache tensors must have identical shapes')
    shape = next(iter(shapes))
    if len(shape) != 4 or shape[-1] % 32: p.error('cache needs [batch,heads,sequence,head_dim], head_dim divisible by 32')
    positions = ([int(x) for x in args.latent_positions.split(',') if x] if args.latent_positions is not None
                 else list(range(max(0,shape[-2]-args.latent_count),shape[-2])))
    if args.latent_count < 0 or len(set(positions)) != len(positions) or any(x < 0 or x >= shape[-2] for x in positions):
        p.error('invalid latent positions')
    if any(m.startswith('delta_') for m in args.modes) and not 0 < args.prefix_length < shape[-2]:
        p.error('--prefix-length must be positive and smaller than cache length for delta modes')
    prefix_setup = None
    receiver_prefix = None
    if any(m.startswith('delta_') for m in args.modes):
        sync(source, target)
        setup_start = time.perf_counter()
        prefix_chunks = [x[..., :args.prefix_length, :].contiguous() for pair in pairs for x in pair]
        sync(source, target)
        prefix_ready = time.perf_counter()
        receiver_prefix = do_transfer(prefix_chunks, target, args.transport)
        sync(source, target)
        setup_end = time.perf_counter()
        assert all(torch.equal(a, b.to(source)) for a, b in zip(prefix_chunks, receiver_prefix))
        prefix_setup = {'prefix_length': args.prefix_length,
                        'payload_bytes': sum(size(x) for x in prefix_chunks),
                        'prepare_s': prefix_ready-setup_start,
                        'transfer_s': setup_end-prefix_ready,
                        'total_s': setup_end-setup_start,
                        'metadata': 'raw prefix tensor bytes only; shape and version are pre-agreed out of band',
                        'assumption': 'receiver retains exactly this BF16 prefix across future handoffs; version consistency must be enforced'}
    rows = []
    with torch.no_grad():
        for repeat in range(-args.warmups,args.repeats):
            # Rotate order to reduce systematic thermal/order bias.
            shift = (repeat+args.warmups) % len(args.modes)
            for mode in args.modes[shift:] + args.modes[:shift]:
                row = one(pairs, mode, positions, source, target, args.transport, args.prefix_length, receiver_prefix)
                if repeat >= 0:
                    row['repeat'] = repeat
                    rows.append(row)
    aggregate = {}
    for mode in args.modes:
        subset = [r for r in rows if r['mode'] == mode]
        aggregate[mode] = {k: statistics.median(r[k] for r in subset) for k in ('encode_s','transfer_s','decode_s','total_s','original_bytes','payload_bytes','header_bytes','relative_l2')}
        aggregate[mode]['payload_ratio'] = aggregate[mode]['payload_bytes']/aggregate[mode]['original_bytes']
        if mode.startswith('delta_'):
            aggregate[mode]['one_handoff_with_prefix_setup_bytes'] = aggregate[mode]['payload_bytes'] + prefix_setup['payload_bytes']
            aggregate[mode]['one_handoff_with_prefix_setup_s'] = aggregate[mode]['total_s'] + prefix_setup['total_s']
            aggregate[mode]['amortized_10_handoffs_bytes_each'] = aggregate[mode]['payload_bytes'] + prefix_setup['payload_bytes']/10
            aggregate[mode]['amortized_10_handoffs_s_each'] = aggregate[mode]['total_s'] + prefix_setup['total_s']/10
    output = {'description': 'Synchronous wall-clock encoder, actual payload copy, and decoder; no inference or network.',
              'data_kind': kind, 'input_cache': args.input_cache, 'shape_per_tensor': shape,
              'layers': len(pairs), 'latent_positions': positions, 'seed': args.seed,
              'requested_transport': requested_transport, 'transport': args.transport,
              'fallback_reason': fallback_reason,
              'scope': 'same-node CUDA P2P' if args.transport == 'p2p' else 'same GPU D2H+H2D host-staged loopback; not two GPUs or a network',
              'pinned_host_buffer_allocation_in_transfer_timing': args.transport == 'staged',
              'staged_pcie_bytes_multiplier_per_payload': 2 if args.transport == 'staged' else None,
              'source_gpu': torch.cuda.get_device_name(source), 'target_gpu': torch.cuda.get_device_name(target),
              'torch_version': torch.__version__, 'warmups': args.warmups, 'repeats': args.repeats,
              'prefix_setup': prefix_setup,
              'code_sha256': {name: hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
                              for name in ('transfer_benchmark.py', 'codec.py')},
              'configuration': {'modes': args.modes, 'head_dim': args.head_dim,
                                'latent_count_argument': args.latent_count,
                                'prefix_length_argument': args.prefix_length},
              'summary_medians': aggregate, 'measurements': rows}
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.tmp')
    tmp.write_text(json.dumps(output, indent=2) + '\n')
    os.replace(tmp,dest)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
