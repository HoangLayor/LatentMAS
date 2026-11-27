#!/usr/bin/env python3
"""Independent component check inspired by Q-KVComm, not the authors' implementation."""
import collections, hashlib, json, math, os, re, string, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DATA = ROOT / "data/dev-v1.1.json"
OUT = ROOT / "results_chat"
OUT.mkdir(exist_ok=True)

def norm(s):
    s = s.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())

def score(s, answers):
    def one(a):
        p, t = norm(s).split(), norm(a).split()
        n = sum((collections.Counter(p) & collections.Counter(t)).values())
        f1 = 2*n/(len(p)+len(t)) if p and t else float(p == t)
        return int(p == t), f1
    pairs = [one(a) for a in answers]
    return max(x[0] for x in pairs), max(x[1] for x in pairs)

def pack(x, bits):
    """Bit-pack groups of 8 values; 4-bit=4 bytes, 6-bit=6, 8-bit=8."""
    n = x.size
    x = np.pad(x.astype(np.uint64), (0, (-n) % 8)).reshape(-1, 8)
    acc = np.zeros(x.shape[0], dtype=np.uint64)
    for i in range(8):
        acc |= x[:, i] << np.uint64(i * bits)
    packed = np.stack([((acc >> np.uint64(8*j)) & 255).astype(np.uint8) for j in range(bits)], axis=1)
    return packed.reshape(-1), n

def unpack(packed, n, bits):
    parts = packed.reshape(-1, bits).astype(np.uint64)
    acc = np.zeros(parts.shape[0], dtype=np.uint64)
    for j in range(bits):
        acc |= parts[:, j] << np.uint64(8*j)
    return np.stack([((acc >> np.uint64(i*bits)) & ((1 << bits)-1)).astype(np.uint8) for i in range(8)], axis=1).reshape(-1)[:n]

def roundtrip(t, bits):
    arr = t.detach().float().cpu().numpy()
    low, high = float(arr.min()), float(arr.max())
    scale = (high - low) / ((1 << bits) - 1) if high > low else 1.0
    zero = -low / scale
    q = np.clip(np.rint(arr.reshape(-1)/scale + zero), 0, (1 << bits) - 1).astype(np.uint8)
    packet, count = pack(q, bits)
    restored = (unpack(packet, count, bits).astype(np.float32) - zero) * scale
    assert np.array_equal(unpack(packet, count, bits), q)
    recovered = torch.from_numpy(restored.reshape(arr.shape)).to(device=t.device, dtype=t.dtype)
    # data payload + two float32 parameters; shape and envelope, question and facts excluded
    return recovered, int(packet.nbytes + 8), float(np.mean((arr-restored.reshape(arr.shape))**2))

def cache_for(ctx):
    ids = tok(ctx, return_tensors="pt", add_special_tokens=True).input_ids.to("cuda")
    output = model(input_ids=ids, use_cache=True)
    return tuple((k.detach(), v.detach()) for k,v in output.past_key_values.to_legacy_cache()), int(ids.shape[1])

def decode(cache, question, n=32):
    qids = tok("\nQuestion: " + question + "<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    past = DynamicCache.from_legacy_cache(cache)
    out = model(input_ids=qids, past_key_values=past, use_cache=True)
    ids=[]
    for _ in range(n):
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if int(token.item()) in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}:
            break
        ids.append(int(token.item()))
        out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True)
    return tok.decode(ids, skip_special_tokens=True).strip()

def choose_distinct():
    raw=json.loads(DATA.read_text())
    rows=[]
    for article in raw['data']:
        for para in article['paragraphs']:
            for qa in para['qas']:
                if qa['answers']:
                    rows.append({'id':qa['id'],'context':para['context'],'question':qa['question'],'answers':[x['text'] for x in qa['answers']]})
                    break
    return rows

def main():
    global tok, model
    torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    rows=choose_distinct()
    calibration=rows[:4]
    tests=rows[4:20]
    calibration_err = None
    with torch.inference_mode():
        for row in calibration:
            original, _=cache_for('<|im_start|>system\nAnswer the question using the context. Respond only with the short answer.\n<|im_end|>\n<|im_start|>user\nContext: '+row['context'])
            errors=[]
            for k,v in original:
                _,_,km=roundtrip(k,4)
                _,_,vm=roundtrip(v,4)
                errors.append(km+vm)
            calibration_err = np.array(errors) if calibration_err is None else calibration_err + errors
        rank=np.argsort(calibration_err)
        n=len(rank)
        low=int(n*.3)
        high=int(n*.3)
        mixed=[6]*n
        for x in rank[:low]: mixed[int(x)]=4
        for x in rank[n-high:]: mixed[int(x)]=8
        metadata={'model':MODEL,'revision':REV,'data':str(DATA),'data_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  'dataset':'SQuAD v1.1 development', 'sampling':'first question from distinct paragraphs; first 4 calibration, next 16 evaluation',
                  'test_ids':[r['id'] for r in tests], 'calibration_ids':[r['id'] for r in calibration],
                  'device':torch.cuda.get_device_name(), 'torch_version':torch.__version__, 'dtype':'bfloat16',
                  'seed':42,'decoding':'greedy; max 32 tokens; chat markers with system instruction to answer briefly', 'modes':['bf16','uniform4','uniform6','uniform8','mixed_4_6_8'],
                  'mixed_bits_by_layer':mixed,'calibration_error_per_layer_sum_mse':calibration_err.tolist(),
                  'ratio_denominator':'all BF16 KV bytes; payload includes packed values and 8 bytes per tensor for two float32 quantization parameters; no metadata, extracted facts, question, or transfer overhead',
                  'notice':'Independent component-level approximation; not the Q-KVComm implementation; all layers retained; no layer selection, fact extraction, heterogeneous calibration, or communication.'}
        (OUT/'manifest.json').write_text(json.dumps(metadata,indent=2))
        with (OUT/'records.jsonl').open('w') as f:
            for idx,row in enumerate(tests):
                original, count=cache_for('<|im_start|>system\nAnswer the question using the context. Respond only with the short answer.\n<|im_end|>\n<|im_start|>user\nContext: '+row['context'])
                original_bytes=sum((k.numel()+v.numel())*2 for k,v in original)
                for mode in metadata['modes']:
                    start=time.perf_counter()
                    bit_list = None if mode=='bf16' else (mixed if mode=='mixed_4_6_8' else [int(mode[-1])]*len(original))
                    if bit_list is None:
                        rebuilt=original
                        byte_count=original_bytes
                    else:
                        rebuilt=[]
                        byte_count=0
                        for (k,v),bits in zip(original,bit_list):
                            kk,kb,_=roundtrip(k,bits)
                            vv,vb,_=roundtrip(v,bits)
                            rebuilt.append((kk,vv)); byte_count+=kb+vb
                        rebuilt=tuple(rebuilt)
                    torch.cuda.synchronize()
                    codec_sec=time.perf_counter()-start
                    start=time.perf_counter()
                    answer=decode(rebuilt,row['question'])
                    torch.cuda.synchronize()
                    inference_sec=time.perf_counter()-start
                    em,f1=score(answer,row['answers'])
                    record={'idx':idx,'id':row['id'],'context_tokens':count,'mode':mode,'question':row['question'],
                            'gold':row['answers'],'answer':answer,'em':em,'f1':f1,'bf16_bytes':original_bytes,
                            'wire_bytes_lower_bound':byte_count,'payload_ratio':original_bytes/byte_count,
                            'codec_sec_cpu_gpu':codec_sec,'decode_sec':inference_sec}
                    f.write(json.dumps(record,ensure_ascii=False)+'\n'); f.flush()
                    print(json.dumps({'idx':idx,'mode':mode,'em':em,'ratio':round(record['payload_ratio'],3)}),flush=True)
    rows=[json.loads(x) for x in (OUT/'records.jsonl').read_text().splitlines()]
    result={}
    for mode in metadata['modes']:
        sub=[x for x in rows if x['mode']==mode]
        result[mode]={'n':len(sub),'em':sum(x['em'] for x in sub)/len(sub),'f1':sum(x['f1'] for x in sub)/len(sub),
                      'ratio_aggregate':sum(x['bf16_bytes'] for x in sub)/sum(x['wire_bytes_lower_bound'] for x in sub),
                      'codec_sec_mean':sum(x['codec_sec_cpu_gpu'] for x in sub)/len(sub),
                      'decode_sec_mean':sum(x['decode_sec'] for x in sub)/len(sub)}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    (OUT/'DONE').write_text('complete\n')

if __name__ == '__main__': main()
