#!/usr/bin/env python3
"""Summarize completed or partial pilot without external dependencies."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

MODES = ('int8','int4','latent_int4')

def load(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []

def pvalue(gain, loss):
    n=gain+loss
    return min(1., 2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n) if n else 1.

def main(root):
    config=json.loads((root/'config.json').read_text())
    ref=Path(config['reference'])
    baseline=load(root/'original/predictions.jsonl')
    saved_reference=load(ref/'quality/original/predictions.jsonl')
    output={'expected':config['samples'], 'reference':str(ref), 'completed':(root/'DONE').exists(), 'methods':{},
            'baseline_control': {'count':len(baseline), 'exact_matches_saved':sum(all(r['matches_saved_baseline'].values()) for r in baseline),
                                 'correct':sum(r['correct'] for r in baseline)}}
    profiles=[]
    for mode in MODES:
        rows=load(root/mode/'predictions.jsonl')
        n=min(len(rows),len(baseline))
        if not n: continue
        rows=rows[:n]
        reference=baseline[:n]
        if any(x['sample_index'] != y['sample_index'] or x['question_sha256'] != y['question_sha256'] or x['gold'] != y['gold'] for x,y in zip(rows,reference)):
            raise RuntimeError('Sample identity mismatch between paired modes: '+mode)
        gains=sum(x['correct'] and not y['correct'] for x,y in zip(rows,reference))
        losses=sum(not x['correct'] and y['correct'] for x,y in zip(rows,reference))
        handoffs=[h for r in rows if not r.get('profiled') for h in r['handoffs']]
        profiled=[(r,h) for r in rows if r.get('profiled') for h in r['handoffs']]
        for r,h in profiled:
            for p in h['profile']:
                profiles.append({'sample_index':r['sample_index'],'mode':mode,'to_role':h['to_role'],**p})
        orig=sum(x['original_kv_bytes'] for x in handoffs)
        wire=sum(x['wire_bytes'] for x in handoffs)
        metrics={'samples':n,'correct':sum(r['correct'] for r in rows),'baseline_correct':sum(r['correct'] for r in reference),
                 'gained':gains,'lost':losses,'accuracy_delta_pp':100*(gains-losses)/n,
                 'mcnemar_p_exploratory':pvalue(gains,losses),'parse_failures':sum(r['prediction'] not in ('a','b','c','d') for r in rows),
                 'nonprofiled_handoffs':len(handoffs),
                 'aggregate_wire_to_original_bytes':wire/orig if orig else None,
                 'aggregate_original_bytes':orig,'aggregate_wire_bytes':wire,
                 'mean_encode_sec_per_handoff':mean(x['encode_sec'] for x in handoffs) if handoffs else None,
                 'mean_decode_sec_per_handoff':mean(x['decode_sec'] for x in handoffs) if handoffs else None,
                 'mean_total_inference_sec_nonprofiled':mean(r['inference_wall_sec'] for r in rows if not r.get('profiled')) if len(rows)>config['profile_samples'] else None}
        output['methods'][mode]=metrics
    root.mkdir(exist_ok=True)
    (root/'summary.json').write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n')
    if profiles:
        with (root/'kv_profile.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(profiles[0])); w.writeheader(); w.writerows(profiles)
    text=['# Pilot nén KV-cache tại handoff','',f"Trạng thái: {'hoàn thành' if output['completed'] else 'đang chạy hoặc dừng giữa chừng'}; mục tiêu {config['samples']} câu ARC-Challenge.", '',
          '| Phương pháp | Đúng / N | A đúng / N | Chênh lệch | Tăng / giảm so với A | McNemar p | Payload / KV gốc | Encode + decode / handoff |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode,m in output['methods'].items():
        ratio=f"{100*m['aggregate_wire_to_original_bytes']:.1f}%" if m['aggregate_wire_to_original_bytes'] is not None else 'chưa đủ'
        sec=f"{1000*(m['mean_encode_sec_per_handoff']+m['mean_decode_sec_per_handoff']):.1f} ms" if m['mean_encode_sec_per_handoff'] is not None else 'chưa đủ'
        text.append(f"| {mode} | {m['correct']}/{m['samples']} | {m['baseline_correct']}/{m['samples']} | {m['accuracy_delta_pp']:+.2f} điểm % | {m['gained']} / {m['lost']} | {m['mcnemar_p_exploratory']:.3f} | {ratio} | {sec} |")
    text += ['', 'A là LatentMAS gốc chạy trong cùng allocation; mỗi mẫu dùng trạng thái RNG trước câu tương ứng của A đã lưu. A chạy lại được so khớp với bản lưu trong summary.json. int8 và int4 dùng lượng tử theo nhóm 32 chiều; latent_int4 giữ BF16 cho vị trí latent, lượng tử INT4 cho prompt.',
             '', 'Payload bao gồm tensor đã đóng gói, scale BF16, chỉ số và header; đo encode/decode trên cùng GPU rồi khôi phục BF16 trước agent tiếp theo. Không có truyền mạng thực, không chứng minh giảm RAM/GPU resident hay tăng throughput end-to-end. Thống kê thời gian/payload bỏ mẫu có bật profiler.',
             '', 'Mẫu ít, một seed, lựa chọn mẫu theo thứ tự; p-value thăm dò, chưa hiệu chỉnh nhiều so sánh. Sai số BF16 và sampling có thể làm lệch đáp án. Xem kv_profile.csv để phân tích từng layer, K/V và prompt/latent.']
    (root/'REPORT_VI.md').write_text('\n'.join(text)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--run-dir',required=True,type=Path); main(ap.parse_args().run_dir)
