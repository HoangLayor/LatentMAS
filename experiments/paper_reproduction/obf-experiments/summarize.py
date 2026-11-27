#!/usr/bin/env python3
"""Summarize the official OBF pilot; explicitly identify incomplete methods."""
import csv
import json
from pathlib import Path

ROOT = Path('/home/hoangu/paper-reproduction/obf-experiments')
METHODS = ['full', 'layerwise', 'lobf', 'headwise', 'hobf']
PAPER = {'full': 87.03, 'layerwise': 85.13, 'lobf': 85.30, 'headwise': 85.69, 'hobf': 85.75}
rows = []
for method in METHODS:
    dirs = sorted(ROOT.glob(f'results/pilot-*/seed-4/{method}'))
    if len(dirs) != 1:
        rows.append({'method': method, 'status': f'expected one run directory, found {len(dirs)}'})
        continue
    folder = dirs[0]
    configs = list(folder.glob('*/config.json'))
    if len(configs) != 1:
        rows.append({'method': method, 'status': f'expected one config, found {len(configs)}', 'path': str(folder)})
        continue
    run = configs[0].parent
    raw = run / 'raw_output.txt'
    records = [json.loads(x) for x in raw.read_text().splitlines() if x.strip()] if raw.exists() else []
    metrics = None
    console = folder / 'console.log'
    if console.exists():
        for line in console.read_text(errors='replace').splitlines():
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and 'accuracy' in obj:
                    metrics = obj
            except (json.JSONDecodeError, ValueError):
                pass
    complete = (folder / 'DONE').exists() and len(records) == 16 and metrics is not None
    rows.append({'method': method, 'status': 'complete' if complete else 'incomplete',
                 'n': len(records), 'correct': sum(bool(r.get('correct')) for r in records),
                 'accuracy_percent': 100*sum(bool(r.get('correct')) for r in records)/len(records) if records else None,
                 'paper_full_3seed_percent': PAPER[method], 'metrics': metrics, 'path': str(run),
                 'questions': [r['question'] for r in records]})
complete_rows = [r for r in rows if r.get('status') == 'complete']
paired = bool(len(complete_rows) == 5 and all(r['questions'] == complete_rows[0]['questions'] for r in complete_rows))
for row in rows:
    row.pop('questions', None)
out = ROOT / 'results' / 'report-4921502'
out.mkdir(parents=True, exist_ok=True)
(out / 'summary.json').write_text(json.dumps({'array_job': '4921502', 'paired_questions_match': paired, 'rows': rows}, indent=2))
with (out / 'summary.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['method', 'status', 'n', 'correct', 'accuracy_percent', 'paper_full_3seed_percent', 'path'], extrasaction='ignore')
    w.writeheader(); w.writerows(rows)
lines = ['# Pilot OBF trên 16 câu ARC-Challenge', '',
         'Kết quả từ code tác giả, seed 4; số trong paper là trung bình ba seed trên đủ 1172 câu A100. Pilot L40S chỉ kiểm tra tính khả thi, chưa đủ để kết luận tái lập.', '',
         '| Phương pháp | Trạng thái | Đúng | Accuracy pilot | Paper toàn tập |', '|---|---|---:|---:|---:|']
for r in rows:
    acc = f"{r['accuracy_percent']:.2f}%" if r.get('accuracy_percent') is not None else '—'
    count = f"{r['correct']}/{r['n']}" if r.get('n') else '—'
    lines.append(f"| {r['method']} | {r['status']} | {count} | {acc} | {PAPER[r['method']]:.2f}% |")
lines += ['', f"Cùng thứ tự câu giữa cả năm phương pháp: {'đã xác nhận' if paired else 'chưa xác nhận' }.",
          'Mỗi run có metrics về thời gian và lượng KV trong summary.json; các phép đo là handoff trong cùng GPU, không phải độ trễ truyền qua mạng.',
          'OBF dùng exact SVD theo mô tả §4.4; cuối Appendix H của paper ghi fast là default, cần lưu ý mâu thuẫn nội bộ này.', '']
(out / 'REPORT_VI.md').write_text('\n'.join(lines))
print(out / 'REPORT_VI.md')
