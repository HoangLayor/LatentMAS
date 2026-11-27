#!/usr/bin/env python3
"""Stdlib-only statistics and standalone HTML, safe for afterany CPU jobs."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import random
import statistics


MODES = ('original', 'rebuild_handoff', 'no_communication')


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines()
    result = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines)-1 and not text.endswith('\n'):
                break  # a still-running process may be appending its last record
            raise
    return result


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def wilson(correct, n):
    if not n:
        return None
    z = 1.959963984540054
    p, denominator = correct/n, 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    delta = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [center-delta, center+delta]


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values)-1)*q
    low, high = math.floor(pos), math.ceil(pos)
    return values[low]+(values[high]-values[low])*(pos-low)


def bootstrap_difference(differences, repeats=2000):
    if not differences:
        return None
    rng = random.Random(90342)
    n = len(differences)
    values = [sum(differences[rng.randrange(n)] for _ in range(n))/n for _ in range(repeats)]
    return [quantile(values, .025), quantile(values, .975)]


def bootstrap_ratio(reference, candidate, repeats=2000):
    if not reference or len(reference) != len(candidate):
        return None
    n, rng, values = len(reference), random.Random(90342), []
    for _ in range(repeats):
        indices = [rng.randrange(n) for _ in range(n)]
        denom = sum(reference[i] for i in indices)
        if denom:
            values.append(sum(candidate[i] for i in indices)/denom)
    return [quantile(values, .025), quantile(values, .975)]


def quality_summary(mode, rows, expected):
    correct = sum(bool(r['correct']) for r in rows)
    times = [r['inference_wall_sec'] for r in rows]
    return {'mode': mode, 'samples': len(rows), 'expected_samples': expected,
            'complete': len(rows) == expected,
            'correct': correct, 'wrong': len(rows)-correct,
            'accuracy': correct/len(rows) if rows else None,
            'wilson_95_interval': wilson(correct, len(rows)),
            'inference_wall_sec': sum(times),
            'mean_latency_sec': statistics.mean(times) if times else None,
            'p50_latency_sec': quantile(times, .5), 'p95_latency_sec': quantile(times, .95),
            'output_tokens_including_eos': sum(r.get('output_tokens_including_eos', 0) for r in rows),
            'parse_failure_samples': sum(r['prediction'] not in ('a', 'b', 'c', 'd') for r in rows),
            'token_cap_samples': sum(r.get('hit_token_cap', False) for r in rows),
            'peak_cuda_allocated_bytes': max((r.get('peak_cuda_allocated_bytes', 0) for r in rows), default=0),
            'peak_kv_bytes': max((r.get('peak_kv_bytes', 0) for r in rows), default=0)}


def paired_quality(reference, candidate):
    n = min(len(reference), len(candidate))
    if not n:
        return None
    a, b = reference[:n], candidate[:n]
    if [(r['question_sha256'], r['gold']) for r in a] != [(r['question_sha256'], r['gold']) for r in b]:
        raise ValueError('Cannot compare misaligned samples.')
    lost = sum(bool(r['correct']) and not s['correct'] for r, s in zip(a, b))
    gained = sum(bool(s['correct']) and not r['correct'] for r, s in zip(a, b))
    discordant = lost+gained
    p_value = min(1., 2*sum(math.comb(discordant, k) for k in range(min(lost, gained)+1))/(2**discordant)) if discordant else 1.
    changes = [int(s['correct'])-int(r['correct']) for r, s in zip(a, b)]
    ci = bootstrap_difference(changes)
    return {'paired_samples': n, 'gained_correct': gained, 'lost_correct': lost,
            'accuracy_difference_percentage_points': 100*sum(changes)/n,
            'paired_bootstrap_95_difference_pp': [100*x for x in ci],
            'mcnemar_exact_two_sided_p': p_value,
            'raw_answer_exact_matches': sum(r['raw_prediction'] == s['raw_prediction'] for r, s in zip(a, b)),
            'latency_ratio_vs_original': sum(s['inference_wall_sec'] for s in b)/sum(r['inference_wall_sec'] for r in a),
            'latency_ratio_bootstrap_95': bootstrap_ratio([r['inference_wall_sec'] for r in a], [s['inference_wall_sec'] for s in b])}


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text('')
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def render_table(headers, rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'


def pct(value):
    return f'{100*value:.2f}%' if value is not None else '—'


def number(value):
    return f'{value:.3f}' if value is not None else '—'


def page(title, body):
    return '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>body{font:16px/1.6 system-ui;max-width:1250px;margin:35px auto;padding:0 22px;color:#183044}table{border-collapse:collapse;width:100%;margin:15px 0;font-size:14px}th,td{border:1px solid #d9e2ea;padding:8px;text-align:left;vertical-align:top}th{background:#edf4f8}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f8;padding:16px}h1,h2{line-height:1.25}.notice{padding:14px;background:#fff3d7;border-left:4px solid #cc931e}code{overflow-wrap:anywhere}</style><body><h1>'+html.escape(title)+'</h1>'+body+'</body></html>'


def brief_report(root, config, result, rows):
    """A short scientific interpretation; raw diagnostics stay in REPORT_VI."""
    target = config['expected_samples']
    labels = {'original': 'A · Gốc', 'rebuild_handoff': 'B · Dựng lại KV',
              'no_communication': 'D · Bỏ giao tiếp', 'full_recompute': 'C · Không KV'}
    common = min(len(rows[mode]) for mode in MODES)
    status = f'Hoàn thành {target} câu mỗi cấu hình' if result['all_complete'] else f'Chưa hoàn thành target {target}; chỉ đối chiếu {common} câu chung đã có'
    body = '<p class="notice"><strong>'+status+'.</strong></p>'
    body += '<h2>1. Thí nghiệm kiểm tra điều gì?</h2><p>KV-cache lưu kết quả tính trước đó để tránh tính lại lịch sử. <strong>A</strong> giữ KV xuyên suốt; <strong>B</strong> xóa KV khi chuyển agent rồi dựng lại từ toàn bộ embeddings, vẫn giữ nội dung; <strong>C</strong> tính lại toàn bộ lịch sử mỗi bước, không dùng KV; <strong>D</strong> xóa cả KV và lịch sử khi chuyển agent.</p>'
    body += '<p>ARC-Challenge test, lấy '+str(target)+' câu đầu theo thứ tự gốc; Qwen3-4B BF16, 4 agent tuần tự, 40 latent steps cho mỗi agent trung gian, seed 42, temperature 0.6, top-p 0.95, tối đa 2048 token, batch 1, V100 32GB. Repo gốc không bị sửa; A đã khớp baseline gốc.</p>'
    body += '<h2>2. Độ chính xác trên cùng câu hỏi</h2>'
    sizes = sorted({min(128, common), common}-{0})
    comparison = []
    for n in sizes:
        for mode in MODES:
            rs = rows[mode][:n]
            correct = sum(r['correct'] for r in rs)
            comparison.append((n, labels[mode], f'{correct}/{n}', pct(correct/n),
                               sum(r['prediction'] not in ('a','b','c','d') for r in rs)))
    body += render_table(['N chung', 'Cấu hình', 'Đúng', 'Accuracy', 'Không trích được đáp án A–D'], comparison)
    if common:
        # Both pairings have the same common prefix for all supported imports.
        b = paired_quality(rows['original'][:common], rows['rebuild_handoff'][:common])
        d = paired_quality(rows['original'][:common], rows['no_communication'][:common])
        body += render_table(['So với A (N='+str(common)+')', 'Δ accuracy (điểm %)', 'Khoảng tin cậy 95% của Δ', 'Đúng thêm / mất', 'McNemar p'],
            [(labels[m], f'{v["accuracy_difference_percentage_points"]:+.2f}',
              ' đến '.join(f'{x:+.2f}' for x in v['paired_bootstrap_95_difference_pp']),
              f'{v["gained_correct"]} / {v["lost_correct"]}', f'{v["mcnemar_exact_two_sided_p"]:.3f}')
             for m,v in (('rebuild_handoff',b),('no_communication',d))])
        body += '<p><strong>Diễn giải:</strong> Δ âm là giảm so với A; khoảng tin cậy chứa 0 nghĩa là dữ liệu chưa phân biệt rõ. B giữ đầy đủ lịch sử nhưng phép tính BF16 khi dựng lại có thể lệch số, sau đó khuếch đại qua latent steps và sampling. Vì vậy, chênh lệch B–A không chứng minh thông tin đã bị mất. Kiểm chứng FP32 đạt sai số tương đối dưới 10⁻⁴; BF16 có sai khác tới khoảng 3,30% trong kiểm tra logits.</p>'
    body += '<h2>3. KV-cache đóng góp bao nhiêu về tốc độ?</h2><p>Đo riêng bằng replay: '+str(config['replay_samples'])+' câu × '+str(config['replay_repeats'])+' lần; A/B/C dùng đúng cùng prompt, latent vectors và chuỗi token, tối đa '+str(config.get('replay_max_decode_steps',128))+' token đầu ra. C chỉ đo tốc độ, không có accuracy.</p>'
    timing = []
    for r in result['normalized_replay']:
        if not r['cases']:
            continue
        v = result['paired_replay'].get(r['mode'])
        timing.append((labels[r['mode']], f'{r["mean_latency_sec"]:.2f}',
                       f'{v["latency_ratio_vs_original"]:.2f}×' if v else '1,00×',
                       ' – '.join(f'{x:.2f}×' for x in v['paired_case_bootstrap_95_ratio']) if v else 'Mốc so sánh'))
    body += render_table(['Cấu hình', 'Giây/câu', 'Thời gian / A', 'Khoảng tin cậy 95%'], timing)
    c = result['paired_replay'].get('full_recompute')
    btime = result['paired_replay'].get('rebuild_handoff')
    if c and btime:
        body += '<p><strong>Kết quả:</strong> bỏ toàn bộ KV làm thời gian tăng '+f'{c["latency_ratio_vs_original"]:.2f}'+' lần; chỉ dựng lại KV ở ba lần chuyển agent làm thời gian tăng khoảng '+f'{100*(btime["latency_ratio_vs_original"]-1):.1f}'+'%. Bằng chứng về tốc độ này áp dụng cho workload replay đã đo.</p>'
    body += '<h2>4. Kết luận và bước 256 mẫu</h2><p>KV-cache có đóng góp rõ về tốc độ trong phép đo kiểm soát. Vai trò của giao tiếp latent đối với accuracy cần đánh giá riêng bằng D–A; kết quả hiện tại chưa đủ để kết luận tổng quát.</p>'
    if config.get('resume_from'):
        counts = config['reused_quality_samples']
        body += '<p>Lần mở rộng dùng lại A='+str(counts['original'])+', B='+str(counts['rebuild_handoff'])+', D='+str(counts['no_communication'])+' câu; chỉ sinh phần còn thiếu tới '+str(target)+'. Replay và validation được dùng lại nguyên trạng từ lần chạy trước. Thời gian sinh tự do trải qua nhiều allocation nên không dùng để quy toàn bộ chênh lệch cho KV. Báo cáo tự cập nhật sau khi job kết thúc.</p>'
    body += '<p><strong>Giới hạn:</strong> một benchmark, một seed, tập prefix không lấy mẫu ngẫu nhiên; 128 câu nằm trong tập 256 nên không phải hai thí nghiệm độc lập. Kiểm định ghép cặp mang tính thăm dò, chưa hiệu chỉnh nhiều phép thử. Accuracy dùng Wilson; Δ và tỷ lệ thời gian dùng bootstrap ghép cặp 2000 lần, đơn vị replay là câu hỏi.</p>'
    body += '<p><a href="REPORT_VI.html">Thống kê và kiểm chứng đầy đủ</a> · <a href="answer_comparison.csv">Đối chiếu từng câu</a> · <a href="summary.json">Số liệu gốc</a></p>'
    (root/'report/BRIEF_VI.html').write_text(page('KV-cache ablation · Báo cáo ngắn', body))


def full_benchmark(root):
    expected = 1172
    summary = []
    for method in ('baseline', 'text_mas', 'latent_mas'):
        out = root/'results'/method
        rows = read_rows(out/'predictions.jsonl')
        metrics_path = out/'metrics.json'
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        n, correct = len(rows), sum(bool(r['correct']) for r in rows)
        if metrics and (metrics['samples'] != n or metrics['correct'] != correct):
            raise ValueError('Metrics do not match predictions: '+method)
        summary.append({'method': method, 'samples': n, 'correct': correct,
                        'accuracy': correct/n if n else None, 'wilson_95_interval': wilson(correct, n),
                        'complete': n == expected and (out/'DONE').exists(),
                        'failed': (out/'FAILED').exists(),
                        'inference_wall_sec': sum(r.get('inference_wall_sec', 0) for r in rows),
                        'output_tokens_including_eos': sum(r.get('output_tokens_including_eos', 0) for r in rows),
                        'parse_failure_samples': sum(r['prediction'] not in ('a', 'b', 'c', 'd') for r in rows)})
    out = root/'verification'
    out.mkdir(parents=True, exist_ok=True)
    complete = all(r['complete'] for r in summary)
    result = {'updated_at_utc': datetime.now(timezone.utc).isoformat(), 'expected_samples_per_method': expected,
              'all_complete': complete, 'results': summary}
    atomic(out/'full_benchmark_summary.json', result)
    csv_write(out/'full_benchmark_summary.csv', summary)
    table = render_table(['Method', 'Samples', 'Correct', 'Accuracy', 'Inference hours', 'Parse failures', 'Status'],
                         [(r['method'], f'{r["samples"]}/{expected}', r['correct'], pct(r['accuracy']), number(r['inference_wall_sec']/3600), r['parse_failure_samples'], 'COMPLETE' if r['complete'] else ('FAILED/PARTIAL' if r['failed'] else 'PARTIAL')) for r in summary])
    (out/'FULL_BENCHMARK_VI.html').write_text(page('ARC-Challenge: kết quả toàn bộ benchmark',
        '<p>Cập nhật UTC: '+result['updated_at_utc']+'</p><p>Qwen3-4B, seed 42, sequential, HF BF16, 2048 tokens/agent; LatentMAS 40 steps + realignment.</p>'+table+
        ('<p>Ba cấu hình đã hoàn thành đầy đủ.</p>' if complete else '<p class="notice">Kết quả chưa đầy đủ. Accuracy của hàng PARTIAL có mẫu số riêng; không dùng để xếp hạng trực tiếp với toàn bộ benchmark.</p>')+
        '<p>Thời gian thuộc các allocation riêng, có thể chịu ảnh hưởng tải máy khác nhau.</p>'))
    return result


def summarize(root):
    config = json.loads((root/'config.json').read_text())
    expected = config['expected_samples']
    output = root/'report'
    output.mkdir(exist_ok=True)
    rows = {mode: read_rows(root/'quality'/mode/'predictions.jsonl') for mode in MODES}
    for mode, rs in rows.items():
        if [r['sample_index'] for r in rs] != list(range(len(rs))):
            raise ValueError('Non-contiguous quality records: '+mode)
        if len(rs) > expected or len({r['question_sha256'] for r in rs}) != len(rs):
            raise ValueError('Duplicate or excess quality samples: '+mode)
    quality = [quality_summary(mode, rows[mode], expected) for mode in MODES]
    paired = {mode: paired_quality(rows['original'], rows[mode]) for mode in MODES[1:]}
    replay_rows = read_rows(root/'replay'/'measurements.jsonl')
    grouped = {}
    for r in replay_rows:
        key = (r['mode'], r['sample_index'], r['repeat'])
        if key in grouped:
            raise ValueError('Duplicate replay measurement.')
        grouped[key] = r
    replay_summary = []
    replay_case_means = {}
    for mode in ('original', 'rebuild_handoff', 'full_recompute'):
        mr = [r for r in replay_rows if r['mode'] == mode]
        per_case = {}
        for r in mr:
            per_case.setdefault(r['sample_index'], []).append(r['inference_wall_sec'])
        replay_case_means[mode] = {k: statistics.mean(v) for k, v in per_case.items()}
        latencies = list(replay_case_means[mode].values())
        stages = sorted({s for r in mr for s in r['phase_sec']})
        replay_summary.append({'mode': mode, 'cases': len(per_case), 'measurements': len(mr),
                               'mean_latency_sec': statistics.mean(latencies) if latencies else None,
                               'p50_case_mean_sec': quantile(latencies, .5), 'p95_case_mean_sec': quantile(latencies, .95),
                               'mean_phase_sec': {s: statistics.mean([r['phase_sec'].get(s, 0) for r in mr]) for s in stages},
                               'mean_forward_input_positions': statistics.mean([sum(v['input_positions'] for v in r['forward_stats'].values()) for r in mr]) if mr else None,
                               'peak_cuda_allocated_bytes': max((r['peak_cuda_allocated_bytes'] for r in mr), default=0),
                               'peak_kv_bytes': max((r['peak_kv_bytes'] for r in mr), default=0)})
    replay_comparisons = {}
    for mode in ('rebuild_handoff', 'full_recompute'):
        cases = sorted(set(replay_case_means['original']) & set(replay_case_means[mode]))
        if cases:
            a = [replay_case_means['original'][i] for i in cases]
            b = [replay_case_means[mode][i] for i in cases]
            replay_comparisons[mode] = {'paired_cases': len(cases), 'latency_ratio_vs_original': sum(b)/sum(a),
                                         'paired_case_bootstrap_95_ratio': bootstrap_ratio(a, b)}
    # Check workload equality before drawing timing comparisons.
    for index in range(config['replay_samples']):
        for repeat in range(config['replay_repeats']):
            rr = [grouped[(m, index, repeat)] for m in ('original', 'rebuild_handoff', 'full_recompute') if (m, index, repeat) in grouped]
            if len({(r['question_sha256'], r['decode_tokens'], r['latent_steps'], r['history_positions']) for r in rr}) > 1:
                raise ValueError('Replay workloads are not matched.')
    complete = (root/'DONE').exists() and all(r['complete'] for r in quality) and len(replay_rows) == config['replay_samples']*config['replay_repeats']*3
    validation_path = root/'validation'/'validation.json'
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else None
    prior_root = Path(config['reference_full_benchmark'])
    prior = read_rows(prior_root/'results'/'latent_mas'/'predictions.jsonl')
    n = min(len(prior), len(rows['original']))
    agreement = {'compared_samples': n, 'exact_raw_answer_matches': sum(a['raw_prediction'] == b['raw_prediction'] for a, b in zip(prior[:n], rows['original'][:n]))}
    result = {'updated_at_utc': datetime.now(timezone.utc).isoformat(), 'all_complete': complete,
              'failed': (root/'FAILED').exists(), 'expected_samples_per_quality_mode': expected,
              'quality': quality, 'paired_quality': paired, 'normalized_replay': replay_summary,
              'paired_replay': replay_comparisons, 'validation': validation,
              'original_vs_previous_full_run': agreement,
              'statistics_protocol': {'bootstrap_repeats': 2000, 'bootstrap_seed': 90342,
                                     'replay_resampling_unit': 'question, after averaging repeats',
                                     'accuracy_test': 'paired exact two-sided McNemar; exploratory, no multiple-testing correction'},
              'limitations': ['One sampling seed and one benchmark; no generalization claim.',
                              'A/B/D free generation can produce different output lengths; use normalized replay for compute attribution.',
                              'C is teacher-forced replay only; no accuracy is assigned to C.',
                              'A/B quality differences can reflect BF16 rounding and sampling, despite matching input history; do not interpret them as information removal.',
                              'All replay modes compute last-position logits and do not collect hidden states. Replay and free-generation timings are separate.',
                              'Quality original includes history-observer overhead equally used by A/B/D; no upstream source or weights are modified.']}
    atomic(output/'summary.json', result)
    csv_write(output/'quality_summary.csv', quality)
    csv_write(output/'paired_quality.csv', [{'mode': m, **v} for m, v in paired.items() if v])
    csv_write(output/'replay_summary.csv', replay_summary)
    csv_write(output/'paired_replay.csv', [{'mode': m, **v} for m, v in replay_comparisons.items()])
    csv_write(output/'answer_comparison.csv',
              [{'sample_index_zero_based': i, 'question': rows['original'][i]['question'], 'gold': rows['original'][i]['gold'],
                **{m+'_prediction': rows[m][i]['prediction'] for m in MODES if len(rows[m]) > i},
                **{m+'_correct': rows[m][i]['correct'] for m in MODES if len(rows[m]) > i}}
               for i in range(len(rows['original']))])
    body = '<p>Cập nhật UTC: '+result['updated_at_utc']+'</p><p class="notice">'+('ĐÃ HOÀN THÀNH TOÀN BỘ THÍ NGHIỆM' if complete else ('THÍ NGHIỆM BỊ DỪNG — báo cáo dữ liệu đã có' if result['failed'] else 'ĐANG CHẠY / CHƯA ĐỦ DỮ LIỆU'))+'</p>'
    hardware = 'Quality được tiếp tục qua nhiều allocation V100; replay giữ nguyên các phép đo cùng GPU trong allocation trước.' if config.get('resume_from') else 'Cùng GPU trong một allocation.'
    body += '<h2>1. Thiết kế và cấu hình</h2><p>A: Original; B: tái dựng KV tại ba lần chuyển agent, giữ toàn bộ embeddings; C: tính lại toàn bộ prefix mỗi forward, không lưu KV; D: reset trước mỗi agent, giữ suy luận cục bộ.</p><p>ARC-Challenge test: '+str(config.get('dataset_samples',1172))+' câu trong dataset; phân tích đúng '+str(expected)+' câu đầu. Pilot '+str(min(config.get('pilot_samples',128),expected))+' câu. Qwen3-4B BF16; 40 latent steps/agent; realignment; temperature 0.6, top-p 0.95, max 2048 tokens, batch 1. '+hardware+' B/D khôi phục trạng thái RNG Torch của A trước từng câu, không thay RNG của A trong lần chạy gốc.</p>'
    if config.get('source_run_dir'):
        body += '<p class="notice">Phạm vi đã được thu nhỏ theo yêu cầu. Dùng các hàng 0 đến '+str(expected-1)+' từ pilot đã hoàn thành; mọi dữ liệu mở rộng ngoài prefix này được giữ trong hồ sơ gốc và không tham gia thống kê. Job GPU đã được dừng, không chạy lại dữ liệu pilot.</p>'
    body += '<h2>2. Accuracy và lỗi đầu ra A/B/D</h2>'
    body += render_table(['Mode', 'Samples', 'Correct', 'Accuracy', 'Wilson 95% CI', 'Mean/P95 sec', 'Parser failures', 'Token caps', 'Peak allocated GiB'],
                         [(r['mode'], f'{r["samples"]}/{expected}', r['correct'], pct(r['accuracy']), ' — ' if r['wilson_95_interval'] is None else ' – '.join(pct(x) for x in r['wilson_95_interval']), f'{number(r["mean_latency_sec"])}/{number(r["p95_latency_sec"])}', r['parse_failure_samples'], r['token_cap_samples'], number(r['peak_cuda_allocated_bytes']/1024**3)) for r in quality])
    body += '<h2>3. So sánh từng câu với A</h2>'+render_table(['Mode', 'Paired N', 'Gained/Lost', 'Δ accuracy (pp)', 'Paired bootstrap 95% CI', 'McNemar p', 'Latency ratio B or D / A'],
               [(m, v['paired_samples'], f'{v["gained_correct"]}/{v["lost_correct"]}', number(v['accuracy_difference_percentage_points']), str(v['paired_bootstrap_95_difference_pp']), number(v['mcnemar_exact_two_sided_p']), number(v['latency_ratio_vs_original'])) for m, v in paired.items() if v])
    body += '<p>Chỉ so sánh các câu trùng nhau trong prefix chung. Ratio &gt; 1 nghĩa là chậm hơn A. Latency sinh tự do còn phụ thuộc độ dài câu trả lời.</p>'
    body += '<h2>4. Phép đo A/B/C cùng workload</h2><p>'+str(config['replay_samples'])+' câu đầu, '+str(config['replay_repeats'])+' lần lặp/câu, thứ tự mode luân phiên; cùng prompt, latent vectors và token reference, tối đa '+str(config.get('replay_max_decode_steps',128))+' token đầu ra/câu. Nếu reference kết thúc sớm, cả ba mode dùng cùng số token thực tế. Replay không chấm accuracy; không sampling, không thu hidden states, chỉ tính logits vị trí cuối trong mọi mode.</p>'
    body += render_table(['Mode', 'Cases / Measurements', 'Mean sec', 'P95 case mean sec', 'Forward input positions', 'Peak KV MiB', 'Peak allocated GiB'],
                         [(r['mode'], f'{r["cases"]}/{r["measurements"]}', number(r['mean_latency_sec']), number(r['p95_case_mean_sec']), number(r['mean_forward_input_positions']), number(r['peak_kv_bytes']/1024**2), number(r['peak_cuda_allocated_bytes']/1024**3)) for r in replay_summary])
    body += render_table(['Comparison', 'Paired cases', 'Latency ratio / A', '95% paired bootstrap CI'],
                         [(m, r['paired_cases'], number(r['latency_ratio_vs_original']), str(r['paired_case_bootstrap_95_ratio'])) for m, r in replay_comparisons.items()])
    body += '<h2>5. Kiểm chứng và giới hạn</h2><p>So với lần chạy LatentMAS toàn bộ benchmark trước: '+str(agreement['exact_raw_answer_matches'])+'/'+str(n)+' raw answers giống hệt.</p><pre>'+html.escape(json.dumps(validation, ensure_ascii=False, indent=2))+'</pre><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in result['limitations'])+'</ul>'
    body += '<h2>6. Tệp kết quả</h2><p>summary.json; quality_summary.csv; paired_quality.csv; replay_summary.csv; paired_replay.csv; answer_comparison.csv. Raw answers + agent traces: ../quality/&lt;mode&gt;/predictions.jsonl. Logs: ../logs/. Kế hoạch: ../PLAN_VI.html.</p>'
    (output/'REPORT_VI.html').write_text(page('KV-cache ablation — thống kê và đánh giá', body))
    brief_report(root, config, result, rows)
    print(json.dumps({'report': str(output/'REPORT_VI.html'), 'all_complete': complete, 'quality_samples': {m: len(rs) for m, rs in rows.items()}, 'replay_measurements': len(replay_rows)}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--full-benchmark-dir', type=Path)
    args = parser.parse_args()
    if args.full_benchmark_dir:
        full_benchmark(args.full_benchmark_dir)
    if args.run_dir:
        summarize(args.run_dir)


if __name__ == '__main__':
    main()
