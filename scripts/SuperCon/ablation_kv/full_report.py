"""Stdlib-only full-benchmark report, including partial/failed runs."""
import argparse
import json
from pathlib import Path
import statistics

from summarize import atomic, bootstrap_ratio, csv_write, paired_quality, quality_summary, quantile
from full_benchmark import NATIVE_FIELDS, QUALITY, REPLAY, lock, now, quality_rows, read_rows, shard_indices, validate_replay_case


def holm(values):
    result, floor = {}, 0.
    ordered = sorted(values, key=values.get)
    for position, name in enumerate(ordered):
        floor = max(floor, min(1., values[name]*(len(ordered)-position)))
        result[name] = floor
    return result


def collect(root, config):
    manifest = json.loads((root/'submission/expected_samples.json').read_text())
    rows = {mode:quality_rows(root,mode,manifest) for mode in QUALITY}
    qualities = [quality_summary(mode,rows[mode],config['expected_samples']) for mode in QUALITY]
    common = min(map(len,rows.values()))
    comparisons = {mode:paired_quality(rows['original'][:common],rows[mode][:common]) for mode in QUALITY[1:]} if common else {}
    corrected = holm({mode:v['mcnemar_exact_two_sided_p'] for mode,v in comparisons.items()})
    for mode,value in corrected.items():
        comparisons[mode]['mcnemar_holm_p'] = value
    replay_rows, cases, shards = [], {}, []
    for task in range(config['replay_shards']):
        folder = root/'replay_shards'/f'{task:03d}'
        assigned = shard_indices(config['expected_samples'],config['replay_shards'],task)
        present = []
        for path in sorted((folder/'cases').glob('*.json')):
            index = int(path.stem)
            if index not in assigned or index in cases:
                raise ValueError('Wrong or duplicate replay shard assignment')
            entries = json.loads(path.read_text())
            validate_replay_case(entries,index,config,manifest[index]['question_sha256'])
            present.append(index)
            cases[index] = entries
            replay_rows.extend(entries)
        shards.append({'task':task,'cases':len(present),'expected':len(assigned),
                       'complete':len(present)==len(assigned) and (folder/'DONE').exists()})
    performance, paired = [], {}
    for mode in REPLAY:
        means = {i:statistics.mean(r['inference_wall_sec'] for r in entries if r['mode']==mode) for i,entries in cases.items()}
        selected = [r for r in replay_rows if r['mode']==mode]
        performance.append({'mode':mode,'cases':len(means),'measurements':len(selected),
                            'mean_seconds':statistics.mean(means.values()) if means else None,
                            'p50_case_mean_seconds':quantile(list(means.values()),.5),
                            'p95_case_mean_seconds':quantile(list(means.values()),.95),
                            'peak_kv_bytes':max((r['peak_kv_bytes'] for r in selected),default=0),
                            'peak_allocated_bytes':max((r['peak_cuda_allocated_bytes'] for r in selected),default=0),
                            'mean_input_positions':statistics.mean(sum(x['input_positions'] for x in r['forward_stats'].values()) for r in selected) if selected else None})
        if mode != 'original' and cases:
            indices = sorted(cases)
            a = [statistics.mean(r['inference_wall_sec'] for r in cases[i] if r['mode']=='original') for i in indices]
            b = [means[i] for i in indices]
            paired[mode] = {'paired_cases':len(indices),'ratio_vs_original':sum(b)/sum(a),
                            'paired_question_bootstrap95':bootstrap_ratio(a,b)}
    native = read_rows(Path(config['reference_full_benchmark'])/'results/latent_mas/predictions.jsonl')
    agreement = {'compared':len(rows['original']), 'all_fields_equal':sum(all(row[k]==native[i][k] for k in NATIVE_FIELDS) for i,row in enumerate(rows['original']))}
    validation = []
    for index in config['validation_indices']:
        folder = root/'validation_anchors'/f'{index:04d}'/'validation'
        path = folder/'validation.json'
        entry = json.loads(path.read_text()) if path.exists() else None
        valid = bool(entry and (folder/'DONE').exists() and all(entry['native_fields_equal'].values())
                     and all(v['passed'] for v in entry['numeric_replay_fp32'].values())
                     and all(v['top1_agreement']>=config['validation_top1_agreement_min'] for v in entry['numeric_replay_bf16'].values()))
        validation.append({'sample_index':index,'passed':valid,'details':entry})
    all_complete = (all(v['passed'] for v in validation) and (root/'validation/DONE').exists()
                    and all(r['complete'] and (root/'quality'/r['mode']/'DONE').exists() for r in qualities)
                    and all(s['complete'] for s in shards)
                    and agreement['compared']==config['expected_samples']==agreement['all_fields_equal'])
    return {'updated_at_utc':now(),'all_complete':all_complete,'expected_samples':config['expected_samples'],
            'quality':qualities,'paired_quality':comparisons,'paired_quality_samples':common,
            'performance':performance,'paired_replay':paired,'replay_cases':len(cases),
            'replay_measurements':len(replay_rows),'shards':shards,'native_agreement':agreement,
            'validation':validation,'statistics':{'bootstrap_repeats':2000,
              'accuracy':'Wilson 95%; paired exact McNemar; Holm correction over B–A and D–A',
              'performance':'paired question bootstrap after averaging repeats; each A/B/C set measured on same GPU'},
            'limitations':['One benchmark and seed42; full dataset coverage does not replace multiple seeds.',
              'Quality timings span historical and new allocations; only fresh fixed-work replay attributes cache cost.',
              'C uses original latent vectors and teacher-forced original tokens; no C accuracy.',
              'B retains history; BF16 rounding and sampling may change answers.']}, rows, replay_rows


def report(root):
    root = Path(root).resolve()
    config = json.loads((root/'config.json').read_text())
    with lock(root/'report/report.lock'):
        result, rows, replay_rows = collect(root,config)
        output = root/'report'
        atomic(output/'summary.json',result)
        csv_write(output/'quality_summary.csv',result['quality'])
        csv_write(output/'paired_quality.csv',[{'mode':m,**v} for m,v in result['paired_quality'].items()])
        csv_write(output/'replay_summary.csv',result['performance'])
        csv_write(output/'paired_replay.csv',[{'mode':m,**v} for m,v in result['paired_replay'].items()])
        csv_write(output/'answer_comparison.csv',[{'sample_index':i,'question':rows['original'][i]['question'],
                  'gold':rows['original'][i]['gold'],**{m+'_prediction':rows[m][i]['prediction'] for m in QUALITY if len(rows[m])>i},
                  **{m+'_correct':rows[m][i]['correct'] for m in QUALITY if len(rows[m])>i}}
                  for i in range(len(rows['original']))])
        for mode in QUALITY:
            dest=root/'quality'/mode/'predictions.jsonl'
            temp=dest.with_suffix('.jsonl.tmp')
            temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows[mode]))
            temp.replace(dest)
        temp=output/'replay_measurements.jsonl.tmp'
        temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in replay_rows))
        temp.replace(output/'replay_measurements.jsonl')
        status='HOÀN TẤT' if result['all_complete'] else 'CHƯA ĐỦ KẾT QUẢ'
        text=['# KV ablation — toàn bộ ARC-Challenge','',f"**{status}**. Cập nhật UTC: {result['updated_at_utc']}.",'',
              '## Setting','',
              'Qwen3-4B BF16, HF, 1.172 câu test theo thứ tự gốc; seed42, batch1, sequential, 40 latent steps × 3 agent, realignment bật, thinking tắt; temperature 0,6, top-p 0,95, tối đa 2.048 token. GPU V100 32GB, PyTorch 2.7.1+cu118, Transformers 4.55.4. Source/weights/prompt/parser baseline không đổi. Revision và hash trong config.json.','',
              'A giữ KV; B xóa KV tại handoff rồi dựng lại toàn bộ embeddings; D xóa KV và lịch sử giữa agent. C tính toàn bộ prefix mỗi forward, use_cache=False, chỉ dùng trong replay.','',
              f"Tái sử dụng A={config['imported']['original']['rows']}, B={config['imported']['rebuild_handoff']['rows']}, D={config['imported']['no_communication']['rows']} câu đã kiểm chứng. Không trộn replay 16 câu cũ vào phép đo mới.",'',
              '## Accuracy và lỗi','',
              '| Setting | Số câu / 1172 | Đúng | Accuracy | Parser failures | Token caps |',
              '|---|---:|---:|---:|---:|---:|']
        for r in result['quality']:
            accuracy=f"{r['accuracy']*100:.2f}%" if r['accuracy'] is not None else '—'
            text.append(f"| {r['mode']} | {r['samples']} | {r['correct']} | {accuracy} | {r['parse_failure_samples']} | {r['token_cap_samples']} |")
        text += ['',f"So sánh ghép cặp hiện có {result['paired_quality_samples']} câu chung; chỉ kết luận toàn tập khi đủ 1.172.",'',
                 '| So với A | Δ accuracy (điểm %) | CI 95% | Tăng / giảm | McNemar p | Holm p |',
                 '|---|---:|---|---:|---:|---:|']
        for mode,r in result['paired_quality'].items():
            lo,hi=r['paired_bootstrap_95_difference_pp']
            text.append(f"| {mode} | {r['accuracy_difference_percentage_points']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {r['gained_correct']} / {r['lost_correct']} | {r['mcnemar_exact_two_sided_p']:.4g} | {r['mcnemar_holm_p']:.4g} |")
        text += ['', '## Hiệu năng cùng workload','',
                 f"Đã có {result['replay_cases']}/1172 câu, {result['replay_measurements']}/{1172*config['replay_repeats']*3} phép đo. Mỗi câu × {config['replay_repeats']} lần × A/B/C, cùng embeddings/latent vectors/token A, tối đa {config['replay_max_decode_steps']} token hoặc độ dài thật nếu ngắn hơn. Thứ tự mode luân phiên; warmup, load, tạo tape và copy vào GPU nằm ngoài timing. Mỗi bộ A/B/C đo trong cùng allocation/GPU; chỉ tổng hợp sau khi kiểm tra khối lượng bằng nhau.",'',
                 '| Setting | Câu | Giây/câu | Tỷ lệ / A | Peak KV MiB | Peak allocated GiB |',
                 '|---|---:|---:|---:|---:|---:|']
        for r in result['performance']:
            seconds=f"{r['mean_seconds']:.3f}" if r['mean_seconds'] is not None else '—'
            ratio=f"{result['paired_replay'][r['mode']]['ratio_vs_original']:.3f}×" if r['mode'] in result['paired_replay'] else ('1×' if r['cases'] else '—')
            text.append(f"| {r['mode']} | {r['cases']} | {seconds} | {ratio} | {r['peak_kv_bytes']/2**20:.2f} | {r['peak_allocated_bytes']/2**30:.2f} |")
        for mode,r in result['paired_replay'].items():
            lo,hi=r['paired_question_bootstrap95']
            text.append(f"\n{mode}: tỷ lệ thời gian {r['ratio_vs_original']:.3f}×, CI 95% [{lo:.3f}, {hi:.3f}].")
        text += ['', '## Kiểm chứng và giới hạn','',
                 f"A khớp toàn bộ trường nội dung với native full benchmark: {result['native_agreement']['all_fields_equal']}/{result['native_agreement']['compared']} câu đã có. Fresh validation tại index 0, 585, 1171: {sum(v['passed'] for v in result['validation'])}/3 đạt.",'',
                 'Kiểm tra native output/trace, logits BF16 và đối chứng FP32 trước khi chạy. FP32 relative L2 ≤ 1e-4; BF16 L2 công bố riêng và top1 agreement ≥85% ở checkpoint. Mọi sinh tự do/replay vẫn BF16.','']
        text += ['- '+x for x in result['limitations']]
        text += ['', 'Dữ liệu: quality_summary.csv, paired_quality.csv, replay_summary.csv, paired_replay.csv, answer_comparison.csv và summary.json. Raw answers ở ../quality/; từng phép replay ở ../replay_shards/*/cases/. Jobs và log ở ../submission/.','']
        (output/'REPORT_VI.md').write_text('\n'.join(text))
        if result['all_complete']:
            atomic(root/'DONE',{'at_utc':now(),'quality_samples':1172,'replay_samples':1172})
        print(json.dumps({'run_dir':str(root),'all_complete':result['all_complete'],'quality':{m:len(r) for m,r in rows.items()},
                          'replay_cases':result['replay_cases']},ensure_ascii=False),flush=True)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
