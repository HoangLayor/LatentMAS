#!/usr/bin/env python3
"""Interpret a completed ablation without modifying measurements or frozen code."""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path

from summarize import atomic, csv_write, page, read_rows, render_table


def percent(value):
    return str((Decimal(str(value))*100).quantize(Decimal('.01'), rounding=ROUND_HALF_UP))+'%'


def report(root):
    root = root.resolve()
    config = json.loads((root/'config.json').read_text())
    summary = json.loads((root/'report/summary.json').read_text())
    target = config['expected_samples']
    if target != 256:
        raise ValueError('The interpretation in this report is specific to the completed 256-sample experiment.')
    modes = config['quality_modes']
    manifest = json.loads((root/'submission/expected_samples.json').read_text())
    rows = {m: read_rows(root/'quality'/m/'predictions.jsonl') for m in modes}
    if not summary['all_complete'] or summary['failed'] or not (root/'DONE').exists():
        raise ValueError('This report requires a completed, successful experiment.')
    for mode, rs in rows.items():
        if len(rs) != target or [r['sample_index'] for r in rs] != list(range(target)):
            raise ValueError('Incomplete or non-contiguous predictions: '+mode)
        for r, expected in zip(rs, manifest[:target]):
            if (r['question_sha256'] != expected['question_sha256'] or r['gold'] != expected['gold']
                    or hashlib.sha256(r['question'].encode()).hexdigest() != r['question_sha256']):
                raise ValueError('Prediction differs from manifest: '+mode)
    for name, expected in config['source_file_sha256'].items():
        if hashlib.sha256((Path(config['source_dir'])/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Original source changed: '+name)
    if config.get('resume_from'):
        source = Path(config['resume_from'])
        for mode, count in config['reused_quality_samples'].items():
            new = (root/'quality'/mode/'predictions.jsonl').read_bytes().splitlines(keepends=True)[:count]
            old = (source/'quality'/mode/'predictions.jsonl').read_bytes().splitlines(keepends=True)[:count]
            if new != old:
                raise ValueError('Imported prefix changed: '+mode)
        if (root/'replay/measurements.jsonl').read_bytes() != (source/'replay/measurements.jsonl').read_bytes():
            raise ValueError('Reused replay changed.')
    errors, blocks, transitions = [], [], []
    for mode, rs in rows.items():
        invalid = sum(r['prediction'] not in ('a','b','c','d') for r in rs)
        wrong_letter = sum(not r['correct'] and r['prediction'] in ('a','b','c','d') for r in rs)
        correct = sum(bool(r['correct']) for r in rs)
        if correct+invalid+wrong_letter != target:
            raise ValueError('Error decomposition is inconsistent.')
        errors.append({'mode':mode, 'correct':correct, 'wrong_letter':wrong_letter,
                       'unparsed_answer':invalid, 'total_wrong':invalid+wrong_letter})
        for start, end in ((0,min(128,target)),(128,target)):
            if end <= start:
                continue
            block = rs[start:end]
            blocks.append({'mode':mode, 'first_sample_1_based':start+1, 'last_sample_1_based':end,
                           'samples':len(block), 'correct':sum(r['correct'] for r in block),
                           'accuracy':sum(r['correct'] for r in block)/len(block)})
        if mode == 'original':
            continue
        gained = [(a,b) for a,b in zip(rows['original'],rs) if not a['correct'] and b['correct']]
        lost = [(a,b) for a,b in zip(rows['original'],rs) if a['correct'] and not b['correct']]
        transitions.append({'mode':mode, 'gained_correct':len(gained), 'lost_correct':len(lost),
                            'gained_from_original_unparsed':sum(a['prediction'] not in ('a','b','c','d') for a,b in gained),
                            'lost_to_candidate_unparsed':sum(b['prediction'] not in ('a','b','c','d') for a,b in lost)})
    out = root/'report'
    audit = {'generated_at_utc':datetime.now(timezone.utc).isoformat(),
             'all_complete':True, 'samples_per_quality_mode':target, 'error_breakdown':errors,
             'disjoint_blocks':blocks, 'paired_transitions':transitions,
             'checks':{'dataset_alignment':True,'baseline_source_unchanged':True,
                       'imported_prefixes_unchanged':True,'replay_unchanged':True},
             'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    atomic(out/'final_analysis.json',audit)
    csv_write(out/'error_breakdown.csv',errors)
    csv_write(out/'disjoint_blocks.csv',blocks)
    csv_write(out/'paired_error_transitions.csv',transitions)
    labels = {'original':'A · Gốc','rebuild_handoff':'B · Dựng lại KV',
              'no_communication':'D · Bỏ giao tiếp','full_recompute':'C · Không KV'}
    completed = datetime.fromisoformat(json.loads((root/'DONE').read_text())['at_utc']).astimezone(timezone(timedelta(hours=7)))
    body = '<p><strong>Đã hoàn thành '+str(target)+' câu/cấu hình.</strong> Kết thúc '+completed.strftime('%H:%M ngày %d/%m/%Y')+' (giờ Việt Nam). Job GPU 4900533: 2 giờ 26 phút 44 giây; job thống kê 4900534 hoàn thành.</p>'
    body += '<h2>1. Thiết kế</h2><p>ARC-Challenge test, '+str(target)+' câu đầu; Qwen3-4B BF16, 4 agent tuần tự, 40 latent steps/agent trung gian, seed 42, batch 1, V100 32GB. <strong>A</strong> giữ KV; <strong>B</strong> dựng lại KV từ đầy đủ lịch sử khi chuyển agent; <strong>D</strong> xóa KV và lịch sử trước mỗi agent. <strong>C</strong> tính lại toàn bộ prefix mỗi bước, chỉ dùng để đo tốc độ. Repo gốc không đổi; 256/256 raw answers của A trùng baseline LatentMAS trước đó.</p>'
    table = []
    for r in summary['quality']:
        mode = r['mode']
        pilot = rows[mode][:128]
        paired = summary['paired_quality'].get(mode)
        table.append((labels[mode],f'{sum(x["correct"] for x in pilot)}/{len(pilot)}',
                      f'{r["correct"]}/{target}',percent(r['accuracy']),
                      f'{paired["accuracy_difference_percentage_points"]:+.2f}' if paired else '0',
                      ' đến '.join(f'{x:+.2f}' for x in paired['paired_bootstrap_95_difference_pp']) if paired else 'Mốc',
                      f'{paired["mcnemar_exact_two_sided_p"]:.3f}' if paired else '—'))
    body += '<h2>2. Độ chính xác</h2>'+render_table(['Cấu hình','Đúng/128','Đúng/'+str(target),'Accuracy','Δ so với A (điểm %)','95% CI của Δ','McNemar p'],table)
    body += '<p><strong>Nhận định:</strong> B thấp hơn A 2,73 điểm phần trăm; D cao hơn A 2,73 điểm. Cả hai khoảng tin cậy đều chứa 0, p &gt; 0,05: chưa đủ bằng chứng xác lập khác biệt. Kết quả B giảm rõ trên 128 câu không còn đạt ngưỡng ý nghĩa thống kê khi mở rộng lên 256; đây không phải hai lần kiểm chứng độc lập.</p>'
    body += '<h2>3. Lỗi đầu ra và sự thay đổi theo tập câu</h2>'+render_table(['Cấu hình','Sai tổng cộng','Chọn sai A–D','Không trích được A–D'],[(labels[r['mode']],r['total_wrong'],r['wrong_letter'],r['unparsed_answer']) for r in errors])
    body += '<p>Cả ba đều có 19 câu chọn sai; chênh lệch tổng số lỗi đi kèm chênh lệch lỗi trích đáp án. Các câu sai không nhất thiết trùng nhau. Trong 14 câu D sửa đúng so với A, có 8 câu A không trích được đáp án; D cũng làm sai 7 câu A đúng. Vì vậy chưa thể kết luận D suy luận tốt hơn.</p><p>Ở riêng 128 câu bổ sung, A/B/D đúng 109/111/118 câu. B chuyển từ thấp hơn A sang nhỉnh hơn A trong khối này, cho thấy kết quả nhạy với tập câu. B giữ toàn bộ lịch sử nhưng BF16 và sampling có thể khuếch đại sai khác; đối chứng FP32 đã đạt sai số tương đối dưới 10⁻⁴.</p>'
    body += '<h2>4. Hiệu năng suy luận</h2><p>Replay <strong>16 câu × 3 lần</strong>, giữ cùng prompt, latent vectors và token đầu ra, tối đa 128 token. Đây là phép đo đã hoàn tất trước đó và được dùng lại, không phải replay 256 câu. C không được chấm accuracy.</p>'
    timing = []
    for r in summary['normalized_replay']:
        paired = summary['paired_replay'].get(r['mode'])
        timing.append((labels[r['mode']],f'{r["mean_latency_sec"]:.2f}',
                       f'{paired["latency_ratio_vs_original"]:.2f}×' if paired else '1,00×',
                       ' – '.join(f'{x:.2f}×' for x in paired['paired_case_bootstrap_95_ratio']) if paired else 'Mốc',
                       f'{r["peak_cuda_allocated_bytes"]/1024**3:.2f}'))
    body += render_table(['Cấu hình','Giây/câu','Thời gian / A','95% CI','Peak allocated GPU (GiB)'],timing)
    body += '<p><strong>KV-cache giảm rõ thời gian tính toán:</strong> bỏ hoàn toàn KV làm thời gian tăng 7,04 lần; dựng lại KV tại handoff tăng khoảng 5,2%. C không lưu KV nhưng peak allocated GPU vẫn cao hơn A trong workload này. Thời gian sinh tự do nối từ nhiều allocation và có độ dài output khác nhau nên không dùng để quy riêng tác động của KV.</p>'
    body += '<h2>5. Kết luận</h2><p>Đã có bằng chứng về lợi ích tốc độ của KV-cache trên replay. Chưa có bằng chứng vững về lợi ích accuracy của việc truyền latent giữa agent trên 256 câu. Bước kiểm chứng phù hợp là chạy nhiều seed trên cùng subset và theo dõi riêng lỗi định dạng; chưa cần mở rộng toàn benchmark.</p><p><small>Giới hạn: một benchmark, một seed, prefix không lấy mẫu ngẫu nhiên; 128 câu nằm trong tập 256. Bootstrap ghép cặp 2000 lần, đơn vị replay là câu hỏi; McNemar mang tính thăm dò, chưa hiệu chỉnh nhiều phép thử.</small></p>'
    body += '<p><a href="REPORT_VI.html">Thống kê đầy đủ</a> · <a href="answer_comparison.csv">Đối chiếu từng câu</a> · <a href="error_breakdown.csv">Phân loại lỗi</a> · <a href="final_analysis.json">Kiểm chứng dữ liệu</a></p>'
    (out/'FINAL_VI.html').write_text(page('Kết quả KV-cache ablation · 256 mẫu',body))
    print(json.dumps({'report':str(out/'FINAL_VI.html'),'all_complete':True,'errors':errors,'paired_transitions':transitions},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    args = parser.parse_args()
    report(args.run_dir)
