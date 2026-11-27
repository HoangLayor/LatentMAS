"""Summarize matched C2C quality and fixed-token replay measurements."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics


def mcnemar(gained, lost):
    total = gained + lost
    return min(1., 2 * sum(math.comb(total, i) for i in range(min(gained, lost)+1)) / 2**total) if total else 1.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    args = ap.parse_args()
    root = args.root
    records = json.loads((root/'records.json').read_text())
    replay = json.loads((root/'replay.json').read_text())
    manifest = json.loads((root/'manifest.json').read_text())
    samples = json.loads((root/'samples.json').read_text())
    baseline = {r['sample_index']: r for r in records if r['mode'] == 'original'}
    expected = manifest['samples']
    complete = (root/'DONE').is_file() and len(baseline) == expected
    results = []
    for mode in ('original', 'int8', 'int4'):
        rows = [r for r in records if r['mode'] == mode]
        if len(rows) != expected or len({r['sample_index'] for r in rows}) != expected:
            raise ValueError(f'Incomplete quality rows: {mode}')
        for r in rows:
            assert r['gold'] == baseline[r['sample_index']]['gold']
        gains = sum(r['correct'] and not baseline[r['sample_index']]['correct'] for r in rows)
        losses = sum(not r['correct'] and baseline[r['sample_index']]['correct'] for r in rows)
        measures = [m for r in rows for m in r['communication']]
        means = []
        base_means = []
        for index in sorted(baseline):
            a = [r for r in replay if r['mode'] == mode and r['sample_index'] == index]
            b = [r for r in replay if r['mode'] == 'original' and r['sample_index'] == index]
            if len(a) != manifest['replay']['repeats'] or len(b) != len(a):
                raise ValueError('Incomplete fixed-work replay')
            means.append(statistics.mean(r['seconds'] for r in a))
            base_means.append(statistics.mean(r['seconds'] for r in b))
        ratio = sum(means) / sum(base_means)
        rng = random.Random(42)
        boot = []
        for _ in range(2000):
            ids = rng.choices(range(len(means)), k=len(means))
            boot.append(sum(means[i] for i in ids) / sum(base_means[i] for i in ids))
        boot.sort()
        result = {'mode': mode, 'samples': len(rows), 'correct': sum(r['correct'] for r in rows),
                  'accuracy': sum(r['correct'] for r in rows)/len(rows),
                  'parser_failures': sum(r['prediction'] is None for r in rows),
                  'gained': gains, 'lost': losses, 'mcnemar_p': mcnemar(gains, losses),
                  'answer_changes': sum(r['prediction'] != baseline[r['sample_index']]['prediction'] for r in rows),
                  'wire_ratio': sum(m['wire_bytes'] for m in measures)/sum(m['original_kv_bytes'] for m in measures),
                  'wire_bytes_mean': statistics.mean(m['wire_bytes'] for m in measures),
                  'encode_decode_ms_mean': statistics.mean(m['encode_sec']+m['decode_sec'] for m in measures)*1000,
                  'fixed_work_seconds_mean': statistics.mean(means),
                  'fixed_work_ratio': ratio, 'fixed_work_ratio_bootstrap95': [boot[49], boot[1949]],
                  'peak_allocated_bytes': max(r['peak_allocated_bytes'] for r in replay if r['mode'] == mode)}
        results.append(result)
    profile = json.loads((root/'projector_profile.json').read_text())
    profile_summary = []
    for mode in ('int8','int4'):
        for kind in ('key','value'):
            rows = [p for p in profile if p['mode'] == mode and p['tensor'] == kind]
            profile_summary.append({'mode': mode, 'tensor': kind,
                                    'source_relative_l2_median': statistics.median(p['source_relative_l2'] for p in rows),
                                    'projected_relative_l2_median': statistics.median(p['projected_relative_l2'] for p in rows)})
    summary = {'complete': complete, 'quality': results, 'projector_profile_first_sample': profile_summary,
               'native_baseline_tokens_match': manifest['native_baseline_tokens_match']}
    (root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    with (root/'quality.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    text = ['# C2C: INT8/INT4 trước projector', '',
            f"Trạng thái: {'hoàn tất' if complete else 'chưa hoàn tất'}. {expected} câu hợp lệ đầu tiên, MMLU-Redux 2.0 / nutrition; một seed, batch 1.", '',
            '## Cấu hình và can thiệp', '',
            'Giữ receiver Qwen3-0.6B, sharer Qwen2.5-0.5B-Instruct và 28 projector đã huấn luyện chính thức. BF16, greedy, tối đa 64 token, thinking tắt, include_response=False. Prompt, parser, correction nhãn và cách dùng input IDs theo upstream. Revision model, checkpoint, dataset và SHA256 ghi trong manifest.json.', '',
            'Lượng tử toàn bộ 24 layer cache của sharer một lần sau prefill, giải nén về BF16 trước khi projector sử dụng. INT8 hoặc INT4 thực sự đóng gói, group 32, scale BF16. Không sửa source upstream; baseline có hook quan sát khớp token với chạy native trên câu kiểm tra. OBF và codec theo latent tạm hoãn theo phạm vi đã thống nhất.', '',
            '## Chất lượng và chi phí', '',
            '| Setting | Đúng | Accuracy | Đổi đáp án | Tăng / giảm | Payload / BF16 | Codec ms | Replay / BF16 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        text.append(f"| {r['mode']} | {r['correct']}/{r['samples']} | {100*r['accuracy']:.2f}% | {r['answer_changes']} | {r['gained']} / {r['lost']} | {100*r['wire_ratio']:.2f}% | {r['encode_decode_ms_mean']:.2f} | {r['fixed_work_ratio']:.3f}× |")
    text += ['', 'Payload INT gồm tensor đóng gói, scale và header thực; mẫu số BF16 là byte tensor KV. Đo round-trip trên cùng L40S, chưa có truyền mạng. Cache resident vẫn BF16. Codec ms là encode + decode mỗi handoff.', '',
             f"Replay dùng đúng chuỗi token của BF16 cho cả ba mode, {manifest['replay']['repeats']} lần/câu, luân phiên thứ tự mode. Đồng bộ GPU trước/sau đo; không tính load model, tokenization hoặc profile vào replay. Chỉ số >1 nghĩa là chậm hơn BF16.", '',
             'Bootstrap ghép cặp 95% theo câu (sau trung bình các lần lặp):']
    for r in results[1:]:
        low, high = r['fixed_work_ratio_bootstrap95']
        text.append(f"- {r['mode']}: replay {r['fixed_work_ratio']:.3f}× [{low:.3f}, {high:.3f}]; McNemar accuracy p={r['mcnemar_p']:.4f}.")
    text += ['', '## Sai số qua projector', '',
             'Chẩn đoán trên câu đầu, cùng input target cho đối chứng BF16 và cache lượng tử; không dùng phép đo này trong replay. Median relative L2 trên 28 projector:', '',
             '| Mode | Tensor | Trước projector | Sau projector |', '|---|---|---:|---:|']
    for p in profile_summary:
        text.append(f"| {p['mode']} | {p['tensor']} | {p['source_relative_l2_median']:.5f} | {p['projected_relative_l2_median']:.5f} |")
    text += ['', '## Các sample đổi đáp án', '']
    for mode in ('int8','int4'):
        for r in records:
            if r['mode'] != mode: continue
            b = baseline[r['sample_index']]
            if b['prediction'] != r['prediction']:
                sample = samples[r['sample_index']]
                text.append(f"- {mode}, dataset row {r['dataset_index']}, gold {r['gold']}: BF16 {b['prediction']} → {r['prediction']}. {sample['question'][:180]}")
    text += ['', '## Đánh giá', '',
             'INT8/INT4 tích hợp được tại ranh giới sharer → projector và giảm byte payload. Chỉ xem là có lợi về tốc độ khi tổng encode + truyền + decode thấp hơn truyền BF16; replay ở đây đo riêng chi phí trong cùng GPU. Cần đo mạng thật và tối ưu kernel trước khi kết luận tăng tốc giao tiếp.', '',
             'Pilot nhỏ ở một môn, lấy theo thứ tự, không đại diện toàn MMLU và không xác nhận accuracy trong paper. Không kết luận tương đương chất lượng từ cùng accuracy hoặc p-value lớn. Kết quả lượng tử này là kiểm tra INT8/INT4 dùng chung, không phải tái lập đầy đủ Q-KVComm hoặc PolyKV trên C2C. Chi tiết đáp án và token ở records.json; phép đo thô ở replay.json; source/projection error ở projector_profile.json.', '']
    (root/'REPORT_VI.md').write_text('\n'.join(text))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
