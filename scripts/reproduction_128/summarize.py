import json
from pathlib import Path

root = Path(__file__).resolve().parent
methods = ['baseline', 'text_mas', 'latent_mas']
metrics = {m: json.loads((root/'results'/m/'metrics.json').read_text()) for m in methods}
rows = {m: [json.loads(s) for s in (root/'results'/m/'predictions.jsonl').read_text().splitlines()] for m in methods}
assert all([r['question_sha256'] for r in rows[m]] == [r['question_sha256'] for r in rows['baseline']] for m in methods)
lines = ['# Kiểm tra repo LatentMAS gốc — ARC-Challenge, 128 mẫu', '',
         'Commit: `9a9e4d331eb11430bd9e64754c6b252b06d73031`. Qwen3-4B; HF; sequential; seed 42.',
         'LatentMAS: 40 latent steps và realignment. Tất cả arm: 2048 max new tokens, temperature 0.6, top-p 0.95, batch size 1.', '',
         '| Method | Đúng/128 | Accuracy | Wilson 95% CI | Output tokens (có EOS) | Inference giây | Cap / parse lỗi |',
         '|---|---:|---:|---:|---:|---:|---:|']
for m in methods:
    x=metrics[m]; lo,hi=x['wilson_95_interval']
    lines.append(f"| {m} | {x['correct']}/128 | {x['accuracy']:.1%} | [{lo:.1%}, {hi:.1%}] | {x['output_tokens_including_eos']} | {x['inference_wall_sec']:.1f} | {x['token_cap_samples']} / {x['parse_failure_samples']} |")
lines += ['', '## So sánh ghép cặp']
for m in ['baseline','text_mas']:
    wins=sum(a['correct'] and not b['correct'] for a,b in zip(rows['latent_mas'],rows[m]))
    losses=sum(b['correct'] and not a['correct'] for a,b in zip(rows['latent_mas'],rows[m]))
    x,y=metrics['latent_mas'],metrics[m]
    lines.append(f"- LatentMAS so với {m}: sửa đúng {wins} câu, làm sai {losses} câu; chênh {(x['accuracy']-y['accuracy'])*100:+.2f} điểm phần trăm. Tỉ lệ thời gian {y['inference_wall_sec']/x['inference_wall_sec']:.2f}×, giảm output token {(1-x['output_tokens_including_eos']/y['output_tokens_including_eos'])*100:.1f}%.")
lines += ['', '## Giới hạn diễn giải',
          '- Đây là 128 câu đầu của test split, một seed và cấu hình cố định. Khoảng Wilson chỉ mang tính mô tả; tập này không phải mẫu ngẫu nhiên của toàn benchmark.',
          '- Paper v3 Table 1 báo cáo ARC-C Qwen3-4B sequential: Single 89.2%, TextMAS 90.0%, LatentMAS 92.3%; đó là kết quả khác cỡ tập, có tuning và trung bình ba runs.',
          '- Không có cấu hình tối ưu riêng ARC-C/Qwen3-4B được xác minh ở đây; 40 steps là lựa chọn trước khi chạy trong grid của paper. Không chọn cấu hình bằng kết quả test.',
          '- GPU, dtype support, package versions, revision model, câu hỏi và raw outputs được giữ trong thư mục run. Không so trực tiếp tốc độ tuyệt đối với 8 A100-80G của paper.',
          '- Token ở đây đo các token mới thực sự được generate, có EOS; không cộng latent slots vào output text tokens. Latent work đã nằm trong thời gian inference.',
          '- Source inference, prompt, answer parser và scoring của upstream được giữ nguyên. Observer chỉ lưu outputs, đo thời gian và độ dài token; không sửa đáp án khi upstream chấm sai.',
          '- Chỉ kết luận khả năng chạy và mức độ phù hợp trên pilot; không chứng minh toàn bộ codebase đúng hay tái lập đầy đủ paper.', '',
          'Nguồn: https://arxiv.org/html/2511.20639v3 ; https://github.com/Gen-Verse/LatentMAS/tree/9a9e4d331eb11430bd9e64754c6b252b06d73031']
(root/'REPORT_VI.md').write_text('\n'.join(lines)+'\n')
(root/'summary.json').write_text(json.dumps(metrics,indent=2))
