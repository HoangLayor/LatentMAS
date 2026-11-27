# Kiểm tra repo LatentMAS gốc — ARC-Challenge, 128 mẫu

Commit: `9a9e4d331eb11430bd9e64754c6b252b06d73031`. Qwen3-4B; HF; sequential; seed 42.
LatentMAS: 40 latent steps và realignment. Tất cả arm: 2048 max new tokens, temperature 0.6, top-p 0.95, batch size 1.

| Method | Đúng/128 | Accuracy | Wilson 95% CI | Output tokens (có EOS) | Inference giây | Cap / parse lỗi |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 113/128 | 88.3% | [81.6%, 92.8%] | 112719 | 5140.5 | 7 / 5 |
| text_mas | 118/128 | 92.2% | [86.2%, 95.7%] | 255557 | 12343.0 | 0 / 0 |
| latent_mas | 116/128 | 90.6% | [84.3%, 94.6%] | 57409 | 3294.6 | 3 / 3 |

## So sánh ghép cặp
- LatentMAS so với baseline: sửa đúng 6 câu, làm sai 3 câu; chênh +2.34 điểm phần trăm. Tỉ lệ thời gian 1.56×, giảm output token 49.1%.
- LatentMAS so với text_mas: sửa đúng 3 câu, làm sai 5 câu; chênh -1.56 điểm phần trăm. Tỉ lệ thời gian 3.75×, giảm output token 77.5%.

## Giới hạn diễn giải
- Đây là 128 câu đầu của test split, một seed và cấu hình cố định. Khoảng Wilson chỉ mang tính mô tả; tập này không phải mẫu ngẫu nhiên của toàn benchmark.
- Paper v3 Table 1 báo cáo ARC-C Qwen3-4B sequential: Single 89.2%, TextMAS 90.0%, LatentMAS 92.3%; đó là kết quả khác cỡ tập, có tuning và trung bình ba runs.
- Không có cấu hình tối ưu riêng ARC-C/Qwen3-4B được xác minh ở đây; 40 steps là lựa chọn trước khi chạy trong grid của paper. Không chọn cấu hình bằng kết quả test.
- GPU, dtype support, package versions, revision model, câu hỏi và raw outputs được giữ trong thư mục run. Không so trực tiếp tốc độ tuyệt đối với 8 A100-80G của paper.
- Token ở đây đo các token mới thực sự được generate, có EOS; không cộng latent slots vào output text tokens. Latent work đã nằm trong thời gian inference.
- Source inference, prompt, answer parser và scoring của upstream được giữ nguyên. Observer chỉ lưu outputs, đo thời gian và độ dài token; không sửa đáp án khi upstream chấm sai.
- Chỉ kết luận khả năng chạy và mức độ phù hợp trên pilot; không chứng minh toàn bộ codebase đúng hay tái lập đầy đủ paper.

Nguồn: https://arxiv.org/html/2511.20639v3 ; https://github.com/Gen-Verse/LatentMAS/tree/9a9e4d331eb11430bd9e64754c6b252b06d73031
