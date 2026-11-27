# Pilot nén KV-cache tại handoff

Trạng thái: hoàn thành; mục tiêu 16 câu ARC-Challenge.

| Phương pháp | Đúng / N | A đúng / N | Chênh lệch | Tăng / giảm so với A | McNemar p | Payload / KV gốc | Encode + decode / handoff |
|---|---:|---:|---:|---:|---:|---:|---:|
| int8 | 15/16 | 15/16 | +0.00 điểm % | 1 / 1 | 1.000 | 53.1% | 20.1 ms |
| int4 | 15/16 | 15/16 | +0.00 điểm % | 1 / 1 | 1.000 | 28.1% | 42.1 ms |
| latent_int4 | 14/16 | 15/16 | -6.25 điểm % | 0 / 1 | 1.000 | 41.2% | 47.1 ms |

A là LatentMAS gốc chạy trong cùng allocation; mỗi mẫu dùng trạng thái RNG trước câu tương ứng của A đã lưu. A chạy lại được so khớp với bản lưu trong summary.json. int8 và int4 dùng lượng tử theo nhóm 32 chiều; latent_int4 giữ BF16 cho vị trí latent, lượng tử INT4 cho prompt.

Payload bao gồm tensor đã đóng gói, scale BF16, chỉ số và header; đo encode/decode trên cùng GPU rồi khôi phục BF16 trước agent tiếp theo. Không có truyền mạng thực, không chứng minh giảm RAM/GPU resident hay tăng throughput end-to-end. Thống kê thời gian/payload bỏ mẫu có bật profiler.

Mẫu ít, một seed, lựa chọn mẫu theo thứ tự; p-value thăm dò, chưa hiệu chỉnh nhiều so sánh. Sai số BF16 và sampling có thể làm lệch đáp án. Xem kv_profile.csv để phân tích từng layer, K/V và prompt/latent.
