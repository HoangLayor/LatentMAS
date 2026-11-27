# Báo cáo ablation KV-cache: ARC-Challenge, 256 câu

**Kết luận:** KV-cache giảm rõ thời gian trong phép đo kiểm soát. Trên 256 câu, chưa đủ bằng chứng thống kê để kết luận việc dựng lại KV hay bỏ giao tiếp giữa agent làm thay đổi accuracy so với cấu hình gốc.

## Thiết kế

- Benchmark: 256 câu đầu của tập test ARC-Challenge, cùng thứ tự và cùng câu hỏi giữa các cấu hình; không chọn mẫu ngẫu nhiên.
- Model: Qwen3-4B, BF16; 4 agent tuần tự; 40 latent steps cho mỗi agent trung gian; realignment; seed 42, temperature 0,6, top-p 0,95, tối đa 2.048 token/agent, batch 1; GPU V100 32 GB.
- **A — Gốc:** giữ KV trong quá trình sinh và qua các lần chuyển agent.
- **B — Dựng lại KV:** xóa KV tại mỗi lần chuyển agent, dựng lại từ toàn bộ lịch sử embeddings; vẫn giữ cache trong mỗi agent.
- **C — Không KV:** tính lại toàn bộ prefix mỗi bước; chỉ đo thời gian bằng replay, không chấm accuracy.
- **D — Không giao tiếp:** xóa KV và lịch sử trước mỗi agent; các agent trung gian vẫn thực hiện latent steps.

## Accuracy và lỗi

| Cấu hình | 128 câu đầu | 256 câu | Accuracy | Δ so với A | Khoảng tin cậy 95% của Δ | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| A — Gốc | 116/128 | 225/256 | 87,89% | — | — | — |
| B — Dựng lại KV | 107/128 | 218/256 | 85,16% | −2,73 điểm % | −6,64 đến +1,17 điểm % | 0,210 |
| D — Không giao tiếp | 114/128 | 232/256 | 90,63% | +2,73 điểm % | −0,78 đến +6,25 điểm % | 0,189 |

Khoảng tin cậy của cả hai chênh lệch đều chứa 0. Chênh lệch B so với A trên 128 câu là −7,03 điểm %, nhưng thu hẹp ở 256 câu; 128 câu đầu là một phần của tập 256 nên hai kết quả không độc lập.

| Cấu hình | Tổng sai | Chọn sai A–D | Không trích được A–D |
|---|---:|---:|---:|
| A | 31 | 19 | 12 |
| B | 38 | 19 | 19 |
| D | 24 | 19 | 5 |

Ba cấu hình cùng có 19 câu chọn sai nhưng không nhất thiết sai cùng câu. D sửa đúng 14 câu A sai, trong đó 8 câu A không trích được đáp án; D cũng làm sai 7 câu A đúng. Vì vậy thứ hạng accuracy chưa đủ để kết luận D suy luận tốt hơn.

B vẫn giữ lịch sử; khác biệt tính toán BF16 và quá trình sampling có thể khuếch đại qua các latent steps. Đối chứng tính toán FP32 trên cùng đầu vào đạt sai số tương đối dưới 10⁻⁴; sai số BF16 tối đa trong kiểm tra logits khoảng 3,30%. Không diễn giải chênh lệch A–B là do mất thông tin.

## Hiệu năng khi giữ nguyên workload

Replay dùng **16 câu × 3 lần**, cùng prompt, latent vectors và token tham chiếu, tối đa 128 token đầu ra. Mỗi dòng là thời gian trung bình trên các câu; khoảng tin cậy bootstrap ghép cặp dùng câu hỏi làm đơn vị.

| Cấu hình | Giây/câu | Tỷ lệ thời gian so với A | Khoảng tin cậy 95% | Peak GPU allocated |
|---|---:|---:|---:|---:|
| A — Gốc | 22,94 | 1,00× | — | 7,87 GiB |
| B — Dựng lại KV | 24,14 | 1,05× | 1,02–1,08× | 7,96 GiB |
| C — Không KV | 161,44 | 7,04× | 6,51–7,63× | 8,08 GiB |

Bỏ hoàn toàn KV làm thời gian tăng khoảng **7,04 lần** trong workload này. Peak GPU allocated của C vẫn cao hơn A dù C không lưu KV; số liệu bao gồm bộ nhớ tính toán, không chỉ KV-cache. Các phép đo replay là dữ liệu 16 câu đã hoàn thành trước đó, không phải phép đo trên 256 câu. Thời gian sinh tự do phụ thuộc độ dài output và một số mẫu được chạy ở các allocation khác nhau.

## Tính toàn vẹn và giới hạn

- A của ablation trùng raw answer với lần chạy LatentMAS trước trên 256/256 câu. Code gốc, model và thứ tự dữ liệu được kiểm chứng; không thay đổi kiến trúc code baseline.
- Lần mở rộng tái sử dụng A=256, B=128, D=128 câu, rồi chạy phần B/D còn thiếu. Job GPU `4900533` và job thống kê `4900534` hoàn thành.
- Một benchmark, một seed và prefix cố định; kiểm định ghép cặp mang tính thăm dò, chưa hiệu chỉnh nhiều phép thử. Kết quả không tự động tổng quát sang model hoặc benchmark khác.
- Bước tiếp theo phù hợp là chạy nhiều seed và kiểm tra riêng lỗi định dạng đáp án trên cùng subset.

## Dữ liệu và log

- [Thống kê đầy đủ và kiểm chứng](ablation_256_files/REPORT_VI.html), [phân loại lỗi](ablation_256_files/error_breakdown.csv), [đối chiếu từng câu](ablation_256_files/answer_comparison.csv), [summary JSON](ablation_256_files/summary.json).
- [Dự đoán, trace và cấu hình 256](../results/ablation_256/); [log 256](../logs/ablation_256/); [log Slurm GPU](../logs/ablation_256_slurm_gpu.out).
- [Kết quả 128](../results/ablation_128/) và [lần pilot gốc, checkpoint RNG](../archive/ablation_pilot_and_partial_extension/).
