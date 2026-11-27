# Báo cáo toàn bộ ARC-Challenge

Ba cấu hình đã hoàn thành đủ **1.172 câu test** với cùng thứ tự câu hỏi. Kết quả dùng Qwen3-4B BF16, seed 42, sequential, temperature 0,6, top-p 0,95, tối đa 2.048 token/agent và batch 1; LatentMAS dùng 40 latent steps và realignment. Mỗi cấu hình chạy trên một allocation V100 32 GB riêng.

| Cấu hình | Đúng | Accuracy | Wilson 95% CI | Thời gian inference | Không trích được đáp án |
|---|---:|---:|---:|---:|---:|
| Single agent | 1.072/1.172 | 91,47% | 89,73–92,93% | 12,40 giờ | 49 |
| TextMAS | 1.107/1.172 | 94,45% | 92,99–95,62% | 44,30 giờ | 1 |
| LatentMAS | 1.036/1.172 | 88,40% | 86,44–90,11% | 14,22 giờ | 65 |

TextMAS đạt accuracy cao nhất trong lần chạy này; LatentMAS có thời gian inference thấp hơn TextMAS và thấp hơn về accuracy. Thời gian là tổng inference thực tế, không gồm load model; các allocation riêng và độ dài output khác nhau có thể ảnh hưởng so sánh tốc độ. Số liệu trên là một benchmark và một seed, chưa khẳng định mức tái lập paper trên các điều kiện khác.

Ba job `4890509`, `4890507`, `4890508` và job tổng hợp `4893789` đều hoàn thành. Đã kiểm tra số dòng, số câu đúng và thứ tự câu hỏi so với manifest. Source được kiểm chứng ở commit `9a9e4d331eb11430bd9e64754c6b252b06d73031`.

- [Kết quả gốc, cấu hình và trace](../results/arc_challenge_full/).
- [Bảng CSV và JSON](benchmark_full_files/).
- Log inference: [Single](../logs/benchmark_full_baseline.log), [TextMAS](../logs/benchmark_full_textmas.log), [LatentMAS](../logs/benchmark_full_latentmas.log); [log Slurm và cấu hình submit](../logs/benchmark_full_submission/).
- [So sánh ablation KV-cache trên 256 câu](ablation_kv_256.md).
