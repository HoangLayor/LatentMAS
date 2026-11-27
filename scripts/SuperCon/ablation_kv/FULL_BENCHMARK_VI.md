# KV-cache ablation trên toàn bộ ARC-Challenge

## Mục tiêu và phạm vi

Đánh giá A/B/D trên đủ **1.172 câu test**, đồng thời đo A/B/C bằng replay trên **cả 1.172 câu × 3 lần**, tối đa 128 token/câu. Không dùng lại replay 16 câu cũ trong thống kê mới. Seed 42 được giữ để nối tiếp và kiểm chứng kết quả trước; chưa chạy nhiều seed trong đợt này.

Không thay đổi kiến trúc, trọng số, prompt hay parser LatentMAS. `engine.py` giữ nguyên hash của thí nghiệm 128/256. Phần bổ sung là điều phối Slurm, kiểm chứng, checkpoint và thống kê.

## Setting chung

| Tham số | Giá trị |
|---|---|
| Upstream | `Gen-Verse/LatentMAS`, commit `9a9e4d331eb11430bd9e64754c6b252b06d73031` |
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c` |
| Dataset | `allenai/ai2_arc`, ARC-Challenge test, 1.172 câu theo thứ tự gốc; đối chiếu toàn bộ manifest |
| Backend / dtype | Hugging Face / BF16; không vLLM |
| Agent | Planner → Critic → Refiner → Judger |
| Latent | 40 steps cho mỗi agent trung gian, tổng 120; realignment bật |
| Sinh văn bản | Seed42, temperature 0,6, top-p 0,95, tối đa 2.048 token; thinking tắt |
| Batch | 1 |
| GPU mỗi task | 1 V100 32GB, 4 CPU, 24GB RAM |
| Môi trường | Python3.10, PyTorch2.7.1+cu118, Transformers4.55.4, HF cache offline |

## Các ablation

| Setting | Can thiệp | Accuracy | Đo tốc độ kiểm soát |
|---|---|---|---|
| A — Original | Giữ KV trong từng agent và qua ba handoff | 1.172 câu | 1.172 câu × 3 |
| B — Rebuild handoff | Xóa KV trước Critic/Refiner/Judger, dựng lại từ toàn bộ embeddings; giữ cache bên trong agent | 1.172 câu | 1.172 câu × 3 |
| C — Full recompute | Mỗi forward tính lại toàn bộ prefix; `past=None`, `use_cache=False` | Không gán accuracy | 1.172 câu × 3 |
| D — No communication | Xóa cả KV và lịch sử trước mỗi agent; vẫn giữ 40 latent steps mỗi agent trung gian | 1.172 câu | Không dùng để quy riêng chi phí caching vì context đã thay đổi |

B giữ thông tin lịch sử; khác biệt BF16 và sampling có thể làm đáp án thay đổi. D kiểm tra giao tiếp giữa agent, khác mục tiêu với C kiểm tra tái sử dụng tính toán.

Replay dùng đúng prompt embeddings, latent vectors và output IDs của A, cùng lượng công việc cho A/B/C. Token tham chiếu dài hơn 128 được cắt ở 128; câu ngắn hơn dùng đúng độ dài thật. Đây là phép đo forward trên đầu vào cố định, không phải đo toàn bộ quá trình tạo lại latent vectors hoặc sampling. C không được diễn giải như một hệ thống sinh tự do đã được chấm accuracy.

## Tận dụng dữ liệu cũ

- A: giữ 787 câu từ lượt chạy dài trước; tất cả trường nội dung/agent trace khớp native full benchmark. Chỉ sinh mới **385 câu**.
- B/D: giữ 256 câu mỗi setting; chỉ sinh mới **916 câu/setting**.
- RNG CPU/CUDA trước/sau mỗi câu A được sao chép và kiểm tra. B/D khôi phục RNG trước câu A tương ứng.
- Tapes cũ chỉ có 16 câu. Những tape còn thiếu được tái tạo riêng từ RNG A đã lưu và phải khớp toàn bộ raw answer/trace. Việc này phục vụ replay, không thay thế kết quả A cũ; thời gian tạo tape nằm ngoài timing.
- Dữ liệu nguồn không bị chỉnh sửa; manifest nhập ghi SHA256 và đường dẫn nguồn. Thời gian sinh tự do trải qua nhiều allocation nên không dùng để quy chênh lệch cho KV.

## Kiểm chứng và job graph

1. **Validation GPU:** kiểm tra mới ở dataset index 0, 585 và 1171; so khớp A với native, logits BF16 và đối chứng FP32. FP32 relative L2 ≤1e-4; BF16 top1 agreement ≥85% tại checkpoint. BF16 relative L2 công bố riêng, không tự coi các phép tính tương đương từng bit. Nếu validation lỗi, các job sau không chạy.
2. **Quality A:** tiếp tục từ câu 788 đến 1.172; mỗi câu mới phải khớp bản native full benchmark. Lưu RNG và tape.
3. **Quality B/D:** hai job riêng, phụ thuộc A; tiếp tục từ câu 257.
4. **Replay array:** 16 shard phân câu theo `index % 16`, tối đa 4 shard đồng thời. Mỗi shard tái tạo tape còn thiếu rồi gỡ observer hooks trước khi đo. Cùng GPU cho toàn bộ ba mode và các lần lặp của một câu; thứ tự mode luân phiên.
5. **Báo cáo CPU:** một job sau A và một job `afterany` sau toàn bộ các bước; báo cáo được xuất cả khi có job lỗi/hết giờ. Chỉ đánh dấu toàn bộ hoàn tất khi đủ quality, đủ replay, native agreement và validation đạt.

Quality cấp 48 giờ/job; mỗi replay task cấp 36 giờ; validation và báo cáo cấp 1 giờ/job. Giới hạn tài nguyên có thể chỉnh qua CLI trước khi đóng băng run. Ước tính theo replay cũ khoảng **230–270 GPU-giờ**, thường 2–4 ngày khi có tài nguyên, chưa tính queue. Đây là ước lượng, không phải thời gian bảo đảm.

## Thống kê và checkpoint

- Accuracy, Wilson95%, parser failures, token caps, output tokens, bảng đối chiếu từng câu.
- B–A và D–A: gained/lost, bootstrap ghép cặp 2.000 lần, McNemar exact và **Holm correction cho hai phép so sánh accuracy**.
- Replay: trung bình ba lần trong mỗi câu rồi bootstrap theo câu; ratio B/A và C/A, mean/P50/P95, phase timings, forward positions, peak KV và peak CUDA allocated.
- Chỉ số thời gian >1 nghĩa là chậm hơn A. Peak allocated gồm model/tensor tạm, không đồng nghĩa số byte KV.
- Quality commit từng câu bằng file JSON atomic, sau RNG/tape; replay commit đủ cả 9 phép đo của một câu bằng file atomic. Khi resume, chỉ chạy phần chưa commit. Khóa file ngăn hai worker ghi cùng setting/shard.
- File `.tmp` của lần bị ngắt không tính là kết quả. Partial/thiếu repeat/khác workload/duplicate question đều bị phát hiện. Không tự tăng phạm vi hoặc đổi seed.

## Tạo và submit run

```bash
# Tạo config và bản code đóng băng; chưa submit.
python3 scripts/SuperCon/ablation_kv/full_benchmark.py prepare \
  --shards 16 --concurrency 4 --repeats 3 --decode-tokens 128 \
  --quality-time 48:00:00 --replay-time 36:00:00

# Dùng run_dir vừa được in ra.
python3 scripts/SuperCon/ablation_kv/full_benchmark.py submit /absolute/run_dir --dry-run
python3 scripts/SuperCon/ablation_kv/full_benchmark.py submit /absolute/run_dir

# Xem thống kê hiện có, không cần GPU.
python3 /absolute/run_dir/submission/code/full_report.py /absolute/run_dir
```

Các tham số `--reference`, `--original-prefix`, `--candidate-prefix`, `--output-root`, `--venv`, `--hf-home`, `--partition`, `--account`, `--qos` cho phép đổi đường dẫn/tài nguyên. Bộ dữ liệu, model, seed và inference engine phải tương thích checkpoint; runner từ chối trộn cấu hình khác.

Khi một job hết giờ/lỗi, dùng đúng command trong `submission/jobs.json` để resume setting hoặc shard bị thiếu. Trước khi submit lại, kiểm tra job cũ đã dừng; không dùng `submit` để tạo toàn bộ graph trùng. Nếu dependency chứa job đã bị Slurm purge, bỏ dependency đó sau khi xác nhận bước trước đã có marker DONE hợp lệ. Array có thể resume đúng shard bằng `--array=N` thay cho dải cũ.

Kết quả chính: `report/REPORT_VI.md`, `report/summary.json`, CSV ghép cặp; raw answers ở `quality/`, replay atomic ở `replay_shards/*/cases/`, job manifests và log ở `submission/`. Model/RNG/tape lưu ngoài Git; kế hoạch và job IDs được đưa vào nhánh research.
