# Kiểm tra LatentMAS gốc trước khi cải tiến

- Job: `4803113`; kiểm tra mỗi giờ bằng `check_and_run.sh`, chạy trên login-f.
- Source sạch: `upstream/`, detached commit `9a9e4d331eb11430bd9e64754c6b252b06d73031` từ Gen-Verse/LatentMAS. Không sửa working tree `/home/hoangu/LatentMAS`.
- Pilot: 128 câu đầu ARC-Challenge test; Qwen3-4B; HF; sequential; batch 1; seed 42; temperature 0.6; top-p 0.95; max new tokens 2048. LatentMAS dùng 40 latent steps và realignment. Single/TextMAS/LatentMAS dùng cùng câu hỏi và gold.
- Không tuning trên tập test. Grid paper chứa 40 steps nhưng chưa xác minh đó là cấu hình tối ưu của tác giả cho model/task này.
- Môi trường riêng tại `/scratch/hoangu/latentmas-repro-4803113/venv`, kế thừa packages môi trường latentmas và cố định phiên bản tương thích trong overlay. `environment.txt` lưu toàn bộ phiên bản thực tế.
- Overlay: Transformers 4.55.4, tokenizers 0.21.4, huggingface-hub 0.36.2, vLLM 0.10.2; Torch 2.7.1+cu118 kế thừa. vLLM chỉ phục vụ import/SamplingParams bắt buộc của repo, không dùng vLLM engine hay kernels để suy luận. Không kiểm chứng backend vLLM.
- Preflight với model Qwen3 ngẫu nhiên nhỏ trên CPU đã kiểm tra imports, realignment, ba lần latent/cache transfer và decode cuối. Transformers 4.51.3 từng lỗi `cache_position` rỗng khi decode từ cache; 4.55.4 đã qua kiểm tra này. Đây chưa phải kiểm tra inference trên GPU hay kết quả benchmark.
- `evaluate_original.py` gọi nguyên `run.py` và chỉ thêm observer lưu output, thời gian và token. Không thay prompt, generation, cache, parser hay scoring. Batch 1 tránh vấn đề cắt prompt theo chiều dài padding ở code gốc.
- `model.json`, `dataset.json`, `samples.json` lưu revisions, câu hỏi và hash. Evaluation chạy offline để không đổi checkpoint/dataset giữa các arm.
- Khi đủ GPU, `run_on_node.sh` nạp Anaconda3, `source activate`, rồi kích hoạt venv riêng. Noninteractive `srun` thực hiện cùng thao tác attach allocation như lệnh `--pty bash`, phù hợp với cron.
- Kết quả: `results/<method>/predictions.jsonl`, `run.log`, `metrics.json`; sau khi cả ba arm xong có `REPORT_VI.md` và `summary.json`.
- `watcher.log` dùng UTC (cộng 7 giờ để đọc theo Asia/Saigon). `STARTED`, `DONE`, `FAILED`, `JOB_NOT_IN_QUEUE` là các mốc trạng thái. Lỗi inference sẽ dừng thay vì tự chạy lại và ghi đè kết quả.
- Dừng theo dõi: tạo file `STOP` trong thư mục này; muốn bỏ lịch hẳn, xóa dòng crontab có marker `latentmas-repro-4803113`. Dừng theo dõi không tự hủy một evaluation đang chạy.

Đây là pilot một seed trên subset cố định, chưa phải tái lập đầy đủ paper hay chứng minh codebase đúng. Paper báo cáo trung bình ba runs sau tuning trên phần cứng khác. So sánh accuracy cần đọc cùng raw outputs, parse failures, token caps; tốc độ chỉ so sánh giữa các arm trong lần chạy này.

Nguồn: https://arxiv.org/html/2511.20639v3 và https://github.com/Gen-Verse/LatentMAS/tree/9a9e4d331eb11430bd9e64754c6b252b06d73031
