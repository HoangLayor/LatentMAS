# Job KV ablation toàn benchmark

Đã tạo và submit trên server; **chưa hoàn thành thực nghiệm**. Config và job manifests được chụp tại thời điểm submit; trạng thái mới nhất xem Slurm hoặc báo cáo trên server.

| Job | Nội dung | Phụ thuộc |
|---|---|---|
| `4945762` | Native/BF16/FP32 validation tại ba câu đầu/giữa/cuối | — |
| `4945763` | A: nối tiếp 787 → 1.172 câu | Validation đạt |
| `4945764` | B: nối tiếp 256 → 1.172 câu | A hoàn tất |
| `4945765` | D: nối tiếp 256 → 1.172 câu | A hoàn tất |
| `4945766_[0-15]` | A/B/C replay 1.172 câu × 3; tối đa 4 task đồng thời | A hoàn tất |
| `4945767` | Xuất báo cáo sau A | A kết thúc |
| `4945768` | Xuất báo cáo cuối, kể cả trường hợp job lỗi/hết giờ | Toàn bộ các job trên kết thúc |

Setting đầy đủ và giới hạn: [FULL_BENCHMARK_VI.md](../../../scripts/SuperCon/ablation_kv/FULL_BENCHMARK_VI.md). Config máy đọc: [config.json](config.json), [launch_plan.json](launch_plan.json), [jobs.json](jobs.json). Kiểm tra: [20 tests](tests.txt), [Slurm test-only](slurm_test_only.json), [provenance dữ liệu cũ](import_provenance.json).

Run directory:

```text
/home/hoangu/latentmas-ablation-runs/kv-ablation-full-20261127T180007Z
```

Báo cáo hiện tại trên server: `report/REPORT_VI.md`, `report/summary.json`. Báo cáo được cập nhật tự động sau A và khi toàn bộ graph kết thúc; có thể chạy `full_report.py` để lấy snapshot trong lúc job còn chạy. Không suy luận kết quả mới từ số liệu đã nhập A787/B256/D256.

```bash
squeue -j 4945762,4945763,4945764,4945765,4945766,4945767,4945768
python3 /home/hoangu/latentmas-ablation-runs/kv-ablation-full-20261127T180007Z/submission/code/full_report.py \
  /home/hoangu/latentmas-ablation-runs/kv-ablation-full-20261127T180007Z
```

Code đóng băng, model/RNG/tapes và raw predictions lưu ngoài Git. Cây thư mục này chỉ chứa kế hoạch, cấu hình, kiểm tra và hồ sơ submit; dữ liệu/báo cáo toàn tập sẽ được tổng hợp khi hoàn tất.
