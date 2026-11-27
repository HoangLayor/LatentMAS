# LatentMAS: tái lập, ablation và nén KV

Nhánh này tập hợp công việc thực nghiệm từ baseline 128 câu đến toàn bộ ARC-Challenge, KV ablation, compression, ba paper và pilot C2C. Source kiến trúc LatentMAS giữ nguyên commit `9a9e4d3`; [hash từng file](BASELINE_SOURCE.json). Những thay đổi riêng đã có trong working tree `/home/hoangu/LatentMAS` không được đưa vào baseline này.

## Kết quả và dữ liệu

| Thí nghiệm | Single | TextMAS | LatentMAS | Tài liệu |
|---|---:|---:|---:|---|
| ARC 128 | 113/128 | 118/128 | 116/128 | [Báo cáo](reports/baseline128/REPORT_VI.md), [phân tích hành vi](reports/behavior128/REPORT_VI.md) |
| ARC 256 | 230/256 | 236/256 | 225/256 | [Bảng thống kê](results/baseline256/verification/results_summary.csv) |
| ARC toàn tập | 1072/1172 | 1107/1172 | 1036/1172 | [Báo cáo](reports/arc_challenge_full.md) |

Qwen3-4B BF16, HF, seed 42, sequential, tối đa 2048 token; LatentMAS 40 latent steps mỗi agent trung gian, realignment bật. Model/dataset revisions và cấu hình từng run nằm trong `results/`. Không so chênh lệch thời gian của những allocation khác nhau như bằng chứng nhân quả về KV-cache.

- [Notebook 128 câu](../notebooks/LatentMAS_128_samples_analysis.ipynb): toàn bộ đáp án, lọc đúng/sai, trace từng agent và phân tích.
- [KV ablation 128/256](reports/ablation_kv_256.md): original, rebuild handoff, no communication; full recompute chỉ replay. [Bảng ghép cặp 256](results/ablation256/report/paired_quality.csv).
- [Ablation toàn bộ 1.172 câu — setting và cách chạy](../scripts/SuperCon/ablation_kv/FULL_BENCHMARK_VI.md): đã submit quality A/B/D và replay A/B/C toàn tập, 3 lần/câu. [Job IDs và config](plans/ablation_full/README.md). Đây là kế hoạch/lượt đang thực thi, chưa có kết quả toàn tập của ablation.
- [Compression pilot 16 câu](results/compression16/REPORT_VI.md): INT8/INT4/mixed. [Khảo sát và hướng nghiên cứu](reports/kv_compression_research.md).
- [Transfer P2P](results/transfer_p2p/results.json): đo payload thực giữa hai GPU cùng node, không phải mạng liên node; cache tổng hợp, không dùng để suy ra accuracy.
- [Q-KVComm, PolyKV, OBF](paper_reproduction/README.md): kết quả, phạm vi tái lập và các sai khác với paper.
- [C2C INT8/INT4](c2c/results/pilot16/REPORT_VI.md): pilot hoàn tất, giữ hai model và projector gốc; OBF/codec theo latent tạm hoãn theo phạm vi đã thống nhất.

Các bản dự đoán được kèm dưới dạng `predictions.jsonl.gz`, gồm cả câu trả lời và trace. Dùng `gzip.open(path, 'rt')` để đọc. Các báo cáo cũ có thể ghi đường dẫn server như provenance; dữ liệu bản export ở `results/` không dùng symlink tuyệt đối. [Manifest nguồn](EXPORT_MANIFEST.json) ghi vị trí gốc và hash. Raw logs đầy đủ, RNG/tape tensors, model weights, corpus đầy đủ và các lần chạy dở được giữ trên server để tránh phình Git.

## Chạy và kiểm tra

Scripts ba setting: [scripts/SuperCon](../scripts/SuperCon/README_VI.md). Config `config.env` và `config_arc_challenge_full.env` là cấu hình server đã chạy. Để dùng checkout này trên môi trường khác:

```bash
cp scripts/SuperCon/config.portable.env.example scripts/SuperCon/config.local.env
# Sửa Python/env/HF cache và tài nguyên Slurm trong config.local.env.
CONFIG_FILE=$PWD/scripts/SuperCon/config.local.env bash scripts/SuperCon/submit_all.sh --dry-run
CONFIG_FILE=$PWD/scripts/SuperCon/config.local.env bash scripts/SuperCon/submit_all.sh
```

Config portable không ghim `EXPECTED_COMMIT` vì nhánh research có commit mới; dùng hash core trong `BASELINE_SOURCE.json` để kiểm tra baseline. Để tái lập chính xác, chuẩn bị model/dataset theo revision và môi trường trong metadata run gốc; cấu hình portable mặc định tải từ Hub không bảo đảm revision giống lịch sử.

Các harness ablation, compression và paper cũ giữ cấu hình đường dẫn server trong provenance. Cần cung cấp lại reference run/checkpoint và sửa đường dẫn runtime khi chuyển máy; chỉ bản export báo cáo không đủ để tiếp tục RNG checkpoint đã bỏ khỏi Git. Xem [C2C runner có cấu hình động](../scripts/c2c_quantization/README.md) cho thí nghiệm mới.

```bash
python scripts/verify_research_export.py
python -m unittest discover -s scripts/SuperCon -p test_scripts.py
python -m unittest discover -s scripts/SuperCon/ablation_kv -p test_ablation.py
python -m unittest discover -s scripts/SuperCon/kv_compression -p test_codec.py
```

Notebook đã thực thi lại trên dữ liệu gzip của bản export. Kiểm tra chất lượng và replay C2C thực hiện trên L40S, trong allocation `4902488`, step `4902488.21`; xem [hồ sơ thực thi](c2c/results/pilot16/execution.json).
