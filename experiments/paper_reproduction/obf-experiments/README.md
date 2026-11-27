# OBF: pilot tái lập ARC-Challenge

Đã hoàn tất array `4921502` và report `4921522`: Full 13/16, L 14/16, L-OBF 12/16, H 13/16, H-OBF 13/16. [Báo cáo pilot và giới hạn](results/report-4921502/REPORT_VI.md).

- Paper [v3](https://arxiv.org/html/2604.13349v3), Qwen3-4B, 3 seeds 4/44/444, batch 4, temperature 0.6, top-p 0.95, 2048 tokens, 40 latent steps, budget 32, sink 4, ranks L-OBF 4 và H-OBF 2.
- Table 1 ARC-C: Full 87.03%, L 85.13%, L-OBF 85.30%, H 85.69%, H-OBF 85.75%, Gen 79.72%: full test 1172 samples và ba seeds, trên A100.
- Pilot: 16 samples đầu, seed 4, cùng năm phương pháp; đây chỉ là smoke test chứ không thể so trực tiếp với số trung bình toàn test. GPU L40S thay A100, nên kể cả chạy đủ tập cũng chưa là tái lập phần cứng chính xác.
- Lưu ý paper §4.4 nói main-text dùng exact SVD, trong khi cuối Appendix H nói fast default. Pilot dùng compressor `lobf` và `hobf` exact và ghi rõ; hiệu năng fast là phép đo riêng.
- Code `run.py` mặc định greedy, do đó script chỉ định temperature và top-p theo paper. Không bật realign vì repo paper mặc định tắt, khác baseline trước batch 1, seed 42 và realign bật.
- Chạy lại: `bash submit_pilot.sh`; tùy chỉnh `SAMPLES=128 SEEDS='4 44 444' bash submit_pilot.sh`. Thay `--time` cho phù hợp thời gian thực tế trước khi mở rộng; không tự mở rộng pilot.
- Không dùng wandb; mỗi kết quả có config, output JSONL, metric NPZ, console log, environment freeze, git commit và trạng thái DONE.
- Transformers 4.57.3 gọi API model_info khi load tokenizer ngay cả trong offline; wrapper `launch_offline.py` chỉ bỏ qua truy vấn metadata Mistral cho Qwen3-4B, không thay logic mô hình hoặc codec. Job array chạy tối đa hai phương pháp đồng thời, mỗi task 2 giờ.
