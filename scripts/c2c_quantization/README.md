# C2C: lượng tử KV trước projector

Theo phạm vi đã thống nhất: giữ cặp model và projector C2C gốc, thử INT8/INT4; tạm hoãn OBF và codec cần vùng latent. Source C2C không chỉnh sửa, commit `5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf`.

Pilot hoàn tất trên 16 câu hợp lệ đầu của MMLU-Redux 2.0 / nutrition. BF16, INT8 và INT4 cùng đúng 8/16, không đổi đáp án. Payload còn 53,47% / 28,47%; fixed-token replay chậm hơn 2,0% / 3,5%. Xem `results/pilot16/REPORT_VI.md` trong bản export GitHub, hoặc đường dẫn trong `latest_run.txt` trên server. Đây là kiểm tra tính khả thi, chưa phải đánh giá toàn benchmark.

## Chạy lại

Môi trường riêng: Python 3.10, requirements tại `requirements.txt`. Trên server hiện tại: `/scratch/hoangu/c2c-compression/venv/bin/python`.

```bash
python -m venv .venv-c2c
source .venv-c2c/bin/activate
pip install -r scripts/c2c_quantization/requirements.txt
git clone https://github.com/thu-nics/C2C.git /path/to/C2C
git -C /path/to/C2C checkout 5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf
python scripts/c2c_quantization/prepare.py \
  --output /path/to/assets --cache /path/to/hf-cache --samples 16
```

`prepare.py` ghim revision hai model, fuser và dataset. Dữ liệu dùng đúng quy tắc bỏ/correct nhãn của upstream. Model weights và projector nằm ngoài Git, tải từ [checkpoint chính thức](https://huggingface.co/nics-efc/C2C_Fuser).

Đặt các đường dẫn tuyệt đối rồi submit một GPU; đổi `SAMPLES` và `REPEATS` qua biến môi trường. Khi tăng số câu, chạy lại `prepare.py --samples N` trước.

```bash
export C2C_REPO=/path/to/C2C
export C2C_ASSETS=/path/to/assets
export CODEC_DIR=$PWD/scripts/SuperCon/kv_compression
export C2C_CODE_DIR=$PWD/scripts/c2c_quantization
export C2C_PYTHON=$PWD/.venv-c2c/bin/python
export RUN_DIR=$PWD/local/c2c-new
export SAMPLES=16 REPEATS=3
sbatch --gres=gpu:1 --export=ALL scripts/c2c_quantization/run_job.sh
```

Có thể chạy `srun --jobid=JOB_ID --overlap bash scripts/c2c_quantization/run_job.sh` trong allocation được cấp. Runner từ chối ghi đè thư mục kết quả cũ. Mỗi câu có một generation/mode và ba replay cùng token BF16; phép đo profile câu đầu được loại khỏi replay.

## Cách đọc kết quả

`manifest.json`: revision, SHA256, môi trường, GPU và kiểm tra baseline native. `records.json`: đáp án, token, nhãn và payload. `replay.json`: cùng khối lượng tính toán, thứ tự mode luân phiên. `projector_profile.json`: lỗi KV đầu vào và đầu ra fused trên cùng target. `summary.json`, `quality.csv`, `REPORT_VI.md`: thống kê và giới hạn.

Lỗi relative L2 của output fused nhỏ hơn source không tự chứng minh projector loại bỏ nhiễu: output chứa cả target chưa nén. Hướng tiếp theo là đo lỗi trên phần cập nhật `fused − target` và chọn precision theo mức nhạy của projector. Cần kiểm chứng trên nhiều câu/subject và đo mạng thật; không suy luận tăng tốc truyền từ số byte giảm trong một GPU.
