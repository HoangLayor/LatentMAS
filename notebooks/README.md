# Notebook phân tích câu trả lời

Mở `LatentMAS_128_samples_analysis.ipynb` từ thư mục repo hoặc `notebooks/`. Dữ liệu 128 câu của cả ba setting đã được kèm trong `experiments/results/baseline128/results/*/predictions.jsonl.gz`; notebook đọc trực tiếp gzip, không cần model/GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install jupyterlab -r notebooks/notebook-requirements.txt
jupyter lab notebooks/LatentMAS_128_samples_analysis.ipynb
```

Notebook chứa toàn bộ câu trả lời, lọc đúng/sai, so sánh từng câu và agent, parser failures, token cap và biểu đồ. Đặt `LATENTMAS_RUN_DIR` hoặc sửa ô cấu hình để chọn dữ liệu khác. Các run 256/toàn tập sử dụng schema quan sát mới hơn; notebook hiện được kiểm chứng cho dữ liệu 128 đã kèm.

Các outputs được thực thi lại trên bản export; không cần đường dẫn tuyệt đối trên server. Bảng xuất thêm nằm trong `notebook_exports/` và không được theo dõi bằng Git.
