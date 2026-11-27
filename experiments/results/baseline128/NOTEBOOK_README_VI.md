# Notebook phân tích kết quả LatentMAS

Mở `LatentMAS_128_samples_analysis.ipynb`, chọn kernel **Python (LatentMAS analysis)** rồi Run All. Notebook đã có sẵn outputs của lượt 128 mẫu.

## Môi trường

Kernel đã được đăng ký với Python `/scratch/hoangu/latentmas-analysis-venv/bin/python`. Môi trường phân tích riêng, không thay đổi môi trường inference đang chạy. Không cần GPU hoặc tải model.

Các package phân tích được ghi trong `notebook-requirements.txt`. Nếu chuyển notebook sang máy khác, tạo một môi trường Python riêng và cài file requirements đó, rồi chọn môi trường này làm kernel.

## Dữ liệu và bộ lọc

- `RUN_DIR` ở ô cấu hình mặc định trỏ tới `/home/hoangu/latentmas-repro-4803113`. Đổi sang `/home/hoangu/latentmas-repro-4868195` để đọc lượt 256 mẫu. Nếu chuyển máy, copy cả thư mục run và sửa đường dẫn.
- Các đầu vào chính: `samples.json`, `results/<method>/predictions.jsonl`; `metrics.json` được đọc nếu arm đã hoàn tất. `upstream/utils.py` dùng để kiểm tra lại parser nếu có file này.
- `get_answers()` lấy toàn bộ final answers; `get_answers(method='latent_mas', correct=False)` lấy các câu sai của LatentMAS. `correct=True` lấy câu đúng. Có thêm lọc theo ID, từ khóa, token cap và prediction không hợp lệ.
- `show_sample(24)` đọc trọn final answer của cả ba phương pháp. Mở Agent traces để xem các agent. `show_sample(24, include_prompts=True)` hiển thị thêm prompt; `include_token_ids=True` thêm input IDs/token strings.
- Bộ lọc widgets chọn các câu thỏa điều kiện ở phương pháp đã chọn; viewer vẫn hiển thị cả ba phương pháp để đối chiếu. Nếu frontend không hỗ trợ widgets, dùng trực tiếp các hàm Python.
- Các ID hiển thị bắt đầu từ 1, JSONL gốc dùng sample_index bắt đầu từ 0.

## Phân tích và xuất kết quả

Notebook có bảng summary, biểu đồ accuracy/token/thời gian, đối chiếu metrics và parser, so sánh ghép cặp cùng N, danh sách wins/losses, lỗi parse/cap và tín hiệu lặp output, token theo từng agent và theo đoạn mẫu.

Ô cuối xuất vào `notebook_exports/`: answers đầy đủ, câu đúng/sai riêng từng setting, bảng đối chiếu câu hỏi, summary, pairwise comparisons và JSONL chứa toàn bộ final answers. CSV không cắt chuỗi dữ liệu. JSONL phù hợp với câu trả lời dài vượt giới hạn ô của Excel. Bật `EXPORT_FULL_TRACES=True` để xuất thêm toàn bộ raw traces và input IDs.

Khi run đang chạy, dữ liệu là snapshot. Chạy lại từ ô nạp dữ liệu để cập nhật. Summary hiển thị số mẫu thực tế từng phương pháp; pairwise chỉ dùng giao các câu đã hoàn tất, không trộn denominator. Notebook bỏ qua một dòng JSONL cuối bị ghi dở nếu run chưa có DONE; các lỗi JSON khác sẽ dừng rõ ràng.

Notebook chỉ đọc dữ liệu gốc và ghi exports riêng. Không gọi model, không sửa prediction/gold và không sửa codebase upstream. Các audit trong notebook kiểm tra tính nhất quán của dữ liệu, không chứng minh toàn bộ thuật toán latent/cache đúng.
