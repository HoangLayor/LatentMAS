# Tái lập các phương pháp nén KV cho multi-agent

Thư mục này lưu code gốc, môi trường, cấu hình chạy, log và kết quả cho ba nghiên cứu. **Số liệu paper dưới đây là số do tác giả báo cáo, không phải kết quả tái lập của máy này.** Các lần chạy được ghi rõ là smoke, pilot hay tái lập đầy đủ.

| Paper | Cấu hình tham chiếu | Mục tiêu so sánh ban đầu | Thư mục |
|---|---|---|---|
| [Q-KVComm](https://arxiv.org/abs/2512.17914) | TinyLlama-1.1B / Qwen2.5-1.5B; SQuAD, HotpotQA, NarrativeQA | Paper báo 4-bit 6,93×, 6-bit 5,68×, 8-bit 5,06×; kiểm tra định nghĩa mẫu số, precision và metadata. | [qkvcomm](qkvcomm/) |
| [PolyKV](https://arxiv.org/abs/2604.24971) | SmolLM2-1.7B và Llama-3-8B; WikiText-2, nhiều agent | Paper báo 2,91× **theo công thức lý thuyết** và PPL; đo riêng byte tensor thực, scale và chi phí giải nén. | [polykv](polykv/) |
| [OBF cho LatentMAS](https://arxiv.org/abs/2604.13349) | Qwen3-4B; ARC-Challenge; batch 4; seeds 4, 44, 444; A100 | Paper báo Full 87,03%, L-OBF 85,30%, H-OBF 85,75% (trung bình ba seed). Cluster dùng GPU khác nên chỉ có thể so sánh có nêu sai khác phần cứng. | [OBF harness](obf-experiments/) |

Ưu tiên pilot nhỏ trước để xác nhận code và dữ liệu; pilot không được so trực tiếp với accuracy trên toàn benchmark. Với mỗi phép so sánh cần lưu commit, phiên bản model/dataset, precision, seed, số câu, lệnh chạy, tài nguyên GPU, thống kê và log. Đo riêng payload đóng gói thực tế với tỷ lệ nén lý thuyết; không suy luận tốc độ truyền mạng từ thí nghiệm một GPU.

Q-KVComm chưa xác định được code chính thức qua paper và tìm kiếm công khai tại thời điểm khảo sát; các thông số chưa được mô tả đầy đủ phải được nêu rõ. Một triển khai độc lập chỉ là phép kiểm tra gần đúng cho thành phần đã công bố, không phải khẳng định tái lập đầy đủ paper.

## Kết quả hiện tại

- **PolyKV:** đã tái lập gần đúng phần PPL của Test 4. PPL tăng 0,894% so với 0,92% trong paper; tỷ lệ tensor thực so với BF16 là 1,939×, khác tỷ lệ 2,909× tính theo 3 bit lý thuyết. [Báo cáo và giới hạn](polykv/REPORT_VI.md).
- **Q-KVComm:** pilot độc lập trên 16 câu SQuAD chỉ kiểm tra thành phần lượng tử, không tái lập bảng paper do thiếu mã và chi tiết cấu hình. [Thiết lập, kết quả và hạn chế](qkvcomm/README.md).
- **OBF:** job array `4921502` và báo cáo `4921522` đã hoàn tất. Pilot 16 câu, seed 4: Full 13/16, L 14/16, L-OBF 12/16, H 13/16, H-OBF 13/16. [Cấu hình và log](obf-experiments/README.md). Kết quả pilot không được dùng để xác nhận accuracy ba-seed toàn benchmark.
