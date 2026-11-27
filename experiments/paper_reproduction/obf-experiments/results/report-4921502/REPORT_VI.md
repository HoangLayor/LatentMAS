# Pilot OBF trên 16 câu ARC-Challenge

Kết quả từ code tác giả, seed 4; số trong paper là trung bình ba seed trên đủ 1172 câu A100. Pilot L40S chỉ kiểm tra tính khả thi, chưa đủ để kết luận tái lập.

| Phương pháp | Trạng thái | Đúng | Accuracy pilot | Paper toàn tập |
|---|---|---:|---:|---:|
| full | complete | 13/16 | 81.25% | 87.03% |
| layerwise | complete | 14/16 | 87.50% | 85.13% |
| lobf | complete | 12/16 | 75.00% | 85.30% |
| headwise | complete | 13/16 | 81.25% | 85.69% |
| hobf | complete | 13/16 | 81.25% | 85.75% |

Cùng thứ tự câu giữa cả năm phương pháp: đã xác nhận.
Mỗi run có metrics về thời gian và lượng KV trong summary.json; các phép đo là handoff trong cùng GPU, không phải độ trễ truyền qua mạng.
OBF dùng exact SVD theo mô tả §4.4; cuối Appendix H của paper ghi fast là default, cần lưu ý mâu thuẫn nội bộ này.
