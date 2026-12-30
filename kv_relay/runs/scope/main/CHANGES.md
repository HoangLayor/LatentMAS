# Thay đổi sau khi đóng băng tiền đăng ký

Bản script đã băm trong `frozen_sha256.txt` được giữ ở `scope_pilot_frozen.py`. Câu **0–27** (28 câu) được sinh bằng bản đó.

## 1. Ngày 26/12, sau 28 câu: sửa cách giữ KV và cỡ batch giải mã

- **Lý do:** tốc độ. Nhiều câu chậm 10–20 lần (có câu 1,8 giờ, trong đó 54 phút máy ngủ) vì bộ nhớ GPU tràn sang RAM. `DynamicLayer` nối KV bằng `torch.cat` ở mỗi token, với 8 hàng trên card 4 GB.
- **Sửa:** KV nằm trong vùng nhớ cấp phát sẵn (`PreallocLayer`); 8 điều kiện giải mã thành hai lượt 4. Mọi lượt dùng cùng số ngẫu nhiên theo chỉ số bước, nên việc ghép cặp không đổi.
- Lần sửa thử đầu (cấp phát sẵn, vẫn 8 hàng) dùng quá nhiều bộ nhớ và bị dừng trước khi sinh ra bản ghi nào.
- **Không đổi:** điều kiện, chỉ số, ngưỡng, giả thuyết, cỡ mẫu, tham số lấy mẫu.

## 2. Ngày 26/12: đã xem số liệu tạm ở n = 28

Người dùng yêu cầu kiểm tra khi đang chạy. Tôi đã xem bảng tạm và đầu ra của câu 1. Cỡ mẫu (100) và ngưỡng giữ nguyên; lượt chạy không dừng sớm.

Điều đã thấy, ghi lại để không bị diễn giải hậu nghiệm: `hide_rand` cũng giấu khoảng một nửa số token mệnh lệnh, nên nó là đối chứng yếu cho H2. Đây là lỗi thiết kế của tiền đăng ký; H2 vẫn được chấm đúng như đã viết.

## Kiểm chứng bản sửa (26/12, trước khi chạy tiếp)

`forced_compare.py` ép hai cài đặt đọc cùng chuỗi token (câu 23) và so logit ở từng bước:

| So sánh | Số bước | KL lớn nhất | Lệch logit lớn nhất (top 20) | Bước mà lấy mẫu sẽ khác |
|---|---:|---:|---:|---:|
| `DynamicCache` – `PreallocLayer`, cùng batch 4 | 2563 | 0 | 0 | 0 |
| bản đóng băng (batch 8) – bản mới (batch 4) | 2460 | 0,024 | 0,625 | 30 (1,2%) |

Kết luận: lớp cache mới chính xác; đổi cỡ batch làm logit lệch ở mức nhiễu bf16. Vì vậy chạy lại một câu **không** cho đúng từng ký tự như cũ (`verify_prealloc.py`: câu 23 trùng 1/8, câu 1 trùng 3/8). Câu 0–27 được giữ nguyên, không sinh lại sau khi đã xem số liệu.

## 3. Ngày 28/12: chạy tiếp từ câu 37

Lượt chạy dừng ở 37 câu (idx 0–36) ngày 26/12 khi phiên làm việc đóng. Chạy tiếp idx 37–99 lúc 00:25 ngày 28/12, cùng script (SHA-256 `3613e60d…`), cùng tham số. Hoàn tất 100/100, mã thoát 0. Bốn câu (37, 51, 93, 98) chậm bất thường, tổng 2,3 giờ, có lúc bộ nhớ GPU cấp phát vượt 4 GB; chưa tìm nguyên nhân.

**Lỗ hổng của tiền đăng ký, nhận ra sau khi đã xem số tạm ở n = 37:** bảng quyết định (mục 7) không có dòng cho trường hợp H1 được ủng hộ, H2 không, H3 và H5 không. Nếu kết quả cuối rơi vào đó, mọi lựa chọn bước tiếp theo đều là quyết định sau khi thấy dữ liệu.
