# Phạm vi hiệu lực của KV: báo cáo thí nghiệm mở đầu

Ngày 28/12/2026. Quy tắc chấm: [SCOPE_PREREG_VI.md](SCOPE_PREREG_VI.md). Số liệu đầy đủ: [SCOPE_RESULTS_VI.md](runs/scope/main/SCOPE_RESULTS_VI.md).

## 1. Kết luận

- KV chuyển tiếp làm Judger **làm việc của Critic**: viết theo mẫu "Original Plan / Feedback" ở 95/100 câu.
- Che các ô mệnh lệnh của agent trước thì **hết hẳn** (0/100).
- Nguyên nhân **không phải** lượt còn bỏ ngỏ, cũng không phải đuôi sinh văn bản.
- **Chưa** chứng minh được tác hại hay lợi ích về độ chính xác.
- Theo bảng quyết định đã đăng ký: hướng chính đứng vững.

## 2. Thiết lập

Qwen3-0.6B (bf16), GSM8K test câu 0–99, m = 0, một seed. Planner, Critic, Refiner chỉ **đọc** prompt của mình; Judger đọc KV rồi viết câu trả lời. Tám điều kiện khác nhau ở phần KV mà người đọc sau được thấy, dùng chung số ngẫu nhiên khi lấy mẫu.

## 3. Kết quả (n = 100)

| Điều kiện | Che gì | Sao chép mẫu | Có `</think>` | Đúng |
|---|---|---:|---:|---:|
| `solo` | không có KV | 0 | 87 | 72 |
| `full` | không che | 95 | 96 | 66 |
| `hide_instr` | mệnh lệnh + đuôi của agent trước | **0** | 94 | 78 |
| `hide_instr_read` | như trên, nhưng chỉ che với Judger | **0** | 95 | 73 |
| `hide_tail` | chỉ đuôi sinh văn bản | 97 | 98 | 67 |
| `hide_q` | chỉ câu hỏi | 96 | 97 | 75 |
| `hide_rand` | token ngẫu nhiên, cùng số lượng với `hide_instr` | 23 | 96 | 76 |
| `dummy` | không che; sender có câu trả lời giả | 95 | 95 | 71 |

| Giả thuyết | Kết quả | Bằng chứng (p đã hiệu chỉnh Holm) |
|---|---|---|
| R0 tái lập lượt cũ | **đạt** | `full` 95%, `solo` 0% |
| H1 che mệnh lệnh thì hết sao chép | **ủng hộ** | 95 → 0, p = 2,5e-28 |
| H2 tác dụng đặc hiệu cho mệnh lệnh | **ủng hộ** (yếu, xem mục 5) | so `hide_q` p = 1,5e-28; so `hide_rand` p = 9,5e-7 |
| H3 câu trả lời giả là đủ | **bác** | vẫn 95% |
| H4 mệnh lệnh lan sang token sau | **không phát hiện** | 0 so với 0 |
| H5 chỉ cần cắt đuôi | **bác** | vẫn 97% |

**Độ nhạy:** 70 câu mới (30–99) cho cùng sáu kết luận. Riêng 30 câu đầu thì H2 chưa đạt (`hide_rand` 5/30, p = 0,25).

## 4. Ví dụ (câu 30, đáp án 109)

**`full`**, Judger chấm bài thay vì trả lời:

> Original Plan: 1. Let Darrell's current age be 7x and Allen's be 11x. […]
> Feedback: The original plan is correct. […]

**`hide_instr`**, Judger giải bài:

> […] Allen's age 10 years from now is 99 + 10 = 109. **\boxed{109}**

## 5. Được phép kết luận đến đâu

**H1 gần như đúng theo cấu trúc.** Không thấy mệnh lệnh của Critic thì khó biết mẫu của Critic. Thông tin thật nằm ở H3, H4, H5.

**H4 là kết quả đáng chú ý nhất.** Ở `hide_instr_read`, KV của các token đứng sau được tính khi đã đọc mệnh lệnh, nhưng Judger không sao chép nếu không nhìn thấy chính các ô mệnh lệnh. Phạm vi: chỉ đo qua triệu chứng sao chép mẫu.

*Bổ sung 29/12:* mệnh lệnh của Critic đứng **sau** câu hỏi, nên chỉ các token của Refiner có thể mang nó. H4 chưa kiểm trường hợp nội dung đứng sau mệnh lệnh; LatentRemedy (arXiv 2610.18014) có dấu hiệu nhiễm trong bố cục đó. Sẽ kiểm ở TN1 của [SCOPE_METHOD_PLAN_VI.md](SCOPE_METHOD_PLAN_VI.md).

**H2 yếu hơn con số p.** `hide_rand` rút từ mệnh lệnh và câu hỏi, nên đã che khoảng 59% token mệnh lệnh. So sánh này chủ yếu cho thấy che hết thì hơn che một phần. `hide_q` che ít token hơn (183 so với 263).

**Chưa có nội dung nào để giữ.** Sender không sinh văn bản, nên sau khi che mệnh lệnh, KV chủ yếu còn khối system và câu hỏi lặp lại. Thí nghiệm **không** cho thấy che mệnh lệnh vẫn giữ được thông tin có ích của sender.

**Đây không phải tính chất riêng của KV.** Với m = 0, chuyển KV bằng ghép các prompt thành một prompt dài ([kiểm trên 5 câu](runs/scope/concat_equiv.txt)). Kết quả nói về việc chuyển nguyên cả prompt.

**Độ chính xác: không quy cho mệnh lệnh.** `hide_instr` hơn `full` 12 câu (p = 0,017, thăm dò, chưa hiệu chỉnh). Nhưng `hide_q` vẫn sao chép 96% mà cũng hơn 9 câu, `hide_rand` hơn 10, `dummy` hơn 5. So sánh sau khi thấy dữ liệu: [posthoc.py](runs/scope/main/posthoc.py).

**Phạm vi hẹp:** một model nhỏ, một bài toán, một seed, một câu trả lời giả.

## 6. Sai lệch so với kế hoạch

Chi tiết ở [CHANGES.md](runs/scope/main/CHANGES.md).

- Sau 28 câu, đổi cách giữ KV và cỡ batch vì tràn bộ nhớ GPU. Điều kiện và ngưỡng giữ nguyên. Lớp cache mới khớp tuyệt đối; đổi cỡ batch làm khác 1,2% bước lấy mẫu. 28 câu đầu không sinh lại.
- Đã xem số tạm ở n = 28 và n = 37. Không dừng sớm, không đổi ngưỡng.
- Lượt chạy dừng ở 37 câu ngày 26/12 và chạy tiếp ngày 28/12.
- `hide_rand` là đối chứng thiết kế chưa tốt (mục 5).

## 7. Bước tiếp theo

Bảng quyết định đã đăng ký chỉ tới: chuỗi 2, 4, 8 agent và một bài toán đo được tác hại. Đề xuất thêm (chưa đăng ký, chưa duyệt):

1. **Đối chứng sạch cho H2:** chỉ che mệnh lệnh của Critic, so với chỉ che mệnh lệnh của Planner hoặc Refiner. Dùng lại harness.
2. **Cho sender sinh nội dung thật** trước khi làm chuỗi dài, để có thứ cần giữ.
3. **Đối chứng bằng văn bản:** chỉ chuyển câu trả lời của sender, không chuyển prompt. Nếu nó làm tốt bằng che ô KV thì che ô không có đóng góp.
