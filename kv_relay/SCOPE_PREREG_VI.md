# Phạm vi hiệu lực của KV: thí nghiệm mở đầu (tiền đăng ký)

Viết ngày 26/12/2026, **trước khi** chạy `scope_pilot.py` trên bất kỳ câu đánh giá nào. Không chỉnh ngưỡng sau khi thấy số liệu; nếu phải đổi, ghi ở báo cáo là *thay đổi sau khi thấy dữ liệu*.

## 1. Câu hỏi

Trong LatentMAS với m = 0, KV chuyển cho Judger chứa cả mệnh lệnh đã viết cho Planner, Critic và Refiner. Ở các lượt chạy cũ (`runs/phase2/paper_like_local`, Qwen3-0.6B, 30 câu GSM8K), Judger viết câu trả lời theo mẫu "Original Plan / Feedback" của Critic ở 30/30 câu khi nhận KV, và 0/30 khi không nhận.

Thí nghiệm này hỏi: **phần nào của KV làm Judger làm việc của Critic?** Mệnh lệnh, hay việc lượt của sender còn bỏ ngỏ (chưa có câu trả lời)?

**Đính chính phải nhớ khi đọc số cũ:** điều kiện `sender_closed` cũng có 0/30, nhưng ở đó **không đầu ra nào có `</think>`**, nên phần kết luận (nơi mẫu xuất hiện) chưa bao giờ được viết. Con số đó không chứng tỏ việc đóng lượt ngăn được sao chép.

## 2. Thiết lập

| Mục | Giá trị |
|---|---|
| Model | Qwen3-0.6B, bf16, có thinking ở Judger (prompt kết thúc bằng `<think>`), tối đa 2048 token |
| Pipeline | Prompt tuần tự của repo, m = 0, sender không thêm `<think>` (giống `sender_think_mode=omit`) |
| Lấy mẫu | temperature 0,6, top_k 20, top_p 0,95 (như `generate` của các lượt cũ), một seed (1) |
| Ghép cặp | Tám điều kiện của một câu chạy chung một batch và **dùng chung số ngẫu nhiên** ở mỗi bước |
| Dữ liệu | GSM8K test, chỉ số **0 đến 99**, chạy theo thứ tự. 0–29 là các câu đã dùng để nảy ra giả thuyết; 30–99 là câu mới |

Cách giấu: ô KV bị giấu được che bằng attention mask đối với mọi người đọc phía sau. Vị trí RoPE giữ nguyên.

## 3. Vùng token của mỗi sender

`sys` (khối system) · `hdr` (`<|im_start|>user`) · `pre` (mệnh lệnh trước câu hỏi, chỉ Planner có) · `q` (dòng câu hỏi) · `post` (mệnh lệnh sau câu hỏi) · `tail` (`<|im_end|><|im_start|>assistant`).

Chú ý là nhân quả: mọi token đứng sau mệnh lệnh đều được tính khi đã đọc mệnh lệnh. Vì vậy "phần mang mệnh lệnh" gồm `pre`, `post` và `tail`.

## 4. Điều kiện (8)

| Tên | Judger và các sender sau thấy gì |
|---|---|
| `solo` | Không có KV |
| `full` | Toàn bộ KV (tương đương `prompt_kv_sender_omit`) |
| `hide_instr` | **Quy tắc đề xuất:** mỗi agent thấy mệnh lệnh của chính nó; `pre`+`post`+`tail` của các agent trước bị giấu |
| `hide_instr_read` | KV tính như `full`; chỉ Judger bị che `pre`+`post`+`tail`. Kiểm xem mệnh lệnh có lan sang các token sau hay không |
| `hide_tail` | Chỉ giấu `tail` |
| `hide_q` | Chỉ giấu `q` (đối chứng tính đặc hiệu) |
| `hide_rand` | Giấu ngẫu nhiên, mỗi sender đúng số token như `hide_instr`, chọn trong `pre`+`q`+`post`+`tail` (đối chứng cùng số lượng) |
| `dummy` | Không giấu gì; sau mỗi lượt sender thêm câu trả lời giả `I have completed my task.<\|im_end\|>` |

## 5. Chỉ số

- **Sao chép mẫu (chính):** đầu ra chứa cả "original plan" và "feedback" (không phân biệt hoa thường), đúng định nghĩa `plan_feedback` của `run_paperlike.py`.
- **Cổng hợp lệ:** tỉ lệ đầu ra có `</think>`.
- **Phụ:** đúng đáp án (cùng cách trích của repo), có `\boxed`, số token sinh ra.

## 6. Giả thuyết và ngưỡng

"**Hết sao chép**" = tỉ lệ sao chép ≤ 10%, tỉ lệ `</think>` ≥ 70%, và McNemar so với `full` có p Holm < 0,05.
"**Không hết**" = tỉ lệ sao chép ≥ 50%. Ở giữa ghi là **giảm một phần**.

| | Nội dung | Được ủng hộ khi |
|---|---|---|
| **R0** tái lập | `full` và `solo` giống lượt cũ | sao chép `full` ≥ 80% và `solo` ≤ 5%. **Không đạt thì dừng, không diễn giải phần còn lại** |
| **H1** quy tắc | `hide_instr` hết sao chép | như định nghĩa trên |
| **H2** đặc hiệu | `hide_instr` sao chép ít hơn `hide_q` và hơn `hide_rand` | cả hai McNemar p Holm < 0,05 |
| **H3** lượt bỏ ngỏ | `dummy` hết sao chép | như định nghĩa trên |
| **H4** lan truyền | `hide_instr_read` sao chép nhiều hơn `hide_instr` | McNemar p Holm < 0,05 |
| **H5** đuôi | chỉ `hide_tail` đã hết sao chép | như định nghĩa trên |

Sáu kiểm định McNemar chính xác được hiệu chỉnh Holm chung: `full`–`hide_instr`, `full`–`dummy`, `full`–`hide_tail`, `hide_instr`–`hide_q`, `hide_instr`–`hide_rand`, `hide_instr_read`–`hide_instr`. Phân tích chính dùng cả 100 câu; phân tích độ nhạy dùng 30–99. Độ chính xác chỉ là **thăm dò** (không đủ lực thống kê).

## 7. Quyết định theo kết quả

Xét theo thứ tự:

| Kết quả | Việc tiếp theo |
|---|---|
| R0 không đạt | Tìm lý do không tái lập |
| H3 được ủng hộ | Câu trả lời giả là đủ: cách sửa quá đơn giản. Hướng này chỉ còn là bài chẩn đoán |
| H5 được ủng hộ | Thủ phạm là đuôi sinh văn bản: chỉ cần cắt đuôi. Hướng thu hẹp còn "KV trạng thái" |
| H1 và H2 được ủng hộ, H3 và H5 không | Hướng chính đứng vững: làm tiếp chuỗi 2, 4, 8 agent và một bài toán đo được tác hại |
| H1 không được ủng hộ | Mệnh lệnh đã ngấm vào KV nội dung: thử đổi thứ tự prompt (nội dung trước, mệnh lệnh sau) |

## 8. Hạn chế biết trước

- **H1 gần như đúng theo cấu trúc.** Giấu hết mệnh lệnh của Critic ngay từ lúc tính thì Judger khó biết mẫu. Thông tin thật nằm ở H3, H4 và H5.
- `q` của Planner đứng sau `pre` của Planner, nên vẫn mang mệnh lệnh của Planner trong `hide_instr`.
- Sao chép mẫu là triệu chứng, chưa phải tác hại: trên GSM8K độ chính xác trước đây không giảm (19 so với 20).
- Một model 0.6B, một seed, một bài toán, một câu trả lời giả.

## 9. Kiểm tra dụng cụ (đã chạy, trên câu 1000 và 1001)

KV của harness so với pipeline gốc của repo lệch 0,0; batch so với chạy riêng KL ≤ 2e-16, cùng argmax 8/8; ghi nhiễu vào ô bị giấu không đổi logit; ranh giới vùng token đúng khi giải mã ngược; `hide_rand` giấu đúng số token. Đo tốc độ trên câu 1002: 77 giây, đỉnh GPU 2,52 GiB (chỉ xem số token, không xem đầu ra).

## 10. Khác với bản đã nói với người dùng

Thêm `solo` và `full` chạy lại trong cùng harness, thêm `hide_instr_read` và `hide_tail`; tăng từ 30 lên 100 câu. Lý do: tách được lan truyền và vai trò của đuôi, và có câu mới chưa dùng để nảy ra giả thuyết.
