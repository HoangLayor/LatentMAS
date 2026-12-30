# E1: đơn vị chọn, cách chấm điểm, dạng gửi (tiền đăng ký)

Viết ngày 25/12/2026, **trước khi** chạy `e1_select.py` trên bất kỳ mẫu đánh giá nào. Không chỉnh ngưỡng sau khi thấy số liệu; nếu phải đổi, ghi ở báo cáo là *thay đổi sau khi thấy dữ liệu*.

## 1. Câu hỏi

Ở H5, giữ 25% token database theo attention chỉ đạt 55% (SQuAD) và 79% (HotpotQA) mức của toàn bộ database, và thua cách đếm từ trùng trên SQuAD. E1 trả lời:

1. **Đơn vị:** lỗi do chọn từng token rời rạc, hay do cách chấm điểm?
2. **Cách chấm:** khi cùng đơn vị là câu, attention có hơn đếm từ trùng không? Trừ attention của câu hỏi trung tính có giúp không?
3. **Ngữ cảnh trong KV:** KV của câu được chọn có mang thông tin từ những câu đã bỏ không?
4. **Dạng gửi:** gửi KV có hơn gửi văn bản của cùng các câu không?

## 2. Thiết lập

| Mục | Giá trị |
|---|---|
| Model | Qwen3-4B nf4 (compute bf16), không thinking, greedy, prompt terse, m = 0 |
| Dữ liệu | `data/squad_n512.jsonl`, `data/hotpot_n512.jsonl`, mẫu chỉ số **80 đến 329** (H5 đã dùng 0 đến 79). 250 mẫu mỗi bộ |
| Vai trò trong đề xuất | 250 mẫu này là **tập dev**. Calibration và test của E4 phải là mẫu mới |
| Ngân sách | k = ceil(25% số token database). Tập câu: thêm câu theo thứ hạng tới khi số token đạt ít nhất k. Tập token: **đúng bằng số token của tập câu cùng cách chấm** |
| Giải mã | Mọi điều kiện dùng chung một hàm greedy (`answer_pos`), tối đa 160 token |

Sender đọc `[chỉ dẫn] Database: <db> Question: <q>`. Database đứng trước câu hỏi, và attention là nhân quả, nên KV của database **không phụ thuộc câu hỏi**. Câu hỏi chỉ tác động qua việc chọn.

## 3. Cách chấm điểm

| Tên | Điểm của một token / câu |
|---|---|
| `attn` | Attention trung bình (mọi layer, head) từ các token `Question: q` và phần đuôi template tới token đó. Giống H5. Điểm câu = trung bình trên token của câu |
| `cattn` | `attn` trừ attention tương ứng của câu hỏi trung tính "What is this text about?" |
| `lex` | Trùng từ theo câu có trọng số IDF (như H5), không dùng model |
| `comb` | Cộng thứ hạng của `cattn` và `lex`; hoà thì ưu tiên `lex` |
| `ans` | Câu chứa đáp án (khớp theo ranh giới từ). **Dùng nhãn**, chỉ làm mốc. Bỏ qua đáp án yes/no và mẫu không có câu nào khớp. Với câu hỏi nhiều bước đây **không phải** cận trên |

`lex`, `comb`, `ans` chỉ có ở mức câu.

## 4. Điều kiện (17)

| Điều kiện | Receiver nhận gì |
|---|---|
| `A` | Toàn bộ database dạng văn bản |
| `C` | Chỉ câu hỏi |
| `db100` | KV của toàn bộ token database |
| `tok_attn`, `tok_cattn` | KV của các token rời |
| `kv_attn`, `kv_cattn`, `kv_lex`, `kv_comb`, `kv_ans` | KV của các câu được chọn, tính trong ngữ cảnh đầy đủ |
| `txt_attn`, `txt_cattn`, `txt_lex`, `txt_comb`, `txt_ans` | Văn bản `Database: <các câu> Question: q`, cách relay văn bản thông thường |
| `re_lex`, `re_ans` | Cùng token, cùng vị trí RoPE, cùng bố cục như `kv_*`, nhưng KV tính lại khi sender **chưa đọc các câu bị bỏ** |

`kv_x` và `re_x` chỉ khác nhau ở việc các câu bị bỏ có nằm trong ngữ cảnh lúc tính hay không. `kv_x` và `txt_x` khác cả ngữ cảnh lẫn bố cục prompt.

## 5. Giả thuyết và ngưỡng

Chỉ số chính: EM (khớp chính xác sau chuẩn hoá). Kết luận riêng cho từng bộ, không gộp.

| | So sánh | Được ủng hộ khi |
|---|---|---|
| **U** đơn vị | `kv_attn` so với `tok_attn` | hiệu > 0, p Holm < 0,05 |
| **S1** cách chấm | `kv_attn` so với `kv_lex` | hai phía: ghi hướng nào hơn, p Holm < 0,05 |
| **S2** trừ trung tính | `kv_cattn` so với `kv_attn` | hiệu > 0, p Holm < 0,05 |
| **X** ngữ cảnh | `kv_lex` so với `re_lex` | hiệu > 0, p Holm < 0,05 |
| **T** dạng gửi | `kv_lex` so với `txt_lex` | hơn: hiệu > 0, p Holm < 0,05. Tương đương: khoảng tin cậy 90% của hiệu nằm trong ±5 điểm |

Năm so sánh × hai bộ = 10 kiểm định McNemar chính xác, hiệu chỉnh Holm chung. Khoảng tin cậy: bootstrap 10 000 lần **theo đoạn database** (SQuAD có đoạn dùng chung giữa nhiều câu hỏi). Không đạt "hơn" cũng không đạt "tương đương" thì ghi **chưa kết luận được**.

`lex` được chọn trước làm tập dùng cho X và T vì nó tất định, có sẵn khi triển khai và không phụ thuộc kết quả của S1. X và T cũng được báo cáo trên `ans` (thăm dò).

## 6. Quyết định theo kết quả

| Kết quả | Thay đổi trong phương pháp |
|---|---|
| U đúng | Chọn theo câu |
| U sai | Đơn vị không phải nguyên nhân chính ở H5; xem lại cách chấm |
| `lex` hơn `attn` (S1) và S2 sai | Bỏ attention khỏi bước chấm điểm |
| S2 đúng hoặc `attn` hơn `lex` | Giữ attention (kèm trừ trung tính nếu S2 đúng) |
| X đúng | KV của một phần mang ngữ cảnh của phần còn lại: lý do để gửi KV thay vì gửi lại token |
| T: hơn | Phương pháp gửi KV, có lợi cả về accuracy |
| T: tương đương | Chỉ được tuyên bố lợi ích về thời gian, khi J ≥ 2 |
| T: thua | Phương pháp gửi văn bản; phần KV chuyển thành kết quả âm |

## 7. Phân tích thăm dò (không thuộc họ xác nhận)

- F1, "chứa đáp án" và khớp mềm (`followup_analysis.lenient`) cho mọi điều kiện. Thêm khớp mềm vì lượt chạy thử cho thấy EM chấm "60" sai khi đáp án chuẩn là "60 minutes".
- Độ lệch tương đối của V giữa `kv_x` và `re_x` trên các token được chọn.
- X tính riêng trên các mẫu có phần bị bỏ đứng **trước** phần được giữ (độ lệch V > 0). Ở các mẫu còn lại `re_lex` giống hệt `kv_lex` do attention là nhân quả (thấy ở lượt chạy thử), nên chúng làm loãng X.
- Số token thực giữ lại của từng cách chấm (ngân sách câu lệch nhẹ do làm tròn theo câu).

## 8. Kiểm tra dụng cụ trước khi chạy thật

`--selfcheck 1` trên mẫu 0 và 1 (ngoài tập đánh giá): tính lại KV với **toàn bộ** token database phải cho V lệch gần 0 và cùng đầu ra với `db100`. Không đạt thì sửa script trước khi chạy.

**Kết quả (25/12/2026):** đạt trên Qwen3-0.6B và Qwen3-4B nf4 (độ lệch 0,0000, cùng đầu ra ở 4/4 mẫu mỗi model). Đỉnh GPU 3,37 GiB, khoảng 34 giây mỗi mẫu, tức khoảng 4,7 giờ cho 500 mẫu. Hai mục khám phá ở mục 7 được bổ sung sau lượt chạy thử, trước khi có mẫu đánh giá nào.

## 9. Hạn chế biết trước

- Một model 4B nf4, một mức ngân sách, J = 1.
- SQuAD có đoạn ngắn: 25% thường chỉ là một đến hai câu.
- EM phạt đáp án đúng nhưng dài.
- E1 không nói gì về role, nhiều receiver hay kiến thức sẵn có. Đó là E2 và E3.

## 10. Thay đổi so với `PROPOSAL_PREREG_VI.md`

Dừng **G3** (chưa bắt đầu) và phần còn lại của **G2** (mới có 4 câu) trên GSM8K, người dùng đồng ý ngày 25/12/2026. Lý do: receiver đã thấy câu hỏi mà sender thấy, nên KV không mang thông tin mới; việc chọn vị trí ở đó không kiểm được giả thuyết "chọn theo nhu cầu". Kết quả G1, E5, H5 đã có được giữ nguyên.
