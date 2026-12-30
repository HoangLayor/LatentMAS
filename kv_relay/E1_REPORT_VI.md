# E1: kết quả và insight (25/12/2026)

Tiền đăng ký: [E1_PREREG_VI.md](E1_PREREG_VI.md). Bảng đầy đủ: [runs/e1/main/E1_RESULTS_VI.md](runs/e1/main/E1_RESULTS_VI.md). Phân tích thăm dò: `python e1_explore.py` (đầu ra ở [runs/e1/main/E1_EXPLORE.txt](runs/e1/main/E1_EXPLORE.txt)).

Qwen3-4B nf4, một sender, một receiver, 250 mẫu mỗi bộ, 0 lỗi. Ngân sách danh nghĩa 25% nhưng do làm tròn theo câu nên **thực giữ 40% (SQuAD) và 30% (HotpotQA)** token database.

## 1. Kết luận ngắn

- **Chọn gì** quyết định kết quả. **Gửi ở dạng nào** (KV hay văn bản) không tạo khác biệt có lợi cho KV.
- Cách chấm tốt nhất: attention theo câu hỏi **trừ** attention theo một câu hỏi trung tính. Đạt 95% (SQuAD) và 93% (HotpotQA) mức của toàn bộ KV.

## 2. EM (%)

| Receiver nhận | SQuAD | HotpotQA |
|---|---|---|
| Toàn bộ, văn bản | 70,0 | 56,4 |
| Toàn bộ, KV | 69,6 | 54,8 |
| Chỉ câu hỏi | 6,8 | 17,6 |
| KV, token rời, attention | 46,8 | 43,2 |
| KV, câu, attention | 58,0 | 44,4 |
| KV, câu, từ trùng | 60,4 | 43,6 |
| **KV, câu, attention trừ trung tính** | **66,4** | **50,8** |
| Văn bản của đúng các câu đó | 68,8 | 52,0 |

## 3. Giả thuyết đã đăng ký

| Giả thuyết | SQuAD | HotpotQA |
|---|---|---|
| U: câu hơn token rời | **ủng hộ** (+11,2) | chưa kết luận (+1,2) |
| S1: attention khác đếm từ trùng | chưa kết luận (−2,4) | chưa kết luận (+0,8) |
| S2: trừ trung tính giúp | **ủng hộ** (+8,4) | **ủng hộ** (+6,4) |
| X: KV mang ngữ cảnh đã bỏ, có lợi | chưa kết luận (+0,4) | chưa kết luận (+3,6; p Holm 0,16) |
| T: KV khác văn bản | chưa kết luận (−3,6) | chưa kết luận (+2,0) |

Theo bảng quyết định: chọn theo câu; giữ attention kèm trừ trung tính; **không** được nói gửi KV vì nó mang thêm ngữ cảnh; không có bằng chứng lợi ích accuracy của KV so với văn bản.

## 4. Thăm dò (khớp mềm, chưa hiệu chỉnh nhiều phép so sánh)

**a. Lỗi chính là bỏ mất câu chứa đáp án.** Còn câu đó thì đúng 74–89%, mất thì 7–29%. Chỉ giữ đúng câu đó (dùng nhãn) đã bằng toàn bộ KV: 71,2 so với 71,2 (HotpotQA), 85,9 so với 85,5 (SQuAD). Trừ trung tính giữ được câu đó nhiều nhất:

| Cách chấm | Giữ được câu đáp án, SQuAD | HotpotQA |
|---|---|---|
| attention | 82% | 69% |
| từ trùng | 88% | 68% |
| attention trừ trung tính | 94% | 85% |

**b. Nội dung gây hại có thật nhưng nhỏ.** 9/226 (4%) và 7/241 (3%) mẫu sai khi có toàn bộ (cả KV lẫn văn bản), đúng khi chỉ có câu đáp án. Ở dạng văn bản, cắt còn câu đáp án lãi khoảng 4 điểm (sửa:làm hỏng = 20:11 và 17:7). Ở dạng KV thì hoà (16:16 và 9:8).

**c. KV gần như không mang nội dung đã bỏ.** Xét mẫu mà chuỗi đáp án chỉ nằm trong phần bị bỏ:

| Số mẫu đúng | HotpotQA (74 mẫu) | SQuAD (34 mẫu) |
|---|---|---|
| Toàn bộ KV | 46 | 27 |
| KV của câu được chọn | 7 | 3 |
| KV tính lại (không thấy phần bỏ) | 6 | 4 |
| Văn bản của câu được chọn | 8 | 4 |
| Chỉ câu hỏi | 4 | 3 |

Value có lệch đáng kể (24–36%) nhưng độ lệch hiếm khi thành thông tin dùng được. Vẫn có ca thật: HotpotQA #121, câu được giữ chỉ ghi "the new king in 1714"; KV trả lời đúng "George I", KV tính lại và văn bản trả lời "William III".

**d. Trên SQuAD, văn bản còn nhỉnh hơn KV** với cùng câu (chỉ KV đúng : chỉ văn bản đúng = 5:15, 3:10, 5:16 cho ba cách chấm). HotpotQA lẫn lộn.

## 5. Ý nghĩa cho hướng đa agent

- Đầu tư vào **chọn nội dung theo nhu cầu**. Trừ trung tính là tín hiệu "nhu cầu riêng của câu hỏi này" đầu tiên có bằng chứng. Bước tự nhiên: thay câu trung tính bằng nhu cầu của role khác hoặc điều receiver đã biết (E2).
- Không dựng bài báo trên "KV mang nhiều hơn văn bản". KV chỉ còn có thể lợi về thời gian tính khi có từ hai receiver hoặc chuỗi dài; E1 không đo.
- Ở độ sâu 1 và context ngắn, nội dung gây hại nhỏ. Giả thuyết "càng sâu càng nặng" **chưa được kiểm**; cần thí nghiệm độ sâu chuỗi.

## 6. Hạn chế

Một model lượng tử hoá, một mức ngân sách, context tối đa 843 token, sender và receiver cùng một câu hỏi (chưa có bất đối xứng vai trò).
