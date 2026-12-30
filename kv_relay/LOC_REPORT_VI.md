# LOC: tìm câu chứa đáp án để nén KV

Chạy ngày 29–30/12/2026. Thiết kế khóa trước: [LOC_PREREG_VI.md](LOC_PREREG_VI.md). Số liệu gốc: [dev](runs/loc/dev/LOC_DEV.txt), [test](runs/loc/bud_test/BUD_TEST.txt), [kiểm tra thêm](runs/loc/bud_test/BUD_EXTRA.txt), [ví dụ](runs/loc/bud_test/BUD_EXAMPLES.txt).

## 1. Kết luận

- **20 attention head chọn trước tìm câu chứa đáp án tốt hơn E1, và EM tăng theo.** Cùng gửi 26% KV: EM 40,3 → 44,3 (p = 0,006).
- Lợi ích nằm ở HotpotQA và MuSiQue. SQuAD không đổi.
- **Độ tự tin của receiver không cho biết khi nào đã đủ KV.** Budget theo từng câu hỏi không hơn budget cố định.
- Nén mạnh vẫn mất điểm: 26% KV thấp hơn full KV 10,9 điểm EM.

## 2. Cấu hình

Sender đọc đoạn văn và tạo KV cache. Receiver chỉ có question và phần KV được gửi. Model Qwen3-4B nf4, greedy, không latent step.

| Tên | Nội dung gửi |
|---|---|
| `none` | Không có KV của đoạn văn |
| `E1` | Các câu có điểm cao nhất; điểm = attention(question) − attention(câu hỏi trung tính), trung bình cả 1152 head |
| `X` | Như E1 nhưng chỉ dùng 20 head chọn trên dev (layer 17–24) |
| `full` | Toàn bộ KV của đoạn văn |
| `ans` | Chỉ các câu chứa đáp án. Dùng nhãn nên chỉ để tham chiếu |

"@10" nghĩa là thêm câu tới khi đủ 10% token của đoạn văn. KV gửi thật cao hơn 10%, vì gửi trọn câu và kèm 24 token system prefix.

Chọn head trên dev (240 câu hỏi), xác nhận trên test (375 câu hỏi mới, 125 mỗi bộ). Trong đó 364 câu hỏi có câu chứa đáp án.

## 3. Kết quả test

| EM (%) | SQuAD | HotpotQA | MuSiQue | Gộp | KV gửi (gộp) |
|---|---|---|---|---|---|
| `none` | 9,6 | 12,8 | 0,8 | 7,7 | 8% (chỉ prefix) |
| `E1@10` | 62,4 | 38,4 | 20,0 | 40,3 | 26% |
| **`X@10`** | 61,6 | **44,8** | **26,4** | **44,3** | 26% |
| `X@15` | 61,6 | 48,8 | 32,8 | 47,7 | 30% |
| `E1@25` | 62,4 | 52,0 | 32,0 | 48,8 | 39% |
| `X@25` | 63,2 | 53,6 | 39,2 | 52,0 | 39% |
| `X@40` | 67,2 | 54,4 | 41,6 | 54,4 | 53% |
| `full` | 65,6 | 57,6 | 42,4 | 55,2 | 100% |

| Giả thuyết | Kết quả | Kết luận |
|---|---|---|
| **H1** X giữ được câu chứa đáp án nhiều hơn E1 ở mức 10% | 62,1 → 69,5 (+7,4; 31 thắng, 4 thua; p < 0,0001) | Được ủng hộ |
| **H2** EM của X cao hơn E1 ở mức 10% | 40,3 → 44,3 (+4,0; 21 thắng, 6 thua; p = 0,006) | Được ủng hộ |
| **H3** Budget theo độ tự tin hơn budget cố định cùng lượng KV | 47,7 so với 48,5 (−0,8; khoảng tin cậy 95% từ −3,3 đến +1,8) | Không được ủng hộ |

*Ví dụ H2 (HotpotQA #400):* "The band who released the debut album 'Tinted Windows' had their first performance in what city?"
- E1 gửi 56 token, có câu về buổi diễn của một album khác ở Birmingham → trả lời Birmingham, sai.
- X gửi 65 token, có câu "The first performance by the band was… in Tulsa, Oklahoma" → trả lời Tulsa, đúng.

*Ví dụ H3 (HotpotQA #410):* hỏi tên tài trợ của giải đấu. X@10 thiếu câu có "Carabao Cup", receiver trả lời "EFL Cup" với độ tự tin 0,9995.

## 4. Insight

1. **Giữ được câu chứa đáp án là điều kiện chính.** Với X@10, khi câu đó được gửi thì EM là 60%, khi bị bỏ chỉ còn 8%. Trong 51 câu hỏi có câu chứa đáp án mà full KV đúng còn X@10 sai, 39 câu là do câu đó bị bỏ.
2. **Ít head tốt hơn nhiều head.** Trên test, một head duy nhất (layer 21, head 11) giữ đúng 71,2%, còn cả 1152 head là 62,1%.
3. **Hỏi lại lần hai kèm câu vừa chọn làm kém đi** (dev: −5,0 điểm so với E1).
4. **Receiver thường tự tin cả khi thiếu bằng chứng.** Trong 102 câu hỏi bị bỏ câu chứa đáp án và trả lời sai, 61 câu vẫn có độ tự tin từ 0,65 trở lên.
5. **Đoạn văn thừa có thể gây nhiễu.** Ở MuSiQue, chỉ gửi câu chứa đáp án cho EM 52,5, full KV cho 41,8 (p = 0,011, trên cùng 122 câu hỏi). Đây là so sánh ngoài giả thuyết và cách gửi này dùng nhãn: nó cho thấy dư địa, không phải phương pháp.

## 5. Điều không được xác nhận hoặc cần sửa

- **Bỏ câu hỏi trung tính:** dev cho 73,9%, gần bằng X, nhưng test chỉ 64,0% (hơn E1 1,9 điểm, p = 0,36). Bản này còn khác X ở vị trí hỏi và cách gộp, nên chưa biết nguyên nhân. Giữ câu hỏi trung tính.
- **"Mức trần":** trước đây `ans` được gọi là mức trần. Cách gọi đó sai: `ans` chỉ là mốc tham chiếu.
- X@25 hơn E1@25 3,2 điểm (p = 0,043), nhưng không nằm trong giả thuyết đã khóa nên chỉ là gợi ý.
- X@40 thấp hơn full 0,8 điểm (p = 0,66). Không thấy khác biệt, chưa chứng minh được là bằng nhau.

## 6. Giới hạn

- Một model 4B nén 4 bit, một sender, đoạn văn ngắn (thường dưới 900 token).
- Chọn head cần 222 câu hỏi có nhãn. Head của model khác phải chọn lại.
- KV bị bỏ mới chỉ được che bằng mask. Chưa đo thời gian và bộ nhớ thật.
- **Không có tính mới ở việc chọn head:** QRHead (2506.09944) và CompressKV (2508.02401) đã làm. Budget theo từng input cũng đã có: ReFreeKV (2502.16886), GVote (2509.03136).

## 7. Chạy lại

`loc_run.py --split dev --n 80 --n_answers 40` → `loc_stats.py --write_heads` → `bud_run.py --order heads --n 125` → `bud_stats.py`, `bud_extra.py`. Sau dev, `loc_run.py` có thêm tham số `pos0`; mặc định giữ nguyên cách chạy của dev.
