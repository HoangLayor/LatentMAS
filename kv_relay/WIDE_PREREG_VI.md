# WIDE: kiểm chứng 20 head trên 500 question mỗi bộ (thiết kế khóa trước khi chạy)

Viết ngày 30/12/2026, **trước khi** chạy model trên các question dưới đây. Code: [prep_wide.py](prep_wide.py), [wide_run.py](wide_run.py), [wide_stats.py](wide_stats.py).

## 1. Câu hỏi

1. 20 head tìm được trước đó có còn hơn 1152 head trên tập test lớn hơn nhiều không, và EM có tăng không? (BENCH chỉ có 200 question nên không đủ để đo EM.)
2. Chọn 20 head từ một tập rộng hơn có tốt hơn không, và có ra cùng những head đó không?

## 2. Dữ liệu

| | HotpotQA | MuSiQue |
|---|---|---|
| Tập tìm head rộng | 500 = 150 question của BENCH + 350 mới | 500 = 150 + 350 |
| Tập test | 500 mới | 500 mới |

- Test không trùng id, tên đoạn, nội dung đoạn (kể cả gây nhiễu) hay câu hỏi con với: tập tìm head rộng, tập tìm head của BENCH, tập dev của LOC. Code tự kiểm tra. Không question test nào từng được chạy trước đây.
- MuSiQue: đoạn văn của test có thể đã xuất hiện trong tập **test** của các thí nghiệm trước (không dùng để chọn head), và các question test có thể dùng chung đoạn với nhau.
- Luật trên chỉ còn 66 question 3 bước và 32 question 4 bước, nên test MuSiQue nghiêng về 2 bước (khoảng 80%, bộ gốc 52%). Kết quả được báo theo số bước.
- Đoạn văn: mọi đoạn đúng + 2 đoạn gây nhiễu, như trước. Nhãn bằng chứng như BENCH: HotpotQA `supporting_facts`; MuSiQue **không có nhãn câu**, ta suy ra từ nhãn đoạn và đáp án từng bước.

## 3. Cấu hình

| Tên | 20 head lấy từ đâu |
|---|---|
| `E1` | Không chọn, trung bình 1152 head |
| `LOC` | Hình 3: 222 question, nhãn chuỗi đáp án |
| `B` | Hình 7: 300 question, nhãn bằng chứng |
| `W` | **Tập rộng: 1000 question**, nhãn và quy tắc giống `B` |
| `full` | Gửi cả đoạn văn |

Budget 10% (chính) và 25%. Model, prompt, cách tách câu, số head (20) giữ nguyên. `LOC` và `B` không được chọn lại.

## 4. Giả thuyết (budget 10%, hai phía, Holm trên 5)

| | So sánh | Chỉ số | Dữ liệu |
|---|---|---|---|
| **H1** | B hơn E1 | EM | gộp 1000 |
| **H2** | W hơn E1 | EM | gộp 1000 |
| **H3** | B hơn E1 | độ phủ câu bằng chứng | HotpotQA (nhãn câu thật) |
| **H4** | W hơn E1 | độ phủ câu bằng chứng | HotpotQA |
| **H5** | W khác B | EM | gộp 1000 |

EM: McNemar chính xác. Độ phủ: kiểm định đổi dấu theo cặp, bootstrap. Với EM, nếu khoảng 8% question khác nhau thì phát hiện được chênh lệch từ khoảng 3 điểm.

Chỉ báo kèm (thăm dò): từng bộ, `LOC`, budget 25%, MuSiQue theo nhãn suy ra và theo nhãn đoạn, theo số bước, so với full KV, mức trùng giữa các danh sách head, và thứ hạng của head cũ khi chấm lại trên question mới.

## 5. Giới hạn biết trước

Một model 4B 4-bit, đoạn văn ngắn, gửi KV mô phỏng bằng mask. Vì các question MuSiQue có thể dùng chung đoạn, khoảng tin cậy của nó có thể hơi hẹp.
