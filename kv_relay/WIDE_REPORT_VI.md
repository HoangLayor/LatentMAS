# WIDE: kiểm chứng 20 head trên 500 HotpotQA và 500 MuSiQue

Chạy ngày 30/12/2026. Thiết kế khóa trước khi chạy: [WIDE_PREREG_VI.md](WIDE_PREREG_VI.md). Số liệu đầy đủ: [WIDE_TEST.txt](runs/wide/WIDE_TEST.txt), danh sách head: [HEADS.txt](runs/wide/HEADS.txt).

## 1. Kết luận

1. **20 head tìm được trước đó hơn E1 (1152 head) cả về EM lẫn độ phủ bằng chứng**, ở cùng 19% KV. EM: 30,1 → 34,1 (p Holm < 0,001). Thí nghiệm BENCH chỉ có 200 question nên chưa kết luận được điều này.
2. **Chọn lại 20 head từ tập rộng hơn không cải thiện thêm.** EM 34,0 so với 34,1; 17/20 head trùng nhau.
3. **Vẫn mất chất lượng so với full KV.** Gửi 19% KV: thấp hơn khoảng 14 điểm EM. Gửi 34% KV: thấp hơn khoảng 4 điểm, và mức kém này có ý nghĩa thống kê. Nhận xét "33% KV gần như bằng full KV" ở BENCH không còn đúng.

## 2. Vì sao làm và giả thuyết

BENCH thấy EM tăng khoảng 4 điểm nhưng 200 question là quá ít để kết luận. Ngoài ra, 20 head khi đó chọn từ 300 question, nên chưa rõ tập lớn hơn có cho head tốt hơn không.

Giả thuyết (budget 10%): 20 head cũ và 20 head mới đều hơn E1 về EM (H1, H2) và độ phủ bằng chứng trên HotpotQA (H3, H4); hai danh sách head cho EM khác nhau (H5).

## 3. Cách làm

| | HotpotQA | MuSiQue | Dùng để |
|---|---|---|---|
| Tập tìm head rộng | 500 | 500 | Chọn 20 head mới (gồm 300 question của BENCH và 700 question mới) |
| Tập test | 500 | 500 | Chỉ đánh giá, chưa từng được chạy |

Test không trùng question, đoạn văn hay câu hỏi con với bất kỳ tập nào dùng để chọn head. Danh sách head mới được khóa trước khi test bắt đầu.

| Cấu hình | Nghĩa |
|---|---|
| Full KV | Gửi KV của cả đoạn văn |
| E1 | Chấm câu bằng trung bình cả 1152 head |
| 20 head cũ, hình 3 (`LOC`) | Chọn từ 222 question, nhãn: câu có chuỗi đáp án |
| 20 head cũ, hình 7 (`B`) | Chọn từ 300 question, nhãn: câu bằng chứng |
| 20 head mới (`W`) | Chọn từ 1000 question, nhãn và quy tắc như hình 7 |

**Nhãn bằng chứng.** HotpotQA: câu trong `supporting_facts` của benchmark. MuSiQue không có nhãn câu; ta suy ra từ nhãn đoạn và đáp án từng bước.

**Độ phủ bằng chứng** là phần câu bằng chứng được gửi. Ví dụ question cần 2 câu mà chỉ gửi 1 câu thì độ phủ là 50%.

## 4. Kết quả

### 4.1. Bảng chính

| Budget | Cấu hình | KV gửi thật | Độ phủ HotpotQA | Độ phủ MuSiQue | EM HotpotQA | EM MuSiQue | EM gộp |
|---|---|---|---|---|---|---|---|
| 10% | E1 | 19% | 55,2 | 50,6 | 40,2 | 20,0 | 30,1 |
| 10% | 20 head cũ, hình 3 | 19% | 60,0 | 54,8 | 47,2 | 25,0 | 36,1 |
| 10% | 20 head cũ, hình 7 | 19% | 61,1 | 55,4 | 44,8 | 23,4 | 34,1 |
| 10% | 20 head mới | 19% | 60,3 | 55,9 | 45,0 | 23,0 | 34,0 |
| 25% | E1 | 34% | 80,5 | 74,7 | 50,4 | 32,0 | 41,2 |
| 25% | 20 head cũ, hình 3 | 34% | 86,5 | 78,1 | 52,6 | 35,2 | 43,9 |
| 25% | 20 head cũ, hình 7 | 34% | 87,9 | 79,4 | 52,8 | 34,4 | 43,6 |
| 25% | 20 head mới | 34% | 88,4 | 79,8 | 53,0 | 34,8 | 43,9 |
| – | Full KV | 100% | 100 | 100 | 56,8 | 38,8 | 47,8 |

KV gửi thật cao hơn budget vì gửi trọn câu và kèm 24 token system prefix. Độ phủ MuSiQue tính trên 499 question; 1 question không suy ra được câu bằng chứng.

### 4.2. Giả thuyết

| | So sánh ở budget 10% | Chênh lệch [KTC 95%] | Thắng : thua | p Holm | Kết quả |
|---|---|---|---|---|---|
| H1 | Head hình 7 với E1, EM | +4,0 [+2,2; +5,8] | 62 : 22 | 0,00005 | Được ủng hộ |
| H2 | Head mới với E1, EM | +3,9 [+2,0; +5,7] | 64 : 25 | 0,00009 | Được ủng hộ |
| H3 | Head hình 7 với E1, độ phủ HotpotQA | +5,9 [+4,2; +7,7] | 85 : 20 | 0,00005 | Được ủng hộ |
| H4 | Head mới với E1, độ phủ HotpotQA | +5,1 [+3,3; +6,9] | 84 : 25 | 0,00005 | Được ủng hộ |
| H5 | Head mới với head hình 7, EM | −0,1 [−1,1; +0,9] | 13 : 14 | 1,0 | Không thấy khác biệt |

Từ đây trở xuống là thăm dò, p chưa hiệu chỉnh.

### 4.3. Từng bộ và từng loại question

- **Từng bộ, budget 10%, head hình 7 so với E1:** HotpotQA +4,6 EM (p < 0,001), MuSiQue +3,4 EM (p = 0,009). Độ phủ MuSiQue +4,8 (p < 0,001) theo nhãn suy ra.
- **MuSiQue theo nhãn đoạn có sẵn:** tỉ lệ đoạn đúng có ít nhất một câu được gửi, ở budget 10%, là 62,7 (E1), 64,4 (hình 7; p = 0,07) và 64,6 (head mới; p = 0,03). Mức tăng nhỏ. Ở BENCH, chỉ số này của 20 head còn thấp hơn E1.
- **HotpotQA, loại bridge (390 question):** E1 32,6 → head hình 7 38,7. **Loại comparison (110 question):** 67,3 → 66,4, không tăng. Với loại comparison, full KV cũng chỉ đạt 67,3.
- **MuSiQue 3 bước (66) và 4 bước (32):** ở budget 10%, E1 đạt 13,6 và 18,8; head hình 7 đạt 22,7 và 21,9. Quá ít question để kết luận.

### 4.4. Head hình 3 có EM cao nhất ở budget 10%

36,1 so với 34,1 (hình 7, p = 0,02) và 34,0 (head mới, p = 0,02), trong khi độ phủ bằng chứng của nó không cao hơn. Ở budget 25% không còn khác biệt.

Một cách giải thích: head hình 3 được chọn để tìm câu **có chuỗi đáp án**, và nó giữ loại câu này thường xuyên hơn:

| Budget 10%, 937 question có câu chứa chuỗi đáp án | E1 | Hình 3 | Hình 7 | Head mới |
|---|---|---|---|---|
| Có gửi câu chứa chuỗi đáp án (%) | 45,0 | **56,8** | 53,3 | 52,3 |

Khi chỉ gửi được một hai câu, câu chứa đáp án có ích cho EM hơn câu nối trung gian. Đây là giả thuyết mới, cần một tập test khác để xác nhận.

### 4.5. Danh sách head có ổn định không?

- Head mới trùng 17/20 với hình 7 và 7/20 với hình 3. Con số 17/20 có phần được lợi vì tập rộng chứa sẵn 300 question của hình 7.
- Kiểm tra không bị lợi này: xếp hạng lại 1152 head trên 1000 question test. Cả 20 head của hình 7 đều nằm trong top 50, 14 head trong top 20. L23H10 đứng thứ nhất ở cả hai lần.
- Head hình 3: 15/20 trong top 50, hạng thấp nhất là 144 (L17H25). Bảng xếp hạng này dùng nhãn bằng chứng, khác với nhãn đã dùng để chọn hình 3.

## 5. Ví dụ

**20 head đúng, E1 sai (HotpotQA, bridge).** *What two positions did the man who broke Buzz Arlett's home run record play?* Đáp án: first baseman and third baseman. Budget 10%.

| Cấu hình | Câu được gửi | Receiver trả lời |
|---|---|---|
| E1 | Hai câu về Buzz Arlett, trong đó một câu nói kỷ lục bị Mike Hessman vượt | "power hitter and pitcher" (sai) |
| Cả ba bản 20 head | Câu nói Mike Hessman vượt kỷ lục **và** câu "Mike Hessman… first baseman and third baseman" | Đúng |

**Head hình 3 đúng, head hình 7 và head mới sai (MuSiQue).** *Who is the father of the person that Crockett County is named after?* Đáp án: John Crockett. Budget chỉ đủ một câu.
- Hình 3 gửi "John Crockett… the father of David 'Davy' Crockett" → đúng.
- Hình 7 và head mới gửi "Crockett County… named for… Davy Crockett" → trả lời "Davy Crockett" (sai).

Cả hai câu đều là bằng chứng, nên độ phủ bằng nhau, nhưng chỉ một câu có đáp án.

Hai ví dụ được chọn để minh họa, không phải mẫu ngẫu nhiên.

## 6. Insight

1. **Khoảng 300 question có nhãn là đủ để chọn 20 head** cho model này. Thêm 700 question không làm EM tăng.
2. **Lợi ích của 20 head lớn nhất khi budget nhỏ:** +4 điểm EM ở 19% KV, +2,4 điểm ở 34% KV.
3. **Lợi ích đến từ question cần nối hai câu** (loại bridge), không đến từ loại comparison.
4. **Phần lớn khoảng cách với full KV ở budget 10% vẫn còn:** 20 head lấy lại 4 trong 17,7 điểm mà E1 mất.

## 7. Giới hạn

- Một model 4B 4-bit; đoạn văn ngắn (trung vị 474 token, dài nhất 1305).
- Gửi KV được mô phỏng bằng attention mask. Chưa đo thời gian và bộ nhớ.
- Test MuSiQue có 80% question 2 bước (bộ gốc khoảng 52%), nên dễ hơn bộ gốc.
- Nhãn câu của MuSiQue là do ta suy ra.
- Đây không phải toàn bộ hai benchmark, mà là 500 question mỗi bộ.
- 20 head khác E1 ở cả việc chọn head lẫn cách xử lý (chỉ token của question, có chuẩn hóa). Mức tăng là của cả gói; BENCH đã tách riêng phần này.

## 8. Kiểm tra lại

- Hash của code, thiết kế và dữ liệu test khớp với lúc bắt đầu chạy.
- EM, McNemar và luật budget được tính lại bằng code riêng: các chênh lệch giống hệt. Bỏ ký hiệu LaTeX trong câu trả lời không đổi kết quả nào.
- Độ phủ HotpotQA tính lại trực tiếp từ vị trí ký tự của `supporting_facts`: lệch tối đa 0,1 điểm.
- So trùng giữa hai bộ với nhau (code tạo dữ liệu chỉ so trong từng bộ): 1 question MuSiQue của test dùng chung đoạn "King (miniseries)" với 1 question HotpotQA của tập tìm head rộng. Nó chỉ liên quan tới head mới (`W`), không liên quan tới head hình 3 và hình 7. Bỏ question này, H1 vẫn là +4,0.
- Một số question test dùng chung đoạn văn. Tính khoảng tin cậy theo nhóm question chung đoạn: H1 là [+2,1; +5,9], gần như không đổi.
