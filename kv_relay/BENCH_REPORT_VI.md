# BENCH: tìm 20 head bằng nhãn benchmark, test trên HotpotQA và MuSiQue

Chạy ngày 30/12/2026. Thiết kế khóa trước khi chạy: [BENCH_PREREG_VI.md](BENCH_PREREG_VI.md). Số liệu đầy đủ: [BENCH_TEST.txt](runs/bench/BENCH_TEST.txt), danh sách head: [HEADS.txt](runs/bench/HEADS.txt).

> **Cập nhật.** Kiểm chứng trên 1000 question khác ([WIDE_REPORT_VI.md](WIDE_REPORT_VI.md)): EM của 20 head tăng có ý nghĩa thống kê (điểm 3 dưới đây), nhưng gửi 34% KV vẫn kém full KV khoảng 4 điểm (điểm 4 không lặp lại).

> **Cách gọi "nhãn benchmark" trong báo cáo này.** Chỉ HotpotQA có nhãn câu do benchmark cung cấp. **MuSiQue không có nhãn câu**, chỉ có nhãn đoạn và đáp án từng bước, nên nhãn câu của nó là do ta suy ra. Kết quả gộp vì vậy dựa một nửa trên nhãn suy ra. Xem mục 9.

## 1. Kết luận

1. **20 head tìm bằng nhãn benchmark giữ được nhiều bằng chứng hơn E1 (1152 head)** ở cùng 19% KV: 51,8% → 56,2% (p Holm = 0,015). Mức tăng rõ trên HotpotQA, chưa rõ trên MuSiQue.
2. **Chưa thấy khác biệt giữa hai loại nhãn** ở budget 10%: 55,3% và 56,2% (p = 0,34).
3. **EM chưa chứng minh được là tăng.** Cả hai bản 20 head cao hơn E1 khoảng 4 điểm, nhưng không đạt ý nghĩa thống kê.
4. **So với full KV:** gửi 19% KV thì EM thấp hơn khoảng 9 điểm. Gửi 33% KV thì EM gần như bằng (52,5 và 52,0).

## 2. Vì sao làm và giả thuyết

Trước đây 20 head được tìm bằng nhãn tự tạo: câu nào có chuỗi đáp án thì coi là câu cần tìm. Nhãn này có thể sai. Trong tập test, 45/148 câu khớp chuỗi của HotpotQA và 26/137 câu của MuSiQue không nằm ở chỗ benchmark coi là bằng chứng.

Giả thuyết: (H1) 20 head giữ được nhiều bằng chứng hơn E1; (H2) hai loại nhãn cho kết quả khác nhau; (H3) 20 head cho EM cao hơn E1.

## 3. Cách làm

| | HotpotQA | MuSiQue | Dùng để |
|---|---|---|---|
| Tập tìm head | 150 | 150 | Chọn 20 head |
| Tập test | 100 | 100 | Chỉ đánh giá |

**Không leakage.** Tập test không trùng question, tên đoạn, nội dung đoạn (kể cả đoạn gây nhiễu) hay câu hỏi con với tập tìm head và với mọi question đã chạy trước đây. Kiểm tra lại sau khi chạy: 0 đoạn trùng giữa 806 đoạn test và 1216 đoạn tìm head.

**Nhãn bằng chứng của benchmark:**
- HotpotQA: câu trong `supporting_facts`, do benchmark cung cấp.
- MuSiQue: benchmark chỉ gán nhãn đoạn. Ta lấy câu có đáp án của từng bước, trong đúng đoạn của bước đó. Nhãn này là suy ra.

**Chỉ số.** *Độ phủ bằng chứng* là phần bằng chứng được giữ lại, ví dụ giữ 1 trong 2 câu bằng chứng thì được 50%. *EM* là tỉ lệ trả lời khớp chính xác đáp án.

Model: Qwen3-4B nf4, greedy, không thinking.

## 4. Kết quả

| Cấu hình | Nghĩa | KV | Độ phủ HotpotQA | Độ phủ MuSiQue | Độ phủ gộp | EM HotpotQA | EM MuSiQue | EM gộp |
|---|---|---|---|---|---|---|---|---|
| Không gửi đoạn văn | Receiver chỉ có question | 5% | 0 | 0 | 0 | 19 | 4 | 11,5 |
| **Full KV** | Gửi cả đoạn văn | 100% | 100 | 100 | 100 | 69 | 35 | 52,0 |
| *Budget 10%* | | | | | | | | |
| E1 | Trung bình 1152 head | 19% | 58,4 | 45,2 | 51,8 | 56 | 22 | 39,0 |
| **20 head, nhãn tự tạo** (A) | Tìm head bằng khớp chuỗi đáp án | 19% | 63,8 | 46,8 | 55,3 | 61 | 24 | 42,5 |
| **20 head, nhãn benchmark** (B) | Tìm head bằng câu bằng chứng | 19% | 65,0 | 47,4 | **56,2** | 60 | 26 | **43,0** |
| 20 head, nhãn benchmark, mọi câu (C) | Thưởng khi mọi câu bằng chứng đều xếp cao | 19% | 64,7 | 48,3 | 56,5 | 61 | 23 | 42,0 |
| 1152 head, xử lý như bản 20 head (ALL) | Chỉ token của question, có chuẩn hóa | 20% | 49,0 | 39,8 | 44,4 | 48 | 20 | 34,0 |
| *Budget 25%* | | | | | | | | |
| E1 | | 34% | 85,2 | 71,9 | 78,6 | 66 | 35 | 50,5 |
| **20 head, nhãn tự tạo** (A) | | 34% | 88,6 | 73,7 | 81,1 | 67 | 38 | 52,5 |
| **20 head, nhãn benchmark** (B) | | 33% | 89,9 | 76,1 | 83,0 | 66 | 39 | 52,5 |
| C | | 34% | 90,0 | 77,8 | 83,9 | 66 | 40 | 53,0 |
| ALL | | 34% | 76,2 | 63,7 | 70,0 | 63 | 30 | 46,5 |
| *Tham chiếu* | | | | | | | | |
| Chỉ câu bằng chứng | Dùng nhãn, không triển khai được | 26% | 100 | 100 | 100 | 66 | 50 | 58,0 |

*KV đã tính 24 token system prefix luôn được gửi.*

### Kiểm định đăng ký trước (200 question, budget 10%, Holm trên 5)

| Giả thuyết | Chênh lệch | Khoảng tin cậy 95% | p | p Holm | Kết luận |
|---|---|---|---|---|---|
| H1a: A hơn E1, độ phủ | +3,5 | +0,4 đến +6,5 | 0,028 | 0,111 | Không đạt sau hiệu chỉnh |
| **H1b: B hơn E1, độ phủ** | **+4,4** | +1,6 đến +7,2 | 0,003 | **0,015** | **Được ủng hộ** |
| H2: B khác A, độ phủ | +0,9 | −0,9 đến +2,8 | 0,344 | 0,344 | Không đạt |
| H3a: A hơn E1, EM | +3,5 | −0,5 đến +7,5 | 0,167 | 0,334 | Không đạt |
| H3b: B hơn E1, EM | +4,0 | 0,0 đến +8,0 | 0,077 | 0,230 | Không đạt |

Tách theo bộ, B hơn E1 về độ phủ: HotpotQA +6,6 (+2,8 đến +10,4), MuSiQue +2,2 (−1,8 đến +6,3).

## 5. Ví dụ thật

**20 head đúng, E1 sai (HotpotQA).** Ai thiết kế casino mà The Venetian Macao được mô phỏng theo? Đáp án: KlingStubbins.

| | Hai câu được gửi | Trả lời |
|---|---|---|
| E1 | "…modeled on its sister casino resort The Venetian Las Vegas…" và "The Venetian Macao is also the largest casino in the world…" | The Venetian Las Vegas ✗ |
| A và B | Câu thứ nhất ở trên và "Designed by KlingStubbins, the hotel tower contains 36 stories…" | KlingStubbins ✓ |

**Nhãn benchmark đúng, nhãn tự tạo sai (HotpotQA).** Barney Greenway và Jens Kidman cùng thể loại nhạc nào? Đáp án: extreme metal.
- A gửi câu "…Swedish extreme metal band Meshuggah" và một câu về phong cách biểu diễn. Trả lời "death metal" ✗.
- B gửi câu Meshuggah và câu "Jens Kidman… is a Swedish metal vocalist". Trả lời "extreme metal" ✓.

**Ngược lại (HotpotQA).** Người được đặt tên cho Onizuka Prop Wash Award mất trong chuyến bay nào? Đáp án: STS-51-L.
- A gửi câu có "STS-51-L" và trả lời đúng.
- B bỏ câu đó và trả lời "Challenger" ✗.

Về EM, B thắng A ở 4 question và thua ở 3 question.

## 6. Insight

*Trừ những chỗ nhắc tới H1–H3, phần này là thăm dò, p chưa hiệu chỉnh.*

1. **Chọn đúng head có tác dụng thật.** Với cùng cách xử lý, 1152 head (ALL) chỉ đạt 44,4%, còn 20 head đạt 55–56% (p < 0,001). ALL còn thấp hơn E1, nên lợi ích không đến từ việc chỉ lấy token của question hay chuẩn hóa. Lấy ngẫu nhiên 20 head thì trung bình chỉ đạt 41,3%, tốt nhất trong 30 lần là 47,8%.
2. **Hai loại nhãn dẫn tới gần cùng một kết quả.** A và B chung 11/20 head và chọn đúng cùng các câu ở 150/200 question. Ở budget 25%, B hơn A 1,9 điểm về độ phủ (p = 0,004), nhưng EM bằng nhau.
3. **Có thể không cần tới 20 head.** Riêng head L21H11 đạt 57,1% ở budget 10%, ngang bản 20 head. Ở budget 25% nó đạt 79,3%, thấp hơn 81–83%. Head này đã được biết từ thí nghiệm trước.
4. **Vẫn còn khoảng trống lớn.** Ở budget 10%, cách chọn tốt nhất có thể (dùng nhãn) phủ được khoảng 85% bằng chứng, trong khi B đạt 56,2%.
5. **Đủ bằng chứng thì trả lời tốt hơn hẳn.** Với B ở budget 10%: EM 71% khi giữ đủ bằng chứng, 38% khi giữ một phần, 13% khi thiếu hết. Đây là tương quan, vì question dễ cũng thường dễ tìm câu hơn.
6. **KV thừa có thể gây nhiễu.** Trên MuSiQue, chỉ gửi câu bằng chứng đạt EM 50, full KV chỉ đạt 35 (p = 0,001). HotpotQA không thấy điều này (66 và 69).

## 7. Giới hạn

- **EM có ít sức mạnh thống kê.** 200 question chỉ phát hiện được chênh lệch từ khoảng 7 điểm. Mức đo được là 3,5–4, gần với +4,0 (p = 0,006) của thí nghiệm trước trên 375 question. H3 không đạt không có nghĩa là hai cách bằng nhau.
- **EM ở 33% KV gần full KV chưa phải là chứng minh tương đương:** khoảng tin cậy từ −4 đến +5 điểm.
- Nhãn câu của MuSiQue là suy ra. 21 question 3–4 bước có thể dùng chung đoạn văn với question khác trong tập test, nên không hoàn toàn độc lập.
- Một model 4B 4-bit, đoạn văn ngắn, chỉ 2 đoạn gây nhiễu. Việc gửi KV được mô phỏng bằng attention mask; chưa đo thời gian và bộ nhớ.

## 8. Kiểm tra lại

Độ phủ và EM ở các cấu hình chính được tính lại bằng code riêng và khớp. Hash của code, dữ liệu và thiết kế trùng với lúc chạy. Chạy lại phần thống kê: `python bench_stats.py`.

## 9. Chỉ dùng nhãn có sẵn của benchmark (bổ sung sau khi có kết quả, thăm dò)

Budget 10%. HotpotQA: phần câu `supporting_facts` được giữ. MuSiQue: phần đoạn đúng có ít nhất một câu được giữ. p chưa hiệu chỉnh.

| Cách chọn câu | HotpotQA, nhãn câu | So với E1 | MuSiQue, nhãn đoạn | So với E1 |
|---|---|---|---|---|
| E1 (1152 head) | 58,4 | | 61,5 | |
| 20 head, nhãn tự tạo (A) | 63,8 | +5,4 (p = 0,019) | 56,2 | **−5,3 (p = 0,012)** |
| 20 head, nhãn bằng chứng (B) | 65,0 | +6,6 (p = 0,001) | 59,2 | −2,3 (p = 0,22) |
| 20 head, chỉ tìm trên HotpotQA | 63,9 | +5,5 (p = 0,016) | 58,6 | −2,9 (p = 0,14) |

- Trên HotpotQA, 20 head vẫn hơn E1, kể cả khi chỉ tìm head bằng nhãn câu thật.
- Trên MuSiQue, nhãn có sẵn không cho thấy 20 head hơn E1; bản A còn thấp hơn. Chỉ số này thô: giữ một câu bất kỳ của đoạn đúng cũng được tính, kể cả câu không có thông tin cần.

Code: [bench_label_check.py](bench_label_check.py), kết quả: [LABEL_CHECK.txt](runs/bench/LABEL_CHECK.txt).
