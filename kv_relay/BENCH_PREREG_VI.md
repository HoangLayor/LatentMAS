# BENCH: tìm 20 head bằng nhãn của benchmark (thiết kế khóa trước khi chạy)

Viết ngày 30/12/2026, **trước khi** chạy model trên bất kỳ question nào của hai tập dưới đây. Code: [prep_bench.py](prep_bench.py), [bench_labels.py](bench_labels.py), [bench_run.py](bench_run.py), [bench_stats.py](bench_stats.py).

## 1. Vì sao làm

LOC tìm 20 head bằng nhãn tự tạo: câu nào có chuỗi đáp án thì coi là câu cần tìm. Nhãn này có thể sai. Ở tập test mới, 45/148 câu HotpotQA và 26/137 câu MuSiQue khớp chuỗi nhưng không nằm ở chỗ benchmark coi là bằng chứng. Benchmark có nhãn bằng chứng riêng và LOC đã không dùng tới.

**Câu hỏi:**
1. 20 head có còn hơn 1152 head khi chấm bằng nhãn của benchmark không?
2. Tìm head bằng nhãn benchmark có tốt hơn tìm bằng khớp chuỗi đáp án không?

## 2. Dữ liệu

| | HotpotQA | MuSiQue | Dùng để |
|---|---|---|---|
| Tập tìm head | 150 | 150 | Chọn 20 head |
| Tập test | 100 | 100 | Chỉ đánh giá |

Đoạn văn: mọi đoạn đúng + 2 đoạn gây nhiễu, xáo trộn (như trước). MuSiQue giữ tỉ lệ question 2/3/4 bước như bộ gốc.

**Chống leakage.** Question ở tập test không trùng id, tên đoạn, nội dung đoạn (kể cả đoạn gây nhiễu) hay câu hỏi con (MuSiQue) với:
- tập tìm head;
- mọi question đã chạy trong các thí nghiệm trước. Số head (20), chuẩn hóa và loại token hỏi được chọn từ những question đó.

Code tự kiểm tra lại điều này trên file đã tạo. Trong tập test MuSiQue, 21 question 3–4 bước có thể dùng chung đoạn văn với question khác **trong cùng tập test**.

## 3. Ba loại nhãn câu

| Nhãn | HotpotQA | MuSiQue |
|---|---|---|
| **Khớp chuỗi** (tự tạo) | Câu có chuỗi đáp án | Như trái |
| **Bằng chứng benchmark** | Câu trong `supporting_facts` | Câu có đáp án của từng bước, trong đúng đoạn mà benchmark gán cho bước đó |
| **Đáp án đã xác nhận** | Khớp chuỗi và nằm trong `supporting_facts` | Khớp chuỗi và nằm trong đoạn của bước cuối |

MuSiQue không có nhãn mức câu, nên nhãn bằng chứng của nó là suy ra từ nhãn đoạn và đáp án từng bước. Phương pháp không được thấy nhãn nào khi chạy test.

## 4. Cấu hình

Qwen3-4B nf4, greedy, không thinking, m = 0. Prompt, vị trí và cách tách câu như LOC.

| Tên | Cách chấm câu | Nhãn dùng để tìm head |
|---|---|---|
| `full` | Không chọn, gửi cả đoạn văn | |
| `E1` | 1152 head, như trước | không cần |
| `A` | 20 head | khớp chuỗi |
| `B` | 20 head | bằng chứng benchmark |
| `C` | 20 head | bằng chứng benchmark, thưởng cho việc xếp **mọi** câu bằng chứng lên cao (average precision) |
| `ALL` | 1152 head, nhưng token hỏi và chuẩn hóa giống bản 20 head | không cần |
| `none`, `gold` | Không KV đoạn văn; chỉ các câu bằng chứng benchmark (tham chiếu, dùng nhãn) | |

`A` và `B` dùng cùng quy tắc như LOC (1/hạng của câu đúng xếp cao nhất), nên chỉ khác nhau ở nhãn. `ALL` tách riêng tác dụng của số head. Hai bộ có trọng số bằng nhau. **Không chỉnh lại** số 20 hay thiết lập khác.

Budget: 10% (chính) và 25%.

## 5. Chỉ số

- **Độ phủ bằng chứng (chính):** trung bình phần bằng chứng của benchmark được giữ. HotpotQA: mỗi câu trong `supporting_facts` là một bằng chứng. MuSiQue: mỗi bước là một bằng chứng. Bước không tìm được câu nào thì bỏ qua.
- Tỉ lệ giữ được **mọi** bằng chứng; tỉ lệ giữ được câu đáp án đã xác nhận; tỉ lệ theo khớp chuỗi.
- **EM** của receiver, KV gửi thật.

## 6. Giả thuyết (gộp 200 question, budget 10%, hai phía, hiệu chỉnh Holm trên 5 kiểm định)

| | So sánh | Chỉ số |
|---|---|---|
| **H1a** | A hơn E1 | độ phủ bằng chứng |
| **H1b** | B hơn E1 | độ phủ bằng chứng |
| **H2** | B khác A | độ phủ bằng chứng |
| **H3a** | A hơn E1 | EM |
| **H3b** | B hơn E1 | EM |

Độ phủ: kiểm định đổi dấu theo cặp, khoảng tin cậy bootstrap. EM: McNemar chính xác. Được ủng hộ khi p Holm < 0,05 và đúng hướng. Mọi so sánh khác (budget 25%, `C`, `ALL`, từng bộ, so với full KV) chỉ báo kèm.

## 7. Giới hạn biết trước

- **200 question là ít đối với EM.** Nếu hai cách khác nhau ở khoảng 12% question thì chỉ phát hiện được chênh lệch từ khoảng 7 điểm. LOC đo được +4,0. Vì vậy H3 không đạt **không** có nghĩa là hai cách bằng nhau.
- Một model 4B 4-bit, đoạn văn ngắn, KV bị bỏ chỉ được che bằng mask.
