# LOC: tìm câu chứa đáp án để nén KV mạnh hơn (thiết kế khóa trước khi chạy)

Viết ngày 29/12/2026, **trước khi** chạy câu đánh giá nào. Mới chạy thử trên câu số 0 của mỗi bộ để kiểm code. Script: [loc_run.py](loc_run.py).

## 1. Vì sao làm

E1 mất điểm chủ yếu vì **bỏ mất câu chứa đáp án**: HotpotQA mất ở 35/226 câu hỏi, và khi mất thì EM chỉ còn 6%. Muốn nén mạnh hơn E1 thì phải chọn đúng câu hơn.

*Ví dụ (HotpotQA #202):* hỏi năm sinh của Nicole Kidman. E1 giữ 136 token nhưng bỏ câu "born 20 June 1967" (36 token).

**Câu hỏi:**
1. Cách chấm điểm nào xếp câu chứa đáp án lên cao nhất? (dev, rồi xác nhận trên test)
2. Chọn đúng câu hơn thì EM có tăng khi gửi ít KV không? (test)
3. Có biết được lúc nào đã gửi đủ KV không? (test)

## 2. Thiết lập

| Mục | Giá trị |
|---|---|
| Model | Qwen3-4B nf4, compute bf16, không thinking, greedy, m = 0. Prompt, cách tách câu: giống E1 |
| Dev (chọn cách chấm) | SQuAD 80–159, HotpotQA 80–159, MuSiQue 50–129: 80 câu mỗi bộ |
| Test (xác nhận) | SQuAD từ 330, HotpotQA từ 381, MuSiQue từ 175: tối đa 125 câu mỗi bộ. Chưa từng được chạy với KV |
| Câu chứa đáp án | Câu có chuỗi đáp án (khớp theo từ). Bỏ qua đáp án yes/no và câu hỏi không có câu nào khớp. Chỉ dùng để **chấm**, không cách chọn nào được thấy |

## 3. Các cách chấm điểm

| Tên | Điểm của một câu văn | Chi phí ở sender |
|---|---|---|
| `E1` | attention(question) − attention(câu hỏi trung tính), trung bình trên **cả 1152 head** (36 layer × 32 head) | 2 lượt ngắn |
| `iter` | Chọn câu 1 như E1. Hỏi lại với "question + câu 1" để chọn câu 2, rồi "question + câu 1 + câu 2" để xếp các câu còn lại | 4 lượt ngắn |
| `heads` | Như E1 nhưng chỉ lấy một nhóm nhỏ head, chọn trên dev | 2 lượt ngắn |
| `lex` | Đếm từ trùng (như E1) | 0 |
| `surprise` (tham chiếu) | Cho receiver xem **một mình** câu đó: phân phối đáp án lệch bao nhiêu so với khi không có KV? | 1 lượt cho mỗi câu văn |
| `self` (tham chiếu) | Cũng cho xem một mình câu đó: phân phối đáp án gần với khi có **toàn bộ KV** đến đâu? | như trên |

*Ví dụ `iter`:* câu 1 là "…about Nicole Kidman". Hỏi lại bằng question + câu 1 thì câu "Nicole Kidman… born 1967" có thể được chú ý hơn.

`surprise` và `self` chỉ chạy trên 40 câu hỏi đầu mỗi bộ của dev. Chúng tốn nhiều lượt chạy và `self` cần sender tự trả lời trước, khi đó sender có thể gửi thẳng đáp án. Vì vậy chúng là **mốc tham chiếu**, không phải ứng viên.

Với `heads`: số head trong {5, 10, 20, 50, 100}; xếp hạng head theo MRR của câu chứa đáp án; gộp bằng trung bình thô hoặc trung bình chuẩn hóa; vị trí hỏi là mọi token cuối, chỉ token của question, hoặc token cuối cùng. Tất cả chọn bằng cross-validation 5 phần trên dev.

## 4. Chỉ số

- **recall@B**: tỉ lệ câu hỏi mà câu chứa đáp án nằm trong phần được giữ, khi thêm câu theo thứ hạng tới khi đủ B% token của đoạn văn. Chính: **B = 10%**. Kèm: 25% (mức của E1).
- **EM** của receiver (chỉ ở test).
- **KV gửi đi** = (24 token system prefix + token được giữ) / (24 + token đoạn văn).

## 5. Quyết định sau dev

Ứng viên là `iter`, `heads`, và kết hợp hai cách. Lấy ứng viên **X** có recall@10% gộp ba bộ cao nhất. X được đi tiếp khi recall@10% gộp hơn E1 **ít nhất 5 điểm** và không bộ nào kém E1 quá 2 điểm. Không đạt thì giữ thứ tự của E1 và chỉ kiểm tra câu hỏi 3.

## 6. Xác nhận trên test

| | So sánh | Được ủng hộ khi |
|---|---|---|
| **H1** chọn đúng hơn | recall@10% của X so với E1, gộp ba bộ | hiệu > 0 và McNemar p < 0,05 |
| **H2** EM cao hơn khi gửi ít | EM của X so với E1 ở mức 10%, gộp ba bộ | hiệu > 0 và McNemar p < 0,05 |
| **H3** biết lúc nào đủ | Gửi theo mức 10 → 15 → 25 → 40 → 100%, dừng khi receiver đủ chắc chắn (xác suất token thấp nhất trong câu trả lời ≥ τ). So với budget cố định **có cùng lượng KV trung bình** | EM hơn và khoảng tin cậy 95% không chứa 0 |

Ngưỡng τ của H3 chọn bằng cross-fitting 5 phần (chọn trên 4 phần, áp dụng cho phần còn lại). Budget cố định để so được nội suy giữa hai mức gần nhất. p của H1, H2 hiệu chỉnh Holm. Kết quả theo từng bộ được báo kèm nhưng không dùng để kết luận.

## 7. Giới hạn biết trước

- Một model 4B nén 4 bit, một sender, đoạn văn ngắn.
- `heads` cần dữ liệu có nhãn để chọn head, dù không huấn luyện.
- Chọn head tìm thông tin (retrieval head) đã có trong tài liệu. Đây là thí nghiệm lấy insight, **không** tuyên bố tính mới.
- Đối thủ "gửi text của đúng các câu đó" ngang KV ở E1, nên kết quả ở đây nói về **cách chọn**, không nói KV hơn text.

## 8. Kết quả dev và chốt thiết kế test

Viết ngày 29/12/2026, sau dev và **trước khi** chạy câu test nào. Mục 1–7 giữ nguyên.

**Dev:** chạy đủ 240/240 câu hỏi, 222 câu hỏi có câu chứa đáp án.

| recall@10% | SQuAD | HotpotQA | MuSiQue | Gộp | So với E1 |
|---|---|---|---|---|---|
| `E1` | 92,0 | 51,4 | 50,7 | 64,9 | |
| `iter` | 92,0 | 44,4 | 42,7 | 59,9 | −5,0 (p = 0,019) |
| `heads` | 96,0 | 69,4 | 57,3 | **74,3** | **+9,5** (27 thắng, 6 thua, p = 0,0003) |
| `heads` + `iter` | 94,7 | 62,5 | 54,7 | 70,7 | +5,9 (p = 0,015) |

`heads` đạt điều kiện ở mục 5, nên **X = `heads`**: 20 head, chỉ lấy attention từ token của question, trừ câu hỏi trung tính, trung bình chuẩn hóa. Danh sách head (layer 17–24) khóa trong [heads.json](runs/loc/heads.json). Số 74,3 là cao nhất trong 30 thiết lập nên có thể hơi lạc quan; con số để kết luận là ở test.

**Một chỗ lệch với E1 đã sửa.** Ở dev, prompt của receiver bắt đầu ngay sau đoạn văn. Ở E1, nó bắt đầu sau toàn bộ prompt của sender. Vì vậy chỉ 69/80 câu trả lời với full KV trùng từng chữ với E1 (EM vẫn bằng nhau, 44/80). Test dùng vị trí của E1: kiểm tra lại trên 8 câu dev thì trùng 8/8 với full KV và 8/8 với E1 ở mức 25%. Bảng recall ở trên không bị ảnh hưởng vì chỉ đo attention ở sender.

**Điều kiện chạy ở test**, mỗi câu hỏi: không có KV; E1 ở 10%, 25%; X ở 10%, 15%, 25%, 40%; full KV. Thêm một mốc tham chiếu `ans`: chỉ gửi các câu chứa đáp án (dùng nhãn, không dùng để kết luận).

**Cách tính** (code: [bud_stats.py](bud_stats.py), viết và thử trên dữ liệu giả lập trước khi chạy test):

- **H1:** các câu hỏi có câu chứa đáp án. **H2:** mọi câu hỏi. McNemar chính xác hai phía.
- **H3:** độ chắc chắn = xác suất nhỏ nhất trong các token receiver sinh ra, kể cả token kết thúc. τ lấy trong {0,05; 0,10; …; 0,95; 0,975; 0,99; 0,999}, chọn giá trị cho chênh lệch lớn nhất so với budget cố định trên 4 phần còn lại. Chia phần theo đoạn văn. Khoảng tin cậy: bootstrap 10.000 lần theo đoạn văn, giữ nguyên τ đã chọn.
- Báo kèm: H1 sau khi bỏ các đoạn văn SQuAD xuất hiện ở cả dev và test (6 đoạn; HotpotQA và MuSiQue không trùng).

**Lưu ý khi đọc "10%":** vì gửi cả câu và luôn kèm 24 token system prefix, KV gửi thật ở mức 10% trên dev là 36% (SQuAD), 20% (HotpotQA), 18% (MuSiQue). Báo cáo sẽ dùng số KV gửi thật.

## 9. Kiểm tra thêm, chỉ báo kèm

Viết ngày 29/12/2026 **trong lúc test đang chạy, chưa xem kết quả nào**. Nghĩ ra từ dev, không dùng để kết luận H1–H3. Code: [bud_extra.py](bud_extra.py), [loc_extra_dev.py](loc_extra_dev.py).

Trên dev (cross-validation, recall@10% gộp; E1 = 64,9, X = 74,3):

| Bản đơn giản hơn của X | Dev | Nếu đúng thì được gì |
|---|---|---|
| 20 head, **bỏ câu hỏi trung tính** | 73,9 | sender bớt một lượt chạy |
| 3 head / 1 head | 73,4 / 72,1 | gần như chỉ cần một head |
| 20 head, chỉ lấy ở layer 0–21 | 73,9 | lượt chạy câu hỏi có thể dừng ở layer 21 trên 36 |

Head của mỗi bản lấy từ toàn bộ dev, rồi đo recall@10% trên test. Kỳ vọng: mỗi bản đều hơn E1 trên test.

Cũng trên dev: nếu biết dừng đúng lúc câu chứa đáp án vừa được gửi thì trung bình chỉ cần 30% KV, trong khi budget cố định 28% KV chỉ chứa câu đó ở 80% câu hỏi. Dừng theo điểm số của **sender** không hơn budget cố định. Vì vậy H3 thử tín hiệu của **receiver**.
