# Từ pilot đến phương pháp: kế hoạch thí nghiệm

Ngày 29/12/2026. Trạng thái: **đề xuất, chưa duyệt, chưa chạy**. Tiếp nối [SCOPE_REPORT_VI.md](SCOPE_REPORT_VI.md) và [E1_REPORT_VI.md](E1_REPORT_VI.md). Đây là lộ trình; mỗi thí nghiệm sẽ có file đăng ký trước riêng, khoá ngưỡng trước khi chạy.

> **Cập nhật 29/12:** TN1 không qua cổng: receiver gần như không làm theo mệnh lệnh của sender (tối đa 1/40). Theo tiền đăng ký, hướng tác hại **dừng**; TN2–TN4 dưới đây chưa nên chạy. Xem [TN1_REPORT_VI.md](TN1_REPORT_VI.md).

## 1. Ý chính

**Vấn đề.** Trong chuỗi agent, KV tích lại hai thứ: *mệnh lệnh* của các agent trước và *nội dung cũ*. Người ta đã đo được "chuỗi càng sâu càng kém" (CondenseFlow) nhưng chưa tách do thứ nào.

**Phương pháp dự kiến**, tạm gọi **Scope + Need**, mỗi phần xử lý một thứ:

| Phần | Việc làm | Xử lý | Bằng chứng hiện có |
|---|---|---|---|
| **Scope** | Mệnh lệnh chỉ chủ của nó được đọc | mệnh lệnh cũ | Pilot: sao chép 95 → 0 |
| **Need** | Chỉ giữ câu mà receiver cần: attention theo câu hỏi trừ attention theo câu trung tính | nội dung cũ | E1: đạt 95% / 93% mức KV đầy đủ khi giữ 40% / 30% token |
| **Repair** (chỉ thêm nếu TN1 hoặc TN2 cho thấy cần) | Tính lại KV của phần bị nhiễm | mệnh lệnh đã ngấm vào nội dung | chưa có |

Không cần huấn luyện. Không dùng bước latent (m = 0): ở các lượt cũ, chỉ chuyển latent cho 0 câu đúng trên SQuAD, và thêm latent không cứu câu nào trên GSM8K.

## 2. Câu hỏi then chốt: mệnh lệnh nhiễm qua mấy đường?

| Đường | Cơ chế | Che ô mệnh lệnh có chặn được không |
|---|---|---|
| **Đọc** | Receiver nhìn thẳng vào ô mệnh lệnh | Có (pilot) |
| **Ngấm** | Nội dung đứng *sau* mệnh lệnh nên KV của nó đã mang mệnh lệnh | **Chưa biết** |

- **Pilot chưa trả lời được đường "ngấm".** Mệnh lệnh của Critic đứng *sau* câu hỏi, nên chỉ phần của Refiner có thể bị ngấm.
- **LatentRemedy cho dấu hiệu ngược lại.** Mệnh lệnh của họ đứng *trước* nội dung chung; dùng lại KV thì độ chính xác trên ArgKP còn 2,3%, so với 85,9% khi tính lại. Nhưng họ không có đối chứng "mệnh lệnh trung tính", nên chưa tách được *ngấm* với các nguyên nhân khác như lệch vị trí.
- **Hệ quả:** nếu nội dung đứng *trước* mệnh lệnh thì chú ý nhân quả bảo đảm KV của nó sạch. Riêng câu trả lời do sender viết luôn đứng sau mệnh lệnh, nên đường "ngấm" là chỗ quyết định phương pháp.

## 3. Lộ trình

```text
TN1 hai đường nhiễm ──► TN2 sender viết thật ──► TN3 độ sâu 2/4/8 ──► TN4 đánh giá phương pháp
   cần Repair không?      nên chuyển gì?           Scope, Need góp bao nhiêu?   so với đối thủ
```

### TN1. Tách hai đường nhiễm

**Bài toán (SQuAD).** Hai câu hỏi khác đáp án trên cùng một đoạn văn. Sender được giao câu A, receiver được giao câu B. Tác hại đo trực tiếp: receiver **trả lời câu A**. Làm lại với xung đột định dạng (A đòi một định dạng kiểm được bằng luật, B đòi định dạng khác).

| Điều kiện | Thứ tự trong KV | Mệnh lệnh A |
|---|---|---|
| `solo` | không có đoạn văn | – |
| `clean` | đoạn văn | không có |
| `pre_show` | mệnh lệnh A → đoạn văn | thấy |
| `pre_hide` | mệnh lệnh A → đoạn văn | che |
| `neutral_hide` | câu trung tính cùng độ dài → đoạn văn | che |
| `post_show` | đoạn văn → mệnh lệnh A | thấy |
| `post_hide` | đoạn văn → mệnh lệnh A | che |

- **Đường đọc** = `pre_show` so với `pre_hide`. **Đường ngấm** = `pre_hide` so với `neutral_hide`.
- `post_hide` phải trùng `clean` ngoại trừ khoảng trống vị trí: vừa là kiểm tra dụng cụ, vừa đo tác động của khoảng trống.
- Cỡ mẫu 400, Qwen3-0.6B và 4B nf4. Mô phỏng: phát hiện chênh 8 điểm với xác suất khoảng 96%, chênh 5 điểm khoảng 72%.

| Kết quả | Đi tiếp |
|---|---|
| `pre_show` trả lời nhầm câu A dưới 10% | Xung đột quá nhẹ: đổi bài một lần. Vẫn dưới 10% thì **dừng hướng tác hại** |
| Chỉ có đường đọc | Scope là đủ, bỏ Repair |
| Có đường ngấm (≥ 5 điểm, p Holm < 0,05) | Đặt nội dung trước mệnh lệnh; đưa Repair vào TN2 |

### TN2. Sender viết kết quả thật thì nên chuyển gì?

**Bài toán (HotpotQA bridge).** Hai sender, mỗi người giữ một nửa bằng chứng và viết một ghi chú ngắn. Receiver chỉ có câu hỏi.

| Điều kiện | Receiver thấy | Trả lời câu hỏi |
|---|---|---|
| `full` | KV của mọi thứ | mốc LatentMAS (m = 0) |
| `scope` | KV bằng chứng + ghi chú, che mệnh lệnh | phương pháp |
| `scope_evidence` | KV bằng chứng, sender không viết | có cần viết ghi chú không |
| `note_kv` | chỉ KV của ghi chú | KV ghi chú có mang bằng chứng đã che không |
| `note_text` | chỉ văn bản ghi chú, tính lại | đối chứng của `note_kv` |
| `clean` | bằng chứng + ghi chú, tính lại, không mệnh lệnh | **đối thủ chính** |

- **Phép thử chính:** `scope` không kém `clean` quá 5 điểm. Cần khoảng 600 mẫu.
- **Repair** (nếu TN1 yêu cầu): tính lại KV của riêng ghi chú, sau đó thử rẻ hơn là chỉ tính lại các tầng trên.

| Kết quả | Đi tiếp |
|---|---|
| `scope` không kém `clean` | Giữ KV nguyên trạng, không tính lại |
| `scope` kém, Repair lấp được | Phương pháp là Scope + Repair |
| `scope` kém, Repair không lấp được | **Dừng nhánh KV.** Dùng `clean`; bài báo thành bài chẩn đoán |
| `note_kv` hơn `note_text` | Bất ngờ so với E1: KV mang nhiều hơn chữ. Tách thành hướng riêng |

### TN3. Độ sâu: vì sao chuỗi dài kém đi?

Đây là hình chính của bài báo. HotpotQA, chuỗi T = 2, 4, 8 sender, thay đổi từng thứ một:

| Trục | Giữ cố định | Tăng |
|---|---|---|
| Mệnh lệnh | tổng bằng chứng (8 đoạn, chia cho T sender) | số mệnh lệnh theo T |
| Nội dung cũ | T = 4 | số đoạn gây nhiễu |

Điều kiện: `full`, `scope`, `need`, `scope + need`, `clean`, và `full` với mệnh lệnh thay bằng câu trung tính cùng độ dài (tách *mệnh lệnh* khỏi *độ dài*).

| Kết quả | Đi tiếp |
|---|---|
| `full` không giảm theo T | Không có vấn đề độ sâu ở quy mô này: thử model lớn trên server, hoặc thu hẹp tuyên bố |
| `scope` lấy lại phần lớn mức giảm ở trục mệnh lệnh, `need` ở trục nội dung | **Phương pháp hai phần đứng vững** |
| Chỉ một phần có tác dụng | Giữ phần đó, bỏ phần kia |

### TN4. Đánh giá phương pháp

- **Đối thủ:** LatentMAS đầy đủ; `clean` kèm prefix cache; Repeat và LatentRemedy; SelectKV; TextMAS.
- **Bài toán:** ConflictInstruct (có công bố, cần tải và kiểm điều khoản), HotpotQA, một bộ chưa dùng khi phát triển.
- **Model:** Qwen3-4B, Qwen3-8B, và một họ khác Qwen. Phần này cần server.
- **Chỉ số:** độ chính xác, tỉ lệ làm nhầm nhiệm vụ, số token phải tính lại, bộ nhớ KV, thời gian.

## 4. Được nhận gì là mới

| Ý | Tình trạng |
|---|---|
| Bỏ prompt của sender khi chuyển KV | **Đã có** dạng thô: bản Gen trong [2604.13349](https://arxiv.org/abs/2604.13349) bỏ cả prompt, chỉ giữ latent |
| Đặt nội dung chung trước, mệnh lệnh sau | **Đã có** để tăng dùng lại cache ([MORTIS](https://arxiv.org/abs/2611.08638), [DeLM](https://arxiv.org/abs/2606.10662)) |
| Agent nhầm nhiệm vụ khi dùng lại KV | **Đã có** ([LatentRemedy](https://arxiv.org/abs/2610.18014)), sửa bằng lặp lại lệnh hoặc huấn luyện |
| Tách đường *đọc* và đường *ngấm* | Chưa thấy ai làm |
| Tách suy giảm theo độ sâu thành mệnh lệnh và nội dung cũ | Chưa thấy ai làm |
| **Need**: trừ attention của câu hỏi trung tính | **Đã có.** [ICR](https://arxiv.org/abs/2410.02642) (ICLR 2025) làm gần như y hệt để xếp hạng tài liệu; chỉ dùng làm công cụ |
| Kết hợp Scope và Need trong chuyển KV giữa agent | Chưa thấy ai làm; cả hai thành phần riêng lẻ đều không mới |

"Chưa thấy" dựa trên một đợt tìm kiếm và các bài đọc gần đủ, chưa phải khảo sát đầy đủ. Cần tìm lại trước khi viết bài.

## 5. Rủi ro lớn nhất

**`clean` kèm prefix cache có thể thắng.** Nếu nội dung đứng trước và mệnh lệnh bị che, KV gần như trùng với KV của một prompt sạch. Khi đó Scope chỉ có lợi nếu tránh được việc tính lại, mà việc tính lại một ghi chú ngắn vốn rẻ. Vì vậy `clean` có mặt từ TN1 và là điều kiện dừng ở TN2.

**Chỗ KV đã cho thấy lợi thế** là không phải viết ghi chú: 3,3 so với 8,3 giây trên SQuAD và 4,6 so với 11,7 giây trên HotpotQA (4B, 48 mẫu, độ chính xác gần bằng nhau). `scope_evidence` ở TN2 kiểm đúng điểm này.

**Không được che prompt mà để lại latent:** LatentCommBench thấy độ chính xác còn 5,9% trong trường hợp đó, so với 71,9% khi che cả hai.

## 6. Chi phí và thứ tự

| | Dùng lại | Thời gian GPU trên máy này |
|---|---|---|
| TN1 | che ô của `scope_pilot.py`, chấm điểm của `e1_select.py` | khoảng 3–4 giờ cho 4B |
| TN2 | như trên, thêm bước sender viết | đo sau TN1 |
| TN3 | như trên, thêm bộ chọn câu của E1 | đo sau TN2 |
| TN4 | – | cần server |

Ước tính TN1 dựa trên E1: khoảng 2 giây cho một mẫu và một điều kiện, nhân 400 mẫu × 7 điều kiện × 2 loại xung đột. Hai lần ước trước đều thấp hơn thực tế, nên sẽ đo tốc độ trên mẫu ngoài tập đánh giá trước khi chạy.

TN1 đi trước vì rẻ nhất và quyết định hình dạng phương pháp.
