# LatentMAS: vì sao Judger lặp mẫu trả lời của Critic?

Cập nhật ngày 28/12/2026 · Qwen3-0.6B BF16 · GSM8K test · 100 câu · một seed

Khi nhận toàn bộ prompt KV từ các agent trước, Judger dùng mẫu **“Original Plan / Feedback” ở 95/100 câu**. Khi che phần chỉ dẫn và đuôi prompt của các agent trước, con số giảm xuống **0/100**. Thí nghiệm xác định được một cách ngăn lặp mẫu trong cấu hình này. Bằng chứng về tác động lên số câu giải đúng còn ở mức thăm dò. [Báo cáo gốc](SCOPE_REPORT_VI.md), [số liệu đầy đủ](runs/scope/main/SCOPE_RESULTS_VI.md).

## 1. Vì sao phải làm thí nghiệm này?

Judger có nhiệm vụ giải bài và đưa ra đáp án. Critic có nhiệm vụ nhận xét kế hoạch theo mẫu `Original Plan / Feedback`. Nếu Judger nhận KV của toàn bộ prompt Critic, nó có thể chú ý tới cả **chỉ dẫn cách trả lời của Critic**. Câu hỏi là phần nào của prompt trước liên quan đến việc Judger lặp lại mẫu ấy.

**Prompt KV** là các vector mà model lưu sau khi đọc prompt. Cache chứa biểu diễn của câu hỏi, chỉ dẫn và các token đánh dấu lượt. Ở `m = 0`, ba agent đầu chỉ đọc prompt và tạo KV, với 0 bước latent bổ sung. Judger nhận KV đó rồi đọc prompt của chính mình và sinh đáp án. [Script thí nghiệm](scope_pilot.py).

```text
Planner đọc prompt → Critic đọc prompt → Refiner đọc prompt
                       KV được chuyển tiếp ↓
           Judger đọc prompt của mình và sinh đáp án
```

## 2. Thí nghiệm thay đổi điều gì?

Mỗi câu được chạy qua cả tám điều kiện. Các điều kiện dùng chung số ngẫu nhiên theo từng bước lấy mẫu. Khi một vùng KV bị che, attention của agent nhận bỏ qua vùng đó và vị trí token gốc được giữ nguyên. Chỉ số chính đếm đầu ra chứa **cả hai cụm** `Original Plan` và `Feedback`. Sự xuất hiện của `</think>` được ghi riêng để theo dõi việc kết thúc phần thinking. Điểm đúng dùng cách trích đáp án hiện hành của repo. [Thiết kế đăng ký trước](SCOPE_PREREG_VI.md), [mã chấm](scope_stats.py).

## 3. Kết quả trên 100 câu

![Biểu đồ hai phần. Full có 95 câu lặp mẫu và 66 câu đúng. Che chỉ dẫn từ đầu có 0 câu lặp mẫu và 78 câu đúng. Các điều kiện còn lại có số liệu trong bảng bên dưới.](runs/scope/SCOPE_COMPARISON_VI.png)

| Điều kiện | KV mà các agent được đọc | Lặp mẫu Critic | Có `</think>` | Đúng đáp án |
|---|---|---:|---:|---:|
| `solo` | Judger chỉ đọc prompt của mình | 0 | 87 | 72 |
| `full` | Đọc toàn bộ KV từ agent trước | 95 | 96 | 66 |
| `hide_instr` | Agent sau bỏ qua chỉ dẫn và đuôi prompt của các agent trước | **0** | 94 | 78 |
| `hide_instr_read` | Các sender đọc toàn bộ KV. Chỉ Judger bỏ qua các vùng như trên | **0** | 95 | 73 |
| `hide_tail` | Chỉ che các token đánh dấu chuyển sang lượt trả lời | 97 | 98 | 67 |
| `hide_q` | Chỉ che câu hỏi lặp lại trong KV của sender | 96 | 97 | 75 |
| `hide_rand` | Che ngẫu nhiên cùng số vị trí như `hide_instr` | 23 | 96 | 76 |
| `dummy` | Giữ toàn bộ KV và thêm câu trả lời giả cho mỗi sender | 95 | 95 | 71 |

Tất cả số đếm có mẫu số 100. Bảng được đối chiếu từ 800 đầu ra. [Dữ liệu từng câu](runs/scope/main/records.jsonl), [bảng số liệu và kiểm định](runs/scope/main/SCOPE_RESULTS_VI.md).

## 4. Đọc kết quả theo từng câu hỏi

| Câu hỏi | So sánh | Cách đọc kết quả |
|---|---|---|
| **R0. Hiện tượng có lặp lại?** | `solo` 0/100, `full` 95/100 | Đạt ngưỡng tái lập đã đăng ký. |
| **H1. Che chỉ dẫn có ngăn lặp mẫu?** | `full` 95/100, `hide_instr` 0/100 | Có. Kiểm định theo cặp cho p sau hiệu chỉnh Holm = 2,5 × 10⁻²⁸. |
| **H2. Vùng bị che có quan trọng?** | `hide_instr` 0/100, `hide_q` 96/100, `hide_rand` 23/100 | Đạt tiêu chí đã đăng ký. Đối chứng ngẫu nhiên cũng che khoảng 59% token chỉ dẫn, còn `hide_q` che ít ô hơn, trung bình 183 so với 263. Do đó bằng chứng về tính đặc hiệu còn hạn chế. |
| **H3. Thêm câu trả lời giả để đóng lượt có đủ?** | `dummy` 95/100, bằng `full` | Câu giả đã thử vẫn để lại hiện tượng lặp mẫu. |
| **H4. Dấu vết trong các ô KV còn thấy có đủ để Judger lặp mẫu?** | Che chỉ khi Judger đọc và che từ đầu đều 0/100 | Dù các sender sau đã đọc chỉ dẫn trong `hide_instr_read`, Judger vẫn ngừng lặp mẫu khi bị che trực tiếp các ô chỉ dẫn và đuôi. Phép đo này kiểm tra dấu hiệu lặp mẫu ở đầu ra. |
| **H5. Chỉ che đuôi prompt có đủ?** | `hide_tail` vẫn lặp 97/100 | Chỉ che token chuyển lượt chưa đủ. |

Trên **70 câu mới** chưa dùng để hình thành giả thuyết, `full` lặp mẫu 68/70 và hai cách che chỉ dẫn đều 0/70. Sáu kết luận theo quy tắc đã đăng ký giữ nguyên. Trên riêng 30 câu ban đầu, so sánh với che ngẫu nhiên chưa đạt tiêu chí H2 (p Holm = 0,25). [Phân tích theo nhóm câu](runs/scope/main/SCOPE_RESULTS_VI.md).

### Một câu cụ thể

Ở câu có chỉ số 30, đáp án là **109**. Với `full`, Judger tính ra 109 nhưng viết theo mẫu `Original Plan / Feedback`. Với `hide_instr`, Judger trình bày phép tính và kết thúc bằng `\boxed{109}`. Bộ chấm hiện tại tính **cả hai đầu ra đều đúng**. Câu này cho thấy việc lặp định dạng và việc ra đáp án đúng là hai phép đo riêng. [Đầu ra gốc](runs/scope/main/records.jsonl:31).

## 5. Kết quả cho phép đi tiếp theo hướng nào?

- **Về độ chính xác.** `hide_instr` đạt 78/100, `full` đạt 66/100. Trong 22 câu đổi đúng/sai giữa hai điều kiện, 17 câu chuyển sang đúng và 5 câu chuyển sang sai. So sánh này là thăm dò (p = 0,017, chưa hiệu chỉnh). `hide_q` vẫn lặp mẫu 96/100 nhưng cũng đạt 75/100 đúng. Dữ liệu hiện có chưa tách được phần thay đổi điểm do bỏ mẫu Critic. [Phân tích độ chính xác](runs/scope/main/SCOPE_RESULTS_VI.md), [kiểm tra sau khi có dữ liệu](runs/scope/main/posthoc.py).
- **Về nội dung relay.** Sender trong thí nghiệm chỉ đọc prompt. Muốn biết cách che có giữ được thông tin hữu ích hay không, cần thử với sender đã tạo nội dung. Ở một kiểm tra riêng trên năm câu, relay KV `m = 0` và ghép cùng các prompt cho K và phân phối token kế tiếp khớp nhau. Điều này đặt kết quả trong bối cảnh chuyển tiếp toàn bộ prompt. [Kiểm tra ghép prompt](runs/scope/concat_equiv.txt).
- **Về phạm vi.** Kết quả mô tả một model, một benchmark, một seed và một câu trả lời giả. Sau 28 câu, lượt chạy đổi cách cấp phát KV và giảm batch từ 8 xuống 4 vì áp lực bộ nhớ GPU. Trong phép kiểm tra đối chiếu, cỡ batch mới làm thay đổi lựa chọn ở 30/2.460 bước lấy mẫu (1,2%). Lượt chạy hoàn tất đủ 100 câu với các ngưỡng đã đăng ký. [Nhật ký thay đổi](runs/scope/main/CHANGES.md).

Theo kế hoạch đăng ký trước, kết quả mở đường cho thử nghiệm chuỗi 2, 4 và 8 agent trên một tác vụ có thể đo tác hại trực tiếp. Báo cáo gốc còn đề xuất thử che riêng chỉ dẫn của Critic, cho sender tạo nội dung thật và dùng relay văn bản làm đối chứng. Các đề xuất đó là bước nghiên cứu tiếp theo. [Kế hoạch đăng ký trước](SCOPE_PREREG_VI.md), [đề xuất trong báo cáo gốc](SCOPE_REPORT_VI.md).
