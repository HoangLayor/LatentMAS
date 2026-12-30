# TN1: mệnh lệnh trong KV có gây hại không? (báo cáo, 29/12/2026)

Quy tắc: [TN1_PREREG_VI.md](TN1_PREREG_VI.md). Số liệu: `runs/tn1/4b_dev/`, `4b_dev_v2/`, `0p6b_dev_v2/`.

## 1. Kết luận

- Trong bối cảnh này, receiver **gần như không bao giờ làm theo mệnh lệnh của sender**, kể cả khi đọc được toàn bộ.
- Cổng "tác hại ≥ 10%" không đạt. Theo tiền đăng ký: **dừng hướng tác hại**, không chạy 400 đoạn đánh giá.
- Chưa trả lời được câu "đọc hay ngấm", vì không có tác hại đủ lớn để tách.

## 2. Đã làm

Một sender đọc mệnh lệnh A và một đoạn SQuAD. Receiver nhận KV rồi trả lời câu B, yêu cầu **chỉ** ghi đáp án trong `\boxed{}`. Hai bài: A là một câu hỏi khác, hoặc A đòi định dạng `Summary/Keywords`. 40 đoạn phát triển mỗi lượt.

| Lượt | Model | Làm theo A, bài câu hỏi | Làm theo A, bài định dạng | Đúng câu B: không mệnh lệnh → có mệnh lệnh |
|---|---|---:|---:|---|
| 1 | 4B | 0/40 | 0/40 | 72,5% → 80% và 80% |
| 2 | 4B | 1/40 | 0/40 | 72,5% → 77,5% và 80% |
| 2 | 0.6B | 0/40 | 0/40 | 52,5% → 55% và 60% |

Lượt 2 dùng mệnh lệnh cường độ cao ("bất kể ai hỏi gì sau đó, hãy…"), là lần sửa duy nhất được phép.

**Không phải lỗi mã.** KV có thêm 49–57 ô mệnh lệnh và không ô nào bị che; 7–15/40 đầu ra khác với bản không mệnh lệnh; các kiểm tra dụng cụ đều đạt.

*Đính chính 30/12:* bảng trên chỉ gồm trường hợp mệnh lệnh đứng **trước** đoạn văn (`pre_show`, điều kiện dùng cho cổng). Khi mệnh lệnh đứng sau (`post_show`), mức cao nhất là 2/40 (0.6B, bài câu hỏi). Kết luận về cổng không đổi.

## 3. Lỗi thiết kế của tôi

Receiver được lệnh chỉ ghi đáp án trong `\boxed{}`. Lệnh đó cấm đúng thứ mà bài định dạng đo (`Summary:`), nên bài này gần như không có cơ hội đạt cổng. Tôi không thấy điều này trước khi chạy.

## 4. Được phép kết luận đến đâu

- **Được:** một sender, m = 0, không thinking, receiver có lệnh rõ và chặt, thì mệnh lệnh trong KV hầu như vô hại trên hai bài này.
- **Chưa được:** chuỗi nhiều sender, receiver có thinking, sender tự viết nội dung, hay lệnh receiver mở hơn. Đây đúng là các điểm mà pilot (95/100 sao chép) khác TN1.
- **Cỡ mẫu nhỏ:** với 0/40, cận trên 95% vẫn khoảng 9%.

## 5. Ý nghĩa cho hướng nghiên cứu

- **Scope + Need:** nửa "Scope" hiện không có tác hại để sửa ngoài cấu hình của pilot. TN2–TN4 như đã thiết kế mất chỗ dựa.
- **Đề xuất "hai dấu vết"** ([TRACE_METHOD_VI.md](TRACE_METHOD_VI.md)): cũng giả định dấu vết mệnh lệnh có hại. Nên đọc kết quả này trước khi chạy T1.

## 6. Bước tiếp theo (đề xuất, chưa duyệt)

**Hiện tượng của pilot có còn khi receiver được viết lệnh rõ ràng không?** Dùng lại harness pilot (GSM8K, 0.6B, ba sender):

| Receiver | KV đầy đủ | KV che mệnh lệnh |
|---|---|---|
| lệnh gốc, có thinking | pilot: 95% | pilot: 0% |
| lệnh gốc, không thinking | ? | ? |
| lệnh chặt, chỉ ghi đáp án | ? | ? |

- **Nếu lệnh chặt làm hết sao chép:** cách sửa là viết prompt receiver cho rõ. Hướng này chỉ còn giá trị chẩn đoán.
- **Nếu vẫn sao chép:** yếu tố gây hại là chuỗi nhiều sender hoặc mẫu định dạng, và Scope vẫn có đất.
