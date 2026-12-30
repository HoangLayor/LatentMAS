# Ngữ cảnh riêng của sender trong KV: giúp hay hại receiver? (bài trùng và kế hoạch)

Ngày 29/12/2026. Trạng thái: **bản nháp, chưa duyệt, chưa chạy**. Ngưỡng ở mục 5 chỉ được khoá khi bắt đầu P1. Thay cho T1 và T2 trong [TRACE_METHOD_VI.md](TRACE_METHOD_VI.md): T1 phần lớn lặp lại CoinRAG.

## 1. Câu hỏi

Agent A có tài liệu riêng và viết một ghi chú. Agent B không có tài liệu đó. **Với cùng một ghi chú, gửi KV có giúp B trả lời đúng hơn gửi văn bản không?**

*Ví dụ minh hoạ:* A viết "Cô ấy nổi tiếng từ năm 1988". Văn bản không cho B biết "cô ấy" là ai. KV của câu này được tạo khi A đã đọc hồ sơ Lari White, nên có thể mang theo điều đó.

## 2. Đã có ai làm chưa?

| Bài | Đã có | Còn thiếu so với câu hỏi trên |
|---|---|---|
| [MEMENTO](https://arxiv.org/abs/2604.09852) **(gần nhất)** | Cùng văn bản tóm tắt, chỉ khác KV có thấy nguồn hay không: 66,1% so với 50,8% trên AIME24 | Model đã huấn luyện, một agent, 30 bài toán |
| [CoinRAG](https://arxiv.org/abs/2608.07458) | KV của câu trích đã đọc cả đoạn hơn mã hoá riêng từng câu 5,0–6,1 F1, không huấn luyện | Câu trích, không phải ghi chú tự viết. Không thấy so với văn bản liền nhau |
| [See What I See](https://arxiv.org/abs/2606.13594) | Có trường hợp chỉ sender thấy đầu vào; KV hơn văn bản | Huấn luyện bộ chuyển giữa hai model; gửi KV của đầu vào, không cô lập phần KV mang thêm ngoài câu chữ |
| [Universal Neuralese](https://arxiv.org/abs/2612.08683) | So "từ + KV" với "chỉ từ": có lợi khi phân loại mã, không có lợi rõ khi tra cứu Wikipedia | Có huấn luyện bộ dịch, khác họ model, model 1–1,7B |
| [BRACE](https://arxiv.org/abs/2612.17590), [AttuneKV](https://arxiv.org/abs/2612.37607), [BCR](https://arxiv.org/abs/2610.02233) | Dùng lại KV của tin nhắn làm giảm độ chính xác; sửa cho giống văn bản | Lấy văn bản làm chuẩn, nên không tách phần có ích |
| [RebaseKV](https://arxiv.org/abs/2611.35764) | KV mang vai trò cũ: 90,6% còn 75,4%; agent lập trình chỉ viết mã 3% số lần thay vì 100% | Phép đo cho bắt đầu trả lời khi *chưa thấy* prompt vai trò mới. Khớp với TN1: receiver có lệnh rõ thì gần như không bị kéo theo |

**Kết luận về độ mới**

- **Không còn mới:** KV của ghi chú mang thông tin từ nguồn (MEMENTO); KV dùng lại có thể gây hại (nhiều bài).
- **Chưa thấy ai làm:** trên model không huấn luyện, giữa hai agent, tách phần *có ích* (từ tài liệu) và phần *có hại* (từ mệnh lệnh) trong cùng một ghi chú, rồi so với một ghi chú văn bản viết rõ ràng.
- Đây là khoảng trống **hẹp**. Phải có hiệu ứng rõ mới đủ thành một phương pháp.

*Cơ sở:* 5 lượt tìm mới và khoảng 20 lượt trước đó. Các bài trên mới đọc phần liên quan, chưa đọc hết. Phải tìm lại trước khi viết bài.

## 3. Thiết kế

```text
Prompt của A:  [hệ thống][tài liệu E][mệnh lệnh I][ghi chú y do A viết]
B nhận:        chỉ y (KV hoặc văn bản) + câu hỏi. Không bao giờ thấy E hay I.
```

| Điều kiện | B nhận gì | Để làm gì |
|---|---|---|
| `none` | không gì | sàn |
| `doc` | tài liệu dạng văn bản | trần |
| `txt` | ghi chú dạng văn bản | cách làm thông thường |
| **`txt_rõ`** | ghi chú do A viết theo lệnh "người đọc không có tài liệu; nêu đủ tên, không dùng đại từ" | **đối thủ chính** |
| `trích` | các câu gốc của E chọn theo trùng từ, không dài hơn ghi chú | đối thủ rẻ nhất |
| `KV_thường` (E1I1) | KV của `y`, đã thấy E và I | relay KV hiện nay |
| **`KV_sạch`** (E1I0) | KV của `y`, đã thấy E, không thấy I | **phương pháp** |
| `KV_trống` (E0I0) | KV của `y`, không thấy E lẫn I | kiểm soát cách trình bày và vị trí |

`txt` và ba điều kiện KV dùng **cùng các token** của `y`. Ba điều kiện KV còn cùng vị trí, nên chênh lệch giữa chúng chỉ đến từ thứ `y` đã thấy khi mã hoá.

**Hai kiểu ghi chú:** `chưa biết câu hỏi` (A tóm tắt trước, B được hỏi sau) và `biết câu hỏi`. P0 chọn một kiểu để chạy P1.

**Thiết lập:** Qwen3-4B nf4, m = 0, không thinking, greedy. HotpotQA và SQuAD. Dùng lại [trace_pilot.py](trace_pilot.py); cần thêm `txt_rõ`, `trích` và file thống kê.

## 4. Các bước

**P0. Có chỗ để cải thiện không?** 40 câu mỗi bộ (chỉ số 331–370, chưa dùng ở E1 và H5). Chỉ chạy `none`, `doc`, `txt`, `txt_rõ`, **chưa nhìn KV**, để việc chọn kiểu ghi chú không bị kết quả KV dẫn dắt.

- Khoảng trống = EM(`doc`) − EM(`txt_rõ`), tính chung hai bộ. Chọn kiểu ghi chú có khoảng trống lớn hơn.
- Khoảng trống < 10 điểm ở cả hai kiểu: ghi chú văn bản đã đủ. **Dừng.**
- Đo luôn tốc độ thật. Kiểm mã KV trên 2 câu ngoài P1.

**P1. Phép thử chính.** 400 câu **mới** mỗi bộ, loại mọi câu đã có trong `data/`. Tám điều kiện, một kiểu ghi chú.

**P2, chỉ khi P1 đạt.** B cũng có tài liệu riêng (mỗi agent giữ một nửa bằng chứng HotpotQA), rồi chuỗi 2, 4, 8 agent, rồi các đối thủ sửa KV.

**Thời gian:** E1 mất khoảng 2 giây mỗi lần trả lời. Tám điều kiện và hai ghi chú ước chừng 25–30 giây mỗi câu, tức khoảng 6–7 giờ GPU cho P1. Các ước tính trước đều thấp hơn thực tế, nên chốt lại sau P0.

## 5. Giả thuyết và ngưỡng của P1

McNemar chính xác trên EM, Holm trên 6 kiểm định (3 giả thuyết × 2 bộ). "Đạt" = hiệu ≥ 3 điểm **và** p Holm < 0,05, trên ít nhất một bộ, và bộ kia không đảo dấu có ý nghĩa.

| | So sánh | Hỏi gì |
|---|---|---|
| **K1** | `KV_sạch` − `KV_trống` | KV có thật sự mang thêm điều có ích từ tài liệu? |
| **K2** | `KV_sạch` − `txt_rõ` | Nó có hơn văn bản viết tử tế? |
| **K3** | `KV_sạch` − `KV_thường` | Bỏ mệnh lệnh khi mã hoá có ích? |

| Kết quả | Việc tiếp theo |
|---|---|
| K1 và K2 đạt | Có phương pháp. Sang P2. K3 đạt thì giữ bước che mệnh lệnh, không thì bỏ cho đơn giản |
| K1 đạt, K2 không | Hiệu ứng có thật nhưng viết ghi chú rõ hơn là đủ. **Không có phương pháp**, chỉ còn bài chẩn đoán |
| K1 không đạt | **Bỏ hướng này** |

**Độ nhạy** (mô phỏng, α = 0,025, tức nhẹ hơn mức Holm chặt nhất, nên hơi lạc quan). Tỉ lệ bất đồng trong E1 là 4–10%.

| Hiệu thật, n = 400 | Bất đồng 10% | Bất đồng 15% |
|---|---:|---:|
| 3 điểm | 32% | 21% |
| 5 điểm | 82% | 60% |
| 8 điểm | ~100% | 97% |

Vậy P1 tìm được hiệu ứng từ khoảng 5 điểm, **không** tìm được hiệu ứng 3 điểm một cách tin cậy. "Không đạt" phải ghi kèm khoảng tin cậy 95%, không ghi là "bằng không".

**Báo kèm, không chấm:** `trích` và `txt`; F1; log p của đáp án; kết quả tách theo ghi chú có hay không chứa sẵn đáp án.

## 6. Dự đoán và rủi ro

- **Tôi nghiêng về khả năng K1 đạt, K2 không.** E1 cho +3,6 và +0,4 điểm nhờ ngữ cảnh, nhưng tính chung KV không hơn văn bản. Ghi chú viết rõ còn mạnh hơn văn bản của E1.
- **K3 có thể bằng 0.** TN1 cho thấy receiver có lệnh rõ hầu như không theo mệnh lệnh cũ.
- **Chỉ một model 4B nén 4 bit.** Kết quả âm không loại trừ model lớn.
- **Ghi chú tóm tắt có thể thiếu hẳn đáp án.** Khi đó KV phải *khôi phục* điều đã mất, việc mà E1 cho thấy nó gần như không làm được.
