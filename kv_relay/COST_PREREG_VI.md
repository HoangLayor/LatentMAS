# COST: thời gian và bộ nhớ, gửi KV so với gửi text

**Khóa ngày 30/12/2026, trước mọi lần chạy trên GPU.** Ngưỡng ở mục 6 giữ đúng như bản đề xuất (bạn yêu cầu chạy theo kế hoạch). Không sửa ngưỡng sau khi thấy số.

Trước khi khóa chỉ có hai bài tự kiểm tra trên CPU (model Qwen3 tí hon và số giả), không có số đo nào.

## 1. Câu hỏi

Sender đã chọn xong các câu cần gửi. Gửi **KV** của các câu đó có lợi gì hơn gửi **text** của chúng, về thời gian, bộ nhớ và EM?

Phần chọn câu (attention, 20 head) giống nhau ở hai cách, nên không nằm trong phần chênh lệch.

## 2. Biết trước được gì mà không cần đo

| Đại lượng | KV | Text |
|---|---|---|
| Dung lượng gửi, budget 10% (trung vị 66 token + 24 prefix) | 12,7 MiB | vài trăm byte |
| Dung lượng gửi, budget 25% (139 + 24) | 22,9 MiB | khoảng 1 KB |
| Dung lượng gửi, full (474 + 24) | 70 MiB | vài KB |
| Bộ nhớ KV ở receiver sau khi đọc xong | gần như bằng nhau | gần như bằng nhau |

- Một token KV (bf16) là 147.456 byte.
- **So với text, KV không tiết kiệm bộ nhớ ở receiver.** Dù nhận KV hay tự prefill, cuối cùng receiver đều giữ KV của cùng số token. Bộ nhớ chỉ giảm khi so với **full** KV hoặc full text.

Vì vậy, chỗ KV còn có thể thắng text là **thời gian** (khỏi prefill) và **EM** (KV mang ngữ cảnh của cả đoạn).

## 3. Cấu hình

| Tên | Receiver nhận gì |
|---|---|
| `KV-sel` | KV của các câu được chọn, **cắt thật** khỏi cache, giữ vị trí gốc |
| `TXT-sel` | Text của đúng các câu đó, theo đúng thứ tự |
| `TXT-title` | Như `TXT-sel`, thêm tên đoạn trước mỗi câu |
| `KV-full`, `TXT-full` | Cả đoạn văn |

`TXT-title` là đối thủ mạnh. Ví dụ câu "It is part of the City University of New York" khi tách ra thì mất tên đoạn, còn KV thì đã đọc ngữ cảnh đó.

Receiver ở cả hai đường đều tự prefill system prompt và question. Phần khác nhau chỉ là các câu: nhận KV, hay prefill lại.

## 4. Các phần thí nghiệm

### E0. Cổng kiểm tra: cắt thật có giống che không?

Trước đây KV bị bỏ chỉ được che bằng mask. Chạy 100 question (50 mỗi bộ) ở hai budget, so token sinh ra giữa che và cắt thật.

- Đạt: giống nhau ít nhất 98% (196/200).
- Không đạt: tìm lỗi trước khi chạy tiếp.

### E1. Thời gian và bộ nhớ trên question thật

- 200 question của tập WIDE test (100 mỗi bộ, chọn ngẫu nhiên), budget 10% và 25%, thêm full.
- Model Qwen3-4B nf4, batch 1, sdpa.
- Mỗi cấu hình chạy 1 lần làm nóng, rồi đo 5 lần, lấy trung vị. Thứ tự cấu hình xáo trộn.
- `torch.cuda.synchronize()` trước và sau mỗi lần bấm giờ.

| Đo | Cách đo |
|---|---|
| Thời gian tới token đầu (TTFT) của receiver | Từ lúc có payload tới token đầu tiên, gồm cả tokenize |
| Thời gian cắt KV ở sender | Đo riêng |
| Bộ nhớ GPU đỉnh ở receiver | `max_memory_allocated` |
| Payload | Đếm byte |

### E2. Đường truyền

| Kênh | Đo hay tính |
|---|---|
| Cùng GPU | Đo |
| GPU → RAM → GPU (hai tiến trình, không chung bộ nhớ GPU) | Đo |
| Mạng 1, 10, 100 Gbps | **Tính** = byte / băng thông, ghi rõ là tính |

Báo **băng thông hòa vốn**: đường truyền phải nhanh hơn mức này thì KV mới có lợi.

> B* = payload KV / (TTFT text − TTFT KV)

*Ví dụ minh họa, không phải số đo:* payload 12,7 MiB. Nếu KV tiết kiệm 0,2 giây thì B* khoảng 0,5 Gbps. Nếu chỉ tiết kiệm 5 ms thì B* khoảng 21 Gbps.

### E3. Theo độ dài

Đoạn chọn ở đây ngắn. Đo TTFT của text và KV với n = 32, 64, 128, 256, 512, 1024, 2048 token. Dừng nếu gần hết bộ nhớ GPU (reserved trên 3,8 GiB, cùng mức ở quy tắc loại số đo).

Chạy thêm Qwen3-0.6B bf16 (KV 112 KiB mỗi token) làm điểm so thứ hai, chỉ đo thời gian.

### E4. EM

- 1000 question của WIDE test, câu được chọn giữ nguyên.
- Chạy mới cả 8 cấu hình, batch 1: `KV-sel`, `TXT-sel`, `TXT-title` ở budget 10% và 25%, `KV-full`, `TXT-full`.
- `KV-sel`, `KV-full` chạy lại bằng cache cắt thật, không lấy số của WIDE (khác bản nháp). Lý do: để EM và thời gian dùng đúng một cách làm. Số câu trả lời trùng với WIDE được báo ở E0.

Câu được chọn là của cấu hình B trong WIDE (20 head tìm bằng nhãn bằng chứng trên 300 question khác). Tập này đã dùng để đo KV, nhưng chưa có câu trả lời text nào và phần chọn câu không đổi.

`TXT-title` gửi nhiều token hơn `KV-sel` vì có thêm tên đoạn. Số token được báo cùng kết quả.

## 5. Vì sao thiết kế như vậy

| Rủi ro | Cách xử lý |
|---|---|
| KV "nhanh" giả vì chỉ che | Cắt thật, kiểm bằng E0 |
| Đối thủ text quá yếu | Thêm `TXT-title` |
| Chênh lệch bị chìm trong nhiễu đo | Lặp 5 lần, làm nóng, so theo cặp |
| Bộ nhớ GPU tràn sang RAM làm sai thời gian | GPU phải trống; theo dõi bộ nhớ đỉnh; bỏ lần đo bị tràn |
| Kết quả chỉ đúng cho máy chậm | Báo theo độ dài và băng thông hòa vốn |

**Thiên lệch phải ghi rõ:** GTX 1650 với model 4-bit prefill chậm, nên **có lợi cho KV**. Trên GPU mạnh, phần thời gian KV tiết kiệm được sẽ nhỏ hơn nhiều.

## 6. Giả thuyết (ngưỡng đề xuất, cần duyệt)

| | Giả thuyết (budget 10%) | Được ủng hộ khi |
|---|---|---|
| **H1** | Cùng GPU, `KV-sel` có TTFT thấp hơn `TXT-sel` ít nhất 20% | Cận trên KTC 95% của tỉ số KV/text < 0,8 |
| **H2** | EM của `KV-sel` không kém `TXT-title` quá 3 điểm | Cận dưới KTC 95% của chênh lệch > −3 |
| **H3** | EM của `KV-sel` cao hơn `TXT-title` | McNemar p < 0,05; chỉ xét khi H2 đạt |

**Cách tính (khóa cùng ngưỡng):**

- **H1:** mỗi question lấy trung vị 5 lần đo của từng cấu hình, rồi lấy tỉ số `KV-sel`/`TXT-sel`. Số tổng là trung bình nhân của các tỉ số. KTC 95% bằng bootstrap 10.000 lần, lấy mẫu trong từng bộ. TTFT **không** tính thời gian cắt ở sender; tỉ số có tính thời gian cắt được báo kèm.
- **H2:** chênh lệch EM theo cặp `KV-sel` − `TXT-title` trên 1000 question, KTC bootstrap như trên.
- **H3:** McNemar chính xác, hai phía, chênh lệch phải dương.

**Quy tắc loại số đo:** khi đang đo thời gian mà có tiến trình khác dùng GPU thì dừng, question đó không được lưu, rồi chạy tiếp sau. Không loại question nào khác. Nếu có question mà bộ nhớ GPU giữ (reserved) trên 3,8 GiB thì báo thêm H1 sau khi bỏ các question đó.

Chỉ báo kèm: budget 25%, full, `TXT-sel`, từng bộ, payload, bộ nhớ, B*, đường theo độ dài.

**Dự đoán của tôi, ghi trước khi đo:** trên GPU này KV tới token đầu nhanh hơn, nhưng số tuyệt đối dưới một giây; qua mạng chậm thì text thắng.

## 7. Kết quả nào dẫn tới đâu

| Kết quả | Paper đi hướng nào |
|---|---|
| H1 và H2 đạt | Giữ hướng: gửi KV để khỏi prefill lại khi chung GPU. Viết Introduction |
| H3 đạt | Thêm hướng: KV mang ngữ cảnh mà text mất |
| H1 không đạt, H3 không đạt | Chuyển trọng tâm sang cách chọn câu, dùng được cho cả text |

## 7b. Sửa đổi 1 (30/12, trước E0)

**Sửa gì:** E4 quay về cách của bản nháp.

- `KV-sel`, `KV-full`: lấy câu trả lời của WIDE (che bằng mask, batch 8), **chỉ khi E0 đạt**.
- `TXT-sel`, `TXT-title`, `TXT-full`: chạy mới, batch 1.
- E0 báo thêm số câu trả lời trùng giữa cắt thật (batch 1) và WIDE (batch 8).

**Lý do:** chạy thử đo thời gian trên 2 question cho thấy chạy lại cả KV và text cho 1000 question mất khoảng 6 giờ. Lấy KV từ WIDE còn khoảng 4 giờ.

**Đã thử rồi bỏ:** chạy text theo batch. Trên card này batch từ 4 trở lên làm mỗi bước sinh tốn 0,45 giây thay vì 0,07 giây, nên chậm hơn.

**Đã thấy lúc sửa:** thời gian của 2 question, và câu trả lời của 6 question chạy thử (27 prompt). Chưa có số EM tổng nào.

Ngưỡng và cách tính H1, H2, H3 giữ nguyên.

## 7c. Kết quả E0 và hệ quả (30/12, trước E1 và E4)

**E0 không đạt:** cắt thật và mask cho cùng token ở 195/200 cặp (97,5%), ngưỡng là 98%. Số câu trả lời trùng giữa cắt thật và WIDE: 193/200.

**Tìm nguyên nhân** (5 cặp lệch, thêm 15 cặp trùng làm đối chứng):

- Cả 5 cặp tách nhau ở chỗ hai token gần bằng điểm. Khoảng cách log-prob giữa hai token luôn là bội số của 0,125, đúng bước làm tròn của logit bf16.
- 15 cặp trùng: lệch log-prob của token được chọn, trung vị 0,004, lớn nhất 0,188.
- Trên CPU (float32) hai cách trùng nhau tới 1e-6.

Kết luận: sai số làm tròn, không thấy lỗi trong cách cắt.

**Hệ quả:** điều kiện ở mục 7b không đạt, nên **không lấy câu trả lời của WIDE**. E4 chạy mới cả 8 cấu hình, batch 1, `KV` bằng cache cắt thật (đúng bản khóa đầu). Ngưỡng 98% không đổi.

## 8. Cách chạy

| Bước | Lệnh | Ước tính thô |
|---|---|---|
| Tự kiểm tra (CPU) | `python cost_run.py --part selftest`, `python cost_stats.py --selftest` | dưới 1 phút |
| E0 | `python cost_run.py --part e0` | 40 phút |
| E1, E2 | `python cost_run.py --part e1` | 3,5 giờ |
| E3 | `python cost_run.py --part e3`, thêm `--model 06b` | 20 phút |
| E4 | `python cost_run.py --part e4` | 6 giờ |
| Bảng và kiểm định | `python cost_stats.py` | dưới 1 phút |

Chạy theo đúng thứ tự trên: các phần đo thời gian trước, E4 sau cùng. **Đổi thứ tự (30/12, 23:07):** E1 tạm dừng ở 33/200 theo yêu cầu (17:15). Khi chạy tiếp, E4 chạy trước, rồi phần còn lại của E1 và E3, vì lúc đó có ứng dụng khác đang giữ GPU nên chưa đo thời gian được. E4 không đo thời gian nên không bị ảnh hưởng. Số đo nằm ở `runs/cost/`. Mã băm của file này và của code được ghi vào `manifest.json` mỗi lần chạy.
