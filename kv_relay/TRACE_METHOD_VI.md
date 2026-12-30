# Hai dấu vết trong KV: câu hỏi, tranh luận và phương pháp

Ngày 29/12/2026. Trạng thái: **đề xuất, chưa duyệt, chưa có thí nghiệm mới nào chạy xong**. Bổ sung cho [SCOPE_METHOD_PLAN_VI.md](SCOPE_METHOD_PLAN_VI.md) (Scope + Need, TN1–TN4), không thay thế.

## 1. Ý chính

Khi sender đọc bằng chứng `E`, đọc mệnh lệnh `I`, rồi gửi đi một đoạn (một câu của `E`, hoặc ghi chú nó tự viết), KV của đoạn đó mang hai **dấu vết**:

| Dấu vết | Là gì | Giả thuyết |
|---|---|---|
| **Bằng chứng** | Đoạn gửi đi đã "đọc" phần còn lại của `E` | Có lợi: giúp hiểu đúng câu bị cắt rời |
| **Mệnh lệnh** | Đoạn gửi đi đã "đọc" việc của sender | Có hại: kéo receiver sang việc khác |

Gửi văn bản thì xoá cả hai. Gửi KV thì giữ cả hai. **Phương pháp: giữ dấu vết bằng chứng, xoá dấu vết mệnh lệnh.**

*Ví dụ thật (HotpotQA #211).* Câu được gửi mở đầu bằng "**She** first gained national attention in 1988 as a winner on *You Can Be a Star*", còn câu nêu tên "She" (Lari White) đã bị bỏ. KV gốc trả lời đúng *You Can Be a Star*. KV tính lại mà không thấy phần còn lại, và văn bản, đều nhầm sang một ca sĩ khác: *American Idol*.

## 2. Manh mối từ dữ liệu đã có

E1 kết luận "KV không hơn văn bản". Tách hiệu đó làm hai, trên cùng 250 câu mỗi bộ (EM, câu chọn theo trùng từ):

| | KV − văn bản | = dấu vết bằng chứng | + phần còn lại |
|---|---:|---:|---:|
| HotpotQA | +2,0 | **+3,6** [+0,8; +6,4] | −1,6 [−4,8; +1,6] |
| SQuAD | −3,6 | +0,4 [−2,0; +2,8] | **−4,0** [−7,6; −0,4] |

Hai lực có vẻ **ngược dấu và che lấp nhau**. Dấu vết bằng chứng giúp khi câu đáp án vẫn được giữ (+4,5; 9 thắng, 2 thua), gần như không giúp khi câu đó đã bị bỏ (+1,4; 1:0). Nó giúp *hiểu* phần được gửi, không *khôi phục* phần bị bỏ.

**Đây mới là manh mối:**

- Phân tích thăm dò. Theo kiểm định đã đăng ký của E1, +3,6 có p Holm = 0,16.
- Trong 9 câu thắng, ít nhất một câu (#107) chỉ khác cách viết đáp án, và ba câu văn bản cũng trả lời đúng.
- Nếu chỉ gửi đúng câu chứa đáp án thì dấu vết bằng chứng không còn (SQuAD +1,2; HotpotQA −0,9).
- "Phần còn lại" trộn ba thứ: dấu vết mệnh lệnh, khoảng trống vị trí, cách trình bày prompt.

Tính lại bằng `python e1_trace_decomp.py runs/e1/main/records.jsonl` ([kết quả](runs/e1/main/E1_TRACE_DECOMP.txt)).

## 3. Tranh luận với các bài hiện có

| Câu hỏi | Họ nói | Phản biện | Phép thử phân xử |
|---|---|---|---|
| **Q1. Lệch KV là lỗi cần sửa?** | [RelayCaching](https://arxiv.org/abs/2603.13289), [KVCOMM](https://arxiv.org/abs/2510.12872): lấy tính lại toàn bộ làm chuẩn, sửa KV cho giống chuẩn. Dùng lại thô trên GSM8K: 86,0 → 40,3 | Chuẩn đó xoá cả dấu vết có lợi, nên trần của họ là văn bản | `E1I0` có hơn văn bản không |
| **Q2. KV mang thêm thông tin ngầm?** | [MEMENTO](https://arxiv.org/abs/2604.09852): có, khoảng 15 điểm trên AIME24 | Đo trên model *đã huấn luyện* cho việc này, một agent, một bộ dữ liệu | Lặp lại với model đóng băng, giữa hai agent |
| **Q3. Agent nhầm việc do KV nhiễm mệnh lệnh?** | [LatentRemedy](https://arxiv.org/abs/2610.18014): có, 85,9 → 2,3 trên ArgKP | Không có đối chứng trung tính. Có thể do khối KV *thiếu mệnh lệnh của B*, không phải *nhiễm mệnh lệnh của A* | TN1 (đang chạy) |
| **Q4. Che ô mệnh lệnh là đủ?** | Pilot của ta: sao chép 95 → 0 | Pilot không có nội dung nào do sender viết. [P-VMI](https://arxiv.org/abs/2610.09027) cho thấy nguồn đã bị che vẫn điều khiển được đầu ra qua KV của các lượt sau (tấn công có tối ưu) | `E1I1` so với `E1I0` |
| **Q5. Thấy bằng chứng lúc mã hoá có ích?** | [Encoding-Time Access](https://arxiv.org/abs/2611.29107): có, +7,6 F1 trên MuSiQue | Receiver của họ vẫn thấy *toàn bộ* bằng chứng, và không xét mệnh lệnh | Đo khi receiver chỉ thấy phần được gửi |
| **Q6. Sao không gửi văn bản?** | [LatentCommBench](https://arxiv.org/abs/2612.03355): văn bản thắng (F1 40,4 so với 31,7 của CacheBack) | Đúng với các cách hiện có, vì chúng giữ cả dấu vết xấu | `E1I0` phải thắng văn bản, nếu không thì **dừng** |

Q1 và Q2 mâu thuẫn trực tiếp: một bên coi độ lệch là lỗi, một bên coi là lợi ích. Cách hoà giải: **độ lệch là tổng của hai dấu vết ngược dấu**, và mỗi bài gặp trường hợp một bên trội.

## 4. Phương pháp

Tạm gọi **Scope lúc ghi**. Scope hiện tại che mệnh lệnh *khi receiver đọc*. Bản này còn che mệnh lệnh *khi KV được tạo*.

```text
Prompt của sender:   [hệ thống] [bằng chứng E] [mệnh lệnh I] [ghi chú y do sender viết]

1. Đặt E trước I        → KV của E sạch mệnh lệnh theo nhân quả, không tốn gì thêm
2. Sender viết y        → như thường, vẫn thấy I
3. Tính lại KV của y    → một lượt, che I, vẫn cho thấy E
4. Gửi                  → câu được chọn của E (Need) và/hoặc y. Không bao giờ gửi I
```

Mỗi token gửi đi thoả cùng một quy tắc: **đã thấy bằng chứng, chưa thấy mệnh lệnh.**

**Bốn góc của một hình vuông** (cùng token, cùng vị trí, chỉ khác lúc mã hoá được thấy gì):

| | Thấy mệnh lệnh | Không thấy mệnh lệnh |
|---|---|---|
| **Thấy bằng chứng** | `E1I1`: relay KV thường | **`E1I0`: phương pháp** |
| **Không thấy** | `E0I1` | `E0I0`: gần với gửi văn bản |

**Tính chất**

- *Xoá đúng, không xấp xỉ:* với `y` cho trước, KV của `y` ở `E1I0` không phụ thuộc `I`, vì cả `E` lẫn `y` đều không đọc `I`. Ảnh hưởng của `I` lên *câu chữ* của `y` vẫn còn, giống như khi gửi văn bản.
- *Chi phí:* tính lại |y| token, bằng số token receiver phải đọc nếu nhận văn bản. Với J receiver chỉ làm một lần thay vì J lần. Phần câu chọn từ `E` không phải tính lại.
- *Theo chuỗi:* ghi chú sau hấp thụ ghi chú trước, nên dấu vết bằng chứng tích luỹ còn dấu vết mệnh lệnh luôn bằng 0. Đây là dự đoán cho TN3.
- *Cái giá:* KV nặng hơn văn bản rất nhiều (144 KiB mỗi token ở 4B bf16), nên chỉ hợp khi các agent dùng chung bộ nhớ. Dấu vết bằng chứng cũng có thể làm lộ dữ liệu riêng của sender.

## 5. Đóng góp

| Ý | Tình trạng |
|---|---|
| Tách độ lệch KV thành dấu vết bằng chứng và dấu vết mệnh lệnh, đo riêng từng cái | Chưa thấy ai làm |
| Quy tắc "thấy bằng chứng, không thấy mệnh lệnh" khi tạo KV để gửi | Chưa thấy ai làm |
| Giải thích vì sao các bài ở Q1 và Q2 trái nhau | Chưa thấy ai làm |
| Đặt nội dung trước mệnh lệnh | **Đã có** (MORTIS, DeLM), nhưng để tăng dùng lại cache |
| KV của tóm tắt mang dấu vết nguồn | **Đã có** (MEMENTO) |
| **Need: trừ attention của câu hỏi trung tính** | **Đã có.** [ICR](https://arxiv.org/abs/2410.02642) (ICLR 2025) trừ attention của câu hỏi rỗng "N/A" để xếp hạng tài liệu, gần như y hệt. Chỉ dùng làm công cụ, không nhận là mới |

"Chưa thấy" dựa trên khoảng 15 lượt tìm và các bài đọc một phần. Phải tìm lại trước khi viết bài.

## 6. Thí nghiệm

### T1. Hình vuông trên câu được chọn (chạy đầu tiên)

E1 đã có nửa hình vuông (`kv` = `E1I1`, `re` = `E0I1`). T1 thêm nửa còn lại.

- **Điều kiện (7):** bốn góc; `order` (đặt `E` trước `I`, bản dùng thật của `E1I0`); văn bản; không gửi gì.
- **Dữ liệu:** HotpotQA và SQuAD, 600 câu mỗi bộ, chưa dùng ở E1 và H5. Câu chọn theo trùng từ để mọi điều kiện gửi cùng một nội dung.
- **Cỡ mẫu:** 600 câu phát hiện được +3,6 điểm với xác suất trên 95%, nhưng +1,8 điểm chỉ khoảng 50%.
- **Thời gian:** khoảng 2 giây mỗi điều kiện (tốc độ của E1), tức khoảng 2,5 giờ mỗi bộ.

| Kết quả | Đi tiếp |
|---|---|
| `E1I0` hơn văn bản ≥ 3 điểm, p < 0,05 trên HotpotQA | **Phương pháp đứng vững.** Sang T2 |
| `E1I0` hơn `E1I1` nhưng chỉ ngang văn bản | Chỉ có dấu vết mệnh lệnh. Bài báo còn: "KV ngang văn bản mà không phải đọc lại" |
| `E1I0` hơn `E0I0` nhưng vẫn thua văn bản | Có lợi ích thật, nhưng cách trình bày KV ăn mất. Sửa vị trí và cách trình bày trước |
| `E1I0` không hơn `E0I0` | Dấu vết bằng chứng không đáng kể. **Bỏ ý này**, quay về Scope + Need |

### T2. Ghi chú do sender viết (thay phần `note_kv` / `note_text` của TN2)

Thiết kế TN2 hiện tại so `note_kv` với `note_text`, tức `E1I1` với `E0I0`. **Phép so đó trộn hai dấu vết**: nếu chúng triệt tiêu nhau, kết quả sẽ là "không khác" và ta kết luận sai. Cần đủ bốn góc.

Script đã có: `trace_pilot.py`, gồm ba kiểu mệnh lệnh: tóm tắt khi chưa biết câu hỏi, ghi chú khi đã biết câu hỏi, và tóm tắt kèm một luật ngầm để đo riêng dấu vết mệnh lệnh. Mới chạy thử **1 câu** trên 0,6B để kiểm mã, chưa có kết quả. Phải loại các câu mà ghi chú tự lộ luật ngầm (đã gặp ở câu thử).

### T3. Độ sâu 2, 4, 8

Như TN3, thêm `E1I0`. Dự đoán: KV đầy đủ giảm theo độ sâu, `E1I0` thì không, và khoảng cách với văn bản **tăng** theo độ sâu.

**Đối thủ bắt buộc:** văn bản · prompt sạch kèm prefix cache · nhắc lại mệnh lệnh · RelayCaching · câu chọn từ `E` có cùng số ô với ghi chú.

## 7. Phản biện mạnh nhất với chính đề xuất này

1. **Lợi ích có thể nhỏ.** Ước tính tốt nhất hiện có là +3,6 điểm trên một bộ, bằng 0 trên bộ kia. Kỳ vọng nó lớn hơn với ghi chú tự viết và chuỗi sâu là suy đoán.
2. **Nếu gửi được câu gốc của `E` thì viết ghi chú làm gì?** Viết ghi chú còn chậm hơn (8,3 so với 3,3 giây trên SQuAD). Vì vậy T1 làm trên câu gốc trước. Ghi chú chỉ đáng khi `E` quá dài hoặc phải qua nhiều agent.
3. **Model nhỏ và nén 4 bit.** Dấu vết có thể mạnh hoặc yếu hơn ở model lớn.

## 8. Mức độ đọc các bài

LatentRemedy: đọc phần chính, tìm từ khoá toàn bộ PDF gồm phụ lục, không thấy đối chứng trung tính hay che mệnh lệnh. RelayCaching: gần đủ. MEMENTO, Encoding-Time Access, P-VMI, KVCOMM, LatentCommBench: đọc một phần, một số chi tiết lấy từ bản tóm tắt tự động. ICR: chỉ đọc trích đoạn. Đối chiếu bản gốc trước khi trích số vào bài viết.
