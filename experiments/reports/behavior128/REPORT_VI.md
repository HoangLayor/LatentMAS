# Phân tích hành vi và câu trả lời sai — Single, TextMAS, LatentMAS

**Kết quả chính:** TextMAS có khả năng sửa lỗi nhưng cũng duy trì giả định sai qua nhiều agent. LatentMAS giảm token/thời gian ở pilot 128 mẫu, song có lỗi lặp output, chuyển hệ chữ và sai định dạng đáp án. Các lỗi này tái xuất hiện với cùng seed; chưa xác định nguyên nhân ở bước latent nào.

## 1. Phạm vi và độ tin cậy

- **Phân tích chính:** 128 câu ARC-Challenge có đủ ba setting, Qwen3-4B, sequential, seed 42. LatentMAS: 3 agent trung gian × 40 latent steps, có realignment; Judger sinh văn bản.
- **Bổ sung:** lượt 256 có Single/LatentMAS hoàn tất; TextMAS dừng ở 80 câu do bước Slurm bị CANCELLED. Không dùng 80 câu TextMAS để xếp hạng với 256 câu của hai setting kia.
- Đã kiểm tra **976 records** của hai lượt: câu hỏi/gold/hash, parser và cờ đúng/sai khớp. Tracked source không đổi. Không chạy thêm model, không sửa gold hay scoring.
- ID trong báo cáo bắt đầu từ **1**. Các loại lỗi là nhận xét thủ công, không thay thế nhãn benchmark. Đã đọc đối chiếu 19 câu có ít nhất một setting sai ở lượt 128 và 9 trường hợp bổ sung ở lượt 256.

## 2. Lỗi tổng hợp trên cùng 128 câu

| Chỉ số | Single | TextMAS | LatentMAS |
|---|---:|---:|---:|
| Đúng / sai | 113 / 15 | 118 / 10 | 116 / 12 |
| Accuracy | 88,3% | **92,2%** | 90,6% |
| Sai nhưng prediction vẫn là a/b/c/d | 10 | 10 | 9 |
| Prediction ngoài a/b/c/d | 5 | 0 | 3 |
| Câu có generation chạm cap | 7 | 0 | 3 |
| Tổng output tokens | 112.719 | 255.557 | 57.409 |
| Thời gian xử lý mẫu | 85,7 phút | 205,7 phút | 54,9 phút |

LatentMAS so với Single: sửa đúng 6 câu, làm sai 3 câu; **+2,34 điểm %**, nhanh hơn **1,56×**. So với TextMAS: sửa đúng 3 câu, làm sai 5 câu; **−1,56 điểm %**, nhanh hơn **3,75×**, giảm **77,5% output tokens**. Tốc độ chỉ áp dụng trong lần chạy này; tokens không gồm prompt/latent slots, còn thời gian đã gồm công việc latent và trace gốc.

Có **19 câu** ít nhất một setting sai; 109 câu cả ba đúng và 6 câu cả ba sai. Không đồng nhất “sai theo gold” với “mọi câu trong lời giải đều sai”.

## 3. TextMAS: lúc nào phản biện có ích, lúc nào chỉ củng cố sai sót?

| Mẫu | Gold; kết quả Single / Text / Latent | Quan sát chuỗi TextMAS | Đánh giá |
|---|---|---|---|
| **#50 — learned behavior** | A; D / **A** / D | Planner nghiêng B. Critic nêu “critical error”, chuyển sang tiger hunting A; Refiner và Judger giữ A. | Ví dụ rõ của **sửa lựa chọn sai** giữa các agent, dù lời giải vẫn có nhiều dè dặt. |
| **#57 — ghi dữ liệu cá** | C; C / **C** / D | Critic phân biệt chart để ghi/tổ chức dữ liệu với graph để biểu diễn quan hệ; Refiner giữ đúng trọng tâm “recording”. | Phản biện làm rõ yêu cầu; Latent Judger đổi trọng tâm thành “visualizing”, chọn D. |
| **#12 — Mặt Trời và đại dương** | A; A / **C** / A | Planner thêm tiêu chí “direct effect”. Critic xác nhận C, Refiner củng cố C, Judger chọn C. | **Đổi tiêu chí rồi đồng thuận**, không có bằng chứng mới. Đề chỉ nói “effect”, không yêu cầu tác động trực tiếp. |
| **#70 — primary cause of rainstorms** | A; C / **C** / A | Critic đã lưu ý Sun là “primary driver” A, nhưng Refiner/Judger vẫn ưu tiên condensation C. | Feedback có thông tin liên quan nhưng **không dẫn đến sửa quyết định**. Đây cũng là khác biệt cách đọc “primary”/“direct”. |
| **#71 — tài nguyên cần cho sự sống** | A; `2` / **D** / A | Planner chuyển từ “necessary” sang “available”. Critic đưa D=1 vì Mặt Trăng có ánh sáng; Refiner tiếp tục đếm tài nguyên hiện có. | **Trượt yêu cầu bài toán** xuyên chuỗi: điều kiện cần bị thay bằng khả năng sẵn có. Latent chỉ được xác nhận khớp gold, không chứng minh lập luận về mọi dạng sống đúng. |
| **#11 — prokaryotic/eukaryotic** | B; B / **C** / C | Critic nhận ra cả hai đều có plasma membranes nhưng vẫn gợi C nếu bị buộc chọn; cuối cùng C. | Phát hiện mâu thuẫn chưa đủ: chuỗi không loại lựa chọn mà chính nó đã bác bỏ. |

Hai hành vi đáng lưu ý khác:

- **#73:** Refiner viết “Peer-reviewed studies confirm” nhưng không đưa nguồn; cả chuỗi chọn A trái gold B. Đây là viện dẫn thẩm quyền không được chứng thực trong trace, không phải bằng chứng mới.
- Planner nhiều lần đưa sẵn lựa chọn dù prompt yêu cầu không trả lời cuối; Critic có lúc dùng placeholder cho “Original Plan” thay vì chép lại. Điều này cho thấy tuân thủ vai trò chưa nhất quán. Original plan vẫn còn trong context tích lũy, nên không thể quy lỗi chỉ cho placeholder.

**Giới hạn suy luận:** trace cho thấy sự tiếp nối nội dung qua các agent; chưa có ablation để chứng minh agent trước gây ra lựa chọn cuối. Không nên kết luận mọi sự đồng thuận đều có hại: #6, #29, #87, #105, #123 là những trường hợp TextMAS khớp gold khi Single sai.

## 4. LatentMAS: lỗi nổi bật không chỉ là chọn sai nhãn

### 4.1. Ba ca thoái hóa output trong pilot

| ID | Nội dung | Latent Judger | Đối chiếu |
|---|---|---|---|
| **#24** | Hai cốc nước tiến về nhiệt độ phòng | Trộn chữ Ả Rập, lặp `about`/cụm ký tự; 2048 tokens, prediction null | Single và TextMAS đều C, đúng gold |
| **#68** | Năng suất cây trồng ở thung lũng | Trộn hệ chữ rồi lặp `Which`; 2048 tokens, null | Hai setting kia đều D, cũng sai theo gold C |
| **#73** | Khí hậu và bão | Lặp `Hur`; 2048 tokens, null | Single/TextMAS chọn A; gold B |

Chuỗi từ giống nhau liên tiếp dài nhất lần lượt **682 / 1160 / 997 từ**, đếm bằng regex `\w+`. Đây là số từ trong output, **không phải latent steps**. Cả ba ca vẫn tính sai: **3/128 mẫu, 25% số lỗi LatentMAS**. #24 là đối chứng nổi bật nhất vì hai setting còn lại giải được câu đó.

### 4.2. Chuyển hệ chữ có thể xuất hiện cả khi chấm đúng

- Trong final output, detector có ít nhất một ký tự Arabic/CJK/Cyrillic tìm thấy **18/128 ca LatentMAS**, **1/128 Single**, **0/128 TextMAS**. Đây là marker để rà soát, không phải cứ có ký tự đó là output hỏng.
- **14/18 ca LatentMAS vẫn đúng theo gold.** Vì vậy, accuracy không phản ánh hết độ sạch của output.
- TextMAS cũng có chuyển hệ chữ ở agent trung gian trên **5/128 câu**; ví dụ Refiner #57 có một câu tiếng Trung nhưng Judger vẫn trả C hợp lệ. Không coi hiện tượng đa ngôn ngữ là đặc hữu của latent.

### 4.3. Đúng nhãn vẫn có thể tự mâu thuẫn

- **#29:** LatentMAS chọn C đúng gold, nhưng output có nhiều dấu `_` và lý giải C bằng “food chain” dù C là oxygen release. Chấm đúng không xác nhận chất lượng giải thích.
- **#87:** output vừa nói `\boxed{A} is incorrect`, vừa kết thúc bằng `\boxed{A}`; parser chấm đúng A.
- **#11:** final nói plasma membranes không phải đặc điểm phân biệt, rồi chọn C là plasma membranes. Đây là mâu thuẫn trong văn bản Judger; không thể từ đó biết Planner/Critic latent đã biểu diễn điều gì.
- **#105:** Judger mô tả dark glasses không chống bào tử nhưng cuối cùng vẫn chọn kính B; TextMAS chọn masks C theo gold.

## 5. Single và parser: không gộp mọi lỗi thành thiếu kiến thức

Single có 7 ca chạm 2048 tokens. 5 ca prediction không hợp lệ là **#29, #30, #71, #87, #113**; parser lần lượt trả `100`, null, `2`, `1940`, `3`.

Code dùng parser chung `extract_gsm8k_answer`: ưu tiên box cuối, nếu không có thì lấy số cuối trong output. Vì vậy, `1940` ở #87 là **fallback từ văn bản bị cắt**, không phải lựa chọn hợp lệ cho ARC. Nhiều đoạn có “wait”, “not sure” và đổi ý liên tục; đây là suy luận do dự kéo dài, khác kiểu lặp từ vô nghĩa của LatentMAS.

Ở **#50 và #73**, Single chạm cap nhưng vẫn có prediction D/A vì box xuất hiện **trước `</think>`**, trong khi phần giải thích sau đó chưa hoàn tất. Parser upstream không giới hạn box ở phần final answer. Cả hai vẫn sai theo gold; hiện tượng này không làm tăng accuracy trong pilot nhưng quan trọng khi diễn giải “đã trả lời xong”.

## 6. Quan sát được gì về latent steps?

**Có bằng chứng:** mọi trace LatentMAS ghi Planner/Critic/Refiner = **40/40/40** và output văn bản trung gian rỗng. Source có vòng lặp `range(latent_steps)`, truyền KV cache tích lũy sang agent kế tiếp rồi sang Judger. Realignment dùng FP32 và chuẩn hóa norm.

**Không có telemetry:** hidden vectors, norm từng bước, NaN/Inf, cosine giữa các bước, KV length/position thực tế và phân phối logits trước decode không được lưu. Do đó **chưa thể xác định lỗi bắt đầu ở agent nào, bước thứ mấy, hay có numerical collapse hay không**. Số 40 trong trace là cấu hình, không phải phép đo độc lập toàn bộ trajectory.

Từ input IDs và cấu hình, context *dự kiến* trước Judger decode ở pilot khoảng **716–1120 vị trí**; ba ca #24/#68/#73 là **984/872/904**. Cộng trần decode 2048 vẫn thấp hơn `max_position_embeddings=40960`. Chưa thấy dấu hiệu vượt context theo kích thước dự kiến; chưa có log để loại trừ lỗi cache/position thực tế.

Nguồn code: [latent loop và giá trị trả về](../upstream/models.py), [latent orchestration](../upstream/methods/latent_mas.py), [parser](../upstream/utils.py). `latent_vecs_all` được tạo trong hàm nhưng không xuất ra artifact; không dùng final output làm bằng chứng cho nội dung các agent latent.

## 7. Bổ sung từ lượt 256: hai phát hiện quan trọng

### 7.1. Các kết quả so sánh có cùng denominator

| Phạm vi | Single | TextMAS | LatentMAS |
|---|---:|---:|---:|
| 80 câu đầu, lượt mới | 69/80 = 86,25% | 70/80 = 87,50% | 70/80 = 87,50% |
| Toàn bộ 256 câu | **230/256 = 89,84%** | Chưa đủ | 225/256 = 87,89% |
| Sai có nhãn a/b/c/d, trên 256 | 17 | — | 19 |
| Prediction không hợp lệ, trên 256 | 9 | — | 12 |

Trên 256 câu, LatentMAS thấp hơn Single **5 câu, tương đương 1,95 điểm %**. Xu hướng accuracy của pilot không đủ ổn định để kết luận LatentMAS tốt hơn Single. Không gộp thời gian hai node: các output trùng nhau nhưng tốc độ xử lý khác nhau.

### 7.2. Sai alphabet dù nội dung chọn đúng

- **#153 — plateau:** lập luận chọn buildup of cooled lava, tức option D/gold D, nhưng viết `\boxed{د}`. **675 tokens**, không chạm cap; parser trả `د` và chấm sai.
- **#247 — hai thành phố khác khí hậu:** kết luận elevation, tức A/gold A, nhưng viết `\boxed{ا }`. **419 tokens**, không chạm cap; parser trả `ا` và chấm sai.

Hai ca này chứng minh **tăng max_new_tokens không xử lý được mọi lỗi**. Cần tách tuân thủ alphabet với chọn đúng nội dung khi phân tích; accuracy upstream vẫn giữ nguyên, không tự transliterate hoặc cộng lại điểm.

Trong 256 ca LatentMAS, có **38 final outputs** mang marker hệ chữ, 24 trong số đó vẫn chấm đúng. Có 10 ca chạm cap: **8 ca có lặp/thoái hóa rõ khi đọc** (#24, #68, #73, #136, #199, #224, #252, #255); #140 và #183 chủ yếu do dự kéo dài. Hai lỗi định dạng không-cap là #153/#247. Phân loại 8 ca là rà soát thủ công; heuristic lặp một từ sẽ bỏ sót loop nhiều từ như #136/#255.

**Tính lặp lại:** final outputs và output từng agent khớp nguyên văn trên mọi mẫu trùng giữa hai lượt: Single **128/128**, TextMAS **80/80**, LatentMAS **128/128**. Các lỗi pilot tái xuất hiện với cùng seed/cấu hình trên node mới; đây chưa phải bằng chứng ổn định qua nhiều seed hay bằng chứng nguyên nhân lỗi.

## 8. Rà soát gold và ưu tiên kiểm tra trước khi cải tiến

**#55 — Europa** cần kiểm tra nhãn/diễn đạt: cả ba chọn tectonic movements B, gold là asteroid impacts C. NASA mô tả ứng suất thủy triều khiến vỏ băng biến dạng và nứt; thông tin này làm câu hỏi đáng được rà soát độc lập, **chưa đủ để tự đổi gold của benchmark**. [NASA: Long-Stressed Europa Likely Off-Kilter at One Time](https://www.nasa.gov/solar-system/long-stressed-europa-likely-off-kilter-at-one-time/)

| Ưu tiên | Kiểm tra đề xuất | Mục đích |
|---|---|---|
| 1 | Giữ bộ ca #24/#68/#73, thêm #153/#247 và các ca đối chứng đúng | Theo dõi riêng lặp output, chuyển hệ chữ, sai alphabet; không chỉ accuracy |
| 2 | Observer chỉ ghi: norm trước/sau realignment, finite checks, cosine, KV lengths/positions theo agent/step | Xác định vị trí bất thường thay vì đoán từ final text; không đổi prompt/scoring baseline |
| 3 | Đối chứng có kiểm soát về cache transfer, latent depth và realignment; chọn tham số trên validation riêng | Phân biệt nguyên nhân do pipeline với ảnh hưởng của prompt/precision/backend; không tuning bằng lỗi test |
| 4 | Với TextMAS, theo dõi feedback có thay đổi lựa chọn và có giữ đúng câu hỏi không | Nhắm lỗi #12/#70/#71, tránh dùng độ dài/số agent làm đại diện chất lượng phản biện |
| 5 | Báo cáo strict accuracy và chẩn đoán semantic/format thành hai mục | Giữ baseline tái lập được; normalization chỉ là phân tích phụ được ghi rõ |

Chưa có ablation hay telemetry số học nên không quy kết realignment/KV cache là nguyên nhân. Chưa chạy các kiểm tra đề xuất ở trên.

## 9. Bằng chứng để đọc từng câu

- [Casebook HTML — 28 câu, nguyên văn output và prompt của từng agent](casebook.html): 19 câu của pilot và 9 ca bổ sung; phần raw dài có thể mở/đóng.
- [Danh mục 19 câu lỗi pilot, nhận xét từng câu và từng setting — CSV](error_catalogue_128.csv).
- [Số liệu và các marker có thể tính lại — JSON](findings.json); [script tạo bằng chứng](build_evidence.py).
- Dữ liệu gốc: `../results/<method>/predictions.jsonl`; lượt 256: `../../latentmas-repro-4868195/results/<method>/predictions.jsonl`. Script không chỉnh sửa các file này.
