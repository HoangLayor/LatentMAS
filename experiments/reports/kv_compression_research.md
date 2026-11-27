# Nén KV-cache khi chuyển giữa các latent agent

**Trạng thái:** đã khảo sát tài liệu, phân tích kích thước cache và đo truyền thử trên GPU tương tác; job đánh giá trên KV thật đã được gửi. Đây là nghiên cứu thăm dò, chưa chứng minh được một phương pháp mới hay lợi ích truyền mạng thực tế.

## 1. Bài toán trong code hiện tại

Planner → Critic → Refiner → Judger dùng chung model và cùng GPU; `past_key_values` được chuyển trực tiếp qua ba ranh giới agent. Cache bao gồm cả prompt và latent steps của các agent trước, không chỉ latent tokens. Vì hiện không có serialization hay kết nối mạng, thêm nén/giải nén tại đây trước mắt sẽ thêm overhead; lợi ích truyền thông phải được đo trên hệ thống phân tán hoặc được mô hình hóa rõ ràng.

Qwen3-4B trong cấu hình hiện có 36 layer, 8 KV head, head dimension 128. Với batch 1, K và V ở BF16 chiếm **144 KiB/vị trí**, chưa kể metadata và bộ nhớ tạm. Trên 256 câu của A, kích thước cache trung vị tại ba handoff lần lượt là **26,30 / 58,36 / 88,45 MiB**. Nếu giả định gửi toàn bộ cache mỗi lần, tổng trung vị là **173,11 MiB/câu**; không phải lưu lượng đã thực sự truyền trên mạng.

## 2. Phương pháp đã có và khoảng trống

| Hướng | Công trình gần | Liên hệ với bài toán |
|---|---|---|
| Lượng tử hóa bất đối xứng | [KIVI](https://proceedings.mlr.press/v235/liu24bz.html) | Phân tích khác biệt K/V và lượng tử theo các trục khác nhau. Không thể coi quantization đơn thuần là mới. |
| Nén cho truyền KV | [CacheGen](https://arxiv.org/abs/2310.07240) | Nén và streaming KV; cần tính cả thời gian mã hóa và truyền. |
| KV nén cho multi-agent | [Q-KVComm](https://arxiv.org/abs/2512.17914); [PolyKV](https://arxiv.org/abs/2604.24971) | Đã nghiên cứu precision theo layer hoặc nén bất đối xứng K/V và shared pool. |
| Chọn và bù KV trong LatentMAS | [When Less Latent Leads to Better Relay / OBF](https://arxiv.org/abs/2604.13349) | Đối chứng trực tiếp gần nhất: giữ các vị trí hữu ích và bù residual hạng thấp. |
| Chọn KV theo attention / reasoning step | [SnapKV](https://arxiv.org/abs/2404.14469); [StepKV](https://arxiv.org/abs/2609.22158) | Attention selection và step-aware compression đã có tiền lệ; cắt vị trí cần xử lý RoPE chính xác. |
| Nén kết hợp tái tính | [ReKV](https://arxiv.org/abs/2611.08770) | Tổ hợp truyền KV lượng tử và tái tính suffix, cân nhắc bandwidth. |

Các hướng dưới đây là **giả thuyết đề xuất**, không phải khẳng định mới toàn cục. Muốn xác nhận tính mới cần tiếp tục đối chiếu tài liệu và triển khai các baseline gần, đặc biệt OBF và Q-KVComm.

## 3. Hướng đề xuất

1. **Precision theo segment và receiver:** phân biệt prompt, latent positions và handoff; cấp nhiều bit cho segment có tác động lớn đến logits của agent nhận, với ngân sách byte cố định. Pilot so sánh INT8, INT4 và INT4 prompt + BF16 latent; mixed precision/giữ latent riêng chưa đủ để tuyên bố mới.
2. **Truyền incremental có quản lý phiên bản:** nếu receiver đã có prefix chính xác, chỉ gửi phần KV mới từ agent trước. Kết hợp precision theo segment × handoff và cơ chế đồng bộ phiên bản để tránh tái lượng tử hóa prefix nhiều lần. Cần tính cả chi phí ban đầu, phân phối prefix và đồng bộ; mỗi agent độc lập không mặc nhiên đã có prefix.
3. **Điều khiển theo chất lượng downstream:** trên tập calibration riêng, đo ảnh hưởng của từng segment/layer lên logits của agent nhận; chọn codec theo ngân sách sai số và băng thông, rồi đánh giá trên tập kiểm thử tách biệt. So với lượng tử đều cùng payload, sensitivity theo layer của Q-KVComm, và OBF. Phải tính chi phí calibration, điều khiển và tránh dùng nhãn test để chọn tham số.
4. **Cache + tái tính có chọn lọc:** so sánh gửi KV lượng tử với gửi token IDs/latent embeddings và dựng lại KV, xét bandwidth và chi phí tính. Ý tưởng tái tính có tiền lệ; chỉ có thể xét đóng góp mới khi cơ chế chọn theo handoff và đánh giá thực nghiệm vượt baseline liên quan.

## 4. Kết quả truyền thử ban đầu

Đo trên L40S, tensor ngẫu nhiên BF16 có hình dạng tương ứng Qwen3-4B, 629 vị trí, 36 layer, 8 KV head; 120 vị trí giả định là latent. Mỗi lần đo gồm encode + copy GPU→host→cùng GPU + decode, trung vị của 3 lần sau 1 warmup. Tổng bao gồm metadata và phép copy; **đây không phải KV thật, không phải truyền giữa hai GPU hay qua mạng**.

| Phương pháp | Payload / BF16 | Encode + copy + decode | Sai số tương đối L2 |
|---|---:|---:|---:|
| Gửi toàn bộ BF16 | 100,00% | 8,30 ms | 0 |
| INT8 nhóm 32 | 53,13% | 12,17 ms | 0,0056 |
| INT4 nhóm 32, đóng gói | 28,13% | 17,24 ms | 0,0970 |
| INT4 prompt, BF16 latent | 41,84% | 24,73 ms | 0,0873 |
| Chỉ phần mới, BF16 | 34,02% | 4,60 ms | 0 |
| Chỉ phần mới, INT4 | 9,57% | 17,12 ms | 0,0566 |

Trong phép đo này, giảm payload không bù được chi phí codec Python/PyTorch. Hai dòng phần mới giả định receiver **đã có đúng 415 vị trí prefix**; riêng chi phí chuẩn bị và copy prefix một lần được đo khoảng **48,42 ms**, chưa tính vào thời gian trong bảng. Đây không phải mô hình truyền đầy đủ cho bốn agent độc lập. [Dữ liệu, cấu hình và mã đã đóng băng](../results/kv_transfer_synthetic/).

Job **4902505** cũng hoàn thành phép đo với cùng tensor giả trên **hai GPU V100 cùng node**, sử dụng CUDA P2P, 3 lần đo sau warmup:

| Phương pháp | Payload / BF16 | Encode + P2P + decode |
|---|---:|---:|
| Gửi toàn bộ BF16 | 100,00% | 4,09 ms |
| INT8 | 53,13% | 21,76 ms |
| INT4 đóng gói | 28,13% | 41,75 ms |
| INT4 prompt, BF16 latent | 41,84% | 61,55 ms |
| Chỉ phần mới, BF16 | 34,02% | 5,70 ms |
| Chỉ phần mới, INT4 | 9,57% | 44,47 ms |

Với đường truyền nội node này, codec mẫu chưa có lợi về tổng latency dù giảm byte. Phương pháp chỉ gửi phần mới yêu cầu receiver đã giữ đúng prefix; chi phí chuẩn bị/copy prefix trong lần thử là **42,88 ms**, nằm ngoài các số trong bảng. Các con số là trung vị trên dữ liệu tổng hợp, chưa gồm inference hay giao thức mạng; không suy ra hiệu năng liên node hoặc kernel nén tối ưu. [Kết quả P2P và cấu hình](../results/kv_transfer_synthetic/results.json).

## 5. Thí nghiệm trên KV thật

Thử trước trên subset nhỏ ARC-Challenge, dùng cùng câu hỏi và checkpoint RNG; không tự mở rộng toàn benchmark. Bao gồm A gốc, INT8 nhóm, INT4 đóng gói thật, và mixed INT4 prompt/BF16 latent. Lưu lượng tính từ payload thực cộng scale, padding và metadata; không tính tensor giả lập đã giải nén BF16 là payload nén. Kiểm tra tính đúng shape, thứ tự và vị trí KV; đo sai số/cosine theo layer và segment, thời gian encode/decode đồng bộ GPU, accuracy và lỗi parser ghép cặp theo câu.

Đối chứng phải chạy cùng GPU và cùng môi trường với các codec. Nếu chỉ nén rồi giải nén về BF16 trước attention, đó là thử nghiệm chất lượng và kích thước payload, **không chứng minh giảm resident KV hay peak VRAM**. Các thí nghiệm trong process đơn GPU không đo được tốc độ mạng thực tế.

Để ước lượng khả năng có lợi về truyền, với cùng đơn vị thời gian và byte, bandwidth hòa vốn là `(byte_BF16 − byte_nén) / (thời gian_encode + thời gian_decode)`. Đây chỉ là mô hình tuần tự; phải xét thêm latency, protocol, phân phối prefix, overhead thực và khả năng overlap khi triển khai.

Job **4902506** đã được gửi cho 16 câu, 1 GPU V100, giới hạn 3 giờ; job **4902507** tự xuất báo cáo sau khi job GPU kết thúc, kể cả trường hợp chưa đủ dữ liệu. Thời gian chờ phụ thuộc tài nguyên Slurm. [Thư mục kết quả và log](../results/kv_compression_pilot_16/).

**Kiểm tra tạm thời trên câu đầu tiên:** tại handoff tới Judger, cache thật của INT8 có 527 vị trí prompt và 120 latent, kích thước BF16 90,98 MiB. Payload sau nén gồm tensor, scale, chỉ số và header là 48,34 MiB với INT8; 25,60 MiB với INT4; 37,73 MiB với INT4 prompt/BF16 latent. A, INT8, INT4 và mixed đều chọn đúng câu này; một câu không đủ để đánh giá accuracy. Sai số L2 tương đối trung vị qua 36 layer cho key ở segment latent lần lượt khoảng 0,0042, 0,0737 và 0,0; mỗi codec nhận một trajectory đã chịu tác động của các lần nén trước, nên đây không phải so sánh trên cùng tensor đầu vào tại handoff cuối.

Job **4902505** đã hoàn thành phép đo P2P tensor giả giữa hai GPU V100 cùng node. Đây không phải đo mạng liên node. [Cấu hình và kết quả](../results/kv_transfer_synthetic/).

Kết quả benchmark thực sẽ được bổ sung vào báo cáo do job tạo; mọi chỉ số phải ghi rõ số câu, GPU và phạm vi đo.
