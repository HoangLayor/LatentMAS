# Q-KVComm: kiểm tra khả năng tái lập

Nguồn: [Q-KVComm, arXiv v1](https://arxiv.org/html/2512.17914), bảng I và mục III–IV. Bài dùng TinyLlama-1.1B-Chat-v1.0, Qwen2.5-1.5B-Instruct, SQuAD, HotpotQA và NarrativeQA, với tỉ lệ chọn layer 0,7; bảng báo cáo SQuAD với độ nén 6,93×/5,68×/5,06× và coherence 0,925/0,935/0,943 tương ứng các target 4/6/8 bit.

**Trạng thái: chưa tái lập được bảng paper.** Tìm trên arXiv và GitHub chưa thấy code tác giả (không khẳng định code không tồn tại). Bài không cho đủ chi tiết: phiên bản/số lượng/chọn mẫu, seed, prompt, công thức coherence và relevance, α và tham số Gaussian để chọn layer, cách receiver xử lý 30% layer không được truyền, cơ chế cụ thể thay đổi cấp bit ở từng target, thiết bị, định dạng gói đầy đủ. Cần code/config tác giả để tái lập trực tiếp. Không gửi email yêu cầu khi chưa có yêu cầu riêng của người dùng.

## Kiểm tra thành phần độc lập

`pilot.py` là kiểm tra **lấy cảm hứng từ** phương pháp quantization, không phải implementation gốc Q-KVComm. Một Qwen2.5-1.5B-Instruct BF16, SQuAD v1.1 dev (paper chỉ nêu SQuAD), chọn câu đầu của 20 đoạn đầu: 4 để đo sai số 4-bit và phân bổ layer 30%/40%/30%, 16 để đánh giá. Đánh giá bằng greedy QA với prompt `Context: ...\nQuestion: ...\nAnswer:`, tối đa 32 token, tất cả layer được giữ lại. Chạy BF16, 4/6/8-bit đồng nhất, và 4/6/8-bit hỗn hợp. Tất cả số và câu trả lời được ghi đầy đủ trong `results/`, cấu hình có ID mẫu, revision model và sha256 dataset.

Quantization per-tensor không đối xứng theo công thức bài, giá trị 4/6/8-bit thực sự được đóng gói và giải nén, kèm 8 byte cho hai tham số float32 mỗi tensor. Không triển khai chọn layer, trích fact, heterogeneous calibration, truyền mạng hay metric coherence/relevance chưa định nghĩa; precision tại mỗi target không được bài mô tả đầy đủ. Không dùng các kết quả này như số tái lập của paper.

Tỉ lệ tính bằng toàn bộ KV BF16 trước nén / (packed bytes + scale/zero), chưa tính header, shape, question và facts: do đó là cận trên. Với toàn bộ phần tử BF16 còn giữ, đóng gói 4 bit có giới hạn 4× trước overhead; 6,93× trong paper có thể bao gồm chọn layer hay denominator khác, nhưng bài không đủ rõ để xác minh. Không so sánh trực tiếp hai tỉ lệ khi khác phạm vi.

Chạy `sbatch /home/hoangu/paper-reproduction/qkvcomm/run_pilot.sh` sau khi hoàn thành tải model đúng revision và dữ liệu. `results/records.jsonl` xuất tuần tự; `summary.json` và `DONE` chỉ có sau khi chạy đủ.

## Kết quả pilot đầu và kiểm tra prompt

Job `4917303` đã hoàn thành 16 câu (50 giây). BF16 gốc EM 0/16 và F1 0,143. Raw output cho thấy câu trả lời thường có đáp án rồi tiếp tục sinh diễn giải hoặc câu hỏi mới. Vì prompt thô không tận dụng cấu trúc chat của model Instruct, không dùng kết quả này để kết luận về chất lượng nén. Chỉ số EM/F1 không tương đương contextual relevance hoặc coherence trong paper.

Lần chạy riêng `pilot_chat.py` giữ cùng các mẫu và chế độ nhưng thêm chat template, hướng dẫn chỉ trả lời ngắn. Job `4921467` chờ Priority được chủ động hủy trước khi chạy; sau khi kiểm tra GPU trống, phép thử được chạy bằng `srun --jobid=4902488 --overlap`, hoàn thành exit 0. Kết quả nằm tại `results_chat/`, dữ liệu job đầu còn nguyên tại `results/`. Script gốc và script mới được lưu tại `submission/`, cùng hash `submission/SHA256SUMS.txt`. Model safetensors SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. Thời gian `codec_sec_cpu_gpu` bao gồm sao chép GPU–CPU–GPU và NumPy, không phải thời gian truyền mạng.

| Cấu hình thành phần | EM | F1 | Tỷ lệ KV BF16 / packed KV* |
|---|---:|---:|---:|
| BF16 | 14/16 | 0,927 | 1,00× |
| 4 bit đều | 7/16 | 0,438 | 4,00× |
| 6 bit đều | 13/16 | 0,859 | 2,67× |
| 8 bit đều | 13/16 | 0,864 | 2,00× |
| Mixed 4/6/8 | 13/16 | 0,854 | 2,67× |

*Tính cho toàn bộ layer, bao gồm payload và scale/zero; chưa tính metadata, fact, question hay transport. Dữ liệu là 16 câu đầu theo các đoạn, không ngẫu nhiên và có thể cùng chủ đề; 4 câu hiệu chỉnh tách riêng. Kết quả chỉ minh họa kiểm thử thành phần, không so sánh trực tiếp bảng paper. `ratio_denominator` trong manifest mang tên chưa chính xác: định nghĩa thực tế là **tử số** toàn bộ KV BF16, **mẫu số** packed KV và 8 byte tham số cho mỗi tensor.
