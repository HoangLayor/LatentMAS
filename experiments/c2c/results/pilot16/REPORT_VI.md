# C2C: INT8/INT4 trước projector

Trạng thái: hoàn tất. 16 câu hợp lệ đầu tiên, MMLU-Redux 2.0 / nutrition; một seed, batch 1.

## Cấu hình và can thiệp

Giữ receiver Qwen3-0.6B, sharer Qwen2.5-0.5B-Instruct và 28 projector đã huấn luyện chính thức. BF16, greedy, tối đa 64 token, thinking tắt, include_response=False. Prompt, parser, correction nhãn và cách dùng input IDs theo upstream. Revision model, checkpoint, dataset và SHA256 ghi trong manifest.json.

Lượng tử toàn bộ 24 layer cache của sharer một lần sau prefill, giải nén về BF16 trước khi projector sử dụng. INT8 hoặc INT4 thực sự đóng gói, group 32, scale BF16. Không sửa source upstream; baseline có hook quan sát khớp token với chạy native trên câu kiểm tra. OBF và codec theo latent tạm hoãn theo phạm vi đã thống nhất.

## Chất lượng và chi phí

| Setting | Đúng | Accuracy | Đổi đáp án | Tăng / giảm | Payload / BF16 | Codec ms | Replay / BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 8/16 | 50.00% | 0 | 0 / 0 | 100.00% | 0.00 | 1.000× |
| int8 | 8/16 | 50.00% | 0 | 0 / 0 | 53.47% | 5.69 | 1.020× |
| int4 | 8/16 | 50.00% | 0 | 0 / 0 | 28.47% | 10.11 | 1.035× |

Payload INT gồm tensor đóng gói, scale và header thực; mẫu số BF16 là byte tensor KV. Đo round-trip trên cùng L40S, chưa có truyền mạng. Cache resident vẫn BF16. Codec ms là encode + decode mỗi handoff.

Replay dùng đúng chuỗi token của BF16 cho cả ba mode, 3 lần/câu, luân phiên thứ tự mode. Đồng bộ GPU trước/sau đo; không tính load model, tokenization hoặc profile vào replay. Chỉ số >1 nghĩa là chậm hơn BF16.

Bootstrap ghép cặp 95% theo câu (sau trung bình các lần lặp):
- int8: replay 1.020× [1.015, 1.025]; McNemar accuracy p=1.0000.
- int4: replay 1.035× [1.029, 1.044]; McNemar accuracy p=1.0000.

## Sai số qua projector

Chẩn đoán trên câu đầu, cùng input target cho đối chứng BF16 và cache lượng tử; không dùng phép đo này trong replay. Median relative L2 trên 28 projector:

| Mode | Tensor | Trước projector | Sau projector |
|---|---|---:|---:|
| int8 | key | 0.00773 | 0.00099 |
| int8 | value | 0.00643 | 0.00132 |
| int4 | key | 0.13221 | 0.00826 |
| int4 | value | 0.11372 | 0.00378 |

## Các sample đổi đáp án

Không có câu đổi đáp án dự đoán trong 16 câu.

## Đánh giá

INT8/INT4 tích hợp được tại ranh giới sharer → projector và giảm byte payload. Chỉ xem là có lợi về tốc độ khi tổng encode + truyền + decode thấp hơn truyền BF16; replay ở đây đo riêng chi phí trong cùng GPU. Cần đo mạng thật và tối ưu kernel trước khi kết luận tăng tốc giao tiếp.

Pilot nhỏ ở một môn, lấy theo thứ tự, không đại diện toàn MMLU và không xác nhận accuracy trong paper. Không kết luận tương đương chất lượng từ cùng accuracy hoặc p-value lớn. Kết quả lượng tử này là kiểm tra INT8/INT4 dùng chung, không phải tái lập đầy đủ Q-KVComm hoặc PolyKV trên C2C. Chi tiết đáp án và token ở records.json; phép đo thô ở replay.json; source/projection error ở projector_profile.json.

## Diễn giải thêm

Lỗi output fused có mẫu số bao gồm target chưa nén; không suy ra projector tự loại bỏ toàn bộ nhiễu. Nên đo lỗi trên phần cập nhật `fused − target` trong nghiên cứu tiếp theo.

Từ payload trung bình BF16 1,720 MB và overhead codec hiện tại, mô hình lý tưởng `T = codec + bytes / bandwidth` chỉ cho lợi thế khi băng thông thấp hơn khoảng 141 MB/s (INT8) hoặc 122 MB/s (INT4). Đây là ngưỡng suy tính với overhead đo ở pilot, không phải kết quả mạng thực; bỏ qua RTT, framing và overlap.
