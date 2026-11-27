# Kết quả chi tiết — 128 mẫu ARC-Challenge

Đây là kết quả đã hoàn tất của job 4803113, độc lập với lượt 256 mẫu trên job 4868195. Các ID trong báo cáo và CSV bắt đầu từ 1; raw JSONL lưu sample_index bắt đầu từ 0.

## Cấu hình

Qwen3-4B; upstream commit 9a9e4d331eb11430bd9e64754c6b252b06d73031; checkpoint 1cfa9a7208912126459214e8b04321603b3df60c. 128 câu đầu ARC-Challenge test; không shuffle; sequential; HF; batch 1; seed 42; một run/method. Temperature 0.6, top-p 0.95, top-k 20 kế thừa checkpoint. Giới hạn 2048 output tokens cho Single và Judger, 2048/agent với TextMAS; LatentMAS có 3 × 40 latent steps và realignment. Tesla V100-SXM2-32GB, torch.bfloat16 theo code gốc, Torch 2.7.1+cu118, Transformers 4.55.4.

## Tổng hợp

| Chỉ số | Single | TextMAS | LatentMAS |
|---|---:|---:|---:|
| Đúng / sai | 113 / 15 | 118 / 10 | 116 / 12 |
| Accuracy | 88.28% | 92.19% | 90.62% |
| Wilson 95% interval (mô tả) | 81.56%–92.77% | 86.22%–95.70% | 84.33%–94.56% |
| Tổng output tokens, có EOS | 112719 | 255557 | 57409 |
| Output tokens trung bình/câu | 880.62 | 1996.54 | 448.51 |
| Output tokens median/câu | 718.5 | 1919.0 | 325.5 |
| Tổng thời gian xử lý mẫu (giây) | 5140.47 | 12342.95 | 3294.60 |
| Thời gian trung bình/câu (giây) | 40.16 | 96.43 | 25.74 |
| Thời gian median/câu (giây) | 32.83 | 92.92 | 20.30 |
| Thời gian cả process, gồm load model (giây) | 5157.45 | 12359.91 | 3328.27 |
| Peak CUDA allocated (GiB) | 7.99 | 12.61 | 10.60 |
| Câu có ít nhất một generate chạm 2048 tokens | 7 | 0 | 3 |
| Câu có prediction ngoài a/b/c/d | 5 | 0 | 3 |

Thời gian xử lý mẫu bao gồm process_batch gốc, logging/observer và đồng bộ CUDA; không gồm load model và khởi tạo realignment. Token không gồm prompt và latent slots. Peak CUDA allocated là số đo PyTorch, không phải toàn bộ VRAM nvidia-smi. TextMAS cộng token của cả bốn agent. Khoảng Wilson chỉ mô tả subset cố định, không phải bảo đảm độ chính xác trên toàn test set.

## So sánh ghép cặp

### LatentMAS so với Single
- Chênh accuracy: +2.34 điểm phần trăm.
- LatentMAS đúng, phương pháp kia sai: [6, 29, 70, 71, 87, 123].
- LatentMAS sai, phương pháp kia đúng: [11, 24, 57].
- Speedup theo thời gian xử lý mẫu: 1.56×; giảm output token 49.07%.
- Exact McNemar hai phía, mang tính mô tả trên subset: p=0.5078. Chênh lệch vài câu trên một seed chưa chứng minh ưu thế accuracy ổn định.

### LatentMAS so với TextMAS
- Chênh accuracy: -1.56 điểm phần trăm.
- LatentMAS đúng, phương pháp kia sai: [12, 70, 71].
- LatentMAS sai, phương pháp kia đúng: [24, 50, 57, 105, 113].
- Speedup theo thời gian xử lý mẫu: 3.75×; giảm output token 77.54%.
- Exact McNemar hai phía, mang tính mô tả trên subset: p=0.7266. Chênh lệch vài câu trên một seed chưa chứng minh ưu thế accuracy ổn định.

## Các trường hợp lỗi

Có 19 câu mà ít nhất một phương pháp sai. Cả ba cùng đúng 109 câu; cả ba cùng sai 6 câu (20, 27, 30, 55, 68, 73). Mọi đáp án bên dưới là kết quả parser upstream, không sửa thủ công.

| ID (từ 1) | Gold | Single | TextMAS | LatentMAS | LatentMAS chạm cap |
|---:|---|---|---|---|---|
| 6 | b | d (sai) | b (đúng) | b (đúng) | không |
| 11 | b | b (đúng) | c (sai) | c (sai) | không |
| 12 | a | a (đúng) | c (sai) | a (đúng) | không |
| 20 | c | d (sai) | d (sai) | d (sai) | không |
| 24 | c | c (đúng) | c (đúng) | null (sai) | có |
| 27 | b | d (sai) | d (sai) | d (sai) | không |
| 29 | c | 100 (sai) | c (đúng) | c (đúng) | không |
| 30 | b | null (sai) | a (sai) | a (sai) | không |
| 50 | a | d (sai) | a (đúng) | d (sai) | không |
| 55 | c | b (sai) | b (sai) | b (sai) | không |
| 57 | c | c (đúng) | c (đúng) | d (sai) | không |
| 68 | c | d (sai) | d (sai) | null (sai) | có |
| 70 | a | c (sai) | c (sai) | a (đúng) | không |
| 71 | a | 2 (sai) | d (sai) | a (đúng) | không |
| 73 | b | a (sai) | a (sai) | null (sai) | có |
| 87 | a | 1940 (sai) | a (đúng) | a (đúng) | không |
| 105 | c | b (sai) | c (đúng) | b (sai) | không |
| 113 | a | 3 (sai) | a (đúng) | b (sai) | không |
| 123 | d | a (sai) | d (đúng) | d (đúng) | không |

### Hiện tượng cần theo dõi ở LatentMAS

- ID 24, 68, 73 đều generate 2048 tokens, không có prediction hợp lệ. Raw output lặp cụm ký tự/từ: ID 24 có nhiều cụm chữ Ả Rập lặp, ID 68 lặp “Which”, ID 73 lặp “Hur”. Đây là degeneration trong output đã quan sát, không chỉ là vấn đề định dạng đáp án. Chưa xác định nguyên nhân từ dữ liệu này.
- Ba trường hợp này chiếm 3/128 = 2.34% mẫu và 3/12 = 25% lỗi của LatentMAS. Chúng vẫn được tính sai, không loại khỏi denominator.
- Single có 5 prediction ngoài a/b/c/d: ID 29, 30, 71, 87, 113; cả 5 chạm cap. Các giá trị parser lần lượt là “100”, null, “2”, “1940”, “3”: parser gốc fallback lấy số khi không có boxed answer. Single có tổng 7 câu chạm cap, thêm ID 50 và 73.
- TextMAS không có câu chạm cap hoặc prediction ngoài a/b/c/d; 10 câu sai đều có prediction là một nhãn hợp lệ.

## Đối chiếu paper và giới hạn kết luận

Paper v3 Table 1, ARC-C/Qwen3-4B/sequential: Single 89.2%, TextMAS 90.0%, LatentMAS 92.3%. Pilot này lần lượt lệch −0.92, +2.19, −1.68 điểm phần trăm. Subset khác phạm vi đánh giá paper, một seed, không tuning; paper tuning và trung bình ba runs trên 8 A100-80G. Không so trực tiếp thời gian tuyệt đối, không gọi đây là tái lập đầy đủ.

Audit đã xác nhận các tracked source files không đổi so với commit, 384 bản ghi có đúng thứ tự câu hỏi/gold theo manifest, parser/scoring tính lại khớp, các tổng token/thời gian và CLI summaries khớp. Audit không chứng minh tính đúng của mọi thao tác tensor/cache hay xác định nguyên nhân degeneration.

## Artifacts

- per_sample_comparison.csv: đủ 128 câu; gold, prediction, đúng/sai, token, thời gian và cap cho từng phương pháp.
- error_cases.json: đầy đủ câu hỏi, options và raw outputs/traces của cả ba phương pháp ở 19 câu có ít nhất một phương pháp sai.
- results/<method>/predictions.jsonl: raw outputs/traces của toàn bộ 128 câu mỗi phương pháp.
- summary.json, AUDIT.json, samples.json, environment.txt: metrics, audit, manifest và package versions.

Nguồn paper: https://arxiv.org/html/2511.20639v3
