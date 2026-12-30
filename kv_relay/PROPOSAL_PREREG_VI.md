# Kiểm chứng proposed method (role/question-adaptive prune latent KV) — tiền đăng ký

Viết ngày 22/12/2026, **trước khi** chạy các script `prop_*.py`. Ngưỡng lấy từ kế hoạch `KV_ATTENTION_EXPERIMENTS_VI.md` và đã được người dùng chấp nhận ("dùng ngưỡng đề xuất"). Không chỉnh ngưỡng sau khi thấy số liệu; nếu phải đổi, ghi rõ ở báo cáo là *thay đổi sau khi thấy dữ liệu*.

## 1. Thiết lập chung

| Mục | Giá trị |
|---|---|
| Model | Qwen3-4B, nf4 (bnb 4-bit, compute bf16), attention eager, **không thinking**, greedy |
| Benchmark | **GSM8K test** (câu 0..n−1, cùng thứ tự với giai đoạn 2); asym public: SQuAD, HotpotQA (`data/*_n512.jsonl`, n đầu tiên); synthetic `eq_linear_n512` cho probe |
| Pipeline | LatentMAS tuần tự Planner → Critic → Refiner → Judger, prompt của repo, m = 40 bước latent mỗi agent |
| Cách cắt | che attention các ô cache, **giữ nguyên RoPE**, prefix hệ thống (24 token đầu) luôn giữ |
| KL | KL(p_đủ ‖ p_cắt) theo nat/token, teacher-forcing 40 token đầu của câu trả lời sinh bằng cache đủ |
| Thống kê | bootstrap 10 000 lần theo câu hỏi cho khoảng tin cậy 95%; McNemar chính xác cho đúng/sai theo cặp; hoán vị đổi dấu cho hiệu KL theo cặp; Holm cho họ kiểm định xác nhận. Chỉ có numpy, tự cài đặt trong `prop_common.py` |
| Cỡ mẫu | do giới hạn máy (GTX 1650): G1 n=48, G2 n=24–36, G3 n=36–40, E5 n=300, H5 n=80/bộ. **Đủ để quan sát và ước lượng, không đủ để phát hiện hiệu ứng nhỏ**; mọi kết luận "không khác" phải đọc kèm khoảng tin cậy |

## 2. Giả thuyết, phép đo, ngưỡng

**Ký hiệu.** Z_S = m latent của sender S; P_S = token prompt của S (không tính prefix); "affected" = câu có KL > 0,1 nat.

| | Giả thuyết | Phép đo (script) | **Được ủng hộ khi** | **Bác bỏ khi** |
|---|---|---|---|---|
| **H0** receiver dùng latent | Bỏ Z_S gây thay đổi lớn hơn bỏ 40 token ngẫu nhiên của P_S | E1, `prop_gsm_mech.py`: mỗi cạnh P→C, P→R, C→R, P→J, C→J, R→J, bỏ {Z_S, P_S, cả hai, 40 token ngẫu nhiên của P_S} | tỉ số KL(bỏ Z_S)/KL(bỏ ngẫu nhiên) ≥ **3**, cận dưới CI 95% của tỉ số > 1, **và** ≥ **10%** câu affected | tỉ số < 3 hoặc < 10% câu affected |
| **H1** thưa | Ít vị trí latent mang gần hết hiệu ứng, chọn được | E3: Δ_j leave-one-out của Judger trên Z_P, Z_C, Z_R; đường cong giữ top-k (k=1,4,10,20) theo top-Δ, top-attention, last-k, first-k, stride, random | (a) trung vị trên câu affected của tỉ lệ ΣΔ nằm ở 10 vị trí đầu (25%) ≥ **70%**; (b) giữ top-Δ k=10 cho KL trung vị ≤ **0,05** và KL trung bình thấp hơn random-k (p Holm < 0,05) | Δ phẳng (a sai) hoặc top-Δ ≈ random |
| **H2** theo role | Vị trí cần phụ thuộc prompt/role của receiver | E4 (i), `prop_gsm_h2.py`: cùng cache [P_P, Z_P], năm receiver: critic, refiner, judger, neutral, critic_para. ρ_role = Spearman(Δ critic, Δ {refiner, judger, neutral}) trung bình; ρ_noise = Spearman(Δ critic, Δ critic_para) | ρ_role < ρ_noise, hiệu theo cặp có CI 95% loại 0, trên câu mà Z_P có tác dụng (ΣΔ ≥ 0,1) | ρ_role ≈ ρ_noise |
| **H3** theo câu hỏi | Vị trí cần phụ thuộc câu hỏi | E4 (ii)+(iii): R²_prior (prior = trung bình Δ của các câu khác, leave-one-out); KL khi giữ top-10 theo mask của câu trước / prior / role khác / last-k / random / oracle | R²_prior < **0,5** **và** mask câu trước có KL cao hơn oracle (p < 0,05) | R²_prior ≥ 0,5 hoặc mask cố định ≈ oracle |
| **H4** latent muộn lặp lại | Bước latent muộn không thêm thông tin | E5, `prop_e5_probe.py`: probe ridge đọc a, b, x, tên hàm, đáp án từ K/V tại bước j; Δ_j theo j; độ giống K/V giữa các bước | độ chính xác probe **không** tăng theo j (CI độ dốc chứa ≤ 0) và khối lượng Δ ở 1/3 cuối ≤ 1/3 đầu | probe/Δ tăng rõ theo j |
| **M** method | Prune thích ứng theo role/câu giữ accuracy ở ≤25% KV | E2E, `prop_gsm_e2e.py`: Judger trả lời GSM8K, 25% latent mỗi vùng (k=10) với: last, first, random, attn_own, attn_hop (mỗi hop dùng attention của chính receiver), attn_prev (câu trước), prior (LOO), bottom_attn, delta_top; thêm k=4, 20 cho last/random/attn_own; mốc: full, m0, solo, cutZ | một luật thích ứng (attn_own, attn_hop hoặc delta_top) ở k=10 có accuracy > mọi luật cố định (last, first, prior, random) **ít nhất 2 điểm** và McNemar p < 0,05 (Holm), **và** ≥ m0 − 1 câu | không luật thích ứng nào hơn luật cố định; hoặc không luật nào ≥ m0 |
| **H5a** | Chỉ top-p% token database của KV là đủ | `prop_h5_asym.py`: giữ p% token database (p=10,25,50,75) xếp theo attention của câu hỏi, lexical, random, head, oracle | giữ 25% theo attention đạt ≥ **95%** EM của Kdb0 và hơn random-25% (McNemar p < 0,05) | EM(25%) < 95% Kdb0 |
| **H5c** | Đáp án đi theo database trong KV, không theo prior | X0: Agent 1 đọc (câu hỏi, database của mẫu khác); đo tỉ lệ đáp án = gold, tỉ lệ đáp án nằm trong database khác, tỉ lệ "unknown" | tỉ lệ nằm trong database khác > tỉ lệ = gold (CI 95%) | ngược lại |

**Mô tả điều kiện.** Mọi mask của E2E chỉ áp ở **Judger** (cache được dựng với thông tin đầy đủ, như P1 giai đoạn 2); Z_P, Z_C, Z_R mỗi vùng giữ k vị trí, prompt-KV giữ nguyên toàn bộ.

## 3. Quy tắc quyết định (từ kế hoạch, không đổi)

1. H0 hoặc H1 sai → dừng hướng prune theo vị trí ở model này, ghi kết quả âm.
2. H1 đúng, H2 và H3 sai → một mask cố định là đủ.
3. H1 đúng và (H2 hoặc H3) đúng → prune thích ứng đáng làm; **kết luận cuối vẫn dựa vào M** (accuracy), vì KL dự báo kém thiệt hại về đáp án (giai đoạn 2, mục 11.4.2).

## 4. Họ kiểm định xác nhận (Holm)

H0: 3 cạnh vào Judger · H1(b) · H2 · H3 (2 phép) · M (so luật thích ứng tốt nhất với luật cố định tốt nhất, chọn *trước* theo tên: attn_own vs prior) · H5a · H5c. Mọi phép khác là **thăm dò**, được ghi nhãn như vậy.

## 5. Hạn chế đã biết trước khi chạy

- Mask E2E chỉ ở Judger, chưa dựng lại pipeline với mask ở từng hop; "role-adaptive" ở E2E do đó là chọn vị trí theo receiver kế tiếp (critic cho Z_P, refiner cho Z_C, judger cho Z_R), không phải nén từng cạnh bằng thực nghiệm đầy đủ.
- Δ_j là KL trên 40 token đầu; giai đoạn 2 cho thấy KL dự báo kém hỏng đáp án.
- Một model (4B nf4), một seed (greedy), non-thinking; kết quả không tự suy ra cho 8B hay chế độ thinking.
- Swap nội dung S_j chỉ thay **V** (K đã quay RoPE theo vị trí, thay K sẽ lẫn hiệu ứng vị trí).
- H5b (tập token cần giữ theo role ở bài bất đối xứng) không kiểm được vì pipeline bất đối xứng hiện chỉ có 2 agent.
