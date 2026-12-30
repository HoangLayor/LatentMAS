# Diễn giải latent (khám phá, không thuộc họ xác nhận) — Qwen3-4B nf4, GSM8K, m = 40, n = 48 câu

Tự sinh bởi `prop_explain_figs.py` từ `runs/prop/explain/records.jsonl`. Ngưỡng, giả thuyết xác nhận: `PROPOSAL_PREREG_VI.md` (không đổi).

*Câu bị ảnh hưởng* = KL(bỏ Z_P) của Judger > 0,1: 19/48.

## Logit lens (fig1, fig3)

Mỗi bước latent: hidden state cuối → LM head → phân phối token. Bảng: theo ba đoạn của 40 bước (1–13 / 14–27 / 28–40), trung bình trên mọi câu. *Top-1* chia theo loại token.

| agent | đoạn | entropy | top-5 có từ trong đề | top-1 là chữ số | top-1: từ tiếng Anh | chữ Hán/CJK | ký hiệu/gạch dưới/mảnh từ | khoảng trắng/xuống dòng |
|---|---|---|---|---|---|---|---|---|
| Planner | đầu | 1.32 | 17% | 0.0% | 10% | 25% | 48% | 17% |
| Planner | giữa | 2.30 | 11% | 0.0% | 12% | 32% | 15% | 41% |
| Planner | cuối | 2.86 | 15% | 0.0% | 20% | 29% | 24% | 27% |
| Critic | đầu | 2.20 | 13% | 0.0% | 27% | 21% | 38% | 14% |
| Critic | giữa | 2.50 | 14% | 0.0% | 21% | 30% | 33% | 15% |
| Critic | cuối | 2.59 | 14% | 0.0% | 17% | 29% | 37% | 17% |
| Refiner | đầu | 2.19 | 18% | 0.0% | 25% | 25% | 31% | 20% |
| Refiner | giữa | 2.41 | 14% | 0.0% | 16% | 33% | 29% | 22% |
| Refiner | cuối | 2.40 | 19% | 0.3% | 14% | 36% | 30% | 19% |

Cosine trung bình giữa vector latent đã realign và token embedding gần nhất: Planner 0.15, Critic 0.13, Refiner 0.14 (vector latent nằm xa mọi token cụ thể: không phải một token ‘mềm’).

- Planner: token top-1 hay gặp nhất: `↵↵` 20%, `的` 17%, `:↵↵` 12%, `·` 8%, `·�` 5%, `_` 4%, `是` 3%, `-` 2%
- Critic: token top-1 hay gặp nhất: `_` 20%, `·` 12%, `的` 8%, `·�` 8%, `Ｂ` 6%, `是` 5%, `:` 3%, `Original` 2%
- Refiner: token top-1 hay gặp nhất: `·` 19%, `_` 15%, `的` 10%, `·�` 10%, `是` 8%, `Ｂ` 7%, `·The` 3%, `Original` 2%

## Hình học (fig2)

PCA 2 chiều trên vector đơn vị của 5760 bước: PC1 23%, PC2 12% phương sai (phần lớn thông tin nằm ngoài 2 chiều này; hình chỉ để hình dung). Cosine giữa hai bước kề nhau (đoạn đầu / giữa / cuối): Planner +0.59 / +0.51 / +0.44; Critic +0.41 / +0.44 / +0.42; Refiner +0.27 / +0.28 / +0.30. Cosine trung bình giữa bước của Planner và bước của Critic/Refiner: +0.17.

## Judger đọc ở đâu (fig4)

Trên 19 câu bị ảnh hưởng: ΣΔ nằm ở đoạn đầu / giữa / cuối của Z_P = 29% / 22% / 49%; top-1 vị trí chiếm trung vị 74% ΣΔ, top-4 chiếm 95%, top-10 chiếm 97%.

## Điểm ảnh hưởng dạng đóng (fig5)

Với một head và một query, o = Σ a_k v_k; bỏ vị trí j và chuẩn hoá lại cho o₋ⱼ − o = a_j/(1−a_j)·(o − v_j), nên **effect_j = a_j/(1−a_j)·‖v_j − o‖**, lấy trung bình trên head và 40 vị trí query dự đoán token trả lời, cộng trên 36 lớp. Một lượt forward, không leave-one-out. So với Δ_j thật (G1). Xấp xỉ theo từng lớp: bỏ qua việc sai lệch lan sang lớp sau.

| thước đo (trên câu bị ảnh hưởng, n = 19) | điểm ảnh hưởng | attention (cùng query) | attention (G1, mọi query) |
|---|---|---|---|
| Spearman với Δ thật, trung vị [CI 95%] | +0.15 [+0.02, +0.35] | +0.30 [+0.13, +0.42] | +0.28 [+0.17, +0.40] |
| precision@10 (trùng top-10 của Δ), trung vị [CI] | 0.40 [0.30, 0.50] | 0.50 [0.40, 0.50] | 0.40 [0.40, 0.60] |

KL trung bình khi chỉ giữ top-k vị trí của Z_P (các vị trí còn lại bị che), trên câu bị ảnh hưởng. `top_delta` = oracle (cần 120 lượt leave-one-out), `top_attn` = attention G1 (mọi query).

| luật | k=1 | k=4 | k=10 | k=20 |
|---|---|---|---|---|
| điểm ảnh hưởng | 3.511 | 2.529 | 0.964 | 0.345 |
| attention (cùng query) | 1.673 | 0.381 | 0.241 | 0.046 |
| top_attn (G1) | 1.673 | 0.384 | 0.272 | 0.045 |
| top_delta (oracle) | 1.447 | 0.160 | 0.042 | 0.013 |
| last_k | 3.243 | 2.695 | 1.753 | 1.008 |
| random | 3.860 | 3.107 | 2.580 | 1.812 |

- k=4: KL(điểm ảnh hưởng) − KL(attention cùng query), trung bình +2.148, trung vị +0.9181, p hoán vị đổi dấu = 0.000 (chưa hiệu chỉnh, khám phá).
- k=10: KL(điểm ảnh hưởng) − KL(attention cùng query), trung bình +0.723, trung vị +0.0284, p hoán vị đổi dấu = 0.006 (chưa hiệu chỉnh, khám phá).

## Phổ singular value của Z_P (fig6)

Ma trận 40 × 1024 (K hoặc V gộp các KV-head), trừ trung bình. *Hạng hiệu dụng* = exp(entropy của σ²/Σσ²). So bước latent với 40 token liên tiếp của đề bài (cùng kích thước).

| lớp | K/V | hạng hiệu dụng — latent | — token đề bài | hiệu [CI 95%] (latent − đề) |
|---|---|---|---|---|
| 9 | K | 11.0 | 23.3 | -12.3 [-13.1, -11.6] |
| 9 | V | 9.4 | 27.0 | -17.6 [-18.4, -16.9] |
| 18 | K | 11.3 | 17.7 | -6.4 [-7.1, -5.8] |
| 18 | V | 8.3 | 23.9 | -15.7 [-16.4, -15.0] |
| 27 | K | 12.3 | 21.9 | -9.6 [-10.3, -8.9] |
| 27 | V | 10.8 | 28.5 | -17.7 [-18.5, -16.9] |
| 35 | K | 15.0 | 21.6 | -6.6 [-7.3, -5.9] |
| 35 | V | 10.1 | 23.5 | -13.4 [-14.2, -12.6] |

Kiểm tra nhất quán: câu trả lời Judger tham chiếu trùng G1 ở 100% các câu (Δ_j của G1 là chuẩn đối chiếu).

## Nén hạng thấp Z_P (fig7)

Thay ma trận K và V của Z_P (40 × 1024, mỗi lớp) bằng xấp xỉ hạng r tốt nhất (SVD cắt cụt, tối ưu theo chuẩn Frobenius). Bộ nhớ mỗi ma trận: r·(40+1024) số ≈ 1,04·r token. KL của Judger trên 40 token trả lời so với cache đầy đủ; Z_C, Z_R giữ nguyên. Giữ-k-token (G1) so ở cùng bộ nhớ (hạng r ≈ k token).

n = 48 câu, 19 bị ảnh hưởng. KL trung bình (trung vị) trên câu bị ảnh hưởng; tỉ lệ câu có KL ≤ 0,05:

| cách | bộ nhớ (token) | KL TB | KL trung vị | tỉ lệ KL ≤ 0,05 |
|---|---|---|---|---|
| hạng 1 (K và V) | 1.0 | 4.003 | 2.311 | 0% |
| hạng 2 (K và V) | 2.1 | 2.444 | 1.741 | 5% |
| hạng 4 (K và V) | 4.2 | 1.892 | 1.126 | 5% |
| hạng 8 (K và V) | 8.3 | 1.484 | 1.117 | 16% |
| hạng 12 (K và V) | 12.5 | 1.259 | 0.961 | 21% |
| hạng 16 (K và V) | 16.6 | 0.852 | 0.404 | 21% |
| hạng 24 (K và V) | 25.0 | 0.243 | 0.013 | 63% |
| hạng 32 (K và V) | 33.3 | 0.011 | 0.003 | 95% |
| chỉ V hạng 8 (ma trận kia giữ nguyên) | 24.2 | 0.165 | 0.025 | 63% |
| chỉ K hạng 8 (ma trận kia giữ nguyên) | 24.2 | 1.491 | 1.145 | 16% |
| attention giữ top-k, k=4 | 4 | 0.384 | 0.123 | 32% |
| attention giữ top-k, k=10 | 10 | 0.272 | 0.022 | 53% |
| attention giữ top-k, k=20 | 20 | 0.045 | 0.021 | 79% |
| oracle top-Δ, k=4 | 4 | 0.160 | 0.032 | 53% |
| oracle top-Δ, k=10 | 10 | 0.042 | 0.011 | 74% |
| oracle top-Δ, k=20 | 20 | 0.013 | 0.006 | 95% |
| last_k, k=4 | 4 | 2.695 | 1.364 | 5% |
| last_k, k=10 | 10 | 1.753 | 0.980 | 11% |
| last_k, k=20 | 20 | 1.008 | 0.982 | 32% |
| random, k=4 | 4 | 3.107 | 2.211 | 0% |
| random, k=10 | 10 | 2.580 | 2.117 | 0% |
| random, k=20 | 20 | 1.812 | 0.870 | 11% |

- hạng 8 (8.3 token) − attention giữ top-10 (10 token): trung bình +1.212, trung vị +0.8763, p hoán vị đổi dấu = 0.001 (chưa hiệu chỉnh, khám phá).
- hạng 12 (12.5 token) − attention giữ top-10 (10 token): trung bình +0.987, trung vị +0.8070, p hoán vị đổi dấu = 0.001 (chưa hiệu chỉnh, khám phá).
- hạng 16 (16.6 token) − attention giữ top-20 (20 token): trung bình +0.806, trung vị +0.3171, p hoán vị đổi dấu = 0.000 (chưa hiệu chỉnh, khám phá).
