# P0, headroom check: thiết kế khoá trước khi chạy

Ngày 29/12/2026, viết trước khi thấy bất kỳ output nào của P0. Script: [p0_headroom.py](p0_headroom.py). Thay cho phần P0 trong [PRIVATE_CONTEXT_PLAN_VI.md](PRIVATE_CONTEXT_PLAN_VI.md).

**Câu hỏi.** Explicit text còn thua full document bao nhiêu điểm EM? Khoảng này (headroom) là phần tối đa mà KV relay có thể giành thêm, nếu full document là trần.

**Dữ liệu.** HotpotQA `data/hotpot_n512.jsonl`, index 331–380 (50 câu, 2 gold + 2 distractor paragraphs). Không có câu nào trong log của các thí nghiệm trước.

**Dữ liệu 2** (thêm theo yêu cầu của user, trước khi chạy câu chính thức nào của cả hai bộ). MuSiQue-Ans dev, `data/musique_n512.jsonl`, index 0–49 (50 câu, 2–4 hop, toàn bộ gold + 2 distractor paragraphs, tối đa 800 từ), tạo bằng [prep_musique.py](prep_musique.py). Đáp án đúng gồm cả alias.

**Model.** Qwen3-4B nf4, greedy, không thinking. Chỉ text, không relay KV.

| Condition | Receiver B đọc gì |
|---|---|
| `none` | chỉ question (sàn) |
| `doc` | full document + question (trần) |
| `blind_short`, `blind_long` | explicit text, sender A **không biết** question |
| `aware_short`, `aware_long` | explicit text, sender A **biết** question |

`short`: yêu cầu tối đa 40 từ, cap 64 tokens. `long`: yêu cầu tối đa 350 từ, cap 512 tokens. Explicit text = instruction buộc A nêu tên đầy đủ, không dùng đại từ, câu tự đủ nghĩa. Message chạm cap bị cắt và được đánh dấu `truncated`.

**Chỉ số chính.** headroom = EM(`doc`) − EM(explicit text), cho từng loại trong 4 loại message, kèm 95% paired bootstrap CI.

**Gate, xét riêng từng dataset.** Headroom ≥ 10 điểm ở ít nhất một loại message thì còn chỗ cho KV. Dưới 10 điểm ở cả bốn loại thì dừng với dataset đó. Loại có headroom lớn nhất chỉ là ứng viên cho P1.

**Giới hạn biết trước.** n = 50 nên CI rộng khoảng ±10–15 điểm. Lấy max của 4 loại làm headroom bị lạc quan. P0 chỉ đo *chỗ trống*, không cho biết KV có lấp được hay không.

**Báo kèm, không chấm.** F1, message có chứa sẵn đáp án hay không, độ dài message, số câu `none` đúng.

**Smoke test.** Một câu HotpotQA ngoài mẫu (index 510) đã được chạy để kiểm code. Instruction không đổi sau đó. Sinh message theo batch 4 đã được thử và bỏ (chậm hơn, và đổi token của message dài). Mọi lượt chạy là batch 1.
