# Kế hoạch thực nghiệm C2C và quan sát message passing

Mục tiêu: với một prompt, có thể lần theo chính xác agent/model nào chạy, đoạn token nào được cache, lớp nào nhận thông tin từ đâu, tensor có shape/dtype gì, cache đổi ra sao và điều đó ảnh hưởng chất lượng/chi phí thế nào.

Các bước chuẩn bị đã hoàn thành: clone repo; ghim commit/revisions; tải paper công khai v2; tải 32 JSON cấu hình đã ghim revision; xác minh mapping; sinh báo cáo shape/parameter tĩnh. Chưa cài môi trường C2C, chưa tải weights, chưa chạy model hoặc thêm runtime instrumentation.

## 1. Kết quả bàn giao dự kiến

```text
C2C_research/
  manifest.json                         # Đã có: nguồn/revision/paper hash
  configs/                              # Đã có: JSON model/fuser/mapping
  audit_configs.py                       # Đã có: kiểm kê tĩnh, không cần torch
  derived/
    static_audit.json                    # Đã có: shape, parameter count suy ra
    parameter_shapes.csv                # Đã có: từng parameter và buffer fuser
    expected_trace.jsonl                # Đã có: log dự kiến, không phải runtime
  docs/ANALYSIS_VI.md                    # Đã có
  docs/PLAN_VI.md                        # Đã có
  experiments/                          # Sẽ tạo ở pha thực nghiệm
    trace_one_prompt.py
    trace_logger.py
    run_ablation.py
    benchmark_latency.py
    trace.schema.json
  runs/<run_id>/                        # Sẽ tạo khi có runtime
    manifest.json
    config.resolved.json
    model_inventory.json
    token_alignment.json
    layer_mapping.json
    events.jsonl
    tensor_stats.jsonl
    layer_summary.csv
    predictions.jsonl
    metrics.json
    trace.chrome.json
```

Không gộp `derived/expected_trace.jsonl` với runtime logs. Mọi event có `measurement_kind`: `static_expected`, `static_derived` hoặc `runtime_measured`.

## 2. Pha 0 — Cố định nguồn và môi trường

Ước lượng: 0.5 ngày công, cộng thời gian cấp GPU/tải weights.

1. Khi truy cập được file Windows, tính SHA256 và đối chiếu metadata/text với v2 đã tải; ghi khác biệt phiên bản nếu có. Công việc này không chặn phân tích code hiện tại.
2. Giữ baseline tại commit đã ghim; tạo worktree/branch riêng cho instrumentation để diff có thể review. Không sửa trực tiếp baseline để rồi đo lẫn.
3. Tạo môi trường Python 3.10 riêng. Dùng `torch==2.6.0` và `transformers==4.52.4` theo `pyproject.toml`; cài extras training/evaluation cho script tương ứng, kiểm tra `yaml`, `tqdm`, `numpy`, `datasets`, `accelerate`, `huggingface_hub`. Ghi `pip freeze`, phiên bản driver/CUDA và git diff.
4. Kiểm tra GPU thực sự được cấp, khả năng BF16, dung lượng VRAM trống. Với cặp nhỏ, bắt đầu trên một GPU 16 GB hoặc lớn hơn cho prompt ngắn; đây là cấu hình thử nghiệm đề xuất, không phải cam kết peak VRAM. Paper-scale training được lên lịch riêng sau đo thử.
5. Tải hai model và đúng subtree fuser theo revision trong manifest. API loader hiện chưa expose mọi revision: resolve snapshot thành đường dẫn local rồi truyền path vào loader. Không dùng một lượt `main` mới cho từng lần chạy.
6. Kiểm tra đủ 28 file projector JSON/PT, mapping indices hợp lệ. Log class và mọi missing/unexpected checkpoint key; baseline đầu yêu cầu tất cả state keys mong đợi được load.
7. Chạy `audit_configs.py`, đối chiếu inventory `named_parameters()`/buffers thực tế với `parameter_shapes.csv`; gate temperature là buffer, không cộng vào trainable parameters.

Điều kiện qua pha: environment import được, cache type đúng với Transformers đã ghim, model/fuser load đầy đủ, CPU/GPU dtype/device rõ ràng, inventory khớp kiểm kê tĩnh hoặc có giải thích chênh lệch.

## 3. Pha 1 — Một prompt, một sharer, trace đầy đủ

Ước lượng: 1–1.5 ngày công. Cấu hình đầu: receiver Qwen3-0.6B, sharer Qwen2.5-0.5B-Instruct, checkpoint đã học, `B=1`, `include_response=False`, `do_sample=False`, `enable_thinking=False`, sinh tối đa 8 token.

Dùng prompt ngắn có expected answer đơn giản; thêm một câu hỏi nhiều lựa chọn để thấy đường extraction. Lưu **prompt sau template**, IDs và token strings, cùng shape thực tế. Không cố ép prompt văn bản phải dài đúng 128 token; P=128 trong báo cáo tĩnh chỉ là ví dụ tính toán.

Các điểm cắm log:

| Điểm | Vị trí mã hiện tại | Dữ liệu cần log |
|---|---|---|
| Khởi tạo | loader ở `rosetta/utils/evaluate.py:326` | config đã resolve, model index/role, checkpoint paths, dtype/device, load-state keys |
| Bắt đầu generate | `wrapper.py:588` | seed, generation config, IDs/masks, P, history, cache reset |
| Vào forward/section | `wrapper.py:350`, `:408` | section index, `[start,end)`, lengths, mask, branch, past length |
| Receiver prefix | `wrapper.py:444` | input/output shapes; K/V từng lớp; timings |
| Sharer prefix | `wrapper.py:465` | source index, input IDs riêng, no_grad/training flags, cache từng lớp |
| Mapping/slice | `wrapper.py:531` | source/target layer, projector index, source/target slice bounds |
| Flatten/concat | `projector.py:947` | original/transposed/flattened shapes, stride, dtype, concat axis |
| Common/projected/scalar path | `projector.py:972` trở đi | shape ở mỗi Linear/FFN, gate logit, gate decision, temperature, scalar statistics |
| Residual/cache write | `wrapper.py:554`–`:581` | before/after stats, delta norms, destination dtype, cache length |
| Token cuối prompt | `wrapper.py:421` | logits shape, top-k IDs/values, cache length P |
| Sampling/decode | `wrapper.py:705`–`:792` | token selected/consumed riêng, EOS, next forward input, cache growth |

Module hooks trên `.forward()` trực tiếp có thể không chạy. Ưu tiên event calls có cờ bật/tắt ở call sites; dùng hooks cho các submodule gọi qua `__call__`, ví dụ `key_in`, FFN, `key_scalar_head`. Nếu wrap bound methods, dùng context manager và restore trong `finally`.

Tách attention Q/K/V pre-RoPE và post-RoPE cho một số lớp đại diện: 0,4,14,27 của receiver. Full layer K/V metadata vẫn log đủ 28 lớp. Muốn xem attention weights thì chạy một lượt `eager` riêng ở prompt ngắn; không bật `output_attentions=True` trong đo latency chuẩn.

Điều kiện qua pha: trace có thể dựng lại quan hệ token→section→source layer→projector→target layer; mọi shape khớp inventory; receiver cache tăng đúng theo token đã forward; default decode không gọi sharer; kết quả khi logger bật/tắt khớp trong greedy hoặc có sai số số học được lượng hóa.

## 4. Schema event và mức chi tiết

Một event runtime cần các trường chung sau; trường không áp dụng đặt null hoặc bỏ theo schema:

```json
{
  "schema_version": "1.0",
  "measurement_kind": "runtime_measured",
  "run_id": "...",
  "sample_id": "...",
  "event_id": 42,
  "parent_event_id": 37,
  "event": "fuser.output",
  "phase": "prefill",
  "section": 0,
  "token_span": [0, 127],
  "model_index": 0,
  "source_model_index": 1,
  "source_layer": 0,
  "target_layer": 4,
  "projector_index": 4,
  "tensor": {
    "name": "output_key",
    "shape": [1, 8, 127, 128],
    "dtype": "<read from tensor>",
    "device": "<read from tensor>",
    "stride": null,
    "numel": null,
    "logical_bytes": null,
    "requires_grad": null,
    "is_contiguous": null,
    "mean": null,
    "std": null,
    "rms": null,
    "min": null,
    "max": null,
    "nan_count": null,
    "inf_count": null
  },
  "gate": {
    "key_logit": null,
    "value_logit": null,
    "key_enabled": null,
    "value_enabled": null,
    "temperature": null
  },
  "residual": {"norm": null, "norm_over_target": null},
  "cache": {"before_tokens": null, "after_tokens": null},
  "timing": {"host_ms": null, "cuda_ms": null},
  "memory": {"allocated_bytes": null, "reserved_bytes": null, "peak_bytes": null}
}
```

Ví dụ là **schema template**, không phải log từ model. Khi triển khai, trường dtype/device/thống kê phải được lấy thật từ tensor.

- `metadata`: shape/dtype/device/stride/numel, parameter inventory và token/cache lengths. Dùng cho kiểm tra cấu trúc.
- `stats`: thêm mean/std/RMS/norm/min/max/NaN/Inf, gate/scalar và residual ratio. Accumulate/reduce rồi chuyển CPU theo lô khi có thể.
- `tensor_dump`: lưu tensor đầy đủ chỉ cho sample/layer/token range đã chọn, mặc định tắt. Lưu file tensor và metadata tham chiếu; không nhét tensor đầy đủ vào JSON.

Log `logical_bytes=numel*element_size` và storage alias riêng để tránh cộng trùng view. Lưu dấu định danh tensor/storage trong phạm vi run nếu cần lần theo clone/detach/in-place writes. Không coi địa chỉ pointer là định danh ổn định giữa các run.

Residual ratio dùng epsilon: `||fused-target|| / (||target||+eps)`. Tách K/V và tính trên token hợp lệ để padding không làm sai thống kê. `std` dùng cách xử lý hợp lệ cho tensor 1 phần tử. Log stats trong FP32 nếu tensor BF16 để dễ diễn giải.

## 5. Pha 2 — Kiểm chứng việc truyền thông tin

Ước lượng: 1 ngày công; 10–20 prompt trace sâu, 100 sample cố định để smoke evaluation. Cùng prompt IDs, template, precision, decoding và answer extraction.

| Đối chứng | Mục đích |
|---|---|
| Receiver chạy trực tiếp | Baseline chất lượng/latency đáng tin |
| Sharer chạy riêng | Kiểm tra tính bổ sung của hai model |
| T2T: sharer phân tích rồi receiver trả lời | So cùng nhiệm vụ với giao tiếp text; ghi riêng communication token budget |
| C2C với checkpoint thật | Đường chính |
| C2C đóng cả hai gate | Kiểm tra có trở về receiver behavior trong cùng implementation/section split |
| Chỉ K / chỉ V | Tách đóng góp hai loại cache |
| Source shuffled giữa sample, giữ target cố định | Kiểm tra thông tin đúng của sharer có quan trọng không |
| Source zero/random cùng scale | Phân biệt thông tin nguồn với perturbation/adapter effect |
| Gate/layer ablation, từng lớp hoặc nhóm | Xác định vị trí fusion có ảnh hưởng |

Với đối chứng gate-off, so cả logits cuối prompt và token đầu; dùng tolerance số học cho full-prompt vs split-prefill, không chỉ exact string. Không dùng wrapper mask -1 làm baseline thời gian vì source vẫn có thể prefill ở non-final section.

Nếu cần tách adapter capacity một cách chặt chẽ, **train một fuser đối chứng receiver-only** với cùng budget, không chỉ zero source ở inference. Zero/shuffle trên checkpoint cũ là ablation can thiệp, có thể tạo distribution shift; báo cáo giới hạn đó.

Điều kiện qua pha: tìm được sample đầu ra đổi khi có fusion; trace chỉ rõ layer/gate/residual; gate-off khôi phục baseline trong tolerance; không kết luận cải thiện accuracy từ một ví dụ.

## 6. Pha 3 — Latency, VRAM và độ dài

Ước lượng: 0.5–1 ngày công, thời gian chạy tùy GPU.

Đo một batch B=1 trước; quét prompt lengths mục tiêu 32,128,512,2048,4096 token, nhưng log chiều dài thực tế sau template. Chọn ngân sách output 8/64 token. Chạy warmup ít nhất 3 lượt, lặp ít nhất 10 lượt cho mỗi cấu hình ổn định; tăng số lượt nếu variance lớn. Báo cáo median, p95, mean/std và số sample/iteration.

Hai chế độ benchmark: (a) fixed token budget để so lượng công việc tương đương, với cách xử lý EOS được ghi rõ; (b) tự dừng EOS để phản ánh task end-to-end. Không suy speedup từ hai output dài khác nhau mà không giải thích.

Các mốc thời gian: tokenization, receiver prefix, từng sharer prefix, alignment, fuser toàn bộ và theo lớp khi profiling, cache clone/copy, token cuối prompt, TTFT, decode/token, end-to-end. Không cộng host times và CUDA event times như các đại lượng cùng miền; có synchronization rõ ở ranh giới phép đo.

Đo overhead của logger bằng ba lượt: upstream nguyên trạng; metadata logger; stats logger. Fuser upstream đã `.cpu()`/`.item()` mỗi forward, nên thêm một thí nghiệm bỏ capture nội bộ sau khi xác nhận logits tương đương. Báo riêng cả cấu hình upstream lẫn cấu hình capture tắt; không âm thầm sửa rồi gọi là tái lập nguyên bản.

Tắt tensor dump và attention capture khi benchmark. Reset peak memory ở ranh giới phù hợp; báo VRAM sau load, sau prefill, peak generate và reserved. Đối chiếu cache growth với 112 KiB/token receiver ở BF16 B=1; giải thích phần vượt do clones/activations/workspaces.

Điều kiện qua pha: có bảng chất lượng–latency–VRAM; mọi speedup nêu baseline, token counts và capture mode; không trộn CPU transfers của logger với chi phí giao tiếp mô hình mà thiếu nhãn.

## 7. Pha 4 — Alignment, nhiều sharer và response fusion

Ước lượng: 1–2 ngày công.

1. Tokenizer: kiểm tra shared-tokenizer path bằng ASCII, tiếng Việt có dấu, CJK, emoji, code và special tokens. Cùng vocab_size không đủ chứng minh cùng mapping; so IDs trên corpus nhỏ và kiểm tra specials/template.
2. Với khác tokenizer, dùng checkpoint đã train cho cặp đó; thử FIRST và LONGEST chỉ như ablation được đánh dấu. Log receiver token string → source candidates → token được chọn, số 1-to-many, phần ký tự bị bỏ, padding template và message mask. Hai dãy có cùng chiều dài tensor vẫn có thể khác nội dung ngữ nghĩa.
3. Batching: sau B=1 mới thử B=2/4 có độ dài khác nhau; kiểm tra routing đồng nhất theo section, padding/position_ids, không đọc padding như message, so kết quả với chạy riêng từng sample.
4. Multi-sharer: prefix-only trước, thêm một checkpoint công khai có cùng receiver. Chạy mask 1,2,3; so parallel với sequential và đảo thứ tự nguồn. Log tất cả source calls để phân biệt được chọn fusion với vẫn bị compute.
5. `include_response=True`: ban đầu chỉ một sharer/Qwen3 receiver; đo số forward thực tế. Kiểm tra inject nằm sau k_norm+RoPE, trước attention/cache update. Kiểm tra hook luôn restore khi exception bằng `try/finally`.
6. Chỉ kết hợp multi-sharer và response fusion sau khi giải quyết hardcode source 1 và xác minh tokenizer/architecture. Ghi đây là mở rộng code nếu phải sửa; không báo như đường chuẩn đã có.
7. Lượt hội thoại: thử hai lượt liên tiếp để quan sát cache reset, prompt/history rebuild và sự độc lập giữa sample; chưa dựng hệ phân tán nhiều máy ở pha này.

Điều kiện qua pha: trace cho thấy nguồn nào thật sự tác động vào prefix/response; ghi rõ giới hạn implementation và mọi thay đổi so với baseline.

## 8. Pha 5 — Training fuser và trace gradient

Ước lượng: 1 ngày công chuẩn bị/debug, cộng thời gian GPU; chỉ bắt đầu sau inference ổn định.

Ban đầu dùng 32–128 sample và 1–5 optimizer steps, không nhảy ngay vào 500k samples. Freeze cả hai LLM; chỉ fuser trainable. Lưu seed/RNG, dropout/training flags, effective batch và optimizer groups. Effective batch theo recipe gốc là `4 * 8 * 8 = 256` (microbatch × accumulation × số process); không dùng nguyên tổng đó khi chỉ chạy một GPU.

Các shape phải log: context IDs `[B,P-1]`; response section gồm token cuối instruction và teacher-forced response `[B,R+1]`; labels có prefix mask -100; logits `[B,R+1,151936]` trước causal shift. Kiểm tra loss chỉ lấy token response hợp lệ, bao gồm token trả lời đầu.

Trace loss → receiver attention dùng fused prefix → cache CopySlices/residual → fuser weights/gates. Freeze parameter receiver không đồng nghĩa được bọc response forward trong `no_grad()`: vẫn cần gradient đi qua receiver tới cache do fuser tạo. Kiểm tra `grad_fn`, `requires_grad`, grad norm; source/base `.grad` rỗng, fuser gradients hữu hạn, có parameter thật sự đổi sau step.

Log riêng key/value gate logits, stochastic gates, temperature theo optimizer step; code hiện dùng exponential schedule. Khi đối chiếu mô tả linear trong paper phải đánh dấu khác biệt, không âm thầm sửa lịch trong baseline. Lưu số sample thực tế sau filter/split, số optimizer steps, loss và gradient norms.

Sau smoke gradient, mới quyết định train 500k OpenHermes với recipe gốc: max_length 2048, LR 1e-4, weight_decay .01, warmup .1, grad_clip 1, một epoch, seed 42. Tắt truyền log ra dịch vụ ngoài nếu không cần; giữ logging local/offline. Checkpoint định kỳ để resume.

Điều kiện qua pha: fuser học được trong smoke run, không NaN/Inf, gradient flow được chứng minh; benchmark held-out tách train và không dùng cải thiện train loss làm bằng chứng tăng accuracy.

## 9. Pha 6 — Đánh giá có thể báo cáo

Ước lượng: 0.5–1 ngày công phân tích, cộng runtime benchmark.

Bắt đầu cùng một subset 100 sample IDs trên MMLU-Redux, sau đó mở rộng full split khi correctness/answer extraction đã ổn. Lưu dataset revision, split, subjects, sample IDs, expected/predicted answers, raw output, extraction status. Thêm ARC-C/OpenBookQA khi mục tiêu tái lập nhiều benchmark; các tác vụ khác chạy thành thí nghiệm riêng.

Báo accuracy, chênh lệch **điểm phần trăm**, interval cho accuracy/delta bằng paired bootstrap, tỷ lệ parse fail, output lengths và latency/VRAM. Dùng paired sample IDs cho mọi baseline. Phân tích nhóm receiver sai–C2C đúng và ngược lại, gắn với gate/residual patterns. Nếu train nhiều seed, báo mean/std giữa seed riêng với variance giữa sample.

Sản phẩm cuối: sơ đồ sequence có số đo thật; bảng shape theo giai đoạn/lớp; inventory parameter/config; timeline Chrome trace; gate heatmap; bảng ablation và quality/latency/VRAM; danh sách khác biệt paper–code–runtime có mức độ chắc chắn.

## 10. Trình tự ưu tiên và khối lượng

| Ưu tiên | Công việc | Điều kiện phụ thuộc |
|---|---|---|
| P0 | Environment + pinned checkpoints | Có GPU/weights |
| P0 | Trace 1 prompt prefix-only, đủ 28 layer | P0 environment |
| P0 | Gate-off/direct receiver đối chứng | Trace đúng |
| P1 | 100 sample smoke + latency/VRAM/logger overhead | Output/extraction ổn |
| P1 | Token alignment và batching | B=1 đã kiểm chứng |
| P2 | Multi-sharer, response fusion | Single-sharer ổn |
| P2 | Gradient smoke, rồi training lớn nếu cần | Inference/trace ổn |
| P2 | Full benchmark và báo cáo | Correctness và baseline cố định |

Ước lượng toàn bộ khoảng 6–10 ngày công, chưa bao gồm hàng đợi GPU, tải model/dataset và thời gian train lớn. Kết quả hữu ích đầu tiên là **trace một prompt + bảng shape + gate-off đối chứng**, nên hoàn thành trước khi tốn tài nguyên train lại fuser.

Lệnh có thể chạy ngay, không GPU và không tải weights:

```bash
python /home/hoangu/C2C_research/audit_configs.py
```

Các runner runtime trong cây dự kiến chưa được tạo. Pha tiếp theo là triển khai chúng trong worktree riêng sau khi có môi trường PyTorch và GPU phù hợp.
