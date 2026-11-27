# Phân tích C2C: luồng thực thi, KV cache và tensor shape

Ngày khảo sát: 17/11/2026. Đây là phân tích tĩnh trên mã nguồn và cấu hình checkpoint; chưa chạy inference hoặc training.

## 1. Nguồn đã kiểm tra và phạm vi

- Repo đã clone: `/home/hoangu/C2C`.
- Commit: `5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf`.
- Paper tải về: `papers/Cache_to_Cache_arxiv_2510.03215v2.pdf`, 29 trang, arXiv v2 ngày 02/03/2026.
- Chưa đọc được bản `D:\Projects\a2i2\papers\Cache_to_Cache.pdf`: ổ D: không được mount trong môi trường Linux hiện tại. Không khẳng định file đó trùng v2.
- Đã tải JSON của hai model, 28 projector, mapping và training config; đã ghim revision trong `manifest.json` và `configs/pinned_sources.json`.
- Chưa tải model weights hoặc projector weights. Kích thước weight file của fuser được kiểm tra qua metadata Hugging Face.
- Python mặc định là 3.10.12, chưa có torch/transformers; phiên hiện tại không thấy `/dev/nvidia0`, không có `nvidia-smi` trong PATH. Có CUDA toolkit và các conda env khác, nhưng chưa kiểm định chúng cho C2C.

Nguồn chính: [paper v2](https://arxiv.org/pdf/2510.03215v2), [repo ghim commit](https://github.com/thu-nics/C2C/tree/5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf), [checkpoint fuser](https://huggingface.co/nics-efc/C2C_Fuser/tree/f01fc3258b305e280e04c7238f4f2cf31b7dc70d/qwen3_0.6b%2Bqwen2.5_0.5b_Fuser).

## 2. Đọc paper với mục tiêu thực nghiệm

Paper đặt hai giả thuyết: cache giàu ngữ nghĩa hơn có giúp model, và cache khác model có chuyển đổi được không? Hai oracle tách lợi ích làm giàu khỏi độ dài cache, rồi khảo sát khả năng ánh xạ. Thiết kế cuối dùng fuser có residual và gate; đóng băng LLM, học fuser bằng dự đoán token. V2 báo cáo tăng accuracy 6.4–14.2% so với model riêng, 3.1–5.4% so với T2T và tăng tốc trung bình 2.5×. Các số này thuộc thiết lập paper, chưa phải kết quả tái lập ở đây.

Phần còn lại của tài liệu suy ra trực tiếp từ mã nguồn và JSON công khai, kèm các câu hỏi thực nghiệm do chúng ta đề xuất.

Từ góc độ kiểm chứng, cần tách ba mệnh đề: một tensor có đúng shape; tensor đó làm thay đổi dự đoán; thay đổi đó có ích. Kiểm tra shape chỉ giải quyết mệnh đề đầu. Vì vậy kế hoạch phải có cả trace cấu trúc, ablation nhân quả và đánh giá accuracy trên cùng sample IDs.

Một phép chiếu cho ra phân bố nhìn gần nhau trong hình t-SNE chưa đủ để kết luận có chuyển giao năng lực. Tiêu chuẩn thực dụng nên là: thay cache sharer đúng bằng cache ngẫu nhiên/shuffled làm chất lượng giảm có ý nghĩa; gate đóng khôi phục hành vi receiver; kết quả giữ được qua các loại prompt và độ dài.

## 3. Thành phần nào đóng vai agent?

Trong đường chạy khảo sát, `model_list[0]` là receiver/base, `model_list[1]` là sharer/teacher. Đây là hai model có vai trò khác nhau trong một wrapper Python. Tên `teacher` không có nghĩa đang dùng distillation loss trong inference.

Thông điệp ngữ nghĩa là tuple `(K_s, V_s)` ở lớp nguồn, đi vào fuser cùng `(K_r, V_r)` ở lớp đích. Đường chạy này giữ tensor trong tiến trình; không có bước gửi RPC hoặc serialize message qua mạng. Vì vậy event nên tên `cache_read`, `cache_fuse`, `cache_write`, và chỉ dùng `send`/`recv` nếu thực sự bổ sung transport.

`RosettaModel.generate()` reset `kv_cache_dict` khi bắt đầu. `forward()` cũng reset dictionary khi `seqlen > 1`. Không nên mặc định rằng demo chat giữ bộ nhớ cache xuyên các lượt hội thoại; phải log rõ cách prompt/history được xây dựng lại ở từng lượt.

## 4. Cấu hình model và cache đã xác minh

| Thuộc tính | Receiver | Sharer |
|---|---:|---:|
| Model | Qwen/Qwen3-0.6B | Qwen/Qwen2.5-0.5B-Instruct |
| Số lớp | 28 | 24 |
| Hidden size | 1024 | 896 |
| Query heads | 16 | 14 |
| KV heads | 8 | 2 |
| Head dimension | 128, cấu hình tường minh | 64, suy từ 896/14 |
| Q projection width | 2048 | 896 |
| K hoặc V projection width | 1024 | 128 |
| Vocabulary size | 151936 | 151936 |
| RoPE theta | 1000000 | 1000000 |
| Max position embeddings | 40960 | 32768 |
| Cache storage dự kiến | BF16 | BF16 |
| K hoặc V mỗi lớp | `[B,8,T_r,128]` | `[B,2,T_s,64]` |

Hai cấu hình gốc nằm trong `configs/qwen3_0.6b_config.json` và `configs/qwen2.5_0.5b_config.json`.

Không lấy `hidden_size / num_attention_heads` để suy head dimension của receiver: sẽ ra 64, trong khi Qwen3 ở đây khai báo 128. Không lấy số query heads làm số cache heads. GQA có thể mở rộng KV khi tính attention, nhưng cache lưu 8 và 2 KV heads.

Các shape attention dự kiến, trước khi xét implementation SDPA/eager:

- Receiver Q: `[B,16,q_len,128]`; K/V cache: `[B,8,kv_len,128]`.
- Sharer Q: `[B,14,q_len,64]`; K/V cache: `[B,2,kv_len,64]`.
- Nếu materialize attention scores: receiver `[B,16,q_len,kv_len]`, sharer `[B,14,q_len,kv_len]`. SDPA có thể không tạo tensor scores hiển thị.
- Receiver hidden state giữa các block vẫn `[B,q_len,1024]`. Q width 2048 không đồng nghĩa hidden state width 2048.

Phải log cache K sau RoPE, phân biệt với output thô của `k_proj`. Với Qwen3 còn có `q_norm`/`k_norm`; so sánh sai điểm lấy tensor có thể dẫn tới kết luận sai về phép chiếu.

## 5. Luồng mặc định: include_response=False

Nguồn: `rosetta/model/wrapper.py:350`, `:408`, `:444`, `:510`, `:588`, `:665`, `:779`; ví dụ chia prompt tại `script/playground/inference_example.py:107`.

Giả sử prompt sau chat template dài `P >= 2`; `B=1`; đặt `N=P-1`.

```mermaid
sequenceDiagram
    participant U as Prompt/tokenizer
    participant W as Rosetta wrapper
    participant R as Receiver
    participant S as Sharer
    participant F as Fuser theo lớp
    U->>W: input_ids [1,P], hai section
    W->>R: prefix input_ids[:,0:P-1]
    R-->>W: raw cache, 28 lớp
    W->>S: prefix, cùng vị trí đã căn chỉnh
    S-->>W: source cache, 24 lớp
    loop Mỗi target layer
        W->>F: source KV + target KV
        F-->>W: fused target KV
        W->>W: ghi lại slice cache receiver
    end
    W->>R: token cuối prompt + fused prefix cache
    R-->>W: logits token trả lời đầu + cache dài P
    loop Sinh tiếp
        W->>R: token vừa chọn + cache hiện tại
        R-->>W: logits tiếp theo + cache tăng 1
    end
```

| Giai đoạn | Input chính | Output/state | Ý nghĩa |
|---|---|---|---|
| Chat template/tokenize | messages | IDs `[B,P]`, mask `[B,P]` | P là token, không phải số ký tự |
| Chia section | `kv_cache_index` | `[B,P-1,2]`, `[B,1,2]` | Prefix có fusion, token cuối riêng |
| Receiver prefix | IDs `[B,N]` | 28 cặp K/V `[B,8,N,128]` | Tạo cache receiver ban đầu |
| Sharer prefix | IDs `[B,N]` | 24 cặp K/V `[B,2,N,64]` | Tạo cache nguồn; không sinh văn bản trung gian |
| Mapping + fuser | Hai cặp K/V tương ứng | `[B,8,N,128]` mỗi K/V | Ghi đè slice bằng kết quả có residual |
| Receiver token cuối prompt | IDs `[B,1]` và fused cache | Logits `[B,1,151936]`; cache dài P | Token này chú ý vào prefix đã hợp nhất |
| Chọn token trả lời đầu | Logits `[B,151936]` | IDs `[B,1]` | Chọn token chưa tự làm cache tăng |
| Decode tiêu thụ token vừa chọn | IDs `[B,1]` | Cache receiver dài `P+j` | j đếm số token sinh đã được forward |

Hai điều dễ bỏ sót:

1. Trong một non-final section, receiver chạy trước, sharer chạy sau, rồi cache được sửa. Các hidden states của chính prefix đó không được chạy lại toàn bộ sau fusion. Thông tin fusion tác động vào những forward tiếp theo.
2. Sinh một token bằng argmax/sampling và forward token đó là hai sự kiện. Vòng lặp hiện tại thường forward cả token cuối ở giới hạn `max_new_tokens`, nhưng có thể dừng trước forward khi mọi sample đã EOS. Vì vậy chiều dài cache và chiều dài output phải được đo riêng.

## 6. Mapping và ý nghĩa thật của kv_cache_index

Mapping checkpoint trùng kết quả hàm `last_aligned_sources(28,24,1)` ở `rosetta/train/model_utils.py:43`:

```text
receiver layer: 0 1 2 3 4 5 6 ... 26 27
sharer layer:   0 0 0 0 0 1 2 ... 22 23
projector:      0 1 2 3 4 5 6 ... 26 27
```

Công thức trong trường hợp này là `source_layer=max(0,target_layer-4)`. Có đủ 28 fuser khác nhau. Source layer 0 được dùng cho năm target layers. Đây là hành vi clamp trong code và checkpoint, nên cần lưu mapping đầy đủ thay vì chỉ log tên `last_aligned`.

Mỗi section có tensor `[B,section_len,2]`. Mã hiện tại đọc **chỉ** `kv_cache_index[i][0][0][0]` để quyết định mask cho cả section:

| Giá trị cột đầu | Ý nghĩa trong nhánh non-final |
|---:|---|
| -1 | Không apply projection |
| 0 | Không đi vào điều kiện `sharer_mask > 0`; nhánh self-projection chưa được triển khai ở đây |
| 1 | Chọn sharer model index 1 |
| 2 | Chọn sharer model index 2 |
| 3 | Chọn sharer 1 và 2 |

Cột thứ hai không được dùng để chọn target trong đường này; target lấy từ `base_model_idx`. Bởi vậy không mô tả nó như cơ chế routing tùy ý cho từng token/từng sample. Muốn mask thay đổi theo token phải chia các đoạn đồng nhất; muốn batch nhiều sample phải bảo đảm routing tương thích và kiểm định padding.

Trường hợp chỉ có **một section** và `include_response=False` đi thẳng vào nhánh cuối, không thực hiện prefix fusion. Đây là một kiểm tra cấu hình quan trọng khi xây runner.

## 7. Bên trong C2CProjector

Nguồn: `rosetta/model/projector.py:795`, `:833`, `:862`, `:947`.

K và V dùng hai nhánh mạng riêng. Cho một nhánh X là K hoặc V:

```text
Xs [B,2,N,64]  -> transpose + flatten -> [B,N,128]
Xr [B,8,N,128] -> transpose + flatten -> [B,N,1024]
concat(Xs,Xr)                         -> [B,N,1152]
Linear(1152,1024)                     -> [B,N,1024]
common FFN                            -> [B,N,1024]
  ├─ projected FFN + Linear(1024,1024) -> [B,N,1024]
  │  reshape/transpose                -> [B,8,N,128]
  └─ scalar FFN + Linear(1024,8)       -> [B,N,8]
     permute/unsqueeze + sigmoid      -> [B,8,N,1]
output = Xr + gate * scalar * projected
```

Phép concat thực hiện theo feature axis, không nối token axis. Đây là lý do fusion không cộng thêm N token vào receiver cache.

`RegularMLP` tại commit này thật sự chứa `StandardFFNLayer`: RMSNorm, Linear, GELU, Linear, dropout và residual. Một số docstring nhắc SwiGLU, nhưng class được instantiate trong đường này không dùng SwiGLU. `num_layers=3` cũng không có nghĩa là toàn bộ fuser chỉ có ba Linear: còn input/output projection và nhánh scalar.

Cấu hình checkpoint: hidden/intermediate 1024; num_layers 3; dropout 0.1; initial temperature 1.0; final temperature 0.001; anneal_steps 1929.

Gate có hai scalar parameters trên mỗi fuser: `key_gate_logit`, `value_gate_logit`. Ở eval, mỗi gate là `(logit > 0).float()` với shape broadcast `[1,1,1,1]`. Ở train, mã lấy Gumbel noise riêng với shape `[B,8,N,1]`, rồi sigmoid với temperature. Vì vậy phải tách **layer gate scalar** khỏi **input-dependent scalar theo token/head**.

Temperature code dùng exponential schedule:

```text
temperature(step) = 1.0 * (0.001 / 1.0) ** min(step / 1929, 1)
```

Gate logit khởi tạo 0 sẽ đóng ở eval do phép so sánh `> 0`. Vì vậy demo bằng fuser random không kiểm chứng được khả năng truyền ngữ nghĩa; cần dùng checkpoint đã học khi đánh giá chất lượng.

Trong eval, `.float()` ở gate có thể làm một số phép tính trung gian promote lên FP32. Cache đích vẫn có thể được ghi trở lại BF16 qua phép gán. Log dtype ở input, gate, residual, output và destination; không suy dtype của mọi tensor chỉ từ dtype model.

## 8. Shape và số lượng tham số fuser

Số liệu sau được suy tĩnh từ constructor và toàn bộ 28 JSON, chưa đọc state_dict:

| Parameter family, mỗi nhánh K hoặc V | Shape | Số parameter |
|---|---|---:|
| input weight, bias | `[1024,1152]`, `[1024]` | 1180672 |
| common FFN: norm + W1 + W2 | `[1024]`, `[1024,1024]`, `[1024,1024]` | 2098176 |
| scalar FFN | như trên | 2098176 |
| scalar head weight, bias | `[8,1024]`, `[8]` | 8200 |
| projection FFN | như trên | 2098176 |
| output weight, bias | `[1024,1024]`, `[1024]` | 1049600 |
| gate logit | scalar `[]` | 1 |

Hai nhánh: **17066002 parameters/fuser**. 28 fusers: **477848056 parameters**, khoảng **911.42 MiB** nếu lưu toàn bộ parameter BF16, chưa tính buffer và overhead. Metadata của 28 file `.pt` có tổng kích thước **956066910 bytes**, phù hợp về bậc độ lớn với phép tính; đây không phải kiểm kê runtime tensors.

Chi tiết 896 parameter tensors và 28 temperature buffers được liệt kê trong `derived/parameter_shapes.csv`. Chưa xác định giá trị gate đã học; cần tải checkpoint và chạy trace để lấy giá trị.

## 9. Bộ nhớ và payload

Cache đầy đủ một model, lưu K và V:

```text
bytes = 2 * B * layers * KV_heads * cached_tokens * head_dim * element_size
```

Với BF16, B=1, nếu mỗi model cache đủ cùng một chiều dài T:

| T | Receiver, 28 lớp | Sharer, 24 lớp |
|---:|---:|---:|
| 128 | 14 MiB | 1.5 MiB |
| 2048 | 224 MiB | 24 MiB |

Đường mặc định với prompt P=128 chỉ prefill sharer 127 token: cache nguồn khoảng 1.4883 MiB; receiver sau token cuối prompt là 14 MiB. Mỗi token được receiver forward thêm làm cache tăng 112 KiB với B=1.

Không dùng bảng này làm peak VRAM: wrapper clone/detach nhiều cache, giữ delta, output logits, intermediate MLP, và attention workspaces. Phải đo `memory_allocated`, `max_memory_allocated`, `memory_reserved` ở runtime.

Với transport tương lai, nếu gửi cả 24 source layers một lần thì raw KV payload BF16 là 12 KiB/token/sample. Mapping tái dùng source layer 0 không bắt buộc gửi nó năm lần. Độ trễ mạng và bandwidth không thể suy từ việc C2C tránh sinh text. Mã hiện tại chưa thực hiện transport này.

## 10. Multi-sharer và include_response

`multi_source_fusion_mode='parallel'`: mỗi sharer được fuse với cùng cache receiver gốc, rồi cộng các residual:

```text
C_final = C_base + sum_s (Fuser_s(C_source_s,C_base) - C_base)
```

`sequential`: fuser sau nhận cache receiver đã được fuser trước sửa. Có thể phụ thuộc thứ tự sharer. Tên `parallel` chỉ cách kết hợp residual; các model vẫn được gọi trong vòng lặp Python tuần tự. Constructor wrapper mặc định parallel, trong khi loader evaluation và training setup mặc định sequential: phải log cấu hình đã resolve.

Nhánh `include_response=True` ở `wrapper.py:280` và `:415` còn chạy receiver tham chiếu + source tham chiếu cho đoạn mới, fuse cache đoạn đó, monkeypatch attention Qwen3, rồi chạy receiver thật với KV mới được inject trước cache update/attention. Với một source, một bước decode có thể gồm **hai receiver forwards và một source forward**, cộng fuser và clone.

Nhánh này hardcode `source_model_idx=1`, trong khi `live_chat_example.py` bật `include_response=True` cả khi nhận nhiều checkpoints. Do đó multi-sharer prefix và multi-sharer response phải được kiểm định riêng; không coi demo là bằng chứng response fusion đã tổng quát cho mọi source/model family/tokenizer.

## 11. Các điểm cần đưa vào kiểm chứng

| Quan sát từ code | Hệ quả thực nghiệm |
|---|---|
| Source loop chạy trước điều kiện sharer mask | Mask -1 ở non-final section vẫn có thể tốn source prefill; baseline latency phải chạy receiver trực tiếp |
| Chỉ đọc mask từ sample/token đầu | Cần assertion các mask đồng nhất trong section; thử B=1 trước |
| Nếu một target có nhiều mapping pairs, chỉ lấy `projected_kv_list[0]` | Chưa coi K-nearest với K>1 là phép tổng hợp nhiều layer |
| `.forward()` được gọi trực tiếp ở một số điểm | Module forward hooks đặt trên model/projector có thể bị bỏ qua; cần instrument ngay call site hoặc wrap bound method |
| Fuser luôn gán `last_norm_*` qua `.cpu()` và gate qua `.item()` | Có thể tạo copy/synchronization dù chưa thêm logger; benchmark phải ghi rõ capture upstream đang bật |
| `load_state_dict(...,strict=False)` | Cần log missing/unexpected keys trước khi tin chất lượng checkpoint |
| `Projector.cache_project()` transpose sang layout khác | Không dùng helper này để đại diện đường chính; wrapper truyền thẳng `[B,H,N,D]` |
| `clone_kv_cache` copy tensor trực tiếp | Kiểm tra `get_seq_length`, cache metadata, storage alias và cache_position thay vì chỉ nhìn shape |
| `forward` cắt attention mask theo `:end` của section hiện tại | Khi decode có past cache, kiểm tra mask được resolve có bao phủ đúng lịch sử/padding; ưu tiên thử prompt không padding trước |
| Vòng generate không gán lại `current_past` sau từng decode | Đường này dựa vào DynamicCache được mutate tại chỗ; log object identity/cache growth, không giả định tương thích cache immutable |
| Các loader/example có default khác nhau | Lưu config sau resolve, dtype/device/training flag thực tế ở mỗi run |

Chưa xem các điểm trên là lỗi đã chứng minh. Chúng là các khác biệt/hành vi cần trace hoặc kiểm thử trước khi sửa.

## 12. Diễn giải kết quả có giới hạn

Gate mở không tự chứng minh sharer hữu ích; fuser còn nhận cache receiver và có nhiều parameter. Cần đối chứng receiver-cache-only và shuffled-source để tách tác động của mạng adapter khỏi thông tin nguồn.

Cache đổi norm không tự chứng minh giàu ngữ nghĩa hơn. Nên log norm/residual ratio để phát hiện bất ổn, rồi đối chiếu với accuracy, likelihood của đáp án đúng và các sample mà receiver/C2C bất đồng.

Chiều dài cache receiver không tăng do fusion không có nghĩa tổng hệ thống không tăng bộ nhớ: còn model sharer, fuser và nhiều bản cache. Tương tự, không có text trung gian không có nghĩa inference đã song song hay message có ít bytes.

Kế hoạch triển khai, schema log và tiêu chí nghiệm thu ở `PLAN_VI.md`.
