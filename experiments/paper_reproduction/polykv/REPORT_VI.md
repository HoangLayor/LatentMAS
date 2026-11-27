# PolyKV: tái lập một phần Test 4

Nguồn: [PolyKV, arXiv 2604.24971, bảng 2](https://arxiv.org/html/2604.24971), [mã chính thức](https://github.com/ishan1410/PolyKV), commit `148aba6de632d043459b4d86b72d378aea770919`. Job `4915079`: **COMPLETED**, exit `0:0`, 27 giây trên một NVIDIA L40S.

| Chỉ số | Paper | Lần chạy này |
|---|---:|---:|
| Perplexity baseline | 8,592 | 8,5686 |
| Perplexity nén | 8,671 | 8,6452 |
| Tăng PPL tương đối | +0,92% | +0,8942% |
| Tỷ lệ nén, cách tính lý thuyết | 2,91× | 2,909× |
| Tỷ lệ nén thực, tensor so với BF16 | không báo cáo | **1,939×** |

Kết quả PPL gần số paper, cho thấy pipeline nén chính thức hoạt động tương tự trên workload này. Đây là **tái lập một phần**, không phải khẳng định tái lập toàn bộ thí nghiệm: phần PPL chỉ kiểm tra một pool; ba agent được kiểm tra riêng với prompt proxy. Không suy ra throughput hay bộ nhớ đồng thời của nhiều agent từ phép đo một pool.

## Cấu hình

- Model `HuggingFaceTB/SmolLM2-1.7B-Instruct`, revision `31b70e2e869a7173562077fd711b654946d38674`.
- Dataset `Salesforce/wikitext`, `wikitext-2-raw-v1`, test, revision cache `b08601e04326c79dfdd32d625aee71d232d685c3`. Lấy 8.000 ký tự đầu sau khi nối các dòng bằng dấu cách, được **1.953 token**; SHA-256 văn bản `d52012d9c8418b29fc0e74102989ee79301cb3e344ad18d6f758257b715ae5db`.
- Prefill 1.367 token đầu; tính PPL trên 586 token cuối, theo quy trình 70/30 của mã thí nghiệm công khai. Dùng `SharedKVPool` chính thức không sửa đổi. Transformer weights và KV **FP32** trên GPU L40S; paper mô tả SmolLM2 chạy trên CPU. PyTorch `2.7.1+cu118`, Transformers `4.55.4`; paper không chỉ rõ revision model/dataset hay toàn bộ môi trường SmolLM2.
- Bài báo so sánh ba agent; phép đo PPL ở trên chưa đánh giá output hay chạy đồng thời ba agent. Job `4921457` đã hoàn thành ba agent **tuần tự**, greedy tối đa 200 token, với ba prompt trong `experiment.py` chính thức. Đây là kiểm tra gần đúng: ba prompt gốc của Test 4 SmolLM2 và định nghĩa overlap chi tiết không có trong mã công khai. Cách chia và source code chạy lưu trong thư mục `run/`.

## Bộ nhớ pool

Pool thực chứa **138.581.088 byte** cho tensor `q_k`, `k_scale`, `v_indices`, `v_norms`; cache gốc cùng hình dạng nếu BF16 chứa **268.763.136 byte**, nên tỷ lệ là **1,939×**. Nếu so với FP32 gốc của lần chạy: 537.526.272 byte / 138.581.088 byte = **3,879×**. Các phép tính này chỉ đếm số byte tensor, chưa tính Python allocator, tensor tạm, hoặc GPU peak khi giải nén.

Code chính thức lưu chỉ số V dưới dạng **int8, một byte mỗi phần tử**, chưa đóng gói 3 bit. `pool.get_compression_ratio()` tính V là 0,375 byte và không tính scale/norm, nên **2,909× là tỷ lệ mô hình hóa**, không phải số byte tensor thực. Bộ nhớ đỉnh GPU trong PPL gồm cả trọng số model: baseline 7.857.678.848 byte, nén 7.857.416.704 byte; phép đo không chứng minh tiết kiệm bộ nhớ hệ thống khi nhiều agent chạy đồng thời.

## Dữ liệu kiểm chứng

- [JSON kết quả](run/result.json), [log Slurm](run/slurm-4915079.out).
- [Harness](run/reproduce_test4.py), SHA-256 `3f1365742d5757d69a17ed1cf57bc6ca743883f1b925d8aeebd6acdecf19ee1a`.
- [Script thực sự submit](run/submitted_4915079.sh), lấy lại bằng `scontrol write batch_script`, SHA-256 `97560c579e1c038e9091131b6c9e400c5b6c03d52e9d8427d1c2248b8a3221f6`.
- Source chính thức sạch; harness chạy ngoài clone. Dữ liệu đã tải về cache riêng, không thay đổi các kết quả cũ.

## Kết quả kiểm tra ba agent


| Agent | Khớp toàn bộ văn bản | Unigram multiset F1 |
|---|---|---:|
| 1 | Không | 0.9000 |
| 2 | Có | 1.0000 |
| 3 | Có | 1.0000 |

Ba prompt lấy từ cấu hình Llama trong `experiment.py` chính thức; prompt Test 4 và định nghĩa overlap chính xác không được phát hành nên đây là phép kiểm tra gần đúng. Agent chạy tuần tự. [Output đầy đủ](run/agents/agent_results.json).

Hai agent 1 và 3 sinh lặp lại markup Wikipedia và chạm giới hạn 200 token; agent 2 tạo nội dung giống câu hỏi trắc nghiệm. Độ trùng cao ở đây không chứng minh chất lượng trả lời.
