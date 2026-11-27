# Chạy Slurm cho ba setting LatentMAS

Các script gọi evaluation của upstream và giữ nguyên kiến trúc, prompt, realignment, cache, generation và scoring. Mặc định dùng source sạch `/home/hoangu/latentmas-repro-4868195/upstream`, commit `9a9e4d331eb11430bd9e64754c6b252b06d73031`. Repo đang sửa `/home/hoangu/LatentMAS` không được dùng mặc định.

## 1. Ba lệnh theo mẫu yêu cầu

```bash
cd /home/hoangu

# Single / baseline
sbatch --gres=gpu:1 scripts/SuperCon/train_1.sh

# TextMAS
sbatch --gres=gpu:1 scripts/SuperCon/train_2.sh

# LatentMAS
sbatch --gres=gpu:1 scripts/SuperCon/train_3.sh
```

Mặc định mỗi job: partition `gpu`, 1 node, 1 task, 4 CPU, RAM 24G, 1 GPU, tối đa 24 giờ. Đây là batch jobs; không cần giữ phiên `srun --pty bash` mở. Slurm gửi TERM cho batch shell trước time limit 120 giây để ghi trạng thái dừng. Các lỗi vẫn giữ raw outputs đã ghi, không tạo metrics hoàn tất giả.

## 2. Cấu hình mặc định và cách override

| Biến môi trường | Giá trị | CLI gốc |
|---|---|---|
| `MODEL_NAME` | `Qwen/Qwen3-4B` | `--model_name` |
| `TASK` | `arc_challenge` | `--task` |
| `SPLIT` | `test` | `--split` |
| `PROMPT` | `sequential` | `--prompt` |
| `MAX_SAMPLES` | `256` | `--max_samples`; `-1` = toàn bộ |
| `GENERATE_BS` | `1` | `--generate_bs` |
| `MAX_NEW_TOKENS` | `2048` | `--max_new_tokens` |
| `LATENT_STEPS` | `40` | `--latent_steps`; chỉ LatentMAS sử dụng |
| `TEMPERATURE` | `0.6` | `--temperature` |
| `TOP_P` | `0.95` | `--top_p` |
| `SEED` | `42` | `--seed` |
| `DEVICE` | `cuda` | `--device` |
| `TEXT_MAS_CONTEXT_LENGTH` | `-1` | `--text_mas_context_length` |
| `THINK` | `0` | `--think` khi bật |
| `LATENT_SPACE_REALIGN` | `0/0/1` cho Single/Text/Latent | `--latent_space_realign` khi bật |
| `USE_VLLM` | `0` | `--use_vllm` |
| `ENABLE_PREFIX_CACHING` | `0` | `--enable_prefix_caching` |
| `USE_SECOND_HF_MODEL` | `0` | `--use_second_HF_model` |
| `DEVICE2` | `cuda:1` | `--device2` |
| `TENSOR_PARALLEL_SIZE` | `1` | `--tensor_parallel_size` |
| `GPU_MEMORY_UTILIZATION` | `0.9` | `--gpu_memory_utilization` |

Boolean nhận `0/1`, `false/true`, `no/yes`, `off/on`. Để tắt realignment ở LatentMAS, đặt `LATENT_SPACE_REALIGN=0`. Giá trị scalar truyền sau tên script sẽ override biến môi trường/file config. Cờ boolean của CLI gốc chỉ có chiều bật; dùng biến môi trường để tắt.

```bash
# Override bằng biến môi trường, lưu thành experiment mới
RUN_TAG=arc128-seed7 MAX_SAMPLES=128 SEED=7 \
  sbatch --gres=gpu:1 scripts/SuperCon/train_1.sh

# Override trực tiếp CLI gốc
sbatch --gres=gpu:1 scripts/SuperCon/train_3.sh \
  --max_samples 128 --latent_steps 20 --prompt hierarchical --seed 7

# Tắt realignment, giữ các tham số khác
RUN_TAG=latent-no-realign LATENT_SPACE_REALIGN=0 \
  sbatch --gres=gpu:1 scripts/SuperCon/train_3.sh
```

## 3. File cấu hình đầy đủ

`config.env.example` chứa toàn bộ biến CLI, source, môi trường, output và tài nguyên. Bản `config.env` đã được tạo để chỉnh trực tiếp. Chỉ được nạp khi chỉ định `CONFIG_FILE`.

```bash
CONFIG_FILE=/home/hoangu/scripts/SuperCon/config.env \
  sbatch --gres=gpu:1 scripts/SuperCon/train_2.sh
```

Thứ tự ưu tiên: default → biến môi trường → file `CONFIG_FILE` nếu được chọn → scalar CLI sau tên script. `--dry-run` luôn có ưu tiên cao nhất. `CONFIG_FILE` là Bash của người dùng, được `source`; các giá trị có khoảng trắng cần quote.

Khi dùng direct `sbatch`, Slurm xử lý `#SBATCH` trước lúc Bash đọc config. Do đó `MEMORY`, `TIME_LIMIT`, `CPUS_PER_TASK`, `PARTITION`, `GRES`, `ACCOUNT`, `QOS`, `NODELIST` trong file chỉ được tự chuyển thành scheduler flags bởi `submit_all.sh`. Với direct `sbatch`, override tài nguyên như sau:

```bash
sbatch --gres=gpu:1 --mem=32G --cpus-per-task=8 --time=36:00:00 \
  scripts/SuperCon/train_2.sh --max_samples 256
```

## 4. Gửi cả ba job với một cấu hình

```bash
# Xem trước cả ba, không submit job hoặc load model
bash scripts/SuperCon/submit_all.sh --dry-run

# Gửi cả ba; helper tạo RUN_TAG chung theo thời gian nếu chưa đặt
bash scripts/SuperCon/submit_all.sh

# Dùng file config, gồm tài nguyên Slurm trong file
CONFIG_FILE=/home/hoangu/scripts/SuperCon/config.env \
  bash scripts/SuperCon/submit_all.sh
```

Helper validate CLI cả ba trước khi gửi, rồi in ba job IDs. Số job chạy đồng thời vẫn do QOS/quota của cluster quyết định. Các script tạo riêng kết quả từng setting trong cùng một thư mục run khi cấu hình chung giống nhau.

## 5. Kiểm tra cấu hình và nơi lưu kết quả

```bash
bash scripts/SuperCon/train_1.sh --dry-run
bash scripts/SuperCon/train_2.sh --dry-run --max_samples 128
LATENT_SPACE_REALIGN=0 bash scripts/SuperCon/train_3.sh --dry-run
```

Dry-run đọc chính các khai báo argparse trong source gốc, không import Torch/vLLM, không cần GPU, không tạo thư mục kết quả. Nó in source commit, hash source, resolved arguments, upstream command và đường dẫn output. Mode `observe` mặc định chỉ dùng HF.

Output mặc định nằm dưới `/home/hoangu/latentmas-batch-runs/`; tên gồm `RUN_TAG`, task/model/prompt/sample/seed và hash cấu hình chung. Ba script dùng chung root nhưng khác `results/baseline`, `results/text_mas`, `results/latent_mas`. Có thể chọn chính xác root bằng `RUN_DIR=/absolute/path`.

```text
<RUN_DIR>/
  run_config.json                 # Cấu hình chung và signature
  dataset.json                    # Task/giới hạn yêu cầu
  samples.json                    # Manifest prefix đã quan sát, tăng dần khi chạy
  results/<method>/
    config.json, command.json     # Đủ cấu hình method và CLI thực tế
    slurm.json, environment.txt, gpu.txt, model.json
    run.log                       # Toàn bộ log upstream
    predictions.jsonl             # Raw answers, agent traces, gold, correctness
    metrics.json                  # Chỉ ghi sau khi method hoàn tất bình thường
    STARTED, DONE hoặc FAILED
  DONE                            # Chỉ có khi đủ cả ba method DONE
```

`config.json` cũng ghi interpreter, phiên bản Python và các biến runtime phục vụ tái lập (cache, offline flags, seed, threads, Conda/venv). Model revision/dtype của các method cùng root được đối chiếu trước khi suy luận. Bộ kiểm tra CPU chạy bằng `python3 scripts/SuperCon/test_scripts.py`; không submit job hoặc tải model thật.

`samples.json` là prefix các câu **đã thực sự quan sát**, không phải manifest đủ N ngay từ lúc submit. Các method dùng chung root phải khớp câu hỏi/gold; nếu lệch sẽ dừng và giữ log. Với batch size 1, observer đo thời gian riêng mỗi câu. Với batch >1, thời gian mỗi câu là thời gian batch chia đều, có ghi rõ trong record; token được đếm riêng từng sequence đến EOS. Source inference trả về nguyên kết quả generate/process_batch gốc.

Thư mục method đã tồn tại sẽ không được ghi đè hay append. Đổi `RUN_TAG`/`RUN_DIR` cho một lần chạy mới. Script **chạy lại từ seed ban đầu**, không resume bằng cách bỏ qua các câu đầu vì cách đó làm thay đổi chuỗi RNG. Để hoàn tất TextMAS sau lượt bị hủy, gửi `train_2.sh` cho một run mới đủ 256 mẫu; hai setting đã xong ở run cũ vẫn giữ nguyên.

## 6. Môi trường và phạm vi cấu hình gốc

- Mặc định: `module load Anaconda3`, `source activate base`, sau đó activate `/scratch/hoangu/latentmas-repro-4803113/venv` đã chạy benchmark thành công. Đổi `CONDA_ENV`, `VENV_DIR`, `PYTHON_BIN` trong config nếu dùng môi trường khác; `VENV_DIR=''` tắt overlay.
- Cache offline mặc định là `/scratch/hoangu/latentmas-repro-4803113/hf`. Khi chọn model/dataset chưa cache, đặt `HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0` theo nhu cầu.
- `SOURCE_DIR`, `EXPECTED_COMMIT`, `ALLOW_DIRTY_SOURCE` điều khiển source/provenance. Mặc định yêu cầu Git tracked source sạch. Chọn `ALLOW_DIRTY_SOURCE=1` rõ ràng nếu chủ động đánh giá code đang sửa; hash source thực tế vẫn được ghi lại.
- `RUN_MODE=observe` thêm đo lường HF ở bên ngoài code gốc. `RUN_MODE=native` gọi `run.main()` gốc và lưu log/config/trạng thái; mode này không xuất predictions/metrics của observer.
- Toàn bộ flags vLLM được truyền qua ở mode native, ví dụ `RUN_MODE=native USE_VLLM=1`. LatentMAS vLLM gốc bật thêm HF model tại `DEVICE2`; cấp GPU tương ứng qua `--gres`. Backend vLLM chưa được smoke test trên GPU trong lần chuẩn bị script này.
- Các lựa chọn model/task được validate **đúng theo source hiện tại**. Commit này liệt kê Qwen3-4B và Qwen3-14B trong argparse; Qwen3-8B bị từ chối dù README upstream có đề cập. Script không sửa danh sách đó.
- Dtype, top-k kế thừa checkpoint, số agent, nội dung prompt, công thức alignment và các thao tác cache giữ theo upstream. Không thêm biến cấu hình giả cho những thứ source chưa hỗ trợ qua CLI.
- `--split` vẫn giữ hành vi loader gốc; ARC và một số task dùng split hardcode trong `run.py`. `TEXT_MAS_CONTEXT_LENGTH=-1` cũng giữ nguyên phép slice `context[:-1]` của upstream. Batch 1 là cấu hình mốc; tăng batch không sửa logic padding/decode gốc.

Các file hiện tại là launcher/observer bên ngoài. Chưa submit GPU jobs trong quá trình tạo script.
