#!/bin/bash
set -Eeuo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
default_method=${1:?Missing default method}
shift
dry_requested=0
if [[ ${1:-} == --dry-run ]]; then dry_requested=1; shift; fi
if [[ ${1:-} == -- ]]; then shift; fi
if [[ -n ${CONFIG_FILE:-} ]]; then
    [[ -f $CONFIG_FILE ]] || { echo "Không tìm thấy CONFIG_FILE=$CONFIG_FILE" >&2; exit 2; }
    # CONFIG_FILE is a user-owned Bash configuration, not model-generated data.
    set -a
    source "$CONFIG_FILE"
    set +a
fi
if (( dry_requested )); then export DRY_RUN=1; fi

: "${SOURCE_DIR:=/home/hoangu/latentmas-repro-4868195/upstream}"
: "${RUN_MODE:=observe}"
: "${DRY_RUN:=0}"
: "${ALLOW_DIRTY_SOURCE:=0}"
: "${EXPECTED_COMMIT:=}"
: "${MODEL_NAME:=Qwen/Qwen3-4B}"
: "${TASK:=arc_challenge}"
: "${SPLIT:=test}"
: "${PROMPT:=sequential}"
: "${MAX_SAMPLES:=256}"
: "${GENERATE_BS:=1}"
: "${MAX_NEW_TOKENS:=2048}"
: "${LATENT_STEPS:=40}"
: "${TEMPERATURE:=0.6}"
: "${TOP_P:=0.95}"
: "${SEED:=42}"
: "${DEVICE:=cuda}"
: "${TEXT_MAS_CONTEXT_LENGTH:=-1}"
: "${THINK:=0}"
: "${USE_VLLM:=0}"
: "${ENABLE_PREFIX_CACHING:=0}"
: "${USE_SECOND_HF_MODEL:=0}"
: "${DEVICE2:=cuda:1}"
: "${TENSOR_PARALLEL_SIZE:=1}"
: "${GPU_MEMORY_UTILIZATION:=0.9}"
if [[ $default_method == latent_mas ]]; then
    : "${LATENT_SPACE_REALIGN:=1}"
else
    : "${LATENT_SPACE_REALIGN:=0}"
fi

is_true() {
    case ${1,,} in
        1|true|yes|on) return 0 ;;
        0|false|no|off) return 1 ;;
        *) echo "Boolean không hợp lệ: $1 (dùng 0/1 hoặc true/false)" >&2; exit 2 ;;
    esac
}
args=(--method "$default_method" --model_name "$MODEL_NAME" --task "$TASK" --split "$SPLIT"
      --prompt "$PROMPT" --max_samples "$MAX_SAMPLES" --generate_bs "$GENERATE_BS"
      --max_new_tokens "$MAX_NEW_TOKENS" --latent_steps "$LATENT_STEPS"
      --temperature "$TEMPERATURE" --top_p "$TOP_P" --seed "$SEED" --device "$DEVICE"
      --text_mas_context_length "$TEXT_MAS_CONTEXT_LENGTH" --device2 "$DEVICE2"
      --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION")
is_true "$THINK" && args+=(--think)
is_true "$LATENT_SPACE_REALIGN" && args+=(--latent_space_realign)
is_true "$USE_VLLM" && args+=(--use_vllm)
is_true "$ENABLE_PREFIX_CACHING" && args+=(--enable_prefix_caching)
is_true "$USE_SECOND_HF_MODEL" && args+=(--use_second_HF_model)
# Exact original CLI arguments after the script take precedence over scalar defaults.
args+=("$@")
runner=("$script_dir/job_runner.py" --source-dir "$SOURCE_DIR" --mode "$RUN_MODE")
is_true "$ALLOW_DIRTY_SOURCE" && runner+=(--allow-dirty-source)
[[ -z $EXPECTED_COMMIT ]] || runner+=(--expected-commit "$EXPECTED_COMMIT")

plan_python=${PLAN_PYTHON:-python3}
for argument in "$@"; do
    if [[ $argument == --help || $argument == -h ]]; then
        exec "$plan_python" "${runner[@]}" --plan -- "${args[@]}"
    fi
done
plan_json=$("$plan_python" "${runner[@]}" --plan -- "${args[@]}")
run_dir=$("$plan_python" -c 'import json,sys; print(json.load(sys.stdin)["run_dir"])' <<< "$plan_json")
method=$("$plan_python" -c 'import json,sys; print(json.load(sys.stdin)["method"])' <<< "$plan_json")
export RUN_DIR="$run_dir"
if is_true "$DRY_RUN"; then
    echo "$plan_json"
    printf '\nUpstream command: '
    printf '%q ' python run.py "${args[@]}"
    printf '\nOutput: %s/results/%s\n' "$run_dir" "$method"
    exit 0
fi

output="$run_dir/results/$method"
mkdir -p "$run_dir/results"
mkdir "$output" || { echo "Thư mục method đã tồn tại: $output. Chọn RUN_DIR/RUN_TAG mới." >&2; exit 2; }
child_pid=''
on_exit() {
    exit_code=$?
    if (( exit_code != 0 )); then
        date -u +%FT%TZ > "$output/FAILED"
        echo "FAILED (exit $exit_code): $output/run.log" >&2
    fi
}
on_signal() {
    if [[ -n $child_pid ]]; then kill -TERM "$child_pid" 2>/dev/null || true; wait "$child_pid" 2>/dev/null || true; fi
    exit 143
}
trap on_exit EXIT
trap on_signal TERM INT

if is_true "${LOAD_ANACONDA:-1}"; then
    set +u
    if ! type module >/dev/null 2>&1; then source /etc/profile; fi
    module load "${ANACONDA_MODULE:-Anaconda3}"
    source activate "${CONDA_ENV:-base}"
    set -u
fi
venv_dir=${VENV_DIR-/scratch/hoangu/latentmas-repro-4803113/venv}
if [[ -n $venv_dir ]]; then
    set +u
    source "$venv_dir/bin/activate"
    set -u
fi
python_bin=${PYTHON_BIN:-python}
export HF_HOME=${HF_HOME:-/scratch/hoangu/latentmas-repro-4803113/hf}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export PYTHONUNBUFFERED=1 MPLBACKEND=${MPLBACKEND:-Agg}
export PYTHONHASHSEED
PYTHONHASHSEED=$("$plan_python" -c 'import json,sys; print(json.load(sys.stdin)["arguments"]["seed"])' <<< "$plan_json")
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}
"$python_bin" -m pip freeze > "$output/environment.txt"
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi > "$output/gpu.txt"; fi
echo "Method: $method | RUN_DIR: $run_dir | log: $output/run.log"
"$python_bin" "${runner[@]}" -- "${args[@]}" > "$output/run.log" 2>&1 &
child_pid=$!
wait "$child_pid"
child_pid=''
echo "DONE: $output"
