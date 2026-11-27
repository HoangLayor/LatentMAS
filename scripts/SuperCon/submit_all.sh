#!/bin/bash
set -Eeuo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dry_requested=0
if [[ ${1:-} == --dry-run ]]; then dry_requested=1; shift; fi
if [[ -n ${CONFIG_FILE:-} ]]; then
    CONFIG_FILE=$(realpath "$CONFIG_FILE")
    export CONFIG_FILE
    set -a
    source "$CONFIG_FILE"
    set +a
fi
if (( dry_requested )); then export DRY_RUN=1; fi
case ${DRY_RUN:-0} in
    1|true|TRUE|yes|YES|on|ON) dry_run=1 ;;
    0|false|FALSE|no|NO|off|OFF) dry_run=0 ;;
    *) echo "DRY_RUN phải là 0/1 hoặc true/false" >&2; exit 2 ;;
esac
export LATENTMAS_SCRIPT_DIR="$script_dir"
export RUN_TAG=${RUN_TAG:-repro-$(date -u +%Y%m%dT%H%M%SZ)}
resource_args=(--parsable --export=ALL --partition="${PARTITION:-gpu}" --gres="${GRES:-gpu:1}"
               --cpus-per-task="${CPUS_PER_TASK:-4}" --mem="${MEMORY:-24G}" --time="${TIME_LIMIT:-24:00:00}")
[[ -z ${ACCOUNT:-} ]] || resource_args+=(--account="$ACCOUNT")
[[ -z ${QOS:-} ]] || resource_args+=(--qos="$QOS")
[[ -z ${NODELIST:-} ]] || resource_args+=(--nodelist="$NODELIST")
if (( ! dry_run )); then
    for index in 1 2 3; do
        /bin/bash "$script_dir/train_$index.sh" --dry-run "$@" > /dev/null
    done
fi
for index in 1 2 3; do
    script="$script_dir/train_$index.sh"
    if (( dry_run )); then
        printf '%q ' sbatch "${resource_args[@]}" "$script" "$@"
        printf '\n'
        /bin/bash "$script" --dry-run "$@"
    else
        sbatch "${resource_args[@]}" "$script" "$@"
    fi
done
