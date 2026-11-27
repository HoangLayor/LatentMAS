#!/bin/bash -l
set -e -o pipefail
ROOT=/home/hoangu/latentmas-repro-4803113
exec 9>"$ROOT/watcher.lock"
flock -n 9 || exit 0
if [ -f "$ROOT/DONE" ] || [ -f "$ROOT/FAILED" ] || [ -f "$ROOT/STOP" ] || [ -f "$ROOT/JOB_NOT_IN_QUEUE" ]; then exit 0; fi
stamp() { date -u +%FT%TZ; }
if ! state=$(squeue -h -j 4803113 -o '%T %R' 2>"$ROOT/squeue-error.log"); then
    printf '%s Scheduler query failed; retry in one hour.\n' "$(stamp)" >> "$ROOT/watcher.log"
    exit 0
fi
printf '%s %s\n' "$(stamp)" "$state" >> "$ROOT/watcher.log"
if [ -z "$state" ]; then
    printf '%s Job no longer in queue; manual review needed.\n' "$(stamp)" >> "$ROOT/watcher.log"
    stamp > "$ROOT/JOB_NOT_IN_QUEUE"
    exit 0
fi
case "$state" in
    RUNNING*) ;;
    *) exit 0 ;;
esac
if [ ! -f "$ROOT/READY" ]; then
    printf '%s Allocation ready, preparation still running.\n' "$(stamp)" >> "$ROOT/watcher.log"
    exit 0
fi
# Non-interactive equivalent of attaching with srun --jobid=4803113 --pty bash.
# Keep the lock throughout the evaluation so hourly checks cannot launch duplicates.
printf '%s Attaching allocation and launching frozen evaluation.\n' "$(stamp)" >> "$ROOT/watcher.log"
set +e
srun --jobid=4803113 --overlap --immediate=30 --ntasks=1 --cpus-per-task=4 /bin/bash -l "$ROOT/run_on_node.sh" >> "$ROOT/launcher.log" 2>&1
rc=$?
set -e
printf '%s srun finished with exit code %s.\n' "$(stamp)" "$rc" >> "$ROOT/watcher.log"
if [ "$rc" -ne 0 ] && [ -f "$ROOT/STARTED" ]; then stamp > "$ROOT/FAILED"; fi
