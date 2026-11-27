#!/usr/bin/env bash
set -eu
if [[ -f "$RUN_DIR/config.json" ]]; then
  python3 "$SCRIPT_DIR/report.py" --run-dir "$RUN_DIR"
else
  printf '# Pilot nén KV-cache\n\nJob GPU kết thúc trước khi tạo config.json. Xem log Slurm trong submission/.\n' > "$RUN_DIR/REPORT_VI.md"
fi
