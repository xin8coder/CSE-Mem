#!/usr/bin/env bash
set -euo pipefail
PY=/home/cks/ParetoMem/.venv/bin/python
S=/home/cks/csemem_aec/crossing
R=/mnt/data2/cks/csemem-paper-r5-min-lf-20261208

# Archive the 50-GiB-threshold error stubs (never delete)
if [ -d "$R/errors" ]; then
  mv "$R/errors" "$R/errors_50g_resolved_$(date +%s)"
fi
mkdir -p "$R/errors"

systemctl --user reset-failed csemem-r5-minlf-queue-20261208.service 2>/dev/null || true

# Clear resolved blocked_lines in STATUS.json atomically
"$PY" -c "import sys; sys.path.insert(0, '$S'); from r5_common_20261208 import status; status(phase='R5_RUNNING', blocked_lines={})"

systemd-run --user --unit=csemem-r5-minlf-queue-20261208.service \
  --property=Restart=no \
  --property="StandardOutput=append:${R}/logs/queue.log" \
  --property="StandardError=append:${R}/logs/queue.log" \
  --setenv=http_proxy=http://127.0.0.1:17897 \
  --setenv=https_proxy=http://127.0.0.1:17897 \
  --setenv=HTTP_PROXY=http://127.0.0.1:17897 \
  --setenv=HTTPS_PROXY=http://127.0.0.1:17897 \
  --setenv=no_proxy=localhost,127.0.0.1,::1,10.249.191.222 \
  /usr/bin/nice -n 5 "$PY" -I -B -u "$S/r5_runner_20261208.py"

sleep 8
systemctl --user is-active csemem-r5-minlf-queue-20261208.service
"$PY" /home/cks/csemem_aec/claude_handoff/agy/check_r5_live.py
nvidia-smi -i 3,4,5,6 --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
