#!/usr/bin/env bash
set -euo pipefail
PY=/home/cks/ParetoMem/.venv/bin/python
S=/home/cks/csemem_aec/crossing
R=/mnt/data2/cks/csemem-paper-r5-min-lf-20261208

$PY -I -B -u "$S/r5_common_20261208.py"
$PY -I -B -u "$S/r5_report_20261208.py" --prepare

mkdir -p "$R/logs" "$R/serving"

# Launch pool, encoder, gate, finalizer, queue with healthy 17897 proxy
systemd-run --user --unit=csemem-r5-minlf-pool-20261208.service \
  --property=Restart=no --property=StandardOutput=append:"$R/logs/pool.log" --property=StandardError=append:"$R/logs/pool.log" \
  /usr/bin/nice -n 5 "$PY" -I -B -u "$S/r5_serving_20261208.py" pool

systemd-run --user --unit=csemem-r5-minlf-encoder-20261208.service \
  --property=Restart=no --property=StandardOutput=append:"$R/logs/encoder.log" --property=StandardError=append:"$R/logs/encoder.log" \
  /usr/bin/nice -n 5 "$PY" -I -B -u "$S/r5_serving_20261208.py" encoder

systemd-run --user --unit=csemem-r5-minlf-gate-20261208.service \
  --property=Restart=no --property=StandardOutput=append:"$R/logs/gate.log" --property=StandardError=append:"$R/logs/gate.log" \
  /usr/bin/nice -n 5 "$PY" -I -B -u "$S/r5_serving_20261208.py" gate

systemd-run --user --unit=csemem-r5-minlf-finalize-20261208.service \
  --property=Restart=no --property=StandardOutput=append:"$R/logs/finalize.log" --property=StandardError=append:"$R/logs/finalize.log" \
  /usr/bin/nice -n 10 "$PY" -I -B -u "$S/r5_finalize_20261208.py"

systemd-run --user --unit=csemem-r5-minlf-queue-20261208.service \
  --property=Restart=no --property=StandardOutput=append:"$R/logs/queue.log" --property=StandardError=append:"$R/logs/queue.log" \
  --setenv=http_proxy=http://127.0.0.1:17897 \
  --setenv=https_proxy=http://127.0.0.1:17897 \
  --setenv=HTTP_PROXY=http://127.0.0.1:17897 \
  --setenv=HTTPS_PROXY=http://127.0.0.1:17897 \
  --setenv=no_proxy=localhost,127.0.0.1,::1,10.249.191.222 \
  /usr/bin/nice -n 5 "$PY" -I -B -u "$S/r5_runner_20261208.py"

# Install 5-min root-disk/liveness watch timer (20 GiB floor)
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/csemem-r5-minlf-watch-20261208.service <<EOF
[Unit]
Description=Read-only R5 liveness and root-disk pause guard

[Service]
Type=oneshot
ExecStart=$PY -I -B -u $S/r5_watch_20261208.py
EOF
cat > ~/.config/systemd/user/csemem-r5-minlf-watch-20261208.timer <<EOF
[Unit]
Description=R5 root disk threshold and exact-unit liveness guard

[Timer]
OnBootSec=2min
OnUnitActiveSec=5min
Unit=csemem-r5-minlf-watch-20261208.service

[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now csemem-r5-minlf-watch-20261208.timer

sleep 3
systemctl --user list-units --all 'csemem-r5-*' --no-pager
