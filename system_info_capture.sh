#!/bin/sh

ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
OUT="/utility/results/utility_system_metrics_$ts.csv"
mkdir -p /utility/results/
# header if missing
if [ ! -f "$OUT" ]; then
  echo "timestamp,container,cpu_perc,mem_usage,mem_limit,mem_perc,net_io,block_io,pids" > "$OUT"
fi
while true; do
  ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  docker stats --no-stream --format '{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}},{{.NetIO}},{{.BlockIO}},{{.PIDs}}' \
  | while IFS= read -r line; do
      echo "$ts,$line" | tee -a "$OUT"
    done
  sleep ${SCRAPE_INTERVAL:-5}
done