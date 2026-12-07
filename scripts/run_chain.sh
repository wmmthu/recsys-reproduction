#!/usr/bin/env bash
# Wait for the retrieval queue (given PID) to finish, then run ranking, then rerank. Fully unattended.
# Usage: nohup bash scripts/run_chain.sh <retrieval_pid> > outputs/logs/run_chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PID=${1:-}
if [[ -n $PID ]]; then
  echo "=== $(date +%H:%M:%S) waiting for retrieval pid $PID"
  while kill -0 "$PID" 2>/dev/null; do sleep 60; done
fi
echo "=== $(date +%H:%M:%S) retrieval done -> ranking"
bash scripts/run_all.sh ranking
echo "=== $(date +%H:%M:%S) ranking done -> rerank"
bash scripts/run_all.sh rerank
echo "=== $(date +%H:%M:%S) ALL TRACKS DONE"
python3 scripts/make_results.py
