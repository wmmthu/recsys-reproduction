#!/usr/bin/env bash
# Sequential job runner (CPU box: 1 job at a time, all threads -> less memory-bandwidth contention than
# several smaller jobs). Usage: bash scripts/run_all.sh <track>   where track in {retrieval,ranking,rerank}
set -u
cd "$(dirname "$0")/.."
export THREADS=${THREADS:-4}
mkdir -p outputs/logs
run() {  # run <logname> <command...>
  local name=$1; shift
  if [[ -f results/$TRACK/$name.done ]]; then echo "skip $name (done)"; return; fi
  echo "=== $(date +%H:%M:%S) START $name"
  "$@" > outputs/logs/$name.log 2>&1 && touch results/$TRACK/$name.done && echo "=== $(date +%H:%M:%S) OK $name" \
    || echo "=== $(date +%H:%M:%S) FAIL $name (see outputs/logs/$name.log)"
}

TRACK=$1
R="python3 scripts/run_retrieval.py"
K="python3 scripts/run_ranking.py"
P="python3 scripts/run_rerank.py"
mkdir -p results/$TRACK

if [[ $TRACK == retrieval ]]; then
  for d in ml-1m beauty kuairand; do
    run ret_${d}_two_tower   $R --dataset $d --model two_tower --set max_epochs=40 patience=4
  done
  for d in ml-1m beauty kuairand; do
    run ret_${d}_sasrec      $R --dataset $d --model sasrec     --set max_epochs=100 patience=3
  done
  for d in ml-1m beauty kuairand; do
    run ret_${d}_sasrec_bce  $R --dataset $d --model sasrec_bce --set max_epochs=100 patience=3
  done
  for d in ml-1m beauty kuairand; do
    run ret_${d}_hstu        $R --dataset $d --model hstu       --set max_epochs=100 patience=3
  done
  for d in ml-1m beauty kuairand; do
    run ret_${d}_tiger       $R --dataset $d --model tiger
  done

elif [[ $TRACK == ranking ]]; then
  for d in kuairand ml-1m; do
    run rank_${d}_din     $K --dataset $d --model din
    run rank_${d}_dcn_din $K --dataset $d --model dcn_din
    run rank_${d}_sasrec  $K --dataset $d --model sasrec
    run rank_${d}_hstu    $K --dataset $d --model hstu
    run rank_${d}_onetrans $K --dataset $d --model onetrans
  done

elif [[ $TRACK == rerank ]]; then
  for d in kuairand ml-1m; do
    for m in mmr dpp dlcm prm seq2slate onetrans_gsr; do
      run rerank_${d}_${m} $P --dataset $d --model $m
    done
  done
fi
echo "=== $(date +%H:%M:%S) ALL DONE for $TRACK"
