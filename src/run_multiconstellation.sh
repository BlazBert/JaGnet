#!/usr/bin/env bash
# Table IX: GPS, Galileo and BeiDou satellites as graph nodes, with the constellation one-hot and the used-in-fix flag
# (NAV-SAT svUsed, NMEA GSA) as extra satellite features. --epoch-gnss G keeps exactly the epochs and windows of the GPS-only
# runs in results/final and results/routes, which check_same_windows.py verifies before training. Table IX compares the
# reports of the GPS-only folders with those of results/final_gec and results/routes_gec.
#
# Run from the repository root (expects data/ and the GPS-only runs in results/final and results/routes):
#   mkdir -p logs && W=48 nohup bash src/run_multiconstellation.sh > logs/multiconstellation.log 2>&1 &
# Resumable: finished jobs are cached, rerun the script to continue.
set -u
W=${W:-48}
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="python3 $HERE/jagnet.py"
export CUDA_VISIBLE_DEVICES=
mkdir -p logs
step() { echo "[$(date '+%F %T')] $*"; }

step "prep static (GPS, Galileo, BeiDou)"
$PY prep --data-root data --out results/final_gec --gnss GEC --sat-extra sys,used --epoch-gnss G --workers "$W" > logs/gec_prep_static.log 2>&1
step "prep routes (GPS, Galileo, BeiDou)"
$PY prep --mode route --data-root data --out results/routes_gec --gnss GEC --sat-extra sys,used --epoch-gnss G --workers "$W" > logs/gec_prep_routes.log 2>&1

step "check: same epochs and windows as the GPS-only runs"
python3 "$HERE/check_same_windows.py" results/final/cache.pkl results/final_gec/cache.pkl || { echo "static caches differ -> stop"; exit 1; }
python3 "$HERE/check_same_windows.py" results/routes/cache.pkl results/routes_gec/cache.pkl || { echo "route caches differ -> stop"; exit 1; }

step "1/2 routes: JaGNet and Set Transformer + LSTM"
$PY run --out results/routes_gec --device cpu --workers "$W" --seeds 10 --cor-rec latlon+motion --bs-pooled 16 --models multi,base2_tst > logs/gec_routes.log 2>&1
step "2/2 static: JaGNet and Set Transformer + LSTM"
$PY run --out results/final_gec --device cpu --workers "$W" --seeds 10 --cor-rec none --bs-pooled 16 --models multi,base2_tst > logs/gec_static.log 2>&1

step "reports"
$PY report --out results/routes_gec > logs/gec_report_routes.log 2>&1
$PY report --out results/final_gec > logs/gec_report_static.log 2>&1
step "done"
