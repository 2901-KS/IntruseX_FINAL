#!/bin/bash
# ==============================================================================
# run_dataset.sh -- build the blackhole dataset in SHORT RESUMABLE SESSIONS.
#
#   ./run_dataset.sh              one 60-min run (~1 hour), auto-numbered
#   ./run_dataset.sh 4            just run 4
#   ./run_dataset.sh 4 5          runs 4 and 5 (~2 hours)
#   ./run_dataset.sh combine      combine only, run nothing
#
# Nothing runs for 11 hours. Each session does one or two runs, sanity-checks
# them, and re-combines everything accepted so far -- so runs/dataset_all.csv is
# a usable dataset after EVERY session, and a crash costs you one run, not all of
# them. Stop whenever you have enough rows; pick up later with no arguments.
#
# FINAL CAPTURE -- 9 runs x 45 min (~7.1 h wall). run_experiment.py already alternates
# ATTACK periods (stage walk on) with NORMAL periods (walk off, pure S0); this script only
# sets the flags. No new scheduling mechanism exists or is needed.
#
#   warmup 150 s   attack-free lead, NO rows written. The collector freezes its benign
#                  baselines (SRLD/FRM/RFBI) here, so it must stay attack-free or the
#                  baselines leak the label. ~2700 s of written data per run follows.
#
#   attack 300-500 s   LONGER THAN SEVERAL STAGE DWELLS, and that is the whole point.
#                  deactivate() cuts a stage visit off mid-flight, and change 3 set every
#                  dwell minimum to 16 s = 2W precisely so each visit yields at least one
#                  pure window. Short ATTACK periods defeat that. Measured: at 60-140 s,
#                  26.3% of visits truncated and 14.6% under 16 s (zero pure windows);
#                  at 300-500 s, 7.4% and 6.6%. It is also why S3 was under-represented --
#                  S3 has one of the longest dwells, so it was truncated most.
#
#   normal 240-380 s   THE NORMAL/ATTACK RATIO IS WHAT SETS THE ATTACK SHARE. It is the
#                  only lever. Never retune a stage parameter, dwell time, drop rate or
#                  transition probability to move that number -- both of those were
#                  measured and both break the acceptance gates (plan section 10.6).
#
#   Simulated over 5 seeds: 72,900 rows | network_attack 49.0% (48-50% across seeds) |
#   visits truncated 7.4%, under 16 s 6.6% | independent pure windows S1 213 S2 384
#   S3 299 S4 187 (gate >=140) | off-diagonal transition minimum 13, all 25 pairs present
#   (gate >=10).
#
#   Per-run attack share swings 42-56%, so the 40-55% check is on the COMBINED dataset
#   only -- an individual run is never failed on it.
#
#   rate 60-85 pkt/s, drawn per run   -> load must vary so CSP's L/Q inputs mean something
#                                        and natural congestion loss exists to tell
#                                        malicious drops apart from.
#   distinct seed per run, recorded in runs/splits.csv and each manifest.
#   advertisement chatter runs the controller's whole life, warm-up included (change 2).
#
# A run that fails verify_features.py is renamed .REJECTED and left out of the
# combined dataset rather than silently averaged in.
# ==============================================================================
set -u
cd /home/attacker
mkdir -p runs logs

# Production values. Overridable by environment variable ONLY so the script can
# be smoke-tested on short runs; leave them alone for the real dataset.
MINUTES=${MINUTES:-45}                   # ~2700 s of written data per run after the warm-up.
                                        # 9 runs + per-run setup/teardown = ~7.1 h wall.
WARMUP=${WARMUP:-150}                   # attack-free lead; collector freezes baselines here
                                        # (needs to clear the collector's 120s baseline)
INTERVAL=${INTERVAL:-1}                  # collector poll / row stride (s)
AMIN=${AMIN:-300}; AMAX=${AMAX:-500}     # ATTACK period seconds (stage walk on)
NMIN=${NMIN:-240}; NMAX=${NMAX:-380}     # NORMAL period seconds (walk off, pure S0)
# CHANGE 14: RATE is drawn PER RUN from [60,85] (see the loop); this global is only a fallback.
RATE=${RATE:-70}

# CHANGE 14: split by run (never by row) -- runs 1-5 train, 6-7 validation, 8-9 test.
run_split() { if [ "$1" -le 5 ]; then echo train; elif [ "$1" -le 7 ]; then echo val; else echo test; fi; }

# ---------------------------------------------------------------- combine ----
combine() {
  python3 - <<'PYEOF'
import csv, glob
from collections import Counter
files = sorted(f for f in glob.glob('runs/run*.csv') if not f.endswith('.REJECTED'))
if not files:
    print("  no accepted runs yet"); raise SystemExit
hdr, rows = None, []
for f in files:
    rd = csv.DictReader(open(f))
    if hdr is None:
        hdr = rd.fieldnames
    elif rd.fieldnames != hdr:
        print("  SKIP %s: %d columns, expected %d -- collected with older code"
              % (f, len(rd.fieldnames), len(hdr)))
        continue
    got = list(rd)
    if not got:
        print("  SKIP %s: empty" % f); continue
    rows += got
    atk = sum(1 for x in got if x['network_attack'] == '1') / len(got)
    print("  + %-20s %5d rows  run_id %-3s  %2d episodes  %.0f%% attack"
          % (f, len(got), got[0]['run_id'],
             max(int(x['episode']) for x in got), 100 * atk))
out = 'runs/dataset_all.csv'
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=hdr); w.writeheader(); w.writerows(rows)
runs = sorted({x['run_id'] for x in rows}, key=int)
eps = sum(max(int(x['episode']) for x in rows if x['run_id'] == r) for r in runs)
# network_stage = the stage the NETWORK is in; it is the same on all three node rows, so
# this share is the real attack share and no longer diluted by honest rows forced to S0.
sc = Counter(x['network_stage'] for x in rows)
atk = sum(1 for x in rows if x['network_attack'] == '1')
g_rows = [x for x in rows if x['node_role'] == 'attacker']
gsc = Counter(x['node_stage'] for x in g_rows)
print("\n  %s" % out)
print("  %d rows | %d columns | %d runs | ~%d episodes | %.1f%% attack"
      % (len(rows), len(hdr), len(runs), eps, 100 * atk / len(rows)))
print("  network_stage  " + "  ".join("S%s=%d (%.1f%%)" % (k, sc[k], 100 * sc[k] / len(rows))
                                      for k in '01234'))
print("  node_stage (attacker rows only, %d)  " % len(g_rows)
      + "  ".join("%s=%d (%.1f%%)" % (k, gsc[k], 100 * gsc[k] / max(len(g_rows), 1))
                  for k in ['S0', 'S1', 'S2', 'S3', 'S4', 'T'] if gsc[k]))
band = 40.0 <= 100 * atk / len(rows) <= 55.0
print("  attack band 40-55%%: %s" % ("OK" if band else "OUT OF BAND -- see note below"))
if not band:
    print("  (shift the NORMAL/ATTACK ratio -- NMIN,NMAX vs AMIN,AMAX -- and capture more")
    print("   runs. That ratio is the ONLY lever; never retune a stage parameter, dwell")
    print("   time, drop rate or transition probability to move this number.")
    print("   Nothing already captured is wasted, the share is just off target.)")
print("  TRAIN ONLY ON FEATURE_COLUMNS (14 features + IDTI_defined, BCPE_defined).")
print("  Detection head: all rows, target attack_label. Stage head: node_role=='attacker'")
print("  rows only, target node_stage.")
print("  NEVER train on: timestamp, t_rel, run_id, node_id, node_role, block_id,")
print("                  network_stage, network_attack, stage_from, t_in_stage, episode,")
print("                  n_pkts, window_class, coverage, window_majority_stage,")
print("                  share_S0..S4, node_stage, attack_label")
PYEOF
}

if [ "${1:-}" = "combine" ]; then
  echo "---------- combining accepted runs ----------"; combine; exit 0
fi

# ------------------------------------------------------- pick run numbers ----
NEXT=$(ls runs/run*.csv 2>/dev/null | sed 's/.*run0*\([0-9]*\)\.csv/\1/' | sort -n | tail -1)
NEXT=$(( ${NEXT:-0} + 1 ))
FIRST=${1:-$NEXT}
LAST=${2:-$FIRST}
HOURS=$(echo "$FIRST $LAST $MINUTES" | awk '{printf "%.1f", ($2-$1+1)*$3/60}')

LOG=logs/session_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "=============================================================="
echo " session: runs $FIRST..$LAST  |  ${MINUTES} min each  |  ~${HOURS} hours"
echo " per run: warmup ${WARMUP}s then ${MINUTES} min of ATTACK ${AMIN}-${AMAX}s / NORMAL ${NMIN}-${NMAX}s"
echo " rate 60-85 pkt/s per run | split by run: 1-5 train, 6-7 val, 8-9 test"
echo " log: $LOG"
echo "=============================================================="

[ -f runs/splits.csv ] || echo "run_id,seed,rate,split" > runs/splits.csv
for N in $(seq "$FIRST" "$LAST"); do
  ID=$(printf "%02d" "$N")
  OUT="runs/run${ID}.csv"
  echo; echo "---------- run $ID  started $(date '+%H:%M:%S') ----------"

  sudo -n pkill -9 -f "ryu_blackhol[e]" 2>/dev/null
  sudo -n pkill -9 -f "dataset_collecto[r]" 2>/dev/null
  sudo -n mn -c >/dev/null 2>&1
  sleep 2
  rm -f "$OUT"

  # CHANGE 14: distinct, RECORDED seed per run; per-run traffic rate in [60,85]; split by run.
  RUN_SEED=$(( 1000 + N ))
  RUN_RATE=$(( 60 + (RUN_SEED % 26) ))
  SPLIT=$(run_split "$N")
  echo "  [run $ID] seed=$RUN_SEED rate=$RUN_RATE split=$SPLIT"
  echo "$N,$RUN_SEED,$RUN_RATE,$SPLIT" >> runs/splits.csv

  export LRBH_SEED=$RUN_SEED                 # seeds the controller's stage walk (change 14)
  ./ryu_env/bin/ryu-manager ./ryu_blackhole.py > "logs/ryu_run${ID}.log" 2>&1 &
  RYU=$!
  UP=0
  for i in $(seq 1 30); do
    curl -s -o /dev/null http://127.0.0.1:8080/blackhole/status 2>/dev/null && { UP=1; break; }
    sleep 1
  done
  if [ "$UP" -ne 1 ]; then
    echo "  [run $ID] FAILED: Ryu never came up -- skipping"
    kill $RYU 2>/dev/null; wait $RYU 2>/dev/null; sudo -n mn -c >/dev/null 2>&1
    continue
  fi

  sudo -n python3 run_experiment.py --minutes "$MINUTES" --rate "$RUN_RATE" \
       --interval "$INTERVAL" --run-id "$N" --warmup "$WARMUP" --out "$OUT" \
       --nmin "$NMIN" --nmax "$NMAX" --amin "$AMIN" --amax "$AMAX" \
       --seed "$RUN_SEED" --base-loss 0.03 \
       > "logs/exp_run${ID}.log" 2>&1
  EXP_RC=$?
  echo "  [run $ID] experiment exit=$EXP_RC  ended $(date '+%H:%M:%S')"

  kill $RYU 2>/dev/null; wait $RYU 2>/dev/null
  sudo -n mn -c >/dev/null 2>&1

  # ---- sanity check: a broken run is rejected, not silently averaged in. Reuse
  #      verify_features.py (the single source of the LRBH directional checks) so the
  #      logic is not duplicated here. It exits non-zero if the run does not behave. ----
  if [ ! -s "$OUT" ] || [ "$(wc -l < "$OUT")" -lt 300 ]; then
    echo "  [check] FAIL: too few rows"; false
  else
    python3 verify_features.py "$OUT"
  fi

  if [ $? -ne 0 ]; then
    echo "  [run $ID] REJECTED -> ${OUT}.REJECTED (kept for inspection, excluded from the dataset)"
    mv -f "$OUT" "${OUT}.REJECTED" 2>/dev/null
  else
    echo "  [run $ID] accepted: $(( $(wc -l < "$OUT") - 1 )) rows, finished $(date '+%H:%M:%S')"
  fi
done

echo; echo "---------- combining accepted runs ----------"; combine
echo
echo "=============================================================="
echo " session done $(date '+%H:%M:%S')."
echo " next session:  ./run_dataset.sh          (auto-numbers the next run)"
echo "=============================================================="
