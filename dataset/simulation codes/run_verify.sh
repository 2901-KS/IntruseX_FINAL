#!/bin/bash
# LRBH capture + verify. Starts Ryu, runs a short experiment that produces the feature
# CSV, then verifies it. Leaves no lingering process.
#   ./run_verify.sh [max_rows] [out.csv]
cd /home/attacker
MAXROWS=${1:-100}
OUT=${2:-/home/attacker/lrbh_features.csv}
sudo -n pkill -9 -f "ryu_blackhole|run_experiment|gen_traffic|sink.py|dataset_collector|smoke_test" 2>/dev/null
sudo -n mn -c >/dev/null 2>&1
sleep 1
./ryu_env/bin/ryu-manager ./ryu_blackhole.py > /home/attacker/ryu_verify.log 2>&1 &
RYU=$!
cleanup(){ kill $RYU 2>/dev/null; wait $RYU 2>/dev/null; sudo -n mn -c >/dev/null 2>&1; }
trap cleanup EXIT
for i in $(seq 1 25); do
  curl -s -o /dev/null http://127.0.0.1:8080/blackhole/status 2>/dev/null && { echo "[run] Ryu up (${i}s)"; break; }
  sleep 1
done
echo "[run] capturing up to ${MAXROWS} rows -> ${OUT}"
sudo -n python3 run_experiment.py --minutes 6 --rate 70 --interval 1 --warmup 70 \
     --nmin 12 --nmax 20 --amin 22 --amax 36 --run-id 1 --max-rows "${MAXROWS}" --out "${OUT}" 2>&1 | tail -n 30
echo "[run] rows: $(( $(wc -l < "${OUT}") - 1 ))"
echo "[run] === verification ==="
python3 verify_features.py "${OUT}"
echo "VERIFY_DONE"
