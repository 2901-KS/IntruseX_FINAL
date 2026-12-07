#!/usr/bin/env python3
"""Autonomous LRBH experiment: build the net, run variable traffic + the feature
collector, and drive the attack. Ryu must already be running.

The attacker's STAGE machine lives in the controller (a weighted free walk over S0..S4).
This orchestrator only decides WHEN the walk is running: it holds an attack-free warm-up
first (so the collector can freeze its benign baselines on clean normal traffic), then
alternates ATTACK periods (walk active -- the controller moves S1..S4, and may dip back
to S0 on its own) with NORMAL periods (walk off -- pure S0). The per-row label comes from
the controller's stage, not from here.
"""
import time, json, random, subprocess, os, argparse
import urllib.request
from topology import build_net
from mininet.log import setLogLevel

RYU = "http://127.0.0.1:8080"

# Seconds of our attack-free lead reserved AFTER the collector has frozen its baselines,
# so a slow start or a clock skew can never let the attack begin before freezing.
WARMUP_MARGIN = 10


def rest(m, ep):
    req = urllib.request.Request(RYU + ep, method=m)
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def _get_qdrop():
    """Per-node cumulative queue-drop totals (CDDI's Q signal) from /stats/full, which
    does NOT drain the per-packet log (unlike /stats/packets, which the collector owns).
    Returns None on any error. Used only to eyeball whether Q ever moves."""
    try:
        s = rest('GET', '/stats/full')
        rd = s.get('per_switch_rx_dropped', {}) or {}
        td = s.get('per_switch_tx_dropped', {}) or {}
        return {n: int(rd.get(n, 0)) + int(td.get(n, 0)) for n in ('7', '8', '9')}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=10)
    ap.add_argument('--out', default='/home/attacker/lrbh_features.csv')
    ap.add_argument('--interval', type=float, default=1.0)
    # 70 pkt/s offered is the measured ceiling: above it the pipeline saturates (100
    # offered delivered only 11% more than 70), below it the shape features starve.
    # At 70 the monitored nodes log ~45 pkt/s each with inter-packet timing still
    # faithful -- coefficient of variation stayed ~1.2-1.4 with zero duplicate
    # timestamps, so IDTI and MSB are measuring the network and not the controller.
    ap.add_argument('--rate', type=float, default=70.0)          # baseline mean pkt/s
    ap.add_argument('--warmup', type=int, default=150)           # attack-free settling (>=150, plan);
    # must exceed the collector's baseline window (120s) by WARMUP_MARGIN, and the benign
    # advertisement chatter (change 2) still runs throughout it (kept as audit-only).
    ap.add_argument('--nmin', type=int, default=20); ap.add_argument('--nmax', type=int, default=40)
    ap.add_argument('--amin', type=int, default=40); ap.add_argument('--amax', type=int, default=80)
    ap.add_argument('--run-id', type=int, default=1)
    # CHANGE 14: per-run seed (matches LRBH_SEED used to launch the controller) and metadata
    # passed through to the collector's manifest. base-loss is recorded only (the controller
    # uses its own BASE_LOSS constant = 0.03).
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--base-loss', type=float, default=0.03)
    ap.add_argument('--max-rows', type=int, default=0)          # stop the collector after N rows
    ap.add_argument('--sweep', action='store_true',
                    help='trial mode: force S1->S2->S3->S4 in order (guarantees every stage)')
    ap.add_argument('--sweep-hold', type=int, default=24)       # seconds to hold each swept stage
    ap.add_argument('--sweep-cycles', type=int, default=1)
    a = ap.parse_args()
    if a.seed is not None:
        random.seed(a.seed)          # reproducible attack/normal scheduling
    setLogLevel('warning')
    if os.path.exists(a.out):
        os.remove(a.out)

    print("[exp] building network...", flush=True)
    net, src, dst = build_net()
    dst_ip = dst.IP()
    gen = sink = coll = None
    try:
        for _ in range(30):
            if len(rest('GET', '/blackhole/status').get('switches_connected', [])) >= 9:
                break
            time.sleep(1)
        rest('POST', '/blackhole/deactivate')
        sink = dst.popen(['python3', 'sink.py'])
        gen  = src.popen(['python3', 'gen_traffic.py', dst_ip, str(a.rate)])
        # The collector freezes its benign baselines after ITS OWN warm-up. That must
        # finish strictly INSIDE our attack-free lead, or the baselines are frozen on
        # attack traffic and the label leaks into SRLD/NFD/CDDI. Derive it from our own
        # lead (minus a margin) so the two can never be configured apart.
        coll_warmup = max(a.warmup - WARMUP_MARGIN, 5)
        if a.warmup <= WARMUP_MARGIN:
            print("[exp] WARNING: --warmup %ds is short; baselines get only %ds of clean "
                  "traffic and SRLD/NFD/CDDI baselines will be noisy" % (a.warmup, coll_warmup),
                  flush=True)
        coll_cmd = ['python3', 'dataset_collector.py', '--output', a.out,
                    '--interval', str(a.interval), '--run-id', str(a.run_id),
                    '--warmup', str(coll_warmup), '--rate', str(a.rate),
                    '--base-loss', str(a.base_loss)]
        if a.seed is not None:
            coll_cmd += ['--seed', str(a.seed)]        # change 14: recorded in the manifest
        if a.max_rows:
            coll_cmd += ['--max-rows', str(a.max_rows)]
        coll = subprocess.Popen(coll_cmd)
        time.sleep(2)

        start = time.time()
        end = start + a.minutes * 60
        # attack-free warm-up: baselines are frozen here on clean normal traffic
        print("[sched] %6.0fs WARM-UP %ds (attack-free)" % (0, a.warmup), flush=True)
        t = 0
        while t < a.warmup and time.time() < end and coll.poll() is None:
            time.sleep(2); t += 2

        def hold(seconds, tag):
            print("[sched] %6.0fs %s" % (time.time() - start, tag), flush=True)
            e = time.time() + seconds
            while time.time() < e and time.time() < end and coll.poll() is None:
                q = _get_qdrop()                       # verify CDDI's Q input actually moves
                if q is not None:
                    print("        qdrop H/G/I = %s" % q, flush=True)
                time.sleep(4)

        if a.sweep:
            # Trial: force every stage in order so a short capture contains S0..S4.
            for c in range(a.sweep_cycles):
                for s in (1, 2, 3, 4):
                    rest('POST', '/blackhole/set_stage/%d' % s)
                    hold(a.sweep_hold, "STAGE S%d (forced, hold %ds)" % (s, a.sweep_hold))
                rest('POST', '/blackhole/deactivate')
                hold(a.nmin, "NORMAL S0")
        else:
            attack = True
            while time.time() < end and coll.poll() is None:
                if attack:
                    dur = random.randint(a.amin, a.amax)
                    rest('POST', '/blackhole/activate')
                    print("[sched] %6.0fs ATTACK %ds (stage walk on)" % (time.time() - start, dur), flush=True)
                else:
                    dur = random.randint(a.nmin, a.nmax)
                    rest('POST', '/blackhole/deactivate')
                    print("[sched] %6.0fs NORMAL %ds" % (time.time() - start, dur), flush=True)
                t = 0
                while t < dur and time.time() < end and coll.poll() is None:
                    time.sleep(2); t += 2
                attack = not attack
        rest('POST', '/blackhole/deactivate')
        if coll.poll() is None:
            time.sleep(2)
        print("[exp] finished", flush=True)
    finally:
        for pr in (coll, gen, sink):
            try:
                if pr: pr.terminate()
            except Exception:
                pass
        time.sleep(1)
        net.stop()


if __name__ == '__main__':
    main()
