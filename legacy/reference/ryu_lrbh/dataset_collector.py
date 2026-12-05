#!/usr/bin/env python3
"""dataset_collector.py -- build the LRBH feature dataset.

It polls the controller's /stats/packets endpoint once per interval. That endpoint
DRAINS the per-packet forward/drop log for the three monitored forwarding nodes
H(s7), G(s8), I(s9), and also returns the current stage (ground truth), the route
state R_t, the per-node advertisement counts A_t, and the per-node queue-drop signal
Q_t. Each drained packet is tagged with the interval's L_t (arrival rate), Q_t, R_t
and A_t, then appended to a rolling per-node window. Every interval the 14 behavioural
features are computed over that window FOR EACH NODE, and one CSV row per node is
written.

WHY PER NODE (not one aggregate): every feature in feature_extractor.py is defined on a
SINGLE node's forward/drop stream, so each forwarding node is screened independently.
G is the attacker (its rows carry the stage label S1..S4, and S0 when it lies low);
H and I are honest, so their rows are the normal-class reference (stage 0, label 0).

The three benign reference distributions SRLD/FRM/RFBI compare against are frozen, per
node, from the attack-free warm-up -- never updated afterwards, so they cannot leak the
label.
"""
import json, time, csv, argparse, os
import urllib.request, urllib.error
from collections import deque, Counter

import feature_extractor as fx

RYU_API = "http://127.0.0.1:8080"
DEFAULT_INTERVAL = 1.0
DEFAULT_OUTPUT = "lrbh_features.csv"

# Rolling window (seconds) the features are computed over each interval, and the
# attack-free warm-up used to freeze the benign baselines. A row is only written once
# warm-up is done and the window holds at least MIN_PKTS packets.
ROLL_SEC = 20.0
WARMUP_SEC = 15.0
MIN_PKTS = 40

NODES = {7: 'H', 8: 'G', 9: 'I'}          # dpid -> short name
ATTACKER_DPID = 8                          # G

FEATURES = list(fx.FEATURE_ORDER)          # the 14, in order
# never-train columns are bookkeeping / ground truth
BOOK = ['timestamp', 't_rel', 'run_id', 'node_id', 'is_attacker', 'net_stage',
        'stage_from', 't_in_stage', 'episode', 'n_pkts', 'window_pure']
CSV_COLUMNS = BOOK + ['stage', 'label'] + FEATURES


def _get(ep):
    try:
        req = urllib.request.Request(RYU_API + ep, method='GET')
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError):
        return {}


class NodeState:
    """Rolling per-packet window for one node, plus its frozen benign baselines."""
    def __init__(self):
        # each entry: (t, forwarded, A, L, Q, R, net_stage)
        self.win = deque()
        # warm-up accumulators (per-packet forwarded / attraction, for the baselines)
        self.warm_fwd = []
        self.warm_att = []
        self.base_run = None          # Q_R : suppression run-length histogram
        self.base_rec = None          # P0(T_R) : recovery-duration histogram
        self.base_joint = None        # P0(A,F) : attraction-forwarding joint

    def add(self, entry):
        self.win.append(entry)

    def trim(self, now):
        while self.win and now - self.win[0][0] > ROLL_SEC:
            self.win.popleft()

    def freeze_baselines(self):
        drops = fx.drop_indicators(self.warm_fwd)
        self.base_run = fx.run_length_histogram(drops)
        self.base_rec = fx.recovery_duration_histogram(drops)
        self.base_joint = fx.attraction_forwarding_histogram(self.warm_att, self.warm_fwd)
        self.warm_fwd = self.warm_att = None      # release


def compute_features(ns):
    """The 14 features over one node's current rolling window."""
    win = list(ns.win)
    t   = [e[0] for e in win]
    F   = [e[1] for e in win]
    A   = [e[2] for e in win]
    L   = [e[3] for e in win]
    Q   = [e[4] for e in win]
    R   = [e[5] for e in win]
    D   = fx.drop_indicators(F)
    return {
        'CFSI': fx.conditional_forwarding_survival(F),
        'FTER': fx.forwarding_transition_entropy_rate(F),
        'DSPI': fx.drop_state_persistence(D),
        'SRLD': fx.suppression_run_length_divergence(D, ns.base_run),
        'IDTI': fx.inter_drop_irregularity(D, t),
        'MSB':  fx.multiscale_suppression_burstiness(D, t),
        'BMC':  fx.behavioural_memory_coefficient(D),
        'RFBI': fx.route_forwarding_inconsistency(A, F, ns.base_joint),
        'CSP':  fx.conditional_suppression_propensity(D, L, Q, R),
        'BCPE': fx.behavioural_change_point_energy(F),
        'SRH':  fx.state_residence_hazard(F),
        'TEP':  fx.transition_entropy_production(F),
        'FRM':  fx.forwarding_recovery_memory(D, ns.base_rec),
        'MLTD': fx.multilag_transition_dependency(F),
    }


class Collector:
    def __init__(self):
        self.nodes = {d: NodeState() for d in NODES}
        self.prev_adv = {d: 0 for d in NODES}       # to delta the per-node A_t counts
        self.prev_q = {d: 0 for d in NODES}         # to delta the per-node Q_t drops
        self.baselines_frozen = False
        self.t_start = None                          # wall clock of first poll
        self.t0_written = None                       # t_rel origin (first written row)

    def poll_once(self):
        s = _get('/stats/packets')
        if not s:
            return None
        now = s.get('now', time.time())
        if self.t_start is None:
            self.t_start = now
        net_stage = int(s.get('stage', 0))
        stage_from = int(s.get('stage_from', 0))
        stage_since = float(s.get('stage_since', now))
        episode = int(s.get('episode', 0))
        route_g = 1 if s.get('h_route_next') == 'G' else 0
        adv = {int(k): int(v) for k, v in (s.get('adv_by_node') or {}).items()}
        qd  = {int(k): int(v) for k, v in (s.get('qdrop') or {}).items()}
        pkts = {int(k): v for k, v in (s.get('packets') or {}).items()}

        for d in NODES:
            evs = pkts.get(d, [])
            L = len(evs)                                    # arrivals this interval = load
            dA = max(adv.get(d, 0) - self.prev_adv.get(d, 0), 0)
            A = 1 if dA > 0 else 0                          # did this node advertise?
            dQ = max(qd.get(d, 0) - self.prev_q.get(d, 0), 0)   # queue drops this interval
            ns = self.nodes[d]
            for (pt, fwd) in evs:
                ns.add((float(pt), int(fwd), A, L, dQ, route_g, net_stage))
                if not self.baselines_frozen:
                    ns.warm_fwd.append(int(fwd)); ns.warm_att.append(A)
            ns.trim(now)
        self.prev_adv = adv or self.prev_adv
        self.prev_q = qd or self.prev_q

        # freeze the benign baselines once, after the warm-up window of attack-free data
        if not self.baselines_frozen and (now - self.t_start) >= WARMUP_SEC:
            for ns in self.nodes.values():
                ns.freeze_baselines()
            self.baselines_frozen = True

        return {'now': now, 'net_stage': net_stage, 'stage_from': stage_from,
                'stage_since': stage_since, 'episode': episode}

    def rows(self, meta, run_id):
        """One row per node for this interval (only after baselines are frozen and the
        window is populated)."""
        if not self.baselines_frozen:
            return []
        now = meta['now']
        if self.t0_written is None:
            self.t0_written = now
        out = []
        for d, name in NODES.items():
            ns = self.nodes[d]
            n_pkts = len(ns.win)
            if n_pkts < MIN_PKTS:
                continue
            is_attacker = 1 if d == ATTACKER_DPID else 0
            # a node's OWN behavioural stage: the attacker follows the network stage,
            # honest nodes are always S0-normal. label is the binary target.
            node_stage = meta['net_stage'] if is_attacker else 0
            label = 1 if node_stage != 0 else 0
            wstages = set(e[6] for e in ns.win)
            row = {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                   't_rel': round(now - self.t0_written, 1), 'run_id': run_id,
                   'node_id': name, 'is_attacker': is_attacker,
                   'net_stage': meta['net_stage'], 'stage_from': meta['stage_from'],
                   't_in_stage': round(now - meta['stage_since'], 1),
                   'episode': meta['episode'], 'n_pkts': n_pkts,
                   'window_pure': int(len(wstages) == 1),
                   'stage': node_stage, 'label': label}
            row.update({k: round(v, 6) for k, v in compute_features(ns).items()})
            out.append(row)
        return out


def collect(interval, output, run_id, max_rows):
    col = Collector()
    exists = os.path.isfile(output) and os.path.getsize(output) > 0
    fh = open(output, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
    if not exists:
        w.writeheader()
    print("[collector] run %s: polling %s/stats/packets every %ss -> %s (warmup %.0fs, roll %.0fs)"
          % (run_id, RYU_API, interval, output, WARMUP_SEC, ROLL_SEC), flush=True)
    n = 0
    try:
        while True:
            meta = col.poll_once()
            if meta is not None:
                for row in col.rows(meta, run_id):
                    w.writerow(row); n += 1
                fh.flush()
                if n and n % 15 == 0:
                    print("[collector] %d rows | net_stage=%d ep=%d" %
                          (n, meta['net_stage'], meta['episode']), flush=True)
                if max_rows and n >= max_rows:
                    print("[collector] reached max_rows=%d -> stop" % max_rows, flush=True)
                    break
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        fh.close()
        print("[collector] stopped: %d rows -> %s" % (n, output), flush=True)


def main():
    global RYU_API
    ap = argparse.ArgumentParser()
    ap.add_argument('--interval', type=float, default=DEFAULT_INTERVAL)
    ap.add_argument('--output', type=str, default=DEFAULT_OUTPUT)
    ap.add_argument('--ryu-api', type=str, default=RYU_API)
    ap.add_argument('--run-id', type=int, default=1)
    ap.add_argument('--max-rows', type=int, default=0, help='stop after N rows (0 = run until killed)')
    a = ap.parse_args(); RYU_API = a.ryu_api
    collect(a.interval, a.output, a.run_id, a.max_rows)


if __name__ == '__main__':
    main()
