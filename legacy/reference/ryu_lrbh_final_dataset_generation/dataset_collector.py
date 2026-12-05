#!/usr/bin/env python3
"""dataset_collector.py -- build the LRBH feature dataset (LIVE, one CSV per capture).

It polls the controller's /stats/packets endpoint once per interval. That endpoint
DRAINS the per-packet forward/drop log for the three monitored forwarding nodes
H(s7), G(s8), I(s9) -- each drained packet now carries its STAGE AT ARRIVAL and S3 phase
(change 13) -- and also returns the current stage, the route state R_t, the per-node
advertisement counts A_t, and the per-node queue-drop signal Q_t. Each drained packet is
tagged with the interval's L_t (arrival rate), Q_t, R_t and A_t, then appended to a rolling
per-node window. Every interval the 14 behavioural features are computed over that window
FOR EACH NODE, and one CSV row per node is written.

WHY PER NODE (not one aggregate): every feature in feature_extractor.py is defined on a
SINGLE node's forward/drop stream, so each forwarding node is screened independently.
G is the attacker -- only its rows carry a node_stage; H and I are honest, so their rows are
the normal-class reference. Honest rows keep their real measured feature values (H and I DO
react when G suppresses) and the real network context (network_stage, window_class, shares);
they simply carry node_stage = '-', because an honest node has no attack stage of its own.

The three benign reference distributions SRLD/FRM/RFBI compare against are frozen, per
node, from the attack-free warm-up -- never updated afterwards, so they cannot leak the
label. The warm-up must contain the benign advertisement chatter (change 2) or RFBI's
frozen P0(A,F) has no mass at A=1 and RFBI saturates.

RAW LOGGING (change 13): as the capture proceeds we also stream every packet to
packets_<run>.csv.gz (stdlib gzip+csv, nothing buffered in RAM), plus timeline_<run>.csv
(one row per stage visit) and manifest_<run>.json (seed, params, source hashes). Any future
window or feature question is then a re-parse of existing data, not a re-capture.
"""
import json, time, csv, argparse, os, gzip, hashlib, signal
import urllib.request, urllib.error
from collections import deque, Counter

import feature_extractor as fx

RYU_API = "http://127.0.0.1:8080"
DEFAULT_INTERVAL = 1.0
DEFAULT_OUTPUT = "lrbh_features.csv"

# Rolling window (seconds) the features are computed over each interval, and the attack-free
# warm-up used to freeze the benign baselines. A row is written once warm-up is done and the
# window holds at least MIN_PKTS packets.
#
# CHANGE 11: ROLL_SEC 12.0 -> 8.0. W = 8 s is DERIVED: S3's longest possible burst-free
# stretch is max(recovery)+max(quiet) = 4+4 = 8 s, so any shorter window can sit entirely
# inside a forwarding stretch and emit a row labelled S3 that is byte-identical to S0
# (measured burst-free S3 windows: 7.1% @ W=6, 0.00% @ W=8). Estimator separation plateaus
# by 5-6 s, so nothing is lost going to 8. Rows are emitted at a 1 s stride; block_id marks
# the stride-8 s NON-OVERLAPPING subset -- all reported statistics use one row per (node,
# block_id), the dense rows exist only for a sequence layer.
ROLL_SEC = 8.0
WARMUP_SEC = 120.0
MIN_PKTS = 40

NODES = {7: 'H', 8: 'G', 9: 'I'}          # dpid -> short name
ATTACKER_DPID = 8                          # G
# What node_stage holds for an honest node: it HAS no stage. Plain ASCII '-' (not an em
# dash) so the column survives any CSV reader unchanged, and not an empty cell -- empty
# would read as "missing/unknown" when the truth is "does not apply".
NO_STAGE = '-'

FEATURES = list(fx.FEATURE_ORDER)          # the 14, in order

# === THE MODEL INPUT SET =====================================================
# FEATURE_COLUMNS are the ONLY columns a classifier may train on. Everything else in the CSV
# is bookkeeping / ground truth / audit and MUST be excluded from X -- that separation is the
# whole leakage defence (plan change 12). The two *_defined indicators (change 9/change 7)
# say whether IDTI / BCPE were computable for the row; when defined==0 the feature cell is
# empty (explicit missing), never a fabricated 0.0.
FEATURE_COLUMNS = FEATURES + ['IDTI_defined', 'BCPE_defined']

# Never-train columns: bookkeeping / ground truth / audit.
# LABEL SCHEMA (2026-08-21). Five ground-truth columns, each answering ONE question, so no
# column ever has to lie about a node:
#   network_stage   the stage the NETWORK is in (S0..S4) -- identical on all three node rows
#   network_attack  1 while network_stage != S0, else 0
#   node_role       'attacker' (G) or 'honest' (H, I)
#   node_stage      the node's OWN stage -- only the attacker has one; honest rows get '-'
#   attack_label    1 if THIS node is behaving maliciously in this window, else 0
# This replaces the old net_stage/is_attacker/stage_label/label set, where honest rows were
# forced to stage_label='S0' and so made the stage column read 78% S0 -- an artefact of three
# rows per interval, not of the network. Honest rows now keep their REAL measured values
# (features, window_class, coverage, share_S0..S4, window_majority_stage): H and I do react
# when G suppresses, and that reaction is data, not noise. They simply carry no stage of
# their own.
BOOK = ['timestamp', 't_rel', 'run_id', 'node_id', 'node_role', 'block_id',
        'network_stage', 'network_attack', 'stage_from', 't_in_stage', 'episode', 'n_pkts',
        'window_class', 'coverage', 'window_majority_stage',
        'share_S0', 'share_S1', 'share_S2', 'share_S3', 'share_S4']
CSV_COLUMNS = BOOK + ['node_stage', 'attack_label'] + FEATURES + ['IDTI_defined', 'BCPE_defined']

# raw per-packet dump columns (change 13)
PKT_COLUMNS = ['t_rel', 'node_id', 'forwarded', 'stage_at_arrival', 's3_phase',
               'adv_flag', 'route_next_hop', 'offered_load']
TIMELINE_COLUMNS = ['run_id', 'episode', 't_start', 't_end', 'stage', 'stage_from',
                    'drop_target', 's2_period']

SOURCE_FILES = ['ryu_blackhole.py', 'feature_extractor.py', 'dataset_collector.py',
                'run_experiment.py']


def _get(ep):
    try:
        req = urllib.request.Request(RYU_API + ep, method='GET')
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError):
        return {}


def _sha256(path):
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


class NodeState:
    """Rolling per-packet window for one node, plus its frozen benign baselines."""
    def __init__(self):
        # each entry: (t, forwarded, A, L, Q, R, stage_at_arrival)
        self.win = deque()
        # warm-up accumulators (per-packet forwarded / attraction, for the baselines)
        self.warm_fwd = []
        self.warm_att = []
        self.base_run = None          # Q_R : suppression run-length histogram
        self.base_rec = None          # P0(T_R) : recovery-duration histogram
        self.base_joint = None        # P0(A,F) : attraction-forwarding joint
        # CHANGE 7: history of (window_end_time, bcpe_symbols) for the previous
        # NON-OVERLAPPING window comparison. One snapshot per emitted interval.
        self.bcpe_hist = deque()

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


def stage_time_shares(win):
    """CHANGE 12: fraction of window TIME spent in each stage, from the per-packet
    stage_at_arrival tags. Each packet owns the interval up to the next packet's arrival;
    the shares sum to 1. Returns a 5-vector [S0..S4]. Falls back to a count share if the
    window has no temporal span (all packets at one instant)."""
    acc = [0.0] * 5
    tot = 0.0
    n = len(win)
    for i in range(n):
        s = win[i][6]
        dt = (win[i + 1][0] - win[i][0]) if i + 1 < n else 0.0
        if 0 <= s <= 4:
            acc[s] += dt
        tot += dt
    if tot <= 0.0:                                # degenerate: use packet-count shares
        acc = [0.0] * 5
        for e in win:
            if 0 <= e[6] <= 4:
                acc[e[6]] += 1
        tot = sum(acc)
    if tot <= 0.0:
        return [0.0] * 5
    return [a / tot for a in acc]


def _class_of(shares):
    """How pure the window is: >=0.98 one stage, >=0.80 mostly one, else mixed."""
    mx = max(shares)
    return 'pure' if mx >= 0.98 else ('dominant' if mx >= 0.80 else 'transition')


def classify_window(shares, is_attacker):
    """CHANGE 12: pure / dominant / transition, and the node's own stage label.
    A window with max share < 0.80 gets 'T' -- NOT a stage name -- because it describes a
    behaviour no single stage produces.

    Honest nodes are NO LONGER forced to pure S0. They have no stage of their own
    (node_stage = '-'), so nothing needs to be faked for them; window_class and the shares
    they keep now describe the NETWORK's stage mix during their window, which is exactly
    what you stratify honest rows by ("H while G was purely in S4")."""
    if not is_attacker:
        return _class_of(shares), NO_STAGE
    mx = max(shares)
    arg = shares.index(mx)
    if mx >= 0.98:
        return 'pure', 'S%d' % arg
    if mx >= 0.80:
        return 'dominant', 'S%d' % arg
    return 'transition', 'T'


def compute_features(ns, now):
    """The 14 features over one node's current rolling window.
    `now` is the window-end time; it drives BCPE's previous-non-overlapping-window lookup.
    IDTI and BCPE may return None (explicit missing) -- the caller emits *_defined indicators
    and leaves the cell empty. RFBI, CSP and BMC are UNCHANGED (plan cuts those redesigns)."""
    win = list(ns.win)
    t   = [e[0] for e in win]
    F   = [e[1] for e in win]
    A   = [e[2] for e in win]
    L   = [e[3] for e in win]
    Q   = [e[4] for e in win]
    R   = [e[5] for e in win]
    D   = fx.drop_indicators(F)
    # CHANGE 7: BCPE compares the current window's 6-cell symbol distribution against the
    # previous NON-OVERLAPPING window's (t - W). None for the first window of the run.
    cur_syms = fx.bcpe_symbols(F, A)
    prev_syms = fx.select_prev_window(ns.bcpe_hist, now, ROLL_SEC)
    bcpe = fx.behavioural_change_point_energy(cur_syms, prev_syms)
    ns.bcpe_hist.append((now, cur_syms))
    while ns.bcpe_hist and now - ns.bcpe_hist[0][0] > 2 * ROLL_SEC:
        ns.bcpe_hist.popleft()
    return {
        'CFSI': fx.conditional_forwarding_survival(F),
        'FTER': fx.forwarding_transition_entropy_rate(F),
        'DSPI': fx.drop_state_persistence(D),
        'SRLD': fx.suppression_run_length_divergence(D, ns.base_run),
        'IDTI': fx.inter_drop_irregularity(D, t),                       # CHANGE 9: may be None
        'MSB':  fx.multiscale_suppression_burstiness(D, t),
        'BMC':  fx.behavioural_memory_coefficient(D),                   # unchanged (plan cut)
        'RFBI': fx.route_forwarding_inconsistency(A, F, ns.base_joint), # unchanged (fixed via sim)
        'CSP':  fx.conditional_suppression_propensity(D, L, Q, R),      # unchanged (plan cut)
        'BCPE': bcpe,                                                   # CHANGE 7: may be None
        'SRH':  fx.state_residence_hazard(D),
        'TEP':  fx.transition_entropy_production(fx.run_phase_sequence(F)),  # CHANGE 8
        'FRM':  fx.forwarding_recovery_memory(D, ns.base_rec),
        'MLTD': fx.multilag_transition_dependency(F, t),               # CHANGE 10: seconds
    }


class RawSink:
    """CHANGE 13: streaming raw artefacts for one run -- packets_<run>.csv.gz (per packet),
    timeline_<run>.csv (per stage visit) and manifest_<run>.json (seed / params / hashes).
    Everything is stdlib and appended as the capture proceeds; nothing buffers a whole run."""
    def __init__(self, run_id, out_dir, meta):
        self.run_id = run_id
        self.enabled = True
        self.pkt_path = os.path.join(out_dir, 'packets_run%s.csv.gz' % run_id)
        self.timeline_path = os.path.join(out_dir, 'timeline_run%s.csv' % run_id)
        self.manifest_path = os.path.join(out_dir, 'manifest_run%s.json' % run_id)
        try:
            self.pkt_fh = gzip.open(self.pkt_path, 'wt', newline='')
        except OSError:
            self.enabled = False
            self.pkt_fh = None
            return
        self.pkt_w = csv.writer(self.pkt_fh)
        self.pkt_w.writerow(PKT_COLUMNS)
        self.pkt_since_flush = 0
        self.timeline = []
        self.cur_visit = None
        self._write_manifest(meta)

    def _write_manifest(self, meta):
        manifest = {
            'run_id': self.run_id,
            'wall_start': time.strftime('%Y-%m-%d %H:%M:%S'),
            'seed': meta.get('seed'),
            'rate': meta.get('rate'),
            'base_loss': meta.get('base_loss'),
            'warmup': meta.get('warmup'),
            'roll_sec': ROLL_SEC,
            'min_pkts': MIN_PKTS,
            'interval': meta.get('interval'),
            'source_sha256': {f: _sha256(os.path.join(meta.get('src_dir', '.'), f))
                              for f in SOURCE_FILES},
        }
        try:
            with open(self.manifest_path, 'w') as fh:
                json.dump(manifest, fh, indent=2)
        except OSError:
            pass

    def write_packets(self, node_id, t0, evs, adv_flag, route_g, offered_load):
        """evs: list of (t, forwarded, stage_at_arrival, s3_phase) for one node/interval."""
        if not self.enabled:
            return
        for ev in evs:
            t = ev[0]
            fwd = ev[1]
            stg = ev[2] if len(ev) > 2 else -1
            s3p = ev[3] if len(ev) > 3 else -1
            self.pkt_w.writerow(['%.3f' % max(0.0, t - t0), node_id, fwd, stg, s3p,
                                 adv_flag, route_g, offered_load])
            self.pkt_since_flush += 1
        if self.pkt_since_flush >= 200:
            self.pkt_fh.flush()
            self.pkt_since_flush = 0

    def observe_visit(self, meta, t0):
        """Detect a new stage visit (stage_since changed) and record the previous one."""
        if not self.enabled:
            return
        key = (meta['episode'], round(meta['stage_since'], 3), meta['net_stage'])
        if self.cur_visit is None:
            self.cur_visit = {'key': key, 'episode': meta['episode'],
                              't_start': meta['stage_since'], 'stage': meta['net_stage'],
                              'stage_from': meta['stage_from'],
                              'drop_target': meta.get('drop_target'),
                              's2_period': meta.get('s2_period')}
            return
        if key != self.cur_visit['key']:
            v = self.cur_visit
            self.timeline.append([self.run_id, v['episode'],
                                  '%.3f' % max(0.0, v['t_start'] - t0),
                                  '%.3f' % max(0.0, meta['stage_since'] - t0),
                                  v['stage'], v['stage_from'], v['drop_target'], v['s2_period']])
            self.cur_visit = {'key': key, 'episode': meta['episode'],
                              't_start': meta['stage_since'], 'stage': meta['net_stage'],
                              'stage_from': meta['stage_from'],
                              'drop_target': meta.get('drop_target'),
                              's2_period': meta.get('s2_period')}

    def close(self, t0, last_now):
        if not self.enabled:
            return
        if self.cur_visit is not None:
            v = self.cur_visit
            self.timeline.append([self.run_id, v['episode'],
                                  '%.3f' % max(0.0, v['t_start'] - t0),
                                  '%.3f' % max(0.0, last_now - t0),
                                  v['stage'], v['stage_from'], v['drop_target'], v['s2_period']])
        try:
            self.pkt_fh.close()
        except OSError:
            pass
        try:
            with open(self.timeline_path, 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(TIMELINE_COLUMNS)
                w.writerows(self.timeline)
        except OSError:
            pass


class Collector:
    def __init__(self, warmup=WARMUP_SEC, raw=None):
        self.warmup = warmup
        self.nodes = {d: NodeState() for d in NODES}
        self.prev_adv = {d: 0 for d in NODES}       # to delta the per-node A_t counts
        self.prev_q = {d: 0 for d in NODES}         # to delta the per-node Q_t drops
        self.baselines_frozen = False
        self.t_start = None                          # wall clock of first poll
        self.t0_written = None                       # t_rel origin (first written row)
        self.raw = raw                               # RawSink or None
        self.last_now = None

    def poll_once(self):
        s = _get('/stats/packets')
        if not s:
            return None
        now = s.get('now', time.time())
        if self.t_start is None:
            self.t_start = now
        self.last_now = now
        net_stage = int(s.get('stage', 0))
        stage_from = int(s.get('stage_from', 0))
        stage_since = float(s.get('stage_since', now))
        episode = int(s.get('episode', 0))
        route_g = 1 if s.get('h_route_next') == 'G' else 0
        adv = {int(k): int(v) for k, v in (s.get('adv_by_node') or {}).items()}
        qd  = {int(k): int(v) for k, v in (s.get('qdrop') or {}).items()}
        pkts = {int(k): v for k, v in (s.get('packets') or {}).items()}

        meta = {'now': now, 'net_stage': net_stage, 'stage_from': stage_from,
                'stage_since': stage_since, 'episode': episode,
                'drop_target': s.get('drop_target'), 's2_period': s.get('s2_period')}
        if self.raw is not None:
            self.raw.observe_visit(meta, self.t_start)

        for d in NODES:
            evs = pkts.get(d, [])
            L = len(evs)                                    # arrivals this interval = load
            dA = max(adv.get(d, 0) - self.prev_adv.get(d, 0), 0)
            A = 1 if dA > 0 else 0                          # did this node advertise? (binary, per interval)
            dQ = max(qd.get(d, 0) - self.prev_q.get(d, 0), 0)   # queue drops this interval
            ns = self.nodes[d]
            for ev in evs:
                pt = float(ev[0]); fwd = int(ev[1])
                stg = int(ev[2]) if len(ev) > 2 else net_stage     # stage AT ARRIVAL (change 13)
                ns.add((pt, fwd, A, L, dQ, route_g, stg))
                if not self.baselines_frozen:
                    ns.warm_fwd.append(fwd); ns.warm_att.append(A)
            ns.trim(now)
            if self.raw is not None:
                self.raw.write_packets(NODES[d], self.t_start, evs, A, route_g, L)
        self.prev_adv = adv or self.prev_adv
        self.prev_q = qd or self.prev_q

        # freeze the benign baselines once, after the warm-up window of attack-free data
        if not self.baselines_frozen and (now - self.t_start) >= self.warmup:
            for ns in self.nodes.values():
                ns.freeze_baselines()
            self.baselines_frozen = True

        return meta

    def rows(self, meta, run_id):
        """One row per node for this interval (only after baselines are frozen and the
        window is populated)."""
        if not self.baselines_frozen:
            return []
        now = meta['now']
        if self.t0_written is None:
            self.t0_written = now
        t_rel = now - self.t0_written
        block_id = int(t_rel // ROLL_SEC)              # CHANGE 11: non-overlapping stride-8 subset
        out = []
        for d, name in NODES.items():
            ns = self.nodes[d]
            n_pkts = len(ns.win)
            if n_pkts < MIN_PKTS:
                continue
            is_attacker = 1 if d == ATTACKER_DPID else 0
            win = list(ns.win)
            shares = stage_time_shares(win)
            # Kept for EVERY node now, honest ones included: it is the network's majority
            # stage during this node's window, i.e. the context H and I were reacting to.
            win_majority = Counter(e[6] for e in win).most_common(1)[0][0]
            window_class, node_stage = classify_window(shares, is_attacker)
            # Is THIS node behaving maliciously in this window? Honest -> always 0. The
            # attacker -> 0 only for a pure/dominant S0 window (it is idle), 1 otherwise
            # (including 'T' transition windows, which are non-normal).
            attack_label = 0 if (not is_attacker or node_stage == 'S0') else 1

            row = {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                   't_rel': round(t_rel, 1), 'run_id': run_id,
                   'node_id': name,
                   'node_role': 'attacker' if is_attacker else 'honest',
                   'block_id': block_id,
                   'network_stage': meta['net_stage'],
                   'network_attack': 1 if meta['net_stage'] != 0 else 0,
                   'stage_from': meta['stage_from'],
                   't_in_stage': round(now - meta['stage_since'], 1),
                   'episode': meta['episode'], 'n_pkts': n_pkts,
                   'window_class': window_class,
                   'coverage': round(max(shares), 4),
                   'window_majority_stage': win_majority,
                   'share_S0': round(shares[0], 4), 'share_S1': round(shares[1], 4),
                   'share_S2': round(shares[2], 4), 'share_S3': round(shares[3], 4),
                   'share_S4': round(shares[4], 4),
                   'node_stage': node_stage, 'attack_label': attack_label}
            feats = compute_features(ns, now)
            # CHANGE 9 / CHANGE 7: explicit missing. When a feature is None the cell is left
            # empty and its *_defined indicator is 0 -- never a fabricated 0.0.
            row['IDTI_defined'] = 0 if feats['IDTI'] is None else 1
            row['BCPE_defined'] = 0 if feats['BCPE'] is None else 1
            row.update({k: (round(v, 6) if v is not None else '') for k, v in feats.items()})
            out.append(row)
        return out


def collect(interval, output, run_id, max_rows, warmup=WARMUP_SEC, raw_meta=None):
    out_dir = os.path.dirname(os.path.abspath(output))
    raw = None
    if raw_meta is not None and raw_meta.get('enabled', True):
        raw = RawSink(str(run_id), out_dir, raw_meta)
    col = Collector(warmup, raw)
    # The orchestrator stops us with SIGTERM. Route it to the same clean-shutdown path as
    # Ctrl-C so the finally block runs -- otherwise the gzip trailer is never written (the
    # raw log is left truncated) and timeline_<run>.csv is never emitted. (Bug found on the
    # first live smoke; the main CSV survived because it flushes every interval.)
    def _stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    exists = os.path.isfile(output) and os.path.getsize(output) > 0
    fh = open(output, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
    if not exists:
        w.writeheader()
    print("[collector] run %s: polling %s/stats/packets every %ss -> %s (warmup %.0fs, roll %.0fs)"
          % (run_id, RYU_API, interval, output, warmup, ROLL_SEC), flush=True)
    n = 0
    try:
        while True:
            meta = col.poll_once()
            if meta is not None:
                for row in col.rows(meta, run_id):
                    w.writerow(row); n += 1
                fh.flush()
                if n and n % 15 == 0:
                    print("[collector] %d rows | network_stage=%d ep=%d" %
                          (n, meta['net_stage'], meta['episode']), flush=True)
                if max_rows and n >= max_rows:
                    print("[collector] reached max_rows=%d -> stop" % max_rows, flush=True)
                    break
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        fh.close()
        if raw is not None:
            raw.close(col.t_start or time.time(), col.last_now or time.time())
        print("[collector] stopped: %d rows -> %s" % (n, output), flush=True)


def main():
    global RYU_API
    ap = argparse.ArgumentParser()
    ap.add_argument('--interval', type=float, default=DEFAULT_INTERVAL)
    ap.add_argument('--output', type=str, default=DEFAULT_OUTPUT)
    ap.add_argument('--ryu-api', type=str, default=RYU_API)
    ap.add_argument('--run-id', type=int, default=1)
    ap.add_argument('--max-rows', type=int, default=0, help='stop after N rows (0 = run until killed)')
    ap.add_argument('--warmup', type=float, default=WARMUP_SEC,
                    help='attack-free seconds to freeze the benign baselines over; the '
                         'orchestrator must hold the attack off for at least this long')
    # change 13 manifest metadata (recorded, not used to alter behaviour)
    ap.add_argument('--seed', type=int, default=None, help='RNG seed for this run (manifest)')
    ap.add_argument('--rate', type=float, default=None, help='offered pkt/s for this run (manifest)')
    ap.add_argument('--base-loss', type=float, default=None, help='BASE_LOSS for this run (manifest)')
    ap.add_argument('--no-raw', action='store_true', help='disable the raw packet/timeline/manifest dump')
    a = ap.parse_args(); RYU_API = a.ryu_api
    raw_meta = {'enabled': not a.no_raw, 'seed': a.seed, 'rate': a.rate,
                'base_loss': a.base_loss, 'warmup': a.warmup, 'interval': a.interval,
                'src_dir': os.path.dirname(os.path.abspath(__file__))}
    collect(a.interval, a.output, a.run_id, a.max_rows, a.warmup, raw_meta)


if __name__ == '__main__':
    main()
