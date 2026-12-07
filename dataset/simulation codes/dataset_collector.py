#!/usr/bin/env python3
"""dataset_collector.py -- build the LRBH feature dataset (LIVE, one CSV per capture).

It polls the controller's /stats/packets endpoint once per interval. That endpoint
DRAINS the per-packet forward/drop log for the three monitored forwarding nodes
H(s7), G(s8), I(s9) -- each drained packet carries its STAGE AT ARRIVAL, S3 phase and
FLOW ID (D3) -- and also returns the current stage, the route state R_t, the per-node
advertisement counts A_t, and the per-node queue-drop signal Q_t. Each drained packet is
tagged with the interval's L_t (arrival rate), Q_t, R_t, A_t and its flow id, then appended
to a rolling per-node window. Every interval the 10 behavioural features (B_t) are computed
over that window FOR EACH NODE, and one CSV row per node is written.

WHY PER NODE (not one aggregate): every feature in feature_extractor.py is defined on a
SINGLE node's forward/drop stream, so each forwarding node is screened independently.
G is the attacker; H and I are honest, so their rows are the normal-class reference. EVERY
row carries a `stage` -- the stage that was actually running during the 8 s window the row's
features describe -- because H and I DO react when G suppresses, and that reaction belongs to
a stage. `stage` never claims a node is malicious; node_role and attack_label answer that.

The frozen benign baselines are all measured, per node, from the attack-free warm-up and
never updated afterwards, so they cannot leak the label: the SRLD run-length histogram, the
NFD benign forward rate, and the CDDI benign load->loss model. The warm-up must be
attack-free for these to describe normal behaviour.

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

FEATURES = list(fx.FEATURE_ORDER)          # the 10 (B_t), in order

# === THE MODEL INPUT SET =====================================================
# FEATURE_COLUMNS are the ONLY columns a classifier may train on. Everything else in the CSV
# is bookkeeping / ground truth / audit and MUST be excluded from X -- that separation is the
# whole leakage defence (plan change 12). The two *_defined indicators say whether IDTI (>=3
# drops) and FSMI/CFDI (>=2 flows) were computable for the row; when defined==0 the feature
# cell is empty (explicit missing), never a fabricated 0.0.
FEATURE_COLUMNS = FEATURES + ['IDTI_defined', 'SEL_defined']

# Never-train columns: bookkeeping / ground truth / audit.
# LABEL SCHEMA (2026-08-21). Five ground-truth columns, each answering ONE question, so no
# column ever has to lie about a node:
#   network_stage   the stage the NETWORK is in (S0..S4) -- identical on all three node rows
#   network_attack  1 while network_stage != S0, else 0
#   node_role       'attacker' (G) or 'honest' (H, I)
#   stage           the stage running during THIS ROW'S 8 s window (S0-S4, or 'T' when the
#                   window straddles two stages). Same rule for every node: for G it is
#                   also its own attack stage, for H and I it is the stage the network was
#                   in while they were measured. Never says who is malicious.
#   attack_label    1 if THIS node is behaving maliciously in this window, else 0
# This replaces the old net_stage/is_attacker/stage_label/label set, where honest rows were
# forced to stage_label='S0' and so made the stage column read 78% S0 -- an artefact of three
# rows per interval, not of the network. Honest rows now carry the REAL stage of their window
# and keep their REAL measured values
# (features, window_class, coverage, share_S0..S4, window_majority_stage): H and I do react
# when G suppresses, and that reaction is data, not noise. They simply carry no stage of
# their own.
BOOK = ['timestamp', 't_rel', 'run_id', 'node_id', 'node_role', 'block_id',
        'network_stage', 'network_attack', 'stage_from', 't_in_stage', 'episode', 'n_pkts',
        'window_class', 'coverage', 'window_majority_stage',
        'share_S0', 'share_S1', 'share_S2', 'share_S3', 'share_S4',
        'n_flows',            # distinct flows in the window (CFDI floor is flow-count dependent)
        'r_mal']             # max(0, D - D_hat)/R : the PDF's low-rate verification quantity
CSV_COLUMNS = BOOK + ['stage', 'attack_label'] + FEATURES + ['IDTI_defined', 'SEL_defined']

# raw per-packet dump columns (change 13); flow_id (D3) added after s3_phase.
PKT_COLUMNS = ['t_rel', 'node_id', 'forwarded', 'stage_at_arrival', 's3_phase', 'flow_id',
               'adv_flag', 'route_next_hop', 'offered_load']
TIMELINE_COLUMNS = ['run_id', 'episode', 't_start', 't_end', 'stage', 'stage_from',
                    'drop_target', 's2_period']

SOURCE_FILES = ['ryu_blackhole.py', 'feature_extractor.py', 'dataset_collector.py',
                'run_experiment.py', 'gen_traffic.py']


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
        # each entry: (t, forwarded, A, L, Q, R, stage_at_arrival, flow_id)
        self.win = deque()
        # warm-up accumulators for the baselines: per-packet forwarded (NFD/SRLD) and
        # per-poll (n, D, Q) tuples (the CDDI benign load->loss fit).
        self.warm_fwd = []
        self.warm_sec = []
        self.base_run = None          # Q_R : suppression run-length histogram (SRLD)
        self.benign_fwd_rate = 1.0    # p_hat_fwd : frozen benign forward share (NFD)
        self.cddi_model = None        # frozen benign expected-drop model (CDDI)

    def add(self, entry):
        self.win.append(entry)

    def trim(self, now):
        while self.win and now - self.win[0][0] > ROLL_SEC:
            self.win.popleft()

    def freeze_baselines(self):
        drops = fx.drop_indicators(self.warm_fwd)
        self.base_run = fx.run_length_histogram(drops)
        self.benign_fwd_rate = fx._mean(self.warm_fwd) if self.warm_fwd else 1.0
        self.cddi_model = fx.fit_benign_drop_model(self.warm_sec)
        self.warm_fwd = self.warm_sec = None      # release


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


def classify_window(shares):
    """CHANGE 12: pure / dominant / transition, and the stage of THIS ROW'S 8 s window.
    A window with max share < 0.80 gets 'T' -- NOT a stage name -- because it describes a
    behaviour no single stage produces.

    The SAME rule runs for every node, attacker and honest alike. `stage` answers one
    question: "which stage was actually running during the 8 seconds these features
    describe?" For G that is also its own attack stage; for H and I it is the stage the
    network was in while they were being measured. Neither is faked, and the earlier
    forced 'S0' for honest rows (which made the stage column read 78% S0) is gone.
    Who is actually malicious is a different question, answered by node_role and
    attack_label -- never by this column."""
    mx = max(shares)
    arg = shares.index(mx)
    if mx >= 0.98:
        return 'pure', 'S%d' % arg
    if mx >= 0.80:
        return 'dominant', 'S%d' % arg
    return 'transition', 'T'


def compute_features(ns, now):
    """The 10 features B_t over one node's current rolling window, plus the audit quantities
    (n_flows, r_mal) that need the window's aggregate D and D_hat.

    Returns (feats, audit). feats['IDTI'] and the two D3 features may be None (explicit
    missing) -- the caller emits IDTI_defined / SEL_defined and leaves the cell empty.
    DSPI/FTER/SRLD/IDTI/MSB/MLTD are UNCHANGED from the 14-feature set."""
    win = list(ns.win)
    t   = [e[0] for e in win]
    F   = [e[1] for e in win]
    fid = [e[7] for e in win]                # per-packet flow id (D3); -1 = unknown
    D   = fx.drop_indicators(F)
    n   = len(win)
    Dsum = sum(D)
    # window queue signal: each packet carries its interval's queue-drop total (e[4]) and
    # that interval's arrival count (e[3]); e[4]/e[3] summed over packets reconstructs the
    # per-interval queue drops summed once across the window (T = 1, matching the fit units).
    Qwin = sum((e[4] / e[3]) for e in win if e[3] > 0)
    dhat = fx.benign_expected_drops(ns.cddi_model, n, Qwin)
    feats = {
        'NFD':  fx.normalized_forwarding_deficit(F, ns.benign_fwd_rate),
        'DSPI': fx.drop_state_persistence(D),
        'FTER': fx.forwarding_transition_entropy_rate(F),
        'SRLD': fx.suppression_run_length_divergence(D, ns.base_run),
        'IDTI': fx.inter_drop_irregularity(D, t),                       # may be None (<3 drops)
        'MSB':  fx.multiscale_suppression_burstiness(D, t),
        'MLTD': fx.multilag_transition_dependency(F, t),                # unchanged (seconds)
        'FSMI': fx.flow_selectivity_mutual_information(fid, D),         # None if <2 flows
        'CFDI': fx.cross_flow_drop_inequality(fid, D),                 # None if <2 flows
        'CDDI': fx.contextual_drop_decoupling(n, Dsum, Qwin, ns.cddi_model),
    }
    n_flows = len({f for f in fid if f is not None and f >= 0})
    offered = n                                    # R in r_mal = packets offered this window
    r_mal = (max(0.0, Dsum - dhat) / offered) if offered > 0 else 0.0
    audit = {'n_flows': n_flows, 'r_mal': r_mal}
    return feats, audit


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
        self.manifest = None
        self._write_manifest(meta)

    def _write_manifest(self, meta):
        self.manifest = {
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
            'cddi_model': None,          # filled in once the benign baselines are frozen
        }
        self._flush_manifest()

    def _flush_manifest(self):
        try:
            with open(self.manifest_path, 'w') as fh:
                json.dump(self.manifest, fh, indent=2)
        except OSError:
            pass

    def record_cddi_models(self, models):
        """models: {node_name: {'kind', 'coef'}}. Recorded in the manifest so the fitted
        benign load->loss coefficients (a, b, c) are auditable -- in particular whether the
        queue coefficient c is non-zero (it is ~0 without link bw caps; see the plan)."""
        if not self.enabled or self.manifest is None:
            return
        self.manifest['cddi_model'] = models
        self._flush_manifest()

    def write_packets(self, node_id, t0, evs, adv_flag, route_g, offered_load):
        """evs: list of (t, forwarded, stage_at_arrival, s3_phase, flow_id) for one
        node/interval."""
        if not self.enabled:
            return
        for ev in evs:
            t = ev[0]
            fwd = ev[1]
            stg = ev[2] if len(ev) > 2 else -1
            s3p = ev[3] if len(ev) > 3 else -1
            fl  = ev[4] if len(ev) > 4 else -1
            self.pkt_w.writerow(['%.3f' % max(0.0, t - t0), node_id, fwd, stg, s3p, fl,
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
                fl  = int(ev[4]) if len(ev) > 4 else -1            # flow id (D3)
                ns.add((pt, fwd, A, L, dQ, route_g, stg, fl))
                if not self.baselines_frozen:
                    ns.warm_fwd.append(fwd)
            ns.trim(now)
            # CDDI benign load->loss fit: accumulate (n, D, Q) at the SAME (whole-window)
            # scale CDDI predicts at, once the rolling window is mature. Fitting per-poll
            # (n~40) and predicting per-window (n~330) leaves the intercept unscaled and
            # inflates the benign floor; matching the scale makes D_hat ~ p_hat * n as the
            # design intends. Windows overlap at the 1 s stride -- fine for an OLS mean fit.
            if not self.baselines_frozen and (now - self.t_start) >= ROLL_SEC and len(ns.win) >= MIN_PKTS:
                wn = len(ns.win)
                wD = sum(1 for e in ns.win if e[1] == 0)
                wQ = sum((e[4] / e[3]) for e in ns.win if e[3] > 0)
                ns.warm_sec.append((wn, wD, wQ))
            if self.raw is not None:
                self.raw.write_packets(NODES[d], self.t_start, evs, A, route_g, L)
        self.prev_adv = adv or self.prev_adv
        self.prev_q = qd or self.prev_q

        # freeze the benign baselines once, after the warm-up window of attack-free data
        if not self.baselines_frozen and (now - self.t_start) >= self.warmup:
            for ns in self.nodes.values():
                ns.freeze_baselines()
            self.baselines_frozen = True
            if self.raw is not None:
                self.raw.record_cddi_models(
                    {NODES[d]: self.nodes[d].cddi_model for d in NODES})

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
            window_class, stage = classify_window(shares)
            # Is THIS node behaving maliciously in this window? Honest -> always 0. The
            # attacker -> 0 only for a pure/dominant S0 window (it is idle), 1 otherwise
            # (including 'T' transition windows, which are non-normal).
            attack_label = 0 if (not is_attacker or stage == 'S0') else 1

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
                   'stage': stage, 'attack_label': attack_label}
            feats, audit = compute_features(ns, now)
            row['n_flows'] = audit['n_flows']
            row['r_mal'] = round(audit['r_mal'], 6)
            # Explicit missing. When a feature is None the cell is left empty and its
            # *_defined indicator is 0 -- never a fabricated 0.0. IDTI needs >=3 drops;
            # FSMI/CFDI (D3) need >=2 flows (SEL_defined, shared precondition).
            row['IDTI_defined'] = 0 if feats['IDTI'] is None else 1
            row['SEL_defined'] = 1 if audit['n_flows'] >= 2 else 0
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
