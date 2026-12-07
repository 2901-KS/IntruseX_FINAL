#!/usr/bin/env python3
"""feature_extractor.py -- the 10-feature LRBH Behavioural Signature B_t.

    B_t = [ NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI ]

organised into four behavioural dimensions:

  D1 Forwarding Integrity   -- Is forwarding abnormal?          NFD
  D2 Temporal Dynamics      -- How are drops organised in time? DSPI, FTER, SRLD,
                                                                IDTI, MSB, MLTD
  D3 Traffic Selectivity    -- Which traffic is affected?       FSMI, CFDI
  D4 Contextual Consistency -- Can legitimate conditions explain the loss? CDDI

THE BASIS IS ONE PACKET, NOT ONE SECOND. The design defines

    F_t = 1 if the packet was successfully forwarded, 0 otherwise
    D_t = 1 - F_t

so t counts PACKETS. The six D2 temporal features expect a per-packet sequence of 1s and
0s in the order the packets were handled; the two D3 selectivity features additionally
need a per-packet FLOW ID (which flow each packet belonged to).

The ten features
     NFD   (E - F)/(E + eps), clamped [0,1]; E = p_hat_fwd * n (frozen benign forward rate)
     DSPI  P(D_{t+1}=1 | D_t=1) - P(D_{t+1}=1 | F_t=1)                          (unchanged)
     FTER  -sum_i pi_i sum_j P_ij log2 P_ij                                     (unchanged)
     SRLD  D_JS(P_R(r) || Q_R(r))                                              (unchanged)
     IDTI  sd(Delta_D)/(mean(Delta_D)+eps)                                     (unchanged)
     MSB   (1/K) sum_k log(1 + Var[N_D(tau_k)]/E[N_D(tau_k)])                  (unchanged)
     MLTD  sum_k a_k D_JS( P(X_t | X_{t-k}) || P(X_t) )                         (unchanged)
     FSMI  I(Flow ; Drop) in bits                                                   (new)
     CFDI  Gini of per-flow drop rates r_i = D_i/(P_i+eps)                          (new)
     CDDI  |D - D_hat|/(D + eps) over the whole window, clamped [0,1]; D_hat from a
           benign load->loss model fitted on warm-up and frozen                     (new)

No feature decides a stage on its own. The model infers the hidden stage from the whole
vector: P(Z_t = S_k | X_{1:t}) for S_0 normal, S_1 route attraction, S_2 stealth low-rate
suppression, S_3 structured intermittent, S_4 dominant.

WHAT A CALLER MUST SUPPLY
  * the per-packet F_t stream (and D_t = 1 - F_t, via drop_indicators), WITH a per-packet
    flow id list (flow_id in [0,7], or -1 = unknown, excluded from D3).
  * the frozen benign baselines, all measured during the attack-free warm-up and then NEVER
    updated (updating them during the attack would teach them the attack and kill the
    feature): the run-length histogram for SRLD, the benign forward rate for NFD, and the
    benign load->loss model (fit_benign_drop_model) for CDDI.

Pure python (no numpy), so it runs under the same python that drives Mininet.
"""
import math

EPS = 1e-12          # the "+ eps" that appears in the IDTI and TEP formulas

# Tunables the design table does not pin down. All are named here so they can be
# changed in one place.
MLTD_LAGS_SEC = (2.0, 3.0, 4.0)   # MLTD lags in SECONDS, converted to packet
                     # offsets per window; spans the multi-second S2/S3 schedule MLTD is for.
                     # Hard bound: every lag <= W/2 = 4 s, or a lag leaves zero overlapping
                     # pairs at W = 8 s.
MLTD_DECAY  = 0.5    # a_k proportional to MLTD_DECAY^(k-1), then scaled to sum to 1
MSB_PACKET_SCALES = (10, 20, 40, 80)        # tau_k in packets, when no clock is given
MSB_TIME_SCALES   = (0.5, 1.0, 2.0, 4.0)    # tau_k in seconds, when timestamps are given
RUN_BINS    = 8      # doubling-width bins for run lengths: 1, 2-3, 4-7, ... , >=128
POWER_ITERS = 200    # iterations used to solve for the stationary probabilities pi

FEATURE_ORDER = ('NFD', 'DSPI', 'FTER', 'SRLD', 'IDTI', 'MSB', 'MLTD',
                 'FSMI', 'CFDI', 'CDDI')


# == small maths helpers =====================================================
def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def _pop_variance(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


def _normalise(counts):
    """Turn a tally into shares that add up to 1. None if the tally is empty."""
    total = sum(counts)
    return [c / total for c in counts] if total > 0 else None


def _kl(p, q):
    return sum(pi * math.log2(pi / qi) for pi, qi in zip(p, q) if pi > 0 and qi > 0)


def _jsd(p, q):
    """Jensen-Shannon divergence, in bits, so the answer sits between 0 and 1."""
    m = [(pi + qi) / 2.0 for pi, qi in zip(p, q)]
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _jsd_counts(a, b):
    """D_JS between two tallies. 0 when either side is empty -- there is nothing
    to compare, which is not the same as "very different"."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    p, q = _normalise(a[:n]), _normalise(b[:n])
    return _jsd(p, q) if p and q else 0.0


def _runs(seq):
    """[(value, length), ...] for each unbroken stretch of the same value."""
    out = []
    for v in seq:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return [(v, n) for v, n in out]


def _log_bin(length, nbins=RUN_BINS):
    """Which doubling-width bin a run length falls in: 1 | 2-3 | 4-7 | 8-15 | ...
    Packet-level runs range from one packet to thousands, so equal-width bins
    would put almost everything in the last one."""
    return min(nbins - 1, int(math.log2(max(1, length))))


def _alphabet(states):
    """The distinct state labels present, as a sorted list."""
    return sorted(set(states))


def _transition_matrix(states):
    """Returns (labels, P, counts). P[i][j] = share of moves out of state i that
    went to state j -- the Markov transition matrix the design refers to."""
    labels = _alphabet(states)
    idx = {s: i for i, s in enumerate(labels)}
    k = len(labels)
    counts = [[0] * k for _ in range(k)]
    for a, b in zip(states, states[1:]):
        counts[idx[a]][idx[b]] += 1
    p = []
    for row in counts:
        total = sum(row)
        p.append([c / total for c in row] if total else [0.0] * k)
    return labels, p, counts


def _stationary(p, states=None, labels=None):
    """The stationary probabilities pi: the long-run share of time spent in each
    state. Found by starting from an even spread and repeatedly applying the
    transition matrix until it stops changing.

    A short recording can contain a state that is never left (a node that starts
    dropping and never stops), and then no stationary answer exists. In that case
    fall back to simply counting how often each state appeared, which is always
    defined and is what pi means in practice."""
    k = len(p)
    if k == 0:
        return []
    dead = any(sum(row) == 0 for row in p)
    if not dead:
        v = [1.0 / k] * k
        for _ in range(POWER_ITERS):
            nxt = [sum(v[i] * p[i][j] for i in range(k)) for j in range(k)]
            total = sum(nxt)
            if total <= 0:
                break
            nxt = [x / total for x in nxt]
            if max(abs(nxt[i] - v[i]) for i in range(k)) < 1e-12:
                return nxt
            v = nxt
        return v
    if states is not None and labels is not None:
        counts = [states.count(s) for s in labels]
        return _normalise(counts) or [1.0 / k] * k
    return [1.0 / k] * k

# == turning the per-packet record into F_t and D_t ==========================
def drop_indicators(forwarding):
    """D_t = 1 - F_t, exactly as the design defines it.

    The behavioural-state chain the Markov features (FTER, TEP, BCPE, SRH, MLTD) run on
    IS the F/D sequence itself -- the design defines the chain as "F <-> D transitions",
    so the forwarding list (or this drop list) is passed to those features directly, with
    NO extra state construction of our own.

    Note on TEP (change 8): on the RAW two-state F/D chain TEP is ~0 by construction --
    every two-state chain satisfies detailed balance. TEP is therefore fed the 3-symbol
    RUN-PHASE chain from run_phase_sequence() below, which contains the directed cycle
    0->1->2->0 that entropy production needs. That reuses SRH's "episode = run >= 2"
    convention; it injects no new information."""
    return [1 - f for f in forwarding]

# == benign reference distributions (built during warm-up, then frozen) ======
def run_length_histogram(drops, nbins=RUN_BINS):
    """Q_R: how long unbroken runs of dropping normally are."""
    h = [0] * nbins
    for value, length in _runs(drops):
        if value == 1:
            h[_log_bin(length, nbins)] += 1
    return h

# == 2. Forwarding Transition Entropy Rate ===================================
def forwarding_transition_entropy_rate(states):
    """FTER = -sum_i pi_i sum_j P_ij log2 P_ij

    In words: how unpredictable the node's switching between forwarding and
    dropping is, in bits per packet. Near 0 when behaviour is settled -- steadily
    forwarding, or steadily dropping. It rises when the node keeps flipping
    between the two, which is what deliberate on/off suppression looks like and
    what separates it from loss that just happens at random.

    Pass the F_t sequence (or D_t): those are the F <-> D transitions the design
    builds its transition matrix from."""
    if len(states) < 2:
        return 0.0
    labels, p, _ = _transition_matrix(states)
    pi = _stationary(p, states, labels)
    total = 0.0
    for i in range(len(labels)):
        row_h = -sum(x * math.log2(x) for x in p[i] if x > 0)
        total += pi[i] * row_h
    return total


# == 3. Drop-State Persistence Index =========================================
def drop_state_persistence(drops):
    """DSPI = P(D_{t+1}=1 | D_t=1) - P(D_{t+1}=1 | F_t=1)

    In words: after a drop, how much MORE likely is another drop than it would be
    after a successful forward? High means drops arrive in clumps -- the mark of
    burst-style blackholing. Around 0 means each drop is independent of the last,
    which is what ordinary line loss looks like. The sign is kept: a negative
    value means drops actively avoid each other.

    With no drops at all the answer is 0. With no successful forwards at all
    there is no second term to subtract, so the raw persistence is reported --
    otherwise a full blackhole, the most persistent case there is, would score 0
    exactly like a clean node."""
    n = len(drops)
    if n < 2:
        return 0.0
    dd = df = nd = nf = 0
    for t in range(n - 1):
        if drops[t] == 1:
            nd += 1
            dd += drops[t + 1]
        else:
            nf += 1
            df += drops[t + 1]
    if nd == 0:
        return 0.0
    if nf == 0:
        return dd / nd
    return dd / nd - df / nf


# == 4. Suppression Run-Length Divergence ====================================
def suppression_run_length_divergence(drops, baseline_hist, nbins=RUN_BINS):
    """SRLD = D_JS( P_R(r) || Q_R(r) )

    In words: are the loss episodes the wrong SHAPE? P_R is how long this
    window's drop runs are, Q_R is how long they normally are. Congestion loses a
    packet here and there; deliberate suppression holds down for a stretch. 0
    means the shape matches normal (and also means no drops at all -- nothing to
    compare), up to 1 when the two have nothing in common."""
    return _jsd_counts(run_length_histogram(drops, nbins), baseline_hist or [])


# == 5. Inter-Drop Temporal Irregularity =====================================
def inter_drop_irregularity(drops, times=None):
    """IDTI = sd(Delta_D) / (mean(Delta_D) + eps)

    Delta_D is the gap between one drop and the next, and this is the spread of those
    gaps expressed as a proportion of their average size -- so the answer describes the
    attacker's TIMING, not how much it drops. Near 0 means the gaps are all alike, a
    fixed periodic schedule. Large means they are wildly uneven. Needs at least three
    drops to have two gaps to compare.

    WHY NOT MAD/median, WHICH IS WHAT THE DESIGN TABLE WRITES. MAD is a ROBUST measure
    of spread -- its whole purpose is to ignore outliers. But the thing worth detecting
    here IS the outliers: structured intermittent suppression produces tiny gaps inside
    a burst and one enormous gap between bursts, and the median absolute deviation
    throws that enormous gap away as noise. Measured at the real capture settings,
    MAD/median separated normal from structured suppression by a factor of 1.06 -- it
    could not tell them apart at all (S0 0.722 vs S3 0.765). The coefficient of
    variation is the same quantity without the robustness, uses the same gaps and
    answers the same question, and separates them by 2.35x (S0 1.089 vs S3 2.564).

    Pass `times` (one timestamp per packet) for gaps in seconds; without it the
    gaps are counted in packets.

    CHANGE 9: with fewer than 3 drops there are not two gaps to compare, so the feature is
    UNDEFINED. Return None (an explicit missing marker), NOT 0.0 -- 0.0 is the most extreme
    value the feature can take (perfectly regular timing) and returning it fabricates a
    reading indistinguishable from a real one. The collector emits a companion IDTI_defined
    indicator and leaves the cell empty when this is None. The estimator (coefficient of
    variation) is unchanged."""
    idx = [i for i, d in enumerate(drops) if d == 1]
    if len(idx) < 3:
        return None
    if times is not None and len(times) >= len(drops):
        gaps = [times[idx[i + 1]] - times[idx[i]] for i in range(len(idx) - 1)]
    else:
        gaps = [float(idx[i + 1] - idx[i]) for i in range(len(idx) - 1)]
    mean = _mean(gaps)
    if mean <= 0:
        return None
    return math.sqrt(_pop_variance(gaps)) / (mean + EPS)


# == 6. Multi-Scale Suppression Burstiness ===================================
def multiscale_suppression_burstiness(drops, times=None, scales=None):
    """MSB = (1/K) sum_k log( 1 + Var[N_D(tau_k)] / E[N_D(tau_k)] )

    N_D(tau) is how many drops fall inside a chunk of size tau. Var/E compares how
    much that count JUMPS AROUND against how big it is on average: near 0 when
    drops are scattered evenly, large when they clump together.

    In words: are the drops lumpy? Doing it at several chunk sizes is the point --
    an attack can look mild inside one short chunk and obviously bursty once you
    step back and look at a longer one. Chunk sizes with fewer than two chunks are
    skipped.

    With `times`, tau is in seconds; without it, tau is a number of packets."""
    terms = []
    if times is not None and len(times) >= len(drops) and len(drops) > 1:
        for tau in (scales or MSB_TIME_SCALES):
            t0, t_end = times[0], times[len(drops) - 1]
            if tau <= 0 or t_end - t0 < 2 * tau:
                continue
            nchunks = int((t_end - t0) / tau)
            chunks = [0] * nchunks
            for i, d in enumerate(drops):
                if d:
                    c = int((times[i] - t0) / tau)
                    if 0 <= c < nchunks:
                        chunks[c] += 1
            e = _mean(chunks)
            if e > 0:
                terms.append(math.log(1.0 + _pop_variance(chunks) / e))
    else:
        n = len(drops)
        for tau in (scales or MSB_PACKET_SCALES):
            chunks = [sum(drops[i:i + tau]) for i in range(0, n - tau + 1, tau)]
            if len(chunks) < 2:
                continue
            e = _mean(chunks)
            if e > 0:
                terms.append(math.log(1.0 + _pop_variance(chunks) / e))
    return _mean(terms) if terms else 0.0

# == 14. Multi-Lag Transition Dependency =====================================
def multilag_transition_dependency(states, times, lags_sec=MLTD_LAGS_SEC, decay=MLTD_DECAY):
    """MLTD = sum_k a_k D_JS( P(X_t | X_{t-k}) || P(X_t) )

    In words: does what the node is doing now depend on what it was doing several
    steps back -- not just one step back? Near 0 when the past adds nothing beyond
    the overall picture. Positive when longer history matters, which is the mark
    of a very low-rate or periodic attack: too thinly spread to see one step at a
    time, and only visible once a longer stretch of behaviour is examined.

    P(X_t | X_{t-k}) is not one distribution but one per possible earlier state,
    so each lag's divergence is worked out for each earlier state and then
    averaged, weighted by how often that earlier state actually occurs.

    CHANGE 10: the lags are in SECONDS (lags_sec), not packets. Each is converted to a
    packet offset using THIS window's own arrival rate (rate = (n-1)/(t[-1]-t[0]);
    offset = round(k * rate)), so the horizon tracks the multi-second S2/S3 schedule MLTD
    is meant to see rather than BMC's sub-0.1-s scale (which is why the two were r=0.998).
    A lag whose offset falls outside [1, n-2] leaves no overlapping pairs and is SKIPPED
    (dropped from the weight sum) -- never contributing a spurious 0. Nearer lags count
    more and the used weights are renormalised to sum to 1, so MLTD stays in [0, 1]."""
    n = len(states)
    if n < 3 or times is None or len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    if span <= 0:
        return 0.0
    rate = (n - 1) / span
    offsets = []
    for k in lags_sec:
        o = int(round(k * rate))
        offsets.append(o if 1 <= o <= n - 2 else None)          # skip lags with no pairs
    ws = [decay ** i for i in range(len(lags_sec))]
    wsum = sum(w for w, o in zip(ws, offsets) if o)
    if not wsum:
        return 0.0
    labels = _alphabet(states)
    total = 0.0
    for w, lag in zip(ws, offsets):
        if not lag:
            continue
        past, present = states[:-lag], states[lag:]
        marginal = _normalise([present.count(s) for s in labels])
        if marginal is None:
            continue
        grouped = {}
        for prev, cur in zip(past, present):
            grouped.setdefault(prev, []).append(cur)
        term = 0.0
        for followers in grouped.values():
            cond = _normalise([followers.count(s) for s in labels])
            if cond is None:
                continue
            term += (len(followers) / len(present)) * _jsd(cond, marginal)
        total += (w / wsum) * term
    return total


# ============================================================================
# The four features added for the 10-D Behavioural Signature (NFD, FSMI, CFDI, CDDI).
# ============================================================================

# == D1. Normalized Forwarding Deficit =======================================
def normalized_forwarding_deficit(forwarding, benign_fwd_rate):
    """NFD = (E - F) / (E + eps), clamped to [0, 1].

    E = p_hat_fwd * n is how many packets a benign node WOULD have forwarded over the same
    n packets, using the forward rate frozen from the warm-up; F is how many this window
    actually forwarded. In words: what share of the forwarding a healthy node would have
    done is MISSING? 0 for a node forwarding at least its benign rate, up to 1 for a node
    that forwards nothing. This is D1 -- the direct "is forwarding abnormal?" question.

    p_hat_fwd is frozen per node from the attack-free warm-up and passed in here."""
    n = len(forwarding)
    if n == 0:
        return 0.0
    e = benign_fwd_rate * n
    f = sum(forwarding)
    nfd = (e - f) / (e + EPS)
    return max(0.0, min(1.0, nfd))


# == small maths helper for the D3 selectivity features ======================
def _mutual_information(xs, ys):
    """I(X; Y) in bits for a discrete X (any hashable labels) and a discrete Y. How much
    knowing X tells you about Y. 0 = nothing. Estimated from the empirical joint."""
    n = len(xs)
    if n < 2:
        return 0.0
    jx, jy, jxy = {}, {}, {}
    for a, b in zip(xs, ys):
        jx[a] = jx.get(a, 0) + 1
        jy[b] = jy.get(b, 0) + 1
        jxy[(a, b)] = jxy.get((a, b), 0) + 1
    mi = 0.0
    for (a, b), c in jxy.items():
        pab = c / n
        pa = jx[a] / n
        pb = jy[b] / n
        if pab > 0 and pa > 0 and pb > 0:
            mi += pab * math.log2(pab / (pa * pb))
    return max(0.0, mi)


def _gini(values):
    """Gini coefficient of a list of non-negative values, in [0, 1]. 0 = every value
    equal (no inequality), rising toward 1 as the mass concentrates on fewer entries."""
    vals = sorted(values)
    n = len(vals)
    s = sum(vals)
    if n == 0 or s <= 0:
        return 0.0
    cum = 0.0
    for i, v in enumerate(vals, 1):
        cum += i * v
    g = (2.0 * cum) / (n * s) - (n + 1.0) / n
    return max(0.0, min(1.0, g))


# == D3. Flow-Selectivity Mutual Information =================================
def flow_selectivity_mutual_information(flow_ids, drops):
    """FSMI = I(Flow ; Drop) in bits.

    In words: does knowing WHICH flow a packet belongs to tell you whether it was dropped?
    0 when every flow is dropped at the same rate (loss is flow-agnostic, as congestion is);
    positive when the node concentrates its drops on particular flows, which is the D3
    signature of a selective suppressor. Packets with flow_id < 0 (unknown flow) are
    excluded. Returns None (explicit missing) when fewer than two flows are present -- there
    is no selectivity to measure across a single flow."""
    xs, ys = [], []
    for f, d in zip(flow_ids, drops):
        if f is None or f < 0:
            continue
        xs.append(f)
        ys.append(1 if d else 0)
    if len(set(xs)) < 2:
        return None
    return _mutual_information(xs, ys)


# == D3. Cross-Flow Drop Inequality ==========================================
def cross_flow_drop_inequality(flow_ids, drops):
    """CFDI = Gini( { r_i } ),  r_i = D_i / (P_i + eps)  over flows with P_i > 0.

    r_i is flow i's own drop rate; the Gini of those rates measures how UNEQUALLY the loss
    is spread across flows. Low when every flow is dropped at a similar rate (a dominant
    blackhole drops everything equally and so is NOT selective); high when a few flows carry
    most of the loss. Flows that sent no packets in the window (P_i = 0) are EXCLUDED -- an
    absent flow has an undefined rate, and scoring it 0 would fabricate inequality. Returns
    None when fewer than two flows carried traffic.

    NOTE (documented limitation): CFDI is non-monotone in the aggregate drop rate -- benign
    < S2-selective > S3 > S4 -- and has a finite-sample benign floor at ~4 flows. Use a model
    that can represent a non-monotone relation; never threshold this column on its own."""
    P, D = {}, {}
    for f, d in zip(flow_ids, drops):
        if f is None or f < 0:
            continue
        P[f] = P.get(f, 0) + 1
        D[f] = D.get(f, 0) + (1 if d else 0)
    flows = [f for f in P if P[f] > 0]
    if len(flows) < 2:
        return None
    rates = [D[f] / (P[f] + EPS) for f in flows]
    return _gini(rates)


# == D4. Contextual Drop Decoupling ==========================================
def _solve_linear(a, b):
    """Solve the square system a x = b by Gaussian elimination with partial pivoting.
    Returns the solution list, or None if the matrix is singular / ill-conditioned."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col] / pv
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def _ols(rows, cols):
    """Ordinary least squares for y ~ design(cols). `rows` is a list of (n, D, Q); `cols`
    picks which predictors to use from ('1','n','Q'). Returns the coefficient list aligned
    to `cols`, or None on a singular normal-equation matrix."""
    def feat(r):
        n, D, Q = r
        vals = []
        for c in cols:
            vals.append(1.0 if c == '1' else (n if c == 'n' else Q))
        return vals
    k = len(cols)
    ata = [[0.0] * k for _ in range(k)]
    atb = [0.0] * k
    for r in rows:
        x = feat(r)
        y = r[1]                       # D is the target
        for i in range(k):
            atb[i] += x[i] * y
            for j in range(k):
                ata[i][j] += x[i] * x[j]
    return _solve_linear(ata, atb)


def fit_benign_drop_model(seconds):
    """Fit the frozen benign expected-drop model D_hat from warm-up per-second tuples.

    `seconds` is a list of (n, D, Q): packets, drops and the queue/congestion signal seen in
    one poll. Fits D_hat = a + b*n + c*Q by OLS. Falls back on a singular matrix: full ->
    a + b*n -> D_hat = p_hat * n. The returned model is a dict {'kind', 'coef'} and is meant
    to be frozen after the warm-up and passed to contextual_drop_decoupling for every row."""
    rows = [(float(n), float(D), float(Q)) for (n, D, Q) in seconds] if seconds else []
    if len(rows) >= 3:
        c = _ols(rows, ('1', 'n', 'Q'))
        if c is not None:
            return {'kind': 'full', 'coef': c}
        c = _ols(rows, ('1', 'n'))
        if c is not None:
            return {'kind': 'lin', 'coef': c}
    tot_n = sum(r[0] for r in rows)
    tot_D = sum(r[1] for r in rows)
    p = (tot_D / tot_n) if tot_n > 0 else 0.0
    return {'kind': 'rate', 'coef': [p]}


def benign_expected_drops(model, n, Q):
    """D_hat for a window of n packets under queue signal Q, from a frozen benign model.
    Clamped to >= 0 (a negative expected drop count is meaningless)."""
    if not model:
        return 0.0
    k = model['kind']
    c = model['coef']
    if k == 'full':
        dh = c[0] + c[1] * n + c[2] * Q
    elif k == 'lin':
        dh = c[0] + c[1] * n
    else:
        dh = c[0] * n
    return max(0.0, dh)


def contextual_drop_decoupling(n, D, Q, model):
    """CDDI = |D - D_hat| / (D + eps), clamped to [0, 1], over the WHOLE window (T = 1).

    In words: how much of this window's loss is UNEXPLAINED by benign conditions? D is the
    drops actually seen; D_hat is what the frozen benign load->loss model predicts for the
    same load and queue state. Near 0 when the loss matches what congestion alone would
    produce; toward 1 when far more (or far less) was lost than conditions justify -- the D4
    "can legitimate conditions explain the loss?" question. Computed once for the whole
    window rather than as a mean of sub-windows: at this density a 1-second sub-window is
    often drop-free, so the literal per-second mean divides by eps and blows up, and the
    whole-window form both removes that hazard and separates benign from attack far better.

    The clamp only binds on an unusually clean window (D_hat > 2D)."""
    dh = benign_expected_drops(model, n, Q)
    cddi = abs(D - dh) / (D + EPS)
    return max(0.0, min(1.0, cddi))
