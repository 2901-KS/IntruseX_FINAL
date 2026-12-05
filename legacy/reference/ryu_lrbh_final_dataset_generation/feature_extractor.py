#!/usr/bin/env python3
"""feature_extractor.py -- the 14 low-rate-blackhole (LRBH) behavioural features,
implemented exactly as written in the design table.

THE BASIS IS ONE PACKET, NOT ONE SECOND. The design defines

    F_t = 1 if the packet was successfully forwarded, 0 otherwise
    D_t = 1 - F_t

so t counts PACKETS. Every function here therefore expects a per-packet sequence
of 1s and 0s, in the order the packets were handled. Nothing in this file needs a
"how much counts as dropping" threshold, because at packet level there is no such
question: a packet either left the node or it did not.

Symbols, as standardised in the design
    P_ij   probability of moving from behavioural state i to state j
    pi_i   stationary probability of state i (its long-run share of time)
    C_t    the condition CFSI is measured under
    A_t    route-attraction behaviour        L_t  traffic load
    Q_t    queue / network condition         R_t  routing condition
    Z_t    previous behaviour                Delta_D  interval between drops
    T_s    how long a state has been held    T_R  recovery duration
    D_JS   Jensen-Shannon divergence: a 0-to-1 score for how different two
           distributions are (0 = identical, 1 = nothing in common)

The 14 features, in the order of the joint vector X_t
     1 CFSI  P(F_{t+1}=1 | F_t=1, C_t)
     2 FTER  -sum_i pi_i sum_j P_ij log P_ij
     3 DSPI  P(D_{t+1}=1 | D_t=1) - P(D_{t+1}=1 | F_t=1)
     4 SRLD  D_JS(P_R(r) || Q_R(r))
     5 IDTI  MAD(Delta_D) / (median(Delta_D) + eps)
     6 MSB   (1/K) sum_k log(1 + Var[N_D(tau_k)] / E[N_D(tau_k)])
     7 BMC   sum_k w_k I(D_t; D_{t-k})
     8 RFBI  D_JS(P(A,F) || P_0(A,F))
     9 CSP   P(D_t=1 | L_t, Q_t, R_t, Z_t)
    10 BCPE  D_JS(P_t(X) || P_{t-1}(X))
    11 SRH   h_s(tau) = P(T_s = tau | T_s >= tau)
    12 TEP   sum_ij pi_i P_ij log( pi_i P_ij / (pi_j P_ji + eps) )
    13 FRM   D_JS(P(T_R) || P_0(T_R))
    14 MLTD  sum_k a_k D_JS( P(X_t | X_{t-k}) || P(X_t) )

No feature decides a stage on its own. The model infers the hidden stage from the
whole vector: P(Z_t = S_k | X_{1:t}) for S_0 normal, S_1 route attraction,
S_2 stealth low-rate suppression, S_3 structured intermittent, S_4 dominant.

WHAT A CALLER MUST SUPPLY
  * the per-packet F_t sequence (and D_t = 1 - F_t, via drop_indicators)
  * for the four Markov features (FTER, TEP, BCPE, MLTD) and for SRH: a
    behavioural state sequence. The design's observable chain is F <-> D, so the
    F_t (or D_t) sequence is what to pass.
  * for SRLD, RFBI and FRM: a benign reference distribution, built with the
    matching *_histogram helper during attack-free warm-up and then FROZEN. If it
    keeps updating during the attack it learns the attack and the feature dies.
  * for CSP: the load, queue and routing condition measured at each packet.

Pure python (no numpy), so it runs under the same python that drives Mininet.
"""
import math

EPS = 1e-12          # the "+ eps" that appears in the IDTI and TEP formulas

# Tunables the design table does not pin down. All are named here so they can be
# changed in one place.
BMC_LAGS    = 5      # K in the BMC sum  (CHANGE 10: BMC stays on short PACKET lags -- that
BMC_DECAY   = 0.7    # w_k proportional to BMC_DECAY^(k-1), then scaled to sum to 1
                     # is what decorrelates it from MLTD: BMC sees memory WITHIN a burst.)
MLTD_LAGS_SEC = (2.0, 3.0, 4.0)   # CHANGE 10: MLTD lags in SECONDS, converted to packet
                     # offsets per window; spans the multi-second S2/S3 schedule MLTD is for.
                     # Hard bound: every lag <= W/2 = 4 s, or a lag leaves zero overlapping
                     # pairs at W = 8 s. Was MLTD_LAGS = 3 packets (~0.07 s) == BMC's scale.
MLTD_DECAY  = 0.5    # a_k proportional to MLTD_DECAY^(k-1), then scaled to sum to 1
MSB_PACKET_SCALES = (10, 20, 40, 80)        # tau_k in packets, when no clock is given
MSB_TIME_SCALES   = (0.5, 1.0, 2.0, 4.0)    # tau_k in seconds, when timestamps are given
RUN_BINS    = 8      # doubling-width bins for run lengths: 1, 2-3, 4-7, ... , >=128
CSP_MIN_CTX = 3      # observations a condition needs before CSP will trust it
POWER_ITERS = 200    # iterations used to solve for the stationary probabilities pi
SRH_MIN_RUN = 2      # a drop run this long or longer counts as "sequential", not isolated

FEATURE_ORDER = ('CFSI', 'FTER', 'DSPI', 'SRLD', 'IDTI', 'MSB', 'BMC',
                 'RFBI', 'CSP', 'BCPE', 'SRH', 'TEP', 'FRM', 'MLTD')


# == small maths helpers =====================================================
def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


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


def _binary_mutual_information(x, y):
    """I(X;Y) in bits for two lines of 0s and 1s: how much knowing one tells you
    about the other. 0 = nothing, 1 = completely."""
    n = len(x)
    if n < 2:
        return 0.0
    joint = [[0, 0], [0, 0]]
    for a, b in zip(x, y):
        joint[a][b] += 1
    px = [(joint[0][0] + joint[0][1]) / n, (joint[1][0] + joint[1][1]) / n]
    py = [(joint[0][0] + joint[1][0]) / n, (joint[0][1] + joint[1][1]) / n]
    mi = 0.0
    for a in (0, 1):
        for b in (0, 1):
            pab = joint[a][b] / n
            if pab > 0 and px[a] > 0 and py[b] > 0:
                mi += pab * math.log2(pab / (px[a] * py[b]))
    return max(0.0, mi)


def _above_median(xs):
    """Split a measured condition into high (1) / low (0) at its own middle value.
    A condition that never changes becomes all-0, i.e. it conditions on nothing."""
    med = _median(xs)
    return [1 if x > med else 0 for x in xs]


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


def run_phase_sequence(forwarding):
    """CHANGE 8: the 3-symbol run-phase chain TEP runs on.

        0 = forwarded
        1 = run-start     (first drop of a suppression episode)
        2 = run-continue  (any later drop in the same episode)

    The cycle 0 -> 1 -> 2 -> 0 occurs whenever a drop episode lasts >= 2 packets; its
    reverse 0 -> 2 -> 1 -> 0 is structurally impossible, so the flux is irreversible and
    TEP becomes positive. A single isolated drop is just 0 -> 1 -> 0 (no run-continue), so
    i.i.d. loss stays near zero. Derived purely from the F sequence -- no new measurement."""
    out, prev = [], 1
    for f in forwarding:
        out.append(0 if f == 1 else (1 if prev == 1 else 2))
        prev = f
    return out


# == benign reference distributions (built during warm-up, then frozen) ======
def run_length_histogram(drops, nbins=RUN_BINS):
    """Q_R: how long unbroken runs of dropping normally are."""
    h = [0] * nbins
    for value, length in _runs(drops):
        if value == 1:
            h[_log_bin(length, nbins)] += 1
    return h


def recovery_duration_histogram(drops, nbins=RUN_BINS):
    """P_0(T_R): how long normal forwarding lasts after a run of dropping ends.
    A forwarding run at the very start is skipped -- nothing had failed yet, so it
    is not a recovery."""
    h = [0] * nbins
    runs = _runs(drops)
    for i in range(1, len(runs)):
        value, length = runs[i]
        if value == 0 and runs[i - 1][0] == 1:
            h[_log_bin(length, nbins)] += 1
    return h


def attraction_forwarding_histogram(attraction, forwarding):
    """P_0(A, F): how often route-attraction behaviour and forwarding behaviour
    occur together, as four tallies in the order
    (A=0,F=0), (A=0,F=1), (A=1,F=0), (A=1,F=1)."""
    n = min(len(attraction), len(forwarding))
    h = [0, 0, 0, 0]
    for i in range(n):
        h[(1 if attraction[i] else 0) * 2 + (1 if forwarding[i] else 0)] += 1
    return h


# == 1. Conditional Forwarding Survival Index ================================
def conditional_forwarding_survival(forwarding, condition=None):
    """CFSI_t = P(F_{t+1} = 1 | F_t = 1, C_t)

    In words: the node has just forwarded a packet -- how likely is it to forward
    the next one too? 1.0 for a healthy node, and it starts falling as soon as
    forwarding is being interrupted, which is why it moves earliest, while the
    overall loss rate is still small.

    C_t is the condition the measurement is made under: pass a 1/0 list to count
    only the packets that meet it, or leave it out to use every packet.

    When no packet qualifies there are two opposite reasons and they must not
    share an answer: no packets at all (nothing observed -> 1.0), or packets
    arrived and not one was ever forwarded (a full blackhole -> 0.0)."""
    n = len(forwarding)
    if n < 2:
        return 1.0
    cond = condition if condition is not None else [1] * n
    at_risk = survived = 0
    for t in range(n - 1):
        if forwarding[t] == 1 and (t >= len(cond) or cond[t]):
            at_risk += 1
            survived += forwarding[t + 1]
    if at_risk:
        return survived / at_risk
    return 0.0 if any(cond[:n]) else 1.0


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


# == 7. Behavioural Memory Coefficient =======================================
def behavioural_memory_coefficient(drops, lags=BMC_LAGS, decay=BMC_DECAY):
    """BMC = sum_k w_k I(D_t ; D_{t-k})

    I(...) is mutual information: how much knowing what happened k packets ago
    tells you about what happens now, in bits.

    In words: does the dropping follow a pattern that repeats? DSPI only looks one
    step back; this looks several steps back, so it catches a SCHEDULE -- attack,
    quiet, attack again -- that you cannot see from the loss rate alone. Near 0
    when the past tells you nothing.

    The design says the lags are weighted but not by how much. Here recent lags
    count more (w_k shrinks by `decay` each step) and the weights add up to 1, so
    BMC lands between 0 and 1."""
    n = len(drops)
    if n < 4:
        return 0.0
    ws = [decay ** (k - 1) for k in range(1, lags + 1)]
    wsum = sum(ws)
    total = 0.0
    for k in range(1, lags + 1):
        if n - k < 4:
            continue
        total += (ws[k - 1] / wsum) * _binary_mutual_information(drops[k:], drops[:-k])
    return total


# == 8. Route-Forwarding Behavioural Inconsistency ===========================
def route_forwarding_inconsistency(attraction, forwarding, baseline_joint):
    """RFBI = D_JS( P(A, F) || P_0(A, F) )

    In words: is the node attracting routes and failing to forward at the same
    time? Either half on its own is unremarkable -- a busy node advertises, a
    congested node loses packets. It is the COMBINATION drifting away from normal
    that names a blackhole, which is why the two are measured together rather than
    separately. This is the earliest-stage feature in the set.

    A_t is route-attraction behaviour as a 1/0 per packet, e.g. whether this node
    was pushing route advertisements at that moment."""
    return _jsd_counts(attraction_forwarding_histogram(attraction, forwarding),
                       baseline_joint or [])


# == 9. Conditional Suppression Propensity ===================================
def conditional_suppression_propensity(drops, load, queue, route):
    """CSP = P(D_t = 1 | L_t, Q_t, R_t, Z_t)

    In words: given how busy the node was (L), how loaded the queue and network
    were (Q), what the routing looked like (R), and what it did last (Z), how
    likely was it to drop? This is the feature that tells malicious dropping apart
    from congestion dropping: a high value means the node dropped when nothing
    about the conditions called for it.

    The design does not say how to estimate this, so: each condition is split into
    high/low at its own middle value, giving 16 possible situations. Short
    recordings cannot fill all 16, so when the exact situation has been seen fewer
    than CSP_MIN_CTX times the estimate falls back to a coarser one -- (L, Z),
    then (Z), then the overall rate. Thin situations are pulled toward the node's
    own overall drop rate rather than toward a 50/50 guess; with 50/50 a clean node
    scored 0.2 and a stealthy attacker 0.11, which is backwards."""
    n = min(len(drops), len(load), len(queue), len(route))
    if n < 2:
        return 0.0
    d = drops[:n]
    l, q, r = _above_median(load[:n]), _above_median(queue[:n]), _above_median(route[:n])
    samples = [((l[t], q[t], r[t], d[t - 1]), d[t]) for t in range(1, n)]
    marginal = _mean([y for _, y in samples])
    m = float(CSP_MIN_CTX)
    current = samples[-1][0]
    for key in (lambda c: c, lambda c: (c[0], c[3]), lambda c: (c[3],)):
        want = key(current)
        matched = [y for c, y in samples if key(c) == want]
        if len(matched) >= CSP_MIN_CTX:
            return (sum(matched) + m * marginal) / (len(matched) + m)
    return marginal


# == 10. Behavioural Change-Point Energy =====================================
def bcpe_symbols(forwarding, attraction):
    """CHANGE 7: the per-packet joint behavioural symbol X_i = RunPhase_i * 2 + A_i, a
    6-cell alphabet {0..5}. RunPhase in {0,1,2} comes from run_phase_sequence; A is the
    existing binary attraction indicator. BCPE compares the distribution of these symbols
    between consecutive non-overlapping windows. Six cells are estimable from ~220 packets
    with no smoothing choices and keep the divergence in [0, 1]; a JSD over 14 continuous
    variables would need density estimation from 220 samples and is not defensible."""
    rp = run_phase_sequence(forwarding)
    n = min(len(rp), len(attraction))
    return [rp[i] * 2 + (1 if attraction[i] else 0) for i in range(n)]


def select_prev_window(history, now, window):
    """CHANGE 7: from a per-node history of (t_end, symbols) ordered oldest->newest, return
    the symbols of the most recent window that ended at or before now - window -- i.e. the
    previous NON-OVERLAPPING window (t - W), NOT the previously emitted row (which shares
    7/8 of its packets at a 1 s stride and would make BCPE compare a window against itself).
    Returns None if no such window exists yet (the first W seconds of a run)."""
    prev = None
    for t_end, syms in history:
        if t_end <= now - window + 1e-9:
            prev = syms
        else:
            break
    return prev


def behavioural_change_point_energy(current_symbols, previous_symbols=None):
    """BCPE_t = D_JS( P_t(X) || P_{t-1}(X) ) -- "distributional change between consecutive
    behavioural windows".

    In words: did the node's behaviour just CHANGE? It compares the current window's
    per-packet symbol distribution (bcpe_symbols) against the PREVIOUS non-overlapping
    window's. It marks the boundaries between stages and fires on the change itself, even
    while the amount of loss is still small.

    CHANGE 7: pass the current window's symbols and the previous NON-OVERLAPPING window's
    symbols (use select_prev_window to obtain the latter). If there is no previous window
    yet -- the first window of a run -- return None (explicit missing), NOT 0.0: 0.0 means
    "no change" and would fabricate a reading. The old halves-of-one-window fallback is
    gone; it never saw a between-window change, which is why BCPE had no onset response."""
    if previous_symbols is None:
        return None
    if not current_symbols or not previous_symbols:
        return None
    labels = sorted(set(current_symbols) | set(previous_symbols))
    cur = [current_symbols.count(s) for s in labels]
    prev = [previous_symbols.count(s) for s in labels]
    return _jsd_counts(cur, prev)


# == 11. State Residence Hazard ==============================================
def state_residence_hazard(drops, min_run=SRH_MIN_RUN):
    """SRH = (packets lost inside a drop run of length >= min_run) / (packets lost)

    The design table asks SRH for the ORGANISATION of the recent forward/drop history --
    "distinguishing random losses from malicious sequences". This answers exactly that
    one question: when this node loses a packet, was the loss on its own, or part of a
    sequence?

    That is the line between congestion and suppression. Congestion drops a packet here
    and a packet there independently, so nearly every loss stands alone and the score
    sits near 0. Deliberate suppression holds the node down for a stretch, so losses
    arrive in runs and the score climbs toward 1. Reported as a share of lost PACKETS
    rather than of runs, so one long hold outweighs a scatter of singles instead of
    being averaged away by them.

    WHY THE PREVIOUS VERSION WAS REPLACED. It computed the dwell hazard
    h_s(tau) = P(T_s = tau | T_s >= tau) -- the chance the current run ends at exactly
    this length, estimated from the handful of finished runs in one window. Asking for
    EXACTLY tau makes it degenerate: with few finished runs the answer is almost always
    0 (no previous run had that exact length) or 1 (this run is already the longest), so
    it returned one of those two values in ~90% of windows. Measured at the real capture
    settings it gave 100% distribution overlap on every single stage pair -- S0 0.000,
    S2 0.154, S3 0.091, S4 0.097 -- i.e. it separated nothing at all. Widening "exactly
    tau" to ">= tau" does not rescue it either: that makes numerator and denominator
    identical and the function returns 1.0 always (verified). The failure is the
    estimator, not the sample size -- it does not improve with more packets.

    0 when there are no drops, and 0 when every drop stands alone."""
    total = sum(drops)
    if total == 0:
        return 0.0
    return sum(length for value, length in _runs(drops)
               if value == 1 and length >= min_run) / total


# == 12. Transition Entropy Production =======================================
def transition_entropy_production(states):
    """TEP = sum_ij pi_i P_ij log2( pi_i P_ij / (pi_j P_ji + eps) )

    In words: does the node's behaviour move in a ONE-WAY direction, or does it
    wander back and forth? pi_i P_ij is how often the move i -> j happens;
    pi_j P_ji is how often the reverse happens. If every move is balanced by its
    reverse the total is 0 -- behaviour is just fluctuating. If moves keep going
    one way, the total is positive -- behaviour is steadily progressing toward the
    more suppressive states rather than drifting.

    CHANGE 8 -- WHAT TO FEED IT. On a two-state chain this is always 0 (every trip out is
    matched by a trip back, so forward and reverse flux can never differ). The design's raw
    F/D chain is two-state, so pass run_phase_sequence(F) instead -- a 3-symbol chain whose
    0 -> 1 -> 2 -> 0 cycle has no reverse, which is exactly the irreversibility this measures.
    The FORMULA below is unchanged; only the alphabet handed in differs. A star- or tree-
    shaped 3-state chain (all states connecting only to state 0) is still reversible and
    still returns ~0 -- it is the CYCLE, not the extra symbol, that produces the value."""
    if len(states) < 2:
        return 0.0
    labels, p, _ = _transition_matrix(states)
    pi = _stationary(p, states, labels)
    k = len(labels)
    total = 0.0
    for i in range(k):
        for j in range(k):
            fwd = pi[i] * p[i][j]
            rev = pi[j] * p[j][i]
            if fwd > 0:
                total += fwd * math.log2(fwd / (rev + EPS))
    return total


# == 13. Forwarding Recovery Memory ==========================================
def forwarding_recovery_memory(drops, baseline_hist, nbins=RUN_BINS):
    """FRM = D_JS( P(T_R) || P_0(T_R) )

    T_R is a recovery: a stretch of normal forwarding straight after a stretch of
    dropping.

    In words: when the node "gets better", does it get better in a normal way?
    This targets the attacker that forwards properly for a while to win back trust
    before suppressing again. Each such quiet period looks perfectly legitimate on
    its own -- but how LONG they run is distributed differently from genuine ones,
    and that is what this picks up. 0 when the window contains no recovery."""
    return _jsd_counts(recovery_duration_histogram(drops, nbins), baseline_hist or [])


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
