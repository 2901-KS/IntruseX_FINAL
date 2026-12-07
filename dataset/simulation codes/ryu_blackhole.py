#!/usr/bin/env python3
"""ryu_blackhole.py -- Low-Rate Blackhole (LRBH) attack controller.

LRBH = Route Extraction + Selective Suppression + Temporal Camouflage. The attack
node (G = s8) is a SELECTIVE dropper, never a total one: it forwards most packets and
withholds only a fraction, in patterns that change with the attack STAGE. The stages
are the five from the design:

    S0 Normal Forwarding            -- forwards; only ~4% natural (congestion) loss
    S1 Route Attraction/Preparation -- floods a fake route advertisement to attract
                                       routes, but STILL forwards normally
    S2 Stealth Low-Rate Suppression -- drops a low, sparse fraction (~10-20%)
    S3 Structured Intermittent BH   -- drops in an organised Quiet/Burst/Recovery rhythm
    S4 Dominant Blackhole           -- drops the large majority (drawn from ~85-98%)

WHY THIS IS NOT THE OLD DESIGN
  * No 100% absorption (that is the CLASSICAL blackhole, a different case).
  * No traffic concentration, no downstream starvation, NO RATE DOUBLING. Route
    attraction is now a BEHAVIOURAL event only: G advertises the fake route and the
    controller records the route flip (this feeds features A_t and R_t), but packets
    are NOT physically diverted. G handles only its own normal share.
  * Stages are NOT a fixed forward-only timer. A weighted free walk moves between any
    stages (including backward and jumps) with random per-stage durations -- matching
    the design's "they will try to switch between the stages during the attack itself".

HOW FEATURES SEE IT
  The three forwarding nodes on the two paths -- H(s7), G(s8), I(s9) -- punt their
  DST-bound UDP data to the controller, which decides forward/drop PER PACKET and logs
  (time, forwarded) per node. H and I are honest (natural loss only); G runs the stage
  machine. The collector turns those per-packet logs into the 14 behavioural features.
  Honest H/I give the normal-class reference; G gives normal (S0) and attack (S1-S4).

TOPOLOGY (topology.py, unchanged): SRC multi-homed; upper SRC->A->B/C->H->I->DST,
lower SRC->D->E/F->G->I->DST; both paths merge at I. The s7<->s8 wire exists but is
now IDLE (the old design's diversion path; kept only so topology.py need not change).
"""
import json, os, random, struct, time
from collections import deque
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, udp
from ryu.lib import hub, addrconv
from ryu.app.wsgi import ControllerBase, WSGIApplication, route
from webob import Response

INSTANCE = 'blackhole_app'

# ---- identities ----
SRC_MAC  = '00:00:00:00:00:01'    # SRC-eth0 -> s1(A)   [W1]
SRC2_MAC = '00:00:00:00:00:0a'    # SRC-eth1 -> s4(D)   [W2]
DST_MAC = '00:00:00:00:00:09'
GBH_MAC = '00:00:00:00:00:08'
GBH_DPID = 8
# CHANGE 2: honest forwarding nodes H(s7) and I(s9) also originate advertisements now, so
# RFBI's benign baseline P0(A,F) is not degenerate. Give each a source MAC (not a real
# host: hosts are ...01/...0a/...09) and map it to its dpid so _count_adv attributes the
# frame correctly instead of falling back to the receiving switch's dp.id.
H_MAC = '00:00:00:00:00:07'         # s7 (H), honest
I_MAC = '00:00:00:00:00:0b'         # s9 (I), honest
MAC_TO_DPID = {GBH_MAC: GBH_DPID, H_MAC: 7, I_MAC: 9}   # attribute an advertisement to its sender
NODE_ADV_MAC = {7: H_MAC, 8: GBH_MAC, 9: I_MAC}         # dpid -> the MAC it advertises under
PROBE_ETHERTYPE = 0x8888          # carries the route advertisement (fake RREQ)

# The monitored forwarding nodes and the port each uses to reach the next hop toward
# DST. All three happen to forward out port 3 (H->I, G->I, I->DST).
MONITORED = {7: 3, 8: 3, 9: 3}    # dpid -> out_port toward DST

# ---- the route advertisement (fake RREQ), same wire format as gen_traffic.py ----
#     magic 'BHNT', version, msg_type, seq_no, hop_count, src_id, dst_id, plen
ADV_HDR     = struct.Struct('!4sBBIBBBH')
ADV_MAGIC   = b'BHNT'
ADV_VERSION = 1
MSG_RREQ, MSG_RREP = 1, 2
DST_ID, GBH_ID = 9, 8
GENUINE_DST_SEQ, GENUINE_HOP_COUNT = 12, 2      # H's real route (before the lie)
FAKE_DST_SEQ, FAKE_HOP_COUNT = 4294967295, 1    # the lie: freshest + shortest

# ---- static forwarding (verified against topology.py addLink order) ----
FWD_TO_DST  = {2: 2, 3: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3}  # eth_dst=DST  -> out_port
FWD_TO_SRC  = {9: 1, 7: 1, 2: 1, 1: 1}   # eth_dst=SRC-eth0 -> back up the upper path
FWD_TO_SRC2 = {9: 2, 8: 1, 5: 1, 4: 1}   # eth_dst=SRC-eth1 -> back down the lower path
S1_TO_B_PORT, S1_TO_C_PORT = 2, 3        # s1(A) -> s2(B) / s3(C)
S4_TO_E_PORT, S4_TO_F_PORT = 2, 3        # s4(D) -> s5(E) / s6(F)

# ---- normal-mode path pinning (unchanged: keeps every PDF edge fed) ----
TRAFFIC_SPORT_BASE = 20000
PIN_S1 = {0: S1_TO_B_PORT, 1: S1_TO_B_PORT, 2: S1_TO_C_PORT, 3: S1_TO_C_PORT}
PIN_S4 = {4: S4_TO_E_PORT, 5: S4_TO_E_PORT, 6: S4_TO_F_PORT, 7: S4_TO_F_PORT}
ECMP_GROUP_S1, ECMP_GROUP_S4 = 1, 4

# ---- priorities ----  (MONITOR punts UDP-to-DST above the plain forward)
PRIO_MISS, PRIO_ARP, PRIO_FWD, PRIO_PIN, PRIO_PROBE, PRIO_MONITOR = 0, 10, 20, 25, 30, 40

STATS_INTERVAL = 0.25
PROBE_ROUNDS, PROBE_BURST = 6, 2
PROBE_MIN_GAP, PROBE_MAX_GAP = 0.4, 0.9
# CHANGE 2: benign advertisement chatter. Every monitored node emits a genuine (route-
# losing) advertisement at exponential gaps with mean ADV_BG_MEAN_GAP (~8 s -> ~0.10-0.12
# probability that any given 1-s interval carries one, matching the reference config).
# G's S1 cadence is drawn PER VISIT from G_S1_GAP_RANGE so its advertisement intensity
# varies within and between visits (breaks the old A==1-for-every-S1-second saturation).
# Each node advertises out a port that reaches a neighbour switch which punts PROBE frames
# to the controller; PRIO_PROBE outputs only to CONTROLLER, so nothing is forwarded onward.
ADV_BG_MEAN_GAP = 8.0
G_S1_GAP_RANGE  = (0.3, 2.5)
ADV_EMIT_PORTS  = {7: (3,), 8: (1, 2), 9: (1,)}   # dpid -> port(s) toward a punting neighbour

# =========================== LRBH stage model ===============================
S0, S1, S2, S3, S4 = 0, 1, 2, 3, 4
STAGE_NAMES = {S0: 'S0_normal', S1: 'S1_attraction', S2: 'S2_stealth',
               S3: 'S3_intermittent', S4: 'S4_dominant'}

# Baseline natural (congestion) loss present at EVERY node, attack or not -- the
# design's "normal forwarding, a few percent lost". S0 and S1 show only this.
# CHANGE 6 (was 0.04): for i.i.d. loss FTER = H(p) exactly; H(0.04)=0.242 sits ABOVE the
# professor's benign FTER band 0.08-0.21, and CSP(S0) landed at 0.039 above its 0.00-0.03
# band. The band inverts to p in [0.010, 0.033]; 0.03 puts FTER(S0) and CSP(S0) in band.
BASE_LOSS = 0.03

# Attack-stage drop rates are RANGES, not fixed magic numbers. A fresh target is drawn
# from the range on EACH visit to the stage (per-episode), so different attack episodes
# drop at different rates and a detector cannot just learn "15% == attack".
#   S2 stealth  -> the design's "10-20 of 100 dropped".
#   S3 burst    -> how hard the node drops INSIDE a burst. S3's identity is the TEMPORAL
#                  Quiet/Burst/Recovery pattern (below), so the overall S3 loss EMERGES
#                  from the burst/recovery timing, not from a single percentage.
#   S4 dominant -> "majority of packets dropped". The figure only says "majority", so the
#                  exact high range is a documented SIMULATION parameter, kept dominant.
S2_DROP_RANGE  = (0.10, 0.20)
S3_BURST_RANGE = (0.70, 0.95)
S4_DROP_RANGE  = (0.85, 0.98)
# CHANGE 1: S2 is quasi-periodic PAIRS, not i.i.d. Bernoulli. The 10-20% band above is
# preserved exactly (p still drawn from S2_DROP_RANGE); only the ARRANGEMENT in time
# changes -- drops arrive as 2-packet events spaced ~S2_EVENT_LEN/p packets apart, with
# a jittered period. Two packets is the smallest event that registers as an episode under
# SRH's run>=2 convention, and ~20x shorter than S3's bursts, so S2 and S3 stay separated.
S2_EVENT_LEN = 2       # packets dropped per suppression event
S2_JITTER    = 0.35    # sd of the period as a fraction of the period
# Flow-selective suppression (D3). On entry to S2/S3/S4 the attacker draws a selectivity
# strength sigma and a number of targeted flows k, then concentrates its drops on those k
# flows while holding the AGGREGATE drop rate exactly constant:
#     p_target = p * (1 + sigma*(n-k)/k)      p_other = p * (1 - sigma)
#     mean over flows = p                     (exact -- no stage parameter is retuned)
# sigma is capped by the headroom that keeps p_target <= 1:
#     sigma_eff = min(sigma_drawn, (1/p - 1) * k/(n-k))
# Applied only when p > BASE_LOSS, so S0, S1 and S3's quiet/recovery phases are untouched.
# The full sigma range (incl. ~0) is drawn per visit so FSMI/CFDI are not a stand-alone
# stage oracle -- exactly as the drop-rate ranges are re-drawn per visit.
SEL_SIGMA_RANGE = (0.0, 0.90)
SEL_K_CHOICES   = (1, 2)
S3_PHASES = ('quiet', 'burst', 'recovery')
S3_PHASE_SECONDS = {'quiet': (2.0, 4.0), 'burst': (1.0, 2.0), 'recovery': (2.0, 4.0)}
S3_PHASE_INT = {'quiet': 0, 'burst': 1, 'recovery': 2}   # CHANGE 13: compact per-packet log

STAGES = (S0, S1, S2, S3, S4)
# CHANGE 4: uniform coverage-driven transition matrix (replaces the hand-weighted one).
# P(self) = 0.10, P(each other stage) = 0.225. Stationary distribution is uniform
# (pi = 0.20 each) and every ordered pair has probability 0.20 x 0.225 = 0.045, so all 25
# transitions (20 off-diagonal + 5 self) are actually sampled -- the old matrix left 7 of
# 25 structurally impossible (S0->S4, S4->S1, all self-transitions). Self-transitions are
# INCLUDED because attack parameters are re-drawn on stage entry, so a repeat visit is a
# genuine within-stage regime change and a useful positive case for BCPE.
STAGE_TRANS = {i: {j: (0.10 if i == j else 0.225) for j in STAGES} for i in STAGES}
# Per-stage dwell time (seconds), Gamma(shape, scale) rejection-sampled into [min, max].
#
# CHANGE 3: every minimum must be >= 2W = 16 s. Purity of a single visit of duration D is
# (D - W)/D; at D = W it is ZERO -- a visit as long as the 8 s window can never yield one
# clean sample. The old minima (5/15/12/12/8 s) were all below 16 s, so ~48% of windows
# were stage-mixed. Durations deliberately DIFFER per stage (LRBH is Temporal Camouflage:
# most time camouflaged in S2/S3, least exposed in S4), but the ranges overlap heavily
# (all five share [20,35] s) so duration informs a semi-Markov layer without ever
# identifying a stage on its own. Measured: window purity 55.5% -> 72.4%.
#     (gamma_shape, gamma_scale, min_seconds, max_seconds)
STAGE_DWELL = {
    S0: (6.0, 4.0, 16.0, 45.0),   # mean 26 s
    S1: (6.0, 4.0, 16.0, 40.0),   # mean 25 s  -- setup phase
    S2: (8.0, 5.0, 20.0, 70.0),   # mean 40 s  -- stealth persistence, longest
    S3: (7.0, 5.0, 20.0, 60.0),   # mean 36 s
    S4: (5.0, 4.0, 16.0, 35.0),   # mean 23 s  -- highest exposure, shortest
}


def weighted_choice(dist, rng):
    """Pick a key from {key: probability} using rng (a random.Random)."""
    r = rng.random()
    cum = 0.0
    for key, p in dist.items():
        cum += p
        if r <= cum:
            return key
    return next(iter(dist))                       # rounding fallback


def gamma_duration(shape, scale, lowest, highest, rng):
    """A random duration, Gamma-distributed, rejection-sampled into [lowest, highest]
    (rejection, not clip -- clipping piles out-of-range mass onto the endpoints, which
    a duration model must not be fed)."""
    for _ in range(200):
        v = rng.gammavariate(shape, scale)
        if lowest <= v <= highest:
            return v
    return min(highest, max(lowest, rng.gammavariate(shape, scale)))


def stage_drop_prob(stage, s3_phase, cur_drop, cur_burst):
    """Per-packet drop probability at the attack node, using the per-visit targets drawn
    on stage entry (cur_drop for S2/S4, cur_burst for an S3 burst). S3 depends on its
    Quiet/Burst/Recovery phase. Pure function -- unit-tested without ryu."""
    if stage == S3:
        return cur_burst if s3_phase == 'burst' else BASE_LOSS
    if stage in (S2, S4):
        return cur_drop
    return BASE_LOSS                     # S0, S1: normal forwarding (natural loss only)


class BlackholeController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths = {}
        # CHANGE 14: optional per-run seed via the LRBH_SEED env var so the stage walk is
        # reproducible and the seed can be recorded in manifest_<run>.json. Unset -> OS
        # entropy (runs still differ). This does NOT reintroduce the rejected BASE_LOSS
        # config path; it only seeds the RNG and changes no stage behaviour.
        _seed = os.environ.get('LRBH_SEED')
        self.seed = int(_seed) if (_seed not in (None, '')) else None
        self.rng = random.Random(self.seed)
        self.blackhole_active = False
        self.stage = S0
        self.gbh_dpid = GBH_DPID
        # H's route to DST as a routing table would hold it. The fake RREQ overwrites
        # this ONLY if it wins the AODV freshness compare -- STATE ONLY, no diversion.
        self.h_route = {'next_hop': 'I', 'dst_seq': GENUINE_DST_SEQ, 'hops': GENUINE_HOP_COUNT}
        self.adv_accepted = 0
        self.adv_rejected = 0
        self.adv_events = 0
        self.adv_by_node = {}                    # dpid -> advertisements originated (A_t)
        self.packet_in_count = 0
        self.flow_mod_count = 0
        self.port_stats = {}
        # per-packet forward/drop log per monitored node: deque of
        # (time, forwarded, stage_at_arrival, s3_phase_int, flow_id).  CHANGE 13: the middle
        # two are tagged at arrival so window stage-shares and the raw dump are exact at
        # boundaries; flow_id (D3) is appended at index 4 so indices 0-3 stay stable.
        # The collector DRAINS these each poll (see /stats/packets).
        self.pkt_log = {d: deque(maxlen=4000) for d in MONITORED}
        # per-node set of flow ids actually seen carrying traffic, so selective-suppression
        # targets are drawn from real flows rather than being hard-coded (set_dpid still works).
        self.flows_seen = {d: set() for d in MONITORED}
        self.counts = self._fresh_counts()
        # S3 Quiet/Burst/Recovery phase state
        self.s3_phase = 'quiet'
        self.s3_phase_until = 0.0
        # per-visit drop targets, drawn fresh from the stage ranges on stage entry
        self.cur_drop = BASE_LOSS        # S2 / S4 target
        self.cur_burst = BASE_LOSS       # S3 burst intensity
        # CHANGE 1: S2 quasi-periodic pair schedule state, now PER FLOW (dicts keyed by
        # flow id, reset on each S2 entry) so each flow keeps its own pair rhythm at its own
        # selective rate. s2_period stays a scalar for the /stats timeline (the aggregate).
        self.s2_period = 1.0
        self.s2_next = {}
        self.s2_k = {}
        self.s2_left = {}
        # D3 flow-selective suppression parameters, drawn per visit to S2/S3/S4 (cleared in
        # S0/S1). sel_targets is the set of targeted flow ids; sel_n the flow universe size.
        self.sel_sigma = 0.0
        self.sel_k = 0
        self.sel_n = 0
        self.sel_targets = set()
        # stage bookkeeping (ground truth for the dataset)
        self.stage_from = S0
        self.stage_since = time.time()
        self.episode = 0
        kwargs['wsgi'].register(BlackholeRest, {INSTANCE: self})
        self.stats_thread = hub.spawn(self._stats_loop)
        # CHANGE 2: one benign-advertisement background loop per monitored node, started at
        # controller boot so the chatter is present through the attack-free warm-up (when
        # the collector freezes its RFBI/SRLD/FRM baselines). _send_one_adv no-ops until the
        # node's datapath connects, so spawning here is safe.
        self.chatter_threads = [hub.spawn(self._chatter_node, d) for d in MONITORED]

    @staticmethod
    def _fresh_counts():
        return {'forwarded': 0, 'dropped': 0, 'probes_sent': 0, 'probes_detected': 0}

    # -- flow helpers ---------------------------------------------------------
    def _add_flow(self, dp, priority, match, actions):
        ofp, parser = dp.ofproto, dp.ofproto_parser
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=priority, match=match, instructions=inst))
        self.flow_mod_count += 1

    def _output(self, dp, msg, out_port):
        ofp, parser = dp.ofproto, dp.ofproto_parser
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id,
            in_port=msg.match['in_port'], actions=[parser.OFPActionOutput(out_port)], data=data))

    def _drop(self, dp, msg):
        """Absorb the punted packet: a PacketOut with NO action = the packet dies."""
        ofp, parser = dp.ofproto, dp.ofproto_parser
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id,
            in_port=msg.match['in_port'], actions=[], data=data))

    # -- switch setup: install normal routing + the monitor punts ------------
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def _features(self, ev):
        dp = ev.msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        self.datapaths[dp.id] = dp
        self._add_flow(dp, PRIO_MISS, parser.OFPMatch(),
                       [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])
        self._add_flow(dp, PRIO_ARP, parser.OFPMatch(eth_type=0x0806),
                       [parser.OFPActionOutput(ofp.OFPP_FLOOD)])
        self._add_flow(dp, PRIO_PROBE, parser.OFPMatch(eth_type=PROBE_ETHERTYPE),
                       [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])
        if dp.id == 1:
            self._install_select_group(dp, ECMP_GROUP_S1, [(1, S1_TO_B_PORT), (1, S1_TO_C_PORT)])
            self._add_flow(dp, PRIO_FWD, parser.OFPMatch(eth_dst=DST_MAC),
                           [parser.OFPActionGroup(ECMP_GROUP_S1)])
            self._install_pins(dp, PIN_S1)
        elif dp.id == 4:
            self._install_select_group(dp, ECMP_GROUP_S4, [(1, S4_TO_E_PORT), (1, S4_TO_F_PORT)])
            self._add_flow(dp, PRIO_FWD, parser.OFPMatch(eth_dst=DST_MAC),
                           [parser.OFPActionGroup(ECMP_GROUP_S4)])
            self._install_pins(dp, PIN_S4)
        elif dp.id in FWD_TO_DST:
            self._add_flow(dp, PRIO_FWD, parser.OFPMatch(eth_dst=DST_MAC),
                           [parser.OFPActionOutput(FWD_TO_DST[dp.id])])
        if dp.id in FWD_TO_SRC:
            self._add_flow(dp, PRIO_FWD, parser.OFPMatch(eth_dst=SRC_MAC),
                           [parser.OFPActionOutput(FWD_TO_SRC[dp.id])])
        if dp.id in FWD_TO_SRC2:
            self._add_flow(dp, PRIO_FWD, parser.OFPMatch(eth_dst=SRC2_MAC),
                           [parser.OFPActionOutput(FWD_TO_SRC2[dp.id])])
        # Monitored nodes: punt DST-bound UDP DATA to the controller so we decide
        # forward/drop per packet and log it. Non-UDP DST traffic (pings) keeps using
        # the plain forward above, so connectivity checks are unaffected.
        if dp.id in MONITORED:
            self._add_flow(dp, PRIO_MONITOR,
                           parser.OFPMatch(eth_type=0x0800, ip_proto=17, eth_dst=DST_MAC),
                           [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])
        self.logger.info("s%s connected: flows installed", dp.id)

    def _install_select_group(self, dp, gid, weighted_ports):
        ofp, parser = dp.ofproto, dp.ofproto_parser
        buckets = [parser.OFPBucket(weight=w, watch_port=ofp.OFPP_ANY, watch_group=ofp.OFPG_ANY,
                                    actions=[parser.OFPActionOutput(p)])
                   for w, p in weighted_ports]
        dp.send_msg(parser.OFPGroupMod(dp, ofp.OFPGC_ADD, ofp.OFPGT_SELECT, gid, buckets))

    def _install_pins(self, dp, pin_map):
        parser = dp.ofproto_parser
        for idx, out_port in sorted(pin_map.items()):
            match = parser.OFPMatch(eth_type=0x0800, ip_proto=17, eth_dst=DST_MAC,
                                    udp_src=TRAFFIC_SPORT_BASE + idx)
            self._add_flow(dp, PRIO_PIN, match, [parser.OFPActionOutput(out_port)])

    # -- per-packet decision --------------------------------------------------
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in(self, ev):
        msg = ev.msg
        dp = msg.datapath
        self.packet_in_count += 1
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None:
            return
        if eth.ethertype == PROBE_ETHERTYPE:                 # a route advertisement
            self.counts['probes_detected'] += 1
            self._count_adv(MAC_TO_DPID.get(eth.src, dp.id))
            self._handle_advertisement(msg.data)
            return
        if dp.id in MONITORED and eth.dst == DST_MAC:        # a monitored data packet
            # The monitor rule uses OFPCML_NO_BUFFER, so msg.data carries the full UDP
            # header -- Ryu already parsed it. flow_id = udp_src - base, in [0,7]; -1 if the
            # packet is not one of the eight tracked flows. Free to extract, no reparse cost.
            u = pkt.get_protocol(udp.udp)
            flow_id = -1
            if u is not None:
                fid = u.src_port - TRAFFIC_SPORT_BASE
                if 0 <= fid <= 7:
                    flow_id = fid
                    self.flows_seen[dp.id].add(fid)
            forwarded = self._decide_forward(dp.id, flow_id)
            # CHANGE 13: tag the packet with the stage AT ARRIVAL (read now, when the packet
            # is handled), not at drain time -- the collector used to stamp every packet in
            # a poll with the stage read at poll time, mis-tagging up to one interval of
            # packets around every transition. Also carry the S3 phase and flow id (index 4).
            self.pkt_log[dp.id].append((time.time(), 1 if forwarded else 0,
                                        self.stage, S3_PHASE_INT.get(self.s3_phase, 0),
                                        flow_id))
            if forwarded:
                self._output(dp, msg, MONITORED[dp.id])
                self.counts['forwarded'] += 1
            else:
                self._drop(dp, msg)
                self.counts['dropped'] += 1
            return
        # Anything else that reaches here missed every flow entry -- ARP that the flood
        # rule already handled, the first packet of a new conversation, stray broadcast.
        # It is NOT a route advertisement. This used to call _count_adv(dp.id), which made
        # A_t fire on ordinary traffic at ALL three nodes: the honest nodes H and I never
        # advertise, yet their RFBI floored at 0.244 instead of 0, and the attacker's
        # quiet periods inherited advertisement mass they never generated. Only genuine
        # PROBE_ETHERTYPE frames count as advertisements, and those are handled above.
        return

    def _decide_forward(self, dpid, flow_id):
        """Return True to forward this packet, False to drop it. Honest nodes (H, I)
        only ever suffer the natural loss; the attack node G follows the stage model.
        flow_id (D3) selects the per-flow S2 schedule and scales the S3/S4 drop prob."""
        if dpid == self.gbh_dpid and self.blackhole_active:
            if self.stage == S2:
                # CHANGE 1: S2 drops on a scheduled pair timeline, NOT an i.i.d. coin flip,
                # so IDTI/MLTD have temporal structure to measure. Per-flow schedule (D3).
                return not self._s2_should_drop(flow_id)
            if self.stage == S3:
                self._advance_s3_phase()
            p_drop = stage_drop_prob(self.stage, self.s3_phase, self.cur_drop, self.cur_burst)
            p_drop = self._flow_drop_prob(p_drop, flow_id)   # D3 selectivity (S3 burst / S4)
        else:
            p_drop = BASE_LOSS
        return self.rng.random() >= p_drop

    def _flow_drop_prob(self, p, flow_id):
        """D3 selective suppression: scale the aggregate drop prob p up on targeted flows and
        down on the rest, holding the mean over flows at p. Returns p unchanged when the
        stage is not actively suppressing (p <= BASE_LOSS), when the flow is unknown, or when
        no target set / flow universe is defined. sigma is capped by the headroom that keeps
        the targeted probability <= 1, so the aggregate rate is preserved exactly."""
        if p <= BASE_LOSS or flow_id < 0 or not self.sel_targets:
            return p
        n, k, sigma = self.sel_n, self.sel_k, self.sel_sigma
        if n <= k or k <= 0:
            return p
        cap = (1.0 / p - 1.0) * k / (n - k)
        sigma = min(sigma, cap)
        if flow_id in self.sel_targets:
            return min(1.0, p * (1.0 + sigma * (n - k) / k))
        return max(0.0, p * (1.0 - sigma))

    def _s2_should_drop(self, flow_id):
        """CHANGE 1 + D3: quasi-periodic pair suppression for S2, PER FLOW. Returns True to
        DROP this packet. Each flow keeps its own pair schedule whose period is
        S2_EVENT_LEN / p_i, where p_i is the flow's selective drop rate from _flow_drop_prob
        (target flows drop faster, others slower, aggregate held at the drawn p in
        [0.10, 0.20]). A flow with p_i <= 0 never drops (period = infinity). Pure counter
        logic per flow -- no RNG per packet except the jittered next-event draw."""
        p_i = self._flow_drop_prob(self.cur_drop, flow_id)
        self.s2_k[flow_id] = self.s2_k.get(flow_id, 0)
        if p_i <= 0.0:
            self.s2_k[flow_id] += 1
            return False
        period = S2_EVENT_LEN / p_i
        if flow_id not in self.s2_next:
            self.s2_next[flow_id] = self.rng.expovariate(1.0 / period)
            self.s2_left[flow_id] = 0
        k = self.s2_k[flow_id]
        if self.s2_left.get(flow_id, 0) > 0:
            self.s2_left[flow_id] -= 1
            drop = True
        elif k >= self.s2_next[flow_id]:
            drop = True
            self.s2_left[flow_id] = S2_EVENT_LEN - 1
            self.s2_next[flow_id] = k + max(S2_EVENT_LEN,
                self.rng.gauss(period, S2_JITTER * period))
        else:
            drop = False
        self.s2_k[flow_id] = k + 1
        return drop

    def _advance_s3_phase(self):
        """Cycle Quiet -> Burst -> Recovery -> Quiet ... on wall-clock timers, so S3
        drops arrive in organised bursts rather than at a flat rate."""
        now = time.time()
        if now >= self.s3_phase_until:
            nxt = {'quiet': 'burst', 'burst': 'recovery', 'recovery': 'quiet'}[self.s3_phase]
            self.s3_phase = nxt
            lo, hi = S3_PHASE_SECONDS[nxt]
            self.s3_phase_until = now + self.rng.uniform(lo, hi)

    def _count_adv(self, dpid):
        self.adv_events += 1
        self.adv_by_node[dpid] = self.adv_by_node.get(dpid, 0) + 1

    def _send_one_adv(self, dpid, seq, hops):
        """CHANGE 2: emit ONE route advertisement originated by `dpid`, out its port(s)
        toward a neighbour switch that punts PROBE_ETHERTYPE back to the controller (where
        _count_adv attributes it via MAC_TO_DPID and _handle_advertisement runs the AODV
        freshness compare). A genuine (seq, hops) loses that compare, so honest chatter and
        G's out-of-S1 chatter never flip the route; only G's fake RREP in S1 wins it.
        PRIO_PROBE outputs solely to CONTROLLER, so the frame is not forwarded onward."""
        dp = self.datapaths.get(dpid)
        src = NODE_ADV_MAC.get(dpid)
        if not dp or src is None:
            return
        ofp, parser = dp.ofproto, dp.ofproto_parser
        eth_hdr = (addrconv.mac.text_to_bin('ff:ff:ff:ff:ff:ff')
                   + addrconv.mac.text_to_bin(src) + struct.pack('!H', PROBE_ETHERTYPE))
        adv = ADV_HDR.pack(ADV_MAGIC, ADV_VERSION, MSG_RREP, seq, hops, dpid, DST_ID, 0)
        data = eth_hdr + adv
        for port in ADV_EMIT_PORTS.get(dpid, ()):
            dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER,
                in_port=ofp.OFPP_CONTROLLER,
                actions=[parser.OFPActionOutput(port)], data=data))

    def _chatter_node(self, dpid):
        """CHANGE 2: benign advertisement background for one node. H(7)/I(9) always emit a
        genuine advertisement at exponential gaps (mean ADV_BG_MEAN_GAP); G(8) does the same
        EXCEPT while it is actively flooding the fake route in S1 (handled by _send_probes),
        so its chatter and its attack never double-count. Runs for the controller's whole
        life, warm-up included -- that is what gives the frozen baseline non-zero A=1 mass
        and stops RFBI saturating in S1."""
        while True:
            if not (dpid == self.gbh_dpid and self.blackhole_active and self.stage == S1):
                self._send_one_adv(dpid, GENUINE_DST_SEQ, GENUINE_HOP_COUNT)
            hub.sleep(self.rng.expovariate(1.0 / ADV_BG_MEAN_GAP))

    def _handle_advertisement(self, data):
        """AODV freshness compare. G's fake RREQ (seq max, hop 1) beats H's genuine
        route, so it is accepted and H's route flips to G. STATE ONLY -- this feeds the
        route-attraction (A_t) and routing-condition (R_t) features; it does NOT divert
        any packet (no rate doubling, no starvation)."""
        try:
            magic, ver, mtype, seq, hops, sid, did, _ = ADV_HDR.unpack_from(data, 14)
        except struct.error:
            return
        if magic != ADV_MAGIC or mtype not in (MSG_RREQ, MSG_RREP) or did != DST_ID:
            return
        cur = self.h_route
        fresher = seq > cur['dst_seq'] or (seq == cur['dst_seq'] and hops < cur['hops'])
        if fresher:
            self.h_route = {'next_hop': 'G', 'dst_seq': seq, 'hops': hops}
            self.adv_accepted += 1
        else:
            self.adv_rejected += 1

    # -- attack lifecycle: the weighted free stage walk -----------------------
    def activate(self):
        if self.blackhole_active:
            return {'status': 'already_active', 'stage': self.stage}
        self.blackhole_active = True
        self.episode += 1
        self.adv_accepted = self.adv_rejected = 0
        self.h_route = {'next_hop': 'I', 'dst_seq': GENUINE_DST_SEQ, 'hops': GENUINE_HOP_COUNT}
        # CHANGE 4: entry stage drawn from ALL FIVE (was {S1,S2,S3}), otherwise S0->S4 can
        # never occur at episode start and the walk cannot begin in S0 or S4.
        self._set_stage(self.rng.choice(list(STAGES)), S0)   # first stage of the episode
        hub.spawn(self._progression)
        return {'status': 'activating', 'stage': self.stage}

    def deactivate(self):
        self.blackhole_active = False
        self._set_stage(S0, self.stage)
        self.h_route = {'next_hop': 'I', 'dst_seq': GENUINE_DST_SEQ, 'hops': GENUINE_HOP_COUNT}
        self.logger.info("=== LRBH DEACTIVATED: back to S0 normal ===")
        return {'status': 'deactivated'}

    def force_stage(self, stage):
        """Trial helper: jump straight to a given stage and hold it, bypassing the
        random walk. Used only by the --sweep capture so a short trial can exercise
        every stage deterministically. The real dataset uses the weighted walk."""
        if stage not in STAGE_NAMES:
            return {'status': 'bad_stage'}
        if stage == S0:
            return self.deactivate()
        if not self.blackhole_active:
            self.episode += 1
        was = self.stage
        self.blackhole_active = True
        self._set_stage(stage, was)
        if stage == S1:
            hub.spawn(self._send_probes)
        return {'status': 'ok', 'stage': stage}

    def _draw_selectivity(self):
        """D3: draw this visit's flow-selectivity parameters from the flows the attacker has
        actually been seen carrying. sigma in [0, 0.90], k in {1, 2} (capped below the flow
        count), targets a random subset. Falls back to no selectivity if fewer than two flows
        have been observed yet (nothing to be selective across)."""
        universe = sorted(self.flows_seen.get(self.gbh_dpid, set()))
        if len(universe) >= 2:
            self.sel_n = len(universe)
            self.sel_k = min(self.rng.choice(SEL_K_CHOICES), self.sel_n - 1)
            self.sel_sigma = self.rng.uniform(*SEL_SIGMA_RANGE)
            self.sel_targets = set(self.rng.sample(universe, self.sel_k))
        else:
            self.sel_n = self.sel_k = 0
            self.sel_sigma = 0.0
            self.sel_targets = set()
        self.logger.info("=== selectivity: universe=%s n=%d k=%d sigma=%.2f targets=%s ===",
                         universe, self.sel_n, self.sel_k, self.sel_sigma, sorted(self.sel_targets))

    def _clear_selectivity(self):
        self.sel_n = self.sel_k = 0
        self.sel_sigma = 0.0
        self.sel_targets = set()

    def _set_stage(self, stage, came_from):
        self.stage_from = came_from
        self.stage = stage
        self.stage_since = time.time()
        # D3: selectivity is drawn per visit to a suppressing stage, cleared otherwise.
        if stage in (S2, S3, S4):
            self._draw_selectivity()
        else:
            self._clear_selectivity()
        # draw THIS visit's drop target from the stage's range (per-episode variation)
        if stage == S2:
            # CHANGE 1: draw this visit's target rate p from the 10-20% band (unchanged),
            # then set up the per-flow quasi-periodic pair schedule. s2_period is the
            # aggregate period (for the /stats timeline); the per-flow schedules are seeded
            # lazily on first sight of each flow in _s2_should_drop.
            self.cur_drop = self.rng.uniform(*S2_DROP_RANGE)
            self.s2_period = S2_EVENT_LEN / self.cur_drop
            self.s2_next = {}
            self.s2_k = {}
            self.s2_left = {}
        elif stage == S4:
            self.cur_drop = self.rng.uniform(*S4_DROP_RANGE)
        elif stage == S3:                     # start each S3 visit in a quiet phase
            self.cur_burst = self.rng.uniform(*S3_BURST_RANGE)
            # CHANGE 5 (was s3_phase_until = 0.0): with 0.0 the first _advance_s3_phase
            # sees now >= 0.0 and jumps straight to 'burst' before the first drop decision,
            # so every S3 visit opened mid-attack (measured 0/300 opened quiet). Hold the
            # quiet phase for a real duration so the Quiet->Burst->Recovery pattern is
            # actually produced. self.stage_since was just set to now above.
            self.s3_phase = 'quiet'
            self.s3_phase_until = self.stage_since + self.rng.uniform(*S3_PHASE_SECONDS['quiet'])

    def _progression(self):
        """Weighted free walk over the stages while the attack is active. Each stage is
        held for a random Gamma dwell, then the next stage is drawn from STAGE_TRANS
        (any-to-any, incl. backward/jumps). S1 also floods the fake route advertisement."""
        while self.blackhole_active:
            cur = self.stage
            if cur == S1:
                hub.spawn(self._send_probes)
            dwell = gamma_duration(*STAGE_DWELL[cur], self.rng)
            self.logger.info("=== stage %s (from %s) dwell %.1fs | route=%s ===",
                             STAGE_NAMES[cur], STAGE_NAMES[self.stage_from], dwell,
                             self.h_route['next_hop'])
            slept = 0.0
            while slept < dwell and self.blackhole_active:
                hub.sleep(STATS_INTERVAL)
                slept += STATS_INTERVAL
            if not self.blackhole_active:
                break
            self._set_stage(weighted_choice(STAGE_TRANS[cur], self.rng), cur)

    def _send_probes(self):
        """Flood the fake route advertisement from G, continuously, for as long as S1
        lasts (the route-attraction mechanism). Sent out G's data ports only (1->E, 2->F);
        the AODV compare runs in the controller regardless of arrival port. Behavioural
        only -- no diversion.

        WHY THIS RUNS FOR THE WHOLE STAGE RATHER THAN A FIXED NUMBER OF ROUNDS.
        It used to send PROBE_ROUNDS (6) rounds and stop -- about 24 frames over roughly
        four seconds -- and then S1 continued in silence. A_t is therefore 1 for only a
        few seconds of the stage, so RFBI, the one feature that can see route attraction,
        fired in just 16 of 114 S1 windows in the sweep capture (median 0.0004, i.e.
        indistinguishable from S0, even though its max reached 0.2349 in the windows that
        did catch the burst). S1 was effectively invisible for a measurement reason, not
        a behavioural one.
        Advertising for the whole stage is also the more faithful behaviour: an AODV
        route entry expires on its own (ACTIVE_ROUTE_TIMEOUT is a few seconds), so an
        attacker that advertises once and stops simply loses the route it just won. To
        HOLD a route it has to keep re-announcing it."""
        dp = self.datapaths.get(self.gbh_dpid)
        if not dp:
            return
        ofp, parser = dp.ofproto, dp.ofproto_parser
        eth_hdr = (addrconv.mac.text_to_bin('ff:ff:ff:ff:ff:ff')
                   + addrconv.mac.text_to_bin(GBH_MAC) + struct.pack('!H', PROBE_ETHERTYPE))
        adv = ADV_HDR.pack(ADV_MAGIC, ADV_VERSION, MSG_RREP, FAKE_DST_SEQ,
                           FAKE_HOP_COUNT, GBH_ID, DST_ID, 0)
        data = eth_hdr + adv
        # CHANGE 2: draw this S1 visit's mean advertisement gap once, then space probes by
        # an exponential with that mean. The old fixed uniform(0.4,0.9) put an advertisement
        # in every 1-s interval of every S1 window, so A was constant at 1 and RFBI pinned
        # at its maximum. A per-visit mean makes the advertisement intensity vary within and
        # between visits, which is what the (A,F) joint needs in order to diverge by degree.
        g = self.rng.uniform(*G_S1_GAP_RANGE)
        while self.blackhole_active and self.stage == S1:
            for port in (1, 2):
                for _ in range(PROBE_BURST):
                    dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER,
                        in_port=ofp.OFPP_CONTROLLER,
                        actions=[parser.OFPActionOutput(port)], data=data))
                    self.counts['probes_sent'] += 1
            hub.sleep(self.rng.expovariate(1.0 / g))

    # -- real port stats (incl. queue drops for feature CSP's Q input) --------
    def _stats_loop(self):
        while True:
            hub.sleep(STATS_INTERVAL)
            for dp in list(self.datapaths.values()):
                dp.send_msg(dp.ofproto_parser.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY))

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def _port_stats(self, ev):
        d = {}
        for s in ev.msg.body:
            d[int(s.port_no)] = {'rx_packets': int(s.rx_packets), 'tx_packets': int(s.tx_packets),
                                 'rx_bytes': int(s.rx_bytes), 'tx_bytes': int(s.tx_bytes),
                                 'rx_dropped': int(s.rx_dropped), 'tx_dropped': int(s.tx_dropped)}
        self.port_stats[ev.msg.datapath.id] = d

    def drain_pkt_log(self):
        """Return {dpid: [(t, forwarded, stage_at_arrival, s3_phase, flow_id), ...]}
        accumulated since the last call, and clear the buffers. Only the collector calls
        this. flow_id (index 4) is -1 for a packet outside the eight tracked flows."""
        out = {}
        for d, buf in self.pkt_log.items():
            out[d] = list(buf)
            buf.clear()
        return out


class BlackholeRest(ControllerBase):
    def __init__(self, req, link, data, **cfg):
        super().__init__(req, link, data, **cfg)
        self.c = data[INSTANCE]

    @staticmethod
    def _json(o):
        return Response(content_type='application/json', charset='utf-8',
                        body=json.dumps(o, indent=2).encode('utf-8'))

    @route('bh', '/blackhole/status', methods=['GET'])
    def status(self, req, **k):
        c = self.c
        return self._json({'blackhole_active': c.blackhole_active, 'stage': c.stage,
            'stage_name': STAGE_NAMES.get(c.stage), 'stage_from': c.stage_from,
            's3_phase': c.s3_phase if c.stage == S3 else None,
            'h_route': c.h_route, 'adv_accepted': c.adv_accepted, 'adv_rejected': c.adv_rejected,
            'counts': c.counts, 'episode': c.episode,
            'switches_connected': list(c.datapaths.keys())})

    @route('act', '/blackhole/activate', methods=['POST'])
    def activate(self, req, **k):
        return self._json(self.c.activate())

    @route('deact', '/blackhole/deactivate', methods=['POST'])
    def deactivate(self, req, **k):
        return self._json(self.c.deactivate())

    @route('setdpid', '/blackhole/set_dpid/{dpid}', methods=['POST'])
    def set_dpid(self, req, dpid, **k):
        self.c.gbh_dpid = int(dpid)
        return self._json({'status': 'ok', 'gbh_dpid': int(dpid)})

    @route('setstage', '/blackhole/set_stage/{stage}', methods=['POST'])
    def set_stage(self, req, stage, **k):
        return self._json(self.c.force_stage(int(stage)))

    @route('pkts', '/stats/packets', methods=['GET'])
    def packets(self, req, **k):
        """Drain the per-node per-packet forward/drop log, plus everything the collector
        needs in ONE poll: the current stage (ground truth), route state (R_t), the
        per-node advertisement counts (A_t), and the per-node queue-drop totals (Q_t, the
        congestion signal for feature CSP). One call keeps all of it time-consistent."""
        c = self.c
        drained = c.drain_pkt_log()
        ps = c.port_stats
        def qdrop(d):
            return sum(v.get('rx_dropped', 0) + v.get('tx_dropped', 0)
                       for p, v in ps.get(d, {}).items() if p < 0xfffffff0)
        return self._json({'now': time.time(), 'stage': c.stage, 'stage_from': c.stage_from,
            'stage_since': c.stage_since, 'blackhole_active': c.blackhole_active,
            'episode': c.episode, 'adv_by_node': {str(d): n for d, n in c.adv_by_node.items()},
            'h_route_next': c.h_route['next_hop'],
            # CHANGE 13: active per-visit parameters, so the collector can write timeline_<run>.csv
            'drop_target': round(c.cur_burst if c.stage == S3 else c.cur_drop, 4),
            's2_period': round(c.s2_period, 3),
            'qdrop': {str(d): qdrop(d) for d in MONITORED},
            'packets': {str(d): ev for d, ev in drained.items()}})

    @route('full', '/stats/full', methods=['GET'])
    def full(self, req, **k):
        c = self.c
        ps = c.port_stats
        def swsum(d, key): return sum(v.get(key, 0) for p, v in ps.get(d, {}).items() if p < 0xfffffff0)
        nodes = sorted(c.datapaths.keys())
        return self._json({'blackhole_active': c.blackhole_active, 'stage': c.stage,
            'packet_in_count': c.packet_in_count, 'flow_mod_count': c.flow_mod_count,
            'adv_events': c.adv_events,
            'adv_by_node': {str(d): n for d, n in c.adv_by_node.items()},
            'counts': c.counts,
            'per_switch_rx_packets': {str(d): swsum(d, 'rx_packets') for d in nodes},
            'per_switch_tx_packets': {str(d): swsum(d, 'tx_packets') for d in nodes},
            'per_switch_rx_dropped': {str(d): swsum(d, 'rx_dropped') for d in nodes},
            'per_switch_tx_dropped': {str(d): swsum(d, 'tx_dropped') for d in nodes}})
