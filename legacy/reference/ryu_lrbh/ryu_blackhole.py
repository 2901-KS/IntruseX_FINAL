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
import json, random, struct, time
from collections import deque
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet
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
MAC_TO_DPID = {GBH_MAC: GBH_DPID}   # attribute an advertisement to whoever sent it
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

# =========================== LRBH stage model ===============================
S0, S1, S2, S3, S4 = 0, 1, 2, 3, 4
STAGE_NAMES = {S0: 'S0_normal', S1: 'S1_attraction', S2: 'S2_stealth',
               S3: 'S3_intermittent', S4: 'S4_dominant'}

# Baseline natural (congestion) loss present at EVERY node, attack or not -- the
# design's "normal = 96/100 forwarded, 4 lost". S0 and S1 show only this.
BASE_LOSS = 0.04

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
S3_PHASES = ('quiet', 'burst', 'recovery')
S3_PHASE_SECONDS = {'quiet': (2.0, 4.0), 'burst': (1.0, 2.0), 'recovery': (2.0, 4.0)}

# Weighted stage-transition table (rows sum to 1). Realistic forward paths are more
# likely, but every stage can reach every other -- including backward and jumps -- so
# the attacker "switches between the stages during the attack itself". No self-loops:
# staying in a stage is handled by its dwell time, not by a self-transition.
STAGE_TRANS = {
    S0: {S1: 0.45, S2: 0.25, S3: 0.20, S4: 0.10},
    S1: {S0: 0.10, S2: 0.45, S3: 0.25, S4: 0.20},
    S2: {S0: 0.20, S1: 0.10, S3: 0.40, S4: 0.30},
    S3: {S0: 0.20, S1: 0.05, S2: 0.35, S4: 0.40},
    S4: {S0: 0.25, S1: 0.05, S2: 0.35, S3: 0.35},
}
# Per-stage dwell time (seconds), Gamma(shape, scale) rejection-sampled into [min, max].
# S1 is short (route attraction is quick); the suppression stages last longer.
STAGE_DWELL = {
    S0: (4.0, 3.0, 5.0, 30.0),
    S1: (3.0, 1.5, 3.0, 10.0),
    S2: (6.0, 3.0, 12.0, 45.0),
    S3: (6.0, 3.0, 12.0, 45.0),
    S4: (4.0, 3.0, 8.0, 30.0),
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
        self.rng = random.Random()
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
        # per-packet forward/drop log per monitored node: deque of (time, forwarded).
        # The collector DRAINS these each poll (see /stats/packets).
        self.pkt_log = {d: deque(maxlen=4000) for d in MONITORED}
        self.counts = self._fresh_counts()
        # S3 Quiet/Burst/Recovery phase state
        self.s3_phase = 'quiet'
        self.s3_phase_until = 0.0
        # per-visit drop targets, drawn fresh from the stage ranges on stage entry
        self.cur_drop = BASE_LOSS        # S2 / S4 target
        self.cur_burst = BASE_LOSS       # S3 burst intensity
        # stage bookkeeping (ground truth for the dataset)
        self.stage_from = S0
        self.stage_since = time.time()
        self.episode = 0
        kwargs['wsgi'].register(BlackholeRest, {INSTANCE: self})
        self.stats_thread = hub.spawn(self._stats_loop)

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
        eth = packet.Packet(msg.data).get_protocol(ethernet.ethernet)
        if eth is None:
            return
        if eth.ethertype == PROBE_ETHERTYPE:                 # a route advertisement
            self.counts['probes_detected'] += 1
            self._count_adv(MAC_TO_DPID.get(eth.src, dp.id))
            self._handle_advertisement(msg.data)
            return
        if dp.id in MONITORED and eth.dst == DST_MAC:        # a monitored data packet
            forwarded = self._decide_forward(dp.id)
            self.pkt_log[dp.id].append((time.time(), 1 if forwarded else 0))
            if forwarded:
                self._output(dp, msg, MONITORED[dp.id])
                self.counts['forwarded'] += 1
            else:
                self._drop(dp, msg)
                self.counts['dropped'] += 1
            return
        # anything else that missed a flow = a route-discovery event (control plane)
        self._count_adv(dp.id)

    def _decide_forward(self, dpid):
        """Return True to forward this packet, False to drop it. Honest nodes (H, I)
        only ever suffer the natural loss; the attack node G follows the stage model."""
        if dpid == self.gbh_dpid and self.blackhole_active:
            if self.stage == S3:
                self._advance_s3_phase()
            p_drop = stage_drop_prob(self.stage, self.s3_phase, self.cur_drop, self.cur_burst)
        else:
            p_drop = BASE_LOSS
        return self.rng.random() >= p_drop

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
        self._set_stage(self.rng.choice([S1, S2, S3]), S0)   # first stage of the episode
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

    def _set_stage(self, stage, came_from):
        self.stage_from = came_from
        self.stage = stage
        self.stage_since = time.time()
        # draw THIS visit's drop target from the stage's range (per-episode variation)
        if stage == S2:
            self.cur_drop = self.rng.uniform(*S2_DROP_RANGE)
        elif stage == S4:
            self.cur_drop = self.rng.uniform(*S4_DROP_RANGE)
        elif stage == S3:                     # start each S3 visit in a quiet phase
            self.cur_burst = self.rng.uniform(*S3_BURST_RANGE)
            self.s3_phase, self.s3_phase_until = 'quiet', 0.0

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
        """Flood the fake route advertisement from G during S1 (the route-attraction
        mechanism). Sent out G's data ports only (1->E, 2->F); the AODV compare runs in
        the controller regardless of arrival port. Behavioural only -- no diversion."""
        dp = self.datapaths.get(self.gbh_dpid)
        if not dp:
            return
        ofp, parser = dp.ofproto, dp.ofproto_parser
        eth_hdr = (addrconv.mac.text_to_bin('ff:ff:ff:ff:ff:ff')
                   + addrconv.mac.text_to_bin(GBH_MAC) + struct.pack('!H', PROBE_ETHERTYPE))
        adv = ADV_HDR.pack(ADV_MAGIC, ADV_VERSION, MSG_RREP, FAKE_DST_SEQ,
                           FAKE_HOP_COUNT, GBH_ID, DST_ID, 0)
        data = eth_hdr + adv
        for _ in range(PROBE_ROUNDS):
            if not (self.blackhole_active and self.stage == S1):
                return
            for port in (1, 2):
                for _ in range(PROBE_BURST):
                    dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER,
                        in_port=ofp.OFPP_CONTROLLER,
                        actions=[parser.OFPActionOutput(port)], data=data))
                    self.counts['probes_sent'] += 1
            hub.sleep(self.rng.uniform(PROBE_MIN_GAP, PROBE_MAX_GAP))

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
        """Return {dpid: [(t, forwarded), ...]} accumulated since the last call, and
        clear the buffers. Only the collector calls this."""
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
