#!/usr/bin/env python3
"""Variable / bursty traffic SRC -> DST with proper packet headers.

WHY NOT CBR any more. The LRBH features condition on traffic LOAD (L_t) and queue /
network condition (Q_t), and several of them exist to separate malicious drops from
NATURAL congestion loss. A constant-rate stream freezes the load and produces no
congestion, so those features have nothing to work with. So the source now sends a
VARIABLE stream: a low Poisson baseline (random, exponentially-spaced gaps) with
occasional short BURSTS that briefly raise the rate and pressure the queues -- which is
what makes load vary and produces realistic natural loss.

Crucially the sender behaves IDENTICALLY whether or not the blackhole is active -- it
runs its own random process and knows nothing about the attack. Only the monitored
node's forward/drop behaviour changes. So the burstiness is not a tell for the attack;
it is the camouflage the attack hides inside.

FLOW ORDER IS FLOW-AFFINE TRAINS, NOT ROUND-ROBIN. A real UDP application does not
perfectly interleave eight independent flows one packet at a time; it sends a short train
of packets on one flow, then another. Perfect 8-way round-robin is the unrealistic case,
and it is also actively harmful here: at a node that carries a fixed subset of the flows
(G sees flows 4-7), strict round-robin makes flow_id == packet_index mod 4, so "which flow
was dropped" and "period-4 positional dropping" become the SAME thing -- a flow-selectivity
feature would then measure position, not flow identity. So the sender holds one flow for a
geometric train of ~FLOW_TRAIN_MEAN packets, then re-draws the flow uniformly. This is
verified benign-invariant: at S0 the drop process is flow-agnostic i.i.d. loss, so flow
ordering cannot move any benign feature value.

Each packet is a real Ethernet+IP+UDP packet plus a packed application header:
    APP-HDR = magic 'BHNT', version, msg_type, seq, hop, src_id, dst_id, plen

Usage: gen_traffic.py [dst_ip] [baseline_rate_pkts_per_sec]
"""
import socket, sys, time, struct, random

DST   = sys.argv[1] if len(sys.argv) > 1 else '10.0.0.9'
RATE  = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0    # baseline mean pkt/s
DPORT = 5001
SIZES = [100, 250, 400, 550, 700, 900, 1100, 1300]           # 8 flows, distinct sizes

# burst behaviour: every so often, send faster for a short while
BURST_RATE_MULT = 4.0            # during a burst the mean rate is this x baseline
BURST_DUR       = (0.5, 2.0)     # burst length, seconds (uniform)
BURST_EVERY     = 8.0            # mean seconds between burst onsets (Poisson)

# flow-affine trains: hold one flow for a geometric number of packets (mean below), then
# re-draw the flow uniformly. Rate (above) is orthogonal to flow choice, so the burst
# mechanism is untouched. Mean 4 matches typical short UDP application trains.
FLOW_TRAIN_MEAN = 4.0

# SRC is multi-homed (W1 SRC->A, W2 SRC->D). Half the flows leave on each leg, pinned to
# the interface so the split is exact rather than left to the switch hash.
LEGS = [('SRC-eth0', '10.0.0.1'),      # flows 0-3 -> A
        ('SRC-eth1', '10.0.0.2')]      # flows 4-7 -> D

APP_HDR   = struct.Struct('!4sBBIBBBH')
MAGIC     = b'BHNT'
VERSION   = 1
MSG_DATA  = 0
SRC_ID, DST_ID = 1, 9
DEFAULT_HOP = 8


def build_packet(seq, size):
    plen = max(size - APP_HDR.size, 0)
    hdr = APP_HDR.pack(MAGIC, VERSION, MSG_DATA, seq & 0xFFFFFFFF,
                       DEFAULT_HOP, SRC_ID, DST_ID, plen)
    return hdr + (b'\xab' * plen)


def open_sockets():
    socks = []
    half = len(SIZES) // 2
    for i in range(len(SIZES)):
        dev, ip = LEGS[0] if i < half else LEGS[1]
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, dev.encode())
        except OSError:
            pass
        try:
            s.bind((ip, 20000 + i))
        except OSError:
            try:
                s.bind(('', 20000 + i))
            except OSError:
                pass
        socks.append(s)
    return socks


def _draw_train_len(mean):
    """Length (>= 1) of a flow train, geometric with the given mean."""
    p = 1.0 / mean
    n = 1
    while random.random() >= p:
        n += 1
    return n


def main():
    socks = open_sockets()
    print("traffic -> %s  VARIABLE: Poisson baseline %.1f pkt/s + bursts (x%.0f, ~every %.0fs)  "
          "proper-headers  %d flows  flow-trains (mean %.1f)"
          % (DST, RATE, BURST_RATE_MULT, BURST_EVERY, len(SIZES), FLOW_TRAIN_MEAN), flush=True)
    # sticky flow chooser: current flow held for `train_left` more packets, then re-drawn.
    cur_flow = random.randrange(len(SIZES))
    train_left = _draw_train_len(FLOW_TRAIN_MEAN)
    seq = 0
    now = time.time()
    burst_until = 0.0
    next_burst = now + random.expovariate(1.0 / BURST_EVERY)
    try:
        while True:
            now = time.time()
            if now >= next_burst and now >= burst_until:      # start a new burst
                burst_until = now + random.uniform(*BURST_DUR)
                next_burst = burst_until + random.expovariate(1.0 / BURST_EVERY)
            rate = RATE * BURST_RATE_MULT if now < burst_until else RATE
            if train_left <= 0:                               # this train is done: re-draw a flow
                cur_flow = random.randrange(len(SIZES))
                train_left = _draw_train_len(FLOW_TRAIN_MEAN)
            i = cur_flow
            train_left -= 1
            socks[i].sendto(build_packet(seq, SIZES[i]), (DST, DPORT))
            seq += 1
            time.sleep(random.expovariate(rate))              # Poisson (random) spacing
    except KeyboardInterrupt:
        print("stopped (%d packets sent)" % seq)


if __name__ == '__main__':
    main()
