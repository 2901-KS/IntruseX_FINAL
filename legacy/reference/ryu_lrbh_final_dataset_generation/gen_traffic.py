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

Each packet is a real Ethernet+IP+UDP packet plus a packed application header:
    APP-HDR = magic 'BHNT', version, msg_type, seq, hop, src_id, dst_id, plen

Usage: gen_traffic.py [dst_ip] [baseline_rate_pkts_per_sec]
"""
import socket, sys, time, struct, itertools, random

DST   = sys.argv[1] if len(sys.argv) > 1 else '10.0.0.9'
RATE  = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0    # baseline mean pkt/s
DPORT = 5001
SIZES = [100, 250, 400, 550, 700, 900, 1100, 1300]           # 8 flows, distinct sizes

# burst behaviour: every so often, send faster for a short while
BURST_RATE_MULT = 4.0            # during a burst the mean rate is this x baseline
BURST_DUR       = (0.5, 2.0)     # burst length, seconds (uniform)
BURST_EVERY     = 8.0            # mean seconds between burst onsets (Poisson)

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


def main():
    socks = open_sockets()
    print("traffic -> %s  VARIABLE: Poisson baseline %.1f pkt/s + bursts (x%.0f, ~every %.0fs)  "
          "proper-headers  %d flows" % (DST, RATE, BURST_RATE_MULT, BURST_EVERY, len(SIZES)), flush=True)
    flow = itertools.cycle(range(len(SIZES)))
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
            i = next(flow)
            socks[i].sendto(build_packet(seq, SIZES[i]), (DST, DPORT))
            seq += 1
            time.sleep(random.expovariate(rate))              # Poisson (random) spacing
    except KeyboardInterrupt:
        print("stopped (%d packets sent)" % seq)


if __name__ == '__main__':
    main()
