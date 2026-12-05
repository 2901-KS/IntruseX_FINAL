#!/usr/bin/env python3
"""Mininet topology for the SDN blackhole simulation.

9 switches, 2 hosts (SRC, DST), remote Ryu controller on 127.0.0.1:6633.
build_net() builds + starts the network and returns (net, src, dst) so the
automated orchestrator can drive it WITHOUT the interactive Mininet CLI.
Running this file directly builds the net and drops into the CLI (manual use).

NOTE: a physical s7(H) <-> s8(G) link is present. It carries NO normal traffic
(no flow points at it in normal routing); it is used ONLY during the attack, when
the controller sends H's packets straight to G over it.
"""
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.link import TCLink
from mininet.log import setLogLevel, info
from mininet.cli import CLI

# SRC's second leg (W2 -> D). Kept in sync with ryu_blackhole.py / gen_traffic.py.
SRC2_IP  = '10.0.0.2'
SRC2_MAC = '00:00:00:00:00:0a'


def build_net():
    """Build + start the topology. Returns (net, src, dst). No CLI."""
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink)

    net.addController('c0', controller=RemoteController, ip='127.0.0.1', port=6633)

    # ── Hosts ──────────────────────────────────────────────────────────────
    # SRC is multi-homed, exactly as the PDF draws it: two roads leave SRC,
    # W1 -> A (SRC-eth0) and W2 -> D (SRC-eth1). There is NO A-D link.
    src = net.addHost('SRC', ip='10.0.0.1/24', mac='00:00:00:00:00:01')
    dst = net.addHost('DST', ip='10.0.0.9/24', mac='00:00:00:00:00:09')

    # ── Switches ───────────────────────────────────────────────────────────
    s1 = net.addSwitch('s1', dpid='0000000000000001', protocols='OpenFlow13', failMode='secure')
    s2 = net.addSwitch('s2', dpid='0000000000000002', protocols='OpenFlow13', failMode='secure')
    s3 = net.addSwitch('s3', dpid='0000000000000003', protocols='OpenFlow13', failMode='secure')
    s4 = net.addSwitch('s4', dpid='0000000000000004', protocols='OpenFlow13', failMode='secure')
    s5 = net.addSwitch('s5', dpid='0000000000000005', protocols='OpenFlow13', failMode='secure')
    s6 = net.addSwitch('s6', dpid='0000000000000006', protocols='OpenFlow13', failMode='secure')
    s7 = net.addSwitch('s7', dpid='0000000000000007', protocols='OpenFlow13', failMode='secure')
    s8 = net.addSwitch('s8', dpid='0000000000000008', protocols='OpenFlow13', failMode='secure')
    s9 = net.addSwitch('s9', dpid='0000000000000009', protocols='OpenFlow13', failMode='secure')

    # ── Links (order fixes port numbers; the controller depends on them) ─────
    net.addLink(src, s1)    # SRC-eth0 <-> s1-p1   W1  SRC -> A
    net.addLink(src, s4)    # SRC-eth1 <-> s4-p1   W2  SRC -> D
    net.addLink(s1, s2)     # s1-p2 <-> s2-p1      W3  A -> B
    net.addLink(s1, s3)     # s1-p3 <-> s3-p1      W4  A -> C
    net.addLink(s4, s5)     # s4-p2 <-> s5-p1      W5  D -> E
    net.addLink(s4, s6)     # s4-p3 <-> s6-p1      W6  D -> F
    net.addLink(s2, s7)     # s2-p2 <-> s7-p1      W7  B -> H
    net.addLink(s3, s7)     # s3-p2 <-> s7-p2      W8  C -> H
    net.addLink(s5, s8)     # s5-p2 <-> s8-p1      W11 E -> G
    net.addLink(s6, s8)     # s6-p2 <-> s8-p2      W12 F -> G
    net.addLink(s7, s9)     # s7-p3 <-> s9-p1      W9  H -> I
    net.addLink(s8, s9)     # s8-p3 <-> s9-p2          G -> I
    net.addLink(s7, s8)     # s7-p4 <-> s8-p4   (H<->G direct; ATTACK-ONLY, idle in normal)
    net.addLink(s9, dst)    # s9-p3 <-> DST-eth0   W10 I -> DST

    net.start()

    # SRC's second leg (W2 -> D) gets its own MAC/IP so each road out of SRC is
    # separately addressable and the split is deterministic, not a coin flip.
    src.cmd('ip link set SRC-eth1 down')
    src.cmd('ip link set SRC-eth1 address %s' % SRC2_MAC)
    src.cmd('ip addr flush dev SRC-eth1')
    src.cmd('ip addr add %s/24 dev SRC-eth1' % SRC2_IP)
    src.cmd('ip link set SRC-eth1 up')
    # two NICs on one subnet: reverse-path filtering would drop the replies
    src.cmd('for f in /proc/sys/net/ipv4/conf/*/rp_filter; do echo 0 > $f; done')

    # Static neighbours — SRC/DST never need to ARP for each other, so the
    # topology's physical cycles never trigger a broadcast storm.
    for dev in ('SRC-eth0', 'SRC-eth1'):
        src.cmd('ip neigh replace 10.0.0.9 lladdr 00:00:00:00:00:09 dev %s nud permanent' % dev)
    dst.cmd('ip neigh replace 10.0.0.1 lladdr 00:00:00:00:00:01 dev DST-eth0 nud permanent')
    dst.cmd('ip neigh replace %s lladdr %s dev DST-eth0 nud permanent' % (SRC2_IP, SRC2_MAC))

    return net, src, dst


def _print_map():
    info("\n" + "=" * 62 + "\n")
    info("  Switch DPID Map\n")
    info("  s1 (A)   -> DPID 1   [SRC-eth0 here, W1]\n")
    info("  s2 (B)   -> DPID 2   [upper]\n")
    info("  s3 (C)   -> DPID 3   [upper]\n")
    info("  s4 (D)   -> DPID 4   [SRC-eth1 here, W2]\n")
    info("  s5 (E)   -> DPID 5   [lower]\n")
    info("  s6 (F)   -> DPID 6   [lower]\n")
    info("  s7 (H)   -> DPID 7   [upper convergence; p4 = direct wire to G]\n")
    info("  s8 (GBH) -> DPID 8   <- BLACKHOLE NODE; p4 = direct wire from H\n")
    info("  s9 (I)   -> DPID 9   [convergence -> DST]\n")
    info("=" * 62 + "\n")
    info("  Normal:  SRC -> s1 -> s2/s3 -> s7 -> s9 -> DST   (25% + 25%)\n")
    info("           SRC -> s4 -> s5/s6 -> s8 -> s9 -> DST   (25% + 25%)\n")
    info("           -> ALL edges carry traffic except the s7<->s8 wire\n")
    info("  Attack:  fake RREQ -> controller sends H's packets over s7->s8 wire;\n")
    info("           G drops (per-packet, ramping to 100%) -> DST gets nothing\n")
    info("=" * 62 + "\n\n")


def custom_topology():
    net, src, dst = build_net()
    _print_map()
    CLI(net)
    net.stop()


if __name__ == '__main__':
    setLogLevel('info')
    custom_topology()
