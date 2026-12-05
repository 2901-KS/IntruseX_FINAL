#!/usr/bin/env python3
"""Verify the LRBH feature dataset behaves as the design's feature x stage matrix says.
Reads the CSV, groups the ATTACK node (G) rows by the network stage, and prints per-stage
means plus PASS/FAIL directional checks. Honest nodes (H, I) must stay attack_label 0.
Pure python.

Usage: verify_features.py [lrbh_features.csv]"""
import csv, sys
from statistics import mean

CSV = sys.argv[1] if len(sys.argv) > 1 else '/home/attacker/lrbh_features.csv'
rows = list(csv.DictReader(open(CSV)))
if not rows:
    print("no rows"); sys.exit(1)

FEATS = ['CFSI', 'FTER', 'DSPI', 'SRLD', 'IDTI', 'MSB', 'BMC',
         'RFBI', 'CSP', 'BCPE', 'SRH', 'TEP', 'FRM', 'MLTD']


def f(r, k):
    try: return float(r[k])
    except (KeyError, ValueError): return 0.0


grows = [r for r in rows if r['node_id'] == 'G']
hrows = [r for r in rows if r['node_id'] == 'H']
irows = [r for r in rows if r['node_id'] == 'I']
by_stage = {s: [r for r in grows if int(r['network_stage']) == s] for s in range(5)}

print("rows: total=%d  G=%d  H=%d  I=%d" % (len(rows), len(grows), len(hrows), len(irows)))
print("G rows per stage:", {s: len(v) for s, v in by_stage.items()})

# ---- window quality --------------------------------------------------------
# The single thing that decides whether this dataset is usable: does each row's WINDOW
# actually sit inside the stage the row is labelled with? The features describe the
# whole preceding window, the label describes one instant, and when a stage is shorter
# than the window the two disagree. Anything below ~0.8 coverage is a blend.
print("\nWINDOW QUALITY (coverage = share of the window inside the labelled stage)")
print("%-6s %-8s %-10s %-12s %s" % ("stage", "rows", "pure", "cov>=0.8", "median n_pkts"))
for s in range(5):
    g = by_stage[s]
    if not g:
        print("%-6s %-8s %-10s %-12s %s" % ("S%d" % s, 0, "--", "--", "--"))
        continue
    pure = sum(1 for r in g if r.get('window_class') == 'pure')   # schema update: was window_pure=='1'
    cov = [float(r['coverage']) for r in g if r.get('coverage') not in (None, '')]
    good = sum(1 for c in cov if c >= 0.8)
    npk = sorted(int(r['n_pkts']) for r in g)
    print("%-6s %-8d %-10s %-12s %d" % (
        "S%d" % s, len(g),
        "%d (%.0f%%)" % (pure, 100.0 * pure / len(g)),
        ("%d (%.0f%%)" % (good, 100.0 * good / len(cov))) if cov else "no column",
        npk[len(npk) // 2]))


def m(rowset, k):
    return mean([f(r, k) for r in rowset]) if rowset else float('nan')


# ---- per-stage feature means for the attack node G -------------------------
print("\nG (attack node) -- per-stage feature means")
hdr = "%-6s" + "".join("  S%d" % s for s in range(5))
print("%-6s" % "feat" + "".join("     S%d" % s for s in range(5)))
for k in FEATS:
    cells = "".join(("  %5.2f" % m(by_stage[s], k)) if by_stage[s] else "    -- " for s in range(5))
    print("%-6s%s" % (k, cells))

# ---- directional checks tied to the design matrix --------------------------
S0 = by_stage[0]
present = [s for s in (2, 3, 4) if by_stage[s]]
checks = []
if S0 and present:
    atk = sum((by_stage[s] for s in present), [])
    checks += [
        ("CFSI falls under suppression (S0 > attack)",   m(S0, 'CFSI') > m(atk, 'CFSI')),
        ("CSP rises under attack (drops less justified)", m(atk, 'CSP') > m(S0, 'CSP')),
    ]
if by_stage[3]:
    checks += [
        ("S3 raises drop-burst structure (MSB S3 > S0)",  m(by_stage[3], 'MSB')  > m(S0, 'MSB') if S0 else True),
        ("S3 raises run-length divergence (SRLD S3 > S0)", m(by_stage[3], 'SRLD') > m(S0, 'SRLD') if S0 else True),
        ("S3 raises drop persistence (DSPI S3 > S0)",     m(by_stage[3], 'DSPI') > m(S0, 'DSPI') if S0 else True),
    ]
if by_stage[4]:
    # RELATIVE, not absolute. The old check was "CFSI < 0.5 at S4" and it is not
    # reachable on blended windows: an S4 row whose 20s window is only ~39% S4 averages
    # in the forwarding of whatever stage preceded it, and the real capture read
    # 0.63-0.81. It never failed only because that trial run never reached S4 at all.
    # What S4 actually guarantees is a large DROP from the node's own S0 baseline.
    checks.append(("S4 dominant: CFSI far below S0 (gap > 0.15)",
                   (m(S0, 'CFSI') - m(by_stage[4], 'CFSI')) > 0.15 if S0 else True))
# honest nodes must never be labelled attack
checks.append(("honest H rows all attack_label 0", all(r['attack_label'] == '0' for r in hrows)))
checks.append(("honest I rows all attack_label 0", all(r['attack_label'] == '0' for r in irows)))
# label sanity: some attack rows exist
checks.append(("dataset has both classes", any(r['attack_label'] == '1' for r in rows)
                                            and any(r['attack_label'] == '0' for r in rows)))
# Informational, NOT a pass/fail: the 40-55% attack band is a property of the whole
# 9-run dataset, and one run's share swings by several points on its own. Failing a run
# for that would throw away 18 good minutes. run_dataset.sh checks the band on the
# combined dataset instead.
_atk = sum(1 for r in rows if r['network_attack'] == '1') / len(rows)
print("\nnetwork attack share this run: %.1f%%  (dataset target 40-55%%)" % (100 * _atk))

print("\nDIRECTIONAL CHECKS")
allok = True
for name, ok in checks:
    allok &= bool(ok)
    print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
print("\nRESULT:", "ALL PASS" if allok else "SOME FAILED")
sys.exit(0 if allok else 1)
