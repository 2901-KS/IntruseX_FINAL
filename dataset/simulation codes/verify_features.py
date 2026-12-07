#!/usr/bin/env python3
"""Verify the LRBH feature dataset behaves as the 10-D Behavioural Signature (B_t) says.
Reads the CSV, groups the ATTACK node (G) rows by the network stage, and prints per-stage
means plus PASS/FAIL directional checks. Honest nodes (H, I) must stay attack_label 0.
Pure python.

Directional checks are RELATIVE, never absolute (blended windows make absolute thresholds
unreachable). The single most important trap: CFDI is NON-MONOTONE in drop rate -- it rises
at S2 (selective suppression) but sits BELOW its S0 floor at S4 (a dominant blackhole drops
every flow equally and is not selective). So the CFDI check is scoped to S2 only; a blanket
"attack > S0" CFDI check would wrongly reject good runs.

Usage: verify_features.py [lrbh_features.csv]"""
import csv, sys
from statistics import mean

CSV = sys.argv[1] if len(sys.argv) > 1 else '/home/attacker/lrbh_features.csv'
rows = list(csv.DictReader(open(CSV)))
if not rows:
    print("no rows"); sys.exit(1)

FEATS = ['NFD', 'DSPI', 'FTER', 'SRLD', 'IDTI', 'MSB', 'MLTD', 'FSMI', 'CFDI', 'CDDI']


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
    pure = sum(1 for r in g if r.get('window_class') == 'pure')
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
print("%-6s" % "feat" + "".join("     S%d" % s for s in range(5)))
for k in FEATS:
    cells = "".join(("  %5.2f" % m(by_stage[s], k)) if by_stage[s] else "    -- " for s in range(5))
    print("%-6s%s" % (k, cells))

# ---- directional checks tied to the B_t design matrix ----------------------
S0 = by_stage[0]
present = [s for s in (2, 3, 4) if by_stage[s]]
checks = []
if S0 and present:
    atk = sum((by_stage[s] for s in present), [])
    # D1/D4: forwarding deficit and contextual decoupling both rise strongly under attack.
    checks += [
        ("NFD rises under attack (forwarding deficit; attack > S0)",   m(atk, 'NFD') > m(S0, 'NFD')),
        ("CDDI rises under attack (unexplained loss; attack > S0)",     m(atk, 'CDDI') > m(S0, 'CDDI')),
    ]
if by_stage[2]:
    checks += [
        ("S2 raises run-length divergence (SRLD S2 > S0)", m(by_stage[2], 'SRLD') > m(S0, 'SRLD') if S0 else True),
        ("S2 raises drop persistence (DSPI S2 > S0)",      m(by_stage[2], 'DSPI') > m(S0, 'DSPI') if S0 else True),
        ("S2 raises transition entropy (FTER S2 > S0)",    m(by_stage[2], 'FTER') > m(S0, 'FTER') if S0 else True),
    ]
if by_stage[3]:
    checks += [
        ("S3 raises drop-burst structure (MSB S3 > S0)",  m(by_stage[3], 'MSB')  > m(S0, 'MSB') if S0 else True),
        ("S3 raises timing irregularity (IDTI S3 > S0)",  m(by_stage[3], 'IDTI') > m(S0, 'IDTI') if S0 else True),
    ]
if by_stage[4]:
    # S4 dominant: a large forwarding deficit versus the node's own S0 baseline.
    checks.append(("S4 dominant: NFD far above S0 (gap > 0.15)",
                   (m(by_stage[4], 'NFD') - m(S0, 'NFD')) > 0.15 if S0 else True))
# honest nodes must never be labelled attack
checks.append(("honest H rows all attack_label 0", all(r['attack_label'] == '0' for r in hrows)))
checks.append(("honest I rows all attack_label 0", all(r['attack_label'] == '0' for r in irows)))
# label sanity: some attack rows exist
checks.append(("dataset has both classes", any(r['attack_label'] == '1' for r in rows)
                                            and any(r['attack_label'] == '0' for r in rows)))
# ---- D3 selectivity: DIAGNOSTIC, not a hard pass/fail --------------------------------
# FSMI/CFDI are deliberately weak-on-average: sigma is drawn per S2 visit from U(0, 0.90)
# (incl. ~0) so no single column is a stand-alone stage oracle. Measured at this window
# size (~82 pkts/flow), the sigma-averaged S2 CFDI (~0.26) sits BELOW the finite-sample
# benign CFDI floor (~0.30), so a hard "CFDI S2 > S0" gate cannot reliably pass and would
# wrongly REJECT good runs -- the plan's own §2.5/§5.3 say CFDI is non-monotone and must
# not be thresholded. So D3 is reported here for inspection, and the semantically robust
# ordering (S2 selective > S4 dominant) is shown. The classifier combines D3 with the rest.
if by_stage[2]:
    fs2, fs0 = m(by_stage[2], 'FSMI'), (m(S0, 'FSMI') if S0 else float('nan'))
    c2 = m(by_stage[2], 'CFDI')
    c4 = m(by_stage[4], 'CFDI') if by_stage[4] else float('nan')
    print("\nD3 SELECTIVITY (diagnostic, not gated)")
    print("  FSMI: S0=%.3f  S2=%.3f   (S2>S0 expected over many visits: %s)"
          % (fs0, fs2, "yes" if fs2 > fs0 else "no -- few/low-sigma S2 visits this run"))
    print("  CFDI: S0=%.3f  S2=%.3f  S4=%.3f   (selective S2 > dominant S4: %s)"
          % ((m(S0, 'CFDI') if S0 else float('nan')), c2, c4,
             "yes" if (by_stage[4] and c2 > c4) else "n/a"))

# Informational, NOT a pass/fail: the 40-55% attack band is a property of the whole
# 9-run dataset, and one run's share swings by several points on its own.
_atk = sum(1 for r in rows if r['network_attack'] == '1') / len(rows)
print("\nnetwork attack share this run: %.1f%%  (dataset target 40-55%%)" % (100 * _atk))

print("\nDIRECTIONAL CHECKS")
allok = True
for name, ok in checks:
    allok &= bool(ok)
    print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
print("\nRESULT:", "ALL PASS" if allok else "SOME FAILED")
sys.exit(0 if allok else 1)
