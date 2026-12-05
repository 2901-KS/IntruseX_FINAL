import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_s1_network_stage_repeats_across_attacker_and_honest_nodes():
    df = pd.read_csv(ROOT / 'data/raw/dataset_all.csv')
    s1 = df[df.stage.astype(str).eq('S1')]
    rates = s1.groupby(['node_id', 'node_role']).attack_label.mean().to_dict()
    assert rates[('G', 'attacker')] == 1.0
    assert rates[('H', 'honest')] == 0.0
    assert rates[('I', 'honest')] == 0.0
    # For complete S1 timestamp triplets, the network-stage label is repeated.
    counts = s1.groupby(['run_id', 'episode', 't_rel']).stage.nunique()
    assert (counts == 1).all()
