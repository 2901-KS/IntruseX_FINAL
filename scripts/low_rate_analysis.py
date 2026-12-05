"""Offline, non-inference low-rate evidence audit.

r_mal is treated strictly as metadata/ground-truth analysis. It is NEVER fed to
training, scaling, stage prediction, risk, or API inference. The report is
therefore descriptive rather than a standalone deployed verifier.
"""
import argparse,json,pandas as pd,numpy as np

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--out',default='artifacts/1ce/low_rate_analysis.json'); a=ap.parse_args()
    d=pd.read_csv(a.data); pos=d[d.attack_label==1].copy(); r=pd.to_numeric(pos['r_mal'],errors='coerce').dropna()
    qs={str(q):float(r.quantile(q)) for q in [0.10,0.25,0.50,0.75,0.90]}
    out={'status':'offline_descriptive_only','source':'r_mal','used_as_model_input':False,'reason':'r_mal is metadata/ground-truth-derived and is excluded from the primary ten-feature inference contract','positive_attack_rows':int(len(pos)),'r_mal_quantiles':qs,
         'low_rate_attack_share_at_quantiles':{str(q):float((r<=v).mean()) for q,v in qs.items()}}
    json.dump(out,open(a.out,'w'),indent=2); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
