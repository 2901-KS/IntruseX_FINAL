"""Leakage-safe S1/S0 separability and stage-label diagnostics.

Uses only the authoritative dataset and canonical 10-D feature contract.
Distribution statistics are computed on training runs only; held-out confusion
is copied from the already-frozen evaluation artifact for transparent context.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.schema import FEATURES
DATA=ROOT/'data/raw/dataset_all.csv'
ART=ROOT/'artifacts/1ce'
OUT=ROOT/'reports/stage_failure_analysis.json'

def main():
    raw=pd.read_csv(DATA,low_memory=False)
    raw['stage_id']=pd.to_numeric(raw.stage.astype(str).str.extract(r'([0-4])$')[0],errors='coerce')
    usable=raw[raw.stage_id.notna()].copy(); usable.stage_id=usable.stage_id.astype(int)
    prep=joblib.load(ART/'preprocessing.joblib')
    if prep['features'] != FEATURES: raise ValueError('Active artifact is not the exact 10-feature contract')
    split=prep['split']; train=usable[usable.run_id.isin(split['train_runs'])]
    s0=train[train.stage_id==0]; s1=train[train.stage_id==1]
    result={'dataset':str(DATA.relative_to(ROOT)),'features':FEATURES,'split':split,
      'training_rows':{'S0':len(s0),'S1':len(s1)},'s0_s1_feature_separability_training_only':{},
      'interpretation':[]}
    for f in FEATURES:
        a=s0[f].astype(float).dropna().to_numpy(); b=s1[f].astype(float).dropna().to_numpy()
        pooled=np.sqrt((np.var(a)+np.var(b))/2) if len(a) and len(b) else np.nan
        result['s0_s1_feature_separability_training_only'][f]={
          'S0_mean':float(np.mean(a)),'S1_mean':float(np.mean(b)),
          'S0_median':float(np.median(a)),'S1_median':float(np.median(b)),
          'standardized_mean_difference':float((np.mean(b)-np.mean(a))/pooled) if pooled>0 else None,
          'ks_statistic':float(ks_2samp(a,b).statistic),'ks_pvalue':float(ks_2samp(a,b).pvalue),
          'n_S0':len(a),'n_S1':len(b)}
    stage=json.load(open(ART/'stage_model_comparison.json'))
    result['heldout_test_baseline']={'macro_f1':stage['test_macro_f1'],'balanced_accuracy':stage['test_balanced_accuracy'],
      'S1':stage['per_class']['S1'],'confusion_matrix':stage['confusion_matrix'],
      'S1_to_S0_count':int(stage['confusion_matrix'][1][0])}
    result['interpretation'] += [
      'S1/S0 overlap is assessed feature-by-feature on training runs only; univariate separation does not establish multivariate impossibility.',
      'The held-out test confusion matrix is reported as a frozen baseline and is not used for feature selection.',
      'If S1 and S0 overlap strongly across all ten features, reliable separation may require better labels, additional temporal/context evidence, or revised stage definitions; do not fabricate samples or alter the test set.'
    ]
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
