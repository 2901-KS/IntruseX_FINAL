from pathlib import Path
import sys, json, numpy as np, pandas as pd, torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from data.dataset import make_datasets
from data.schema import FEATURES, STAGES, STAGE_LABELS
from models.red_sds import REDSDS
from models.baselines import RF, GRUDetector
from baselines.semimarkov import FeatureWeightedSemiMarkov
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,matthews_corrcoef,precision_recall_fscore_support,confusion_matrix,mean_absolute_error,mean_squared_error

def metrics(y,p):
 pr,re,f,s=precision_recall_fscore_support(y,p,labels=STAGES,zero_division=0)
 return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'weighted_f1':float(f1_score(y,p,average='weighted',zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'mcc':float(matthews_corrcoef(y,p)),'per_class':{str(c):{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(f[i]),'support':int(s[i])} for i,c in enumerate(STAGES)},'confusion_matrix':confusion_matrix(y,p,labels=STAGES).tolist(),'n_windows':int(len(y))}

def arrays(ds):
 X=np.stack([b['x'][-1].numpy() for b in ds]); y=np.array([int(b['stage']) for b in ds]); n=np.array([int(b['next_stage']) for b in ds]); d=np.array([float(b['sojourn']) for b in ds]); return X,y,n,d

def main():
 data='data/raw/lrbh_features.csv'; ckpt_path='artifacts/red_sds.pt'; raw_source=pd.read_csv(data); raw=raw_source.copy(); ds,sc,sp=make_datasets(raw,32,8,42); loader=torch.utils.data.DataLoader(ds['test'],batch_size=256,shuffle=False)
 ck=torch.load(ckpt_path,map_location='cpu',weights_only=False); model=REDSDS(len(ck['columns']),int(ck['hidden']),5); model.load_state_dict(ck['model_state']); model.eval()
 ys=[];ps=[];ns=[];nps=[];dt=[];dp=[]
 with torch.no_grad():
  for b in loader:
   out,cur,nxt,mean=model.infer(b['x']); ys.extend(b['stage'].numpy()); ps.extend(cur.argmax(-1).numpy()); m=b['next_stage'].numpy()>=0; ns.extend(b['next_stage'].numpy()[m]); nps.extend(nxt.argmax(-1).numpy()[m]); dd=b['sojourn'].numpy(); mm=m&(dd>0); dt.extend(dd[mm]); dp.extend(mean.numpy()[mm])
 current=metrics(np.array(ys),np.array(ps)); nextm=metrics(np.array(ns),np.array(nps)); duration={'mae_seconds':float(mean_absolute_error(dt,dp)),'rmse_seconds':float(np.sqrt(mean_squared_error(dt,dp))),'n_events':len(dt)}
 Xtr,ytr,ntr,dtr=arrays(ds['train']); Xt,yt,nt,dd=arrays(ds['test'])
 rf=RF().fit(Xtr,ytr); rf_m=metrics(yt,rf.predict(Xt))
 sm=FeatureWeightedSemiMarkov(5).fit(Xtr,ytr,ntr,dtr,FEATURES); smn=sm.predict_next_proba(Xt,yt).argmax(1); mask=nt>=0; sm_next=metrics(nt[mask],smn[mask]); smdur=np.array([sm.duration.get(int(s),{}).get('mean',0.) for s in yt]); dm=mask&(dd>0); sm_dur={'mae_seconds':float(mean_absolute_error(dd[dm],smdur[dm])),'rmse_seconds':float(np.sqrt(mean_squared_error(dd[dm],smdur[dm]))),'n_events':int(dm.sum())}
 # GRU baseline, deterministic seed and same split. It is a baseline only; no model artifact is retained.
 torch.manual_seed(42); gru=GRUDetector(len(FEATURES),64,5); opt=torch.optim.AdamW(gru.parameters(),lr=2e-3,weight_decay=1e-4); counts=np.bincount(ytr,minlength=5); w=torch.tensor(np.clip(len(ytr)/(5*np.maximum(counts,1)),.5,10),dtype=torch.float32); trl=torch.utils.data.DataLoader(ds['train'],batch_size=512,shuffle=True)
 for _ in range(8):
  gru.train()
  for b in trl:
   loss=torch.nn.functional.cross_entropy(gru(b['x']),b['stage'],weight=w); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(gru.parameters(),2); opt.step()
 gru.eval(); gp=[]
 with torch.no_grad():
  for b in loader: gp.extend(gru(b['x']).argmax(-1).numpy())
 gru_m=metrics(yt,np.array(gp))
 result={'dataset':{'raw_rows':len(raw_source),'usable_rows_after_T_filter':len(raw),'transition_rows_removed':int((raw_source['stage']=='T').sum()),'runs':int(raw.run_id.nunique()),'nodes':sorted(raw.node_id.astype(str).unique()),'features':FEATURES,'stage_classes':STAGE_LABELS,'train_runs':sp.train_ids,'validation_runs':sp.val_ids,'test_runs':sp.test_ids,'split_mode':sp.mode,'train_rows':int(len(raw[raw.run_id.isin(sp.train_ids)])),'validation_rows':int(len(raw[raw.run_id.isin(sp.val_ids)])),'test_rows':int(len(raw[raw.run_id.isin(sp.test_ids)]))},'current_stage':current,'next_stage':nextm,'duration':duration,'baselines':{'Random Forest':{'current_stage':rf_m,'next_stage':'not_applicable','duration':'not_applicable'},'GRU':{'current_stage':gru_m,'next_stage':'not_applicable','duration':'not_applicable'},'FeatureWeighted Semi-Markov':{'current_stage':'not_applicable','next_stage':sm_next,'duration':sm_dur}}}
 json.dump(result,open('artifacts/red_sds_4run_results.json','w'),indent=2)
 with open('artifacts/red_sds_4run_results.txt','w') as f:
  f.write('IntruSex-BH RED-SDS — Final 4-run evaluation\n\n'); f.write(json.dumps(result,indent=2)); f.write('\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__': main()
