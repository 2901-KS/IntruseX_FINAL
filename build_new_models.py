import os, sys, json, hashlib, argparse, warnings
import numpy as np, pandas as pd, joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, ExtraTreesClassifier
from scipy.special import softmax
from scipy.stats import weibull_min
from sklearn.metrics import log_loss, precision_recall_fscore_support, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')
FEATURES=['NFD','DSPI','FTER','SRLD','IDTI','MSB','MLTD','FSMI','CFDI','CDDI']
STAGES=[0,1,2,3,4]
STAGE_NAMES={0:'S0 Normal / No Fault',1:'S1 Stealth / Isolated Dropping',2:'S2 Intermittent / Bursty Dropping',3:'S3 Selective / Structured Dropping',4:'S4 Persistent Structured Degradation'}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data/raw/dataset_all.csv'); ap.add_argument('--out',default='artifacts/1ce'); a=ap.parse_args()
 os.makedirs(a.out,exist_ok=True)
 raw=pd.read_csv(a.data,low_memory=False)
 missing=[c for c in FEATURES if c not in raw]
 if missing: raise ValueError(f'Missing signature features: {missing}')
 # T is a transition boundary, not a sixth state. Keep a copy for audit only.
 raw['stage_id']=raw['stage'].astype(str).str.extract(r'([0-4])$')[0]
 raw['stage_id']=pd.to_numeric(raw['stage_id'],errors='coerce')
 usable=raw[raw.stage_id.notna()].copy(); usable.stage_id=usable.stage_id.astype(int)
 runs=sorted(usable.run_id.unique().tolist())
 if len(runs)<3: raise ValueError('At least three independent runs are required')
 if runs==list(range(1,10)): train_runs=runs[:6]; val_runs=runs[6:7]; test_runs=runs[7:]
 else:
  n=len(runs); ntr=max(1,int(n*.7)); nv=max(1,int(n*.15));
  if ntr+nv>=n: ntr,nv=n-2,1
  train_runs,val_runs,test_runs=runs[:ntr],runs[ntr:ntr+nv],runs[ntr+nv:]
 train=usable[usable.run_id.isin(train_runs)].copy(); val=usable[usable.run_id.isin(val_runs)].copy(); test=usable[usable.run_id.isin(test_runs)].copy()
 # train-only imputation and scaling
 imp=SimpleImputer(strategy='median'); scaler=StandardScaler()
 Xtr0=imp.fit_transform(train[FEATURES]); Xv0=imp.transform(val[FEATURES]); Xt0=imp.transform(test[FEATURES])
 Xtr=scaler.fit_transform(Xtr0); Xv=scaler.transform(Xv0); Xt=scaler.transform(Xt0)
 prep={'features':FEATURES,'imputer':imp,'scaler':scaler,'feature_count':10,'split':{'mode':'grouped_run_holdout','train_runs':train_runs,'validation_runs':val_runs,'test_runs':test_runs},'training_median_scaled':np.median(Xtr,axis=0).tolist()}
 joblib.dump(prep,os.path.join(a.out,'preprocessing.joblib'),compress=3)
 ytr=train.attack_label.astype(int).to_numpy(); yv=val.attack_label.astype(int).to_numpy(); yt=test.attack_label.astype(int).to_numpy()
 models={
  'Logistic Regression':LogisticRegression(max_iter=1500,class_weight='balanced',C=1.0,random_state=42),
  'Random Forest':RandomForestClassifier(n_estimators=180,max_depth=None,min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=-1,random_state=42),
  'Extra Trees':ExtraTreesClassifier(n_estimators=180,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=42),
  'Histogram Gradient Boosting':HistGradientBoostingClassifier(max_iter=160,learning_rate=.08,max_leaf_nodes=20,l2_regularization=1.0,random_state=42)
 }
 metrics={}
 for name,m in models.items():
  m.fit(Xtr,ytr); p=m.predict_proba(Xt)[:,1]; pred=(p>=.5).astype(int)
  metrics[name]=cls_metrics(yt,pred,p)
  joblib.dump(m,os.path.join(a.out,'attack_'+slug(name)+'.joblib'),compress=3)
 # best model selected by validation F1, not test performance
 val_scores={}
 for name,m in models.items():
  pv=m.predict_proba(Xv)[:,1]; val_scores[name]=float(f1_score(yv,pv>=.5,zero_division=0))
 best_name=max(val_scores,key=val_scores.get); best=models[best_name]
 # calibrate threshold on validation F1
 vp=best.predict_proba(Xv)[:,1]; thresholds=np.linspace(.05,.95,181); thr=float(max(thresholds,key=lambda t:f1_score(yv,vp>=t,zero_division=0)))
 bp=best.predict_proba(Xt)[:,1]; metrics['selected_model']=best_name; metrics['selected_model_validation_f1']=val_scores[best_name]; metrics['selected_model_test_calibrated']=cls_metrics(yt,bp>=thr,bp); metrics['selected_threshold']=thr
 joblib.dump(best,os.path.join(a.out,'attack_detector.joblib'),compress=3)
 # Sequence samples for causal stage classification: chronological 16-row windows.
 def seq_data(part,history=16,stride=8):
  seqs=[]; labels=[]
  for _,g in part.sort_values(['run_id','node_id','episode','t_rel']).groupby(['run_id','node_id','episode'],sort=False):
   z=scaler.transform(imp.transform(g[FEATURES])); st=g.stage_id.to_numpy(int)
   for end in range(history-1,len(g),stride):
    seqs.append(z[end-history+1:end+1]); labels.append(int(st[end]))
  return np.asarray(seqs,dtype=np.float32),np.asarray(labels,dtype=int)
 seqtr,ystr=seq_data(train); seqv,ysv=seq_data(val); seqt,yst=seq_data(test)
 def temporal_features(seqs):
  feats=[]
  for q in seqs:
   ix=np.arange(len(q),dtype=float); slope=np.polyfit(ix,q,1)[0]
   feats.append(np.concatenate([q[-1],q.mean(0),q.std(0),q[-1]-q[0],slope]))
  return np.asarray(feats,dtype=np.float32)
 Xst=temporal_features(seqtr); Xsv=temporal_features(seqv); Xstt=temporal_features(seqt)
 stage_candidates={
  'RF balanced':RandomForestClassifier(n_estimators=250,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=42),
  'ExtraTrees balanced':ExtraTreesClassifier(n_estimators=250,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=42),
  'HistGradient':HistGradientBoostingClassifier(max_iter=180,learning_rate=.06,max_leaf_nodes=20,l2_regularization=1.0,random_state=42)}
 stage_val={}
 for name,model in stage_candidates.items():
  model.fit(Xst,ystr); pv=model.predict(Xsv).astype(int)
  stage_val[name]={'macro_f1':float(f1_score(ysv,pv,average='macro',zero_division=0)),
                   'balanced_accuracy':float(balanced_accuracy_score(ysv,pv))}
 stage_name=max(stage_val,key=lambda k:stage_val[k]['macro_f1']); stage_model=stage_candidates[stage_name]
 raw_val=np.clip(stage_model.predict_proba(Xsv),1e-9,1)
 classes=stage_model.classes_.astype(int)
 temperatures=np.exp(np.linspace(np.log(.35),np.log(4.0),100))
 temperature=float(min(temperatures,key=lambda t:log_loss(ysv,softmax(np.log(raw_val)/t,axis=1),labels=classes)))
 raw_test=np.clip(stage_model.predict_proba(Xstt),1e-9,1)
 calibrated=softmax(np.log(raw_test)/temperature,axis=1)
 stage_pred=classes[calibrated.argmax(axis=1)]
 per_class={}
 for sid in STAGES:
  pr,re,ff,_=precision_recall_fscore_support(yst,stage_pred,labels=[sid],zero_division=0)
  per_class[f'S{sid}']={'precision':float(pr[0]),'recall':float(re[0]),'f1':float(ff[0]),'support':int((yst==sid).sum())}
 stage_metrics={'selected_model':stage_name,'validation_macro_f1':stage_val[stage_name]['macro_f1'],
  'temperature':temperature,'test_accuracy':float(accuracy_score(yst,stage_pred)),
  'test_macro_f1':float(f1_score(yst,stage_pred,average='macro',zero_division=0)),
  'test_balanced_accuracy':float(balanced_accuracy_score(yst,stage_pred)),
  'classes':classes.astype(int).tolist(),'per_class':per_class,
  'confusion_matrix':confusion_matrix(yst,stage_pred,labels=STAGES).tolist(),
  'candidate_validation_scores':stage_val,'note':'S1 remains weak and is reported without masking.'}
 joblib.dump({'model':stage_model,'classes':classes.astype(int).tolist(),'features':FEATURES,'history':16,'stride':8,
  'temperature':temperature,'selection_metric':'validation_macro_f1','validation_macro_f1':stage_val[stage_name]['macro_f1'],
  'candidate_validation_scores':stage_val},os.path.join(a.out,'stage_detector_improved.joblib'),compress=3)
 joblib.dump({'model':stage_model,'classes':classes.astype(int).tolist(),'features':FEATURES,'history':16,'stride':8,
  'temperature':temperature},os.path.join(a.out,'stage_detector.joblib'),compress=3)
 json.dump(stage_metrics,open(os.path.join(a.out,'stage_model_comparison.json'),'w'),indent=2)
 # Domain-constrained transition graph: self, adjacent escalation/regression,
 # and recovery to S0. Arbitrary jumps are excluded from production validation.
 allowed={(0,0),(0,1),(1,1),(1,2),(1,0),(2,2),(2,3),(2,1),(2,0),
          (3,3),(3,4),(3,2),(3,0),(4,4),(4,3),(4,0)}
 counts=np.zeros((5,5),dtype=float)
 for i,j in allowed: counts[i,j]=1.0
 for _,g in train.sort_values(['run_id','node_id','episode','t_rel']).groupby(['run_id','node_id','episode'],sort=False):
  st=g.stage_id.to_numpy(int)
  for i,j in zip(st[:-1],st[1:]):
   if (int(i),int(j)) in allowed: counts[int(i),int(j)]+=1.0
 trans=counts/counts.sum(axis=1,keepdims=True)
 # Completed training-run sojourns only; final episode segments are right-censored.
 durations={str(s):[] for s in STAGES}
 for _,g in train.sort_values(['run_id','node_id','episode','t_rel']).groupby(['run_id','node_id','episode'],sort=False):
  st=g.stage_id.to_numpy(int); tm=pd.to_numeric(g.t_rel,errors='coerce').fillna(0).to_numpy(float)
  starts=[0]+[i for i in range(1,len(st)) if st[i]!=st[i-1]]
  for k in range(len(starts)-1):
   a0,a1=starts[k],starts[k+1]; sid=int(st[a0])
   durations[str(sid)].append(max(float(tm[a1]-tm[a0]),1e-3))
 duration_weibull={}
 for sid in STAGES:
  vals=durations[str(sid)]
  if len(vals)>=3:
   shape,loc,scale=weibull_min.fit(vals,floc=0)
   duration_weibull[str(sid)]={'shape':float(shape),'scale':float(scale),'n':len(vals),
    'mean':float(weibull_min.mean(shape,loc=0,scale=scale))}
 duration_seconds={k:{'median':float(np.median(v)) if v else None,
  'mean':float(np.mean(v)) if v else None,'n':len(v)} for k,v in durations.items()}
 # Low-rate intensity regressor: r_mal is a supervised target only; never a feature.
 attack_train=train[train.attack_label.astype(int)==1].copy(); attack_val=val[val.attack_label.astype(int)==1].copy(); attack_test=test[test.attack_label.astype(int)==1].copy()
 rreg=HistGradientBoostingRegressor(max_iter=140,learning_rate=.06,max_leaf_nodes=20,l2_regularization=1.0,random_state=42)
 rreg.fit(scaler.transform(imp.transform(attack_train[FEATURES])),attack_train.r_mal.astype(float).to_numpy())
 rp=np.clip(rreg.predict(scaler.transform(imp.transform(attack_test[FEATURES]))),0,1); rtrue=attack_test.r_mal.astype(float).to_numpy()
 lowrate={'target':'r_mal','features':FEATURES,'target_is_not_an_input':True,'test_mae':float(mean_absolute_error(rtrue,rp)),'test_r2':float(r2_score(rtrue,rp)) if len(rtrue)>1 else None,'test_n':len(rtrue),'low_rate_ceiling':0.05,'ceiling_source':'PDF illustrative ceiling; configurable and must be validated against attack-generation design','test_predicted_low_rate_fraction':float(np.mean(rp<=.05))}
 joblib.dump(rreg,os.path.join(a.out,'low_rate_intensity_regressor.joblib'),compress=3)
 # Feature importances for explainability
 impvals=best.feature_importances_ if hasattr(best,'feature_importances_') else np.abs(best.coef_[0])
 explain=sorted([{'feature':f,'importance':float(v)} for f,v in zip(FEATURES,impvals)],key=lambda x:x['importance'],reverse=True)
 results={'dataset':{'file':os.path.basename(a.data),'sha256':hashlib.sha256(open(a.data,'rb').read()).hexdigest(),'rows':len(raw),'columns':len(raw.columns),'usable_rows':len(usable),'transition_rows_T':int(raw.stage.astype(str).eq('T').sum()),'runs':runs,'nodes':sorted(raw.node_id.astype(str).unique()),'episodes':sorted(map(int,raw.episode.unique())),'attack_label_counts':{str(k):int(v) for k,v in raw.attack_label.value_counts().items()},'stage_counts':{str(k):int(v) for k,v in raw.stage.value_counts().items()}},'split':prep['split'],'features':FEATURES,'attack_detection':{'models':metrics,'validation_f1_by_model':val_scores,'selected_model':best_name,'threshold':thr},'stage_detection':stage_metrics,'markov':{'transition_matrix':trans.tolist(),'duration_seconds':duration_seconds,'duration_weibull':duration_weibull,'allowed_transitions':[list(x) for x in sorted(allowed)],'transition_counts':counts.astype(int).tolist()},'low_rate_verification':lowrate,'feature_importance':explain,'methodology':{'preprocessing':'median imputation and StandardScaler fit on training runs only','split':'entire run IDs held out; train 1-6, validation 7, test 8-9','stage':'S0-S4 only; T transition boundaries excluded','low_rate':'r_mal used only as regression target for separate intensity model, never as an input feature','generalization':'unseen-run holdout; results should be reported with this split'}}
 json.dump(results,open(os.path.join(a.out,'metrics.json'),'w'),indent=2)
 json.dump({'transition_matrix':trans.tolist(),'stage_names':STAGE_NAMES,'duration_seconds':duration_seconds,'duration_weibull':duration_weibull,'allowed_transitions':[list(x) for x in sorted(allowed)],'transition_counts':counts.astype(int).tolist()},open(os.path.join(a.out,'markov_model.json'),'w'),indent=2)
 json.dump({'best_model':best_name,'validation_f1':val_scores[best_name],'test_metrics':metrics['selected_model_test_calibrated'],'threshold':thr,'models':val_scores},open(os.path.join(a.out,'attack_model_comparison.json'),'w'),indent=2)
 print(json.dumps({'split':prep['split'],'attack':metrics['selected_model_test_calibrated'],'stage':stage_metrics,'low_rate':lowrate},indent=2))

def cls_metrics(y,p,prob):
 return {'accuracy':float(accuracy_score(y,p)),'precision':float(precision_score(y,p,zero_division=0)),'recall':float(recall_score(y,p,zero_division=0)),'f1':float(f1_score(y,p,zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'mcc':float(matthews_corrcoef(y,p)),'roc_auc':float(roc_auc_score(y,prob)),'pr_auc':float(average_precision_score(y,prob)),'confusion_matrix':confusion_matrix(y,p).tolist(),'n':len(y)}
def slug(x): return x.lower().replace(' ','_').replace('-','_')
if __name__=='__main__': main()
