
import os, json, random, argparse
import numpy as np, pandas as pd, torch, joblib
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix,matthews_corrcoef,brier_score_loss,balanced_accuracy_score,mean_absolute_error
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from data.schema import FEATURES,STAGES,STAGE_LABELS,assert_feature_registry
from data.dataset import make_datasets
from models.red_sds import REDSDS
from models.baselines import MLPDetector
from models.stage_temporal import CausalStageDetector

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def flat(ds):
    X=[]; ys=[]; ya=[]; nxt=[]; dur=[]; ev=[]
    for i in range(len(ds)):
        b=ds[i]; X.append(b["x"][-1].numpy()); ys.append(int(b["stage"]))
        nxt.append(int(b["next_stage"])); dur.append(float(b["sojourn"])); ev.append(float(b["event_observed"]))
        # Dataset window does not carry attack label, so recover it from stored dataframe row.
        ya.append(int(ds.df.iloc[ds.samples[i][1]]["attack_label"]))
    return np.asarray(X),np.asarray(ys),np.asarray(ya),np.asarray(nxt),np.asarray(dur),np.asarray(ev)

def cls_metrics(y,p,prob=None):
    out={"accuracy":float(accuracy_score(y,p)),"precision":float(precision_score(y,p,zero_division=0)),
         "recall":float(recall_score(y,p,zero_division=0)),"f1":float(f1_score(y,p,zero_division=0)),
         "specificity":float(recall_score(1-y,1-p,zero_division=0)),"fpr":float(np.mean((y==0)&(p==1))),
         "fnr":float(np.mean((y==1)&(p==0))),"mcc":float(matthews_corrcoef(y,p)),
         "confusion_matrix":confusion_matrix(y,p).tolist(),"n":int(len(y))}
    if prob is not None:
        out["roc_auc"]=float(roc_auc_score(y,prob)); out["pr_auc"]=float(average_precision_score(y,prob)); out["brier"]=float(brier_score_loss(y,prob))
    return out

def stage_metrics(y,p):
    return {"accuracy":float(accuracy_score(y,p)),"macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),
            "weighted_f1":float(f1_score(y,p,average="weighted",zero_division=0)),"balanced_accuracy":float(balanced_accuracy_score(y,p)),
            "mcc":float(matthews_corrcoef(y,p)),"confusion_matrix":confusion_matrix(y,p,labels=STAGES).tolist()}

def best_threshold(y,prob):
    grid=np.linspace(.05,.95,181); scores=[f1_score(y,prob>=t,zero_division=0) for t in grid]; return float(grid[int(np.argmax(scores))])

def focal_cross_entropy(logits, target, weight=None, gamma=2.0):
    ce=torch.nn.functional.cross_entropy(logits,target,weight=weight,reduction="none")
    pt=torch.exp(-ce)
    return (((1-pt).clamp_min(1e-6)**gamma)*ce).mean()

def weibull_nll(shape_scale, duration, event):
    # shape k > 1 and scale lambda > 0; event=1 means observed transition,
    # event=0 is right-censored at the supplied episode-end exposure time.
    k=shape_scale[...,0].clamp_min(1.001)
    lam=shape_scale[...,1].clamp_min(1e-3)
    t=duration.clamp_min(1e-6)
    z=(t/lam).clamp_min(1e-8)
    log_h=torch.log(k)-torch.log(lam)+(k-1)*torch.log(z)
    H=z.pow(k).clamp_max(1e12)
    return torch.where(event>0.5, H-log_h, H).mean()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--epochs",type=int,default=40); ap.add_argument("--history",type=int,default=32); ap.add_argument("--stride",type=int,default=8); ap.add_argument("--hidden",type=int,default=96); ap.add_argument("--seed",type=int,default=42); ap.add_argument("--out",default="artifacts/1ce"); a=ap.parse_args()
    seed_all(a.seed); assert_feature_registry(); os.makedirs(a.out,exist_ok=True)
    raw=pd.read_csv(a.data); ds,sc,split,usable=make_datasets(raw,a.history,a.stride,a.seed)
    loaders={k:DataLoader(v,batch_size=256,shuffle=k=="train") for k,v in ds.items()}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model=REDSDS(10,a.hidden,5).to(device)
    # Class weights for stage and attack.
    y_stage=np.array([int(ds["train"][i]["stage"]) for i in range(len(ds["train"]))]); counts=np.bincount(y_stage,minlength=5)
    sw=torch.tensor(np.clip(len(y_stage)/(5*np.maximum(counts,1)),.5,10),dtype=torch.float32,device=device)
    y_attack=np.array([int(ds["train"].df.iloc[ds["train"].samples[i][1]]["attack_label"]) for i in range(len(ds["train"]))]); pos=max(y_attack.sum(),1); neg=max(len(y_attack)-pos,1)
    aw=torch.tensor([1.0,float(neg/pos)],device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4); best=(-1,None); hist=[]
    for ep in range(1,a.epochs+1):
        model.train(); losses=[]
        for b in loaders["train"]:
            x=b["x"].to(device); st=b["stage"].to(device); at=b["attack_label"].to(device).float()
            out=model(x);
            ls=focal_cross_entropy(out["stage_logits"][:,-1],st,weight=sw,gamma=1.5)
            la=torch.nn.functional.binary_cross_entropy_with_logits(out["attack_logits"][:,-1],at,pos_weight=aw[1])
            mask=b["next_stage"].to(device)>=0
            ln=torch.nn.functional.cross_entropy(out["next_stage_logits"][:,-1][mask],b["next_stage"].to(device)[mask],weight=sw) if mask.any() else torch.tensor(0.,device=device)
            duration=b["sojourn"].to(device); event=b["event_observed"].to(device)
            # Use the duration head corresponding to the observed current stage.
            stage_params=out["duration_params"][:,-1].gather(1,st.view(-1,1,1).expand(-1,1,2)).squeeze(1)
            dn=weibull_nll(stage_params,duration,event)
            loss=ls+la+0.35*ln+0.20*dn; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2); opt.step(); losses.append(float(loss.detach()))
        # validation attack/stage
        model.eval(); sy=[];sp=[];ay=[];apb=[]
        with torch.no_grad():
            for b in loaders["val"]:
                out=model(b["x"].to(device)); sy.extend(b["stage"].numpy()); sp.extend(out["stage_probabilities"][:,-1].argmax(1).cpu().numpy()); 
                ay.extend(b["attack_label"].numpy().tolist())
                apb.extend(out["attack_probabilities"][:,-1].cpu().numpy())
        vm=cls_metrics(np.array(ay),np.array(apb)>=.5,np.array(apb)); sm=stage_metrics(np.array(sy),np.array(sp)); score=0.50*vm["f1"]+0.50*sm["macro_f1"]; rec={"epoch":ep,"loss":float(np.mean(losses)),"val_attack_f1":vm["f1"],"val_stage_macro_f1":sm["macro_f1"],"selection_score":score}; hist.append(rec)
        if score>best[0]: best=(score,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[1]); model.eval()
    Xtr,ystr,yatr,ntr,dtr,etr=flat(ds["train"]); Xv,ysv,yav,nv,dv,ev=flat(ds["val"]); Xt,yst,yat,nt,dt,et=flat(ds["test"])
    lr=LogisticRegression(max_iter=2000,class_weight="balanced",random_state=a.seed).fit(Xtr,yatr)
    rf=RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=a.seed,n_jobs=-1).fit(Xtr,yatr)
    gb=GradientBoostingClassifier(random_state=a.seed).fit(Xtr,yatr)
    # Optional XGBoost if installed.
    xgb=None
    try:
        from xgboost import XGBClassifier
        xgb=XGBClassifier(n_estimators=300,max_depth=5,learning_rate=.05,subsample=.9,colsample_bytree=.9,eval_metric="logloss",random_state=a.seed,n_jobs=2)
        xgb.fit(Xtr,yatr)
    except Exception: pass
    # MLP baseline.
    mlp=MLPDetector(10,64).to(device); optm=torch.optim.AdamW(mlp.parameters(),lr=2e-3); tx=torch.tensor(Xtr,dtype=torch.float32,device=device); ty=torch.tensor(yatr,dtype=torch.float32,device=device)
    for _ in range(12):
        pred=mlp(tx); loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,ty,pos_weight=torch.tensor(max((ty==0).sum()/max((ty==1).sum(),1),1),device=device)); optm.zero_grad(); loss.backward(); optm.step()
    with torch.no_grad(): redp=model(torch.tensor(np.stack([b["x"].numpy() for b in ds["test"]]),dtype=torch.float32,device=device))["attack_probabilities"][:,-1].cpu().numpy() if len(ds["test"]) else np.array([])
    def model_probs(m): return m.predict_proba(Xt)[:,1]
    probs={"Logistic Regression":model_probs(lr),"Random Forest":model_probs(rf),"Gradient Boosting":model_probs(gb)}
    if xgb is not None: probs["XGBoost"]=model_probs(xgb)
    with torch.no_grad(): probs["MLP"]=torch.sigmoid(mlp(torch.tensor(Xt,dtype=torch.float32,device=device))).cpu().numpy()
    probs["RED-SDS"]=redp
    thresholds={"fixed_0.50":0.5,"validation_calibrated":best_threshold(yav,probs["RED-SDS"] if len(yav)==len(probs["RED-SDS"]) else np.full(len(yav),.5))}
    # RED-SDS val probabilities for threshold calibration.
    red_val=[]
    with torch.no_grad():
        for b in loaders["val"]: red_val.extend(model(b["x"].to(device))["attack_probabilities"][:,-1].cpu().numpy())
    thresholds["validation_calibrated"]=best_threshold(yav,np.array(red_val))
    # Stage-specific thresholds learned on validation; fallback global.
    st_probs=[]; st_val=[]
    with torch.no_grad():
        for b in loaders["val"]:
            o=model(b["x"].to(device)); st_probs.extend(o["attack_probabilities"][:,-1].cpu().numpy()); st_val.extend(b["stage"].numpy())
    st_probs=np.array(st_probs); st_val=np.array(st_val); stage_thr={str(s):best_threshold(yav[st_val==s],st_probs[st_val==s]) if np.any(st_val==s) and len(np.unique(yav[st_val==s]))>1 else thresholds["validation_calibrated"] for s in STAGES}
    thresholds["adaptive_by_stage"]=stage_thr
    # Dedicated causal stage detector: still uses only the ten canonical source
    # features, but exposes temporal statistics over B_1...B_t to improve stage
    # discrimination without introducing metadata/labels.
    def seqs(ds): return [b["x"].numpy() for b in ds]
    stage_detector=CausalStageDetector(n_estimators=500,random_state=a.seed,min_samples_leaf=2).fit(seqs(ds["train"]),ystr,FEATURES)
    stage_temporal_test=stage_detector.predict(seqs(ds["test"]))
    stage_temporal_probs=stage_detector.predict_proba(seqs(ds["test"]))
    joblib.dump(stage_detector,os.path.join(a.out,"stage_temporal_1ce.joblib"))

    # Test RED-SDS outputs.
    test_attack=[]; test_stage=[]; test_next=[]; test_dur=[]; true_next=[]
    with torch.no_grad():
        for b in loaders["test"]:
            o=model(b["x"].to(device)); test_attack.extend(o["attack_probabilities"][:,-1].cpu().numpy()); test_stage.extend(o["stage_probabilities"][:,-1].argmax(1).cpu().numpy()); test_next.extend(o["next_stage_probabilities"][:,-1].argmax(1).cpu().numpy()); test_dur.extend(model.duration_mean(o["duration_params"][:,-1],o["stage_probabilities"][:,-1]).cpu().numpy()); true_next.extend(b["next_stage"].numpy())
    test_attack=np.array(test_attack); test_stage=np.array(test_stage)
    test_red=cls_metrics(yat,test_attack>=.5,test_attack)
    test_stage_m=stage_metrics(yst,stage_temporal_test)
    test_stage_m["red_sds_stage_head"]=stage_metrics(yst,test_stage)
    duration_mask=np.asarray(true_next)>=0
    duration_mae=float(mean_absolute_error(dt[duration_mask],np.asarray(test_dur)[duration_mask])) if duration_mask.any() else 0.0
    # MBD on full causal standardized streams, reported on test rows only.
    from src.behavioral_signature.drift import causal_mbd
    mbd_by_idx={}
    for _,g in usable.sort_values(["run_id","node_id","episode","t_rel"]).groupby(["run_id","node_id","episode"]):
        arr=sc.transform(g); vals=causal_mbd(arr)
        for ix,v in zip(g.index,vals): mbd_by_idx[ix]=float(v)
    # Persist artifacts.
    joblib.dump(sc,os.path.join(a.out,"scaler_1ce.joblib"))
    ck={"model":"RED-SDS","model_version":"1ce-10feature-v1","input_dim":10,"hidden":a.hidden,"history":a.history,"columns":FEATURES,"stage_ids":STAGES,"stage_labels":STAGE_LABELS,
        "dataset_identifier":os.path.basename(a.data),"dataset_sha256":__import__("hashlib").sha256(open(a.data,"rb").read()).hexdigest(),
        "preprocessing":sc.state_dict(),"split":split.__dict__,"model_state":best[1],"thresholds":thresholds,"stage_detector":"stage_temporal_1ce.joblib"}
    torch.save(ck,os.path.join(a.out,"red_sds_1ce.pt"))
    json.dump({k:v for k,v in ck.items() if k!="model_state"},open(os.path.join(a.out,"red_sds_1ce.json"),"w"),indent=2)
    result={"dataset":{"raw_rows":len(raw),"columns":len(raw.columns),"usable_canonical_rows":len(usable),"transition_T_rows":int(raw.stage.astype(str).eq("T").sum()),"runs":raw.run_id.nunique(),"episodes":sorted(raw.episode.unique().tolist()),"features":FEATURES,"split":split.__dict__},
            "models":{"Logistic Regression":cls_metrics(yat,probs["Logistic Regression"]>=.5,probs["Logistic Regression"]),"Random Forest":cls_metrics(yat,probs["Random Forest"]>=.5,probs["Random Forest"]),"Gradient Boosting":cls_metrics(yat,probs["Gradient Boosting"]>=.5,probs["Gradient Boosting"]),"XGBoost":None if xgb is None else cls_metrics(yat,probs["XGBoost"]>=.5,probs["XGBoost"]),"MLP":cls_metrics(yat,probs["MLP"]>=.5,probs["MLP"]),"RED-SDS":test_red},
            "stage_detection":test_stage_m,"stage_detector":{"type":"causal_temporal_random_forest","source_features":FEATURES,"derived_statistics": ["current","mean","std","delta","slope"],"artifact":"stage_temporal_1ce.joblib"},"duration":{"loss":"Weibull observed-event + right-censored negative log-likelihood","test_mae":duration_mae},"thresholds":thresholds,"training_history":hist,
            "idti":{"undefined_raw":int((raw.IDTI_defined==0).sum()),"missing_numeric":int(raw.IDTI.isna().sum()),"imputation":"training-only median; validation/test transformed with training median"},
            "mbd":{"definition":"causal expanding z-score magnitude over prior observations within run/node/episode","test_mean":float(np.mean([mbd_by_idx.get(i,0) for i in ds["test"].samples for _ in []])) if False else float(np.mean([mbd_by_idx.get(int(ds["test"].samples[k][1]),0.0) for k in range(len(ds["test"]))]))},
            "low_rate_verification":{"status":"limited","evidence":"No independent packet-level malicious-drop measurement is used as a model input; low-rate evidence is therefore reported as unavailable/limited rather than fabricated."},
            "legacy_features_active":False}
    json.dump(result,open(os.path.join(a.out,"metrics.json"),"w"),indent=2)
    open(os.path.join(a.out,"training_history.json"),"w").write(json.dumps(hist,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
