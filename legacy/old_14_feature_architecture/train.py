import argparse, json, os, random, shutil
import numpy as np
import pandas as pd
import torch
import joblib
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef,
    precision_recall_fscore_support, confusion_matrix, mean_absolute_error,
    mean_squared_error,
)
from data.dataset import make_datasets
from data.schema import FEATURES, STAGES, STAGE_LABELS
from models.red_sds import REDSDS
from baselines.semimarkov import FeatureWeightedSemiMarkov
from models.baselines import RF


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def duration_nll(shape, scale, y):
    y = torch.clamp(y, min=1e-3)
    z = (y / scale).clamp_min(1e-6)
    return -(torch.log(shape) - torch.log(scale) + (shape - 1) * torch.log(z) - z.pow(shape)).mean()


def run_epoch(model, loader, opt, device, train=True, weights=None):
    model.train(train); total = 0.0; n = 0
    for b in loader:
        x = b['x'].to(device); y = b['stage'].to(device)
        nxt = b['next_stage'].to(device); dur = b['sojourn'].to(device)
        out = model(x)
        sp = out['stage_probabilities'][:, -1]
        nl = out['next_stage_logits'][:, -1]
        dp = out['duration_params'][:, -1]
        loss_stage = torch.nn.functional.nll_loss(torch.log(sp.clamp_min(1e-8)), y, weight=weights)
        mask = nxt >= 0
        loss_next = torch.tensor(0.0, device=device)
        if mask.any():
            loss_next = torch.nn.functional.cross_entropy(nl[mask], nxt[mask])
        p = dp[torch.arange(len(y), device=device), y]
        md = mask & (dur > 0)
        loss_dur = duration_nll(p[:, 0][md], p[:, 1][md], dur[md]) if md.any() else torch.tensor(0.0, device=device)
        loss = loss_stage + 0.70 * loss_next + 0.35 * loss_dur
        if train:
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        total += float(loss.detach()) * len(y); n += len(y)
    return total / max(n, 1)


def _metrics(y, p):
    prec, rec, f1, support = precision_recall_fscore_support(y, p, labels=STAGES, zero_division=0)
    return {
        'accuracy': float(accuracy_score(y, p)),
        'macro_f1': float(f1_score(y, p, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y, p, average='weighted', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y, p)),
        'mcc': float(matthews_corrcoef(y, p)),
        'per_class': {
            str(s): {'precision': float(prec[i]), 'recall': float(rec[i]), 'f1': float(f1[i]), 'support': int(support[i])}
            for i, s in enumerate(STAGES)
        },
        'confusion_matrix': confusion_matrix(y, p, labels=STAGES).tolist(),
        'n_windows': int(len(y)),
    }


def predict_all(model, loader, device):
    model.eval(); ys=[]; ps=[]; nys=[]; nps=[]; ydur=[]; pdur=[]
    with torch.no_grad():
        for b in loader:
            x = b['x'].to(device)
            out, sp, np_, mean_dur = model.infer(x)
            p = sp.argmax(-1).cpu().numpy()
            ys.extend(b['stage'].numpy().tolist()); ps.extend(p.tolist())
            nxt = b['next_stage'].numpy(); m = nxt >= 0
            nys.extend(nxt[m].tolist()); nps.extend(np_.argmax(-1).cpu().numpy()[m].tolist())
            d = b['sojourn'].numpy(); pm = m & (d > 0)
            ydur.extend(d[pm].tolist()); pdur.extend(mean_dur.cpu().numpy()[pm].tolist())
    return np.asarray(ys), np.asarray(ps), np.asarray(nys), np.asarray(nps), np.asarray(ydur), np.asarray(pdur)


def evaluate(model, loader, device):
    y,p,ny,np_,yd,pd = predict_all(model, loader, device)
    out = _metrics(y,p)
    out['next_stage'] = _metrics(ny,np_) if len(ny) else {'accuracy':0.0,'macro_f1':0.0,'weighted_f1':0.0,'per_class':{},'confusion_matrix':[],'n_windows':0}
    out['duration'] = {
        'mae_seconds': float(mean_absolute_error(yd,pd)) if len(yd) else 0.0,
        'rmse_seconds': float(np.sqrt(mean_squared_error(yd,pd))) if len(yd) else 0.0,
        'n_events': int(len(yd)),
    }
    return out


def split_summary(df, split):
    return {
        'train_runs': split.train_ids, 'validation_runs': split.val_ids, 'test_runs': split.test_ids,
        'train_rows': int(df.run_id.isin(split.train_ids).sum()),
        'validation_rows': int(df.run_id.isin(split.val_ids).sum()),
        'test_rows': int(df.run_id.isin(split.test_ids).sum()),
        'train_class_distribution': {str(k): int(v) for k,v in df[df.run_id.isin(split.train_ids)].stage.value_counts().sort_index().items()},
        'validation_class_distribution': {str(k): int(v) for k,v in df[df.run_id.isin(split.val_ids)].stage.value_counts().sort_index().items()},
        'test_class_distribution': {str(k): int(v) for k,v in df[df.run_id.isin(split.test_ids)].stage.value_counts().sort_index().items()},
    }


def final_rows(ds):
    X=[]; y=[]; nxt=[]; dur=[]
    for i in range(len(ds)):
        b=ds[i]; X.append(b['x'][-1].numpy()); y.append(int(b['stage'])); nxt.append(int(b['next_stage'])); dur.append(float(b['sojourn']))
    return np.asarray(X), np.asarray(y), np.asarray(nxt), np.asarray(dur)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--history', type=int, default=32); ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--hidden', type=int, default=64); ap.add_argument('--batch-size', type=int, default=512); ap.add_argument('--skip-baselines', action='store_true'); ap.add_argument('--resume', default=None); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='artifacts'); a=ap.parse_args()
    seed_all(a.seed); os.makedirs(a.out, exist_ok=True)
    df=pd.read_csv(a.data); raw_rows=len(df); raw_run_count=int(df.run_id.nunique())
    ds, scaler, split = make_datasets(df, a.history, a.stride, a.seed)
    # validate_ryu_schema has canonicalized the copied df and removed T rows.
    train_df=df[df.run_id.isin(split.train_ids)].copy(); val_df=df[df.run_id.isin(split.val_ids)].copy(); test_df=df[df.run_id.isin(split.test_ids)].copy()
    summary=split_summary(df,split)
    print('TRAIN RUNS:', summary['train_runs']); print('VALIDATION RUNS:', summary['validation_runs']); print('TEST RUNS:', summary['test_runs'])
    print('ROW COUNTS:', summary['train_rows'], summary['validation_rows'], summary['test_rows'])
    print('TRAIN CLASS COUNTS:', summary['train_class_distribution']); print('VALIDATION CLASS COUNTS:', summary['validation_class_distribution']); print('TEST CLASS COUNTS:', summary['test_class_distribution'])

    loaders={k:DataLoader(v,batch_size=a.batch_size,shuffle=(k=='train'),num_workers=0) for k,v in ds.items()}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('DEVICE:',device)
    model=REDSDS(len(FEATURES),a.hidden,5).to(device)
    y=np.array([int(ds['train'][i]['stage']) for i in range(len(ds['train']))]); counts=np.bincount(y,minlength=5)
    weights=torch.tensor(np.clip(len(y)/(5*np.maximum(counts,1)),.5,10),dtype=torch.float32,device=device)
    print('TRAIN WINDOW CLASS COUNTS:', counts.tolist()); print('CLASS WEIGHTS:', weights.detach().cpu().tolist())
    opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
    best=(-1,None); history=[]; start_epoch=1
    if a.resume:
        state=torch.load(a.resume,map_location='cpu',weights_only=False); model.load_state_dict(state['model_state']); opt.load_state_dict(state['optimizer_state']); best=(state['best_val_macro_f1'],state['best_model_state']); history=state.get('history',[]); start_epoch=int(state['epoch'])+1
        print('RESUMING FROM EPOCH', start_epoch)
    for ep in range(start_epoch,a.epochs+1):
        tr=run_epoch(model,loaders['train'],opt,device,True,weights)
        val=evaluate(model,loaders['val'],device)
        rec={'epoch':ep,'train_loss':tr,'val_macro_f1':val['macro_f1'],'val_accuracy':val['accuracy'],'val_next_stage_accuracy':val['next_stage']['accuracy'],'val_duration_mae_seconds':val['duration']['mae_seconds']}
        history.append(rec); print(rec)
        if val['macro_f1']>best[0]: best=(val['macro_f1'],{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        torch.save({'epoch':ep,'model_state':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'optimizer_state':opt.state_dict(),'best_val_macro_f1':best[0],'best_model_state':best[1],'history':history},os.path.join(a.out,'red_sds_training_state.pt'))
    model.load_state_dict(best[1]); test=evaluate(model,loaders['test'],device)

    # Save the newly trained candidate before any optional baseline benchmarking.
    scaler_state=scaler.state_dict()
    ckpt={
        'model':'RED-SDS','model_version':'red-sds-4run-v1','hidden':a.hidden,'input_dim':len(FEATURES),'history':a.history,
        'columns':FEATURES,'stage_names':STAGE_LABELS,'stage_ids':STAGES,'split':split.__dict__,'seed':a.seed,
        'dataset_version':'lrbh_features_4run','preprocessing_version':'train-only-standard-scaler-v1',
        'preprocessing':scaler_state,'duration_unit':'seconds','model_state':best[1]
    }
    new_path=os.path.join(a.out,'red_sds_4run.pt'); torch.save(ckpt,new_path)
    joblib.dump(scaler,os.path.join(a.out,'scaler_4run.joblib'))

    # Same final test split baselines: RF current-stage and feature-weighted Semi-Markov next/duration.
    Xtr,ytr,ntr,dtr=final_rows(ds['train']); Xte,yte,nte,dte=final_rows(ds['test'])
    if a.skip_baselines:
        rf_metrics={'status':'skipped'}; sm_next_metrics={'status':'skipped'}; sm_dur_metrics={'status':'skipped'}
    else:
        rf=RF(5).fit(Xtr,ytr); rfp=rf.predict(Xte); rf_metrics=_metrics(yte,rfp)
        sm=FeatureWeightedSemiMarkov(5).fit(Xtr,ytr,ntr,dtr,FEATURES)
        sm_next=sm.predict_next_proba(Xte,yte).argmax(1); m=nte>=0
        sm_next_metrics=_metrics(nte[m],sm_next[m]) if m.any() else {}
        sm_dur=np.array([sm.duration.get(int(s),{}).get('mean',0.) for s in yte]); dm=m&(dte>0)
        sm_dur_metrics={'mae_seconds':float(mean_absolute_error(dte[dm],sm_dur[dm])),'rmse_seconds':float(np.sqrt(mean_squared_error(dte[dm],sm_dur[dm]))),'n_events':int(dm.sum())}
    results={
        'dataset':{'path':os.path.abspath(a.data),'raw_rows':int(raw_rows),'usable_rows_after_T_filter':int(len(df)),'runs':raw_run_count,'nodes':sorted(df.node_id.dropna().astype(str).unique().tolist()),'features':FEATURES,'stage_classes':STAGE_LABELS,**summary},
        'training':{'epochs':a.epochs,'history':a.history,'stride':a.stride,'hidden':a.hidden,'seed':a.seed,'best_validation_macro_f1':best[0],'class_weights':weights.detach().cpu().tolist()},
        'current_stage':test,
        'next_stage':test['next_stage'],
        'duration':test['duration'],
        'baselines':{
            'Random Forest':{'current_stage':rf_metrics,'next_stage':'not_applicable','duration':'not_applicable'},
            'FeatureWeighted Semi-Markov':{'current_stage':'not_applicable','next_stage':sm_next_metrics,'duration':sm_dur_metrics},
        },
        'artifact':{'candidate':new_path,'scaler':'artifacts/scaler_4run.joblib','ready_to_promote':True}
    }
    with open(os.path.join(a.out,'red_sds_4run_results.json'),'w') as f: json.dump(results,f,indent=2)
    with open(os.path.join(a.out,'red_sds_4run_results.txt'),'w') as f:
        f.write('IntruSex-BH RED-SDS 4-run final evaluation\n\n')
        f.write(f"TRAIN RUNS: {summary['train_runs']}\nVALIDATION RUNS: {summary['validation_runs']}\nTEST RUNS: {summary['test_runs']}\n")
        f.write(f"ROWS: train={summary['train_rows']}, val={summary['validation_rows']}, test={summary['test_rows']}\n\n")
        f.write('CURRENT STAGE\n'+json.dumps(test,indent=2)+'\n\n')
        f.write('BASELINES\n'+json.dumps(results['baselines'],indent=2)+'\n')
    with open(os.path.join(a.out,'red_sds_4run.json'),'w') as f: json.dump({'metadata':{k:v for k,v in ckpt.items() if k!='model_state'},'results':results,'history':history},f,indent=2)
    print('\nFINAL TEST RESULTS:\n',json.dumps(results,indent=2))

if __name__=='__main__': main()
