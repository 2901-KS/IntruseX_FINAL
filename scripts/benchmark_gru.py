from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse, json, numpy as np, torch
from torch.utils.data import DataLoader
from data.dataset import make_datasets
from data.schema import FEATURES, STAGES
from models.baselines import GRUDetector
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix, precision_recall_fscore_support

def metrics(y,p):
    pr,re,f1,s=precision_recall_fscore_support(y,p,labels=STAGES,zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'weighted_f1':float(f1_score(y,p,average='weighted',zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'mcc':float(matthews_corrcoef(y,p)),'per_class':{str(c):{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(f1[i]),'support':int(s[i])} for i,c in enumerate(STAGES)},'confusion_matrix':confusion_matrix(y,p,labels=STAGES).tolist()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--epochs',type=int,default=8); ap.add_argument('--history',type=int,default=32); ap.add_argument('--stride',type=int,default=8); ap.add_argument('--hidden',type=int,default=64); a=ap.parse_args()
    df=__import__('pandas').read_csv(a.data); ds,sc,sp=make_datasets(df,a.history,a.stride,42)
    tr=DataLoader(ds['train'],batch_size=512,shuffle=True); te=DataLoader(ds['test'],batch_size=512)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m=GRUDetector(len(FEATURES),a.hidden,5).to(dev)
    y=np.array([int(ds['train'][i]['stage']) for i in range(len(ds['train']))]); counts=np.bincount(y,minlength=5); w=torch.tensor(np.clip(len(y)/(5*np.maximum(counts,1)),.5,10),dtype=torch.float32,device=dev)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-4)
    for ep in range(a.epochs):
        m.train()
        for b in tr:
            x=b['x'].to(dev); yy=b['stage'].to(dev); loss=torch.nn.functional.cross_entropy(m(x),yy,weight=w); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2); opt.step()
    m.eval(); ys=[];ps=[]
    with torch.no_grad():
        for b in te: ys.extend(b['stage'].numpy()); ps.extend(m(b['x'].to(dev)).argmax(-1).cpu().numpy())
    print(json.dumps({'current_stage':metrics(np.asarray(ys),np.asarray(ps)),'split':sp.__dict__},indent=2))
if __name__=='__main__': main()
