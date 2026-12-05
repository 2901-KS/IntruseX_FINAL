import os,json,joblib,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from data.schema import FEATURES
raw=pd.read_csv('data/raw/dataset_all.csv',low_memory=False)
raw['stage_id']=pd.to_numeric(raw.stage.astype(str).str.extract(r'([0-4])$')[0],errors='coerce')
df=raw[raw.stage_id.notna()].copy(); train=df[df.run_id.isin([1,2,3,4,5,6])]; test=df[df.run_id.isin([8,9])]
imp=SimpleImputer(strategy='median'); sc=StandardScaler(); Xtr=sc.fit_transform(imp.fit_transform(train[FEATURES])); Xt=sc.transform(imp.transform(test[FEATURES])); ytr=train.attack_label.to_numpy(int); yt=test.attack_label.to_numpy(int)
full=LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42).fit(Xtr,ytr); full_f1=f1_score(yt,full.predict(Xt),zero_division=0)
abl=[]
for i,f in enumerate(FEATURES):
 cols=[j for j in range(10) if j!=i]
 m=LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42).fit(Xtr[:,cols],ytr)
 score=f1_score(yt,m.predict(Xt[:,cols]),zero_division=0)
 abl.append({'removed_feature':f,'test_f1_without_feature':float(score),'delta_vs_all_features':float(full_f1-score)})
# permutation importance on the selected RF model on held-out runs
prep=joblib.load('artifacts/1ce/preprocessing.joblib'); model=joblib.load('artifacts/1ce/attack_detector.joblib')
Xtr2=prep['scaler'].transform(prep['imputer'].transform(train[FEATURES])); Xt2=prep['scaler'].transform(prep['imputer'].transform(test[FEATURES]))
perm=permutation_importance(model,Xt2,yt,n_repeats=3,random_state=42,scoring='f1',n_jobs=-1)
pi=sorted([{'feature':f,'mean_f1_decrease':float(v),'std':float(s)} for f,v,s in zip(FEATURES,perm.importances_mean,perm.importances_std)],key=lambda x:x['mean_f1_decrease'],reverse=True)
json.dump({'logistic_regression_full_signature_test_f1':float(full_f1),'leave_one_feature_out':abl,'selected_model_permutation_importance':pi},open('artifacts/1ce/ablation_and_importance.json','w'),indent=2)
