import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent
SEED=42
NUM='loan_amnt int_rate installment annual_inc dti fico_range_low delinq_2yrs inq_last_6mths open_acc pub_rec revol_bal revol_util total_acc mort_acc pub_rec_bankruptcies acc_open_past_24mths bc_util percent_bc_gt_75 mo_sin_rcnt_tl'.split()
CAT='term sub_grade emp_length home_ownership verification_status purpose initial_list_status application_type'.split()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT/'data/200000.csv'); ap.add_argument('--quick',action='store_true'); a=ap.parse_args()
    out=ROOT/('results_quick' if a.quick else 'results'); out.mkdir(exist_ok=True)
    raw=pd.read_csv(a.data,usecols=NUM+CAT+['loan_status','grade','id']); raw.loan_status.value_counts().to_csv(out/'status_counts.csv')
    eligible=raw[raw.loan_status.isin(['Fully Paid','Charged Off'])].drop_duplicates('id')
    d=eligible.sample(n=min(len(eligible),5000 if a.quick else 50000),random_state=SEED); y=d.loan_status.eq('Charged Off').astype(int); x=d[NUM+CAT].copy()
    x['loan_income_ratio']=x.loan_amnt/x.annual_inc.replace(0,np.nan); x['log_income']=np.log1p(x.annual_inc.clip(lower=0)); x['log_revol_bal']=np.log1p(x.revol_bal.clip(lower=0)); x=x.drop(columns=['annual_inc','revol_bal']); numeric=[c for c in x if c not in CAT]; x[numeric]=x[numeric].replace([np.inf,-np.inf],np.nan)
    train,test,yt,ytest=train_test_split(x,y,test_size=.2,stratify=y,random_state=SEED); train,val,yt,yval=train_test_split(train,yt,test_size=.2,stratify=yt,random_state=SEED)
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),numeric),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)])
    models={'Logistic regression':(LogisticRegression(max_iter=500,random_state=SEED),{'model__C':[.1,1]}),'Random forest':(RandomForestClassifier(n_estimators=60,random_state=SEED,n_jobs=1),{'model__max_depth':[8,14],'model__min_samples_leaf':[10]}),'Gradient boosting':(HistGradientBoostingClassifier(random_state=SEED,max_iter=100,early_stopping=False),{'model__max_leaf_nodes':[15,31]})}
    rows=[]; fitted={}; cv=StratifiedKFold(3,shuffle=True,random_state=SEED); fig,ax=plt.subplots(); fig2,ax2=plt.subplots()
    for name,(model,grid) in models.items():
        search=GridSearchCV(Pipeline([('prep',prep),('model',model)]),grid,cv=cv,scoring='roc_auc',n_jobs=1); search.fit(train,yt); fitted[name]=search.best_estimator_
        pv=search.predict_proba(val)[:,1]; threshold=max(np.arange(.1,.51,.01),key=lambda t:f1_score(yval,pv>=t)); p=search.predict_proba(test)[:,1]
        for rule,t in [('0.50',.5),('Validation F1',threshold)]:
            pred=p>=t; tn,fp,fn,tp=confusion_matrix(ytest,pred).ravel(); rows.append(dict(model=name,rule=rule,threshold=t,cv_auc=search.best_score_,auroc=roc_auc_score(ytest,p),accuracy=accuracy_score(ytest,pred),precision=precision_score(ytest,pred,zero_division=0),recall=recall_score(ytest,pred),f1=f1_score(ytest,pred),tn=tn,fp=fp,fn=fn,tp=tp,parameters=str(search.best_params_)))
        RocCurveDisplay.from_predictions(ytest,p,name=name,ax=ax); PrecisionRecallDisplay.from_predictions(ytest,p,name=name,ax=ax2); print(rows[-1],flush=True)
    ax.plot([0,1],[0,1],'--',color='gray'); ax.set_title('Held-out ROC curves'); fig.tight_layout(); fig.savefig(out/'roc.png',dpi=150); plt.close(fig)
    ax2.axhline(ytest.mean(),linestyle='--',color='gray'); ax2.set_title('Held-out precision–recall'); fig2.tight_layout(); fig2.savefig(out/'pr.png',dpi=150); plt.close(fig2)
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics.csv',index=False,float_format='%.8f'); best=max(fitted,key=lambda n:metrics.loc[metrics.model.eq(n),'cv_auc'].iloc[0]); imp=permutation_importance(fitted[best],test,ytest,scoring='roc_auc',n_repeats=2,random_state=SEED,n_jobs=1); importance=pd.Series(imp.importances_mean,index=test.columns).sort_values(ascending=False); importance.to_csv(out/'importance.csv',header=['mean_auc_drop'])
    def plot(s,file,title,ylabel):
        ax=s.plot.bar(figsize=(8,4)); ax.set(title=title,ylabel=ylabel); plt.xticks(rotation=35,ha='right'); plt.tight_layout(); plt.savefig(out/file,dpi=150); plt.close()
    plot(importance.head(10),'importance.png','Permutation importance: '+best,'AUROC decrease'); plot(y.groupby(d.grade).mean(),'grade.png','Default rate by grade','Default fraction'); plot(y.value_counts().rename(index={0:'Fully paid',1:'Charged off'}),'distribution.png','Sample class distribution','Loans'); plot(train.isna().mean().sort_values(ascending=False).head(10),'missing.png','Training feature missingness','Missing fraction')
    pd.DataFrame({'target':y,'income':d.annual_inc,'dti':d.dti}).groupby('target').median().to_csv(out/'borrower_summary.csv')
    r=metrics[(metrics.model==best)&(metrics.rule=='Validation F1')].iloc[0]; fig,ax=plt.subplots(); mat=np.array([[r.tn,r.fp],[r.fn,r.tp]]); ax.imshow(mat,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Paid','Default'],yticklabels=['Paid','Default'],xlabel='Predicted',ylabel='Actual',title=best+' confusion matrix')
    for i in range(2):
        for j in range(2): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=150); plt.close(fig)
    with open(a.data,'rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    info=dict(raw_rows=len(raw),eligible_rows=len(eligible),sample_rows=len(d),defaults=int(y.sum()),train_rows=len(train),validation_rows=len(val),test_rows=len(test),test_defaults=int(ytest.sum()),selected_model=best,sha256=digest,seed=SEED,features=list(x.columns)); (out/'summary.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__': main()
