"""Kaggle CPU pilot only. No submission or row-level export."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

def pilot(df):
    y = df.attrition.map({'Yes':1,'No':0}).to_numpy()
    assert np.isfinite(y).all()
    x = df.drop(columns=['id','attrition'])
    profile = pd.util.hash_pandas_object(x,index=False).to_numpy()
    folds = np.zeros(len(x),int)
    pred = np.zeros((len(x),5))
    overlap = []
    for f,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y)):
        folds[va] = f
        overlap.append(float(np.isin(profile[va],profile[tr]).mean()))
        a,b = x.iloc[tr].copy(),x.iloc[va].copy()
        for col in x.select_dtypes(include='number'):
            edges = np.unique(np.quantile(a[col],[.2,.4,.6,.8]))
            for frame in (a,b):
                frame[col] = np.searchsorted(edges,frame[col].to_numpy())
        a,b = a.astype(str),b.astype(str)
        pairs = [(i,j) for i in range(x.shape[1]) for j in range(i)]
        rng = np.random.default_rng(42+f)
        rng.shuffle(pairs)
        for m,k in enumerate([0,4,12,4,12]):
            u,v = a.copy(),b.copy()
            for i,j in pairs[:k]:
                for frame in (u,v):
                    z = frame.iloc[:,i].str.cat(frame.iloc[:,j],sep='|').to_numpy()
                    frame[f'pair_{i}_{j}'] = rng.permutation(z) if m>=3 else z
            enc=OneHotEncoder(handle_unknown='ignore',min_frequency=10,max_categories=128,dtype=np.float32)
            model=SGDClassifier(loss='log_loss',alpha=.0001,max_iter=20,tol=None,random_state=42)
            model.fit(enc.fit_transform(u),y[tr])
            pred[va,m]=model.predict_proba(enc.transform(v))[:,1]
    def scores(mask):
        return [float(roc_auc_score(y[mask],p[mask])) for p in pred.T]
    return dict(status='EXPLORATORY_ONLY',sklearn=sklearn.__version__,n=len(y),
        columns=['additive','four_pairs','twelve_pairs','shuffled_four','shuffled_twelve'],
        exact_hash_overlap_by_fold=overlap,pooled=scores(folds>=0),
        per_fold=[scores(folds==f) for f in range(5)],
        leave_one_fold_out=[scores(folds!=f) for f in range(5)])

if __name__=='__main__':
    files=list(Path('/kaggle/input').rglob('playground-series-s6e12/train.csv'))
    if len(files)!=1:
        raise SystemExit('Attach the competition dataset once')
    data=pd.read_csv(files[0])
    assert len(data)==699689 and data.shape[1]==29
    # Reproducible small pilot. Not the official full-fold evaluation.
    result=pilot(data.sample(30000,random_state=42).sort_index())
    Path('/kaggle/working/pilot.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
