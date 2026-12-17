from pathlib import Path
import csv, importlib.util, json, time
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT=Path(__file__).resolve().parent
SEEDS=(841,842,843)
FOLDERS={1:'project1_label_audit',2:'project2_sensor_drift',3:'project3_sensor_acquisition',4:'project4_selective_classification',5:'project5_kernel_compression'}

def load(project,name):
    with np.load(ROOT/FOLDERS[project]/'data'/name,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def classifier():
    # Input to sklearn is transposed at the boundary; data files remain d by n.
    return make_pipeline(StandardScaler(),LogisticRegression(C=1.0,class_weight='balanced',max_iter=1200,solver='lbfgs'))

def metrics(y,pred,classes=None):
    classes=np.unique(y) if classes is None else np.asarray(classes)
    recalls=[float(np.mean(pred[y==c]==c)) if np.any(y==c) else np.nan for c in classes]
    return {'accuracy':float(np.mean(y==pred)),'balanced_accuracy':float(np.nanmean(recalls)),
            **{f'recall_{c}':r for c,r in zip(classes,recalls)}}

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def student_module(project):
    path=ROOT/FOLDERS[project]/'student.py'
    spec=importlib.util.spec_from_file_location(f'student_{project}',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def validate_order(order,n):
    a=np.asarray(order)
    if a.shape!=(n,) or not np.issubdtype(a.dtype,np.integer) or not np.array_equal(np.sort(a),np.arange(n)):
        raise ValueError('rank() must return a permutation of all training column indices.')
    return a

def weights(w):
    w=np.asarray(w,dtype=float)
    if w.shape!=(16,) or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:
        raise ValueError('weights() must return 16 finite nonnegative values with positive sum.')
    return w/w.sum()

def class_matched(y,chosen,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y==c),int(np.sum(y[chosen]==c)),replace=False) for c in np.unique(y)]).astype(int)
