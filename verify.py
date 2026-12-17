"""Check data integrity and scientific implementation invariants on CPU."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,json
import numpy as np
from pathlib import Path
from scipy.linalg import solve
from common import ROOT,SEEDS,load

def main():
    manifest=ROOT/'MANIFEST.json'
    if manifest.exists():
        for filename,digest in json.loads(manifest.read_text()).items():
            assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==digest,filename
    for seed in SEEDS:
        a=load(1,f'asymmetric_{seed}.npz');b=load(1,f'boundary_{seed}.npz')
        assert a['X_train'].shape==(8,2000)
        for key in ('X_train','X_validation','X_test','y_validation','y_test'):assert np.array_equal(a[key],b[key])
        for scenario in ('asymmetric','boundary'):
            oracle=load(1,f'{scenario}_{seed}_oracle.npz');assert len(oracle['y_clean'])==2000
        d=load(4,f'gaussian_{seed}.npz')
        assert np.bincount(d['y_calibration']).tolist()==[1500,1500]
        assert not np.array_equal(d['X_development'],d['X_calibration'])
    d=load(3,'har_features.npz');groups=json.loads((ROOT/'project3_sensor_acquisition/data/subjects.json').read_text())
    assert [len(groups[k]) for k in ('classifier','policy_fit','validation','test')]==[9,8,4,9]
    assert len(set(sum(groups.values(),[])))==30
    assert set(d['subject'][d['official']=='test'])==set(groups['test'])
    assert d['X_acc'].shape==d['X_gyro'].shape==(36,10299)
    streams=json.loads((ROOT/'project2_sensor_drift/data/audit_streams.json').read_text())
    total=0
    for batch in range(1,11):
        d=load(2,f'batch{batch}.npz');total+=len(d['y']);assert d['X'].shape==(128,len(d['y']))
        assert np.isfinite(d['X']).all()
        if 3<=batch<=9:
            for seed in SEEDS:
                ids=streams[str(seed)][str(batch)];assert len(ids)==len(set(ids))==30;assert max(ids)<len(d['y'])
    assert total==13910
    from p2 import controls
    d=load(2,'batch2.npz')
    for name,X,y,original in controls(d['X'],d['y'],841):
        if name=='sensor_permutation':
            assert np.array_equal(np.sort(X[:8],axis=1),np.sort(d['X'][:8],axis=1))
            assert np.array_equal(X[8:],d['X'][8:])
    # Full-landmark Nyström must reproduce the weighted full kernel fit.
    from p5 import kernel,nystrom,LAMBDA
    rng=np.random.default_rng(841);X=rng.normal(size=(6,35));y=rng.choice([-1,1],35);w=rng.uniform(.4,3,35)
    K=kernel(X,X);alpha=solve(K+np.diag(LAMBDA/w),y,assume_a='pos');Z,_=nystrom(X,X)
    beta=solve((Z*w)@Z.T+LAMBDA*np.eye(35),(Z*w)@y,assume_a='pos')
    assert np.allclose(K@alpha,beta@Z,rtol=1e-7,atol=1e-9)
    # An exact-probability envelope must collapse to a single feasible optimum.
    from p4 import envelope
    c=np.array([[.8,.6],[.3,.4]]);e=np.array([[.04,.02],[.01,.01]])
    lower,upper,_=envelope(c,c,e,e,.3,.7);assert np.isclose(lower,upper)
    print('PASS: file integrity, shared splits, subject separation, audit streams, sensor controls, weighted kernel consistency and exact-envelope check.')

if __name__=='__main__':main()
