"""Rebuild fixed benchmarks. Included prepared files mean this is optional.

Run from this directory. Public downloads are fetched only if absent in --raw-dir.
Every X array has observations in columns. This is replacement release 2.0.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
from urllib.request import urlopen
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (841, 842, 843)
URLS = {
    'gas.zip': 'https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset+at+different+concentrations.zip',
    'har.zip': 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip',
}

def save(folder, name, **arrays):
    p = ROOT / folder / 'data'; p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / name, **arrays)

def p1():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        y = (rng.random(4200) < .15).astype(int)
        X = rng.normal(size=(8, 4200))
        X[0] += (2*y-1)*1.0
        X[1] += (2*y-1)*.5
        # Log likelihood ratio for equal class priors. Boundary noise is
        # concentrated near this zero, the balanced-loss decision boundary.
        margin = 2*X[0] + X[1]
        for kind in ('asymmetric', 'boundary'):
            # The second mechanism is also localized along a nuisance feature.
            # This makes it capable of distorting the fitted boundary's direction.
            prob = np.where(y[:2000] == 1, .35, .04) if kind == 'asymmetric' else .02 + .65*np.exp(-.5*(margin[:2000]/1.5)**2)/(1+np.exp(-2*X[2,:2000]))
            flip = np.random.default_rng(seed + (100 if kind=='asymmetric' else 200)).random(2000) < prob
            noisy = np.logical_xor(y[:2000], flip).astype(int)
            stem = f'{kind}_{seed}'
            save('project1_label_audit', stem+'.npz', X_train=X[:,:2000], y_observed=noisy,
                 X_validation=X[:,2000:2200], y_validation=y[2000:2200],
                 X_test=X[:,2200:], y_test=y[2200:], seed=seed, scenario=kind)
            save('project1_label_audit', stem+'_oracle.npz', y_clean=y[:2000], corruption_probability=prob)

def p4():
    mu = np.array([1.0, .2, 0., 0.])
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        fields = {'mu':mu, 'seed':seed}
        for split, n in [('train',1000),('development',1500),('development_check',5000),('calibration',1500),('test',10000)]:
            y = np.repeat([0,1], n)
            X = rng.normal(size=(4,2*n)) + mu[:,None]*(2*y-1)
            order = rng.permutation(2*n)
            fields['X_'+split] = X[:,order]; fields['y_'+split] = y[order]
        save('project4_selective_classification', f'gaussian_{seed}.npz', **fields)

def p5():
    for seed in SEEDS:
        for kind in ('easy_rare','hard_rare'):
            rng = np.random.default_rng(seed)
            y = (rng.random(3000)<.08).astype(int)
            X = rng.normal(scale=.35,size=(6,3000))
            signs = rng.choice([-1,1],3000)
            X[0] = 1.2*signs + rng.normal(scale=.8,size=3000)
            X[1] = rng.normal(scale=.85,size=3000)
            rare = y==1
            X[0,rare] = rng.normal(0,.45,rare.sum())
            X[1,rare] = rng.normal(3.0 if kind=='easy_rare' else .3, .35,rare.sum())
            save('project5_kernel_compression', f'{kind}_{seed}.npz',
                X_train=X[:,:1500],y_train=y[:1500],X_validation=X[:,1500:2000],y_validation=y[1500:2000],
                X_test=X[:,2000:],y_test=y[2000:],seed=seed,scenario=kind)

def gas(path):
    with zipfile.ZipFile(path) as z:
        for batch in range(1,11):
            lines=z.read(f'batch{batch}.dat').decode().splitlines()
            X=np.zeros((128,len(lines))); y=np.zeros(len(lines),int); conc=np.zeros(len(lines))
            for j,line in enumerate(lines):
                parts=line.split(); label,c=parts[0].split(';');y[j]=int(label)-1;conc[j]=float(c)
                for item in parts[1:]:
                    k,v=item.split(':');X[int(k)-1,j]=float(v)
            save('project2_sensor_drift',f'batch{batch}.npz',X=X,y=y,concentration=conc)
    audit={str(seed):{} for seed in SEEDS}
    for seed in SEEDS:
        for batch in range(3,10):
            with np.load(ROOT/'project2_sensor_drift'/'data'/f'batch{batch}.npz') as d:
                audit[str(seed)][str(batch)]=np.random.default_rng(seed+100*batch).choice(len(d['y']),30,replace=False).tolist()
    (ROOT/'project2_sensor_drift'/'data'/'audit_streams.json').write_text(json.dumps(audit,indent=2))

def signal_features(a):
    diff=np.diff(a,axis=1)
    centered=a-a.mean(1,keepdims=True)
    lag=(centered[:,:-1]*centered[:,1:]).sum(1)/np.maximum((centered**2).sum(1),1e-12)
    return np.array([a.mean(1),a.std(1),a.min(1),a.max(1),np.median(a,axis=1),
        np.quantile(a,.25,axis=1),np.quantile(a,.75,axis=1),np.sqrt((a*a).mean(1)),
        np.abs(a).mean(1),diff.std(1),np.abs(diff).mean(1),lag])

def har(path):
    with zipfile.ZipFile(path) as outer:
        inner=zipfile.ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip')))
        def read(name):return inner.read('UCI HAR Dataset/'+name)
        allx=[];ally=[];alls=[];official=[]
        for split in ('train','test'):
            x=[]
            for sensor in ('total_acc','body_gyro'):
                for axis in ('x','y','z'):
                    a=np.loadtxt(io.BytesIO(read(f'{split}/Inertial Signals/{sensor}_{axis}_{split}.txt')))
                    x.append(signal_features(a))
            allx.append(np.vstack(x));ally.append(np.loadtxt(io.BytesIO(read(f'{split}/y_{split}.txt')),dtype=int)-1)
            alls.append(np.loadtxt(io.BytesIO(read(f'{split}/subject_{split}.txt')),dtype=int))
            official.extend([split]*len(ally[-1]))
        X=np.column_stack(allx); y=np.concatenate(ally); subject=np.concatenate(alls)
        train_subjects=np.unique(alls[0]); order=np.random.default_rng(841).permutation(train_subjects)
        groups={'classifier':sorted(order[:9].tolist()),'policy_fit':sorted(order[9:17].tolist()),
                'validation':sorted(order[17:].tolist()),'test':sorted(np.unique(alls[1]).tolist())}
        save('project3_sensor_acquisition','har_features.npz',X_acc=X[:36],X_gyro=X[36:],y=y,subject=subject,official=np.array(official))
        (ROOT/'project3_sensor_acquisition'/'data'/'subjects.json').write_text(json.dumps(groups,indent=2))
        (ROOT/'project3_sensor_acquisition'/'data'/'ORIGINAL_README.txt').write_bytes(read('README.txt'))
        print('HAR subjects:',groups,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw-dir',type=Path,default=ROOT/'raw_downloads');p.add_argument('--synthetic-only',action='store_true');args=p.parse_args()
    p1();p4();p5()
    if not args.synthetic_only:
        args.raw_dir.mkdir(parents=True,exist_ok=True)
        hashes={}
        for filename,url in URLS.items():
            path=args.raw_dir/filename
            if not path.exists():
                with urlopen(url,timeout=120) as r:path.write_bytes(r.read())
            hashes[filename]={'url':url,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        gas(args.raw_dir/'gas.zip');har(args.raw_dir/'har.zip')
        (ROOT/'data_provenance.json').write_text(json.dumps({'release':'2.0','seeds':SEEDS,'sources':hashes},indent=2))
    print('Prepared data written. X columns are observations.',flush=True)

if __name__=='__main__': main()
