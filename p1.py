import time
import numpy as np
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from common import *

def run(args):
    rows=[];sensitivity=[]
    student=student_module(1) if args.include_student else None
    split='validation' if args.split=='development' else 'test'
    for seed in args.seeds:
        for scenario in ('asymmetric','boundary'):
            d=load(1,f'{scenario}_{seed}.npz');oracle=load(1,f'{scenario}_{seed}_oracle.npz')['y_clean']
            X=d['X_train'];y=d['y_observed'];Xe=d['X_'+split];ye=d['y_'+split]
            start=time.perf_counter()
            prob=cross_val_predict(classifier(),X.T,y,cv=StratifiedKFold(5,shuffle=True,random_state=seed),method='predict_proba')[:,1]
            oof_seconds=time.perf_counter()-start
            orders={'random':np.random.default_rng(seed).permutation(len(y)),
                    'uncertainty':np.argsort(np.abs(prob-.5),kind='stable'),
                    'error_score':np.argsort(-np.where(y==1,1-prob,prob),kind='stable')}
            timing={'random':0.,'uncertainty':oof_seconds,'error_score':oof_seconds}
            if student:
                start=time.perf_counter()
                orders['student']=validate_order(student.rank(X.copy(),y.copy(),d['X_validation'].copy(),d['y_validation'].copy(),prob.copy(),seed),len(y))
                timing['student']=oof_seconds+time.perf_counter()-start
            # Oracle is used by this evaluator only after a charged selection.
            # The static interface deliberately exposes no unrevealed true label.
            for method,order in orders.items():
                for budget in (0,25,50,100):
                    chosen=order[:budget]
                    variants=[(method,chosen)]
                    if method in ('error_score','student'):
                        variants.append((method+'_quota_control',class_matched(y,chosen,seed+5000+budget)))
                    for label,ids in variants:
                        corrected=y.copy();corrected[ids]=oracle[ids]
                        start=time.perf_counter();model=classifier().fit(X.T,corrected);pred=model.predict(Xe.T)
                        rows.append({'seed':seed,'scenario':scenario,'method':label,'budget':budget,
                            'wrong_labels_found':int(np.sum(y[ids]!=oracle[ids])),
                            'observed_class1_audits':int(np.sum(y[ids]==1)),
                            'selection_seconds':timing[method],'fit_seconds':time.perf_counter()-start,
                            **metrics(ye,pred,[0,1])})
                        np.save(args.output/f'{scenario}_{seed}_{label}_{budget}_selected.npy',ids)
            # This all-clean reference is evaluation-only, not a guaranteed ceiling.
            clean_model=classifier().fit(X.T,oracle)
            sensitivity.append({'seed':seed,'scenario':scenario,'actual_noise_rate':float(np.mean(y!=oracle)),
                'class0_noise_rate':float(np.mean(y[oracle==0]!=oracle[oracle==0])),
                'class1_noise_rate':float(np.mean(y[oracle==1]!=oracle[oracle==1])),
                'all_clean_balanced_accuracy':metrics(ye,clean_model.predict(Xe.T),[0,1])['balanced_accuracy']})
            print('P1',scenario,seed,'done',flush=True)
    write_csv(args.output/'evaluation_only_sensitivity.csv',sensitivity)
    return rows
