"""Common CPU runner. Final test use is an explicit action.

Examples: python run.py --project 1 --split development
          python run.py --project 1 --split test --include-student
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,json,platform,time
from pathlib import Path
from common import ROOT,FOLDERS,SEEDS,write_csv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=int,choices=range(1,6),required=True)
    p.add_argument('--split',choices=('development','test'),default='development')
    p.add_argument('--include-student',action='store_true')
    p.add_argument('--seed',type=int,choices=SEEDS,help='One seed for debugging; omit for the required three.')
    p.add_argument('--include-leverage',action='store_true',help='P5 exact weighted ridge-leverage reference (uses full kernel).')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    args.seeds=[args.seed] if args.seed else list(SEEDS)
    args.output=args.output or ROOT/'results'/f'project{args.project}_{args.split}'
    args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    module=__import__(f'p{args.project}')
    rows=module.run(args)
    write_csv(args.output/'metrics.csv',rows)
    import numpy,scipy,sklearn
    meta={'release':'2.0','project':args.project,'split':args.split,'seeds':args.seeds,'student':args.include_student,
          'seconds':time.perf_counter()-started,'python':platform.python_version(),'numpy':numpy.__version__,
          'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'rows':len(rows)}
    (args.output/'run.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)
    print('Results:',args.output,flush=True)

if __name__=='__main__':main()
