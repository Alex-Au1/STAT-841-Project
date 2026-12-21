import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json, platform, time

from common import ROOT, write_csv
from project1_label_audit.src.RankFactory import RankFactory
from project1_label_audit.src.DataFactory import DataFactory
from project1_label_audit.src.P1CommandBuilder import P1CommandBuilder

# runSupplied: the supplied runner once per strategy; returns the output folders
def runSupplied(args):
    import p1
    import numpy, scipy, sklearn
    args.split = args.loader.params['split']          # the fields p1.run() reads
    args.seeds = args.loader.seeds()
    given, single, folders = args.output, len(args.rankAlgo) == 1, []
    for sid in args.rankAlgo:
        strategy = RankFactory.setActive(sid, **args.params)
        if given:                                  # -o: that folder for one strategy, a subfolder each for several
            args.output = given if single else given / sid
        else:
            args.output = ROOT / 'results' / f'project1_{args.split}_{sid}'
        args.output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        rows = p1.run(args)
        write_csv(args.output / 'metrics.csv', rows)
        meta = {'release': '2.0', 'project': 1, 'split': args.split, 'seeds': args.seeds, 'student': True,
                'rank_strategy_id': strategy.strategyId, 'rank_algo': strategy.algo.value,
                'rank_params': strategy.params,
                'seconds': time.perf_counter() - started, 'python': platform.python_version(),
                'numpy': numpy.__version__, 'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
                'rows': len(rows)}
        (args.output / 'run.json').write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta), flush=True)
        print('Results:', args.output, flush=True)
        folders.append(args.output)
    args.output = given
    return folders


# reportSupplied: the stats table and one set of figures over the supplied-runner runs
def reportSupplied(args, folders, outputGiven):
    from project1_label_audit.src.experiment.EvalTools import EvalTools
    from project1_label_audit.src.experiment.PlottingTools import PlottingTools
    df, note = PlottingTools.loadRunner(folders)
    methods = list(dict.fromkeys([*df.method.unique(), *args.rankAlgo]))   # the runner's baselines and ours
    if len(folders) == 1:
        dest = folders[0]
    else:
        dest = outputGiven or ROOT / 'results' / f'project1_{args.split}_compare'
    dest.mkdir(parents=True, exist_ok=True)
    EvalTools.stats(df, methods).to_csv(dest / 'stats.csv', index=False)
    print(dest / 'stats.csv', flush=True)
    if args.plot:
        PlottingTools.plotAll(df, methods, sorted(df.scenario.unique()), note, dest)


def main():
    args = P1CommandBuilder(ROOT).parse()
    if args.list:
        print('datasets:\n' + DataFactory.describe())
        print('strategies:\n' + RankFactory.describe())
        return
    if args.suppliedRunner:
        outputGiven = args.output
        folders = runSupplied(args)
        reportSupplied(args, folders, outputGiven)
    else:
        from project1_label_audit.src.experiment.Runner import Runner
        out = Runner.execute(args, ROOT)
        print('\nResults:', out, flush=True)


if __name__ == '__main__':
    main()
