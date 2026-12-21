import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from ..RankFactory import RankFactory
from .EvalTools import EvalTools


# Runner: the comparison engine for data not evaluated by the supplied runner
class Runner:
    RESULTS_DIR = Path('results') / 'project1_runs'   # under the project root

    # execute: run the comparison described by the parsed arguments; returns the output folder
    @classmethod
    def execute(cls, a, root: Path) -> Path:
        ref = RankFactory.reference()
        methods = list(dict.fromkeys([*a.rankAlgo, ref]))
        out = a.output or Path(root) / cls.RESULTS_DIR / cls.tag(a, methods)
        out.mkdir(parents=True, exist_ok=True)
        note = f'{a.loader.describe()}; {a.draws} draws'
        cfg = dict(data=a.loader.dataId, settings=a.loader.params, methods=methods, reference=ref, params=a.params,
                   **{k: getattr(a, k) for k in ('scenarios', 'budgets', 'draws', 'start_seed', 'workers', 'plot')},
                   output=str(out))
        (out / 'config.json').write_text(json.dumps(cfg, indent=2))
        print(f'{note} | budgets {a.budgets}, {len(methods)} methods, {a.workers} workers', flush=True)

        seeds = list(range(a.start_seed, a.start_seed + a.draws))
        frames, t0 = [], time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(cls._task, s, a.loader, methods, tuple(a.budgets), tuple(a.scenarios), a.params)
                    for s in seeds]
            for k, f in enumerate(as_completed(futs), 1):
                frames.append(f.result())
                if k % max(1, len(seeds) // 10) == 0 or k == len(seeds):
                    print(f'  {k}/{len(seeds)} draws ({time.time() - t0:.0f}s)', flush=True)

        df = pd.concat(frames, ignore_index=True).sort_values(EvalTools.KEY)
        df.to_csv(out / 'raw.csv', index=False)
        summ = EvalTools.summarize(df, seeds, 'all', ref).drop(columns='half')
        summ.to_csv(out / 'summary.csv', index=False)
        EvalTools.stats(df, methods, ref).to_csv(out / 'stats.csv', index=False)
        cls._printTable(summ, max(a.budgets), ref)

        if a.plot:
            from .PlottingTools import PlottingTools
            PlottingTools.plotAll(df, methods, list(a.scenarios), note, out)
        return out

    # tag: readable folder name for the data settings, plus a short hash of methods / budgets / scenarios / params
    @staticmethod
    def tag(a, methods) -> str:
        rest = json.dumps([sorted(methods), sorted(a.budgets), sorted(a.scenarios), a.params], sort_keys=True)
        return f'{a.loader.tag()}_s{a.start_seed}x{a.draws}_{hashlib.md5(rest.encode()).hexdigest()[:6]}'

    # _task: one draw in a worker process (the loader is pickled with its settings)
    @staticmethod
    def _task(seed, loader, ids, budgets, scenarios, params):
        return EvalTools.compareDraws([seed], ids, loader.load, budgets, scenarios, params, verbose=False)

    # _printTable: the summary at one budget: gain, paired difference vs ref (SE), vs own quota control, errors found
    @staticmethod
    def _printTable(summ, budget, ref):
        show = summ[summ.budget == budget].set_index(['scenario', 'method'])[
            ['gain', 'vs_reference', 'se_vs_ref', 'vs_quota', 'found']]
        with pd.option_context('display.width', 200):
            print(f'\nbudget {budget}: gain over budget 0, paired difference vs {ref} (SE), vs own quota control')
            print(show.round(4).to_string())
