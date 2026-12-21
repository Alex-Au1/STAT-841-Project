import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import class_matched, classifier, metrics

from ..RankFactory import RankFactory


# EvalTools: evaluating review strategies on dataset draws. The oracle (clean labels) is used only after
# a strategy has produced its order: to correct the reviewed labels, refit and score.
class EvalTools:
    BUDGETS = (0, 25, 50, 100)
    SCENARIOS = ('asymmetric', 'boundary')
    KEY = ['seed', 'scenario', 'method', 'variant', 'budget']   # one result row per KEY

    # oofProb: the same 5-fold out-of-fold P(y_obs = 1) the supplied runner passes to rank()
    @staticmethod
    def oofProb(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        return cross_val_predict(classifier(), X.T, y, cv=cv, method='predict_proba')[:, 1]

    # fitEval: fit the fixed learner and score it on (Xe, ye)
    @staticmethod
    def fitEval(X, y, Xe, ye):
        model = classifier().fit(X.T, y)
        return model, metrics(ye, model.predict(Xe.T), [0, 1])

    # evaluateOrder: reveal the clean labels of the first b reviewed points, refit, score on the test set
    @classmethod
    def evaluateOrder(cls, data, oracle, order, budgets=None):
        budgets = cls.BUDGETS if budgets is None else budgets
        X, y, yc = data['X_train'], data['y_observed'], oracle['y_clean']
        out = []
        for b in budgets:
            ids = np.asarray(order[:b], dtype=int)
            corrected = y.copy()
            corrected[ids] = yc[ids]
            _, m = cls.fitEval(X, corrected, data['X_test'], data['y_test'])
            out.append({'budget': b, 'wrong_labels_found': int(np.sum(y[ids] != yc[ids])), **m})

        return out

    # compareDraws: run every strategy in ids (plus the reference strategy) on each seed and scenario of gen
    @classmethod
    def compareDraws(cls, seeds, ids, gen, budgets=None, scenarios=None, params=None, verbose=True) -> pd.DataFrame:
        params = params or {}
        ids = list(dict.fromkeys([*ids, RankFactory.reference()]))
        budgets = tuple(sorted({0, *(cls.BUDGETS if budgets is None else budgets)}))
        scenarios = cls.SCENARIOS if scenarios is None else scenarios
        rows = []
        for seed in seeds:
            for scenario in scenarios:
                data, oracle = gen(seed, scenario)
                X, y, Xv, yv = data['X_train'], data['y_observed'], data['X_validation'], data['y_validation']
                start = time.perf_counter()
                p = cls.oofProb(X, y, seed)
                oofSeconds = time.perf_counter() - start
                orders, seconds = {}, {}
                for sid in ids:          # selection time = the OOF fit plus rank(), as the supplied runner charges it
                    start = time.perf_counter()
                    orders[sid] = RankFactory.create(sid, **params).rank(X.copy(), y.copy(), Xv.copy(), yv.copy(), p.copy(), seed)
                    seconds[sid] = oofSeconds + time.perf_counter() - start

                for name, order in orders.items():
                    for variant in ('rule', 'quota'):
                        if variant == 'rule':
                            res = cls.evaluateOrder(data, oracle, order, budgets)
                        else:
                            res = [cls.evaluateOrder(data, oracle, class_matched(y, order[:b], seed + 5000 + b), (b,))[0]
                                   for b in budgets]
                        for b, r in zip(budgets, res):
                            rows.append({'seed': seed, 'scenario': scenario, 'method': name, 'variant': variant,
                                         'observed_class1_audits': int(np.sum(y[order[:b]] == 1)),
                                         'selection_seconds': seconds[name], **r})
            if verbose:
                print('seed', seed, 'done', flush=True)

        return pd.DataFrame(rows)

    # summarize: per scenario x method x budget summary
    @classmethod
    def summarize(cls, df, seeds, label, ref=None) -> pd.DataFrame:
        ref = ref or RankFactory.reference()
        d = df[df.seed.isin(seeds)].set_index(cls.KEY)
        out = []
        for (scenario, method), _ in df.groupby(['scenario', 'method']):
            for b in sorted(b for b in df.budget.unique() if b > 0):
                rule = d.xs((scenario, method, 'rule', b), level=[1, 2, 3, 4])
                zero = d.xs((scenario, method, 'rule', 0), level=[1, 2, 3, 4])
                quota = d.xs((scenario, method, 'quota', b), level=[1, 2, 3, 4])
                reference = d.xs((scenario, ref, 'rule', b), level=[1, 2, 3, 4])
                vRef = rule.balanced_accuracy - reference.balanced_accuracy
                vQ = rule.balanced_accuracy - quota.balanced_accuracy
                out.append({'half': label, 'scenario': scenario, 'budget': b, 'method': method,
                            'gain': (rule.balanced_accuracy - zero.balanced_accuracy).mean(),
                            'reference': ref, 'vs_reference': vRef.mean(), 'se_vs_ref': cls._se(vRef),
                            'vs_quota': vQ.mean(), 'se_vs_quota': cls._se(vQ),
                            'd_recall0': (rule.recall_0 - zero.recall_0).mean(),
                            'd_recall1': (rule.recall_1 - zero.recall_1).mean(),
                            'found': rule.wrong_labels_found.mean(), 'class1_audits': rule.observed_class1_audits.mean()})

        return pd.DataFrame(out)

    # stats: Generates the stats summary per scenario x method x budget
    @classmethod
    def stats(cls, df, methods=None, ref=None) -> pd.DataFrame:
        ref = ref or RankFactory.reference()
        seedKey = ['seed', 'scenario', 'method']
        rule = df[df.variant == 'rule'].copy()
        zero = rule[rule.budget == 0][seedKey + ['balanced_accuracy']].rename(columns={'balanced_accuracy': 'ba0'})
        refRows = rule[rule.method == ref][['seed', 'scenario', 'budget', 'balanced_accuracy']]
        quota = df[df.variant == 'quota'][seedKey + ['budget', 'balanced_accuracy']]
        rule = (rule.merge(zero, on=seedKey, how='left')
                    .merge(refRows.rename(columns={'balanced_accuracy': 'ref_ba'}), on=['seed', 'scenario', 'budget'], how='left')
                    .merge(quota.rename(columns={'balanced_accuracy': 'quota_ba'}), on=seedKey + ['budget'], how='left'))
        rule['gain_vs_budget0'] = rule.balanced_accuracy - rule.ba0
        rule['ba_minus_reference_ba'] = rule.balanced_accuracy - rule.ref_ba
        rule['ba_minus_quota_ba'] = rule.balanced_accuracy - rule.quota_ba
        if 'selection_seconds' not in rule:
            rule['selection_seconds'] = np.nan

        measures = ['balanced_accuracy', 'gain_vs_budget0', 'ba_minus_reference_ba', 'quota_ba', 'ba_minus_quota_ba',
                    'recall_0', 'recall_1', 'wrong_labels_found', 'observed_class1_audits', 'selection_seconds']
        g = rule.groupby(['scenario', 'method', 'budget'])
        out = g.size().rename('n_seeds').to_frame()
        for m in measures:
            out[m] = g[m].mean()
            out[f'{m}_se'] = g[m].sem()
        out = out.reset_index()
        out.insert(3, 'reference', ref)

        order = list(dict.fromkeys([*(methods or []), *RankFactory.ids(), *out.method]))
        out['_order'] = out.method.map(order.index)

        return out.sort_values(['scenario', '_order', 'budget']).drop(columns='_order').reset_index(drop=True)

    @staticmethod
    def _se(v) -> float:
        return float(v.std(ddof=1) / np.sqrt(len(v)))
