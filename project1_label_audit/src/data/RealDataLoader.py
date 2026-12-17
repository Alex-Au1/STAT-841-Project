from functools import lru_cache

import numpy as np
import pandas as pd
from common import ROOT, classifier

from ..DataFactory import DataFactory
from ..DataLoader import BaseDataLoader
from ..DataSource import DataSource
from .SyntheticDataLoader import checkSettings, settingSpecs

DATA_HOME = ROOT / 'project1_label_audit' / 'data' / 'additional'


# Each fetcher returns (features as a DataFrame, 0/1 labels with 1 = minority). Files are downloaded
# into DATA_HOME by scikit-learn on first use.
def _adult():
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=1590, data_home=DATA_HOME, as_frame=True, parser='auto')
    return pd.get_dummies(b.data).astype(float), (b.target == '>50K').astype(int).values


def _bank():
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=1461, data_home=DATA_HOME, as_frame=True, parser='auto')
    return pd.get_dummies(b.data.drop(columns=['V12'])).astype(float), (b.target == '2').astype(int).values


def _covtype():
    from sklearn.datasets import fetch_covtype
    b = fetch_covtype(data_home=DATA_HOME)
    return pd.DataFrame(b.data, columns=[f'c{j}' for j in range(b.data.shape[1])]), (b.target == 1).astype(int)


FETCHERS = {'adult': _adult, 'bank': _bank, 'covtype': _covtype}


@lru_cache(maxsize=None)
def environment(name, n_feat=8):
    """Fixed per dataset (the "nature" of the environment, never seen by rank()): the top n_feat
    F-score features, a reference margin m (the fixed learner fit on all clean rows, rescaled so the
    class means sit 5 apart, as 2 X0 + X1 does in prepare_data.p1) and a standardized nuisance z (the
    selected feature with the smallest |coefficient| and more than two distinct values)."""
    from sklearn.feature_selection import f_classif
    X, y = FETCHERS[name]()
    y = np.asarray(y)
    if not 1 <= n_feat <= X.shape[1]:
        raise ValueError(f'{name} has {X.shape[1]} usable features; n_feat must be 1..{X.shape[1]}')
    F = np.nan_to_num(f_classif(X.values, y)[0])
    cols = list(X.columns[np.argsort(-F)[:n_feat]])
    Z = X[cols].values
    ref = classifier().fit(Z, y)
    d = ref.decision_function(Z)
    m = d * 5.0 / (d[y == 1].mean() - d[y == 0].mean())
    coef = np.abs(ref[-1].coef_.ravel())
    many = [j for j in range(len(cols)) if len(np.unique(Z[:, j])) > 2]
    nuis = min(many, key=lambda j: coef[j]) if many else int(np.argmin(coef))
    z = (Z[:, nuis] - Z[:, nuis].mean()) / Z[:, nuis].std()
    return dict(X=Z.T, y=y, m=m, z=z, cols=cols, nuisance=cols[nuis])


# RealDataLoader: Data loader that loads a real data set and performs similar setup needed for the experiment
class RealDataLoader(BaseDataLoader):
    def __init__(self, name, **params):
        super().__init__(**params)
        self.name = name

    @classmethod
    def build(cls, name, **params) -> 'RealDataLoader':
        return cls(name, **params)

    # builder: build with the dataset name fixed, so each dataset registers under its own id
    @classmethod
    def builder(cls, name):
        def build(**params):
            return cls.build(name, **params)
        build.__qualname__ = f'{cls.__name__}.builder({name!r})'
        return build

    def validate(self, seed=0, scenario='asymmetric'):
        checkSettings(self.params)
        self.load(seed, scenario)

    def load(self, seed, scenario):
        p = self.params
        n_train, n_val, n_test, minority = p['n_train'], p['n_val'], p['n_test'], p['minority']
        env = environment(self.name, p['n_feat'])
        y, rng = env['y'], np.random.default_rng(seed)
        pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
        counts = [(rng.binomial(n_train, minority), n_train), (rng.binomial(n_val, minority), n_val),
                  (int(n_test * minority), n_test)]
        need = sum(c[0] for c in counts), sum(c[1] - c[0] for c in counts)
        if need[0] > len(pos) or need[1] > len(neg):
            raise ValueError(f'{self.name}: needs {need} minority/majority rows, has {len(pos)}/{len(neg)}')
        splits, ip, ineg = [], 0, 0

        for n1, n in counts:
            idx = rng.permutation(np.concatenate([pos[ip:ip + n1], neg[ineg:ineg + n - n1]]))
            ip, ineg = ip + n1, ineg + n - n1
            splits.append(idx)

        tr, va, te = splits
        yt = y[tr]
        if scenario == 'asymmetric':
            prob = np.where(yt == 1, p['flip1'], p['flip0'])
        elif scenario == 'boundary':
            prob = .02 + .65 * np.exp(-.5 * (env['m'][tr] / 1.5) ** 2) / (1 + np.exp(-2 * env['z'][tr]))
        else:
            raise ValueError(scenario)

        flip = np.random.default_rng(seed + (100 if scenario == 'asymmetric' else 200)).random(n_train) < prob
        X = env['X']
        data = dict(X_train=X[:, tr], y_observed=np.logical_xor(yt, flip).astype(int), X_validation=X[:, va],
                    y_validation=y[va], X_test=X[:, te], y_test=y[te], seed=seed, scenario=scenario)
        return data, dict(y_clean=yt, corruption_probability=prob)


DataFactory.register('adult', DataSource.REAL, RealDataLoader.builder('adult'), params=settingSpecs(10000),
                     description='Adult census (OpenML 1590), minority = income > 50K, + injected noise.')
DataFactory.register('bank', DataSource.REAL, RealDataLoader.builder('bank'), params=settingSpecs(10000),
                     description='Bank Marketing (OpenML 1461, call duration dropped), minority = subscribed, '
                                 '+ injected noise.')
DataFactory.register('covtype', DataSource.REAL, RealDataLoader.builder('covtype'), params=settingSpecs(10000),
                     description='Covertype, minority = spruce/fir vs rest, + injected noise.')
