import numpy as np

from ..DataFactory import DataFactory
from ..DataLoader import BaseDataLoader, ParamSpec
from ..DataSource import DataSource


# settingSpecs: the settings every generated dataset accepts (synthetic and real); n_test default differs
def settingSpecs(n_test):
    return [ParamSpec('n_train', 2000, int, 'training rows (noisy labels)'),
            ParamSpec('n_val', 200, int, 'clean validation rows'),
            ParamSpec('n_feat', 8, int, 'features (synthetic needs >= 3)'),
            ParamSpec('minority', .15, float, 'minority-class (class 1) rate'),
            ParamSpec('n_test', n_test, int, 'test rows'),
            ParamSpec('flip0', .04, float, 'asymmetric noise: flip rate of true class 0'),
            ParamSpec('flip1', .35, float, 'asymmetric noise: flip rate of true class 1')]


# checkSettings: shared range checks for generated data (ValueError on a bad setting)
def checkSettings(p):
    for k in ('n_train', 'n_val', 'n_test', 'n_feat'):
        if p[k] < 1:
            raise ValueError(f'{k} must be >= 1')
    if not 0 < p['minority'] < 1:
        raise ValueError('minority must be in (0, 1)')
    if not (0 <= p['flip0'] < 1 and 0 <= p['flip1'] < 1):
        raise ValueError('flip0 and flip1 must be in [0, 1)')


# SyntheticDataLoader: The provided data generation method
class SyntheticDataLoader(BaseDataLoader):
    @classmethod
    def build(cls, **params) -> 'SyntheticDataLoader':
        return cls(**params)

    def validate(self, seed=0, scenario='asymmetric'):
        checkSettings(self.params)
        if self.params['n_feat'] < 3:
            raise ValueError('synthetic data needs n_feat >= 3 (signal X0, X1 and nuisance X2)')

    def load(self, seed, scenario):
        self.validate()
        p = self.params
        n_train, n_val = p['n_train'], p['n_val']
        n = n_train + n_val + p['n_test']
        rng = np.random.default_rng(seed)
        y = (rng.random(n) < p['minority']).astype(int)
        X = rng.normal(size=(p['n_feat'], n))
        X[0] += (2*y-1)*1.0
        X[1] += (2*y-1)*.5
        margin = 2*X[0] + X[1]
        t = slice(0, n_train)

        if scenario == 'asymmetric':
            prob = np.where(y[t] == 1, p['flip1'], p['flip0'])
        else:
            prob = .02 + .65*np.exp(-.5*(margin[t]/1.5)**2)/(1+np.exp(-2*X[2, t]))

        flip = np.random.default_rng(seed + (100 if scenario == 'asymmetric' else 200)).random(n_train) < prob
        noisy = np.logical_xor(y[t], flip).astype(int)
        v = slice(n_train, n_train+n_val)
        data = dict(X_train=X[:, t], y_observed=noisy, X_validation=X[:, v], y_validation=y[v],
                    X_test=X[:, n_train+n_val:], y_test=y[n_train+n_val:], seed=seed, scenario=scenario)

        return data, dict(y_clean=y[t], corruption_probability=prob)


DataFactory.register('synthetic', DataSource.GENERATOR, SyntheticDataLoader.build,
                     description="The project's generator (prepare_data.p1) with chosen settings.",
                     params=settingSpecs(20000))
