from common import SEEDS, load

from ..DataFactory import DataFactory
from ..DataLoader import BaseDataLoader, ParamSpec
from ..DataSource import DataSource

SPLITS = ('development', 'test')


# OfficialDataLoader: Data loader for the original provided data
class OfficialDataLoader(BaseDataLoader):
    @classmethod
    def build(cls, **params) -> 'OfficialDataLoader':
        return cls(**params)

    def load(self, seed, scenario):
        if seed not in SEEDS:
            raise ValueError(f'the official data has seeds {SEEDS}, not {seed}')
        d = load(1, f'{scenario}_{seed}.npz')
        oracle = load(1, f'{scenario}_{seed}_oracle.npz')
        key = 'validation' if self.params['split'] == 'development' else 'test'
        data = dict(X_train=d['X_train'], y_observed=d['y_observed'], X_validation=d['X_validation'],
                    y_validation=d['y_validation'], X_test=d['X_' + key], y_test=d['y_' + key],
                    seed=seed, scenario=scenario)
        return data, dict(y_clean=oracle['y_clean'], corruption_probability=oracle.get('corruption_probability'))

    def seeds(self):
        return [self.params['seed']] if self.params['seed'] else list(SEEDS)

    def validate(self, seed=None, scenario='asymmetric'):
        self.load(self.seeds()[0], scenario)


DataFactory.register('official', DataSource.PROJECT, OfficialDataLoader.build,
                     description='The supplied project data, run through the supplied runner (p1.py).',
                     params=[ParamSpec('split', 'development', str, 'evaluation split; "test" is the final, '
                                       'one-time evaluation', SPLITS),
                             ParamSpec('seed', None, int, 'run one seed for debugging', SEEDS)],
                     suppliedRunner=True)
