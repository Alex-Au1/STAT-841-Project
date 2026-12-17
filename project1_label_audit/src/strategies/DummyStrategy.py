import numpy as np

from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy


# DummyStrategy: placeholder that reviews points in index order (0, 1, 2, ...). It ignores the
# data, so a budget-B review is effectively a random sample of B points.
class DummyStrategy(BaseRankStrategy):
    # build: called by RankFactory.create to construct this strategy
    @classmethod
    def build(cls, **params) -> 'DummyStrategy':
        return cls(**params)

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        return np.arange(len(y_observed))


RankFactory.register('dummy', RankAlgo.DUMMY, DummyStrategy.build,
                     description='Placeholder: reviews points in index order (0, 1, 2, ...).')
