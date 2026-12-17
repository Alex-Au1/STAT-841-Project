import numpy as np

from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy


# RandomStrategy: Baseline naive solution for random ranking
class RandomStrategy(BaseRankStrategy):
    @classmethod
    def build(cls, **params) -> 'RandomStrategy':
        return cls(**params)

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        return np.random.default_rng(seed).permutation(len(y_observed)).astype(int)


# UncertaintyStrategy: Baseline naive solution of using points closer to the balanced boundary (smallest |p_oof - 0.5|)
class UncertaintyStrategy(BaseRankStrategy):
    @classmethod
    def build(cls, **params) -> 'UncertaintyStrategy':
        return cls(**params)

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        return np.argsort(np.abs(np.asarray(p_oof, dtype=float) - .5), kind='stable').astype(int)


# ErrorScoreStrategy: Baseline naive solution of only using P(wrong) = p_oof if y_obs = 0 else 1 - p_oof
class ErrorScoreStrategy(BaseRankStrategy):
    @classmethod
    def build(cls, **params) -> 'ErrorScoreStrategy':
        return cls(**params)

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        return self.orderByScore(self.errorScore(y_observed, p_oof))


RankFactory.register('random', RankAlgo.BASELINE, RandomStrategy.build,
                     description="Runner baseline: random permutation seeded by the dataset seed.")
RankFactory.register('uncertainty', RankAlgo.BASELINE, UncertaintyStrategy.build,
                     description="Runner baseline: smallest |p_oof - 0.5| first.")
# error_score is the reference: every other rule is reported as a paired difference against it.
RankFactory.register('error_score', RankAlgo.BASELINE, ErrorScoreStrategy.build,
                     description="Runner baseline: largest P(wrong) from p_oof first.", isReference=True)
