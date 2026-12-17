from abc import ABC, abstractmethod
import numpy as np

from .RankAlgo import RankAlgo


# BaseRankStrategy: Base class for the ranking strategy
class BaseRankStrategy(ABC):
    def __init__(self, **params):
        self.params = params
        self.strategyId: str = None  # unique registered id, set by RankFactory.create
        self.algo: RankAlgo = None   # set by RankFactory.create

    # build: construct this strategy from its params. Each strategy implements it and registers
    # it with RankFactory.register('your_id', RankAlgo.X, YourStrategy.build, ...); the factory calls it.
    @classmethod
    @abstractmethod
    def build(cls, **params) -> 'BaseRankStrategy':
        """Return a new instance of this strategy built from params."""

    @abstractmethod
    def rank(self, X_train: np.ndarray, y_observed: np.ndarray, X_validation: np.ndarray,
             y_validation: np.ndarray, p_oof: np.ndarray, seed: int) -> np.ndarray:
        """Return a permutation of 0..n-1, most worth reviewing first."""

    # errorScore: P(observed label is wrong) according to the out-of-fold model
    @staticmethod
    def errorScore(y_observed: np.ndarray, p_oof: np.ndarray) -> np.ndarray:
        return np.where(y_observed == 1, 1 - p_oof, p_oof)

    # orderByScore: indices sorted by descending score (stable, so ties keep index order)
    @staticmethod
    def orderByScore(score: np.ndarray) -> np.ndarray:
        return np.argsort(-np.asarray(score, dtype=float), kind='stable').astype(int)
