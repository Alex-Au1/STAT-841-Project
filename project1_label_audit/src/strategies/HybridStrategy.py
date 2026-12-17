import numpy as np

from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy


# HybridStrategy: score = P(wrong)^alpha * proximity^beta
class HybridStrategy(BaseRankStrategy):
    EPS = 1e-12

    @classmethod
    def build(cls, **params) -> 'HybridStrategy':
        return cls(**params)

    def __init__(self, alpha=1.0, beta=1.0, **params):
        alpha, beta = float(alpha), float(beta)
        if alpha < 0 or beta < 0 or alpha + beta == 0:
            raise ValueError(f'alpha and beta must be >= 0 and not both 0, got alpha={alpha}, beta={beta}')
        super().__init__(alpha=alpha, beta=beta, **params)
        self.alpha, self.beta = alpha, beta

    # score: log of P(wrong)^alpha * proximity^beta (logs avoid 0^0 and underflow)
    def score(self, y_observed, p_oof):
        p = np.clip(np.asarray(p_oof, dtype=float), 0.0, 1.0)
        wrong = self.errorScore(y_observed, p)
        proximity = 1.0 - np.abs(2.0 * p - 1.0)
        return self.alpha * np.log(wrong + self.EPS) + self.beta * np.log(proximity + self.EPS), wrong

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        logScore, wrong = self.score(y_observed, p_oof)
        # lexsort uses the last key first: descending score, then descending P(wrong), then index
        return np.lexsort((np.arange(len(wrong)), -wrong, -logScore)).astype(int)


RankFactory.register('hybrid_g01', RankAlgo.HYBRID, HybridStrategy.build,
                     description='Fine tuned plan of P(wrong)^alpha * boundary proximity^beta, gamma=0.1 (pooled best).',
                     defaultParams={'alpha': 0.9, 'beta': 0.1})
RankFactory.register('hybrid_g04', RankAlgo.HYBRID, HybridStrategy.build,
                     description='Fine tuned variant, gamma=0.4 (best under boundary noise).',
                     defaultParams={'alpha': 0.6, 'beta': 0.4})
