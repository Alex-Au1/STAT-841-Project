import numpy as np

from common import classifier
from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy


# balancedLogLoss: log loss with equal weight for both classes
def balancedLogLoss(y_true, probabilities, eps=1e-15):
    p = np.clip(probabilities, eps, 1 - eps)
    loss0 = -np.mean(np.log(1 - p[y_true == 0]))
    loss1 = -np.mean(np.log(p[y_true == 1]))

    return 0.5 * (loss0 + loss1)


# RefitStrategy: Expected Value of Correction by brute force (adapted from student_1.py).
class RefitStrategy(BaseRankStrategy):
    @classmethod
    def build(cls, **params) -> 'RefitStrategy':
        return cls(**params)

    # impact: balanced validation log-loss drop from flipping each training label (positive = flip helps)
    @staticmethod
    def impact(X_train, y_observed, X_validation, y_validation):
        y = np.asarray(y_observed).copy()
        yv = np.asarray(y_validation)
        base = balancedLogLoss(yv, classifier().fit(X_train.T, y).predict_proba(X_validation.T)[:, 1])
        out = np.zeros(len(y))
        for i in range(len(y)):
            y[i] = 1 - y[i]
            prob = classifier().fit(X_train.T, y).predict_proba(X_validation.T)[:, 1]
            out[i] = base - balancedLogLoss(yv, prob)
            y[i] = 1 - y[i]

        return out

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        pWrong = self.errorScore(y_observed, p_oof)
        score = pWrong * self.impact(X_train, y_observed, X_validation, y_validation)

        return self.orderByScore(score)


RankFactory.register('evc_refit', RankAlgo.EVC, RefitStrategy.build,
                     description="Exact refit (student_1.py): raw P(wrong) * validation-loss drop from refitting "
                                 "with each label flipped; one refit per training point")
