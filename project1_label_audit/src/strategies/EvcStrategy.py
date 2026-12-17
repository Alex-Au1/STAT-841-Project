import numpy as np
from sklearn.linear_model import LogisticRegression

from common import classifier
from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# EvcStrategy: Expected Value of Correction, using the influence function from Koh & Liang 2017.
class EvcStrategy(BaseRankStrategy):
    @classmethod
    def build(cls, **params) -> 'EvcStrategy':
        return cls(**params)

    def __init__(self, pwrong='raw', classWeightTerm=True, clip=True, **params):
        if pwrong not in ('raw', 'platt'):
            raise ValueError(f"pwrong must be 'raw' or 'platt', got {pwrong!r}")
        super().__init__(pwrong=pwrong, classWeightTerm=bool(classWeightTerm), clip=bool(clip), **params)
        self.pwrong, self.classWeightTerm, self.clip = pwrong, bool(classWeightTerm), bool(clip)

    # fit: the fixed learner on the observed labels; returns augmented train/val features and theta
    @staticmethod
    def fit(X_train, y_observed, X_validation):
        model = classifier().fit(X_train.T, y_observed)
        scaler, logreg = model[0], model[-1]
        aug = lambda X: np.hstack([scaler.transform(X.T), np.ones((X.shape[1], 1))])
        theta = np.append(logreg.coef_.ravel(), logreg.intercept_[0])
        return aug(X_train), aug(X_validation), theta, logreg.C

    # influence: Delta_i for every training point (predicted validation-loss drop from flipping it)
    def influence(self, X_train, y_observed, X_validation, y_validation):
        y = np.asarray(y_observed, dtype=int)
        Xt, Xv, theta, C = self.fit(X_train, y, X_validation)
        n, n1 = len(y), int(y.sum()); n0 = n - n1
        c = np.array([n / (2 * n0), n / (2 * n1)])
        sig = _sigmoid(Xt @ theta)

        reg = np.eye(len(theta)); reg[-1, -1] = 0.0                       # intercept not penalized
        H = C * (Xt * (c[y] * sig * (1 - sig))[:, None]).T @ Xt + reg

        yv = np.asarray(y_validation, dtype=int)
        m = np.array([np.sum(yv == 0), np.sum(yv == 1)])
        gradVal = Xv.T @ ((_sigmoid(Xv @ theta) - yv) / (2 * m[yv]))
        v = np.linalg.solve(H, gradVal)                                    # H is symmetric

        vx = Xt @ v                                                        # v^T x~_i
        G = [Xt[y == k].T @ (sig[y == k] - k) for k in (0, 1)]             # per-class gradient sums
        vG = np.array([v @ G[0], v @ G[1]])

        # new class weights after flipping a point currently labelled y (one count moves y -> 1-y)
        delta = np.empty(n)
        for yk in (0, 1):
            idx = y == yk
            nNew = np.array([n0, n1], dtype=float); nNew[yk] -= 1; nNew[1 - yk] += 1
            cNew = n / (2 * nNew)
            pointTerm = (cNew[1 - yk] * (sig[idx] - (1 - yk)) - cNew[yk] * (sig[idx] - yk)) * vx[idx]
            cwTerm = (cNew - c) @ vG if self.classWeightTerm else 0.0
            delta[idx] = C * (pointTerm + cwTerm)
        return delta

    # probWrong: P(observed label is wrong), raw from p_oof or Platt-calibrated to clean labels
    def probWrong(self, X_train, y_observed, X_validation, y_validation, p_oof):
        p = np.clip(np.asarray(p_oof, dtype=float), 1e-6, 1 - 1e-6)
        if self.pwrong == 'raw':
            return self.errorScore(y_observed, p)
        pVal = classifier().fit(X_train.T, y_observed).predict_proba(X_validation.T)[:, 1]
        logit = lambda q: np.log(q / (1 - q))
        platt = LogisticRegression(C=1e4).fit(logit(np.clip(pVal, 1e-6, 1 - 1e-6))[:, None], y_validation)
        pClean = platt.predict_proba(logit(p)[:, None])[:, 1]
        return np.where(np.asarray(y_observed) == 1, 1 - pClean, pClean)

    def scores(self, X_train, y_observed, X_validation, y_validation, p_oof):
        delta = self.influence(X_train, y_observed, X_validation, y_validation)
        wrong = self.probWrong(X_train, y_observed, X_validation, y_validation, p_oof)
        value = np.maximum(delta, 0.0) if self.clip else delta
        return wrong * value, wrong, delta

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        score, wrong, _ = self.scores(X_train, y_observed, X_validation, y_validation, p_oof)
        return np.lexsort((np.arange(len(score)), -wrong, -score)).astype(int)


RankFactory.register('evc_raw_cw', RankAlgo.EVC, EvcStrategy.build,
                     description='plain Koh & Liang, raw P(wrong) * max(influence Delta val-loss, 0), with class-weight term.',
                     defaultParams={'pwrong': 'raw', 'classWeightTerm': True, 'clip': True})
RankFactory.register('evc_platt_cw', RankAlgo.EVC, EvcStrategy.build,
                     description='Koh & Liang, with Platt-calibrated P(wrong) from the clean validation labels.',
                     defaultParams={'pwrong': 'platt', 'classWeightTerm': True, 'clip': True})
RankFactory.register('evc_raw_nocw', RankAlgo.EVC, EvcStrategy.build,
                     description='Koh & Liang without class-weight term.',
                     defaultParams={'pwrong': 'raw', 'classWeightTerm': False, 'clip': True})
RankFactory.register('evc_platt_nocw', RankAlgo.EVC, EvcStrategy.build,
                     description='Koh & Liang, Platt-calibrated P(wrong), no class-weight term (batch-aware choice).',
                     defaultParams={'pwrong': 'platt', 'classWeightTerm': False, 'clip': True})
