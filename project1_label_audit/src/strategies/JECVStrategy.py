import numpy as np

from common import classifier
from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy

from scipy.optimize import minimize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class JECVStrategy(BaseRankStrategy):

    @classmethod
    def build(cls, **params) -> 'JECVStrategy':
        return cls(**params)

    @staticmethod
    def estimateEta(X_train, X_validation, y_validation):
        cleanModel = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1200)
        )
        cleanModel.fit(X_validation.T, y_validation)
        eta = cleanModel.predict_proba(X_train.T)[:, 1]
        return np.clip(eta, 1e-8, 1 - 1e-8)

    @staticmethod
    def posteriorCorruption(y_observed, eta, rho0, rho1):
        # P(Y=1 | X, observed label=0)
        p0 = (rho1 * eta) / (
            rho1 * eta + (1 - rho0) * (1 - eta)
        )
        # P(Y=0 | X, observed label=1)
        p1 = (rho0 * (1 - eta)) / (
            rho0 * (1 - eta) + (1 - rho1) * eta
        )
        return np.where(y_observed == 0, p0, p1)

    def estimateBayesianP(self, X_train, y_observed,
                        X_validation, y_validation):
        eta = self.estimateEta(X_train, X_validation, y_validation)
        # Negative log-likelihood
        def nll(rates):
            rho0, rho1 = rates
            q = rho0 * (1 - eta) + (1 - rho1) * eta
            q = np.clip(q, 1e-8, 1 - 1e-8)
            return -np.sum(y_observed * np.log(q)
                        + (1 - y_observed) * np.log(1 - q))

        result = minimize(nll, x0=[0.1, 0.1],
                        bounds=[(0, 0.49), (0, 0.49)],
                        method="L-BFGS-B")

        if not result.success:
            raise RuntimeError(result.message)

        rho0, rho1 = result.x
        return self.posteriorCorruption(y_observed, eta, rho0, rho1)

    def estimateLogitChanges(self, X_train, y_observed, X_validation):
        model = classifier()
        model.fit(X_train.T, y_observed)
        original = model.decision_function(X_validation.T)
        changes = np.empty((len(y_observed), len(original)))
        y_flipped = y_observed.copy()
        for i in range(len(y_observed)):
            y_flipped[i] = 1 - y_observed[i]
            model = classifier()
            model.fit(X_train.T, y_flipped)
            changes[i] = model.decision_function(X_validation.T) - original
            y_flipped[i] = y_observed[i]
        return original, changes

    @staticmethod
    def lossFunction(y_validation):
        y = np.asarray(y_validation, dtype=int)
        counts = np.bincount(y, minlength=2)
        if np.any(counts == 0):
            raise ValueError("Validation must contain both classes")
        weights = 0.5 / counts[y]
        signed = 1 - 2 * y.astype(float)

        def loss(logits):
            return np.sum(np.logaddexp(0.0, logits * signed) * weights, axis=-1)
        return loss

    def estimateInfluenceLogitChanges(self, X_train, y_observed, X_validation):
        y = np.asarray(y_observed, dtype=int)
        n = len(y)

        model = classifier().fit(X_train.T, y)
        scaler, logreg = model[0], model[-1]

        # Standardize features and include the intercept
        Xt = np.column_stack([
            scaler.transform(X_train.T), np.ones(n)
        ])
        theta = np.append(logreg.coef_.ravel(), logreg.intercept_[0])
        sig = np.exp(-np.logaddexp(0.0, -(Xt @ theta)))
        C = logreg.C

        # Balanced class weights
        counts = np.bincount(y, minlength=2).astype(float)
        if np.any(counts <= 1):
            raise ValueError("Both classes must contain at least two samples")

        classWeights = n / (2 * counts)

        # Hessian of the regularized training loss
        regularization = np.eye(len(theta))
        regularization[-1, -1] = 0.0

        curvature = classWeights[y] * sig * (1 - sig)
        H = C * Xt.T @ (curvature[:, None] * Xt) + regularization

        # Sum of unweighted gradients within each class
        classGradients = np.stack([
            Xt[y == k].T @ (sig[y == k] - k)
            for k in (0, 1)
        ])

        gradientChanges = np.zeros_like(Xt)

        for k in (0, 1):
            idx = y == k

            # Recalculate class weights after flipping one label
            newCounts = counts.copy()
            newCounts[k] -= 1
            newCounts[1 - k] += 1
            newWeights = n / (2 * newCounts)

            # Gradient change from the flipped label
            flipGradient = (
                newWeights[1 - k] * (sig[idx] - (1 - k))
                - newWeights[k] * (sig[idx] - k)
            )[:, None] * Xt[idx]

            # Gradient change from reweighting the training data
            weightAdjustment = (newWeights - classWeights) @ classGradients

            gradientChanges[idx] = C * (flipGradient + weightAdjustment)

        # Influence approximation: deltaTheta = -H^(-1) deltaGradient
        parameterChanges = -np.linalg.solve(H, gradientChanges.T).T

        # Convert parameter changes into validation logit changes
        Xv = np.column_stack([
            scaler.transform(X_validation.T),
            np.ones(X_validation.shape[1])
        ])

        return Xv @ theta, parameterChanges @ Xv.T


    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        p = self.estimateBayesianP(X_train, y_observed, X_validation, y_validation)
        p = np.clip(p, 0.0, 1.0)

        method = self.params.get("parameter_method", "exact")
        if method == "influence":
            logits, changes = self.estimateInfluenceLogitChanges(
                X_train, y_observed, X_validation
            )
        elif method == "exact":
            logits, changes = self.estimateLogitChanges(
                X_train, y_observed, X_validation
            )
        else:
            raise ValueError(f"Unknown parameter method: {method}")

        expected = p[:, None] * changes

        loss = self.lossFunction(y_validation)

        available = np.ones(len(p), dtype=bool)
        selected = []

        for _ in range(min(len(p), int(self.params.get("max_budget", 100)))):
            indices = np.flatnonzero(available)

            candidateLosses = loss(logits[None, :] + expected[indices])

            i = int(indices[np.argmin(candidateLosses)])

            selected.append(i)
            available[i] = False
            logits = logits + expected[i]

        remaining = np.flatnonzero(available)

        tail = remaining[np.argsort(
            loss(logits[None, :] + expected[remaining]),
            kind="stable"
        )]

        return np.concatenate((
            np.asarray(selected, dtype=int), tail
        ))

RankFactory.register(
    "jecv-bayesian", RankAlgo.EVC, JECVStrategy.build,
    description="Joint Bayesian expected correction value using exact retraining.",
    defaultParams={"parameter_method": "exact", "max_budget": 100}
)

RankFactory.register(
    "jecv-bayesian-if", RankAlgo.EVC, JECVStrategy.build,
    description="Joint Bayesian expected correction value using influence functions.",
    defaultParams={"parameter_method": "influence", "max_budget": 100}
)
