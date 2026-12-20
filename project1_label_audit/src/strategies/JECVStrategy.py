import numpy as np

from common import classifier
from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy

from scipy.optimize import minimize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from numpy.polynomial.hermite import hermgauss
from sklearn.covariance import LedoitWolf


class JECVStrategy(BaseRankStrategy):

    @classmethod
    def build(cls, **params) -> 'JECVStrategy':
        return cls(**params)


    @staticmethod
    def validationLoss(model, X_validation, y_validation):
        probabilities = model.predict_proba(X_validation.T)
        probabilities = np.clip(probabilities, 1e-15, 1.0)
        loss = 0.0
        for c in [0, 1]:
            mask = y_validation == c
            loss -= 0.5 * np.mean(
                np.log(probabilities[mask, c])
            )
        return loss

    # P(Y = 1 | X) using validation set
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


    def estimateV(self, X_train, y_observed,
                  X_validation, y_validation):
        n = len(y_observed)
        values = np.zeros(n)
        model = classifier()
        model.fit(X_train.T, y_observed)
        originalLoss = self.validationLoss(
            model, X_validation, y_validation
        )
        y_flipped = y_observed.copy()
        for i in range(n):
            y_flipped[i] = 1 - y_observed[i]
            model = classifier()
            model.fit(X_train.T, y_flipped)
            flippedLoss = self.validationLoss(
                model, X_validation, y_validation
            )
            values[i] = originalLoss - flippedLoss
            y_flipped[i] = y_observed[i]
        return values


    def estimateParameterChanges(self, X_train, y_observed, X_validation):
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


    def jointRank(self, X_train, y_observed,
              X_validation, y_validation, p):

        logits, changes = self.estimateParameterChanges(
            X_train, y_observed, X_validation
        )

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

    @staticmethod
    def estimateValidationDistribution(X_validation, y_validation):
        X = X_validation.T
        y = np.asarray(y_validation)

        X0 = X[y == 0]
        X1 = X[y == 1]

        mu0 = X0.mean(axis=0)
        mu1 = X1.mean(axis=0)

        residuals = np.vstack([
            X0 - mu0,
            X1 - mu1
        ])

        covariance = LedoitWolf(
            assume_centered=True
        ).fit(residuals).covariance_

        return np.stack([mu0, mu1]), covariance


    @staticmethod
    def extractParameters(model, n_feat):
        probes = np.vstack([
            np.zeros((1, n_feat)),
            np.eye(n_feat)
        ])

        logits = model.decision_function(probes)

        intercept = logits[0]
        weights = logits[1:] - intercept

        return np.concatenate([
            [intercept], weights
        ])


    def estimateLinearParameterChanges(self, X_train, y_observed):
        n = len(y_observed)
        n_feat = X_train.shape[0]

        model = classifier()
        model.fit(X_train.T, y_observed)

        original = self.extractParameters(model, n_feat)

        changes = np.empty((n, n_feat + 1))
        y_flipped = y_observed.copy()

        for i in range(n):
            y_flipped[i] = 1 - y_observed[i]

            model = classifier()
            model.fit(X_train.T, y_flipped)

            updated = self.extractParameters(model, n_feat)
            changes[i] = updated - original

            y_flipped[i] = y_observed[i]

        return original, changes


    @staticmethod
    def distributionLossFunction(means, covariance, n_nodes=32):
        nodes, weights = hermgauss(n_nodes)
        weights = weights / np.sqrt(np.pi)

        def loss(parameters):
            parameters = np.atleast_2d(parameters)

            intercept = parameters[:, 0]
            coefficients = parameters[:, 1:]

            # Logit mean mu_z = \w^T mu_c + b
            mu = coefficients @ means.T + intercept[:, None]

            # Shared logit variance sigma_z^2 = w^T Sigma w
            variance = np.sum(
                (coefficients @ covariance) * coefficients,
                axis=1
            )
            sigma = np.sqrt(np.maximum(variance, 0.0))

            # Gauss-Hermite integration points z_k = mu_z + sqrt(2) * sigma_z * t_k
            logits = (
                mu[:, :, None]
                + np.sqrt(2.0) * sigma[:, None, None] * nodes
            )

            # Cross-entropy for each class
            loss0 = np.logaddexp(0.0, logits[:, 0, :])
            loss1 = np.logaddexp(0.0, -logits[:, 1, :])

            # Approximate E[loss(Z)] = sum_k w_k * loss(z_k)
            expected0 = np.sum(loss0 * weights, axis=1)
            expected1 = np.sum(loss1 * weights, axis=1)

            return 0.5 * (expected0 + expected1)

        return loss


    def distributionSmoothedJointRank(
        self, X_train, y_observed,
        X_validation, y_validation, p):

        theta, changes = self.estimateLinearParameterChanges(
            X_train, y_observed
        )

        means, covariance = self.estimateValidationDistribution(
            X_validation, y_validation
        )

        loss = self.distributionLossFunction(
            means,
            covariance,
            n_nodes=int(self.params.get("n_nodes", 32))
        )

        expected = p[:, None] * changes

        available = np.ones(len(p), dtype=bool)
        selected = []

        maxBudget = min(
            len(p),
            int(self.params.get("max_budget", 100))
        )

        for _ in range(maxBudget):
            indices = np.flatnonzero(available)

            candidateLosses = loss(theta[None, :] + expected[indices])

            i = int(indices[np.argmin(candidateLosses)])

            selected.append(i)
            available[i] = False

            theta = theta + expected[i]

        remaining = np.flatnonzero(available)

        tail = remaining[np.argsort(
            loss(theta[None, :] + expected[remaining]),
            kind="stable"
        )]

        return np.concatenate((
            np.asarray(selected, dtype=int),
            tail
        ))


    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        method = self.params.get("score_method", "product")
        args = (X_train, y_observed, X_validation, y_validation)
        if method == "v-only":
            return self.orderByScore(self.estimateV(*args))
        probability = self.params.get("probability", "bayesian")

        if probability == "oof":
            p = np.where(
                y_observed == 0,
                p_oof,
                1.0 - p_oof
            )
        elif probability == "bayesian":
            p = self.estimateBayesianP(*args)
        else:
            raise ValueError(f"Unknown probability: {probability}")

        p = np.clip(p, 0.0, 1.0)
        if method == "product":
            return self.orderByScore(p * self.estimateV(*args))
        if method == "joint":
            return self.jointRank(*args, p)
        if method == "distribution-smoothed-joint":
            return self.distributionSmoothedJointRank(*args, p)
        raise ValueError(f"Unknown score_method: {method}")



for strategy_id, description, params in [
    ("evc-v-only", "Correction-value-only ablation.", {"score_method": "v-only"}),
    ("evc-oof", "Independent OOF expected correction value.", {"score_method": "product", "probability": "oof"}),
    ("evc-bayesian", "Independent Bayesian expected correction value.", {"score_method": "product"}),
    ("jecv-oof", "Joint OOF expected correction value.", {"score_method": "joint", "probability": "oof", "max_budget": 100}),
    ("jecv-bayesian", "Joint expected logit correction.", {"score_method": "joint", "max_budget": 100}),
    ("ds-jecv-oof", "Distribution-smoothed OOF joint correction.", {"score_method": "distribution-smoothed-joint", "probability": "oof", "max_budget": 100, "n_nodes": 32}),
    ("ds-jecv-bayesian", "Distribution-smoothed joint expected correction value.", {"score_method": "distribution-smoothed-joint", "max_budget": 100, "n_nodes": 32}),
]:
    RankFactory.register(strategy_id, RankAlgo.EVC, JECVStrategy.build,
                         description=description, defaultParams=params)
