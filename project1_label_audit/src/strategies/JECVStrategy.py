import numpy as np

from common import classifier
from ..RankAlgo import RankAlgo
from ..RankFactory import RankFactory
from ..RankStrategy import BaseRankStrategy

from scipy.optimize import minimize
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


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
    def posteriorError(y_observed, eta, rho0, rho1):
        p0 = (rho1 * eta) / (
            rho1 * eta + (1 - rho0) * (1 - eta)
        )
        p1 = (rho0 * (1 - eta)) / (
            rho0 * (1 - eta) + (1 - rho1) * eta
        )
        return np.where(y_observed == 0, p0, p1)

    def estimateBayesianP(self, X_train, y_observed,
                        X_validation, y_validation):
        eta = self.estimateEta(X_train, X_validation, y_validation)

        # Estimate class-dependent noise rates from observed labels.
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
        return self.posteriorError(y_observed, eta, rho0, rho1)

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

    def estimateParameterChanges(self, X_train, y_observed,
                                 X_validation):
        """Exact single-flip changes in validation logits.
        The scaler is unchanged by label flips, so adding logit changes
        is equivalent to adding parameter changes in a common basis.
        """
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

    def jointRank(self, X_train, y_observed, X_validation, y_validation, p):
        logits, changes = self.estimateParameterChanges(X_train, y_observed, X_validation)
        expected = p[:, None] * changes
        loss = self.lossFunction(y_validation, "cross-entropy")
        available = np.ones(len(p), dtype=bool)
        selected = []
        for _ in range(min(len(p), int(self.params.get("max_budget", 100)))):
            indices = np.flatnonzero(available)
            i = int(indices[np.argmin(loss(logits[None, :] + expected[indices]))])
            selected.append(i)
            available[i] = False
            logits = logits + expected[i]
        remaining = np.flatnonzero(available)
        tail = remaining[np.argsort(loss(logits[None, :] + expected[remaining]), kind="stable")]
        return np.concatenate((np.asarray(selected, dtype=int), tail))

    @staticmethod
    def lossFunction(y_validation, objective, temperature=0.5):
        y = np.asarray(y_validation, dtype=int)
        counts = np.bincount(y, minlength=2)
        if np.any(counts == 0):
            raise ValueError("Validation must contain both classes")
        weights = 0.5 / counts[y]
        signed = 1 - 2 * y.astype(float)

        def loss(logits):
            if objective == "cross-entropy":
                values = np.logaddexp(0.0, logits * signed)
            elif objective == "smooth-accuracy":
                values = expit(logits * signed / temperature)
            elif objective == "balanced-accuracy":
                values = ((logits > 0.0) != y).astype(float)
            else:
                raise ValueError(f"Unknown objective: {objective}")
            return np.sum(values * weights, axis=-1)
        return loss

    @staticmethod
    def prepareFeatures(X_train, X_validation):
        scaler = StandardScaler()
        X = scaler.fit_transform(X_train.T)
        X_val = scaler.transform(X_validation.T)
        X = np.column_stack([np.ones(len(X)), X])
        X_val = np.column_stack([np.ones(len(X_val)), X_val])
        R = np.eye(X.shape[1])
        R[0, 0] = 0.0
        return X, X_val, R

    @staticmethod
    def fitClassifier(X, q, R, initial):
        n = len(q)
        n1 = np.sum(q)
        n0 = n - n1
        if n1 <= 0 or n0 <= 0:
            raise ValueError("Both training classes must be present")
        w1, w0 = 0.5 * q / n1, 0.5 * (1 - q) / n0
        regularization = 1.0 / n

        def trainingObjective(theta):
            logits = X @ theta
            h = expit(logits)
            loss = np.sum(w1 * np.logaddexp(0.0, -logits) + w0 * np.logaddexp(0.0, logits))
            loss += 0.5 * regularization * theta @ R @ theta
            gradient = X.T @ (w1 * (h - 1) + w0 * h)
            gradient += regularization * (R @ theta)
            return loss, gradient

        result = minimize(trainingObjective, x0=initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 1200, "gtol": 1e-9, "ftol": 1e-12})
        if not result.success:
            raise RuntimeError(result.message)
        return result.x

    @staticmethod
    def candidateChanges(X, q, R, theta, indices, labelChanges):
        h = expit(X @ theta)
        n1 = np.sum(q)
        n0 = len(q) - n1
        w1, w0 = 0.5 * q / n1, 0.5 * (1 - q) / n0
        curvature = (w1 + w0) * h * (1 - h)
        H = X.T @ (curvature[:, None] * X)
        H += (1.0 / len(q)) * R
        H += 1e-10 * np.eye(len(theta))

        # Gradient perturbation includes the change in class normalization.
        A1 = X.T @ (q * (h - 1))
        A0 = X.T @ ((1 - q) * h)
        delta = labelChanges[indices]
        Xi, hi = X[indices], h[indices]
        newA1 = A1[None, :] + (delta * (hi - 1))[:, None] * Xi
        newA0 = A0[None, :] - (delta * hi)[:, None] * Xi
        oldGradient = 0.5 * A1 / n1 + 0.5 * A0 / n0
        newGradients = 0.5 * newA1 / (n1 + delta)[:, None] + 0.5 * newA0 / (n0 - delta)[:, None]
        return -np.linalg.solve(H, (newGradients - oldGradient[None, :]).T).T

    def iterativeJointRank(self, X_train, y_observed, X_validation, y_validation, p):
        X, X_val, R = self.prepareFeatures(X_train, X_validation)
        q = y_observed.astype(float).copy()
        labelChanges = p * (1 - 2 * y_observed)
        loss = self.lossFunction(y_validation, "smooth-accuracy", float(self.params.get("temperature", 0.5)))
        theta = self.fitClassifier(X, q, R, np.zeros(X.shape[1]))
        available = np.ones(len(q), dtype=bool)
        selected = []

        def candidateLosses(indices):
            changes = self.candidateChanges(X, q, R, theta, indices, labelChanges)
            return loss((theta[None, :] + changes) @ X_val.T)

        for _ in range(min(len(q), int(self.params.get("max_budget", 100)))):
            indices = np.flatnonzero(available)
            i = int(indices[np.argmin(candidateLosses(indices))])
            selected.append(i)
            available[i] = False
            q[i] += labelChanges[i]
            theta = self.fitClassifier(X, q, R, theta)
        remaining = np.flatnonzero(available)
        tail = remaining[np.argsort(candidateLosses(remaining), kind="stable")]
        return np.concatenate((np.asarray(selected, dtype=int), tail))

    def monteCarloIterativeJointRank(self, X_train, y_observed, X_validation, y_validation, p, seed):
        X, X_val, R = self.prepareFeatures(X_train, X_validation)
        y = np.asarray(y_observed, dtype=float)
        n = len(y)
        numSamples = int(self.params.get("num_samples", 32))
        rng = np.random.default_rng(seed)
        outcomes = rng.random((numSamples, n)) < p[None, :]
        worlds = np.tile(y, (numSamples, 1))
        labelChanges = 1 - 2 * y
        loss = self.lossFunction(y_validation, "balanced-accuracy")
        initialTheta = self.fitClassifier(X, y, R, np.zeros(X.shape[1]))
        parameters = np.tile(initialTheta, (numSamples, 1))
        selected = []
        available = np.ones(n, dtype=bool)

        def expectedCandidateGains(indices):
            gains = np.zeros(len(indices))
            for theta, q in zip(parameters, worlds):
                changes = self.candidateChanges(X, q, R, theta, indices, labelChanges)
                flippedLosses = loss((theta[None, :] + changes) @ X_val.T)
                gains += p[indices] * (loss(X_val @ theta) - flippedLosses)
            return gains / numSamples

        for step in range(min(n, int(self.params.get("max_budget", 100)))):
            indices = np.flatnonzero(available)
            i = int(indices[np.argmax(expectedCandidateGains(indices))])
            selected.append(i)
            available[i] = False
            for m in range(numSamples):
                if outcomes[m, i]:
                    worlds[m, i] = 1 - y[i]
                    parameters[m] = self.fitClassifier(X, worlds[m], R, parameters[m])
            if (step + 1) % 25 == 0:
                print(f"MC-IB-JECV: budget={step + 1}, expected_loss={np.mean(loss(parameters @ X_val.T)):.6f}", flush=True)
        remaining = np.flatnonzero(available)
        if len(remaining) == 0:
            return np.asarray(selected, dtype=int)
        tail = remaining[np.argsort(-expectedCandidateGains(remaining), kind="stable")]
        return np.concatenate((np.asarray(selected, dtype=int), tail))

    def rank(self, X_train, y_observed, X_validation, y_validation, p_oof, seed):
        method = self.params.get("score_method", "product")
        args = (X_train, y_observed, X_validation, y_validation)
        if method == "v-only":
            return self.orderByScore(self.estimateV(*args))
        p = np.clip(self.estimateBayesianP(*args), 0.0, 1.0)
        if method == "product":
            return self.orderByScore(p * self.estimateV(*args))
        if method == "joint":
            return self.jointRank(*args, p)
        if method == "iterative-joint":
            return self.iterativeJointRank(*args, p)
        if method == "mc-iterative-joint":
            return self.monteCarloIterativeJointRank(*args, p, seed)
        raise ValueError(f"Unknown score_method: {method}")

for strategy_id, description, params in [
    ("evc-bayesian", "Independent Bayesian expected correction value.", {"score_method": "product"}),
    ("evc-v-only", "Correction-value-only ablation.", {"score_method": "v-only"}),
    ("jecv-bayesian", "Joint expected logit correction.", {"score_method": "joint", "max_budget": 100}),
    ("ib-jecv-bayesian-smooth", "Iterative joint smooth balanced accuracy.",
     {"score_method": "iterative-joint", "temperature": 0.5, "max_budget": 100}),
    ("mc-ib-jecv-bayesian", "Monte Carlo iterative expected balanced accuracy.",
     {"score_method": "mc-iterative-joint", "num_samples": 32, "max_budget": 100}),
]:
    RankFactory.register(strategy_id, RankAlgo.EVC, JECVStrategy.build,
                         description=description, defaultParams=params)
