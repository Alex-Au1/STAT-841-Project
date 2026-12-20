
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def balanced_log_loss(y_true, probabilities):
    """
    Calculate log loss with equal weight for both classes.
    """

    eps = 1e-15
    probabilities = np.clip(probabilities, eps, 1 - eps)

    loss_0 = -np.mean(
        np.log(1 - probabilities[y_true == 0])
    )

    loss_1 = -np.mean(
        np.log(probabilities[y_true == 1])
    )

    return 0.5 * (loss_0 + loss_1)


def rank(X_train, y_observed, X_validation, y_validation, p_oof, seed):

    n = len(y_observed)

    # Step 1: Estimate probability that each observed label is wrong.
    p_wrong = np.where(
        y_observed == 1,
        1 - p_oof,
        p_oof
    )

    # Step 2: Fit the baseline classifier.
    baseline_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight='balanced',
            max_iter=1200,
            solver='lbfgs'
        )
    )

    baseline_model.fit(X_train.T, y_observed)

    baseline_probabilities = baseline_model.predict_proba(
        X_validation.T
    )[:, 1]

    baseline_loss = balanced_log_loss(
        y_validation,
        baseline_probabilities
    )

    # Step 3: Estimate the impact of flipping each label.
    scores = np.zeros(n)

    for i in range(n):

        modified_labels = y_observed.copy()
        modified_labels[i] = 1 - modified_labels[i]

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                class_weight='balanced',
                max_iter=1200,
                solver='lbfgs'
            )
        )

        model.fit(X_train.T, modified_labels)

        modified_probabilities = model.predict_proba(
            X_validation.T
        )[:, 1]

        modified_loss = balanced_log_loss(
            y_validation,
            modified_probabilities
        )

        # Positive impact means the flip improves validation loss.
        impact = baseline_loss - modified_loss

        # Expected benefit of auditing this observation.
        scores[i] = p_wrong[i] * impact

    # Step 4: Rank highest expected benefit first.
    ranking = np.argsort(-scores, kind='stable')

    return ranking
