"""Combine semantic entropy with token-level confidence (TrustScore)."""
import logging
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler


def token_confidence_features(token_log_likelihoods):
    """Turn a generation's token log-probs into uncertainty features.

    Higher values mean less confident. Distinct from semantic entropy:
    these look at the weakest/average token, not meaning clusters.
    """
    ll = np.asarray(token_log_likelihoods, dtype=float)
    if ll.size == 0:
        return 0.0, 0.0
    return float(-np.mean(ll)), float(-np.min(ll))


def get_trustscore(semantic_entropy, token_mean_neglog, token_min_neglog, is_false):
    """Out-of-fold logistic fusion of semantic entropy and token confidence.

    Returns a hallucination-risk score in [0, 1] for each example.
    """
    y = np.asarray(is_false, dtype=int)
    X = np.column_stack([
        np.asarray(semantic_entropy, dtype=float),
        np.asarray(token_mean_neglog, dtype=float),
        np.asarray(token_min_neglog, dtype=float),
    ])

    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        logging.warning(
            'TrustScore skipped: need both correct and incorrect answers. '
            'Got %d incorrect and %d correct.', n_pos, n_neg)
        return [float('nan')] * len(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    n_splits = max(2, min(5, n_pos, n_neg))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    proba = cross_val_predict(model, X, y, cv=cv, method='predict_proba')[:, 1]
    logging.info(
        'TrustScore fit with %d-fold CV on %d examples (%d incorrect).',
        n_splits, len(y), n_pos)
    return proba.tolist()
