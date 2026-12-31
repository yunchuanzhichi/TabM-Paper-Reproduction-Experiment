"""Common metrics evaluated on averaged predictions from fitted models."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, r2_score, roc_auc_score


def selection_metric(task):
    return "rmse" if task == "regression" else "log_loss"


def selection_loss(task, y_true, prediction):
    """Compute the validation loss used for neural early stopping."""
    if task == "regression":
        error = np.asarray(prediction, dtype=np.float64) - y_true
        return float(np.sqrt(np.mean(error ** 2)))

    y_true = np.asarray(y_true, dtype=np.int64)
    target_probability = prediction[np.arange(len(y_true)), y_true]
    return float(-np.log(np.maximum(target_probability, 1e-15)).mean(dtype=np.float64))


def evaluate(task, y_true, prediction, n_classes):
    """Return scalar metrics; ROC-AUC is undefined if a split misses a class."""
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Evaluation prediction contains NaN or infinity.")
    if task == "regression":
        error = np.asarray(prediction, dtype=np.float64) - y_true
        return {
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))),
            "r2": float(r2_score(y_true, prediction)) if len(y_true) > 1 else None,
        }

    labels = np.arange(n_classes)
    labels_pred = prediction.argmax(axis=1)
    probabilities = np.asarray(prediction, dtype=np.float64)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    roc_auc = None
    if np.unique(y_true).size == n_classes:
        if n_classes == 2:
            roc_auc = float(roc_auc_score(y_true, probabilities[:, 1]))
        else:
            roc_auc = float(
                roc_auc_score(y_true, probabilities, labels=labels, multi_class="ovr", average="macro")
            )
    return {
        "accuracy": float(accuracy_score(y_true, labels_pred)),
        "roc_auc": roc_auc,
        "macro_f1": float(
            f1_score(y_true, labels_pred, labels=labels, average="macro", zero_division=0)
        ),
        "log_loss": float(log_loss(y_true, probabilities, labels=labels)),
    }
