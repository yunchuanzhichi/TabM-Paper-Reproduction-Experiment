"""Construct the common MLP baseline, official TabM, and sklearn baselines."""

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def build_neural(model, n_features, n_outputs, k, *, width, depth, dropout):
    """Build a neural predictor. The plain MLP has no ensemble axis."""
    from torch import nn

    if model == "tabm":
        from tabm import TabM

        return TabM.make(
            arch_type="tabm",
            n_num_features=n_features,
            d_out=n_outputs,
            k=k,
            n_blocks=depth,
            d_block=width,
            dropout=dropout,
        )
    if model != "mlp":
        raise ValueError(f"Unknown neural model: {model}")

    layers = []
    in_features = n_features
    for _ in range(depth):
        layers.extend([nn.Linear(in_features, width), nn.ReLU(), nn.Dropout(dropout)])
        in_features = width
    layers.append(nn.Linear(in_features, n_outputs))
    return nn.Sequential(*layers)


def build_sklearn(model, task, seed, *, hgb_max_iter, hgb_learning_rate,
                  hgb_max_leaf_nodes, patience, min_delta):
    """Build a non-neural model with the shared validation split for HGB."""
    is_regression = task == "regression"
    if model == "constant":
        if is_regression:
            return DummyRegressor(strategy="mean")
        return DummyClassifier(strategy="prior", random_state=seed)
    if model != "hgb":
        raise ValueError(f"Unknown sklearn model: {model}")

    estimator = (
        HistGradientBoostingRegressor if is_regression else HistGradientBoostingClassifier
    )
    return estimator(
        learning_rate=hgb_learning_rate,
        max_iter=hgb_max_iter,
        max_leaf_nodes=hgb_max_leaf_nodes,
        early_stopping=True,
        validation_fraction=None,
        n_iter_no_change=patience,
        tol=min_delta,
        scoring="loss",
        random_state=seed,
    )
