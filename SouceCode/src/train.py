"""Train and evaluate one configured experiment on the shared data split."""

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import csv
import math

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .efficiency import PeakRSS, measure_inference
from .evaluate import evaluate, selection_loss, selection_metric
from .models import build_neural, build_sklearn


@dataclass(frozen=True)
class RunOptions:
    epochs: int = 50
    patience: int = 8
    batch_size: int = 1024
    eval_batch_size: int = 4096
    width: int = 128
    depth: int = 2
    dropout: float = 0.1
    lr: float = 0.002
    weight_decay: float = 0.0003
    min_delta: float = 1e-5
    threads: int = 1
    hgb_max_iter: int = 200
    hgb_learning_rate: float = 0.1
    hgb_max_leaf_nodes: int = 31
    inference_repeats: int = 3

    def __post_init__(self):
        positive_integers = (
            "epochs", "patience", "batch_size", "eval_batch_size", "width",
            "depth", "threads", "hgb_max_iter", "hgb_max_leaf_nodes", "inference_repeats",
        )
        for name in positive_integers:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("dropout", "lr", "weight_decay", "min_delta", "hgb_learning_rate"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.lr <= 0 or self.hgb_learning_rate <= 0:
            raise ValueError("learning rates must be positive")
        if self.min_delta < 0 or self.weight_decay < 0:
            raise ValueError("min_delta and weight_decay must be nonnegative")
        if self.hgb_max_leaf_nodes < 2:
            raise ValueError("hgb_max_leaf_nodes must be at least 2")


def _member_logits(estimator, x):
    logits = estimator(x)
    # nn.Sequential produces (batch, outputs); official TabM retains k even for k=1.
    return logits[:, None, :] if logits.ndim == 2 else logits


def _training_loss(torch, logits, target, is_regression):
    member_targets = target[:, None].expand(-1, logits.shape[1])
    if is_regression:
        return torch.nn.functional.mse_loss(logits[:, :, 0], member_targets)
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), member_targets.reshape(-1)
    )


def _neural_members(torch, estimators, x, device, batch_size, y_mean, y_scale, task):
    for estimator in estimators:
        estimator.eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start:start + batch_size], device=device)
            logits = [_member_logits(estimator, batch) for estimator in estimators]
            joined = logits[0] if len(logits) == 1 else torch.cat(logits, dim=1)
            if task == "regression":
                members = joined[:, :, 0] * y_scale + y_mean
            else:
                members = joined.softmax(dim=-1)
            batches.append(members.cpu().numpy())
    return np.concatenate(batches, axis=0)


def _fit_neural_member(torch, data, options, device, model, k, seed,
                       x_train, y_train, x_val, y_mean, y_scale, history, member):
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    estimator = build_neural(
        model, x_train.shape[1], data.n_classes or 1, k,
        width=options.width, depth=options.depth, dropout=options.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        estimator.parameters(), lr=options.lr, weight_decay=options.weight_decay
    )
    is_regression = data.task == "regression"
    best_score = math.inf
    patience_reference = math.inf
    patience_epoch = 0
    best_epoch = 0
    best_state = None

    for epoch in range(1, options.epochs + 1):
        start = perf_counter()
        estimator.train()
        order = torch.randperm(len(x_train), generator=generator, device=device)
        running_loss = torch.zeros((), device=device)
        for indices in order.split(options.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = _training_loss(
                torch, _member_logits(estimator, x_train[indices]),
                y_train[indices], is_regression,
            )
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * len(indices)

        val_members = _neural_members(
            torch, [estimator], x_val, device, options.eval_batch_size,
            y_mean, y_scale, data.task,
        )
        train_loss = running_loss.item() / len(x_train)
        score = selection_loss(data.task, data.y_val, val_members.mean(axis=1))
        if not math.isfinite(score) or not math.isfinite(train_loss):
            raise FloatingPointError(f"Nonfinite neural loss at epoch {epoch}")
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: parameter.detach().to("cpu", copy=True)
                for name, parameter in estimator.state_dict().items()
            }
        if score < patience_reference - options.min_delta:
            patience_reference = score
            patience_epoch = epoch
        history(epoch, member, train_loss, score, perf_counter() - start)
        if epoch - patience_epoch >= options.patience:
            break
    estimator.load_state_dict(best_state)
    return estimator, best_epoch, epoch


def _fit_neural(torch, data, options, device, model, k, seed, history):
    is_regression = data.task == "regression"
    # Regression target normalization is fitted on training labels only.
    y_mean = float(np.mean(data.y_train, dtype=np.float64)) if is_regression else 0.0
    y_scale = float(np.std(data.y_train, dtype=np.float64)) if is_regression else 1.0
    if y_scale == 0:
        y_scale = 1.0

    x_train = torch.as_tensor(data.x_train, dtype=torch.float32, device=device)
    x_val = torch.as_tensor(data.x_val, dtype=torch.float32, device=device)
    y_dtype = torch.float32 if is_regression else torch.long
    target = (data.y_train - y_mean) / y_scale if is_regression else data.y_train
    y_train = torch.as_tensor(target, dtype=y_dtype, device=device)
    independent = model == "mlp_ensemble"
    neural_model = "mlp" if independent else model
    model_count = k if independent else 1
    internal_k = k if model == "tabm" else 1
    fitted = [
        _fit_neural_member(
            torch, data, options, device, neural_model, internal_k,
            (seed + member) % (2 ** 32), x_train, y_train, x_val, y_mean, y_scale,
            history, member + 1 if independent else 0,
        )
        for member in range(model_count)
    ]
    estimators, best_epochs, epochs = zip(*fitted)
    param_count = sum(
        variable.numel() for estimator in estimators
        for variable in estimator.parameters() if variable.requires_grad
    )
    result = {
        "n_parameters": param_count,
        "best_epoch": best_epochs[0] if model_count == 1 else None,
        "n_epochs": sum(epochs),
        "fit_iterations": None,
    }

    def predict_members(x):
        return _neural_members(
            torch, estimators, x, device, options.eval_batch_size,
            y_mean, y_scale, data.task,
        )

    def save_checkpoint(path):
        torch.save({
            "model": model,
            "k": k,
            "task": data.task,
            "seed": seed,
            "n_features": data.x_train.shape[1],
            "n_outputs": data.n_classes or 1,
            "options": asdict(options),
            "target_mean": y_mean,
            "target_scale": y_scale,
            "member_best_epochs": list(best_epochs),
            "state_dicts": [
                {name: value.detach().cpu() for name, value in estimator.state_dict().items()}
                for estimator in estimators
            ],
        }, path)

    return predict_members, save_checkpoint, result


def _fit_sklearn(data, options, model, seed, history):
    estimator = build_sklearn(
        model, data.task, seed,
        hgb_max_iter=options.hgb_max_iter,
        hgb_learning_rate=options.hgb_learning_rate,
        hgb_max_leaf_nodes=options.hgb_max_leaf_nodes,
        patience=options.patience,
        min_delta=options.min_delta,
    )
    is_regression = data.task == "regression"
    best_epoch = None
    fit_iterations = None
    if model == "hgb":
        estimator.fit(data.x_train, data.y_train, X_val=data.x_val, y_val=data.y_val)
        fit_iterations = int(estimator.n_iter_)
        train_history = -estimator.train_score_[1:]
        val_history = -estimator.validation_score_[1:]
        if is_regression:
            # Half squared error is the tree objective for squared_error loss.
            val_history = np.sqrt(2 * np.maximum(val_history, 0))
        for epoch, (train_loss, score) in enumerate(zip(train_history, val_history), start=1):
            history(epoch, 0, float(train_loss), float(score), None)
        best_epoch = int(np.argmin(val_history)) + 1
        if best_epoch != fit_iterations:
            # Use the common validation set to select the retained tree iteration.
            estimator.set_params(max_iter=best_epoch, early_stopping=False)
            estimator.fit(data.x_train, data.y_train)
    else:
        estimator.fit(data.x_train, data.y_train)

    def predict_members(x):
        if is_regression:
            return estimator.predict(x)[:, None]
        return estimator.predict_proba(x)[:, None, :]

    def save_checkpoint(path):
        joblib.dump(estimator, path)

    result = {
        "n_parameters": None,
        "best_epoch": best_epoch,
        "n_epochs": None,
        "fit_iterations": fit_iterations,
    }
    return predict_members, save_checkpoint, result


def train_run(data, model: str, k: int, seed: int, options: dict, device: str,
              out_dir: Path) -> dict:
    """Run a single experiment and write its history, checkpoint, and test predictions."""
    if model not in {"mlp", "hgb", "tabm", "constant", "mlp_ensemble"}:
        raise ValueError(f"Unknown model: {model}")
    if type(k) is not int or k < 1 or (model in {"hgb", "mlp", "constant"} and k != 1):
        raise ValueError(f"Invalid member count k={k} for {model}")
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("The run seed must be an integer in [0, 2**32).")
    options = RunOptions(**options)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    neural = model in {"mlp", "tabm", "mlp_ensemble"}
    torch = None
    run_device = "cpu"
    if neural:
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        run_device = torch.device(device)
        if run_device.type not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {run_device}")
        if run_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"{run_device} requested but PyTorch CUDA is unavailable.")
        torch.set_num_threads(options.threads)
    cuda = neural and run_device.type == "cuda"

    history_path = out_dir / "history.csv"
    columns = ("epoch", "member", "train_loss", "val_metric", "metric_name", "epoch_seconds")
    with threadpool_limits(limits=options.threads), PeakRSS() as memory, history_path.open(
        "w", newline="", encoding="utf-8"
    ) as history_file:
        writer = csv.writer(history_file)
        writer.writerow(columns)
        metric = selection_metric(data.task)

        def record_epoch(epoch, member, train_loss, score, epoch_seconds):
            writer.writerow((epoch, member, train_loss, score, metric, epoch_seconds))
            history_file.flush()

        if cuda:
            torch.cuda.synchronize(run_device)
            torch.cuda.reset_peak_memory_stats(run_device)
        start = perf_counter()
        if neural:
            predict_members, save_checkpoint, result = _fit_neural(
                torch, data, options, run_device, model, k, seed, record_epoch,
            )
        else:
            predict_members, save_checkpoint, result = _fit_sklearn(
                data, options, model, seed, record_epoch,
            )
        if cuda:
            torch.cuda.synchronize(run_device)
        train_seconds = perf_counter() - start
        val_prediction = predict_members(data.x_val).mean(axis=1)

        def test_predict():
            members = predict_members(data.x_test)
            return members.mean(axis=1), members

        (test_prediction, test_members), inference_seconds = measure_inference(
            test_predict, options.inference_repeats
        )
        peak_cuda_mb = torch.cuda.max_memory_allocated(run_device) / 2 ** 20 if cuda else None

    val_metrics = evaluate(data.task, data.y_val, val_prediction, data.n_classes)
    test_metrics = evaluate(data.task, data.y_test, test_prediction, data.n_classes)
    checkpoint = out_dir / ("checkpoint.pt" if neural else "checkpoint.joblib")
    save_checkpoint(checkpoint)
    np.savez_compressed(
        out_dir / "predictions.npz",
        test_indices=data.idx_test,
        y_true=data.y_test,
        prediction=test_prediction,
        member_predictions=test_members,
    )
    result.update({
        "device": str(run_device),
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "inference_ms_per_sample": inference_seconds * 1000 / len(data.y_test),
        "peak_rss_mb": memory.peak_mb,
        "peak_cuda_allocated_mb": peak_cuda_mb,
        "checkpoint_bytes": checkpoint.stat().st_size,
        **{f"val_{key}": value for key, value in val_metrics.items()},
        **{f"test_{key}": value for key, value in test_metrics.items()},
    })
    return result
