"""Per-class thresholds from fold 9, and an average of the five conv seeds.

Each class gets its own cutoff. The cutoff is chosen on fold 9 by F1 or by
Youden's J, and fold 10 is scored once. A tie goes to the threshold closest
to 0.5, and a remaining tie goes to the higher threshold.

The ensemble is the mean of the five sigmoid outputs. Its cutoffs are chosen
on that average, still using fold 9 only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ecg_jepa.data.ptbxl import SUPERCLASSES
from ecg_jepa.models.dual_conv import DualScaleClassifier
from ecg_jepa.probe import macro_auc
from ecg_jepa.robustness import format_mean_std

OBJECTIVES = ("f1", "youden")
FIXED_THRESHOLD = 0.5
SPLIT_CACHE = Path("checkpoints/dataset_scale/splits.pt")


def results_path() -> Path:
    return Path("logs/thresholds.json")


def _counts(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    call = scores >= threshold
    truth = labels.astype(bool)
    tp = int(np.count_nonzero(call & truth))
    fp = int(np.count_nonzero(call & ~truth))
    fn = int(np.count_nonzero(~call & truth))
    tn = int(np.count_nonzero(~call & ~truth))
    return tp, fp, fn, tn


def f1_score(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def youden_j(tp: int, fp: int, fn: int, tn: int) -> float:
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return tpr + tnr - 1.0


def _objective_value(objective: str, tp: int, fp: int, fn: int, tn: int) -> float:
    if objective == "f1":
        return f1_score(tp, fp, fn)
    if objective == "youden":
        return youden_j(tp, fp, fn, tn)
    raise ValueError(f"unknown objective {objective}")


def _prefer(value: float, threshold: float, best_value: float, best_threshold: float) -> bool:
    if value > best_value + 1e-12:
        return True
    if value < best_value - 1e-12:
        return False
    distance = abs(threshold - FIXED_THRESHOLD)
    best_distance = abs(best_threshold - FIXED_THRESHOLD)
    if distance < best_distance - 1e-12:
        return True
    if distance > best_distance + 1e-12:
        return False
    return threshold > best_threshold


def best_threshold(labels: np.ndarray, scores: np.ndarray, objective: str) -> tuple[float, float]:
    """Cutoff and its fold-9 objective value. `score >= cutoff` is a positive call."""
    labels = np.asarray(labels).astype(np.int32).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must have the same length")
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("threshold selection needs both classes present")
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective}")
    candidates = list(np.unique(scores))
    candidates.append(float(np.max(scores)) + 1.0)
    best_threshold_value = candidates[0]
    best_value = -np.inf
    for threshold in candidates:
        tp, fp, fn, tn = _counts(labels, scores, float(threshold))
        value = _objective_value(objective, tp, fp, fn, tn)
        if _prefer(value, float(threshold), best_value, best_threshold_value):
            best_value = value
            best_threshold_value = float(threshold)
    return best_threshold_value, float(best_value)


def select_thresholds(labels: np.ndarray, scores: np.ndarray, objective: str) -> np.ndarray:
    """One cutoff per superclass, chosen without looking at fold 10."""
    _check_shape(labels, scores)
    chosen = [
        best_threshold(labels[:, index], scores[:, index], objective)[0]
        for index in range(labels.shape[1])
    ]
    return np.asarray(chosen, dtype=np.float64)


def _check_shape(labels: np.ndarray, scores: np.ndarray) -> None:
    if labels.shape != scores.shape or labels.ndim != 2 or labels.shape[1] != len(SUPERCLASSES):
        raise ValueError(f"expected labels and scores shaped (n, {len(SUPERCLASSES)})")


def as_cutoffs(thresholds: float | np.ndarray) -> np.ndarray:
    cutoffs = np.asarray(thresholds, dtype=np.float64)
    if cutoffs.ndim == 0:
        cutoffs = np.full(len(SUPERCLASSES), float(cutoffs))
    if cutoffs.shape != (len(SUPERCLASSES),):
        raise ValueError(f"expected one threshold per class, got {cutoffs.shape}")
    return cutoffs


def operating_point(
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: float | np.ndarray,
) -> dict[str, float | dict[str, float]]:
    """Accuracy, precision, recall, F1, and exact five-label match at per-class cutoffs."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    _check_shape(labels, scores)
    cutoffs = as_cutoffs(thresholds)
    predicted = scores >= cutoffs
    truth = labels.astype(bool)
    per_class: dict[str, dict[str, float]] = {}
    for index, name in enumerate(SUPERCLASSES):
        tp, fp, fn, tn = _counts(labels[:, index], scores[:, index], float(cutoffs[index]))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_class[name] = {
            "accuracy": (tp + tn) / (tp + tn + fp + fn),
            "precision": precision,
            "recall": recall,
            "f1": f1_score(tp, fp, fn),
        }
    return {
        "exact": float(np.all(predicted == truth, axis=1).mean()),
        "per_class": per_class,
    }


def _class_vector(point: dict, key: str) -> dict[str, float]:
    per_class = point["per_class"]
    return {name: float(per_class[name][key]) for name in SUPERCLASSES}


def score_model(model: DualScaleClassifier, signals: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, signals.shape[0], 64):
            batch = signals[start : start + 64].to(device, non_blocking=True)
            chunks.append(torch.sigmoid(model(batch)).cpu())
    return torch.cat(chunks).numpy()


def load_dual_scale(path: Path, device: torch.device) -> DualScaleClassifier:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = DualScaleClassifier(
        n_leads=int(blob["n_leads"]),
        n_classes=int(blob["n_classes"]),
        width=int(blob["width"]),
    )
    model.load_state_dict(blob["model"])
    return model.to(device)


def load_eval_splits() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not SPLIT_CACHE.is_file():
        raise FileNotFoundError(f"missing {SPLIT_CACHE}")
    blob = torch.load(SPLIT_CACHE, map_location="cpu", weights_only=False)
    val_x, val_y = blob["splits"]["val"]
    test_x, test_y = blob["splits"]["test"]
    return val_x, val_y, test_x, test_y


def _point_row(point: dict, scores: np.ndarray, labels: np.ndarray) -> dict:
    auc, per_auc = macro_auc(labels, scores)
    return {
        "exact": point["exact"],
        "macro_auc": auc,
        "auc": {name: float(per_auc[name]) for name in SUPERCLASSES},
        "accuracy": _class_vector(point, "accuracy"),
        "precision": _class_vector(point, "precision"),
        "recall": _class_vector(point, "recall"),
        "f1": _class_vector(point, "f1"),
    }


def evaluate_cutoffs(
    val_labels: np.ndarray,
    val_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    objective: str | None,
) -> dict:
    if objective is None:
        cutoffs = np.full(len(SUPERCLASSES), FIXED_THRESHOLD)
        rule = "fixed"
    else:
        cutoffs = select_thresholds(val_labels, val_scores, objective)
        rule = objective
    point = operating_point(test_labels, test_scores, cutoffs)
    return {
        "rule": rule,
        "thresholds": {name: float(cutoffs[index]) for index, name in enumerate(SUPERCLASSES)},
        "fold10": _point_row(point, test_scores, test_labels),
    }


def _mean_row(rows: list[dict], key_path: list[str]) -> str:
    values: list[float] = []
    for row in rows:
        item = row
        for key in key_path:
            item = item[key]
        values.append(float(item))
    return format_mean_std(values)


def summarize_seeds(seed_rows: list[dict]) -> dict[str, str]:
    summary = {
        "exact": _mean_row(seed_rows, ["fold10", "exact"]),
        "macro_auc": _mean_row(seed_rows, ["fold10", "macro_auc"]),
    }
    for name in SUPERCLASSES:
        summary[f"{name}_recall"] = _mean_row(seed_rows, ["fold10", "recall", name])
        summary[f"{name}_f1"] = _mean_row(seed_rows, ["fold10", "f1", name])
        summary[f"{name}_threshold"] = _mean_row(seed_rows, ["thresholds", name])
    return summary


def run_thresholds(device: str | None = None) -> dict:
    dual_log = json.loads(Path("logs/dual_scale.json").read_text(encoding="utf-8"))
    paths = [Path(row["ckpt"]) for row in dual_log["seeds"]]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing dual-scale checkpoints {missing}")
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    val_x, val_y, test_x, test_y = load_eval_splits()
    val_labels = val_y.numpy()
    test_labels = test_y.numpy()
    val_scores: list[np.ndarray] = []
    test_scores: list[np.ndarray] = []
    for path in paths:
        print(f"scoring {path}", flush=True)
        model = load_dual_scale(path, torch_device)
        val_scores.append(score_model(model, val_x, torch_device))
        test_scores.append(score_model(model, test_x, torch_device))
    rules: list[str | None] = [None, "f1", "youden"]
    per_seed: dict[str, list[dict]] = {rule or "fixed": [] for rule in rules}
    for index, path in enumerate(paths):
        seed = int(dual_log["seeds"][index]["seed"])
        for rule in rules:
            row = evaluate_cutoffs(val_labels, val_scores[index], test_labels, test_scores[index], rule)
            row["seed"] = seed
            row["ckpt"] = str(path)
            per_seed[row["rule"]].append(row)
            print(
                f"seed {seed} {row['rule']} exact {row['fold10']['exact']:.4f} "
                f"HYP recall {row['fold10']['recall']['HYP']:.4f}",
                flush=True,
            )
    ensemble_scores = {
        "val": np.mean(np.stack(val_scores, axis=0), axis=0),
        "test": np.mean(np.stack(test_scores, axis=0), axis=0),
    }
    ensemble = {
        (rule or "fixed"): evaluate_cutoffs(
            val_labels, ensemble_scores["val"], test_labels, ensemble_scores["test"], rule
        )
        for rule in rules
    }
    for rule, row in ensemble.items():
        print(
            f"ensemble {rule} exact {row['fold10']['exact']:.4f} "
            f"MI {row['fold10']['recall']['MI']:.4f} "
            f"CD {row['fold10']['recall']['CD']:.4f} "
            f"HYP {row['fold10']['recall']['HYP']:.4f}",
            flush=True,
        )
    payload = {
        "seeds": {rule: rows for rule, rows in per_seed.items()},
        "seed_summary": {rule: summarize_seeds(rows) for rule, rows in per_seed.items()},
        "ensemble": ensemble,
        "note": "Fold 9 chooses the cutoffs. Fold 10 is scored once. The ensemble is the mean of five sigmoids.",
    }
    path = results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for rule, summary in payload["seed_summary"].items():
        print(
            f"seeds {rule} exact {summary['exact']} "
            f"MI recall {summary['MI_recall']} CD recall {summary['CD_recall']} "
            f"HYP recall {summary['HYP_recall']}",
            flush=True,
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fold-9 thresholds and a five-seed probability average")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_thresholds(args.device)


if __name__ == "__main__":
    main()
