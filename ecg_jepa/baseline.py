"""Supervised classification baseline: InceptionTime and ResNet1D.

Five seeds of each architecture are trained from scratch on the dataset-level
lead scale. The score used at prediction time is the mean of those ten
sigmoids. The 250 ms JEPA encoder is not part of this average.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ecg_jepa.config import Config
from ecg_jepa.data.ptbxl import SUPERCLASSES, apply_lead_scale, fit_length
from ecg_jepa.deeper import ARCHITECTURES, checkpoint_dir
from ecg_jepa.probe import macro_auc
from ecg_jepa.thresholds import SPLIT_CACHE

SEEDS = (0, 1, 2, 3, 4)
ARCHITECTURES_USED = ("inception", "resnet1d")


def results_path() -> Path:
    return Path("logs/supervised_ensemble.json")


def checkpoint_paths(root: Path | None = None) -> list[Path]:
    """The ten supervised checkpoints, inception seeds then ResNet seeds."""
    base = Path("checkpoints") if root is None else root
    paths = [checkpoint_dir(name) if root is None else base / name for name in ARCHITECTURES_USED]
    files: list[Path] = []
    missing: list[Path] = []
    for directory in paths:
        for seed in SEEDS:
            path = directory / f"seed_{seed}.pt"
            if path.is_file():
                files.append(path)
            else:
                missing.append(path)
    if missing:
        listed = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"missing supervised checkpoints: {listed}")
    return files


def load_supervised(path: Path, device: torch.device) -> tuple[torch.nn.Module, np.ndarray, np.ndarray]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    architecture = blob["architecture"]
    if architecture not in ARCHITECTURES:
        raise ValueError(f"{path} has unknown architecture {architecture}")
    model = ARCHITECTURES[architecture](
        n_leads=int(blob["n_leads"]),
        n_classes=int(blob["n_classes"]),
    )
    model.load_state_dict(blob["model"])
    model.to(device).eval()
    mean = np.asarray(blob["lead_mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(blob["lead_std"], dtype=np.float32).reshape(-1)
    return model, mean, std


def scale_recording(
    signal_mv: np.ndarray,
    lead_mean: np.ndarray,
    lead_std: np.ndarray,
    signal_length: int = 1000,
) -> torch.Tensor:
    """Millivolts `(8, time)` to one shared lead scale, shaped `(8, signal_length)`."""
    signal = np.asarray(signal_mv, dtype=np.float32)
    if signal.ndim != 2 or signal.shape[0] != len(lead_mean):
        raise ValueError(f"expected millivolts shaped ({len(lead_mean)}, time), got {tuple(signal.shape)}")
    cropped = fit_length(signal, signal_length)
    scaled = apply_lead_scale(cropped, lead_mean, lead_std)
    return torch.from_numpy(scaled)


def average_probabilities(rows: list[np.ndarray]) -> np.ndarray:
    if not rows:
        raise ValueError("ensemble needs at least one model")
    stacked = np.stack([np.asarray(row, dtype=np.float64) for row in rows], axis=0)
    if stacked.ndim != 2 or stacked.shape[1] != len(SUPERCLASSES):
        raise ValueError(f"expected probabilities shaped (models, {len(SUPERCLASSES)})")
    return stacked.mean(axis=0)


def _same_scale(reference: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray]) -> bool:
    return np.allclose(reference[0], other[0]) and np.allclose(reference[1], other[1])


@torch.no_grad()
def model_probabilities(
    model: torch.nn.Module,
    signals: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Sigmoid scores. `signals` is `(N, leads, time)` and already scaled."""
    model.eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, signals.shape[0], 64):
        batch = signals[start : start + 64].to(device, non_blocking=True)
        chunks.append(torch.sigmoid(model(batch)).cpu())
    return torch.cat(chunks).numpy()


def load_ensemble(
    device: torch.device,
    root: Path | None = None,
) -> tuple[list[torch.nn.Module], np.ndarray, np.ndarray]:
    models: list[torch.nn.Module] = []
    scale: tuple[np.ndarray, np.ndarray] | None = None
    for path in checkpoint_paths(root):
        model, mean, std = load_supervised(path, device)
        if scale is None:
            scale = (mean, std)
        elif not _same_scale(scale, (mean, std)):
            raise RuntimeError(f"{path} was trained with a different lead scale")
        models.append(model)
    if scale is None:
        raise FileNotFoundError("no supervised checkpoints")
    return models, scale[0], scale[1]


def predict_recording(
    signal_mv: np.ndarray,
    device: str | None = None,
    root: Path | None = None,
) -> dict[str, float]:
    """Mean sigmoid of the ten supervised models for one millivolt ECG."""
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, lead_mean, lead_std = load_ensemble(torch_device, root)
    scaled = scale_recording(signal_mv, lead_mean, lead_std, Config().signal_length)
    rows = [
        model_probabilities(model, scaled.unsqueeze(0), torch_device)[0]
        for model in models
    ]
    mean = average_probabilities(rows)
    return {name: float(mean[index]) for index, name in enumerate(SUPERCLASSES)}


def evaluate_ensemble(device: str | None = None) -> dict:
    """Fold-10 macro AUC of the ten-model average. The split cache is already scaled."""
    if not SPLIT_CACHE.is_file():
        raise FileNotFoundError(f"missing {SPLIT_CACHE}")
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    blob = torch.load(SPLIT_CACHE, map_location="cpu", weights_only=False)
    signals, labels = blob["splits"]["test"]
    models, _, _ = load_ensemble(torch_device)
    rows = [model_probabilities(model, signals, torch_device) for model in models]
    scores = average_probabilities_batch(rows)
    auc, per_class = macro_auc(labels.numpy(), scores)
    payload = {
        "n_models": len(models),
        "architectures": list(ARCHITECTURES_USED),
        "seeds": list(SEEDS),
        "macro_auc": float(auc),
        "per_class": {name: float(per_class[name]) for name in SUPERCLASSES},
    }
    path = results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"ensemble n={payload['n_models']} fold10 {payload['macro_auc']:.4f}",
        flush=True,
    )
    return payload


def average_probabilities_batch(rows: list[np.ndarray]) -> np.ndarray:
    """Mean over models. Each row is `(recordings, classes)`."""
    if not rows:
        raise ValueError("ensemble needs at least one model")
    stacked = np.stack([np.asarray(row, dtype=np.float64) for row in rows], axis=0)
    if stacked.ndim != 3 or stacked.shape[-1] != len(SUPERCLASSES):
        raise ValueError(f"expected scores shaped (models, recordings, {len(SUPERCLASSES)})")
    return stacked.mean(axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score the InceptionTime and ResNet ensemble on fold 10")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_ensemble(args.device)


if __name__ == "__main__":
    main()
