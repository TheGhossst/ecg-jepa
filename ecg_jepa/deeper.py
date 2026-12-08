"""Train InceptionTime or the Wang ResNet on dataset-level lead scale.

Same loop as the two-timescale conv: folds 1–8, fold 9 chooses the epoch,
fold 10 is scored once, no JEPA checkpoint. The comparison is the architecture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ecg_jepa.config import Config
from ecg_jepa.dataset_scale import fit_lead_scale, load_scaled_splits
from ecg_jepa.finetune import fit_selected
from ecg_jepa.models.inception import InceptionTime
from ecg_jepa.models.resnet1d import ResNet1d
from ecg_jepa.robustness import format_mean_std
from ecg_jepa.train import set_seed

ARCHITECTURES = {
    "inception": InceptionTime,
    "resnet1d": ResNet1d,
}


def results_path(architecture: str) -> Path:
    return Path("logs") / f"{architecture}.json"


def checkpoint_dir(architecture: str) -> Path:
    return Path("checkpoints") / architecture


def load_rows(architecture: str) -> list[dict]:
    path = results_path(architecture)
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["seeds"]


def save_rows(architecture: str, rows: list[dict]) -> None:
    path = results_path(architecture)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "n": len(rows),
        "architecture": architecture,
        "macro": format_mean_std([row["test_auc"] for row in rows]) if rows else "",
        "input": "dataset_scale",
        "init": "scratch",
    }
    for name in ("NORM", "MI", "STTC", "CD", "HYP"):
        summary[name] = format_mean_std([row["per_class"][name] for row in rows]) if rows else ""
    path.write_text(json.dumps({"seeds": rows, "summary": summary}, indent=2), encoding="utf-8")
    if rows:
        print(
            f"{architecture} n={summary['n']} macro {summary['macro']} "
            f"MI {summary['MI']} STTC {summary['STTC']}",
            flush=True,
        )


def train_one(
    architecture: str,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    seed: int,
    device: torch.device,
    lead_scale: tuple[np.ndarray, np.ndarray],
) -> dict:
    train_x, train_y = splits["train"]
    set_seed(10_000 + seed)
    model = ARCHITECTURES[architecture](n_leads=train_x.shape[1], n_classes=train_y.shape[1])
    result = fit_selected(
        model,
        train_x,
        train_y,
        *splits["val"],
        *splits["test"],
        seed,
        device,
        label=architecture,
    )
    path = checkpoint_dir(architecture) / f"seed_{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": architecture,
            "model": model.state_dict(),
            "n_leads": int(train_x.shape[1]),
            "n_classes": int(train_y.shape[1]),
            "lead_mean": torch.from_numpy(np.asarray(lead_scale[0], dtype=np.float32)),
            "lead_std": torch.from_numpy(np.asarray(lead_scale[1], dtype=np.float32)),
            "seed": seed,
            "test_auc": result["test_auc"],
            "val_auc": result["val_auc"],
            "best_epoch": result["best_epoch"],
            "per_class": result["per_class"],
        },
        path,
    )
    return {
        "seed": seed,
        "ckpt": str(path),
        "test_auc": result["test_auc"],
        "val_auc": result["val_auc"],
        "best_epoch": result["best_epoch"],
        "per_class": result["per_class"],
    }


def run_deeper(architecture: str, data_dir: str, seeds: list[int], device: str | None = None) -> None:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {architecture}")
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    signal_length = Config().signal_length
    lead_scale = fit_lead_scale(data_dir, signal_length)
    splits = load_scaled_splits(data_dir, signal_length, lead_scale)
    done = {int(row["seed"]): row for row in load_rows(architecture)}
    ordered: list[dict] = []
    for seed in seeds:
        if seed in done:
            print(f"reusing {architecture} seed {seed}", flush=True)
            ordered.append(done[seed])
            continue
        print(f"{architecture} seed {seed}", flush=True)
        row = train_one(architecture, splits, seed, torch_device, lead_scale)
        print(
            f"{architecture} seed {seed} fold9 {row['val_auc']:.4f} "
            f"fold10 {row['test_auc']:.4f} epoch {row['best_epoch']} "
            f"MI {row['per_class']['MI']:.4f} STTC {row['per_class']['STTC']:.4f}",
            flush=True,
        )
        done[seed] = row
        ordered = [done[item] for item in seeds if item in done]
        save_rows(architecture, ordered)
    save_rows(architecture, ordered)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train InceptionTime or ResNet1D on dataset-level scale")
    parser.add_argument("--arch", choices=sorted(ARCHITECTURES), required=True)
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item]
    run_deeper(args.arch, args.data_dir, seeds, args.device)


if __name__ == "__main__":
    main()
