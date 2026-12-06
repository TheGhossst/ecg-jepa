"""Train the two-timescale conv from scratch on dataset-level lead scale.

Folds 1–8 train. Fold 9 macro AUC chooses the epoch. Fold 10 is scored once.
No JEPA checkpoint is loaded. The locked 0.872 fine-tune is a different model
and a per-recording z-score, so this log does not subtract that number.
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
from ecg_jepa.models.dual_conv import WIDTH, DualScaleClassifier
from ecg_jepa.robustness import format_mean_std
from ecg_jepa.train import set_seed

CKPT_DIR = Path("checkpoints/dual_scale")


def results_path() -> Path:
    return Path("logs/dual_scale.json")


def load_rows() -> list[dict]:
    path = results_path()
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["seeds"]


def save_rows(rows: list[dict]) -> None:
    path = results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "n": len(rows),
        "macro": format_mean_std([row["test_auc"] for row in rows]) if rows else "",
        "input": "dataset_scale",
        "init": "scratch",
    }
    path.write_text(json.dumps({"seeds": rows, "summary": summary}, indent=2), encoding="utf-8")
    if rows:
        print(f"dual-scale n={summary['n']} macro {summary['macro']}", flush=True)


def train_one(
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    seed: int,
    device: torch.device,
    lead_scale: tuple[np.ndarray, np.ndarray],
) -> dict:
    train_x, train_y = splits["train"]
    set_seed(10_000 + seed)
    model = DualScaleClassifier(n_leads=train_x.shape[1], n_classes=train_y.shape[1], width=WIDTH)
    result = fit_selected(
        model,
        train_x,
        train_y,
        *splits["val"],
        *splits["test"],
        seed,
        device,
        label="dual-scale",
    )
    path = CKPT_DIR / f"seed_{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "width": WIDTH,
            "n_leads": int(train_x.shape[1]),
            "n_classes": int(train_y.shape[1]),
            "lead_mean": torch.from_numpy(np.asarray(lead_scale[0], dtype=np.float32)),
            "lead_std": torch.from_numpy(np.asarray(lead_scale[1], dtype=np.float32)),
            "seed": seed,
            "test_auc": result["test_auc"],
            "val_auc": result["val_auc"],
            "best_epoch": result["best_epoch"],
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


def run_dual_scale(data_dir: str, seeds: list[int], device: str | None = None) -> None:
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    signal_length = Config().signal_length
    lead_scale = fit_lead_scale(data_dir, signal_length)
    splits = load_scaled_splits(data_dir, signal_length, lead_scale)
    done = {int(row["seed"]): row for row in load_rows()}
    ordered: list[dict] = []
    for seed in seeds:
        if seed in done:
            print(f"reusing dual-scale seed {seed}", flush=True)
            ordered.append(done[seed])
            continue
        print(f"dual-scale seed {seed}", flush=True)
        row = train_one(splits, seed, torch_device, lead_scale)
        print(
            f"dual-scale seed {seed} fold9 {row['val_auc']:.4f} "
            f"fold10 {row['test_auc']:.4f} epoch {row['best_epoch']}",
            flush=True,
        )
        done[seed] = row
        ordered = [done[item] for item in seeds if item in done]
        save_rows(ordered)
    save_rows(ordered)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the two-timescale conv on dataset-level scale")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item]
    run_dual_scale(args.data_dir, seeds, args.device)


if __name__ == "__main__":
    main()
