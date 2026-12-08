"""Fine-tune a dual-stream encoder and the same encoder from scratch.

Fold 9 chooses the epoch. Fold 10 is scored once. The comparison is
pretrained minus scratch on this stem, separately for same-stream and
cross-stream pretraining.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ecg_jepa.config import Config
from ecg_jepa.dataset_scale import fit_lead_scale, load_scaled_splits
from ecg_jepa.finetune import fit_selected
from ecg_jepa.models.dual_jepa import DualStreamEncoder
from ecg_jepa.train import set_seed

PAIRS = {
    "same": Path("checkpoints/dual_jepa_same/seed_0/last.pt"),
    "cross": Path("checkpoints/dual_jepa_cross/seed_0/last.pt"),
}


class DualHead(nn.Module):
    """Mean-pool the concatenated QRS and ST tokens, then five logits."""

    def __init__(self, encoder: DualStreamEncoder, n_classes: int):
        super().__init__()
        self.encoder = encoder
        width = encoder.norm.normalized_shape[0] * 2
        self.head = nn.Linear(width, n_classes)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(signals).mean(dim=1))


def results_path() -> Path:
    return Path("logs/dual_jepa.json")


def load_pretrained(path: Path) -> DualStreamEncoder:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**{key: value for key, value in blob["config"].items() if key in Config.__dataclass_fields__})
    encoder = DualStreamEncoder(cfg)
    encoder.load_state_dict(blob["target_encoder"])
    return encoder


def train_encoder(encoder: DualStreamEncoder, splits: dict, seed: int, device: torch.device, label: str) -> dict:
    train_x, train_y = splits["train"]
    set_seed(10_000 + seed)
    model = DualHead(encoder, train_y.shape[1])
    result = fit_selected(
        model,
        train_x,
        train_y,
        *splits["val"],
        *splits["test"],
        seed,
        device,
        label=label,
    )
    return {
        "test_auc": result["test_auc"],
        "val_auc": result["val_auc"],
        "best_epoch": result["best_epoch"],
        "per_class": result["per_class"],
    }


def run_compare(data_dir: str, device: str | None = None) -> None:
    missing = [str(path) for path in PAIRS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing dual-stream checkpoints {missing}")
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = Config()
    lead_scale = fit_lead_scale(data_dir, cfg.signal_length)
    splits = load_scaled_splits(data_dir, cfg.signal_length, lead_scale)
    print("dual scratch", flush=True)
    scratch = train_encoder(DualStreamEncoder(cfg), splits, 0, torch_device, "dual-scratch")
    print(
        f"scratch fold9 {scratch['val_auc']:.4f} fold10 {scratch['test_auc']:.4f}",
        flush=True,
    )
    rows = {"scratch": scratch}
    for name, path in PAIRS.items():
        print(f"dual pretrained {name} from {path}", flush=True)
        trained = train_encoder(load_pretrained(path), splits, 0, torch_device, f"dual-{name}")
        trained["delta"] = trained["test_auc"] - scratch["test_auc"]
        rows[name] = trained
        print(
            f"{name} fold9 {trained['val_auc']:.4f} fold10 {trained['test_auc']:.4f} "
            f"minus scratch {trained['delta']:+.4f}",
            flush=True,
        )
    out = results_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-stream JEPA versus the same stem from scratch")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run_compare(args.data_dir, args.device)


if __name__ == "__main__":
    main()
