"""Pretrain with one mean and one standard deviation per lead.

Experiment B in RESEARCH.md. The statistics are fit on folds 1–8, in
millivolts, after the same crop the loader already uses, and applied to
folds 9 and 10 unchanged. Seed 0 is the screen. Seeds 1–4 are not started
here: a failed screen stops the plan.

The macro bar depends on Experiment A. A failed crop probe keeps the full
10 s probe and compares with the locked seed-0 full-record AUC. A passed
crop probe uses that same window and compares with seed 0 of Experiment A,
so the window cannot pass this screen by itself. Pure hypertrophy must be
above 0.582 either way.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ecg_jepa.config import Config
from ecg_jepa.crops import results_path as crop_results_path
from ecg_jepa.crops import (
    CROP_SAMPLES,
    EVAL_STARTS,
    crop_embeddings,
    locked_full_record,
    patch_aligned_starts,
    train_crop_head,
)
from ecg_jepa.data.ptbxl import (
    PTBXLLabeledDataset,
    SPLIT_FOLDS,
    _fold_frame,
    resolve_ptbxl_root,
)
from ecg_jepa.downstream import HEAD_BATCH, HEAD_EPOCHS, HEAD_LR, HEAD_WD, overlap_report
from ecg_jepa.hyp_voltage import PURE_HYP_N, read_millivolts
from ecg_jepa.probe import extract_features, fresh_target_encoder, load_target_encoder, train_head
from ecg_jepa.robustness import format_mean_std, sample_mean_std
from ecg_jepa.train import run

PURE_HYP_BAR = 0.582
SCALE_PATH = Path("checkpoints/dataset_scale/lead_scale.pt")
SPLIT_CACHE = Path("checkpoints/dataset_scale/splits.pt")
FAIL_TEXT = (
    "Seed 0 did not clear the screen. The per-recording z-score is not "
    "shown to be why isolated hypertrophy fails, at this encoder and this "
    "step budget. Experiment C, CroPA, and a larger encoder stay off."
)
PASS_TEXT = (
    "Seed 0 cleared both screen bars. Seeds 1–4 are the next run. "
    "Experiment C stays off until those five seeds clear the hypertrophy spread."
)


def results_path() -> Path:
    return Path("logs/dataset_scale.json")


def passes_screen(macro: float, pure_hyp: float, macro_bar: float, pure_bar: float = PURE_HYP_BAR) -> bool:
    """Macro must reach the protocol-matched bar. Pure hypertrophy must clear 0.582."""
    return macro >= macro_bar and pure_hyp > pure_bar


def fit_lead_scale(data_dir: str, signal_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-lead mean and population standard deviation on folds 1–8, in millivolts."""
    if SCALE_PATH.is_file():
        blob = torch.load(SCALE_PATH, map_location="cpu", weights_only=False)
        if int(blob["signal_length"]) == signal_length and int(blob["version"]) == 1:
            print(f"reusing {SCALE_PATH}", flush=True)
            return blob["lead_mean"].numpy(), blob["lead_std"].numpy()
    root = resolve_ptbxl_root(data_dir)
    frame = _fold_frame(root, SPLIT_FOLDS["train"])
    total = np.zeros(8, dtype=np.float64)
    total_sq = np.zeros(8, dtype=np.float64)
    count = 0
    for index, relative in enumerate(frame["filename_lr"].tolist()):
        raw = read_millivolts(root, str(relative), signal_length)
        values = raw.astype(np.float64)
        total += values.sum(axis=1)
        total_sq += np.square(values).sum(axis=1)
        count += values.shape[1]
        if index % 2000 == 0:
            print(f"lead scale {index}/{len(frame)}", flush=True)
    mean = total / count
    variance = total_sq / count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise RuntimeError("lead scale is not a finite positive standard deviation")
    SCALE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 1,
            "signal_length": signal_length,
            "n_records": int(len(frame)),
            "n_samples": int(count),
            "lead_mean": torch.from_numpy(mean.astype(np.float32)),
            "lead_std": torch.from_numpy(std.astype(np.float32)),
        },
        SCALE_PATH,
    )
    print(f"lead scale records {len(frame)} std {std}", flush=True)
    return mean.astype(np.float32), std.astype(np.float32)


def load_scaled_splits(
    data_dir: str,
    signal_length: int,
    lead_scale: tuple[np.ndarray, np.ndarray],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    mean = torch.as_tensor(lead_scale[0], dtype=torch.float32)
    if SPLIT_CACHE.is_file():
        blob = torch.load(SPLIT_CACHE, map_location="cpu", weights_only=False)
        if (
            int(blob.get("signal_length", -1)) == signal_length
            and int(blob.get("version", -1)) == 1
            and torch.allclose(blob["lead_mean"], mean)
        ):
            print(f"reusing {SPLIT_CACHE}", flush=True)
            return blob["splits"]
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for split, folds in SPLIT_FOLDS.items():
        dataset = PTBXLLabeledDataset(data_dir, folds, signal_length, lead_scale)
        signals = []
        labels = []
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        for batch_signals, batch_labels in loader:
            signals.append(batch_signals)
            labels.append(batch_labels)
        splits[split] = (torch.cat(signals), torch.cat(labels))
        print(f"scaled {split} {splits[split][0].shape[0]}", flush=True)
    SPLIT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    temporary = SPLIT_CACHE.with_suffix(".tmp")
    torch.save(
        {
            "version": 1,
            "signal_length": signal_length,
            "lead_mean": mean,
            "splits": splits,
        },
        temporary,
    )
    temporary.replace(SPLIT_CACHE)
    return splits


def macro_bar() -> tuple[float, str]:
    """Protocol-matched macro threshold. Requires Experiment A's written decision."""
    path = crop_results_path()
    if not path.is_file():
        raise FileNotFoundError(f"Experiment A log is missing: {path}")
    blob = json.loads(path.read_text(encoding="utf-8"))
    decision = blob.get("decision")
    if not decision or "passed" not in decision:
        raise RuntimeError("Experiment A has no pass/fail decision yet")
    if decision["passed"]:
        seed0 = next(row for row in blob["seeds"] if int(row["seed"]) == 0)
        return float(seed0["crop_auc"]), "crop"
    return float(locked_full_record()[0]), "full"


def probe_recordings(
    ckpt: Path,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    protocol: str,
    seed: int,
    device: torch.device,
) -> dict:
    encoder, cfg = load_target_encoder(ckpt, device)
    if protocol == "full":
        loaders = {
            split: DataLoader(TensorDataset(*splits[split]), batch_size=64, shuffle=False)
            for split in ("train", "val", "test")
        }
        cached = {
            split: extract_features(encoder, loaders[split], device) for split in loaders
        }
        trained = train_head(
            *cached["train"],
            *cached["val"],
            *cached["test"],
            epochs=HEAD_EPOCHS,
            batch_size=HEAD_BATCH,
            lr=HEAD_LR,
            weight_decay=HEAD_WD,
            seed=seed,
            device=device,
        )
    elif protocol == "crop":
        train_starts = patch_aligned_starts(cfg.signal_length, cfg.patch_size, CROP_SAMPLES)
        cached = {
            "train": crop_embeddings(
                encoder, splits["train"][0], train_starts, cfg.patch_size, device
            ),
            "val": crop_embeddings(
                encoder, splits["val"][0], EVAL_STARTS, cfg.patch_size, device
            ),
            "test": crop_embeddings(
                encoder, splits["test"][0], EVAL_STARTS, cfg.patch_size, device
            ),
        }
        trained = train_crop_head(
            cached["train"],
            splits["train"][1],
            cached["val"],
            splits["val"][1],
            cached["test"],
            splits["test"][1],
            seed,
            device,
        )
    else:
        raise ValueError(f"unknown probe protocol {protocol}")
    labels = splits["test"][1].numpy()
    hyp = overlap_report(labels, trained["test_scores"])["HYP"]
    if int(hyp["n_pure"]) != PURE_HYP_N:
        raise RuntimeError(f"expected {PURE_HYP_N} pure HYP recordings, got {hyp['n_pure']}")
    return {
        "macro_auc": float(trained["test_auc"]),
        "val_auc": float(trained["val_auc"]),
        "per_class": {key: float(value) for key, value in trained["per_class"].items()},
        "pure_hyp_auc": float(hyp["pure_auc"]),
        "mixed_hyp_auc": float(hyp["mixed_auc"]),
        "n_pure": int(hyp["n_pure"]),
        "n_mixed": int(hyp["n_mixed"]),
    }


def run_screen(data_dir: str, device: str | None = None) -> dict:
    bar, protocol = macro_bar()
    cfg = Config(seed=0, ckpt_dir="checkpoints/dataset_scale/seed_0")
    lead_scale = fit_lead_scale(data_dir, cfg.signal_length)
    ckpt = Path(cfg.ckpt_dir) / "last.pt"
    if ckpt.is_file():
        print(f"reusing {ckpt}", flush=True)
    else:
        print("pretraining dataset-scale seed 0", flush=True)
        run(cfg, data_dir=data_dir, synthetic=False, device=device, lead_scale=lead_scale)
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    splits = load_scaled_splits(data_dir, cfg.signal_length, lead_scale)
    probed = probe_recordings(ckpt, splits, protocol, seed=0, device=torch_device)
    passed = passes_screen(probed["macro_auc"], probed["pure_hyp_auc"], bar)
    payload = {
        "experiment": "B",
        "seed": 0,
        "protocol": protocol,
        "macro_bar": bar,
        "pure_hyp_bar": PURE_HYP_BAR,
        "passed": passed,
        "probe": probed,
        "lead_mean": [float(value) for value in lead_scale[0]],
        "lead_std": [float(value) for value in lead_scale[1]],
        "interpretation": PASS_TEXT if passed else FAIL_TEXT,
    }
    path = results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"dataset scale macro {probed['macro_auc']:.4f} bar {bar:.4f} "
        f"pure HYP {probed['pure_hyp_auc']:.4f} bar {PURE_HYP_BAR:.3f} "
        f"passed {passed}",
        flush=True,
    )
    print(payload["interpretation"], flush=True)
    return payload


def seeds_path() -> Path:
    return Path("logs/dataset_scale_seeds.json")


def locked_pure_hyp() -> dict[int, float]:
    blob = json.loads(Path("logs/hyp_voltage.json").read_text(encoding="utf-8"))
    return {int(row["seed"]): float(row["pure_auc"]) for row in blob["embedding_pure_by_seed"]}


def _paired(deltas: list[float]) -> dict[str, object]:
    mean, std = sample_mean_std(deltas)
    return {
        "mean": mean,
        "std": std,
        "mean_std": format_mean_std(deltas),
        "paired": [round(value, 4) for value in deltas],
        "clears_spread": mean > std,
        "mean_does_not_fall": mean >= 0.0,
    }


def _load_seed_rows() -> list[dict]:
    path = seeds_path()
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("seeds", [])


def _write_seed_rows(seeds: list[dict], random_rows: list[dict], summary: dict | None) -> None:
    path = seeds_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {"experiment": "B", "protocol": "full", "seeds": seeds, "random_encoder": random_rows}
    if summary is not None:
        payload["summary"] = summary
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _screen_row() -> dict:
    blob = json.loads(results_path().read_text(encoding="utf-8"))
    if not blob.get("passed"):
        raise RuntimeError("seed 0 did not pass the screen; seeds 1–4 stay off")
    probe = blob["probe"]
    return {
        "seed": 0,
        "ckpt": "checkpoints/dataset_scale/seed_0/last.pt",
        "macro_auc": probe["macro_auc"],
        "pure_hyp_auc": probe["pure_hyp_auc"],
        "mixed_hyp_auc": probe["mixed_hyp_auc"],
        "val_auc": probe["val_auc"],
        "per_class": probe["per_class"],
    }


def _random_probe(
    cfg: Config,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    seed: int,
    device: torch.device,
) -> dict:
    encoder = fresh_target_encoder(cfg, device, seed + 1)
    loaders = {
        split: DataLoader(TensorDataset(*splits[split]), batch_size=64, shuffle=False)
        for split in ("train", "val", "test")
    }
    cached = {split: extract_features(encoder, loaders[split], device) for split in loaders}
    trained = train_head(
        *cached["train"],
        *cached["val"],
        *cached["test"],
        epochs=HEAD_EPOCHS,
        batch_size=HEAD_BATCH,
        lr=HEAD_LR,
        weight_decay=HEAD_WD,
        seed=seed,
        device=device,
    )
    hyp = overlap_report(splits["test"][1].numpy(), trained["test_scores"])["HYP"]
    if int(hyp["n_pure"]) != PURE_HYP_N:
        raise RuntimeError(f"expected {PURE_HYP_N} pure HYP recordings, got {hyp['n_pure']}")
    return {
        "seed": seed,
        "macro_auc": float(trained["test_auc"]),
        "pure_hyp_auc": float(hyp["pure_auc"]),
        "per_class": {key: float(value) for key, value in trained["per_class"].items()},
    }


def latest_epoch_checkpoint(directory: Path) -> Path | None:
    saved = sorted(directory.glob("epoch_*.pt"))
    if not saved:
        return None
    return saved[-1]


def run_followup(data_dir: str, device: str | None = None) -> dict:
    """Seeds 1–4 after a passed screen, plus a random encoder on the same scale."""
    pretrained = {int(row["seed"]): row for row in _load_seed_rows()}
    pretrained.setdefault(0, _screen_row())
    done_random = {}
    existing = seeds_path()
    if existing.is_file():
        for row in json.loads(existing.read_text(encoding="utf-8")).get("random_encoder", []):
            done_random[int(row["seed"])] = row
    cfg = Config()
    lead_scale = fit_lead_scale(data_dir, cfg.signal_length)
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    splits = load_scaled_splits(data_dir, cfg.signal_length, lead_scale)
    for seed in range(5):
        if seed not in done_random:
            print(f"random encoder on dataset scale, seed {seed}", flush=True)
            done_random[seed] = _random_probe(cfg, splits, seed, torch_device)
            _write_seed_rows(
                [pretrained[key] for key in sorted(pretrained)],
                [done_random[key] for key in sorted(done_random)],
                None,
            )
    for seed in range(1, 5):
        if seed in pretrained:
            print(f"reusing dataset-scale seed {seed}", flush=True)
            continue
        seed_cfg = Config(seed=seed, ckpt_dir=f"checkpoints/dataset_scale/seed_{seed}")
        ckpt = Path(seed_cfg.ckpt_dir) / "last.pt"
        if not ckpt.is_file():
            resume = latest_epoch_checkpoint(Path(seed_cfg.ckpt_dir))
            if resume is None:
                print(f"pretraining dataset-scale seed {seed}", flush=True)
            else:
                print(f"resuming dataset-scale seed {seed} from {resume}", flush=True)
            run(
                seed_cfg,
                data_dir=data_dir,
                synthetic=False,
                device=device,
                lead_scale=lead_scale,
                resume_from=resume,
            )
        probed = probe_recordings(ckpt, splits, "full", seed, torch_device)
        pretrained[seed] = {"seed": seed, "ckpt": str(ckpt), **probed}
        _write_seed_rows(
            [pretrained[key] for key in sorted(pretrained)],
            [done_random[key] for key in sorted(done_random)],
            None,
        )
        print(
            f"seed {seed} macro {probed['macro_auc']:.4f} pure HYP {probed['pure_hyp_auc']:.4f}",
            flush=True,
        )
    locked_macro = locked_full_record()
    locked_pure = locked_pure_hyp()
    order = [pretrained[seed] for seed in range(5)]
    macro_deltas = [float(order[seed]["macro_auc"] - locked_macro[seed]) for seed in range(5)]
    pure_deltas = [float(order[seed]["pure_hyp_auc"] - locked_pure[seed]) for seed in range(5)]
    summary = {
        "macro": _paired(macro_deltas),
        "pure_hyp": _paired(pure_deltas),
        "macro_mean_std": format_mean_std([float(row["macro_auc"]) for row in order]),
        "pure_hyp_mean_std": format_mean_std([float(row["pure_hyp_auc"]) for row in order]),
        "random_macro_mean_std": format_mean_std(
            [float(done_random[seed]["macro_auc"]) for seed in range(5)]
        ),
        "random_pure_hyp_mean_std": format_mean_std(
            [float(done_random[seed]["pure_hyp_auc"]) for seed in range(5)]
        ),
    }
    macro = summary["macro"]
    pure = summary["pure_hyp"]
    summary["won"] = bool(pure["clears_spread"] and macro["clears_spread"] and macro["mean_does_not_fall"])
    _write_seed_rows(order, [done_random[seed] for seed in range(5)], summary)
    print(
        f"dataset scale macro {summary['macro_mean_std']} delta {macro['mean_std']} "
        f"pure HYP {summary['pure_hyp_mean_std']} delta {pure['mean_std']} "
        f"won {summary['won']}",
        flush=True,
    )
    print(
        f"random encoder on the same scale macro {summary['random_macro_mean_std']} "
        f"pure HYP {summary['random_pure_hyp_mean_std']}",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset-scale JEPA screen on seed 0")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--follow-up",
        action="store_true",
        help="seeds 1–4 after a passed seed-0 screen",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.follow_up:
        run_followup(args.data_dir, args.device)
    else:
        run_screen(args.data_dir, args.device)


if __name__ == "__main__":
    main()
