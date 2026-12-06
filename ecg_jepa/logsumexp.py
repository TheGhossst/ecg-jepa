"""Fine-tune with a log-sum-exp over token logits.

The head scores every 250 ms token. The recording logit is the log-sum-exp
over time, so one local patch can mark a class positive. Inputs use the
dataset-level lead scale. The temporal checkpoint still loads because the
patch size stays 25. The from-scratch run uses the same pool and the same
scaled inputs. Fold 9 chooses the epoch. Fold 10 is scored once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ecg_jepa.dataset_scale import fit_lead_scale, load_scaled_splits
from ecg_jepa.finetune import finetune_split, temporal_checkpoint
from ecg_jepa.probe import fresh_target_encoder, load_target_encoder
from ecg_jepa.robustness import format_mean_std


def results_path() -> Path:
    return Path("logs/logsumexp.json")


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
        "pool": "logsumexp",
        "input": "dataset_scale",
        "pretrained": format_mean_std([row["pretrained_auc"] for row in rows]) if rows else "",
        "scratch": format_mean_std([row["scratch_auc"] for row in rows]) if rows else "",
        "delta": format_mean_std([row["delta"] for row in rows]) if rows else "",
    }
    path.write_text(json.dumps({"seeds": rows, "summary": summary}, indent=2), encoding="utf-8")
    if rows:
        print(
            f"logsumexp n={summary['n']} pretrained {summary['pretrained']} "
            f"scratch {summary['scratch']} delta {summary['delta']}",
            flush=True,
        )


def run_logsumexp(data_dir: str, seeds: list[int], device: str | None = None) -> None:
    missing = [seed for seed in seeds if not temporal_checkpoint(seed).is_file()]
    if missing:
        raise FileNotFoundError(f"missing temporal checkpoints for seeds {missing}")
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _, cfg = load_target_encoder(temporal_checkpoint(seeds[0]), torch.device("cpu"))
    lead_scale = fit_lead_scale(data_dir, cfg.signal_length)
    splits = load_scaled_splits(data_dir, cfg.signal_length, lead_scale)
    done = {int(row["seed"]): row for row in load_rows()}
    ordered: list[dict] = []
    for seed in seeds:
        if seed in done:
            print(f"reusing logsumexp seed {seed}", flush=True)
            ordered.append(done[seed])
            continue
        ckpt = temporal_checkpoint(seed)
        print(f"logsumexp pretrained seed {seed} from {ckpt}", flush=True)
        encoder, cfg = load_target_encoder(ckpt, torch_device)
        pretrained = finetune_split(
            encoder,
            *splits["train"],
            *splits["val"],
            *splits["test"],
            seed,
            torch_device,
            pool="logsumexp",
            label="logsumexp",
        )
        print(
            f"pretrained seed {seed} fold9 {pretrained['val_auc']:.4f} "
            f"fold10 {pretrained['test_auc']:.4f} epoch {pretrained['best_epoch']}",
            flush=True,
        )
        print(f"logsumexp scratch seed {seed}", flush=True)
        scratch_encoder = fresh_target_encoder(cfg, torch_device, seed)
        scratch = finetune_split(
            scratch_encoder,
            *splits["train"],
            *splits["val"],
            *splits["test"],
            seed,
            torch_device,
            pool="logsumexp",
            label="logsumexp-scratch",
        )
        print(
            f"scratch seed {seed} fold9 {scratch['val_auc']:.4f} "
            f"fold10 {scratch['test_auc']:.4f} epoch {scratch['best_epoch']}",
            flush=True,
        )
        row = {
            "seed": seed,
            "ckpt": str(ckpt),
            "pool": "logsumexp",
            "input": "dataset_scale",
            "pretrained_auc": pretrained["test_auc"],
            "scratch_auc": scratch["test_auc"],
            "delta": pretrained["test_auc"] - scratch["test_auc"],
            "pretrained_val_auc": pretrained["val_auc"],
            "scratch_val_auc": scratch["val_auc"],
            "pretrained_best_epoch": pretrained["best_epoch"],
            "scratch_best_epoch": scratch["best_epoch"],
            "pretrained_per_class": pretrained["per_class"],
            "scratch_per_class": scratch["per_class"],
        }
        done[seed] = row
        ordered = [done[item] for item in seeds if item in done]
        save_rows(ordered)
    save_rows(ordered)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune with log-sum-exp over token logits")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item]
    run_logsumexp(args.data_dir, seeds, args.device)


if __name__ == "__main__":
    main()
