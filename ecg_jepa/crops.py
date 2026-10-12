"""2.5 s crops on the frozen temporal encoder.

Experiment A in RESEARCH.md. The encoder weights stay frozen. The
per-recording z-score is applied to the full 10 s recording before the
crop. Training draws one patch-aligned 250-sample crop per recording each
time that recording is used. Fold 9 and fold 10 average sigmoid scores
over crops starting every 125 samples. The head hyperparameters match the
frozen probe and are not retuned after fold 10.

A pass requires both bars: the mean paired fold-10 gain over the locked
full-record probe is greater than 0.015, and greater than its sample
standard deviation. Either miss is a fail. The sentences in
`interpretation` are the ones RESEARCH.md fixes before the run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ecg_jepa.data.ptbxl import SUPERCLASSES
from ecg_jepa.downstream import HEAD_BATCH, HEAD_EPOCHS, HEAD_LR, HEAD_WD
from ecg_jepa.finetune import temporal_checkpoint
from ecg_jepa.low_label import load_splits
from ecg_jepa.probe import load_target_encoder, macro_auc
from ecg_jepa.robustness import format_mean_std, sample_mean_std
from ecg_jepa.train import learning_rate, set_seed

CROP_SAMPLES = 250
EVAL_STRIDE = 125
MACRO_BAR = 0.015
EVAL_STARTS = (0, 125, 250, 375, 500, 625, 750)
LOCKED_LOG = Path("logs/robustness_temporal.json")
PASS_TEXT = (
    "The crop window clears both bars. Later probes in this plan use it, "
    "and the full-record number stays beside the crop number. "
    "Sampling rate, attention pooling, depth, and pretraining data are unchanged, "
    "so this is not a match to Weimann. Experiment B still runs. "
    "Experiment C, CroPA, and a larger encoder stay off."
)
FAIL_TEXT = (
    "The crop window does not clear both bars. The full-record protocol stays "
    "for Experiment B. The head is not retuned. This says the 2.5 s window "
    "does not hide this frozen encoder's macro AUC. It says nothing about "
    "hypertrophy. Experiment C, CroPA, and a larger encoder stay off. "
    "Experiment B is next."
)


def results_path() -> Path:
    return Path("logs/crops.json")


def patch_aligned_starts(signal_length: int, patch_size: int, crop: int) -> tuple[int, ...]:
    """Sample starts whose crops cover whole patches and stay inside the recording."""
    if patch_size <= 0 or signal_length % patch_size != 0 or crop % patch_size != 0:
        raise ValueError("crop and signal length must be whole patches")
    if crop > signal_length or crop <= 0:
        raise ValueError(f"crop {crop} does not fit signal length {signal_length}")
    last = signal_length - crop
    return tuple(range(0, last + 1, patch_size))


def crop_decision(deltas: list[float], bar: float = MACRO_BAR) -> dict[str, float | bool]:
    """Pass only when the mean paired gain clears the fixed bar and the seed spread."""
    if len(deltas) < 2:
        raise ValueError("the crop decision needs at least two paired seeds")
    mean, std = sample_mean_std(deltas)
    above_bar = mean > bar
    above_spread = mean > std
    return {
        "mean": mean,
        "std": std,
        "above_bar": above_bar,
        "above_spread": above_spread,
        "passed": above_bar and above_spread,
    }


def locked_full_record() -> dict[int, float]:
    if not LOCKED_LOG.is_file():
        raise FileNotFoundError(f"missing locked probe log {LOCKED_LOG}")
    blob = json.loads(LOCKED_LOG.read_text(encoding="utf-8"))
    return {int(row["seed"]): float(row["pretrained_auc"]) for row in blob["seeds"]}


def load_rows() -> list[dict]:
    path = results_path()
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["seeds"]


def write_log(seeds: list[dict], decision: dict | None) -> None:
    path = results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "experiment": "A",
        "crop_samples": CROP_SAMPLES,
        "eval_starts": list(EVAL_STARTS),
        "eval_stride": EVAL_STRIDE,
        "normalization": "per-recording z-score on the full 10 s recording, then crop",
        "pooling": "mean",
        "bar": MACRO_BAR,
        "seeds": seeds,
    }
    if decision is not None:
        payload["decision"] = decision
        payload["interpretation"] = PASS_TEXT if decision["passed"] else FAIL_TEXT
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@torch.no_grad()
def crop_embeddings(
    encoder: torch.nn.Module,
    signals: torch.Tensor,
    starts: tuple[int, ...],
    patch_size: int,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Mean-pooled embeddings, shaped (recordings, starts, dim)."""
    if signals.shape[-1] < CROP_SAMPLES:
        raise ValueError(f"signal length {signals.shape[-1]} is shorter than {CROP_SAMPLES}")
    dim = int(encoder.norm.normalized_shape[0])
    out = torch.empty(signals.shape[0], len(starts), dim)
    for start_index, start in enumerate(starts):
        offset = start // patch_size
        rows: list[torch.Tensor] = []
        for batch_start in range(0, signals.shape[0], batch_size):
            batch = signals[batch_start : batch_start + batch_size, :, start : start + CROP_SAMPLES]
            tokens = encoder(batch.to(device, non_blocking=True), patch_offset=offset)
            rows.append(tokens.mean(dim=1).cpu())
        out[:, start_index] = torch.cat(rows)
        print(f"crop start {start} embeddings {signals.shape[0]}", flush=True)
    return out


def sigmoid_mean(head: nn.Module, embeddings: torch.Tensor) -> torch.Tensor:
    """Average sigmoid scores across crops. `embeddings` is (N, crops, dim)."""
    recordings, crops, dim = embeddings.shape
    flat = embeddings.reshape(recordings * crops, dim)
    scores = torch.sigmoid(head(flat)).reshape(recordings, crops, -1)
    return scores.mean(dim=1)


def train_crop_head(
    train_emb: torch.Tensor,
    train_y: torch.Tensor,
    val_emb: torch.Tensor,
    val_y: torch.Tensor,
    test_emb: torch.Tensor,
    test_y: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict:
    """One random training crop per recording per epoch. Val and test use every eval crop."""
    set_seed(seed)
    head = nn.Linear(train_emb.shape[-1], train_y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=HEAD_WD)
    loss_fn = nn.BCEWithLogitsLoss()
    recordings = train_emb.shape[0]
    steps_per_epoch = max(1, (recordings + HEAD_BATCH - 1) // HEAD_BATCH)
    total_steps = HEAD_EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch
    train_emb = train_emb.to(device)
    val_emb = val_emb.to(device)
    test_emb = test_emb.to(device)
    best_val = -1.0
    best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    step = 0
    n_starts = train_emb.shape[1]
    for epoch in range(HEAD_EPOCHS):
        head.train()
        order = torch.randperm(recordings)
        chosen = torch.randint(0, n_starts, (recordings,))
        for batch_start in range(0, recordings, HEAD_BATCH):
            index = order[batch_start : batch_start + HEAD_BATCH]
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps, warmup_steps, HEAD_LR)
            optimizer.zero_grad(set_to_none=True)
            features = train_emb[index, chosen[index]]
            loss = loss_fn(head(features), train_y[index].to(device))
            loss.backward()
            optimizer.step()
            step += 1
        head.eval()
        with torch.no_grad():
            val_scores = sigmoid_mean(head, val_emb).cpu().numpy()
        val_auc, _ = macro_auc(val_y.numpy(), val_scores)
        if val_auc > best_val:
            best_val = val_auc
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        print(f"crop probe epoch {epoch} val_auc {val_auc:.4f}", flush=True)
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        test_scores = sigmoid_mean(head, test_emb).cpu().numpy()
    test_auc, per_class = macro_auc(test_y.numpy(), test_scores)
    return {
        "val_auc": float(best_val),
        "test_auc": float(test_auc),
        "per_class": {key: float(value) for key, value in per_class.items()},
        "test_scores": test_scores,
    }


def run_crops(data_dir: str, seeds: list[int], device: str | None = None) -> dict:
    locked = locked_full_record()
    missing = [seed for seed in seeds if seed not in locked]
    if missing:
        raise RuntimeError(f"locked full-record probe has no seeds {missing}")
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    done = {int(row["seed"]): row for row in load_rows()}
    splits = None
    train_starts: tuple[int, ...] | None = None
    ordered: list[dict] = []
    for seed in seeds:
        if seed in done:
            print(f"reusing crop seed {seed}", flush=True)
            ordered.append(done[seed])
            continue
        ckpt = temporal_checkpoint(seed)
        if not ckpt.is_file():
            raise FileNotFoundError(f"missing temporal checkpoint {ckpt}")
        encoder, cfg = load_target_encoder(ckpt, torch_device)
        if cfg.signal_length != 1000 or cfg.patch_size != 25:
            raise RuntimeError(
                f"seed {seed} is {cfg.signal_length} samples with patch {cfg.patch_size}; "
                "Experiment A is fixed at 1000 and 25"
            )
        if splits is None:
            splits = load_splits(data_dir, cfg.signal_length)
            train_starts = patch_aligned_starts(cfg.signal_length, cfg.patch_size, CROP_SAMPLES)
            for start in EVAL_STARTS:
                if start not in train_starts:
                    raise RuntimeError(f"eval start {start} is not a patch-aligned training crop")
        assert splits is not None and train_starts is not None
        print(f"crop probe seed {seed} {ckpt}", flush=True)
        cached = {}
        for split, starts in (
            ("train", train_starts),
            ("val", EVAL_STARTS),
            ("test", EVAL_STARTS),
        ):
            signals, _labels = splits[split]
            cached[split] = crop_embeddings(
                encoder, signals, starts, cfg.patch_size, torch_device
            )
        result = train_crop_head(
            cached["train"],
            splits["train"][1],
            cached["val"],
            splits["val"][1],
            cached["test"],
            splits["test"][1],
            seed,
            torch_device,
        )
        delta = float(result["test_auc"] - locked[seed])
        row = {
            "seed": seed,
            "ckpt": str(ckpt),
            "crop_auc": result["test_auc"],
            "full_record_auc": locked[seed],
            "delta": delta,
            "val_auc": result["val_auc"],
            "per_class": result["per_class"],
        }
        done[seed] = row
        ordered.append(row)
        print(
            f"seed {seed} crop {result['test_auc']:.4f} "
            f"full {locked[seed]:.4f} delta {delta:+.4f}",
            flush=True,
        )
        write_log(ordered, None)
        del encoder
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()
    decision = None
    if set(seeds) >= {0, 1, 2, 3, 4}:
        by_seed = {int(row["seed"]): row for row in ordered}
        deltas = [float(by_seed[seed]["delta"]) for seed in range(5)]
        decision = crop_decision(deltas)
        decision["mean_std"] = format_mean_std(deltas)
        decision["paired"] = [round(value, 4) for value in deltas]
        decision["crop"] = format_mean_std([float(by_seed[seed]["crop_auc"]) for seed in range(5)])
        decision["full_record"] = format_mean_std(
            [float(by_seed[seed]["full_record_auc"]) for seed in range(5)]
        )
        write_log([by_seed[seed] for seed in range(5)], decision)
        text = PASS_TEXT if decision["passed"] else FAIL_TEXT
        print(
            f"crop {decision['crop']} full {decision['full_record']} "
            f"delta {decision['mean_std']} passed {decision['passed']}",
            flush=True,
        )
        print(text, flush=True)
    return {"seeds": ordered, "decision": decision}


def parse_seeds(text: str) -> list[int]:
    seeds = [int(part) for part in text.split(",") if part]
    if not seeds:
        raise ValueError("pass at least one seed")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen temporal probe on 2.5 s crops")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_crops(args.data_dir, parse_seeds(args.seeds), args.device)


if __name__ == "__main__":
    main()
