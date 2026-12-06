"""Frozen encoder, five class queries, dataset-level lead scale.

The encoder is the dataset-scale pretrain for that seed. Tokens stay
`(N, time, dim)`. Only the queries and the five private readouts train.
Fold 9 chooses the epoch. Fold 10 is scored once. The mean off-diagonal
cosine of the five attention maps is logged on the chosen epoch so a copied
map is visible when macro AUC moves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from ecg_jepa.dataset_scale import fit_lead_scale, load_scaled_splits
from ecg_jepa.downstream import HEAD_BATCH, HEAD_EPOCHS, HEAD_LR, HEAD_WD
from ecg_jepa.models.queries import ClassQueries
from ecg_jepa.probe import extract_tokens, load_target_encoder, macro_auc
from ecg_jepa.robustness import format_mean_std
from ecg_jepa.train import learning_rate, set_seed

CKPT_DIR = Path("checkpoints/queries")


def scale_checkpoint(seed: int) -> Path:
    return Path("checkpoints/dataset_scale") / f"seed_{seed}" / "last.pt"


def results_path() -> Path:
    return Path("logs/queries.json")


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
        "attention_off_diagonal": (
            format_mean_std([row["attention_off_diagonal"] for row in rows]) if rows else ""
        ),
        "input": "dataset_scale",
        "encoder": "frozen",
    }
    path.write_text(json.dumps({"seeds": rows, "summary": summary}, indent=2), encoding="utf-8")
    if rows:
        print(
            f"queries n={summary['n']} macro {summary['macro']} "
            f"attention off-diagonal {summary['attention_off_diagonal']}",
            flush=True,
        )


@torch.no_grad()
def score_tokens(
    model: ClassQueries,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, tokens.shape[0], HEAD_BATCH):
        batch = tokens[start : start + HEAD_BATCH].to(device, non_blocking=True)
        chunks.append(torch.sigmoid(model(batch)).cpu())
    scores = torch.cat(chunks).numpy()
    return macro_auc(labels.numpy(), scores)


@torch.no_grad()
def attention_off_diagonal(model: ClassQueries, tokens: torch.Tensor, device: torch.device) -> float:
    """Mean off-diagonal cosine of the batch-averaged class attention maps."""
    model.eval()
    weights = model.attention(tokens[:HEAD_BATCH].to(device))
    mean_weights = torch.nn.functional.normalize(weights.mean(dim=0), dim=-1)
    cosine = mean_weights @ mean_weights.T
    n_classes = cosine.shape[0]
    off = (cosine.sum() - cosine.diag().sum()) / (n_classes * (n_classes - 1))
    return float(off)


def fit_queries(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    seed: int,
    device: torch.device,
    epochs: int = HEAD_EPOCHS,
) -> tuple[ClassQueries, dict]:
    set_seed(10_000 + seed)
    model = ClassQueries(train_x.shape[-1], train_y.shape[1]).to(device)
    set_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=HEAD_LR, weight_decay=HEAD_WD)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=HEAD_BATCH, shuffle=True)
    steps_per_epoch = max(1, len(loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch
    best_val = -1.0
    best_epoch = 0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    val_curve: list[float] = []
    step = 0
    for epoch in range(epochs):
        model.train()
        for tokens, target in loader:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps, warmup_steps, HEAD_LR)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(tokens.to(device, non_blocking=True)), target.to(device, non_blocking=True))
            loss.backward()
            optimizer.step()
            step += 1
        val_auc, _ = score_tokens(model, val_x, val_y, device)
        val_curve.append(val_auc)
        print(f"queries epoch {epoch} val_auc {val_auc:.4f}", flush=True)
        if val_auc > best_val:
            best_val = val_auc
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_auc, per_class = score_tokens(model, test_x, test_y, device)
    if best_epoch != int(max(range(len(val_curve)), key=val_curve.__getitem__)):
        raise RuntimeError("selected epoch is not the best fold-9 score")
    result = {
        "test_auc": float(test_auc),
        "val_auc": float(best_val),
        "best_epoch": best_epoch,
        "per_class": {key: float(value) for key, value in per_class.items()},
        "val_curve": val_curve,
        "attention_off_diagonal": attention_off_diagonal(model, val_x, device),
    }
    return model, result


def cache_tokens(
    ckpt: Path,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    encoder, _cfg = load_target_encoder(ckpt, device)
    cached: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for split in ("train", "val", "test"):
        loader = DataLoader(TensorDataset(*splits[split]), batch_size=64, shuffle=False)
        cached[split] = extract_tokens(encoder, loader, device)
        print(f"tokens {split} {tuple(cached[split][0].shape)}", flush=True)
    return cached


def run_queries(data_dir: str, seeds: list[int], device: str | None = None) -> None:
    missing = [seed for seed in seeds if not scale_checkpoint(seed).is_file()]
    if missing:
        raise FileNotFoundError(
            "missing dataset-scale checkpoints for seeds "
            f"{missing}. Queries read those encoders, not the z-scored temporal run."
        )
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _, cfg = load_target_encoder(scale_checkpoint(seeds[0]), torch.device("cpu"))
    lead_scale = fit_lead_scale(data_dir, cfg.signal_length)
    splits = load_scaled_splits(data_dir, cfg.signal_length, lead_scale)
    done = {int(row["seed"]): row for row in load_rows()}
    ordered: list[dict] = []
    for seed in seeds:
        if seed in done:
            print(f"reusing queries seed {seed}", flush=True)
            ordered.append(done[seed])
            continue
        ckpt = scale_checkpoint(seed)
        print(f"queries seed {seed} from {ckpt}", flush=True)
        cached = cache_tokens(ckpt, splits, torch_device)
        model, result = fit_queries(*cached["train"], *cached["val"], *cached["test"], seed, torch_device)
        path = CKPT_DIR / f"seed_{seed}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "queries": model.state_dict(),
                "dim": model.dim,
                "n_classes": model.n_classes,
                "encoder": str(ckpt),
                "seed": seed,
            },
            path,
        )
        row = {
            "seed": seed,
            "ckpt": str(path),
            "encoder": str(ckpt),
            "test_auc": result["test_auc"],
            "val_auc": result["val_auc"],
            "best_epoch": result["best_epoch"],
            "per_class": result["per_class"],
            "attention_off_diagonal": result["attention_off_diagonal"],
        }
        print(
            f"queries seed {seed} fold9 {row['val_auc']:.4f} fold10 {row['test_auc']:.4f} "
            f"epoch {row['best_epoch']} attention off-diagonal {row['attention_off_diagonal']:.3f}",
            flush=True,
        )
        done[seed] = row
        ordered = [done[item] for item in seeds if item in done]
        save_rows(ordered)
    save_rows(ordered)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train five class queries on a frozen dataset-scale encoder")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item]
    run_queries(args.data_dir, seeds, args.device)


if __name__ == "__main__":
    main()
