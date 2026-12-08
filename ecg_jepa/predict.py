"""Score one ECG with the supervised ensemble.

The default is the mean sigmoid of five InceptionTime seeds and five ResNet1D
seeds. The recording is millivolts on leads I, II, V1–V6. Each model sees the
dataset-level lead scale stored in its checkpoint.

`--head` scores the older two-branch amplitude head instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ecg_jepa.amplitude import predict_scores
from ecg_jepa.baseline import predict_recording
from ecg_jepa.config import Config
from ecg_jepa.data.ptbxl import resolve_ptbxl_root
from ecg_jepa.hyp_voltage import read_millivolts


def load_recording(data_dir: str, record: str, signal_length: int) -> np.ndarray:
    root = resolve_ptbxl_root(data_dir)
    return read_millivolts(root, record, signal_length)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Five superclass scores for one ECG")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--record", default=None, help="filename_lr relative to the PTB-XL root")
    parser.add_argument("--npy", type=Path, default=None, help="millivolt array shaped (8, time)")
    parser.add_argument("--head", type=Path, default=None, help="two-branch amplitude head; skips the ensemble")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.record is None) == (args.npy is None):
        raise SystemExit("pass exactly one of --record or --npy")
    if args.head is not None:
        if not args.head.is_file():
            raise SystemExit(f"missing {args.head}")
        if args.npy is not None:
            signal = np.load(args.npy)
        else:
            blob = torch.load(args.head, map_location="cpu", weights_only=False)
            signal = load_recording(args.data_dir, args.record, int(blob["signal_length"]))
        scores = predict_scores(signal, args.head, args.device)
    else:
        if args.npy is not None:
            signal = np.load(args.npy)
        else:
            signal = load_recording(args.data_dir, args.record, Config().signal_length)
        try:
            scores = predict_recording(signal, args.device)
        except FileNotFoundError as exc:
            raise SystemExit(
                f"{exc}. Train with python -m ecg_jepa.deeper --arch inception "
                "and python -m ecg_jepa.deeper --arch resnet1d."
            ) from exc
    print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()
