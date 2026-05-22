from __future__ import annotations

from pathlib import Path
import argparse
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartmotion_har.config import ExperimentConfig
from smartmotion_har.data import CLASS_NAMES, prepare_har_dataset
from smartmotion_har.metrics import (
    accuracy_score,
    classification_summary,
    confusion_matrix,
    macro_f1_score,
)
from smartmotion_har.models import SmartMotionHARModel
from smartmotion_har.plotting import plot_confusion_matrix
from smartmotion_har.torch_data import make_dataloaders
from smartmotion_har.train import run_epoch
from smartmotion_har.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SmartMotion HAR")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.json"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "runs" / "eval"))
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    bundle = prepare_har_dataset(args.data_dir, download=args.download, val_ratio=config.val_ratio, seed=config.seed)
    loaders = make_dataloaders(bundle, batch_size=config.batch_size, num_workers=config.num_workers)
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model = SmartMotionHARModel(
        num_classes=len(CLASS_NAMES),
        mode=checkpoint["config"]["mode"],
        hidden_channels=tuple(checkpoint["config"]["hidden_channels"]),
        gru_hidden=checkpoint["config"]["gru_hidden"],
        dropout=checkpoint["config"]["dropout"],
    ).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    stats = run_epoch(model, loaders.test, None, torch.device(args.device), config.recon_weight, 0.0, config.grad_clip)
    matrix = confusion_matrix(stats["y_true"], stats["y_pred"], len(CLASS_NAMES))
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / "confusion_matrix.npy", matrix)
    plot_confusion_matrix(matrix, CLASS_NAMES, outdir / "confusion_matrix.png")
    metrics = {
        "accuracy": float(accuracy_score(stats["y_true"], stats["y_pred"])),
        "macro_f1": float(macro_f1_score(stats["y_true"], stats["y_pred"], len(CLASS_NAMES))),
    }
    save_json(metrics, outdir / "metrics.json")
    (outdir / "classification_report.csv").write_text(
        classification_summary(stats["y_true"], stats["y_pred"], CLASS_NAMES),
        encoding="utf-8",
    )
    print(metrics)


if __name__ == "__main__":
    main()
