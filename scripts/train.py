from __future__ import annotations

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartmotion_har.config import ExperimentConfig, update_config
from smartmotion_har.data import prepare_har_dataset
from smartmotion_har.train import fit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SmartMotion HAR")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.json"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "runs" / "full"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--mode", type=str, default=None, choices=["full", "no_ae", "no_bigru", "no_attention", "cnn_only"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    overrides = {}
    if args.mode is not None:
        overrides["mode"] = args.mode
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        overrides["learning_rate"] = args.learning_rate
    if args.weight_decay is not None:
        overrides["weight_decay"] = args.weight_decay
    if args.patience is not None:
        overrides["patience"] = args.patience
    config = update_config(config, **overrides)

    bundle = prepare_har_dataset(
        data_dir=args.data_dir,
        download=args.download,
        val_ratio=config.val_ratio,
        seed=config.seed,
    )
    result = fit(config, bundle, output_dir=args.output_dir, device=args.device)
    print(result["metrics"])


if __name__ == "__main__":
    main()
