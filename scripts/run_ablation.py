from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartmotion_har.config import ExperimentConfig, update_config
from smartmotion_har.data import prepare_har_dataset
from smartmotion_har.train import fit
from smartmotion_har.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SmartMotion HAR ablations")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.json"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "runs" / "ablations"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = ExperimentConfig.from_json(args.config)
    bundle = prepare_har_dataset(
        data_dir=args.data_dir,
        download=args.download,
        val_ratio=base_config.val_ratio,
        seed=base_config.seed,
    )

    modes = ["full", "no_ae", "no_bigru", "no_attention", "cnn_only"]
    output_root = ensure_dir(args.output_dir)
    summary = []
    for mode in modes:
        run_dir = output_root / mode
        overrides = {"mode": mode}
        if args.epochs is not None:
            overrides["epochs"] = args.epochs
        config = update_config(base_config, **overrides)
        result = fit(config, bundle, output_dir=run_dir, device=args.device)
        summary.append(
            {
                "mode": mode,
                "test_accuracy": result["metrics"]["test_accuracy"],
                "test_macro_f1": result["metrics"]["test_macro_f1"],
                "best_val_macro_f1": result["metrics"]["best_val_macro_f1"],
                "checkpoint": result["checkpoint_path"],
            }
        )

    (output_root / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table_lines = ["mode,test_accuracy,test_macro_f1,best_val_macro_f1,checkpoint"]
    for row in summary:
        table_lines.append(
            f"{row['mode']},{row['test_accuracy']:.4f},{row['test_macro_f1']:.4f},{row['best_val_macro_f1']:.4f},{row['checkpoint']}"
        )
    (output_root / "ablation_summary.csv").write_text("\n".join(table_lines), encoding="utf-8")
    print("Ablation summary written to", output_root / "ablation_summary.csv")


if __name__ == "__main__":
    main()
