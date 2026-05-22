from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartmotion_har.data import prepare_har_dataset


def main() -> None:
    data_dir = ROOT / "data"
    bundle = prepare_har_dataset(data_dir, download=True)
    print("UCI HAR dataset prepared")
    print(f"train: {bundle.train.x.shape} | val: {bundle.val.x.shape} | test: {bundle.test.x.shape}")


if __name__ == "__main__":
    main()
