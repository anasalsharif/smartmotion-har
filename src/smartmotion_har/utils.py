from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
import json
import os
import random

import numpy as np


def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(payload, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(payload):
        payload = asdict(payload)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))
