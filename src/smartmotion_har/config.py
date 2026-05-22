from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json


@dataclass
class ExperimentConfig:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    grad_clip: float = 1.0
    noise_std: float = 0.05
    recon_weight: float = 0.3
    val_ratio: float = 0.2
    num_workers: int = 0
    dropout: float = 0.25
    gru_hidden: int = 64
    mode: str = "full"
    hidden_channels: tuple[int, int, int, int] = (32, 64, 96, 128)

    @classmethod
    def from_json(cls, path: Path | str) -> "ExperimentConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "hidden_channels" in data and isinstance(data["hidden_channels"], list):
            data["hidden_channels"] = tuple(int(x) for x in data["hidden_channels"])
        return cls(**data)

    def to_json(self, path: Path | str) -> None:
        payload = asdict(self)
        payload["hidden_channels"] = list(payload["hidden_channels"])
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def update_config(base: ExperimentConfig, **overrides) -> ExperimentConfig:
    payload = asdict(base)
    payload.update(overrides)
    if "hidden_channels" in payload and isinstance(payload["hidden_channels"], list):
        payload["hidden_channels"] = tuple(int(x) for x in payload["hidden_channels"])
    return ExperimentConfig(**payload)
