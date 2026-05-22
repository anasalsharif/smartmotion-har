from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import math

import numpy as np
import torch
from torch import nn

from .config import ExperimentConfig
from .data import CLASS_NAMES, HARDatasetBundle, prepare_har_dataset
from .metrics import accuracy_score, classification_summary, confusion_matrix, macro_f1_score
from .models import ModelOutput, SmartMotionHARModel
from .plotting import plot_confusion_matrix, plot_history
from .torch_data import DataLoaders, make_dataloaders
from .utils import ensure_dir, save_json, set_seed


def add_noise(inputs: torch.Tensor, std: float) -> torch.Tensor:
    if std <= 0:
        return inputs
    return inputs + torch.randn_like(inputs) * std


def _forward_pass(model: SmartMotionHARModel, inputs: torch.Tensor) -> ModelOutput:
    return model(inputs)


def run_epoch(
    model: SmartMotionHARModel,
    loader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    recon_weight: float,
    noise_std: float,
    grad_clip: float,
) -> dict:
    is_train = optimizer is not None
    model.train(mode=is_train)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_recon = nn.MSELoss()

    total_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for batch_inputs, batch_targets in loader:
        batch_inputs = batch_inputs.to(device)
        batch_targets = batch_targets.to(device)
        noisy_inputs = add_noise(batch_inputs, noise_std if is_train else 0.0)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        outputs = _forward_pass(model, noisy_inputs)
        loss = criterion_cls(outputs.logits, batch_targets)
        if outputs.reconstruction is not None:
            loss = loss + recon_weight * criterion_recon(outputs.reconstruction.transpose(1, 2), batch_inputs)

        if is_train:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += float(loss.item()) * int(batch_targets.size(0))
        preds = outputs.logits.argmax(dim=1)
        all_targets.extend(batch_targets.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    loss_value = total_loss / max(len(y_true), 1)
    return {
        "loss": loss_value,
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": macro_f1_score(y_true, y_pred, num_classes=len(CLASS_NAMES)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def fit(
    config: ExperimentConfig,
    bundle: HARDatasetBundle,
    output_dir: Path | str,
    device: str = "cpu",
) -> dict:
    output_dir = ensure_dir(output_dir)
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    set_seed(config.seed)

    loaders: DataLoaders = make_dataloaders(
        bundle=bundle,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    model = SmartMotionHARModel(
        num_classes=len(CLASS_NAMES),
        mode=config.mode,
        hidden_channels=config.hidden_channels,
        gru_hidden=config.gru_hidden,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, config.patience // 2),
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_macro_f1": [],
        "val_macro_f1": [],
    }

    best_val_f1 = -math.inf
    best_epoch = -1
    best_path = checkpoint_dir / "best.pt"
    patience_counter = 0

    for epoch in range(1, config.epochs + 1):
        train_stats = run_epoch(
            model,
            loaders.train,
            optimizer,
            torch.device(device),
            config.recon_weight,
            config.noise_std,
            config.grad_clip,
        )
        val_stats = run_epoch(
            model,
            loaders.val,
            None,
            torch.device(device),
            config.recon_weight,
            0.0,
            config.grad_clip,
        )

        history["train_loss"].append(train_stats["loss"])
        history["val_loss"].append(val_stats["loss"])
        history["train_acc"].append(train_stats["acc"])
        history["val_acc"].append(val_stats["acc"])
        history["train_macro_f1"].append(train_stats["macro_f1"])
        history["val_macro_f1"].append(val_stats["macro_f1"])

        scheduler.step(val_stats["macro_f1"])

        if val_stats["macro_f1"] > best_val_f1:
            best_val_f1 = val_stats["macro_f1"]
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "class_names": CLASS_NAMES,
                    "best_val_macro_f1": best_val_f1,
                    "best_epoch": best_epoch,
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                break

    plot_history(history, output_dir / "figures" / "training_curves.png")
    save_json(history, output_dir / "results" / "history.json")

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_stats = run_epoch(
        model,
        loaders.test,
        None,
        torch.device(device),
        config.recon_weight,
        0.0,
        config.grad_clip,
    )

    metrics = {
        "mode": config.mode,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "test_loss": float(test_stats["loss"]),
        "test_accuracy": float(test_stats["acc"]),
        "test_macro_f1": float(test_stats["macro_f1"]),
    }
    save_json(metrics, output_dir / "results" / "metrics.json")
    save_json(
        {
            "config": asdict(config),
            "metrics": metrics,
        },
        output_dir / "results" / "run_summary.json",
    )

    matrix = confusion_matrix(test_stats["y_true"], test_stats["y_pred"], len(CLASS_NAMES))
    np.save(output_dir / "results" / "confusion_matrix.npy", matrix)
    plot_confusion_matrix(matrix, CLASS_NAMES, output_dir / "figures" / "confusion_matrix.png")

    (output_dir / "results" / "classification_report.csv").write_text(
        classification_summary(test_stats["y_true"], test_stats["y_pred"], CLASS_NAMES),
        encoding="utf-8",
    )

    return {
        "config": config,
        "history": history,
        "metrics": metrics,
        "checkpoint_path": str(best_path),
    }
