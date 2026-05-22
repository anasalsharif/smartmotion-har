from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import urllib.request
import zipfile

import numpy as np


CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

SIGNAL_FILES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]

DATASET_URLS = [
    "http://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI HAR Dataset.zip",
    "http://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
]


@dataclass
class HARSplit:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray


@dataclass
class HARDatasetBundle:
    train: HARSplit
    val: HARSplit
    test: HARSplit
    mean: np.ndarray
    std: np.ndarray
    root_dir: Path


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def ensure_ucihar_dataset(data_dir: Path | str, download: bool = True) -> Path:
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "UCI HAR Dataset"
    if dataset_dir.exists():
        return dataset_dir

    archive_path = data_dir / "uci_har.zip"
    if archive_path.exists():
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(data_dir)
        return dataset_dir

    if not download:
        raise FileNotFoundError(
            f"UCI HAR dataset not found at {dataset_dir}. Run with download=True."
        )

    last_error: Exception | None = None
    for url in DATASET_URLS:
        try:
            _download_file(url, archive_path)
            break
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
    else:
        raise RuntimeError("Could not download UCI HAR dataset") from last_error

    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(data_dir)
    archive_path.unlink(missing_ok=True)
    return dataset_dir


def _load_signal_matrix(split_dir: Path, split: str) -> np.ndarray:
    channels = []
    inertial_dir = split_dir / split / "Inertial Signals"
    for name in SIGNAL_FILES:
        path = inertial_dir / f"{name}_{split}.txt"
        channel = np.loadtxt(path, dtype=np.float32)
        channels.append(channel)
    return np.stack(channels, axis=-1).astype(np.float32)


def _load_labels(split_dir: Path, split: str) -> np.ndarray:
    labels = np.loadtxt(split_dir / split / f"y_{split}.txt", dtype=np.int64)
    return labels.astype(np.int64) - 1


def _load_subjects(split_dir: Path, split: str) -> np.ndarray:
    return np.loadtxt(split_dir / split / f"subject_{split}.txt", dtype=np.int64)


def _stratified_holdout(
    x: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[HARSplit, HARSplit]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for class_id in np.unique(y):
        class_indices = np.where(y == class_id)[0].tolist()
        rng.shuffle(class_indices)
        val_count = max(1, int(round(len(class_indices) * val_ratio)))
        val_indices.extend(class_indices[:val_count])
        train_indices.extend(class_indices[val_count:])
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    train_split = HARSplit(x[train_indices], y[train_indices], subjects[train_indices])
    val_split = HARSplit(x[val_indices], y[val_indices], subjects[val_indices])
    return train_split, val_split


def _standardize(train_x: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    mean = train_x.mean(axis=(0, 1), keepdims=True)
    std = train_x.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    standardized = [(train_x - mean) / std]
    for arr in others:
        standardized.append((arr - mean) / std)
    return tuple(standardized)


def prepare_har_dataset(
    data_dir: Path | str,
    download: bool = True,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> HARDatasetBundle:
    root_dir = ensure_ucihar_dataset(Path(data_dir), download=download)

    train_x = _load_signal_matrix(root_dir, "train")
    train_y = _load_labels(root_dir, "train")
    train_subjects = _load_subjects(root_dir, "train")

    test_x = _load_signal_matrix(root_dir, "test")
    test_y = _load_labels(root_dir, "test")
    test_subjects = _load_subjects(root_dir, "test")

    train_split_raw = HARSplit(train_x, train_y, train_subjects)
    train_split, val_split = _stratified_holdout(
        train_split_raw.x, train_split_raw.y, train_split_raw.subjects, val_ratio, seed
    )

    mean = train_split.x.mean(axis=(0, 1), keepdims=True)
    std = train_split.x.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    train_x_std, val_x_std, test_x_std = _standardize(train_split.x, val_split.x, test_x)

    train_split = HARSplit(train_x_std, train_split.y, train_split.subjects)
    val_split = HARSplit(val_x_std, val_split.y, val_split.subjects)
    test_split = HARSplit(test_x_std, test_y, test_subjects)

    return HARDatasetBundle(
        train=train_split,
        val=val_split,
        test=test_split,
        mean=mean,
        std=std,
        root_dir=root_dir,
    )
