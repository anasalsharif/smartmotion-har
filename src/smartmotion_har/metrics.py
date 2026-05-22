from __future__ import annotations

import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, pred in zip(y_true, y_pred):
        matrix[int(target), int(pred)] += 1
    return matrix


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    scores = []
    for class_id in range(num_classes):
        tp = float(np.sum((y_true == class_id) & (y_pred == class_id)))
        fp = float(np.sum((y_true != class_id) & (y_pred == class_id)))
        fn = float(np.sum((y_true == class_id) & (y_pred != class_id)))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
        scores.append(f1)
    return float(np.mean(scores))


def classification_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> str:
    lines = []
    lines.append("class,precision,recall,f1,support")
    for class_id, name in enumerate(class_names):
        tp = float(np.sum((y_true == class_id) & (y_pred == class_id)))
        fp = float(np.sum((y_true != class_id) & (y_pred == class_id)))
        fn = float(np.sum((y_true == class_id) & (y_pred != class_id)))
        support = int(np.sum(y_true == class_id))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
        lines.append(
            f"{name},{precision:.4f},{recall:.4f},{f1:.4f},{support}"
        )
    return "\n".join(lines)
