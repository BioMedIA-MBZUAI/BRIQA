from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Iterable

import monai
import numpy as np
import torch
import torch.nn as nn
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassFBetaScore,
    MulticlassPrecision,
    MulticlassRecall,
)


def set_seed(seed: int) -> None:
    print(f"Set a random seed as {seed}.")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    monai.utils.set_determinism(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_classification_metrics(probabilities, targets, num_classes: int = 3) -> Dict[str, float]:
    prob_tensor = torch.stack([p.detach().cpu() for p in probabilities])
    target_tensor = torch.stack([t.detach().cpu() for t in targets])

    true_labels = torch.argmax(target_tensor, dim=1)

    metrics = {
        "f1_weighted": MulticlassF1Score(average="weighted", num_classes=num_classes),
        "f2_weighted": MulticlassFBetaScore(average="weighted", num_classes=num_classes, beta=2.0),
        "accuracy": MulticlassAccuracy(average="weighted", num_classes=num_classes),
        "recall_weighted": MulticlassRecall(average="weighted", num_classes=num_classes),
        "precision_weighted": MulticlassPrecision(average="weighted", num_classes=num_classes),
        "f1_macro": MulticlassF1Score(average="macro", num_classes=num_classes),
        "f2_macro": MulticlassFBetaScore(average="macro", num_classes=num_classes, beta=2.0),
        "recall_macro": MulticlassRecall(average="macro", num_classes=num_classes),
        "precision_macro": MulticlassPrecision(average="macro", num_classes=num_classes),
    }

    results = {}
    for name, metric in metrics.items():
        results[name] = float(metric(prob_tensor, true_labels).item())
    return results


def extract_filenames(paths) -> list[str]:
    return [os.path.basename(path) for path in paths]


def get_score_head_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    if hasattr(model, "score_head_parameters"):
        return model.score_head_parameters()
    if isinstance(model, nn.DataParallel):
        return get_score_head_parameters(model.module)
    if hasattr(model, "score_cls_head"):
        return model.score_cls_head.parameters()
    raise AttributeError("The provided model does not expose a score classification head.")
