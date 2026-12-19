"""Evaluation helpers: feature extraction, weighted kNN, and Gleason-grading metrics."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    was_training = model.training
    model.eval()
    feats, labels = [], []
    for images, y in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model(images.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        labels.append(y)
    model.train(was_training)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def knn_predict(
    train_feats: torch.Tensor, train_labels: torch.Tensor, test_feats: torch.Tensor,
    n_classes: int, k: int = 20, temperature: float = 0.07,
) -> torch.Tensor:
    """Cosine-similarity weighted kNN as in DINO's evaluation."""
    train_feats = F.normalize(train_feats, dim=1)
    test_feats = F.normalize(test_feats, dim=1)
    preds = []
    for chunk in test_feats.split(1024):
        sim, idx = (chunk @ train_feats.T).topk(k, dim=1)
        weights = (sim / temperature).exp()
        votes = torch.zeros(chunk.shape[0], n_classes).scatter_add_(1, train_labels[idx], weights)
        preds.append(votes.argmax(dim=1))
    return torch.cat(preds)


def grading_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        # Classes are ordinal (NC < G3 < G4 < G5), so quadratic kappa is the standard SICAPv2 metric
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "confusion": confusion_matrix(y_true, y_pred, labels=range(4)).tolist(),
    }
