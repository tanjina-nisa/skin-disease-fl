"""
Utility functions: device setup, seeding, logging, metrics, checkpointing.
"""

import os
import random
import logging
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import config


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    if config.DEVICE == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        logging.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logging.info("Using CPU")
    return device


def set_seed(seed: int = config.SEED) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(log_file: str = "train.log") -> None:
    """Configure root logger to write to file and stdout."""
    log_path = os.path.join(config.LOG_DIR, log_file)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )


def compute_metrics(labels: list, preds: list) -> dict:
    """Compute accuracy, precision, recall and F1 (macro)."""
    return {
        "accuracy":  accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall":    recall_score(labels, preds, average="macro", zero_division=0),
        "f1":        f1_score(labels, preds, average="macro", zero_division=0),
    }


def print_classification_report(labels: list, preds: list) -> None:
    """Print per-class classification report."""
    print(classification_report(
        labels, preds,
        target_names=config.DISEASE_CLASSES,
        zero_division=0
    ))


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, metrics: dict, filename: str) -> None:
    """Save model checkpoint to disk."""
    path = os.path.join(config.CHECKPOINT_DIR, filename)
    torch.save({
        "epoch":      epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics":    metrics,
    }, path)
    logging.info(f"Checkpoint saved → {path}")


def load_checkpoint(model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    filename: str,
                    device: torch.device):
    """Load checkpoint and return (model, optimizer, epoch, metrics)."""
    path = os.path.join(config.CHECKPOINT_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    logging.info(f"Checkpoint loaded ← {path}  (epoch {checkpoint['epoch']})")
    return model, optimizer, checkpoint["epoch"], checkpoint["metrics"]


def fedprox_loss(local_params, global_params, mu: float) -> torch.Tensor:
    """
    FedProx proximal penalty term:
        (mu/2) * ||w_local - w_global||^2
    """
    device = local_params[0].device
    penalty = torch.zeros((), device=device)
    for lp, gp in zip(local_params, global_params):
        penalty = penalty + (lp - gp.to(device).detach()).pow(2).sum()
    return (mu / 2.0) * penalty


def aggregate_weights(client_weights: list) -> dict:
    """
    FedAvg: average model weights across all clients.
    client_weights: list of state_dicts (one per client).
    Returns averaged state_dict.
    """
    avg = {}
    for key in client_weights[0]:
        stacked = torch.stack([cw[key].float() for cw in client_weights])
        avg[key] = stacked.mean(dim=0)
    return avg


def count_parameters(model: torch.nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
