"""Pure numpy/sklearn metrics (no PyTorch) used by ensemble_eval.py."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MALIGNANT = [0, 1, 4]            # akiec, bcc, mel


def full_report(probs, labels):
    """probs: N x 7 softmax array, labels: N ints. Returns dict of headline metrics."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    pred = probs.argmax(1)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    is_mal_true = np.isin(labels, MALIGNANT)
    is_mal_pred = np.isin(pred, MALIGNANT)
    tp = int((is_mal_true & is_mal_pred).sum()); fn = int((is_mal_true & ~is_mal_pred).sum())
    tn = int((~is_mal_true & ~is_mal_pred).sum()); fp = int((~is_mal_true & is_mal_pred).sum())
    try:
        auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=list(range(7))))
    except ValueError:
        auc = float("nan")
    recalls = [float(((pred == c) & (labels == c)).sum() / max((labels == c).sum(), 1)) for c in range(7)]
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "top2_accuracy": float((top2 == labels[:, None]).any(axis=1).mean()),
        "malignant_vs_benign_accuracy": (tp + tn) / len(labels),
        "malignant_sensitivity": tp / max(tp + fn, 1),
        "benign_specificity": tn / max(tn + fp, 1),
        "macro_auc": auc,
        "melanoma_recall": recalls[4],
    }
