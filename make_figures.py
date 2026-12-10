"""
Draw all thesis / defense figures. CPU only: needs pandas, scikit-learn, matplotlib
(no PyTorch, no GPU).

    pip install pandas scikit-learn matplotlib
    python make_figures.py

Reads : logs/fl_history*.json, logs/test_results_*.json, logs/preds_*.csv, data/all_with_split.csv
Writes: figures/*.png  and  figures/summary_metrics.csv
Missing inputs are skipped with a message, so it works at any stage.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score, roc_curve)
from sklearn.preprocessing import label_binarize

LOG, DATA, OUT = "logs", "data", "figures"
TAG = ""   # set from --tag, e.g. "_v3"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})

NICE = {
    "image_only": "Image only", "text_only_en": "Text only (EN)", "text_only_bn": "Text only (BN)",
    "multimodal_en": "Fusion: image+text (EN)", "multimodal_bn": "Fusion: image+text (BN)",
    "multimodal_textmasked": "Fusion, text masked",
}


def savefig(name):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    print("saved", path)


def load_json(name):
    p = os.path.join(LOG, name)
    if not os.path.exists(p):
        print("[skip] missing", p)
        return None
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------- Fig 1: dataset
def fig_class_distribution():
    p = os.path.join(DATA, "all_with_split.csv")
    if not os.path.exists(p):
        print("[skip] missing", p); return
    df = pd.read_csv(p)
    ct = pd.crosstab(df["dx"], df["split"]).reindex(CLASSES)[["train", "val", "test"]]
    ax = ct.plot(kind="bar", figsize=(8, 4.5), logy=True, width=0.8)
    for cont in ax.containers:
        ax.bar_label(cont, fontsize=7, padding=1)
    ax.set_xlabel("Class"); ax.set_ylabel("Images (log scale)")
    ax.set_title("HAM10000 class distribution per split (lesion-grouped, stratified)")
    plt.xticks(rotation=0)
    savefig("fig1_class_distribution.png")


# ---------------------------------------------------------------- Fig 2: FL curves
def fig_fl_curves():
    runs = {"Fusion (image+text)": f"fl_history{TAG}.json",
            "Image only": f"fl_history_image_only{TAG}.json",
            "Text only": f"fl_history_text_only{TAG}.json"}
    data = {k: load_json(v) for k, v in runs.items()}
    data = {k: v for k, v in data.items() if v}
    if not data:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for (label, h) in data.items():
        r = [x["round"] for x in h]
        for ax, key in zip(axes, ["loss", "accuracy", "f1"]):
            ax.plot(r, [x[key] for x in h], marker="o", ms=3, label=label)
    for ax, t in zip(axes, ["Validation loss", "Validation accuracy", "Validation macro-F1"]):
        ax.set_title(t); ax.set_xlabel("Federated round"); ax.legend()
    savefig("fig2_fl_training_curves.png")


# ---------------------------------------------------------------- Fig 3: ablation
def fig_ablation():
    mm, io, to = (load_json(f"test_results_multimodal{TAG}.json"), load_json(f"test_results_image_only{TAG}.json"),
                  load_json(f"test_results_text_only{TAG}.json"))
    rows = []
    if io: rows.append(("Image only", io["test_en"]))
    if to: rows.append(("Text only (EN)", to["test_en"]))
    if mm:
        rows.append(("Fusion (EN)", mm["test_en"]))
        if "test_bn" in mm: rows.append(("Fusion (BN)", mm["test_bn"]))
    if rows:
        x = np.arange(len(rows)); w = 0.38
        fig, ax = plt.subplots(figsize=(8, 4.5))
        a = ax.bar(x - w / 2, [r[1]["accuracy"] for r in rows], w, label="Accuracy")
        f = ax.bar(x + w / 2, [r[1]["f1"] for r in rows], w, label="Macro-F1")
        ax.bar_label(a, fmt="%.3f", fontsize=8); ax.bar_label(f, fmt="%.3f", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 1.05)
        ax.set_title("Ablation on the held-out test set"); ax.legend()
        savefig("fig3_ablation.png")
    if mm and "fused_text_masked" in mm:
        rows = [("Full fusion\n(image + text)", mm["test_en"]),
                ("Text masked\n(image evidence only)", mm["fused_text_masked"]),
                ("Image masked\n(text evidence only)", mm["fused_image_masked"])]
        x = np.arange(len(rows)); w = 0.38
        fig, ax = plt.subplots(figsize=(8, 4.5))
        a = ax.bar(x - w / 2, [r[1]["accuracy"] for r in rows], w, label="Accuracy")
        f = ax.bar(x + w / 2, [r[1]["f1"] for r in rows], w, label="Macro-F1")
        ax.bar_label(a, fmt="%.3f", fontsize=8); ax.bar_label(f, fmt="%.3f", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 1.05)
        ax.set_title("Contribution of each modality inside the fused model"); ax.legend()
        savefig("fig3b_modality_masking.png")


# ---------------------------------------------------------------- predictions-based
def load_preds():
    out = {}
    for name in NICE:
        p = os.path.join(LOG, f"preds_{name}{TAG}.csv")
        if os.path.exists(p):
            out[name] = pd.read_csv(p)
    if not out:
        print("[skip] no logs/preds_*.csv found (run export_predictions.py on the GPU PC)")
    return out


def fig_confusions(preds):
    for name, df in preds.items():
        cm = confusion_matrix(df.true_label, df.pred_label, labels=range(7))
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(7)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(7)); ax.set_yticklabels(CLASSES)
        ax.grid(False)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]*100:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"Confusion matrix: {NICE[name]}")
        fig.colorbar(im, ax=ax, fraction=0.046)
        savefig(f"fig4_confusion_{name}.png")


def fig_per_class(preds):
    keep = [n for n in ["image_only", "text_only_en", "multimodal_en"] if n in preds]
    if not keep:
        return
    x = np.arange(7); w = 0.8 / len(keep)
    for metric, fn in [("F1", lambda d: f1_score(d.true_label, d.pred_label, labels=range(7), average=None, zero_division=0)),
                       ("Recall", lambda d: [((d.pred_label == c) & (d.true_label == c)).sum() / max((d.true_label == c).sum(), 1) for c in range(7)])]:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for k, n in enumerate(keep):
            ax.bar(x + k * w - 0.4 + w / 2, fn(preds[n]), w, label=NICE[n])
        ax.set_xticks(x); ax.set_xticklabels(CLASSES); ax.set_ylim(0, 1.05)
        ax.set_title(f"Per-class {metric} on the test set"); ax.legend()
        savefig(f"fig5_per_class_{metric.lower()}.png")


def fig_roc(preds):
    if "multimodal_en" not in preds:
        return
    df = preds["multimodal_en"]
    Y = label_binarize(df.true_label, classes=range(7))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for c in range(7):
        if Y[:, c].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(Y[:, c], df[f"prob_{CLASSES[c]}"])
        ax.plot(fpr, tpr, label=f"{CLASSES[c]} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC: Fusion (EN)"); ax.legend(fontsize=8)
    savefig("fig6_roc_fusion.png")


def summary(preds):
    rows = []
    for name, df in preds.items():
        Y = label_binarize(df.true_label, classes=range(7))
        aucs = [auc(*roc_curve(Y[:, c], df[f"prob_{CLASSES[c]}"])[:2]) for c in range(7) if Y[:, c].sum() > 0]
        rows.append({"model": NICE[name], "accuracy": accuracy_score(df.true_label, df.pred_label),
                     "macro_f1": f1_score(df.true_label, df.pred_label, average="macro", zero_division=0),
                     "macro_auc": float(np.mean(aucs))})
    if rows:
        s = pd.DataFrame(rows).round(4)
        s.to_csv(os.path.join(OUT, "summary_metrics.csv"), index=False)
        print("\n", s.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help='e.g. "_v3" to use the v3 logs; figures go to figures_v3')
    TAG = ap.parse_args().tag
    if TAG and not TAG.startswith("_"):
        TAG = "_" + TAG                      # v3 or _v3 both work
    OUT = "figures" + TAG
    os.makedirs(OUT, exist_ok=True)
    fig_class_distribution()
    fig_fl_curves()
    fig_ablation()
    P = load_preds()
    if P:
        fig_confusions(P); fig_per_class(P); fig_roc(P); summary(P)
    print("\nDone. Figures are in:", os.path.abspath(OUT))
