"""
confidence_analysis.py  --  model confidence + calibration from the saved predictions.
CPU only. No GPU, no UI, no PyTorch needed (pandas, numpy, matplotlib only).

Run AFTER export_predictions.py, from the project root (where config.py is):
    python confidence_analysis.py --tag r50

Reads : logs/preds_<name>_<tag>.csv     (made by export_predictions.py)
Writes: figures_<tag>/confidence_summary.csv
        figures_<tag>/conf_reliability_<name>.png   (one per model)
        figures_<tag>/conf_hist_<name>.png          (correct vs wrong confidence)
        figures_<tag>/conf_by_class.csv

confidence = the model's highest softmax probability for the image.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NICE = {
    "image_only": "Image only",
    "multimodal_en": "Fusion (EN)",
    "multimodal_bn": "Fusion (BN)",
    "multimodal_textmasked": "Fusion, text masked",
    "text_only_en": "Text only (EN)",
    "text_only_bn": "Text only (BN)",
}
N_BINS = 10


def ece_and_bins(conf, correct, n_bins=N_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        if n == 0:
            rows.append((lo, hi, 0, np.nan, np.nan))
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        ece += n / len(conf) * abs(acc - cf)
        rows.append((lo, hi, n, acc, cf))
    return ece, rows


def analyse(path, tag, out):
    name = os.path.basename(path)[len("preds_"):-len(".csv")]
    if tag and name.endswith(tag):
        name = name[: -len(tag)]
    df = pd.read_csv(path)
    prob = df[[f"prob_{c}" for c in CLASSES]].to_numpy()
    y, pred = df["true_label"].to_numpy(), df["pred_label"].to_numpy()
    conf = prob.max(axis=1)
    correct = (y == pred).astype(float)
    ece, rows = ece_and_bins(conf, correct)
    brier = float(((prob - np.eye(len(CLASSES))[y]) ** 2).sum(axis=1).mean())
    nll = float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1)).mean())
    hi = conf >= 0.90
    summary = {
        "model": NICE.get(name, name),
        "n": len(df),
        "accuracy": round(float(correct.mean()), 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "conf_correct": round(float(conf[correct == 1].mean()), 4),
        "conf_wrong": round(float(conf[correct == 0].mean()), 4) if (correct == 0).any() else np.nan,
        "ECE": round(ece, 4),
        "Brier": round(brier, 4),
        "NLL": round(nll, 4),
        "pct_conf>=0.9": round(float(hi.mean()) * 100, 1),
        "acc_when_conf>=0.9": round(float(correct[hi].mean()), 4) if hi.any() else np.nan,
        "acc_when_conf<0.7": round(float(correct[conf < 0.7].mean()), 4) if (conf < 0.7).any() else np.nan,
    }

    # reliability diagram
    centers = [(lo + hi_) / 2 for lo, hi_, n, a, c in rows]
    accs = [a for lo, hi_, n, a, c in rows]
    ns = [n for lo, hi_, n, a, c in rows]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.bar(centers, np.nan_to_num(accs), width=1 / N_BINS * 0.9, alpha=0.75, label="Accuracy in bin")
    for x, a, n in zip(centers, accs, ns):
        if n:
            ax.text(x, (0 if np.isnan(a) else a) + 0.02, str(n), ha="center", fontsize=7)
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
    ax.set_title(f"{NICE.get(name, name)}  (ECE = {ece:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.08); ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"conf_reliability_{name}.png"), dpi=200); plt.close()

    # correct vs wrong histogram
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0.1, 1.0, 19)
    ax.hist(conf[correct == 1], bins=bins, alpha=0.7, label="Correct", color="tab:green")
    if (correct == 0).any():
        ax.hist(conf[correct == 0], bins=bins, alpha=0.7, label="Wrong", color="tab:red")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Number of test images")
    ax.set_title(NICE.get(name, name)); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, f"conf_hist_{name}.png"), dpi=200); plt.close()

    # per true class: mean confidence and accuracy (recall)
    by_class = []
    for i, c in enumerate(CLASSES):
        m = y == i
        if m.any():
            by_class.append({"model": NICE.get(name, name), "class": c, "n": int(m.sum()),
                             "recall": round(float(correct[m].mean()), 4),
                             "mean_conf_of_predicted_class": round(float(conf[m].mean()), 4),
                             "mean_prob_of_true_class": round(float(prob[m, i].mean()), 4)})
    return summary, by_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help='same tag as in training, e.g. r50 or cnx256')
    a = ap.parse_args()
    tag = a.tag if (not a.tag or a.tag.startswith("_")) else "_" + a.tag
    out = "figures" + tag
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join("logs", f"preds_*{tag}.csv")))
    files = [f for f in files if "ensemble" not in f]
    if not files:
        raise SystemExit(f"No logs/preds_*{tag}.csv found. Run export_predictions.py --tag {a.tag} first.")
    sums, cls = [], []
    for f in files:
        s, c = analyse(f, tag, out)
        sums.append(s); cls += c
    S = pd.DataFrame(sums)
    S.to_csv(os.path.join(out, "confidence_summary.csv"), index=False)
    pd.DataFrame(cls).to_csv(os.path.join(out, "conf_by_class.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))
    print(f"\nSaved in {os.path.abspath(out)}: confidence_summary.csv, conf_by_class.csv, conf_reliability_*.png, conf_hist_*.png")


if __name__ == "__main__":
    main()
