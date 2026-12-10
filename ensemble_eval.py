"""
Honest accuracy boosters, evaluated on the TEST set (run on the GPU PC):
  1. test-time augmentation (TTA): average predictions over original + horizontal flip + vertical flip
  2. ensemble: average the softmax of several fusion models trained with different seeds

    python ensemble_eval.py

Uses every checkpoints/best_global_model*.pt it finds (seed 42 = best_global_model.pt,
other seeds = best_global_model_s<seed>.pt). Nothing is trained or tuned here.
Report the SINGLE model as the main result and these as extra rows.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

import config
import utils
from data_loader import make_eval_loader
from eval_metrics import full_report
from model import build_model


def collect_probs(model, loader, device):
    """Returns {'plain','hflip','vflip'} -> N x 7 probs, and labels."""
    model.eval()
    out = {"plain": [], "hflip": [], "vflip": []}
    labels = []
    with torch.no_grad():
        for images, input_ids, attention_mask, y in loader:
            images, ids, mask = images.to(device), input_ids.to(device), attention_mask.to(device)
            views = {"plain": images, "hflip": images.flip(3), "vflip": images.flip(2)}
            for k, v in views.items():
                out[k].append(torch.softmax(model(v, ids, mask), dim=1).cpu().numpy())
            labels.extend(y.tolist())
    return {k: np.concatenate(v) for k, v in out.items()}, np.array(labels)


def main():
    utils.setup_logging("ensemble_eval.log")
    device = utils.get_device()
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="best_global_model*.pt", help='e.g. "best_global_model*v3.pt"')
    ap.add_argument("--name", default="", help="suffix for the output files, e.g. _v3")
    args = ap.parse_args()
    ckpts = sorted(glob.glob(os.path.join(config.CHECKPOINT_DIR, args.glob)))
    if not ckpts:
        raise SystemExit(f"No checkpoint matches {args.glob}")
    print("Checkpoints:", [os.path.basename(c) for c in ckpts])
    ids = pd.read_csv(config.TEST_CSV)["image_id"].tolist()

    results = {}
    for lang in ("en", "bn"):
        loader = make_eval_loader("test", lang)
        per_model, labels = [], None
        for ck in ckpts:
            model = build_model("multimodal")
            state = torch.load(ck, map_location=device)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state)
            model.to(device)
            probs, labels = collect_probs(model, loader, device)
            per_model.append(probs)
            del model
            torch.cuda.empty_cache()

        tta = lambda p: (p["plain"] + p["hflip"] + p["vflip"]) / 3.0
        rows = {}
        for ck, p in zip(ckpts, per_model):
            name = os.path.basename(ck)
            rows[f"single: {name}"] = full_report(p["plain"], labels)
            rows[f"single + TTA: {name}"] = full_report(tta(p), labels)
        ens_plain = np.mean([p["plain"] for p in per_model], axis=0)
        ens_tta = np.mean([tta(p) for p in per_model], axis=0)
        rows[f"ensemble of {len(ckpts)}"] = full_report(ens_plain, labels)
        rows[f"ensemble of {len(ckpts)} + TTA"] = full_report(ens_tta, labels)
        results[lang] = rows

        d = pd.DataFrame(ens_tta, columns=[f"prob_{c}" for c in config.DISEASE_CLASSES])
        d.insert(0, "pred_label", ens_tta.argmax(1)); d.insert(0, "true_label", labels); d.insert(0, "image_id", ids)
        d.to_csv(os.path.join(config.LOG_DIR, f"preds_ensemble_tta{args.name}_{lang}.csv"), index=False)

        print(f"\n=== TEST, {lang.upper()} text ===")
        print(pd.DataFrame(rows).T[["accuracy", "macro_f1", "top2_accuracy", "malignant_vs_benign_accuracy",
                                    "malignant_sensitivity", "macro_auc", "melanoma_recall"]].round(4).to_string())

    with open(os.path.join(config.LOG_DIR, f"ensemble_results{args.name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved logs/ensemble_results{args.name}.json")


if __name__ == "__main__":
    main()
