"""
Export test-set predictions to CSV (run ONCE on the GPU PC, after training).

    python export_predictions.py

Why: confusion matrix / ROC / per-class charts need the model's probabilities on the
test set. Once they are saved as CSV, make_figures.py can draw everything on ANY
computer (no GPU, no PyTorch needed).

Writes logs/preds_<name>.csv for every checkpoint that exists:
    multimodal_en, multimodal_bn, multimodal_textmasked, image_only, text_only_en, text_only_bn
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch

import config
import utils
from data_loader import make_eval_loader
from model import build_model


def get_probs(model, loader, device, drop_modality=None):
    model.eval()
    kwargs = {} if drop_modality is None else {"drop_modality": drop_modality}
    probs, labels = [], []
    with torch.no_grad():
        for images, input_ids, attention_mask, y in loader:
            logits = model(images.to(device), input_ids.to(device), attention_mask.to(device), **kwargs)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.extend(y.tolist())
    return np.concatenate(probs), labels


def save(name, probs, labels, ids, tag=""):
    df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in config.DISEASE_CLASSES])
    df.insert(0, "pred_label", probs.argmax(axis=1))
    df.insert(0, "true_label", labels)
    df.insert(0, "image_id", ids)
    path = os.path.join(config.LOG_DIR, f"preds_{name}{tag}.csv")
    df.to_csv(path, index=False)
    acc = float((df.true_label == df.pred_label).mean())
    print(f"  saved {path}  (accuracy {acc:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help='checkpoint tag used in training, e.g. "_v3" (empty = v2 files)')
    args = ap.parse_args()
    tag = args.tag if (not args.tag or args.tag.startswith("_")) else "_" + args.tag   # v3 or _v3 both work
    utils.setup_logging("export_predictions.log")
    device = utils.get_device()
    ids = pd.read_csv(config.TEST_CSV)["image_id"].tolist()

    # (mode, checkpoint file, [(output name, language, drop_modality), ...])
    plan = [
        ("multimodal", f"best_global_model{tag}.pt",
         [("multimodal_en", "en", None), ("multimodal_bn", "bn", None),
          ("multimodal_textmasked", "en", "text")]),
        ("image_only", f"best_image_only_model{tag}.pt", [("image_only", "en", None)]),
        ("text_only", f"best_text_only_model{tag}.pt",
         [("text_only_en", "en", None), ("text_only_bn", "bn", None)]),
    ]

    loaders = {}
    for mode, ckpt_name, jobs in plan:
        ckpt = os.path.join(config.CHECKPOINT_DIR, ckpt_name)
        if not os.path.exists(ckpt):
            print(f"[skip] {ckpt} not found")
            continue
        print(f"\n{mode}: loading {ckpt}")
        model = build_model(mode)
        state = torch.load(ckpt, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.to(device).eval()

        for name, lang, drop in jobs:
            if lang not in loaders:
                loaders[lang] = make_eval_loader("test", lang)
            probs, labels = get_probs(model, loaders[lang], device, drop)
            assert len(labels) == len(ids), "test size mismatch"
            save(name, probs, labels, ids, tag)

    print("\nDone. Copy the logs\\ folder away before your GPU access ends.")


if __name__ == "__main__":
    main()
