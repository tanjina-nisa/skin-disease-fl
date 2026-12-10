"""
Federated training with FedProx (v2).

    python train.py                     # MAIN thesis model: image + symptom text, fused
    python train.py --mode image_only   # ablation baseline
    python train.py --mode text_only    # ablation baseline

If the PC switches off (power cut) in the middle of a run, start the SAME command again
with  --resume  added. Training then continues from the last finished round:
    python train.py --local_epochs 2 --image_blocks 4 --tag cnx256 --resume

Workflow per FL round: broadcast -> local FedProx training on each client ->
FedAvg -> validate (macro-F1) -> keep best. Finally evaluate on test in English
and Bangla, and (for the fused model) with one modality masked.
"""

import argparse
import copy
import json
import logging
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
import utils
from data_loader import prepare_data, make_eval_loader, get_class_weights
from model import build_model


# ─────────────────────────────────────────────────────────────────────────────
# Local client training
# ─────────────────────────────────────────────────────────────────────────────

def client_update(global_model, client_loader, device, class_weights=None, mu=config.FEDPROX_MU):
    """Train a local copy for LOCAL_EPOCHS with FedProx loss. Returns CPU state_dict."""
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    local_trainable  = [p for p in local_model.parameters() if p.requires_grad]
    global_trainable = [p.detach().clone() for p in global_model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        local_trainable, lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.LABEL_SMOOTHING)

    for _ in range(config.LOCAL_EPOCHS):
        for batch in client_loader:
            images, input_ids, attention_mask, labels = [b.to(device) for b in batch]

            optimizer.zero_grad()
            logits = local_model(images, input_ids, attention_mask)
            loss = criterion(logits, labels) + utils.fedprox_loss(local_trainable, global_trainable, mu)
            loss.backward()
            nn.utils.clip_grad_norm_(local_trainable, max_norm=1.0)
            optimizer.step()

    return {k: v.cpu() for k, v in local_model.state_dict().items()}


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers (also used by evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(model, loader, device, drop_modality=None):
    """Returns (labels, preds, mean_loss). drop_modality: None | 'text' | 'image' (fused model only)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    kwargs = {} if drop_modality is None else {"drop_modality": drop_modality}
    labels_all, preds_all, total = [], [], 0.0
    with torch.no_grad():
        for batch in loader:
            images, input_ids, attention_mask, labels = [b.to(device) for b in batch]
            logits = model(images, input_ids, attention_mask, **kwargs)
            total += criterion(logits, labels).item()
            preds_all.extend(logits.argmax(dim=1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
    return labels_all, preds_all, total / max(len(loader), 1)


def evaluate(model, loader, device, drop_modality=None):
    labels, preds, loss = run_inference(model, loader, device, drop_modality)
    metrics = utils.compute_metrics(labels, preds)
    metrics["loss"] = loss
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Federated loop
# ─────────────────────────────────────────────────────────────────────────────

def resume_path(mode, suffix=""):
    """File that is rewritten after EVERY finished round (used by --resume)."""
    name = "resume_global_model.pt" if mode == "multimodal" else f"resume_{mode}_model.pt"
    return os.path.join(config.CHECKPOINT_DIR, name.replace(".pt", f"{suffix}.pt"))


def _atomic_save(obj, path):
    """Write to a temp file first, then rename -> a power cut can never leave a half-written file."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def federated_train(global_model, client_loaders, val_loader, device, class_weights, mode, suffix="", resume=False):
    ckpt_name = "best_global_model.pt" if mode == "multimodal" else f"best_{mode}_model.pt"
    hist_name = "fl_history.json" if mode == "multimodal" else f"fl_history_{mode}.json"
    ckpt_name = ckpt_name.replace(".pt", f"{suffix}.pt")
    hist_name = hist_name.replace(".json", f"{suffix}.json")
    metric = config.SELECT_METRIC
    rpath = resume_path(mode, suffix)

    best_score, best_state, history, no_improve = -1.0, None, [], 0
    start_round = 1
    global_model = global_model.to(device)

    if resume:
        if os.path.exists(rpath):
            st = torch.load(rpath, map_location="cpu", weights_only=False)
            global_model.load_state_dict(st["model"])
            global_model = global_model.to(device)
            history, best_score, no_improve = st["history"], st["best_score"], st["no_improve"]
            start_round = st["round"] + 1
            random.setstate(st["py_random"])
            torch.set_rng_state(st["torch_rng"])
            best_file = os.path.join(config.CHECKPOINT_DIR, ckpt_name)
            if os.path.exists(best_file):
                best_state = torch.load(best_file, map_location="cpu")
            logging.info(f"RESUMED: rounds 1-{st['round']} are already done "
                         f"(best val {metric}={best_score:.4f}, no_improve={no_improve}). "
                         f"Continuing from round {start_round}.")
        else:
            logging.info(f"--resume was given but {os.path.basename(rpath)} was not found -> starting from round 1.")

    if no_improve >= config.EARLY_STOPPING_PATIENCE:
        rounds = range(0)          # early stopping was already reached before the power cut
        logging.info("Early stopping was already reached -> skipping training, going to the final evaluation.")
    else:
        rounds = range(start_round, config.NUM_FL_ROUNDS + 1)

    for fl_round in rounds:
        logging.info(f"\n{'=' * 60}\nFL Round {fl_round}/{config.NUM_FL_ROUNDS}\n{'=' * 60}")

        n_selected = max(config.MIN_FIT_CLIENTS, int(config.FRACTION_FIT * len(client_loaders)))
        selected = random.sample(range(len(client_loaders)), n_selected)
        logging.info(f"Selected clients: {selected}")

        client_weights = []
        for cid in selected:
            logging.info(f"  Client {cid} training ...")
            client_weights.append(client_update(global_model, client_loaders[cid], device, class_weights))

        global_model.load_state_dict(utils.aggregate_weights(client_weights))
        global_model = global_model.to(device)

        val = evaluate(global_model, val_loader, device)
        logging.info(f"  Val -> loss={val['loss']:.4f}  acc={val['accuracy']:.4f}  f1={val['f1']:.4f}")
        history.append({"round": fl_round, **val})

        if val[metric] > best_score + config.EARLY_STOPPING_MIN_DELTA:
            best_score = val[metric]
            best_state = copy.deepcopy(global_model.state_dict())
            torch.save(best_state, os.path.join(config.CHECKPOINT_DIR, ckpt_name))
            logging.info(f"  * New best val {metric}={best_score:.4f} -> saved {ckpt_name}")
            no_improve = 0
        else:
            no_improve += 1
            logging.info(f"  No improvement for {no_improve} round(s) (patience={config.EARLY_STOPPING_PATIENCE})")

        # save everything needed to continue after a power cut (after every round)
        _atomic_save({
            "round": fl_round,
            "model": {k: v.detach().cpu() for k, v in global_model.state_dict().items()},
            "history": history, "best_score": best_score, "no_improve": no_improve,
            "py_random": random.getstate(), "torch_rng": torch.get_rng_state(),
        }, rpath)

        if no_improve >= config.EARLY_STOPPING_PATIENCE:
            logging.info(f"\nEarly stopping at round {fl_round}")
            break

    if best_state is not None:
        global_model.load_state_dict(best_state)

    with open(os.path.join(config.LOG_DIR, hist_name), "w") as f:
        json.dump(history, f, indent=2)
    return global_model


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="multimodal", choices=["multimodal", "image_only", "text_only"])
    parser.add_argument("--seed", type=int, default=config.SEED,
                        help="Random seed. Seed 42 keeps the original file names; other seeds add _s<seed>.")
    parser.add_argument("--local_epochs", type=int, default=config.LOCAL_EPOCHS,
                        help="Local epochs per client per round (v2 = 1, v3 = 2).")
    parser.add_argument("--image_blocks", type=int, default=config.IMAGE_UNFROZEN_BLOCKS,
                        help="Trainable ResNet blocks (1 = layer4 only, 2 = layer3 + layer4).")
    parser.add_argument("--tag", default="", help="Extra name added to every output file, e.g. v3.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run (power cut) from the last finished round. "
                             "Use EXACTLY the same other options as the interrupted run.")
    args = parser.parse_args()
    mode = args.mode
    config.LOCAL_EPOCHS = args.local_epochs          # read at run time by client_update
    config.IMAGE_UNFROZEN_BLOCKS = args.image_blocks  # read when the model is built
    suffix = ("" if args.seed == config.SEED else f"_s{args.seed}") + (f"_{args.tag}" if args.tag else "")

    base_log = "train.log" if mode == "multimodal" else f"train_{mode}.log"
    utils.setup_logging(base_log.replace(".log", f"{suffix}.log"))
    utils.set_seed(args.seed)
    device = utils.get_device()
    logging.info(f"MODE = {mode} | SEED = {args.seed} | LOCAL_EPOCHS = {config.LOCAL_EPOCHS} | "
                 f"IMAGE_UNFROZEN_BLOCKS = {config.IMAGE_UNFROZEN_BLOCKS} | TAG = {args.tag!r}")

    logging.info("\n[1/4] Preparing data ...")
    client_loaders, val_loader, test_loader, _ = prepare_data()
    class_weights = get_class_weights().to(device) if config.USE_CLASS_WEIGHTS else None
    if class_weights is not None:
        logging.info("Class weights: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(config.DISEASE_CLASSES, class_weights.tolist())))

    logging.info("\n[2/4] Building model ...")
    global_model = build_model(mode)
    logging.info(f"Trainable parameters: {utils.count_parameters(global_model):,}")

    logging.info("\n[3/4] Federated training (FedProx) ...")
    global_model = federated_train(global_model, client_loaders, val_loader, device, class_weights, mode, suffix,
                                  resume=args.resume)

    logging.info("\n[4/4] Final evaluation on TEST set ...")
    results = {}

    labels, preds, _ = run_inference(global_model, test_loader, device)
    results["test_en"] = utils.compute_metrics(labels, preds)
    logging.info(f"Test (English text): {results['test_en']}")
    logging.info("\nPer-class report (English text):")
    utils.print_classification_report(labels, preds)

    if mode != "image_only":
        bn_loader = make_eval_loader("test", "bn")
        results["test_bn"] = evaluate(global_model, bn_loader, device)
        logging.info(f"Test (Bangla text) : {results['test_bn']}")

    if mode == "multimodal":
        results["fused_text_masked"]  = evaluate(global_model, test_loader, device, drop_modality="text")
        results["fused_image_masked"] = evaluate(global_model, test_loader, device, drop_modality="image")
        logging.info(f"Fused model, text masked  (image evidence only): {results['fused_text_masked']}")
        logging.info(f"Fused model, image masked (text evidence only) : {results['fused_image_masked']}")

    with open(os.path.join(config.LOG_DIR, f"test_results_{mode}{suffix}.json"), "w") as f:
        json.dump(results, f, indent=2)

    final_name = "final_global_model.pt" if mode == "multimodal" else f"final_{mode}_model.pt"
    final_name = final_name.replace(".pt", f"{suffix}.pt")
    torch.save(global_model.state_dict(), os.path.join(config.CHECKPOINT_DIR, final_name))
    logging.info(f"\nSaved {final_name}. Training complete.")

    rp = resume_path(mode, suffix)                  # run finished -> the resume file is not needed any more
    if os.path.exists(rp):
        os.remove(rp)


if __name__ == "__main__":
    main()
