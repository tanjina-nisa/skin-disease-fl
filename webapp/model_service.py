"""
Model loader for the website.

It re-uses YOUR project files (model.py, config.py, preprocess.py) from the parent
folder, so the architecture is exactly the one used in training.

Final model (thesis): ConvNeXt-Small + mBERT, attention fusion, FedProx, 256 px,
checkpoint  checkpoints/best_global_model_cnxs256.pt

If the checkpoint (or torch) is missing the site still runs in DEMO MODE and shows a red
banner. Demo numbers are NOT real predictions.
"""
import os
import sys
import glob
import hashlib
import logging

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.environ.get("PROJECT_DIR") or os.path.dirname(HERE)

# Must be set BEFORE config.py is imported (config reads these env vars).
os.environ.setdefault("BACKBONE", "convnext_small")
os.environ.setdefault("IMAGE_SIZE", "256")

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MALIGNANT = {"akiec", "bcc", "mel"}          # same grouping as eval_metrics.py (idx 0,1,4)
LOW_CONF = 0.70                              # confidence_analysis.py: acc ~51% below 0.7
DEFAULT_CKPT = "best_global_model_cnxs256.pt"

log = logging.getLogger("model_service")


def find_checkpoint():
    env = os.environ.get("MODEL_PATH")
    if env:
        return env if os.path.isfile(env) else None
    ck_dir = os.path.join(PROJECT_DIR, "checkpoints")
    for cand in (os.path.join(ck_dir, DEFAULT_CKPT), os.path.join(HERE, "model", DEFAULT_CKPT)):
        if os.path.isfile(cand):
            return cand
    hits = sorted(glob.glob(os.path.join(ck_dir, "best_global_model*cnxs256*.pt")))
    hits = [h for h in hits if "partial" not in h]
    return hits[0] if hits else None


class RealPredictor:
    demo = False

    def __init__(self, ckpt):
        import torch
        from PIL import Image  # noqa: F401
        if PROJECT_DIR not in sys.path:
            sys.path.insert(0, PROJECT_DIR)
        import config
        from model import build_model
        from preprocess import build_image_transforms
        from transformers import AutoTokenizer

        if config.BACKBONE != "convnext_small" or config.IMAGE_SIZE != 256:
            log.warning("BACKBONE=%s IMAGE_SIZE=%s (final model uses convnext_small / 256)",
                        config.BACKBONE, config.IMAGE_SIZE)
        self.torch = torch
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model("multimodal")
        state = torch.load(ckpt, map_location="cpu")
        if isinstance(state, dict):
            for k in ("model_state_dict", "model"):
                if k in state:
                    state = state[k]
                    break
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.tf = build_image_transforms()[1]
        self.tok = AutoTokenizer.from_pretrained(config.BERT_MODEL_NAME)
        self.name = os.path.basename(ckpt)

    def predict(self, pil_img, text):
        torch = self.torch
        x = self.tf(pil_img.convert("RGB")).unsqueeze(0).to(self.device)
        enc = self.tok(text, max_length=self.config.MAX_TEXT_LEN, padding="max_length",
                       truncation=True, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(x, enc["input_ids"].to(self.device),
                                enc["attention_mask"].to(self.device))
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        return probs


class DemoPredictor:
    """Deterministic fake output so the whole site can be tested without the model."""
    demo = True
    name = "DEMO (no model loaded)"

    def predict(self, pil_img, text):
        h = hashlib.sha256(pil_img.tobytes()[:4096] + text.encode("utf-8")).digest()
        top = h[0] % 7
        tp = 0.50 + (h[1] % 44) / 100.0
        w = [1 + h[2 + i] % 6 if i != top else 0 for i in range(7)]
        s = sum(w)
        return [tp if i == top else (1 - tp) * w[i] / s for i in range(7)]


def load_predictor():
    ckpt = find_checkpoint()
    if not ckpt:
        log.warning("Checkpoint not found -> DEMO MODE")
        return DemoPredictor(), "checkpoint not found"
    try:
        p = RealPredictor(ckpt)
        log.info("Loaded %s on %s", ckpt, p.device)
        return p, None
    except Exception as e:  # keep the site alive, but be loud about it
        log.exception("Could not load model")
        return DemoPredictor(), f"{type(e).__name__}: {e}"
