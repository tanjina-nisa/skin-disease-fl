"""
Configuration file for Attention-based Federated Multi-modal
Skin Disease Classification System.

v2 (clean data): bilingual (English + Bangla) via mBERT, lesion-grouped splits
read from pre-built CSVs in data/.
"""

import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR  = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR         = os.path.join(BASE_DIR, "logs")

# The two original HAM10000 image folders (kept separate, no merge needed)
IMAGE_DIRS = [
    os.path.join(DATA_DIR, "HAM10000_images_part_1"),
    os.path.join(DATA_DIR, "HAM10000_images_part_2"),
]
IMAGE_DIR = IMAGE_DIRS[0]   # kept only for backward compatibility

# Pre-built, lesion-grouped, stratified splits (75 / 10 / 15)
TRAIN_CSV   = os.path.join(DATA_DIR, "train.csv")
VAL_CSV     = os.path.join(DATA_DIR, "val.csv")
TEST_CSV    = os.path.join(DATA_DIR, "test.csv")
NUM_CLIENTS = 5            # simulated hospital clients
CLIENT_CSVS = [os.path.join(DATA_DIR, f"client_{i}.csv") for i in range(NUM_CLIENTS)]

# Text columns inside the CSVs
TEXT_COL_EN = "symptom_text_en"
TEXT_COL_BN = "symptom_text_bn"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── Dataset ──────────────────────────────────────────────────────────────────
DISEASE_CLASSES = [
    "akiec",   # Actinic keratoses
    "bcc",     # Basal cell carcinoma
    "bkl",     # Benign keratosis-like lesions
    "df",      # Dermatofibroma
    "mel",     # Melanoma
    "nv",      # Melanocytic nevi
    "vasc",    # Vascular lesions
]
NUM_CLASSES     = len(DISEASE_CLASSES)
CLASS_TO_IDX    = {c: i for i, c in enumerate(DISEASE_CLASSES)}

# ── Image settings ───────────────────────────────────────────────────────────
# Image backbone + resolution can be switched WITHOUT editing code, via environment variables:
#   PowerShell:  $env:BACKBONE="convnext_tiny"; $env:IMAGE_SIZE="256"
#   back to default:  Remove-Item Env:BACKBONE; Remove-Item Env:IMAGE_SIZE
# (set the SAME values when you run train.py, export_predictions.py, evaluate.py, the UI ...)
BACKBONE        = os.environ.get("BACKBONE", "resnet50")      # "resnet50" | "convnext_tiny"
IMAGE_SIZE      = int(os.environ.get("IMAGE_SIZE", "224"))    # ResNet50 default 224
IMAGE_CHANNELS  = 3
IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]

# ── Text settings ────────────────────────────────────────────────────────────
BERT_MODEL_NAME = "bert-base-multilingual-cased"  # mBERT (English + Bangla)
MAX_TEXT_LEN    = 64           # tokens (Bangla needs a bit more room than English)

# Language used for text during TRAINING: "en" | "bn" | "mixed" (random per sample)
TRAIN_TEXT_LANG = "mixed"
# Language used for VALIDATION (model selection). Test is reported for BOTH en and bn.
EVAL_TEXT_LANG  = "en"
USE_BILINGUAL   = True         # kept for backward compatibility with old scripts

# ── Model architecture ───────────────────────────────────────────────────────
IMAGE_FEAT_DIM  = {"resnet50": 2048, "convnext_tiny": 768, "convnext_small": 768}[BACKBONE]   # backbone output size
TEXT_FEAT_DIM   = 768          # BERT CLS output (same for mBERT)
FUSION_DIM      = IMAGE_FEAT_DIM + TEXT_FEAT_DIM   # 2816 (reference only)
ATTENTION_HEADS = 8
CLASSIFIER_HIDDEN = 512
DROPOUT_RATE    = 0.5          # was 0.75: that was a patch for the label-leak overfitting

# ── Modality dropout (forces the model to really use BOTH image and text) ────
# During training, for a random fraction of samples one modality is zeroed out.
MODALITY_DROPOUT_TEXT  = 0.20
MODALITY_DROPOUT_IMAGE = 0.10

# ── Backbone partial freezing ────────────────────────────────────────────────
FREEZE_IMAGE_EARLY_LAYERS = True   # ResNet50: freeze early blocks, train the last few
IMAGE_UNFROZEN_BLOCKS     = 1      # 1 = train layer4 only (v2) | 2 = train layer3 + layer4 (v3)
FREEZE_TEXT_EARLY_LAYERS  = True   # BERT: freeze embeddings + early layers
TEXT_UNFROZEN_LAYERS      = 4      # number of final BERT transformer layers left trainable

# ── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE      = 8
LEARNING_RATE   = 3e-5
WEIGHT_DECAY    = 3e-3
LOCAL_EPOCHS    = 1
SEED            = 42

# ── Class imbalance + model selection ────────────────────────────────────────
USE_CLASS_WEIGHTS = True        # sqrt-inverse-frequency weights (nv is ~67% of data)
SELECT_METRIC     = "f1"        # choose best round by val macro-F1, not accuracy
LABEL_SMOOTHING   = 0.10        # was 0.15
EARLY_STOPPING_PATIENCE  = 6
EARLY_STOPPING_MIN_DELTA = 0.001

# ── Federated Learning (FedProx) ─────────────────────────────────────────────
NUM_FL_ROUNDS   = 40
FEDPROX_MU      = 0.01
FRACTION_FIT    = 1.0
MIN_FIT_CLIENTS = 2

# ── Evaluation ───────────────────────────────────────────────────────────────
METRICS         = ["accuracy", "precision", "recall", "f1"]

# ── Hardware ─────────────────────────────────────────────────────────────────
DEVICE          = "cuda"       # falls back to cpu in utils
NUM_WORKERS     = 2
PIN_MEMORY      = True


# ── Extra training data (ISIC 2019) ──────────────────────────────────────────
# OFF by default -> everything behaves exactly as before.
# Turn ON for one terminal with:   $env:USE_EXTRA="1"      (off again: Remove-Item Env:USE_EXTRA)
# val.csv and test.csv are NOT changed, so results stay comparable.
USE_EXTRA = os.environ.get("USE_EXTRA", "0") == "1"
if USE_EXTRA:
    IMAGE_DIRS  = IMAGE_DIRS + [os.path.join(DATA_DIR, "ISIC_resized")]
    TRAIN_CSV   = os.path.join(DATA_DIR, "train_isic.csv")
    CLIENT_CSVS = [os.path.join(DATA_DIR, f"client_isic_{i}.csv") for i in range(NUM_CLIENTS)]
