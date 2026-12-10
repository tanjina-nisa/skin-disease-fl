"""
Data loading (v2, clean data).

Reads the PRE-BUILT CSVs in data/:
    train.csv, val.csv, test.csv, client_0.csv ... client_4.csv
(lesion-grouped + stratified; built by scripts/build_splits.py).

Nothing is downloaded, re-split or generated here, so every run (image-only,
text-only, fusion, English, Bangla) sees exactly the same samples.
Image and text always come from the SAME row, joined by image_id.
"""

import os
import random
import logging
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

import config
from preprocess import build_image_transforms

warnings.filterwarnings("ignore")

REQUIRED_COLS = ["lesion_id", "image_id", "dx", "label", config.TEXT_COL_EN, config.TEXT_COL_BN]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_image_index() -> dict:
    """image_id -> full path, scanning both HAM10000 image folders."""
    index = {}
    for d in config.IMAGE_DIRS:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Image folder not found: {d}")
        for f in os.listdir(d):
            if f.lower().endswith(".jpg"):
                index[os.path.splitext(f)[0]] = os.path.join(d, f)
    if not index:
        raise FileNotFoundError(f"No .jpg images found in {config.IMAGE_DIRS}")
    logging.info(f"Image index built: {len(index)} images")
    return index


def read_split(csv_path: str, image_index: dict) -> pd.DataFrame:
    """Read one split CSV and run integrity checks. Raises on any problem."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing split file: {csv_path}")
    df = pd.read_csv(csv_path)

    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{csv_path} is missing columns: {missing_cols}")

    # label must agree with dx
    if (df["dx"].map(config.CLASS_TO_IDX) != df["label"]).any():
        raise ValueError(f"{csv_path}: 'label' column does not match 'dx'")

    # every image must exist on disk (no silent fallback to random noise!)
    missing_imgs = [i for i in df["image_id"] if i not in image_index]
    if missing_imgs:
        raise FileNotFoundError(
            f"{csv_path}: {len(missing_imgs)} images not found in {config.IMAGE_DIRS}. "
            f"Example: {missing_imgs[:3]}"
        )
    return df.reset_index(drop=True)


def get_tokenizer():
    return AutoTokenizer.from_pretrained(config.BERT_MODEL_NAME)


def get_class_weights() -> torch.Tensor:
    """Sqrt-inverse-frequency class weights computed from train.csv (mean = 1)."""
    df = pd.read_csv(config.TRAIN_CSV)
    counts = df["label"].value_counts().reindex(range(config.NUM_CLASSES)).fillna(1).values.astype(float)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class SkinDiseaseDataset(Dataset):
    """
    Returns (image_tensor, input_ids, attention_mask, label).
    lang: "en" | "bn" | "mixed" (random English/Bangla per sample, training only)
    """

    def __init__(self, records, transform, tokenizer, max_len, image_index, lang="en"):
        assert lang in ("en", "bn", "mixed")
        self.paths     = [image_index[i] for i in records["image_id"]]
        self.labels    = records["label"].astype(int).tolist()
        self.text_en   = records[config.TEXT_COL_EN].astype(str).tolist()
        self.text_bn   = records[config.TEXT_COL_BN].astype(str).tolist()
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.lang      = lang

    def __len__(self):
        return len(self.labels)

    def _pick_text(self, idx):
        if self.lang == "en":
            return self.text_en[idx]
        if self.lang == "bn":
            return self.text_bn[idx]
        return self.text_en[idx] if random.random() < 0.5 else self.text_bn[idx]

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        image_tensor = self.transform(image)

        encoded = self.tokenizer(
            self._pick_text(idx),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return (
            image_tensor,
            encoded["input_ids"].squeeze(0),
            encoded["attention_mask"].squeeze(0),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def _make_loader(df, transform, tokenizer, image_index, lang, shuffle, drop_last=False):
    ds = SkinDiseaseDataset(df, transform, tokenizer, config.MAX_TEXT_LEN, image_index, lang=lang)
    return DataLoader(
        ds,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY and torch.cuda.is_available(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def make_eval_loader(split: str = "test", lang: str = "en"):
    """Deterministic loader for 'val' or 'test' in a fixed language ('en' or 'bn')."""
    csv = {"val": config.VAL_CSV, "test": config.TEST_CSV}[split]
    image_index = build_image_index()
    df = read_split(csv, image_index)
    _, eval_tf = build_image_transforms()
    return _make_loader(df, eval_tf, get_tokenizer(), image_index, lang, shuffle=False)


def prepare_data():
    """
    Returns (client_loaders, val_loader, test_loader, tokenizer).
    Same signature as before, so predict.py / UI code keeps working.
    """
    image_index = build_image_index()

    train_df = read_split(config.TRAIN_CSV, image_index)
    val_df   = read_split(config.VAL_CSV, image_index)
    test_df  = read_split(config.TEST_CSV, image_index)
    client_dfs = [read_split(p, image_index) for p in config.CLIENT_CSVS]

    # ── integrity checks ──
    L = {"train": set(train_df.lesion_id), "val": set(val_df.lesion_id), "test": set(test_df.lesion_id)}
    assert not (L["train"] & L["val"]),  "lesion leakage: train & val"
    assert not (L["train"] & L["test"]), "lesion leakage: train & test"
    assert not (L["val"] & L["test"]),   "lesion leakage: val & test"

    client_ids = [set(c.image_id) for c in client_dfs]
    assert sum(len(s) for s in client_ids) == len(set().union(*client_ids)), "an image is in two clients"
    assert set().union(*client_ids) == set(train_df.image_id), "clients must cover exactly train.csv"

    logging.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} (no lesion overlap)")
    for i, c in enumerate(client_dfs):
        logging.info(f"  Client {i}: {len(c)} samples | " +
                     ", ".join(f"{k}={v}" for k, v in c['dx'].value_counts().items()))

    tokenizer = get_tokenizer()
    train_tf, eval_tf = build_image_transforms()

    client_loaders = [
        _make_loader(c, train_tf, tokenizer, image_index, config.TRAIN_TEXT_LANG,
                     shuffle=True, drop_last=True)
        for c in client_dfs
    ]
    val_loader  = _make_loader(val_df,  eval_tf, tokenizer, image_index, config.EVAL_TEXT_LANG, shuffle=False)
    test_loader = _make_loader(test_df, eval_tf, tokenizer, image_index, config.EVAL_TEXT_LANG, shuffle=False)

    return client_loaders, val_loader, test_loader, tokenizer
