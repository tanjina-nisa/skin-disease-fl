"""
Multi-modal Attention-Fusion Model for Skin Disease Classification.
🆕 4-2 EDITION: Now supports multilingual BERT (mBERT) for English + Bangla

Architecture:
  ┌──────────────────────┐   ┌───────────────────────────┐
  │  Image branch        │   │  Text branch (mBERT)      │
  │  ResNet50 (pretrained)│   │  bert-base-multilingual   │
  │  → 2048-dim vector   │   │  → 768-dim CLS vector     │
  └──────────┬───────────┘   └───────────┬────────────────┘
             │                           │
             └──────────┬────────────────┘
                        │  Concat → 2816-dim
                        ▼
              ┌─────────────────────┐
              │ Cross-modal          │
              │ Self-Attention (MHA) │
              └──────────┬──────────┘
                         ▼
              ┌─────────────────────┐
              │ Classifier MLP      │
              │  2816→512→NUM_CLS   │
              └──────────┬──────────┘
                         ▼
                   Softmax output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from transformers import AutoModel

import config


# ─────────────────────────────────────────────────────────────────────────────
# Image Encoder – ResNet50
# ─────────────────────────────────────────────────────────────────────────────

class ImageEncoder(nn.Module):
    """
    Pretrained image backbone (config.BACKBONE) -> global-pooled feature vector.
      resnet50      : 2048-d  (default, identical to the v2/v3 runs)
      convnext_tiny : 768-d   (LayerNorm based, usually friendlier to federated training)
    """

    def __init__(self, freeze_backbone: bool = False, freeze_early_layers: bool = False):
        super().__init__()
        name = config.BACKBONE
        if name == "resnet50":
            backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            # remove final avgpool and fc; keep feature extractor
            # features = [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4]
            self.features = nn.Sequential(*list(backbone.children())[:-2])
            self.norm     = nn.Identity()
        elif name == "convnext_tiny":
            from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
            backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            # features = [stem, stage1, down, stage2, down, stage3, down, stage4]
            self.features = backbone.features
            self.norm     = backbone.classifier[0]     # final LayerNorm2d(768), stays trainable
        elif name == "convnext_small":
            from torchvision.models import convnext_small, ConvNeXt_Small_Weights
            backbone = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1)
            self.features = backbone.features
            self.norm     = backbone.classifier[0]
        else:
            raise ValueError(f"Unknown BACKBONE: {name}")
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
        elif freeze_early_layers:
            # Freeze everything except the last IMAGE_UNFROZEN_BLOCKS children of `features`.
            #   ResNet50     : 1 = layer4, 2 = layer3+layer4
            #   ConvNeXt-T   : 2 = stage4 (+its downsample), 4 = stage3+stage4
            blocks   = list(self.features)
            n_frozen = max(len(blocks) - config.IMAGE_UNFROZEN_BLOCKS, 0)
            for block in blocks[:n_frozen]:
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: B×3×H×W → out: B×IMAGE_FEAT_DIM"""
        x = self.features(x)
        x = self.norm(x)           # identity for ResNet50
        x = self.pool(x)
        x = x.flatten(1)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Text Encoder – mBERT (Multilingual BERT)
# ─────────────────────────────────────────────────────────────────────────────

class TextEncoder(nn.Module):
    """
    🆕 Multilingual BERT encoder; outputs [CLS] representation (768-dim).
    Works with English and Bangla text.
    """

    def __init__(self, freeze_backbone: bool = False, freeze_early_layers: bool = False):
        super().__init__()
        # 🆕 Load multilingual BERT dynamically based on config
        self.bert = AutoModel.from_pretrained(config.BERT_MODEL_NAME)

        if freeze_backbone:
            for param in self.bert.parameters():
                param.requires_grad = False
        elif freeze_early_layers:
            # freeze embeddings + first (12 - TEXT_UNFROZEN_LAYERS) transformer layers
            # keep only the last few layers trainable. Same rationale as ImageEncoder:
            # small per-client datasets can't safely fine-tune all 110M BERT params.
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            n_layers = len(self.bert.encoder.layer)
            n_frozen = max(n_layers - config.TEXT_UNFROZEN_LAYERS, 0)
            for layer in self.bert.encoder.layer[:n_frozen]:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        """Returns [CLS] token embedding: B×768"""
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state[:, 0, :]   # CLS token


# ─────────────────────────────────────────────────────────────────────────────
# Cross-modal Attention Fusion
# ─────────────────────────────────────────────────────────────────────────────

class AttentionFusionModule(nn.Module):
    """
    Projects image and text features into a shared space, then applies
    Multi-Head Self-Attention over the two modality tokens before pooling.
    """

    def __init__(self, img_dim: int, txt_dim: int,
                 fusion_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.fusion_dim = fusion_dim

        # project each modality to fusion_dim
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
        )

        # self-attention over two tokens [img_token, txt_token]
        self.attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm     = nn.LayerNorm(fusion_dim)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, img_feat: torch.Tensor,
                txt_feat: torch.Tensor) -> torch.Tensor:
        """
        img_feat: B×img_dim
        txt_feat: B×txt_dim
        → fused:  B×fusion_dim
        """
        img_tok = self.img_proj(img_feat).unsqueeze(1)  # B×1×fusion_dim
        txt_tok = self.txt_proj(txt_feat).unsqueeze(1)  # B×1×fusion_dim

        tokens = torch.cat([img_tok, txt_tok], dim=1)   # B×2×fusion_dim

        attn_out, _ = self.attention(tokens, tokens, tokens)   # B×2×fusion_dim
        attn_out    = self.norm(tokens + self.dropout(attn_out))

        # mean-pool the two attended tokens → B×fusion_dim
        fused = attn_out.mean(dim=1)
        return fused


# ─────────────────────────────────────────────────────────────────────────────
# Full Multi-modal Model
# ─────────────────────────────────────────────────────────────────────────────

class MultiModalSkinClassifier(nn.Module):
    """
    End-to-end model:
      ResNet50 (image) + mBERT (text, English/Bangla) → AttentionFusion → MLP → class logits
    """

    def __init__(
        self,
        num_classes:     int   = config.NUM_CLASSES,
        fusion_dim:      int   = 512,
        num_heads:       int   = config.ATTENTION_HEADS,
        dropout:         float = config.DROPOUT_RATE,
        freeze_image:    bool  = False,
        freeze_text:     bool  = False,
    ):
        super().__init__()

        self.image_encoder = ImageEncoder(
            freeze_backbone=freeze_image,
            freeze_early_layers=config.FREEZE_IMAGE_EARLY_LAYERS,
        )
        self.text_encoder  = TextEncoder(
            freeze_backbone=freeze_text,
            freeze_early_layers=config.FREEZE_TEXT_EARLY_LAYERS,
        )

        self.fusion = AttentionFusionModule(
            img_dim    = config.IMAGE_FEAT_DIM,
            txt_dim    = config.TEXT_FEAT_DIM,
            fusion_dim = fusion_dim,
            num_heads  = num_heads,
            dropout    = dropout,
        )

        # classifier head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, config.CLASSIFIER_HIDDEN),
            nn.BatchNorm1d(config.CLASSIFIER_HIDDEN),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(config.CLASSIFIER_HIDDEN, num_classes),
        )

    def forward(
        self,
        images:         torch.Tensor,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        drop_modality:  str = None,      # None | "text" | "image"  (ablation / analysis)
    ) -> torch.Tensor:
        """
        images:         B×3×224×224
        input_ids:      B×MAX_TEXT_LEN (English or Bangla tokens)
        attention_mask: B×MAX_TEXT_LEN
        → logits:       B×NUM_CLASSES
        """
        img_feat  = self.image_encoder(images)                        # B×2048
        txt_feat  = self.text_encoder(input_ids, attention_mask)      # B×768

        # Modality masking:
        #  - explicit (evaluation): drop_modality="text" or "image"
        #  - random  (training)   : modality dropout, so the fusion head must learn to
        #    use BOTH image and text, and cannot lean on only one of them.
        if drop_modality == "text":
            txt_feat = torch.zeros_like(txt_feat)
        elif drop_modality == "image":
            img_feat = torch.zeros_like(img_feat)
        elif self.training:
            r = torch.rand(img_feat.size(0), 1, device=img_feat.device)
            p_t, p_i = config.MODALITY_DROPOUT_TEXT, config.MODALITY_DROPOUT_IMAGE
            txt_feat = txt_feat * (r >= p_t).float()
            img_feat = img_feat * ((r < p_t) | (r >= p_t + p_i)).float()

        fused     = self.fusion(img_feat, txt_feat)                   # B×fusion_dim
        logits    = self.classifier(fused)                            # B×NUM_CLASSES
        return logits

    def get_feature_params(self):
        """Return (backbone_params, head_params) for differential LR."""
        backbone_params = (
            list(self.image_encoder.parameters()) +
            list(self.text_encoder.parameters())
        )
        head_params = (
            list(self.fusion.parameters()) +
            list(self.classifier.parameters())
        )
        return backbone_params, head_params


# ─────────────────────────────────────────────────────────────────────────────
# Baseline models (image-only and text-only)
# ─────────────────────────────────────────────────────────────────────────────

class ImageOnlyClassifier(nn.Module):
    """ResNet50 → linear classifier (baseline)."""

    def __init__(self, num_classes: int = config.NUM_CLASSES, dropout: float = config.DROPOUT_RATE):
        super().__init__()
        self.encoder    = ImageEncoder(freeze_early_layers=config.FREEZE_IMAGE_EARLY_LAYERS)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(config.IMAGE_FEAT_DIM, num_classes),
        )

    def forward(self, images, input_ids=None, attention_mask=None):
        return self.classifier(self.encoder(images))


class TextOnlyClassifier(nn.Module):
    """mBERT CLS → linear classifier (baseline, now multilingual)."""

    def __init__(self, num_classes: int = config.NUM_CLASSES, dropout: float = config.DROPOUT_RATE):
        super().__init__()
        self.encoder    = TextEncoder(freeze_early_layers=config.FREEZE_TEXT_EARLY_LAYERS)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(config.TEXT_FEAT_DIM, num_classes),
        )

    def forward(self, images=None, input_ids=None, attention_mask=None):
        return self.classifier(self.encoder(input_ids, attention_mask))


def build_model(model_type: str = "multimodal") -> nn.Module:
    """Factory: 'multimodal' | 'image_only' | 'text_only'"""
    if model_type == "multimodal":
        return MultiModalSkinClassifier()
    elif model_type == "image_only":
        return ImageOnlyClassifier()
    elif model_type == "text_only":
        return TextOnlyClassifier()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")