"""
Preprocessing utilities: image transforms only.

NOTE: the old class-conditioned synthetic text generator was REMOVED on purpose.
It wrote a different template per diagnosis (including words like "actinic keratosis"),
so the text leaked the label. Clinical text now comes from the pre-built CSV columns
symptom_text_en / symptom_text_bn (see scripts/generate_synthetic_metadata.py).
"""

from torchvision import transforms
import config


def build_image_transforms():
    """Return (train_transform, eval_transform) torchvision pipelines."""

    train_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])

    return train_transform, eval_transform
