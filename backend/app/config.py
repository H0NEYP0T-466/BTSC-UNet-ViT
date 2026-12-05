"""
Configuration settings for BTSC-UNet-ViT backend. 
Automatically detects Colab environment and adjusts dataset paths. 
"""
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings


def detect_environment_base() -> Path:
    """
    Detect if running inside Google Colab. 
    If /content exists, assume Colab and use that as root.
    Else, use current project directory.
    """
    if Path("/content").exists():
        return Path("/content")  # Colab root
    return Path(__file__).resolve().parent.parent  # backend root


class Settings(BaseSettings):
    """Application settings."""

    # Application
    APP_NAME: str = "BTSC-UNet-ViT"
    APP_VERSION:  str = "1.0.0"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"

    # API
    API_PREFIX: str = "/api"
    CORS_ORIGINS: List[str] = ["*"]

    # Environment-aware base directory
    BASE_DIR: Path = detect_environment_base()

    # Resource directories
    RESOURCES_DIR: Path = BASE_DIR / "resources"
    CHECKPOINTS_DIR: Path = RESOURCES_DIR / "checkpoints"
    UPLOADS_DIR:  Path = RESOURCES_DIR / "uploads"
    ARTIFACTS_DIR: Path = RESOURCES_DIR / "artifacts"

    # Dataset roots (adjusted for Colab local folder)
    DATASET_ROOT: Path = BASE_DIR / "UNet_Dataset"
    # ViT classification dataset (raw images organized by class: notumor, glioma, meningioma, pituitary)
    VIT_DATASET_ROOT: Path = BASE_DIR / "dataset" / "Vit_Dataset"
    # Legacy path for backward compatibility (was used for segmented outputs, now deprecated)
    SEGMENTED_DATASET_ROOT: Path = DATASET_ROOT / "Vit_Dataset"

    # Model checkpoint directories
    CHECKPOINTS_VIT: Path = CHECKPOINTS_DIR / "vit"
    CHECKPOINTS_UNET_TUMOR: Path = CHECKPOINTS_DIR / "unet_tumor"
    CHECKPOINTS_EFFNETV2B2: Path = CHECKPOINTS_DIR / "effnetv2b2"
    CHECKPOINTS_UNETPP: Path = CHECKPOINTS_DIR / "unetpp"
    VIT_CHECKPOINT_NAME: str = "vit_best.pth"
    UNET_TUMOR_CHECKPOINT_NAME: str = "unet_tumor_best.pth"
    EFFNETV2B2_CHECKPOINT_NAME: str = "effnetv2b2_best.pth"
    UNETPP_CHECKPOINT_NAME: str = "effnetv2s_unetpp_best.zip"

    # Deployable model selection (keys resolved by app.models.registry)
    DEFAULT_CLASSIFIER: str = "effnetv2b2"
    DEFAULT_SEGMENTER: str = "unetpp"
    # Preprocessing is OFF by default: the classifiers were trained on source
    # scans, and running the six-stage enhancement on them costs accuracy
    # (measured: -4.14 pp ViT, -10.00 pp EffNetV2-B2 on the same test split).
    DEFAULT_SKIP_PREPROCESSING: bool = True

    # UNet Tumor settings (PNG images - RGB)
    UNET_TUMOR_IN_CHANNELS: int = 3  # RGB images
    UNET_TUMOR_OUT_CHANNELS: int = 1
    UNET_TUMOR_CHANNELS: tuple = (32, 64, 128, 256, 512)
    UNET_TUMOR_DROPOUT: float = 0.2  # Dropout to prevent overfitting
    UNET_TUMOR_DATASET_ROOT: Path = BASE_DIR / "dataset" / "UNet_Tumor_Dataset"

    # EfficientNetV2-B2 classifier
    EFFNETV2B2_MODEL_NAME: str = "tf_efficientnetv2_b2"
    EFFNETV2B2_NUM_CLASSES: int = 4
    EFFNETV2B2_IMAGE_SIZE: int = 224

    # EfficientNetV2-S U-Net++ segmenter
    UNETPP_ENCODER_NAME: str = "tu-tf_efficientnetv2_s.in21k_ft_in1k"
    UNETPP_IMAGE_SIZE: int = 256

    # Vision Transformers
    VIT_MODEL_NAME: str = "vit_base_patch16_224"
    VIT_NUM_CLASSES:  int = 4
    VIT_IMAGE_SIZE: int = 224
    VIT_CLASS_NAMES: List[str] = ["notumor", "glioma", "meningioma", "pituitary"]

    # Training settings
    BATCH_SIZE: int = 16  # ✅ Increased from 8 to 16 for better GPU utilization (15GB GPU RAM)
    NUM_EPOCHS: int = 50  # ✅ Increased from 20 to 50 for better convergence with extreme class imbalance
    LEARNING_RATE: float = 1e-4
    NUM_WORKERS: int = 2  # Reduced from 4 to 2 (per system warning)
    SEED: int = 42

    # Preprocessing parameters
    CLAHE_CLIP_LIMIT: float = 1.5  # Reduced from 2.0 to 1.5 to preserve image details
    CLAHE_TILE_GRID_SIZE: tuple = (8, 8)
    MEDIAN_KERNEL_SIZE: int = 3
    NLM_H: int = 8  # Reduced from 10 to 8 for less blur
    UNSHARP_RADIUS: float = 1.0  # Reduced from 1.5 to 1.0 to prevent over-sharpening
    UNSHARP_AMOUNT: float = 1.0  # Reduced from 1.5 to 1.0 to preserve fine details
    MOTION_PRESERVE_DETAIL: bool = True  # Use minimal edge-preserving bilateral filter
    
    # Segmentation post-processing parameters
    SEGMENTATION_MIN_AREA: int = 100  # Minimum area for connected components (pixels)
    SEGMENTATION_THRESHOLD: float = 0.5  # Threshold for binary segmentation

    class Config:
        env_file = ".env"
        case_sensitive = True


# Initialize settings
settings = Settings()

# Ensure required directories exist
settings.RESOURCES_DIR.mkdir(parents=True, exist_ok=True)
settings.CHECKPOINTS_VIT.mkdir(parents=True, exist_ok=True)
settings.CHECKPOINTS_UNET_TUMOR.mkdir(parents=True, exist_ok=True)
settings.CHECKPOINTS_EFFNETV2B2.mkdir(parents=True, exist_ok=True)
settings.CHECKPOINTS_UNETPP.mkdir(parents=True, exist_ok=True)
settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)