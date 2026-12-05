"""
EfficientNetV2-S U-Net++ inference module for tumor segmentation.

Same input/output contract as the U-Net segmenter, so the pipeline and the UI
can switch between the two without special-casing:

    in : image (RGB or grayscale, any size)
    out: {'mask', 'overlay', 'segmented', 'heatmap', 'probability_map'}

Input contract matches training: 256x256 RGB, ImageNet mean/std, sigmoid > 0.5.
"""
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402  (needs the Agg backend first)

from app.config import settings
from app.models.effnetv2s_unetpp.model import get_unetpp_model
from app.utils.imaging import create_overlay, crop_to_bounding_box
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Below this many predicted pixels the binary mask is nearly invisible, so the
# probability map is shown instead (mirrors the U-Net segmenter's behaviour).
MIN_TUMOR_PIXELS_THRESHOLD = 100


def _hot_colormap():
    """'hot' colourmap across matplotlib versions (get_cmap is deprecated)."""
    try:
        return matplotlib.colormaps["hot"]
    except Exception:
        return cm.get_cmap("hot")


class UNetPPInference:
    """EfficientNetV2-S U-Net++ inference for tumor segmentation."""

    MODEL_KEY = "unetpp"
    DISPLAY_NAME = "EfficientNetV2-S U-Net++ (scSE)"

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = checkpoint_path or str(
            settings.CHECKPOINTS_UNETPP / settings.UNETPP_CHECKPOINT_NAME
        )
        self.image_size = settings.UNETPP_IMAGE_SIZE
        self.threshold = settings.SEGMENTATION_THRESHOLD
        self.meta: Dict[str, object] = {}

        logger.info(f"Initializing U-Net++ inference on device: {self.device}", extra={
            'image_id': None,
            'path': self.checkpoint_path,
            'stage': 'unetpp_init'
        })

        self.model = self._load_model()
        self.model.eval()

        logger.info("U-Net++ model loaded and ready for inference", extra={
            'image_id': None,
            'path': self.checkpoint_path,
            'stage': 'unetpp_init'
        })

    def _load_model(self) -> torch.nn.Module:
        model = get_unetpp_model().to(self.device)

        checkpoint_file = Path(self.checkpoint_path)
        if not checkpoint_file.exists():
            logger.warning(
                f"Checkpoint not found at {self.checkpoint_path}, using untrained model",
                extra={'image_id': None, 'path': self.checkpoint_path, 'stage': 'unetpp_load'}
            )
            return model

        # Saved with torch.save(...) under a .zip name — torch reads it directly.
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint

        try:
            model.load_state_dict(state_dict, strict=True)
            logger.info("U-Net++ checkpoint loaded (strict=True)", extra={
                'image_id': None, 'path': self.checkpoint_path, 'stage': 'unetpp_load'
            })
        except RuntimeError as exc:
            logger.error(
                f"Strict load failed for U-Net++, falling back to non-strict: {exc}",
                extra={'image_id': None, 'path': self.checkpoint_path, 'stage': 'unetpp_load'}
            )
            model.load_state_dict(state_dict, strict=False)

        if isinstance(checkpoint, dict):
            self.meta = {
                'epoch': checkpoint.get('epoch'),
                'best_dice': checkpoint.get('best_dice'),
            }
        return model

    def _to_rgb(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.shape[2] == 1:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        return image

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Image -> (1, 3, 256, 256) tensor, ImageNet-normalized (matches training)."""
        rgb = self._to_rgb(image)
        resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (resized.astype(np.float32) / 255.0 - mean) / std

        tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).float()
        return tensor.to(self.device)

    def postprocess_mask(self, probability: np.ndarray, original_size: tuple) -> np.ndarray:
        """Probability map (H,W in [0,1]) -> binary mask at the original size."""
        prob_resized = cv2.resize(
            probability, (original_size[1], original_size[0]), interpolation=cv2.INTER_LINEAR
        )
        binary_mask = (prob_resized > self.threshold).astype(np.uint8) * 255

        if np.sum(binary_mask > 0) < MIN_TUMOR_PIXELS_THRESHOLD:
            return (prob_resized * 255).astype(np.uint8)
        return binary_mask

    def segment_image(self, image: np.ndarray, image_id: Optional[str] = None) -> Dict[str, np.ndarray]:
        start_time = time.time()
        logger.info("U-Net++ segmentation started", extra={
            'image_id': image_id, 'path': None, 'stage': 'unetpp_inference'
        })

        original_size = image.shape if len(image.shape) == 2 else image.shape[:2]

        rgb = self._to_rgb(image)
        input_tensor = self.preprocess_image(rgb)

        with torch.no_grad():
            logits = self.model(input_tensor)

        prob_map = torch.sigmoid(logits).cpu().numpy()[0, 0]
        mask = self.postprocess_mask(prob_map, original_size)

        prob_map_resized = cv2.resize(
            prob_map, (original_size[1], original_size[0]), interpolation=cv2.INTER_LINEAR
        )
        mask_area_pct = (np.sum(mask > 0) / mask.size) * 100

        colormap = _hot_colormap()
        heatmap_rgb = (colormap(prob_map_resized)[:, :, :3] * 255).astype(np.uint8)

        overlay = create_overlay(image, mask, alpha=0.5, color=(0, 255, 0))
        heatmap_overlay = cv2.addWeighted(rgb, 0.6, heatmap_rgb, 0.4, 0)
        segmented = crop_to_bounding_box(image, mask, padding=10)

        duration = time.time() - start_time
        logger.info(
            f"U-Net++ inference completed in {duration:.3f}s, mask_area={mask_area_pct:.3f}%",
            extra={'image_id': image_id, 'path': None, 'stage': 'unetpp_inference'}
        )

        return {
            'mask': mask,
            'overlay': overlay,
            'segmented': segmented,
            'heatmap': heatmap_overlay,
            'probability_map': (prob_map_resized * 255).astype(np.uint8),
            'mask_area_pct': float(mask_area_pct),
            'model': self.MODEL_KEY,
            'model_name': self.DISPLAY_NAME,
            'duration_seconds': duration,
        }


# Singleton instance
_unetpp_inference = None


def get_unetpp_inference() -> UNetPPInference:
    """Get singleton U-Net++ inference instance."""
    global _unetpp_inference
    if _unetpp_inference is None:
        _unetpp_inference = UNetPPInference()
    return _unetpp_inference
