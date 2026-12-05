"""
EfficientNetV2-B2 inference module for brain tumor classification.

Drop-in replacement for the ViT classifier: same input contract (224x224 RGB,
ImageNet normalization), same output contract (class / confidence / logits /
probabilities), so the pipeline can swap backbones without touching callers.
"""
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from app.config import settings
from app.models.effnetv2b2.model import get_effnetv2b2_model, strip_backbone_prefix
from app.utils.logger import get_logger

logger = get_logger(__name__)


class EffNetV2B2Inference:
    """EfficientNetV2-B2 inference class for brain tumor classification."""

    MODEL_KEY = "effnetv2b2"
    DISPLAY_NAME = "EfficientNetV2-B2"

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = checkpoint_path or str(
            settings.CHECKPOINTS_EFFNETV2B2 / settings.EFFNETV2B2_CHECKPOINT_NAME
        )
        self.class_names = settings.VIT_CLASS_NAMES
        self.meta: Dict[str, object] = {}

        logger.info(f"Initializing EfficientNetV2-B2 inference on device: {self.device}", extra={
            'image_id': None,
            'path': self.checkpoint_path,
            'stage': 'effnetv2b2_init'
        })

        self.model = self._load_model()
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((settings.EFFNETV2B2_IMAGE_SIZE, settings.EFFNETV2B2_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        logger.info("EfficientNetV2-B2 model loaded and ready for inference", extra={
            'image_id': None,
            'path': self.checkpoint_path,
            'stage': 'effnetv2b2_init'
        })

    def _load_model(self) -> torch.nn.Module:
        model = get_effnetv2b2_model(pretrained=False).to(self.device)

        checkpoint_file = Path(self.checkpoint_path)
        if not checkpoint_file.exists():
            logger.warning(
                f"Checkpoint not found at {self.checkpoint_path}, using untrained model",
                extra={'image_id': None, 'path': self.checkpoint_path, 'stage': 'effnetv2b2_load'}
            )
            return model

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        raw_state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
        state_dict = strip_backbone_prefix(raw_state)

        try:
            model.load_state_dict(state_dict, strict=True)
            logger.info("EfficientNetV2-B2 checkpoint loaded (strict=True)", extra={
                'image_id': None, 'path': self.checkpoint_path, 'stage': 'effnetv2b2_load'
            })
        except RuntimeError as exc:
            logger.error(
                f"Strict load failed for EfficientNetV2-B2, falling back to non-strict: {exc}",
                extra={'image_id': None, 'path': self.checkpoint_path, 'stage': 'effnetv2b2_load'}
            )
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            logger.warning(
                f"Non-strict load: missing={len(missing)} unexpected={len(unexpected)}",
                extra={'image_id': None, 'path': self.checkpoint_path, 'stage': 'effnetv2b2_load'}
            )

        if isinstance(checkpoint, dict):
            self.meta = {
                'epoch': checkpoint.get('epoch'),
                'best_macro_f1': checkpoint.get('best_macro_f1'),
                'val_accuracy': checkpoint.get('val_accuracy'),
                'params': checkpoint.get('params'),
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
        """Image -> (1, 3, 224, 224) tensor, ImageNet-normalized."""
        return self.transform(self._to_rgb(image)).unsqueeze(0).to(self.device)

    def classify(self, image: np.ndarray, image_id: Optional[str] = None) -> Dict[str, any]:
        start_time = time.time()
        logger.info("EfficientNetV2-B2 classification started", extra={
            'image_id': image_id, 'path': None, 'stage': 'effnetv2b2_inference'
        })

        input_tensor = self.preprocess_image(image)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probabilities = F.softmax(logits, dim=1)

        confidence, predicted_idx = torch.max(probabilities, 1)
        predicted_class = self.class_names[predicted_idx.item()]
        confidence_value = float(confidence.item())

        duration = time.time() - start_time
        logger.info(
            f"EfficientNetV2-B2 classification completed: class={predicted_class}, "
            f"confidence={confidence_value:.4f}, duration={duration:.3f}s",
            extra={'image_id': image_id, 'path': None, 'stage': 'effnetv2b2_inference'}
        )

        return {
            'class': predicted_class,
            'confidence': confidence_value,
            'logits': logits[0].cpu().numpy().tolist(),
            'probabilities': probabilities[0].cpu().numpy().tolist(),
            'model': self.MODEL_KEY,
            'model_name': self.DISPLAY_NAME,
            'duration_seconds': duration,
        }


# Singleton instance
_effnetv2b2_inference = None


def get_effnetv2b2_inference() -> EffNetV2B2Inference:
    """Get singleton EfficientNetV2-B2 inference instance."""
    global _effnetv2b2_inference
    if _effnetv2b2_inference is None:
        _effnetv2b2_inference = EffNetV2B2Inference()
    return _effnetv2b2_inference
