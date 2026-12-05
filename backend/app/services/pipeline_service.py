"""
Pipeline service for orchestrating preprocessing, classification and
conditional tumor segmentation.

Model choice
------------
The classifier and segmenter are selected per request from
``app.models.registry``. Nothing is loaded until the request that needs it, and
a warm model is reused for the life of the process. Both stages default to the
configured pair (EffNetV2-B2 for classification, U-Net++ for segmentation).
"""
import time
from typing import Any, Dict, Optional

import numpy as np

from app.config import settings
from app.models import registry
from app.services.storage_service import get_storage_service
from app.utils.logger import get_logger
from app.utils.preprocessing import preprocess_pipeline

logger = get_logger(__name__)

# Constants for no tumor classification (supports legacy and current naming)
NO_TUMOR_CLASSES = {'notumor', 'no_tumor'}


class PipelineService:
    """Service for orchestrating the full inference pipeline."""

    def __init__(self):
        self.storage = get_storage_service()
        # Models are NOT loaded here — registry.get_* loads on first use.
        logger.info("Pipeline service initialized (models load lazily)", extra={
            'image_id': None,
            'path': None,
            'stage': 'pipeline_init'
        })

    def run_inference(
        self,
        image: np.ndarray,
        skip_preprocessing: Optional[bool] = None,
        classifier: Optional[str] = None,
        segmenter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run the full inference pipeline for one image.

        Args:
            image: Input image (RGB or grayscale)
            skip_preprocessing: Skip the six-stage enhancement. Defaults to
                settings.DEFAULT_SKIP_PREPROCESSING (True — preprocessing off).
            classifier: Classifier key ('effnetv2b2' | 'vit')
            segmenter: Segmenter key ('unetpp' | 'unet')

        Returns:
            Dictionary with results, artifact URLs, which models ran, and timings.
        """
        start_time = time.time()

        if skip_preprocessing is None:
            skip_preprocessing = settings.DEFAULT_SKIP_PREPROCESSING

        classifier_key = registry.resolve_classifier(classifier)
        segmenter_key = registry.resolve_segmenter(segmenter)

        image_id = self.storage.generate_image_id()

        logger.info(
            f"Starting inference pipeline for {image_id} "
            f"(classifier={classifier_key}, segmenter={segmenter_key}, "
            f"skip_preprocessing={skip_preprocessing})",
            extra={'image_id': image_id, 'path': None, 'stage': 'pipeline_start'}
        )

        original_url = self.storage.save_upload(image, image_id)

        # ---- Step 1: preprocessing (optional) ----------------------------
        t0 = time.time()
        if skip_preprocessing:
            logger.info("Preprocessing skipped — raw image goes to the classifier", extra={
                'image_id': image_id, 'path': None, 'stage': 'pipeline_preprocess'
            })
            preprocess_urls: Dict[str, str] = {}
            model_input = image
        else:
            logger.info("Step 1: Preprocessing", extra={
                'image_id': image_id, 'path': None, 'stage': 'pipeline_preprocess'
            })
            preprocess_config = {
                'median_kernel_size': settings.MEDIAN_KERNEL_SIZE,
                'clahe_clip_limit': settings.CLAHE_CLIP_LIMIT,
                'clahe_tile_grid_size': settings.CLAHE_TILE_GRID_SIZE,
                'unsharp_radius': settings.UNSHARP_RADIUS,
                'unsharp_amount': settings.UNSHARP_AMOUNT,
                'preserve_detail': settings.MOTION_PRESERVE_DETAIL,
                'normalize_method': 'zscore',
                'use_nlm_denoising': True,
                'nlm_h': settings.NLM_H,
            }
            preprocessed = preprocess_pipeline(image, config=preprocess_config, image_id=image_id)

            preprocess_urls = {}
            for stage_name, stage_image in preprocessed.items():
                if isinstance(stage_image, dict):
                    continue
                url = self.storage.save_artifact(stage_image, image_id, stage_name)
                preprocess_urls[stage_name] = self.storage.get_artifact_url(url)

            model_input = preprocessed['normalized']
        preprocess_seconds = time.time() - t0

        # ---- Step 2: classification --------------------------------------
        t0 = time.time()
        logger.info(f"Step 2: classification with {classifier_key}", extra={
            'image_id': image_id, 'path': None, 'stage': 'pipeline_classify'
        })

        classifier_instance = registry.get_classifier(classifier_key)
        classification_results = classifier_instance.classify(model_input, image_id=image_id)
        predicted_class = classification_results['class']
        classify_seconds = time.time() - t0

        logger.info(
            f"Classification completed: class={predicted_class}, "
            f"confidence={classification_results['confidence']:.4f}",
            extra={'image_id': image_id, 'path': None, 'stage': 'pipeline_classify'}
        )

        # ---- Step 3: conditional segmentation ----------------------------
        t0 = time.time()
        tumor_segmentation_urls: Dict[str, str] = {}
        segmentation_results: Optional[Dict[str, Any]] = None

        if predicted_class in NO_TUMOR_CLASSES:
            logger.info("No tumor detected — skipping segmentation", extra={
                'image_id': image_id, 'path': None, 'stage': 'pipeline_skip_segment'
            })
        else:
            logger.info(
                f"Tumor detected ({predicted_class}) — segmenting with {segmenter_key}",
                extra={'image_id': image_id, 'path': None, 'stage': 'pipeline_tumor_segment'}
            )
            segmenter_instance = registry.get_segmenter(segmenter_key)
            segmentation_results = segmenter_instance.segment_image(model_input, image_id=image_id)

            for seg_type, seg_image in segmentation_results.items():
                if isinstance(seg_image, dict) or not isinstance(seg_image, np.ndarray):
                    continue
                url = self.storage.save_artifact(seg_image, image_id, f"tumor_{seg_type}")
                tumor_segmentation_urls[seg_type] = self.storage.get_artifact_url(url)
        segment_seconds = time.time() - t0

        # ---- Compile ------------------------------------------------------
        total_duration = time.time() - start_time

        logger.info(
            f"Pipeline completed in {total_duration:.3f}s: class={predicted_class} "
            f"({classifier_key}" + (f" + {segmenter_key})" if tumor_segmentation_urls else ")"),
            extra={'image_id': image_id, 'path': None, 'stage': 'pipeline_complete'}
        )

        result: Dict[str, Any] = {
            'image_id': image_id,
            'original_url': self.storage.get_artifact_url(original_url),
            'preprocessing': preprocess_urls,
            'classification': classification_results,
            'models': {
                'classifier': classifier_key,
                'classifier_name': registry.CLASSIFIERS[classifier_key]['label'],
                'segmenter': segmenter_key if tumor_segmentation_urls else None,
                'segmenter_name': (
                    registry.SEGMENTERS[segmenter_key]['label'] if tumor_segmentation_urls else None
                ),
                'preprocessing_applied': not skip_preprocessing,
            },
            'stage_durations': {
                'preprocessing': round(preprocess_seconds, 4),
                'classification': round(classify_seconds, 4),
                'segmentation': round(segment_seconds, 4),
            },
            'duration_seconds': total_duration,
            'log_context': {
                'image_id': image_id,
                'total_duration': total_duration,
            },
        }

        if tumor_segmentation_urls:
            result['tumor_segmentation'] = tumor_segmentation_urls

            # Report mask area for either segmenter: U-Net++ returns it, the
            # U-Net module does not, so fall back to measuring the mask here.
            mask_area_pct = None
            if segmentation_results:
                mask_area_pct = segmentation_results.get('mask_area_pct')
                mask = segmentation_results.get('mask')
                if mask_area_pct is None and isinstance(mask, np.ndarray):
                    mask_area_pct = float((np.sum(mask > 0) / mask.size) * 100)
            if mask_area_pct is not None:
                result['segmentation_stats'] = {'mask_area_pct': float(mask_area_pct)}

        return result


# Singleton instance
_pipeline_service = None


def get_pipeline_service() -> PipelineService:
    """Get singleton pipeline service instance."""
    global _pipeline_service
    if _pipeline_service is None:
        _pipeline_service = PipelineService()
    return _pipeline_service
