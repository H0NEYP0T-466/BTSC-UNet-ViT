"""
Classification router.
"""
import time
from typing import Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from app.schemas.responses import ClassifyResponse, LogContext
from app.utils.imaging import bytes_to_numpy
from app.models import registry
from app.config import settings
from app.services.storage_service import get_storage_service
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/classify", tags=["classification"])


@router.post("", response_model=ClassifyResponse)
async def classify_image(
    file: UploadFile = File(...),
    model: Optional[str] = Query(
        default=None,
        description=f"Classifier key ({', '.join(sorted(registry.CLASSIFIERS))}). "
                    f"Default: {settings.DEFAULT_CLASSIFIER}"
    ),
):
    """
    Classify brain tumor type in the uploaded image.

    Returns predicted class, confidence, and logits.
    Classes: notumor, glioma, meningioma, pituitary
    """
    start_time = time.time()

    try:
        classifier_key = registry.resolve_classifier(model)
    except registry.UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    logger.info(f"Received classification request: filename={file.filename}, classifier={classifier_key}", extra={
        'image_id': None,
        'path': file.filename,
        'stage': 'classify_request'
    })
    
    try:
        # Read image bytes
        contents = await file.read()
        image = bytes_to_numpy(contents)
        
        # Get services
        storage = get_storage_service()
        image_id = storage.generate_image_id()
        
        logger.info("Starting classification", extra={
            'image_id': image_id,
            'path': None,
            'stage': 'classify'
        })
        
        # Classify (model is loaded lazily on first use)
        classifier = registry.get_classifier(classifier_key)
        classification = classifier.classify(image, image_id=image_id)
        
        duration = time.time() - start_time
        
        logger.info(
            f"Classification completed in {duration:.3f}s: "
            f"class={classification['class']}, confidence={classification['confidence']:.4f}",
            extra={
                'image_id': image_id,
                'path': None,
                'stage': 'classify_complete'
            }
        )
        
        return ClassifyResponse(
            image_id=image_id,
            class_name=classification['class'],
            confidence=classification['confidence'],
            logits=classification['logits'],
            probabilities=classification['probabilities'],
            log_context=LogContext(
                image_id=image_id,
                duration=duration,
                stage='classify_complete'
            )
        )
    
    except Exception as e:
        logger.error(f"Classification failed: {e}", extra={
            'image_id': None,
            'path': file.filename,
            'stage': 'classify_error'
        })
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")
