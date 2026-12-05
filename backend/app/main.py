"""
Main FastAPI application for BTSC-UNet-ViT.
"""
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.config import settings
from app.logging_config import setup_logging
from app.models import registry
from app.routers import health, preprocessing, segmentation, classification
from app.schemas.responses import InferenceResponse, ModelsResponse
from app.services.pipeline_service import get_pipeline_service
from app.utils.imaging import bytes_to_numpy
from app.utils.logger import get_logger
import time

# Setup logging
setup_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)

# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Brain Tumor Segmentation and Classification using UNet and ViT",
    debug=settings.DEBUG
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for serving artifacts
app.mount("/files", StaticFiles(directory=str(settings.RESOURCES_DIR)), name="files")

# Include routers
app.include_router(health.router, prefix=settings.API_PREFIX)
app.include_router(preprocessing.router, prefix=settings.API_PREFIX)
app.include_router(segmentation.router, prefix=settings.API_PREFIX)
app.include_router(classification.router, prefix=settings.API_PREFIX)

logger.info(f"FastAPI application initialized: {settings.APP_NAME} v{settings.APP_VERSION}", extra={
    'image_id': None,
    'path': None,
    'stage': 'app_init'
})


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "BTSC-UNet-ViT API",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }


@app.post(f"{settings.API_PREFIX}/inference", response_model=InferenceResponse)
async def run_inference(
    file: UploadFile = File(...),
    skip_preprocessing: Optional[bool] = Query(
        default=None,
        description="Skip the six-stage enhancement. Defaults to the server setting (off)."
    ),
    classifier: Optional[str] = Query(
        default=None,
        description=f"Classifier key. One of: {', '.join(sorted(registry.CLASSIFIERS))}. "
                    f"Default: {settings.DEFAULT_CLASSIFIER}"
    ),
    segmenter: Optional[str] = Query(
        default=None,
        description=f"Segmenter key. One of: {', '.join(sorted(registry.SEGMENTERS))}. "
                    f"Default: {settings.DEFAULT_SEGMENTER}"
    ),
):
    """
    Run the full pipeline: (optional) preprocessing -> classification -> conditional segmentation.

    Models are chosen per request and loaded lazily on first use.
    """
    start_time = time.time()

    # Validate the requested models up front so a typo fails fast with the valid list.
    try:
        classifier_key = registry.resolve_classifier(classifier)
        segmenter_key = registry.resolve_segmenter(segmenter)
    except registry.UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    logger.info(
        f"Received full inference request: filename={file.filename}, "
        f"classifier={classifier_key}, segmenter={segmenter_key}, "
        f"skip_preprocessing={skip_preprocessing}",
        extra={
            'image_id': None,
            'path': file.filename,
            'stage': 'inference_request'
        }
    )

    try:
        # Read image bytes
        contents = await file.read()
        image = bytes_to_numpy(contents)

        # Run pipeline
        pipeline = get_pipeline_service()
        result = pipeline.run_inference(
            image,
            skip_preprocessing=skip_preprocessing,
            classifier=classifier_key,
            segmenter=segmenter_key,
        )
        
        duration = time.time() - start_time
        
        logger.info(
            f"Full inference pipeline completed in {duration:.3f}s",
            extra={
                'image_id': result['image_id'],
                'path': None,
                'stage': 'inference_complete'
            }
        )
        
        return InferenceResponse(**result)
    
    except Exception as e:
        logger.error(f"Inference pipeline failed: {e}", extra={
            'image_id': None,
            'path': file.filename,
            'stage': 'inference_error'
        })
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


@app.get(f"{settings.API_PREFIX}/models", response_model=ModelsResponse)
async def list_models():
    """List every deployable model, whether it is warm, and the server defaults."""
    return registry.describe()


@app.on_event("startup")
async def startup_event():
    """Startup event handler."""
    logger.info("Application startup", extra={
        'image_id': None,
        'path': None,
        'stage': 'startup'
    })
    logger.info(f"CORS origins: {settings.CORS_ORIGINS}", extra={
        'image_id': None,
        'path': None,
        'stage': 'startup'
    })
    
    # Models are lazy: report what is deployable, do not load anything here.
    catalogue = registry.describe()
    for kind in ("classifiers", "segmenters"):
        for row in catalogue[kind]:
            if row["checkpoint_present"]:
                logger.info(
                    f"{kind[:-1].capitalize()} available: {row['key']} ({row['label']})",
                    extra={'image_id': None, 'path': None, 'stage': 'startup'}
                )
            else:
                logger.warning(
                    f"{kind[:-1].capitalize()} '{row['key']}' has no checkpoint at "
                    f"{registry._ALL[row['key']]['checkpoint']} — it will fail if requested",
                    extra={'image_id': None, 'path': None, 'stage': 'startup'}
                )

    logger.info(
        f"Defaults: classifier={settings.DEFAULT_CLASSIFIER}, "
        f"segmenter={settings.DEFAULT_SEGMENTER}, "
        f"skip_preprocessing={settings.DEFAULT_SKIP_PREPROCESSING}",
        extra={'image_id': None, 'path': None, 'stage': 'startup'}
    )


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event handler."""
    logger.info("Application shutdown", extra={
        'image_id': None,
        'path': None,
        'stage': 'shutdown'
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8080,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
