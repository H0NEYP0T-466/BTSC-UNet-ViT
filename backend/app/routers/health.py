"""
Health check router.
"""
from fastapi import APIRouter

from app.config import settings
from app.models import registry
from app.schemas.responses import HealthResponse
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    ``models_loaded`` reports which models are currently resident in memory.
    Models load lazily, so every entry is False until a request needs that model
    — that is healthy, not an error. ``models_available`` reports whether each
    checkpoint file is actually on disk.
    """
    logger.info("Health check requested", extra={
        'image_id': None,
        'path': None,
        'stage': 'health_check'
    })

    catalogue = registry.describe()
    rows = catalogue["classifiers"] + catalogue["segmenters"]

    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        models_loaded={row["key"]: row["loaded"] for row in rows},
        models_available={row["key"]: row["checkpoint_present"] for row in rows},
        defaults=catalogue["defaults"],
    )
