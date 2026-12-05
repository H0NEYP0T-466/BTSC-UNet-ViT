"""
Response schemas for API endpoints.
"""
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class LogContext(BaseModel):
    """Context information for logging."""
    image_id: Optional[str] = None
    duration: Optional[float] = None
    stage: Optional[str] = None


class PreprocessResponse(BaseModel):
    """Response for preprocessing endpoint."""
    image_id: str
    original_url: str
    grayscale_url: str
    denoised_url: str
    motion_reduced_url: str
    contrast_url: str
    sharpened_url: str
    normalized_url: str
    log_context: LogContext


class SegmentResponse(BaseModel):
    """Response for tumor segmentation endpoint."""
    image_id: str
    mask_url: str
    overlay_url: str
    segmented_url: str
    mask_area_pct: float
    log_context: LogContext


class ClassifyResponse(BaseModel):
    """Response for classification endpoint."""
    image_id: str
    class_name: str = Field(alias="class")
    confidence: float
    logits: List[float]
    probabilities: List[float]
    log_context: LogContext
    
    class Config:
        populate_by_name = True


class ModelInfo(BaseModel):
    """One deployable model as advertised to the UI."""
    key: str
    kind: str
    label: str
    short: str
    description: str
    params: Optional[int] = None
    input_size: int
    checkpoint_present: bool
    loaded: bool


class ModelDefaults(BaseModel):
    """Server-side defaults, so the UI can pre-select the right options."""
    classifier: str
    segmenter: str
    skip_preprocessing: bool


class ModelsResponse(BaseModel):
    """Catalogue of deployable models."""
    classifiers: List[ModelInfo]
    segmenters: List[ModelInfo]
    defaults: ModelDefaults


class InferenceResponse(BaseModel):
    """Response for full inference pipeline."""
    image_id: str
    original_url: str
    preprocessing: Dict[str, str]
    tumor_segmentation: Optional[Dict[str, str]] = None
    segmentation_stats: Optional[Dict[str, float]] = None
    classification: Dict[str, Any]
    models: Optional[Dict[str, Any]] = None
    stage_durations: Optional[Dict[str, float]] = None
    duration_seconds: float
    log_context: Dict[str, Any]


class HealthResponse(BaseModel):
    """Response for health check."""
    status: str
    version: str
    models_loaded: Dict[str, bool]
    models_available: Optional[Dict[str, bool]] = None
    defaults: Optional[Dict[str, Any]] = None
