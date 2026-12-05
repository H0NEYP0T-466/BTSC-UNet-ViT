"""
Deployable-model registry with lazy, thread-safe loading.

Why this exists
---------------
The system now ships two classifiers (EfficientNetV2-B2, ViT) and two segmenters
(U-Net++, U-Net). Loading all four at boot would cost ~1.5 GB of RAM and slow
startup for models a given request may never touch, so nothing here is
constructed at import time. A model is built the first time it is actually
requested, guarded by a lock so two concurrent requests cannot load it twice,
and then kept warm for the rest of the process lifetime.

Importing this module deliberately imports no torch/timm — only the descriptor
table. The heavy modules are imported inside the loader functions.
"""
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# One lock per model key: a slow U-Net++ load must not block an EfNet request.
_locks: Dict[str, threading.Lock] = {}
_lock_guard = threading.Lock()
_instances: Dict[str, object] = {}


def _lock_for(key: str) -> threading.Lock:
    with _lock_guard:
        if key not in _locks:
            _locks[key] = threading.Lock()
        return _locks[key]


# --------------------------------------------------------------------------
# Loaders (import heavy deps only when this model is actually requested)
# --------------------------------------------------------------------------
def _load_effnetv2b2():
    from app.models.effnetv2b2.infer_effnetv2b2 import get_effnetv2b2_inference
    return get_effnetv2b2_inference()


def _load_vit():
    from app.models.vit.infer_vit import get_vit_inference
    return get_vit_inference()


def _load_unetpp():
    from app.models.effnetv2s_unetpp.infer_effnetv2s_unetpp import get_unetpp_inference
    return get_unetpp_inference()


def _load_unet():
    from app.models.unet_tumor.infer_unet_tumor import get_unet_tumor_inference
    return get_unet_tumor_inference()


# --------------------------------------------------------------------------
# Descriptors
# --------------------------------------------------------------------------
CLASSIFIERS: Dict[str, dict] = {
    "effnetv2b2": {
        "key": "effnetv2b2",
        "kind": "classifier",
        "label": "EfficientNetV2-B2",
        "short": "EffNetV2-B2",
        "params": 8_692_722,
        "input_size": settings.EFFNETV2B2_IMAGE_SIZE,
        "description": "CNN baseline — fastest on CPU",
        "checkpoint": str(settings.CHECKPOINTS_EFFNETV2B2 / settings.EFFNETV2B2_CHECKPOINT_NAME),
        "loader": _load_effnetv2b2,
    },
    "vit": {
        "key": "vit",
        "kind": "classifier",
        "label": "Vision Transformer (ViT-B/16)",
        "short": "ViT-B/16",
        "params": 85_801_732,
        "input_size": settings.VIT_IMAGE_SIZE,
        "description": "Transformer — more robust under domain shift",
        "checkpoint": str(settings.CHECKPOINTS_VIT / settings.VIT_CHECKPOINT_NAME),
        "loader": _load_vit,
    },
}

SEGMENTERS: Dict[str, dict] = {
    "unetpp": {
        "key": "unetpp",
        "kind": "segmenter",
        "label": "EfficientNetV2-S U-Net++ (scSE)",
        "short": "U-Net++",
        "params": None,  # measured on first load
        "input_size": settings.UNETPP_IMAGE_SIZE,
        "description": "Nested decoder with scSE attention — best boundary quality",
        "checkpoint": str(settings.CHECKPOINTS_UNETPP / settings.UNETPP_CHECKPOINT_NAME),
        "loader": _load_unetpp,
    },
    "unet": {
        "key": "unet",
        "kind": "segmenter",
        "label": "U-Net (ResNet-style encoder)",
        "short": "U-Net",
        "params": None,
        "input_size": 256,
        "description": "Original single-pass U-Net segmenter",
        "checkpoint": str(settings.CHECKPOINTS_UNET_TUMOR / settings.UNET_TUMOR_CHECKPOINT_NAME),
        "loader": _load_unet,
    },
}

_ALL = {**CLASSIFIERS, **SEGMENTERS}


class UnknownModelError(ValueError):
    """Raised when a requested model key is not registered."""

    def __init__(self, key: str, kind: str, valid: List[str]):
        self.key = key
        self.kind = kind
        self.valid = valid
        super().__init__(f"Unknown {kind} '{key}'. Available: {', '.join(valid)}")


def resolve_classifier(name: Optional[str]) -> str:
    """Validate a classifier key, falling back to the configured default."""
    if not name:
        return settings.DEFAULT_CLASSIFIER
    if name not in CLASSIFIERS:
        raise UnknownModelError(name, "classifier", sorted(CLASSIFIERS))
    return name


def resolve_segmenter(name: Optional[str]) -> str:
    """Validate a segmenter key, falling back to the configured default."""
    if not name:
        return settings.DEFAULT_SEGMENTER
    if name not in SEGMENTERS:
        raise UnknownModelError(name, "segmenter", sorted(SEGMENTERS))
    return name


def _get(key: str) -> Any:
    """Load a model on first request; subsequent calls return the warm instance."""
    if key in _instances:
        return _instances[key]

    descriptor = _ALL.get(key)
    if descriptor is None:
        raise UnknownModelError(key, "model", sorted(_ALL))

    lock = _lock_for(key)
    with lock:
        # Double-checked: another thread may have finished while we waited.
        if key in _instances:
            return _instances[key]

        logger.info(f"Lazy-loading model '{key}'", extra={
            'image_id': None, 'path': descriptor["checkpoint"], 'stage': 'registry_load'
        })
        instance = descriptor["loader"]()
        _instances[key] = instance
        logger.info(f"Model '{key}' is now resident", extra={
            'image_id': None, 'path': descriptor["checkpoint"], 'stage': 'registry_load'
        })
        return instance


def get_classifier(name: Optional[str] = None) -> Any:
    """Return the requested classifier instance, loading it if necessary."""
    return _get(resolve_classifier(name))


def get_segmenter(name: Optional[str] = None) -> Any:
    """Return the requested segmenter instance, loading it if necessary."""
    return _get(resolve_segmenter(name))


def is_loaded(key: str) -> bool:
    return key in _instances


def describe() -> Dict[str, object]:
    """Catalogue for the UI: what exists, what is warm, what the defaults are."""
    def row(d):
        return {
            "key": d["key"],
            "kind": d["kind"],
            "label": d["label"],
            "short": d["short"],
            "description": d["description"],
            "params": d["params"],
            "input_size": d["input_size"],
            "checkpoint_present": Path(d["checkpoint"]).exists(),
            "loaded": is_loaded(d["key"]),
        }

    return {
        "classifiers": [row(d) for d in CLASSIFIERS.values()],
        "segmenters": [row(d) for d in SEGMENTERS.values()],
        "defaults": {
            "classifier": settings.DEFAULT_CLASSIFIER,
            "segmenter": settings.DEFAULT_SEGMENTER,
            "skip_preprocessing": settings.DEFAULT_SKIP_PREPROCESSING,
        },
    }
