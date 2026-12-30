"""Qwen3-Embedding-0.6B text embedding on PNPU and shared hardware settings."""

from ._model import EmbeddingModel, EmbeddingResult
from ._native import (
    EmbeddingAuthorizationError,
    EmbeddingBackendError,
    EmbeddingBusyError,
    EmbeddingClosedError,
    EmbeddingInputError,
    EmbeddingInternalError,
    EmbeddingResourceError,
    EmbeddingUnsupportedFeatureError,
    UnsupportedFeatureError,
)
from ._runtime import CpuOptions, PnpuOptions, Runtime, RuntimeNativeError

__version__ = "2.0.0"
__all__ = [
    "CpuOptions",
    "EmbeddingAuthorizationError",
    "EmbeddingBackendError",
    "EmbeddingBusyError",
    "EmbeddingClosedError",
    "EmbeddingInputError",
    "EmbeddingInternalError",
    "EmbeddingModel",
    "EmbeddingResourceError",
    "EmbeddingResult",
    "EmbeddingUnsupportedFeatureError",
    "PnpuOptions",
    "Runtime",
    "RuntimeNativeError",
    "UnsupportedFeatureError",
]
