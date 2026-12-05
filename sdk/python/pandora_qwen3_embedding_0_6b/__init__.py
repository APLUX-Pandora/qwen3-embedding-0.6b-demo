"""Qwen3-Embedding-0.6B inference and shared hardware settings."""

from ._model import EmbeddingModel, EmbeddingResult
from ._native import (
    EmbeddingAuthorizationError,
    EmbeddingBackendError,
    EmbeddingBusyError,
    EmbeddingClosedError,
    EmbeddingInputError,
    EmbeddingInternalError,
    EmbeddingResourceError,
)
from ._runtime import CpuOptions, QnnOptions, Runtime, RuntimeNativeError

__version__ = "1.1.0"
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
    "QnnOptions",
    "Runtime",
    "RuntimeNativeError",
]
