import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from warnings import warn

import numpy as np

from . import _native
from ._native import (
    EmbeddingClosedError,
    EmbeddingInputError,
    EmbeddingResourceError,
    EmbeddingUnsupportedFeatureError,
)
from ._runtime import Runtime

_PROMPTS = {
    "query": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query"
        "\nQuery:"
    ),
    "document": "",
}


@dataclass(frozen=True)
class EmbeddingResult:
    """Encoded unit vectors together with token count and native timing statistics."""

    embeddings: np.ndarray
    prompt_tokens: int
    statistics: MappingProxyType


class EmbeddingModel:
    """Encode text as unit vectors with Qwen3-Embedding-0.6B on PNPU."""

    def __init__(self):
        raise TypeError("Load the model with EmbeddingModel.from_pretrained(...)")

    @classmethod
    def from_pretrained(
        cls,
        model_file,
        *,
        async_init=True,
        load_threads=3,
        runtime=None,
    ):
        """Load an encrypted Qwen3-Embedding-0.6B .pnpu model file."""
        if model_file is None:
            raise EmbeddingInputError("model_file is required (pass an explicit .pnpu file path)")
        if runtime is not None and not isinstance(runtime, Runtime):
            raise TypeError("runtime must be a Runtime or None")
        if not isinstance(async_init, bool):
            raise EmbeddingInputError("async_init must be a bool")
        if type(load_threads) is not int or load_threads <= 0:
            raise EmbeddingInputError("load_threads must be a positive integer")

        if runtime is not None:
            rt_kind = getattr(runtime, "_backend_kind", None)
            if rt_kind == "qnn":
                raise EmbeddingUnsupportedFeatureError(
                    "Runtime with QnnOptions is not supported by this PNPU SDK; "
                    "use Runtime() or Runtime(pnpu=PnpuOptions(...))"
                )

        model = cls.__new__(cls)
        model._handle = ctypes.c_void_p()
        model._runtime = None
        model._capabilities = None
        model._owns_runtime = runtime is None
        model._closed = False
        model._lock = Lock()
        model._pid = os.getpid()
        try:
            model._runtime = Runtime() if runtime is None else runtime
            model._lib = _native.library()

            mf_path = Path(os.path.abspath(os.path.expanduser(os.fspath(model_file))))
            if not mf_path.is_file():
                raise EmbeddingResourceError(f"PNPU model file not found: {mf_path}")
            opts = {
                "model_file": str(mf_path),
                "async_init": async_init,
                "load_threads": load_threads,
            }

            with model._runtime.borrow_handle() as native_runtime:
                _native.check(
                    model._lib,
                    model._lib.pandora_embedding_create_ex(
                        b"",
                        native_runtime,
                        json.dumps(opts).encode("utf-8"),
                        ctypes.byref(model._handle),
                    ),
                )

            q_ptr = ctypes.c_void_p()
            _native.check(
                model._lib,
                model._lib.pandora_embedding_query_json(model._handle, ctypes.byref(q_ptr)),
            )
            q_info = _native.take_json(model._lib, q_ptr)

            dims = int(q_info["dimensions"])
            max_tok = int(q_info["max_input_tokens"])
            max_conc = int(q_info.get("max_concurrency", 1))
            caps = {
                "text": True,
                "inputs": ("text",),
                "dimensions": dims,
                "embedding_dim": dims,
                "max_input_tokens": max_tok,
                "prompts": tuple(_PROMPTS),
                "normalized": True,
                "variable_dimensions": False,
                "encoding_statistics": True,
                "max_concurrency": max_conc,
                "backend": "pnpu",
                "model_format": q_info.get("model_format", "pnpu"),
                "lms_authorized": bool(q_info.get("lms_authorized", True)),
                "async_init": bool(q_info.get("async_init", async_init)),
                "load_threads": int(q_info.get("load_threads", load_threads)),
                "target": q_info.get("target", ""),
            }
            if "htp_sessions" in q_info:
                caps["htp_sessions"] = int(q_info["htp_sessions"])
            model._capabilities = MappingProxyType(caps)
        except BaseException:
            model.close()
            raise
        return model

    @property
    def capabilities(self):
        """Read-only description of inputs, vector width and token budget, read from the model."""
        return self._capabilities

    def encode_with_metadata(self, texts, *, prompt_name=None, prompt=None):
        """Encode text(s) and return EmbeddingResult(embeddings, prompt_tokens, statistics)."""
        self._check_process()
        with self._lock:
            if self._closed or not self._handle.value:
                raise EmbeddingClosedError("EmbeddingModel is closed")
            single = isinstance(texts, str)
            if single:
                texts = [texts]
            if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
                raise TypeError("texts must be a string or a list of strings")
            if not texts:
                raise EmbeddingInputError("texts must not be an empty list")
            prefix = _prefix(prompt_name, prompt)
            width = self._capabilities["dimensions"]
            request_started = perf_counter()
            result = np.empty(width if single else (len(texts), width), dtype=np.float32)

            encoded_bytes = []
            for text in texts:
                if "\x00" in text:
                    raise EmbeddingInputError("texts must not contain NUL characters")
                encoded_bytes.append((prefix + text).encode("utf-8"))
            c_texts = (ctypes.c_char_p * len(encoded_bytes))(*encoded_bytes)
            c_tokens = ctypes.c_uint64(0)
            t0 = perf_counter()
            _native.check(
                self._lib,
                self._lib.pandora_embedding_encode_texts(
                    self._handle,
                    c_texts,
                    len(encoded_bytes),
                    result.ctypes.data_as(_native._VECTOR_PTR),
                    len(encoded_bytes) * width,
                    ctypes.byref(c_tokens),
                ),
            )
            native_ms = (perf_counter() - t0) * 1000.0
            total_tokens = int(c_tokens.value)

            total_ms = (perf_counter() - request_started) * 1000.0
            stats = MappingProxyType({
                "prompt_tokens": total_tokens,
                "encode_ms": round(native_ms, 3),
                "total_native_request_ms": round(total_ms, 3),
            })
            return EmbeddingResult(embeddings=result, prompt_tokens=total_tokens, statistics=stats)

    def encode(self, texts, *, prompt_name=None, prompt=None):
        """Return independently owned float32 unit vectors in input order."""
        return self.encode_with_metadata(texts, prompt_name=prompt_name, prompt=prompt).embeddings

    def close(self):
        """Release the model and any Runtime it created."""
        if os.getpid() != self._pid:
            return
        with self._lock:
            self._closed = True
            if self._handle.value:
                _native.check(self._lib, self._lib.pandora_embedding_destroy(
                    ctypes.byref(self._handle),
                ))
            if self._owns_runtime and self._runtime is not None:
                self._runtime.close()
            self._runtime = None

    def _check_process(self):
        if os.getpid() != self._pid:
            raise EmbeddingClosedError("Load EmbeddingModel again after fork")

    def __enter__(self):
        self._check_process()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if not hasattr(self, "_pid"):
            return
        try:
            self.close()
        except (AttributeError, OSError, RuntimeError, ValueError) as exc:
            warn(f"EmbeddingModel cleanup failed: {exc}", ResourceWarning, stacklevel=2)


def _prefix(name, prompt):
    if name is not None and not isinstance(name, str):
        raise TypeError("prompt_name must be a string or None")
    if prompt is not None and not isinstance(prompt, str):
        raise TypeError("prompt must be a string or None")
    if name is not None:
        if prompt is not None:
            raise EmbeddingInputError("prompt_name and prompt are mutually exclusive")
        if name not in _PROMPTS:
            raise EmbeddingInputError(f"Unknown prompt name: {name!r}")
        return _PROMPTS[name]
    return "" if prompt is None else prompt
