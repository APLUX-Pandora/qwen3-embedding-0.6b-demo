import ctypes
from dataclasses import dataclass
import os
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from warnings import warn

import numpy as np
from tokenizers import Tokenizer

from . import _native
from ._native import EmbeddingClosedError, EmbeddingInputError, EmbeddingResourceError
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
    """Encode text as unit vectors with Qwen3-Embedding-0.6B."""

    def __init__(self):
        raise TypeError("Load the model with EmbeddingModel.from_pretrained(model_dir)")

    @classmethod
    def from_pretrained(cls, model_dir, *, runtime=None):
        """Load a local model directory and initialize the NPU."""
        if runtime is not None and not isinstance(runtime, Runtime):
            raise TypeError("runtime must be a Runtime or None")
        model = cls.__new__(cls)
        model._handle = ctypes.c_void_p()
        model._tokenizer = None
        model._runtime = None
        model._capabilities = None
        model._owns_runtime = runtime is None
        model._lock = Lock()
        model._pid = os.getpid()
        try:
            model._runtime = Runtime() if runtime is None else runtime
            model._lib = _native.library()
            with model._runtime.borrow_handle() as native_runtime:
                _native.check(model._lib, model._lib.pandora_embedding_create(
                    os.fsencode(os.path.abspath(os.path.expanduser(os.fspath(model_dir)))),
                    native_runtime, ctypes.byref(model._handle),
                ))
            info = _native.Info(struct_size=ctypes.sizeof(_native.Info))
            _native.check(model._lib, model._lib.pandora_embedding_get_info(model._handle, ctypes.byref(info)))
            try:
                tokenizer = Tokenizer.from_file(os.fsdecode(info.tokenizer_path))
            except Exception as exc:
                raise EmbeddingResourceError(f"Could not load tokenizer: {exc}") from exc
            tokenizer.no_truncation()
            tokenizer.no_padding()
            model._tokenizer = tokenizer
            model._capabilities = MappingProxyType({
                "text": True,
                "inputs": ("text",),
                "dimensions": info.dimensions,
                "embedding_dim": info.dimensions,
                "max_input_tokens": info.max_input_tokens,
                "prompts": tuple(_PROMPTS),
                "normalized": True,
                "variable_dimensions": False,
                "encoding_statistics": True,
                "max_concurrency": info.max_concurrency,
            })
        except BaseException:
            model.close()
            raise
        return model

    @property
    def capabilities(self):
        """Read-only description of inputs, vector width and token budget, read from the model package."""
        return self._capabilities

    def encode_with_metadata(self, texts, *, prompt_name=None, prompt=None):
        """Encode text(s) and return EmbeddingResult(embeddings, prompt_tokens, statistics)."""
        self._check_process()
        with self._lock:
            if self._tokenizer is None:
                raise EmbeddingClosedError("EmbeddingModel is closed")
            single = isinstance(texts, str)
            if single:
                texts = [texts]
            if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
                raise TypeError("texts must be a string or a list of strings")
            if not texts:
                raise EmbeddingInputError("texts must not be an empty list")
            prefix = _prefix(prompt_name, prompt)
            limit = self._capabilities["max_input_tokens"]
            width = self._capabilities["dimensions"]
            request_started = perf_counter()
            tokenized = []
            total_tokens = 0
            for index, text in enumerate(texts):
                ids = self._token_ids(text, prefix)
                if len(ids) == 0:
                    raise EmbeddingInputError(f"texts[{index}] uses 0 tokens; expected 1 to {limit}")
                if len(ids) > limit:
                    raise EmbeddingInputError(
                        f"texts[{index}] uses {len(ids)} tokens; expected 1 to {limit}",
                        code="context_length_exceeded",
                    )
                tokenized.append(ids)
                total_tokens += len(ids)
            result = np.empty(width if single else (len(texts), width), dtype=np.float32)
            native_ms = 0.0
            for ids, output in zip(tokenized, result.reshape(-1, width)):
                tokens = (ctypes.c_uint32 * len(ids))(*ids)
                t0 = perf_counter()
                _native.check(self._lib, self._lib.pandora_embedding_encode(
                    self._handle, tokens, len(ids), output.ctypes.data_as(_native._VECTOR_PTR), width,
                ))
                native_ms += (perf_counter() - t0) * 1000.0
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

    def _token_ids(self, text, prefix):
        return self._tokenizer.encode(prefix + text, add_special_tokens=True).ids

    def close(self):
        """Release the model and any Runtime it created."""
        if os.getpid() != self._pid:
            return
        with self._lock:
            self._tokenizer = None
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
