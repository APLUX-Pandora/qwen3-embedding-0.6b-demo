import ctypes as _ct
from functools import lru_cache
import json
from pathlib import Path

from pandora_runtime import load_library

_TOKEN_PTR = _ct.POINTER(_ct.c_uint32)
_VECTOR_PTR = _ct.POINTER(_ct.c_float)
_TEXT_PTR = _ct.POINTER(_ct.c_char_p)
_UINT64_PTR = _ct.POINTER(_ct.c_uint64)


class EmbeddingInputError(ValueError):
    category = "input"

    def __init__(self, message, *, code=None):
        super().__init__(message)
        self.code = code


class EmbeddingUnsupportedFeatureError(NotImplementedError):
    category = "unsupported"


UnsupportedFeatureError = EmbeddingUnsupportedFeatureError


class EmbeddingBusyError(RuntimeError):
    category = "busy"


class EmbeddingClosedError(RuntimeError):
    category = "closed"


class EmbeddingResourceError(OSError):
    category = "resource"


class EmbeddingAuthorizationError(PermissionError):
    category = "authorization"


class EmbeddingBackendError(RuntimeError):
    category = "backend"


class EmbeddingInternalError(RuntimeError):
    category = "internal"


class Info(_ct.Structure):
    _fields_ = [
        ("struct_size", _ct.c_size_t),
        ("dimensions", _ct.c_uint32),
        ("max_input_tokens", _ct.c_uint32),
        ("max_concurrency", _ct.c_uint32),
        ("model_id", _ct.c_char_p),
        ("tokenizer_path", _ct.c_char_p),
    ]


@lru_cache(maxsize=1)
def library():
    load_library()
    lib = _ct.CDLL(str(Path(__file__).parent / "_lib" / "libqwen3_embedding_0_6b.so"))
    lib.pandora_embedding_create.argtypes = [_ct.c_char_p, _ct.c_void_p, _ct.POINTER(_ct.c_void_p)]
    lib.pandora_embedding_create.restype = _ct.c_int
    lib.pandora_embedding_create_ex.argtypes = [
        _ct.c_char_p, _ct.c_void_p, _ct.c_char_p, _ct.POINTER(_ct.c_void_p),
    ]
    lib.pandora_embedding_create_ex.restype = _ct.c_int
    lib.pandora_embedding_get_info.argtypes = [_ct.c_void_p, _ct.POINTER(Info)]
    lib.pandora_embedding_get_info.restype = _ct.c_int
    lib.pandora_embedding_query_json.argtypes = [_ct.c_void_p, _ct.POINTER(_ct.c_void_p)]
    lib.pandora_embedding_query_json.restype = _ct.c_int
    lib.pandora_embedding_encode.argtypes = [
        _ct.c_void_p, _TOKEN_PTR, _ct.c_size_t, _VECTOR_PTR, _ct.c_size_t,
    ]
    lib.pandora_embedding_encode.restype = _ct.c_int
    lib.pandora_embedding_encode_texts.argtypes = [
        _ct.c_void_p, _TEXT_PTR, _ct.c_size_t, _VECTOR_PTR, _ct.c_size_t, _UINT64_PTR,
    ]
    lib.pandora_embedding_encode_texts.restype = _ct.c_int
    lib.pandora_embedding_free_string.argtypes = [_ct.c_void_p]
    lib.pandora_embedding_free_string.restype = None
    lib.pandora_embedding_destroy.argtypes = [_ct.POINTER(_ct.c_void_p)]
    lib.pandora_embedding_destroy.restype = _ct.c_int
    lib.pandora_embedding_last_error.argtypes = []
    lib.pandora_embedding_last_error.restype = _ct.c_char_p
    return lib


def check(lib, code):
    if code:
        raw = lib.pandora_embedding_last_error()
        message = raw.decode("utf-8", errors="replace") if raw else f"Native error ({code})"
        if code == -6:
            raise EmbeddingInputError(message, code="context_length_exceeded")
        error = {
            -1: EmbeddingInputError,
            -2: EmbeddingResourceError,
            -3: EmbeddingAuthorizationError,
            -4: EmbeddingBackendError,
            -5: EmbeddingInternalError,
            -7: EmbeddingBusyError,
            -8: EmbeddingUnsupportedFeatureError,
        }.get(code, EmbeddingInternalError)
        raise error(message)


def take_json(lib, ptr):
    if not ptr.value:
        raise EmbeddingInternalError("Native library returned empty JSON")
    try:
        raw = _ct.cast(ptr, _ct.c_char_p).value
        if raw is None:
            raise EmbeddingInternalError("Native library returned NULL JSON")
        return json.loads(raw.decode("utf-8"))
    finally:
        lib.pandora_embedding_free_string(ptr)
