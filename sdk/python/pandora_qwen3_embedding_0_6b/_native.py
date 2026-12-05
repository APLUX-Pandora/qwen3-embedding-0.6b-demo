import ctypes as _ct
from functools import lru_cache
from pathlib import Path

from pandora_runtime import load_library

_TOKEN_PTR = _ct.POINTER(_ct.c_uint32)
_VECTOR_PTR = _ct.POINTER(_ct.c_float)


class EmbeddingInputError(ValueError):
    category = "input"

    def __init__(self, message, *, code=None):
        super().__init__(message)
        self.code = code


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
    lib = _ct.CDLL(str(Path(__file__).parent / "_lib" / "libpandora_embedding.so"))
    lib.pandora_embedding_create.argtypes = [_ct.c_char_p, _ct.c_void_p, _ct.POINTER(_ct.c_void_p)]
    lib.pandora_embedding_create.restype = _ct.c_int
    lib.pandora_embedding_get_info.argtypes = [_ct.c_void_p, _ct.POINTER(Info)]
    lib.pandora_embedding_get_info.restype = _ct.c_int
    lib.pandora_embedding_encode.argtypes = [
        _ct.c_void_p, _TOKEN_PTR, _ct.c_size_t, _VECTOR_PTR, _ct.c_size_t,
    ]
    lib.pandora_embedding_encode.restype = _ct.c_int
    lib.pandora_embedding_destroy.argtypes = [_ct.POINTER(_ct.c_void_p)]
    lib.pandora_embedding_destroy.restype = _ct.c_int
    lib.pandora_embedding_last_error.argtypes = []
    lib.pandora_embedding_last_error.restype = _ct.c_char_p
    return lib


def check(lib, code):
    if code:
        message = lib.pandora_embedding_last_error().decode("utf-8", errors="replace")
        if code == -6:
            raise EmbeddingInputError(message, code="context_length_exceeded")
        error = {
            -1: EmbeddingInputError,
            -2: EmbeddingResourceError,
            -3: EmbeddingAuthorizationError,
            -4: EmbeddingBackendError,
            -5: EmbeddingInternalError,
            -7: EmbeddingBusyError,
        }.get(code, EmbeddingInternalError)
        raise error(message)
