"""TIR data types as numpy dtypes; values are arrays with one row per lane."""

from __future__ import annotations

import re

import ml_dtypes
import numpy as np

LANES = 64

BF16 = np.dtype(ml_dtypes.bfloat16)
FP8_E4M3 = np.dtype(ml_dtypes.float8_e4m3fn)
FP8_E5M2 = np.dtype(ml_dtypes.float8_e5m2)
FP4_E2M1 = np.dtype(ml_dtypes.float4_e2m1fn)
_SMALL_FLOATS = (BF16, FP8_E4M3, FP8_E5M2, FP4_E2M1)

_SCALAR = {
    "bool": np.dtype(np.bool_),
    "int8": np.dtype(np.int8),
    "int16": np.dtype(np.int16),
    "int32": np.dtype(np.int32),
    "int64": np.dtype(np.int64),
    "uint8": np.dtype(np.uint8),
    "uint16": np.dtype(np.uint16),
    "uint32": np.dtype(np.uint32),
    "uint64": np.dtype(np.uint64),
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
    "bfloat16": BF16,
    "float8_e4m3fn": FP8_E4M3,
    "float8_e5m2": FP8_E5M2,
    "float4_e2m1fn": FP4_E2M1,
}
_VEC = re.compile(r"^([a-z0-9_]+?)x(\d+)$")
OBJECT = np.dtype(object)


class Incomplete(Exception):
    """An operation the simulator has no semantics for; the run stops instead of guessing."""


def parse(dtype) -> tuple[np.dtype, int]:
    """(element numpy dtype, lanes) of a TIR dtype string / PrimType ("float32x4", "handle")."""
    s = str(getattr(dtype, "dtype", dtype))
    if s in _SCALAR:
        return _SCALAR[s], 1
    m = _VEC.match(s)
    if m and m.group(1) in _SCALAR:
        return _SCALAR[m.group(1)], int(m.group(2))
    if s in ("handle", "void", "") or s.startswith(("ptr", "T.Ptr", "Ptr")):
        return OBJECT, 1
    raise Incomplete(f"data type {s!r}")


def is_float(dt: np.dtype) -> bool:
    return dt.kind == "f" or dt in _SMALL_FLOATS


def shape(lanes: int) -> tuple:
    return (LANES,) if lanes == 1 else (LANES, lanes)


def full(value, dt: np.dtype, lanes: int = 1) -> np.ndarray:
    out = np.empty(shape(lanes), dtype=dt)
    out[...] = value
    return out


def bitcast(value: np.ndarray, dt: np.dtype, lanes: int) -> np.ndarray:
    """Reinterpret each lane's bytes as ``lanes`` elements of ``dt``."""
    if value.dtype == np.bool_:
        raise Incomplete("reinterpret of a bool value")
    raw = np.ascontiguousarray(value).reshape(LANES, -1).view(np.uint8)
    if raw.shape[1] != dt.itemsize * lanes:
        raise Incomplete(f"reinterpret of {raw.shape[1]} bytes as {lanes} x {dt}")
    out = raw.copy().view(dt)
    return out.reshape(shape(lanes))


def convert(value: np.ndarray, dt: np.dtype) -> np.ndarray:
    """A TIR Cast. Float -> int truncates toward zero and saturates (as the GPU converts);
    conversions involving bf16 / fp8 go through float32 (RNE, as the hardware converts)."""
    src = value.dtype
    if src == dt:
        return value
    if dt == np.bool_:
        return value != 0
    if dt.kind in "iu" and is_float(src):
        info = np.iinfo(dt)
        v = np.nan_to_num(value.astype(np.float64), nan=0.0)
        return np.clip(np.trunc(v), info.min, info.max).astype(dt)
    if src in _SMALL_FLOATS or dt in _SMALL_FLOATS:
        mid = value.astype(np.float32) if src != np.float64 else value
        return mid.astype(dt)
    return value.astype(dt)
