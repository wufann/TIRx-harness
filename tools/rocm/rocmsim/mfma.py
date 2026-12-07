"""MFMA semantics (wave64) from the T.amdgcn MFMA table and the generic lane layout.

Per lane l with ``kpl = M * K / 64``: A row ``l % M``, k ``(l // M) * kpl .. +kpl``; Bt row
``l % N``, same k; D 16x16: col ``l % 16``, rows ``(l // 16) * 4 + i``; D 32x32: col
``l % 32``, row ``(i // 4) * 8 + (l // 32) * 4 + i % 4``; f64: rows ``l // 16 + 4 * i``.
Accumulation: see ``_finish`` (integer forms exact, wrapping to int32).
"""

from __future__ import annotations

import re

import numpy as np

from . import dtypes as D
from .dtypes import LANES, Incomplete

L = np.arange(LANES)

_ELEM = {
    "f32": np.dtype(np.float32),
    "f64": np.dtype(np.float64),
    "f16": np.dtype(np.float16),
    "bf16": D.BF16,
    "fp8": D.FP8_E4M3,
    "bf8": D.FP8_E5M2,
    "i8": np.dtype(np.int8),
}


def _table():
    from tvm_tirx.backend.rocm import table  # tvm-free module

    return table


def _shape(text):
    m, n, k = (int(x) for x in re.search(r"(\d+)x(\d+)x(\d+)", text).groups())
    return m, n, k


def _elements(value, elem, kpl):
    """(64, kpl) float64 / int64 elements of a lane operand."""
    dt = _ELEM[elem]
    raw = np.ascontiguousarray(value).reshape(LANES, -1).view(np.uint8)
    if raw.shape[1] != dt.itemsize * kpl:
        raise Incomplete(f"MFMA operand of {raw.shape[1]} bytes for {kpl} x {elem}")
    x = raw.copy().view(dt).reshape(LANES, kpl)
    return x.astype(np.int64) if elem == "i8" else x.astype(np.float64)


def _assemble(av, bv, m, n, k):
    """A (m x k) and Bt (n x k) matrices from per-lane fragments."""
    kpl = m * k // LANES
    a = np.zeros((m, k), av.dtype)
    bt = np.zeros((n, k), bv.dtype)
    for lane in range(LANES):
        k0 = (lane // m) * kpl
        a[lane % m, k0 : k0 + kpl] = av[lane]
        k0 = (lane // n) * (n * k // LANES)
        bt[lane % n, k0 : k0 + kpl] = bv[lane]
    return a, bt


def _d_index(m, n, d_rows):
    """(64, i) -> (row, col) of D element i of lane l."""
    count = m * n // LANES
    i = np.arange(count)
    if m == 32:
        rows = (i[None, :] // 4) * 8 + (L[:, None] // 32) * 4 + i[None, :] % 4
        cols = np.repeat((L % 32)[:, None], count, axis=1)
    elif d_rows == "interleaved":
        rows = L[:, None] // 16 + 4 * i[None, :]
        cols = np.repeat((L % 16)[:, None], count, axis=1)
    else:
        rows = (L[:, None] // 16) * 4 + i[None, :]
        cols = np.repeat((L % 16)[:, None], count, axis=1)
    return rows, cols


def _finish(am, bt, c, m, n, kpl, d_rows):
    """D = C + A @ Bt^T accumulated chunk by chunk: each lane group's ``kpl`` products are
    summed exactly and added to the accumulator with one f32 rounding, chunks in k order.

    Not the hardware's exact arithmetic, which is unknown: measured on gfx950, bf16 16x16x32
    matches all but ~4% of elements (those by 1 ulp); fp8 / fp4 products with a wide dynamic
    range differ by up to ~1e-4 of the largest product (every single product is exact)."""
    rows, cols = _d_index(m, n, d_rows)
    acc = np.asarray(c).reshape(LANES, -1)
    if acc.dtype.kind in "iu":
        out = acc.astype(np.int64) + (am @ bt.T)[rows, cols]
        return (out & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    out = acc.copy()
    k = am.shape[1]
    for k0 in range(0, k, kpl):
        part = am[:, k0 : k0 + kpl] @ bt[:, k0 : k0 + kpl].T
        out = (out.astype(np.float64) + part[rows, cols]).astype(acc.dtype)
    return out


def entry_by_intrinsic(name):
    for (shape, _dtype), e in _table().MFMA.items():
        if e.intrinsic == name:
            return shape, e
    return None, None


def mfma(name, a, b, c, cbsz, abid, blgp):
    shape, e = entry_by_intrinsic(name)
    if e is None:
        raise Incomplete(f"MFMA {name}")
    if cbsz or abid or blgp:
        raise Incomplete(f"MFMA broadcast modifiers cbsz/abid/blgp on {name}")
    m, n, k = _shape(shape)
    kpl = m * k // LANES
    av, bv = _elements(a, e.a_elem, kpl), _elements(b, e.b_elem, kpl)
    am, bt = _assemble(av, bv, m, n, k)
    return _finish(am, bt, c, m, n, kpl, e.d_rows)


# ------------------------------------------------------------------ block-scaled (MX)

_FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)
_FORMAT = {0: "fp8", 1: "bf8", 2: "fp6", 3: "bf6", 4: "fp4"}


def _mx_elements(value, fmt):
    """(64, 32) float64 elements of a lane's 32-element K block."""
    raw = np.ascontiguousarray(value).reshape(LANES, -1).view(np.uint8)
    if fmt == "fp4":
        if raw.shape[1] < 16:
            raise Incomplete("fp4 MFMA operand shorter than 16 bytes")
        b = raw[:, :16]
        nib = np.stack([b & 0xF, b >> 4], axis=2).reshape(LANES, 32)
        return _FP4[nib]
    if fmt in ("fp8", "bf8"):
        dt = D.FP8_E4M3 if fmt == "fp8" else D.FP8_E5M2
        return raw[:, :32].copy().view(dt).astype(np.float64)
    raise Incomplete(f"scaled MFMA format {fmt} (fp6 / bf6 packing not modelled)")


def _scale(s, opsel):
    byte = (np.asarray(s).astype(np.int64) >> (8 * opsel)) & 0xFF
    out = np.ldexp(1.0, (byte - 127).astype(np.int32))
    return np.where(byte == 255, np.nan, out)


def mfma_scale(shape, a, b, c, fmt_a, fmt_b, opsel_a, sa, opsel_b, sb, scaled=True):
    m, n, k = _shape(shape)
    fa, fb = _FORMAT[int(fmt_a)], _FORMAT[int(fmt_b)]
    av, bv = _mx_elements(a, fa), _mx_elements(b, fb)
    if scaled:
        av = av * _scale(sa, int(opsel_a))[:, None]
        bv = bv * _scale(sb, int(opsel_b))[:, None]
    am, bt = _assemble(av, bv, m, n, k)
    return _finish(am, bt, c, m, n, m * k // LANES, "blocked")
