"""Semantics of TIR calls in lowered ROCm device code: T.amdgcn ops, LLVM intrinsics,
math externs, inline asm (the forms the dialect emits).

Every builder takes (compiler, call) and returns a closure ``f(w)``. An op without a builder
raises ``Incomplete``: the simulator stops rather than guess.
"""

from __future__ import annotations

import re

import numpy as np

from . import dtypes as D
from . import mfma as M
from .dtypes import LANES, Incomplete
from .interp import LANE_IDS, LocalTensor, MemTensor, _int_of, _op_name
from .memory import Ptr


def _intrinsic_name(call) -> str:
    from tvm_tirx.codegen.llvm import get_intrinsic_name

    return get_intrinsic_name(int(call.args[0].value))


def _lane_value(x, lane):
    return x[lane]


def _bcast(row, like):
    out = np.empty_like(like)
    out[...] = row
    return out


# ------------------------------------------------------------------ table


class OpTable:
    def __init__(self):
        self.ops = dict(OPS)
        self.intrinsics = dict(INTRINSICS)

    def get(self, name):
        return self.ops.get(name)

    def intrinsic_name(self, call):
        name = _op_name(call)
        if name in ("tirx.call_llvm_intrin", "tirx.call_llvm_pure_intrin"):
            return _intrinsic_name(call)
        return ""

    def tensor_maker(self, comp, call, name):
        """alloc_tensor / decl_tensor -> a closure creating the tensor object."""
        ty = call.ty_args[0]
        dt, vl = D.parse(ty.dtype)
        shape = [_int_of(s) for s in ty.shape]
        scope = str(ty.scope)
        if _op_name(call) == "tirx.decl_tensor":
            ptr = comp.expr(call.args[0])

            def decl(w):
                p = ptr(w)
                if isinstance(p, MemTensor):
                    return MemTensor(name, p.mem, p.base, dt, p.nelem, vl)
                if not isinstance(p, Ptr):
                    raise Incomplete(f"decl_tensor over {type(p).__name__}")
                return MemTensor(name, p.mem, int(p.off[0]), dt, None, vl)

            return decl
        if any(s is None for s in shape):
            raise Incomplete(f"allocation {name} with a symbolic shape")
        n = int(np.prod(shape))
        if scope in ("local", "register"):
            return lambda w: LocalTensor(name, dt, n, vl)
        if scope in ("shared", "shared.dyn"):
            return lambda w: w.wg.lds_tensor(name, dt, n, w, vl)
        raise Incomplete(f"allocation in scope {scope}")


def _args(comp, call, start=0):
    return [comp.expr(a) for a in list(call.args)[start:]]


def _ty(call):
    return D.parse(call.ty)


# ------------------------------------------------------------------ generic


def _address_of(comp, call):
    load = call.args[0]
    if type(load).__name__ != "TensorLoad":
        raise Incomplete("address_of of a non-tensor expression")
    s = comp.slot(load.source)
    idx = comp.expr(load.indices[0])

    def f(w):
        t = w.env[s]
        if isinstance(t, LocalTensor):
            raise Incomplete(f"address of register tensor {t.name}")
        i = idx(w)
        if i.ndim == 2:
            i = i[:, 0]
        return Ptr(t.mem, t.base + i.astype(np.int64) * t.esize)

    return f


def _reinterpret(comp, call):
    dt, lanes = _ty(call)
    v = comp.expr(call.args[0])
    if dt == D.OBJECT:
        return v

    def f(w):
        x = v(w)
        if isinstance(x, Ptr):
            raise Incomplete("reinterpret of a pointer")
        return D.bitcast(x, dt, lanes)

    return f


def _if_then_else(comp, call):
    c, a, b = _args(comp, call)

    def f(w):
        cond = c(w)
        old = w.mask
        mt, me = old & cond, old & ~cond
        out = None
        if mt.any():
            w.mask = mt
            out = np.array(a(w), copy=True)
        if me.any():
            w.mask = me
            y = b(w)
            if out is None:
                out = np.array(y, copy=True)
            else:
                sel = me if out.ndim == 1 else me[:, None]
                out = np.where(sel, y, out)
        w.mask = old
        if out is None:
            out = np.zeros_like(a(w))  # no active lane: value unused
        return out

    return f


def _identity(comp, call):
    return comp.expr(call.args[0])


# ------------------------------------------------------------------ memory


def _load(comp, call):
    ptr = comp.expr(call.args[0])
    dt, lanes = _ty(call)

    def f(w):
        p = ptr(w)
        return w.mem_read(p.mem, p.off, dt, lanes, contiguous=True)

    return f


def _store(comp, call):
    ptr, val = comp.expr(call.args[0]), comp.expr(call.args[1])

    def f(w):
        p, v = ptr(w), val(w)
        w.mem_write(p.mem, p.off, v.dtype, v, contiguous=True)

    return f


def _buffer_addr(w, base, nrec, voff, soff, size):
    """Byte offsets into the base pointer's memory and per-byte validity (raw buffer)."""
    off = voff.astype(np.int64) + soff.astype(np.int64)
    rel = off[:, None] + np.arange(size)[None, :]
    valid = (rel >= 0) & (rel < nrec[:, None].astype(np.int64))
    return base.off[:, None] + rel, valid


def _buffer_load(comp, call):
    base, nrec, voff, soff, _aux = _args(comp, call)
    dt, lanes = _ty(call)
    size = dt.itemsize * lanes

    def f(w):
        p = base(w)
        offs, valid = _buffer_addr(w, p, nrec(w), voff(w), soff(w), size)
        data = w.read_bytes(p.mem, offs, valid=valid, vmem=True)
        data[~valid] = 0
        return D.bitcast(data, dt, lanes)

    return f


def _buffer_store(comp, call):
    base, nrec, val, voff, soff, _aux = _args(comp, call)

    def f(w):
        p, v = base(w), val(w)
        raw = np.ascontiguousarray(v).reshape(LANES, -1).view(np.uint8)
        offs, valid = _buffer_addr(w, p, nrec(w), voff(w), soff(w), raw.shape[1])
        w.write_bytes(p.mem, offs, raw, valid=valid, vmem=True)

    return f


def _lds_dest(w, lds, offset, size):
    """LDS byte offsets of a DMA: M0 (the first active lane's address) + offset + lane * size."""
    first = int(np.argmax(w.mask))
    base = int(lds.off[first]) + int(offset)
    return base + LANE_IDS[:, None] * size + np.arange(size)[None, :]


def _buffer_load_lds(comp, call):
    base, nrec, lds, size, voff, soff, offset, _aux = _args(comp, call)

    def f(w):
        p, sz, off = base(w), int(size(w)[0]), offset(w)
        src, valid = _buffer_addr(w, p, nrec(w), voff(w) + off, soff(w), sz)
        w.dma(p.mem, src, valid, lds(w), _lds_dest(w, lds(w), off[0], sz))

    return f


def _global_load_lds(comp, call):
    src, lds, size, offset, _aux = _args(comp, call, 1)

    def f(w):
        p, sz, off = src(w), int(size(w)[0]), offset(w)
        s = p.off[:, None] + off[:, None].astype(np.int64) + np.arange(sz)[None, :]
        w.dma(p.mem, s, np.ones(s.shape, np.bool_), lds(w), _lds_dest(w, lds(w), off[0], sz))

    return f


_ATOMIC = {
    0: lambda o, v: o + v,
    1: lambda o, v: o - v,
    2: lambda o, v: o & v,
    3: lambda o, v: o | v,
    4: lambda o, v: o ^ v,
    5: np.maximum,
    6: np.minimum,
    7: lambda o, v: np.maximum(o.view(np.uint32), v.view(np.uint32)).view(o.dtype),
    8: lambda o, v: np.minimum(o.view(np.uint32), v.view(np.uint32)).view(o.dtype),
    9: lambda o, v: v,
    10: lambda o, v: o + v,
    11: np.fmax,
    12: np.fmin,
}


def _atomic(comp, call):
    ptr, val, op, _scope, _order = _args(comp, call)
    dt, _ = _ty(call)
    opc = _int_of(call.args[2])
    if opc not in _ATOMIC:
        raise Incomplete(f"atomic op {opc}")
    fn = _ATOMIC[opc]

    def f(w):
        p, v = ptr(w), val(w).astype(dt)
        return w.atomic(p, dt, lambda old, lane: fn(old, v[lane : lane + 1]))

    return f


def _atomic_cas(comp, call):
    ptr, cmp, val, _scope, _order = _args(comp, call)
    dt, _ = _ty(call)

    def f(w):
        p, c, v = ptr(w), cmp(w).astype(dt), val(w).astype(dt)
        return w.atomic(p, dt, lambda old, lane: v[lane] if old == c[lane] else old)

    return f


def _nop(comp, call):
    return lambda w: None


# ------------------------------------------------------------------ lanes


def _first_active(w):
    if not w.mask.any():
        raise Incomplete("readfirstlane with no active lane")
    return int(np.argmax(w.mask))


def _readfirstlane(comp, call, args):
    (v,) = args
    return lambda w: _bcast(v(w)[_first_active(w)], v(w))


def _readlane(comp, call, args):
    v, lane = args
    return lambda w: _bcast(v(w)[int(lane(w)[_first_active(w)]) % LANES], v(w))


def _writelane(comp, call, args):
    v, lane, old = args

    def f(w):
        out = np.array(old(w), copy=True)
        out[int(lane(w)[_first_active(w)]) % LANES] = v(w)[_first_active(w)]
        return out

    return f


def _dpp_source(ctrl):
    """Source lane of each lane (-1: out of range) for a DPP control value."""
    n = LANE_IDS
    row, pos = n // 16, n % 16
    if ctrl < 0x100:
        sel = [(ctrl >> (2 * i)) & 3 for i in range(4)]
        return (n & ~3) + np.array(sel)[n & 3]
    if 0x101 <= ctrl <= 0x10F:
        k = ctrl - 0x100
        return np.where(pos + k < 16, n + k, -1)
    if 0x111 <= ctrl <= 0x11F:
        k = ctrl - 0x110
        return np.where(pos - k >= 0, n - k, -1)
    if 0x121 <= ctrl <= 0x12F:
        k = ctrl - 0x120
        return row * 16 + (pos - k) % 16
    if ctrl == 0x130:
        return np.where(n + 1 < 64, n + 1, -1)
    if ctrl == 0x134:
        return (n + 1) % 64
    if ctrl == 0x138:
        return np.where(n - 1 >= 0, n - 1, -1)
    if ctrl == 0x13C:
        return (n - 1) % 64
    if ctrl == 0x140:
        return row * 16 + 15 - pos
    if ctrl == 0x141:
        return (n & ~7) + 7 - (n & 7)
    if ctrl == 0x142:
        return np.where(row > 0, row * 16 - 1, -1)
    if ctrl == 0x143:
        return np.where(n >= 32, 31, -1)
    raise Incomplete(f"DPP control {ctrl:#x}")


def _update_dpp(comp, call, args):
    old, src, *_ = args
    ctrl, row_mask, bank_mask = (_int_of(call.args[i]) for i in (3, 4, 5))
    bound = bool(_int_of(call.args[6]))
    srcl = _dpp_source(ctrl)
    enabled = ((row_mask >> (LANE_IDS // 16)) & 1).astype(bool) & (
        (bank_mask >> ((LANE_IDS % 16) // 4)) & 1
    ).astype(bool)

    def f(w):
        o, s = old(w), src(w)
        valid = (srcl >= 0) & w.mask[np.clip(srcl, 0, 63)]
        moved = np.where(valid, s[np.clip(srcl, 0, 63)], 0 if bound else o)
        return np.where(enabled, moved, o).astype(o.dtype)

    return f


def _bpermute(comp, call, args):
    addr, val = args

    def f(w):
        src = (addr(w).astype(np.int64) // 4) % 64
        v = val(w)
        return np.where(w.mask[src], v[src], 0).astype(v.dtype)

    return f


def _permute(comp, call, args):
    addr, val = args

    def f(w):
        dst = (addr(w).astype(np.int64) // 4) % 64
        v = val(w)
        out = np.zeros_like(v)
        for lane in np.nonzero(w.mask)[0]:
            out[dst[lane]] = v[lane]
        return out

    return f


def _swizzle(comp, call, args):
    val, _ = args
    pattern = _int_of(call.args[2])
    n = LANE_IDS
    if pattern & 0x8000:
        sel = np.array([(pattern >> (2 * i)) & 3 for i in range(4)])
        src = (n & ~3) + sel[n & 3]
    else:
        a, o, x = pattern & 0x1F, (pattern >> 5) & 0x1F, (pattern >> 10) & 0x1F
        src = (n & 0x20) | (((n & 0x1F) & a | o) ^ x)

    def f(w):
        v = val(w)
        return np.where(w.mask[src], v[src], 0).astype(v.dtype)

    return f


def _permlane_swap(comp, call):
    a, b = comp.expr(call.args[0]), comp.expr(call.args[1])
    width = _int_of(call.args[2])

    def f(w):
        x, y = a(w), b(w)
        na, nb = x.copy(), y.copy()
        if width == 32:
            na[32:], nb[:32] = y[:32], x[32:]
        else:
            for r in (0, 2):
                na[16 * (r + 1) : 16 * (r + 2)] = y[16 * r : 16 * (r + 1)]
                nb[16 * r : 16 * (r + 1)] = x[16 * (r + 1) : 16 * (r + 2)]
        return np.stack([na, nb], axis=1)

    return f


def _cvt_pk_bf16(comp, call):
    lo, hi = comp.expr(call.args[0]), comp.expr(call.args[1])

    def f(w):
        a = lo(w).astype(np.float32).astype(D.BF16).view(np.uint16).astype(np.uint32)
        b = hi(w).astype(np.float32).astype(D.BF16).view(np.uint16).astype(np.uint32)
        return (a | (b << 16)).view(np.int32)

    return f


_TRANSPOSE = {  # intrinsic -> (bits per element, elements per lane row, bytes per row)
    "llvm.amdgcn.ds.read.tr16.b64": (16, 4, 8),
    "llvm.amdgcn.ds.read.tr8.b64": (8, 8, 8),
    "llvm.amdgcn.ds.read.tr4.b64": (4, 16, 8),
    "llvm.amdgcn.ds.read.tr6.b96": (6, 16, 12),
}


def _unpack(rows, bits, n):
    """(64, bytes) -> (64, n) element codes, little-endian bit fields."""
    acc = np.zeros(LANES, dtype=object)
    for j in range(rows.shape[1] - 1, -1, -1):
        acc = acc * 256 + rows[:, j].astype(object)
    return np.array([[(int(a) >> (bits * e)) & ((1 << bits) - 1) for e in range(n)] for a in acc])


def _pack(codes, bits, nbytes):
    out = np.zeros((LANES, nbytes), np.uint8)
    for lane in range(LANES):
        v = 0
        for e, c in enumerate(codes[lane]):
            v |= int(c) << (bits * e)
        out[lane] = list(v.to_bytes(nbytes, "little"))
    return out


def _ds_read_tr(name):
    bits, n, nbytes = _TRANSPOSE[name]

    def build(comp, call, args):
        (ptr,) = args
        dt, lanes = _ty(call)

        def f(w):
            if not w.mask.all():
                w.finding("review", "review", "transposing LDS read with EXEC not all ones")
            p = ptr(w)
            offs = p.off[:, None] + np.arange(nbytes)[None, :]
            rows = w.read_bytes(p.mem, offs)
            codes = _unpack(rows, bits, n)
            out = np.zeros_like(codes)
            for lane in range(LANES):
                blk = lane // 16 * 16
                for e in range(n):
                    out[lane, e] = codes[blk + (16 // n) * e + (lane % 16) // n, lane % n]
            return D.bitcast(_pack(out, bits, nbytes), dt, lanes)

        return f

    return build


def _waitcnt(comp, call, args):
    imm = _int_of(call.args[1])
    vm = (imm & 0xF) | (((imm >> 14) & 3) << 4)
    return lambda w: w.wait_vm(vm) if vm < 63 else None


def _math(fn, dt_out=None):
    def build(comp, call, args):
        dt, _ = _ty(call)

        def f(w):
            vals = [a(w) for a in args]
            with np.errstate(all="ignore"):
                r = fn(*[v.astype(np.float64) if D.is_float(v.dtype) else v for v in vals])
            return np.asarray(r).astype(dt)

        return f

    return build


def _fma(a, b, c):
    return a * b + c  # float64: exact product, one rounding of the sum before the cast


def _rint(x):
    return np.rint(x)


def _mbcnt(high):
    below = [(1 << int(n)) - 1 for n in LANE_IDS]
    part = np.array([(b >> 32) if high else (b & 0xFFFFFFFF) for b in below], dtype=object)

    def build(comp, call, args):
        mask, acc = args

        def f(w):
            m = mask(w).astype(np.int64) & 0xFFFFFFFF
            counts = np.array([bin(int(mm) & int(p)).count("1") for mm, p in zip(m, part)])
            return (acc(w).astype(np.int64) + counts).astype(np.int32)

        return f

    return build


def _perm(comp, call, args):
    a, b, sel = args

    def f(w):
        x = np.asarray(a(w)).astype(np.int32).view(np.uint8).reshape(LANES, 4)
        y = np.asarray(b(w)).astype(np.int32).view(np.uint8).reshape(LANES, 4)
        src = np.concatenate([y, x], axis=1)  # b: bytes 0..3, a: bytes 4..7
        sv = np.asarray(sel(w)).astype(np.int64)
        out = np.zeros((LANES, 4), np.uint8)
        for i in range(4):
            s = (sv >> (8 * i)) & 0xFF
            pick = src[LANE_IDS, np.clip(s, 0, 7)]
            sign_byte = src[LANE_IDS, np.array([1, 3, 5, 7])[np.clip(s - 8, 0, 3)]]
            sign = np.where(sign_byte & 0x80, 255, 0)
            out[:, i] = np.where(s < 8, pick, np.where(s < 12, sign, np.where(s == 12, 0, 255)))
        return out.view(np.int32).reshape(LANES)

    return f


_FP4_GRID = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def _fp4_encode(x):
    """e2m1 codes: nearest even on the grid, saturating at 6; -0 keeps its sign (measured)."""
    mag = np.minimum(np.abs(x), 6.0)
    idx = np.searchsorted(_FP4_GRID, mag)
    lo, hi = np.clip(idx - 1, 0, 7), np.clip(idx, 0, 7)
    dlo, dhi = mag - _FP4_GRID[lo], _FP4_GRID[hi] - mag
    code = np.where(dlo < dhi, lo, np.where(dhi < dlo, hi, np.where(lo % 2 == 0, lo, hi)))
    return (code | np.where(np.signbit(x), 8, 0)).astype(np.uint32)


def _cvt_to_fp8(fmt):
    dt = D.FP8_E4M3 if fmt == "fp8" else D.FP8_E5M2

    def build(comp, call, args):
        old, a, b, scale, hi = args

        def f(w):
            s = scale(w).astype(np.float32)
            q = np.stack([(a(w) / s).astype(np.float32), (b(w) / s).astype(np.float32)], 1)
            pair = q.astype(dt).view(np.uint8).reshape(LANES, 2).copy().view(np.int16)
            out = np.array(old(w), copy=True).reshape(LANES, 2)
            word = np.asarray(hi(w)).astype(bool)
            out[LANE_IDS, word.astype(int)] = pair.reshape(LANES)
            return out

        return f

    return build


def _cvt_from_fp8(fmt):
    dt = D.FP8_E4M3 if fmt == "fp8" else D.FP8_E5M2

    def build(comp, call, args):
        src, scale, hi = args

        def f(w):
            raw = np.asarray(src(w)).astype(np.int32).view(np.uint8).reshape(LANES, 4)
            word = np.asarray(hi(w)).astype(int)
            pair = raw[LANE_IDS[:, None], word[:, None] * 2 + np.arange(2)]
            vals = pair.copy().view(dt).astype(np.float32)
            return (vals * scale(w).astype(np.float32)[:, None]).astype(np.float32)

        return f

    return build


def _cvt_to_fp4(comp, call, args):
    old, a, b, scale, byte = args

    def f(w):
        s = scale(w).astype(np.float32)
        code = _fp4_encode((a(w) / s).astype(np.float32)) | (
            _fp4_encode((b(w) / s).astype(np.float32)) << 4
        )
        sh = (np.asarray(byte(w)).astype(np.int64) * 8).astype(np.uint32)
        o = np.asarray(old(w)).astype(np.int32).view(np.uint32)
        return ((o & ~(np.uint32(0xFF) << sh)) | (code << sh)).view(np.int32)

    return f


def _cvt_from_fp4(comp, call, args):
    src, scale, byte = args
    grid = np.concatenate([_FP4_GRID, -_FP4_GRID]).astype(np.float32)
    grid[8] = -0.0

    def f(w):
        sh = (np.asarray(byte(w)).astype(np.int64) * 8).astype(np.uint32)
        v = (np.asarray(src(w)).astype(np.int32).view(np.uint32) >> sh) & 0xFF
        vals = np.stack([grid[v & 0xF], grid[v >> 4]], 1)
        return (vals * scale(w).astype(np.float32)[:, None]).astype(np.float32)

    return f


INTRINSICS = {
    "llvm.amdgcn.perm": _perm,
    "llvm.amdgcn.cvt.scalef32.pk.fp8.f32": _cvt_to_fp8("fp8"),
    "llvm.amdgcn.cvt.scalef32.pk.bf8.f32": _cvt_to_fp8("bf8"),
    "llvm.amdgcn.cvt.scalef32.pk.f32.fp8": _cvt_from_fp8("fp8"),
    "llvm.amdgcn.cvt.scalef32.pk.f32.bf8": _cvt_from_fp8("bf8"),
    "llvm.amdgcn.cvt.scalef32.pk.fp4.f32": _cvt_to_fp4,
    "llvm.amdgcn.cvt.scalef32.pk.f32.fp4": _cvt_from_fp4,
    "llvm.amdgcn.mbcnt.lo": _mbcnt(False),
    "llvm.amdgcn.mbcnt.hi": _mbcnt(True),
    "llvm.amdgcn.readfirstlane": _readfirstlane,
    "llvm.amdgcn.readlane": _readlane,
    "llvm.amdgcn.writelane": _writelane,
    "llvm.amdgcn.update.dpp": _update_dpp,
    "llvm.amdgcn.ds.bpermute": _bpermute,
    "llvm.amdgcn.ds.permute": _permute,
    "llvm.amdgcn.ds.swizzle": _swizzle,
    "llvm.amdgcn.s.waitcnt": _waitcnt,
    "llvm.amdgcn.s.setprio": lambda c, call, a: (lambda w: None),
    "llvm.amdgcn.sched.barrier": lambda c, call, a: (lambda w: None),
    "llvm.amdgcn.sched.group.barrier": lambda c, call, a: (lambda w: None),
    "llvm.amdgcn.s.nop": lambda c, call, a: (lambda w: None),
    "llvm.amdgcn.s.sleep": lambda c, call, a: (lambda w: None),
    "llvm.amdgcn.exp2": _math(np.exp2),
    "llvm.amdgcn.log": _math(np.log2),
    "llvm.amdgcn.rcp": _math(lambda x: 1.0 / x),
    "llvm.amdgcn.rsq": _math(lambda x: 1.0 / np.sqrt(x)),
    "llvm.amdgcn.sqrt": _math(np.sqrt),
    "llvm.exp2": _math(np.exp2),
    "llvm.exp": _math(np.exp),
    "llvm.log": _math(np.log),
    "llvm.log2": _math(np.log2),
    "llvm.sqrt": _math(np.sqrt),
    "llvm.fabs": _math(np.abs),
    "llvm.floor": _math(np.floor),
    "llvm.ceil": _math(np.ceil),
    "llvm.trunc": _math(np.trunc),
    "llvm.rint": _math(_rint),
    "llvm.nearbyint": _math(_rint),
    "llvm.round": _math(lambda x: np.sign(x) * np.floor(np.abs(x) + 0.5)),
    "llvm.fma": _math(_fma),
    "llvm.fmuladd": _math(_fma),
    "llvm.minnum": _math(np.fmin),
    "llvm.maxnum": _math(np.fmax),
    "llvm.copysign": _math(np.copysign),
    "llvm.sin": _math(np.sin),
    "llvm.cos": _math(np.cos),
}
INTRINSICS.update({name: _ds_read_tr(name) for name in _TRANSPOSE})


def _llvm_intrin(comp, call):
    name = _intrinsic_name(call)
    args = [comp.expr(a) for a in list(call.args)[1:]]
    if name == "llvm.amdgcn.global.load.lds":
        return _global_load_lds(comp, call)
    if name.startswith("llvm.amdgcn.mfma.scale."):
        return _mfma_scale(comp, call, name, args)
    if name.startswith("llvm.amdgcn.mfma."):

        def mfma(w):
            a, b, c, cbsz, abid, blgp = (x(w) for x in args)
            return M.mfma(name, a, b, c, int(cbsz[0]), int(abid[0]), int(blgp[0]))

        return mfma
    builder = INTRINSICS.get(name)
    if builder is None:
        raise Incomplete(f"intrinsic {name}")
    return builder(comp, call, args)


def _mfma_scale(comp, call, name, args):
    shape = re.search(r"\d+x\d+x\d+", name).group(0)
    sargs = list(call.args)[1:]
    scaled = not (_int_of(sargs[6]) == 0 and _int_of(sargs[8]) == 0)

    def f(w):
        a, b, c, fa, fb, oa, sa, ob, sb = (x(w) for x in args)
        return M.mfma_scale(shape, a, b, c, fa[0], fb[0], oa[0], sa, ob[0], sb, scaled=scaled)

    return f


# ------------------------------------------------------------------ extern math

_OCML = {
    "exp": np.exp,
    "exp2": np.exp2,
    "exp10": lambda x: np.power(10.0, x),
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "rsqrt": lambda x: 1 / np.sqrt(x),
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "tanh": np.tanh,
    "fabs": np.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "trunc": np.trunc,
    "rint": np.rint,
    "round": None,
    "fmax": np.fmax,
    "fmin": np.fmin,
    "fma": _fma,
    "pow": np.power,
    "atan": np.arctan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "atan2": np.arctan2,
    "fmod": np.fmod,
    "log1p": np.log1p,
    "expm1": np.expm1,
}


def _erf(x):
    import math

    return np.vectorize(math.erf)(x)


_OCML["erf"] = _erf
_OCML["round"] = lambda x: np.sign(x) * np.floor(np.abs(x) + 0.5)


def _pure_extern(comp, call):
    name = call.args[0].value
    if name.startswith("llvm."):
        builder = INTRINSICS.get(name)
        if builder is None:
            raise Incomplete(f"extern intrinsic {name}")
        return builder(comp, call, [comp.expr(a) for a in list(call.args)[1:]])
    m = re.fullmatch(r"__ocml_(\w+?)_f(16|32|64)", name)
    fn = _OCML.get(m.group(1)) if m else None
    if fn is None:
        raise Incomplete(f"extern function {name}")
    return _math(fn)(comp, call, [comp.expr(a) for a in list(call.args)[1:]])


# ------------------------------------------------------------------ inline asm

_MFMA_SCALE_ASM = re.compile(
    r"v_mfma_scale_f32_(\d+x\d+x\d+)_f8f6f4\s+\$(\d+),\s*\$(\d+),\s*\$(\d+),\s*\$(\d+),\s*"
    r"\$(\d+),\s*\$(\d+)(.*)$"
)


def _asm_modifiers(text):
    mods = {}
    for key in ("op_sel", "op_sel_hi"):
        m = re.search(key + r":\[(\d),(\d),(\d)\]", text)
        mods[key] = [int(x) for x in m.groups()] if m else [0, 0, 0]
    for key in ("cbsz", "blgp"):
        m = re.search(key + r":(\d+)", text)
        mods[key] = int(m.group(1)) if m else 0
    return mods


def _u32(x):
    return np.asarray(x).astype(np.int64).astype(np.uint32)


def _f32(x):
    x = np.asarray(x)
    return x if x.dtype == np.float32 else x.astype(np.int32).view(np.float32)


_VALU_ASM = re.compile(r"^(v_\w+?)(?:_e32|_e64)?\s+(.*)$")
_VALU = {
    "v_mov_b32": lambda a: a,
    "v_add_u32": lambda a, b: (_u32(a) + _u32(b)).view(np.int32),
    "v_sub_u32": lambda a, b: (_u32(a) - _u32(b)).view(np.int32),
    "v_and_b32": lambda a, b: (_u32(a) & _u32(b)).view(np.int32),
    "v_or_b32": lambda a, b: (_u32(a) | _u32(b)).view(np.int32),
    "v_xor_b32": lambda a, b: (_u32(a) ^ _u32(b)).view(np.int32),
    "v_lshlrev_b32": lambda s, a: (_u32(a) << (_u32(s) & 31)).view(np.int32),
    "v_lshrrev_b32": lambda s, a: (_u32(a) >> (_u32(s) & 31)).view(np.int32),
    "v_add_f32": lambda a, b: _f32(a) + _f32(b),
    "v_mul_f32": lambda a, b: _f32(a) * _f32(b),
    "v_cvt_pk_f16_f32": lambda a, b: (
        _u32(_f32(a).astype(np.float16).view(np.uint16))
        | (_u32(_f32(b).astype(np.float16).view(np.uint16)) << 16)
    ).view(np.int32),
    "v_cvt_pk_bf16_f32": lambda a, b: (
        _u32(_f32(a).astype(D.BF16).view(np.uint16))
        | (_u32(_f32(b).astype(D.BF16).view(np.uint16)) << 16)
    ).view(np.int32),
}


_CMP = {
    "gt": np.greater,
    "lt": np.less,
    "ge": np.greater_equal,
    "le": np.less_equal,
    "eq": np.equal,
    "ne": np.not_equal,
}
_CMP_ASM = re.compile(
    r"^v_cmp_(gt|lt|ge|le|eq|ne)_(f32|i32|u32)(?:_e32|_e64)?\s+(\S+),\s*(\S+),\s*(\S+)$"
)
_DS_ASM = re.compile(
    r"^ds_(read|write)_(b32|b64|b128|b64_tr_b16|b64_tr_b8|b64_tr_b4|b96_tr_b6)"
    r"\s+(\S+),\s*(\S+)(?:\s+offset:(\d+))?$"
)
_GLOBAL_ASM = re.compile(r"^global_(load|store)_dword(x2|x4)?\s+(\S+),\s*(\S+),\s*off(.*)$")
_NOOP_ASM = re.compile(r"^(s_nop|s_sleep|s_setprio|buffer_wbl2|buffer_inv|s_waitcnt\s+lgkmcnt)")
_TR = {
    "b64_tr_b16": "llvm.amdgcn.ds.read.tr16.b64",
    "b64_tr_b8": "llvm.amdgcn.ds.read.tr8.b64",
    "b64_tr_b4": "llvm.amdgcn.ds.read.tr4.b64",
    "b96_tr_b6": "llvm.amdgcn.ds.read.tr6.b96",
}


def _transpose_read(w, ptr, name):
    bits, n, nbytes = _TRANSPOSE[name]
    offs = ptr.off[:, None] + np.arange(nbytes)[None, :]
    codes = _unpack(w.read_bytes(ptr.mem, offs), bits, n)
    out = np.zeros_like(codes)
    for lane in range(LANES):
        blk = lane // 16 * 16
        for e in range(n):
            out[lane, e] = codes[blk + (16 // n) * e + (lane % 16) // n, lane % n]
    return _pack(out, bits, nbytes)


def _inline_asm(comp, call):
    """Inline asm: the instruction forms the dialect and earlier agent runs emitted. Anything
    else is Incomplete."""
    text = call.args[0].value
    constraints = [c.strip() for c in call.args[1].value.split(",")]
    inputs = [comp.expr(a) for a in list(call.args)[3:]]
    outs = [c for c in constraints if c.startswith("=")]
    ins = [c for c in constraints if not c.startswith("=") and not c.startswith("~")]
    n_out = len(outs)
    if n_out > 1:
        raise Incomplete("inline asm with several outputs")
    rdt, rlanes = _ty(call)
    steps = [_asm_step(line) for line in re.split(r"[\n;]", text) if line.strip()]
    steps = [s for s in steps if s is not None]

    def f(w):
        vals = [x(w) for x in inputs]
        st = {"vals": vals, "out": {}, "vcc": np.zeros(LANES, np.bool_)}

        def read(tok):
            if tok == "vcc":
                return st["vcc"]
            if not tok.startswith("$"):
                try:
                    return D.full(int(tok, 0), np.int32)
                except ValueError:
                    raise Incomplete(f"inline asm operand {tok}") from None
            k = int(tok[1:])
            if k < n_out:
                if k in st["out"]:
                    return st["out"][k]
                tied = [i for i, c in enumerate(ins) if c == str(k)]
                if not tied:
                    raise Incomplete(f"inline asm reads output ${k} before writing it")
                return vals[tied[0]]
            return vals[k - n_out]

        def write(tok, v):
            k = int(tok.lstrip("$"))
            if k >= n_out:
                raise Incomplete("inline asm writing an input operand")
            st["out"][k] = v

        for step in steps:
            step(w, read, write, st)
        result = st["out"].get(0)
        if result is None and n_out:
            tied = [i for i, c in enumerate(ins) if c == "0"]
            if not tied:
                raise Incomplete(f"inline asm output not produced: {text!r}")
            result = vals[tied[0]]  # an untouched tied operand passes through
        if result is None or rdt == D.OBJECT:
            return result
        result = np.asarray(result)
        if result.dtype != rdt:
            result = D.bitcast(result, rdt, rlanes) if result.dtype != np.bool_ else result
        return result

    return f


def _asm_step(line):
    line = line.strip()
    if line.startswith("//") or _NOOP_ASM.match(line):
        return None
    m = re.match(r"s_waitcnt\s+(.*)$", line)
    if m:
        vm = re.search(r"vmcnt\((\d+)\)", m.group(1))
        n = int(vm.group(1)) if vm else None
        return (lambda w, read, write, st: w.wait_vm(n)) if n is not None else None
    m = _MFMA_SCALE_ASM.match(line)
    if m:
        shape, d, a, b, c, sa, sb = m.groups()[:7]
        mods = _asm_modifiers(m.group(8))
        oa = mods["op_sel"][0] | (mods["op_sel_hi"][0] << 1)
        ob = mods["op_sel"][1] | (mods["op_sel_hi"][1] << 1)

        def mfma(w, read, write, st):
            r = M.mfma_scale(
                shape,
                read("$" + a),
                read("$" + b),
                read("$" + c),
                mods["cbsz"],
                mods["blgp"],
                oa,
                read("$" + sa),
                ob,
                read("$" + sb),
            )
            write("$" + d, r)

        return mfma
    m = _CMP_ASM.match(line)
    if m:
        op, ty, dst, a, b = m.groups()
        cast = {"f32": _f32, "i32": lambda x: np.asarray(x).astype(np.int32), "u32": _u32}[ty]

        def cmp(w, read, write, st):
            r = _CMP[op](cast(read(a)), cast(read(b))) & w.mask
            if dst == "vcc":
                st["vcc"] = r
            else:
                write(dst, r)

        return cmp
    m = re.match(r"^s_mov_b64\s+(\S+),\s*vcc$", line)
    if m:
        dst = m.group(1)

        def ballot(w, read, write, st):
            bits = int(sum(1 << int(i) for i in np.nonzero(st["vcc"])[0]))
            write(dst, np.full(LANES, np.int64(np.uint64(bits).view(np.int64))))

        return ballot
    m = _DS_ASM.match(line)
    if m:
        kind, width, x, y, off = m.groups()
        off = int(off or 0)
        if width in _TR:
            name = _TR[width]

            def tr(w, read, write, st):
                p = read(y)
                write(x, _transpose_read(w, Ptr(p.mem, p.off + off), name))

            return tr
        nb = {"b32": 4, "b64": 8, "b128": 16}[width]

        def ds(w, read, write, st):
            if kind == "read":
                p = read(y)
                offs = p.off[:, None] + off + np.arange(nb)[None, :]
                write(x, w.read_bytes(p.mem, offs))
            else:
                p, v = read(x), read(y)
                raw = np.ascontiguousarray(v).reshape(LANES, -1).view(np.uint8)[:, :nb]
                w.write_bytes(p.mem, p.off[:, None] + off + np.arange(nb)[None, :], raw)

        return ds
    m = _GLOBAL_ASM.match(line)
    if m:
        kind, width, x, y, _mods = m.groups()
        nb = {None: 4, "x2": 8, "x4": 16}[width]

        def glob(w, read, write, st):
            if kind == "load":
                p = read(y)
                write(x, w.read_bytes(p.mem, p.off[:, None] + np.arange(nb)[None, :], vmem=True))
            else:
                p, v = read(x), read(y)
                raw = np.ascontiguousarray(v).reshape(LANES, -1).view(np.uint8)[:, :nb]
                w.write_bytes(p.mem, p.off[:, None] + np.arange(nb)[None, :], raw, vmem=True)

        return glob
    m = re.match(
        r"^global_atomic_(add|sub|and|or|xor|smax|smin|umax|umin|swap)\s+(.*?),\s*off(.*)$", line
    )
    if m:
        op, operands, mods = m.groups()
        toks = [t.strip() for t in operands.split(",")]
        returns = bool(re.search(r"\b(sc0|glc)\b", mods))
        code = {
            "add": 0,
            "sub": 1,
            "and": 2,
            "or": 3,
            "xor": 4,
            "smax": 5,
            "smin": 6,
            "umax": 7,
            "umin": 8,
            "swap": 9,
        }[op]
        fn = _ATOMIC[code]
        if returns != (len(toks) == 3):
            raise Incomplete(f"inline asm atomic operands: {line}")

        def atomic(w, read, write, st):
            p, v = read(toks[-2]), np.asarray(read(toks[-1])).astype(np.int32)
            old = w.atomic(p, np.dtype(np.int32), lambda o, lane: fn(o, v[lane : lane + 1]))
            if returns:
                write(toks[0], old)

        return atomic
    m = _VALU_ASM.match(line)
    if m and m.group(1) in _VALU:
        fn = _VALU[m.group(1)]
        toks = [t.strip() for t in m.group(2).split(",")]
        d, srcs = toks[0], toks[1:]

        def valu(w, read, write, st):
            write(d, fn(*[read(t) for t in srcs]))

        return valu
    raise Incomplete(f"inline asm instruction: {line}")


OPS = {
    "tirx.address_of": _address_of,
    "tirx.reinterpret": _reinterpret,
    "tirx.if_then_else": _if_then_else,
    "prim.if_then_else": _if_then_else,
    "tirx.likely": _identity,
    "tirx.call_llvm_intrin": _llvm_intrin,
    "tirx.call_llvm_pure_intrin": _llvm_intrin,
    "tirx.call_pure_extern": _pure_extern,
    "tirx.call_llvm_inline_asm": _inline_asm,
    "tirx.amdgcn_load": _load,
    "tirx.amdgcn_store": _store,
    "tirx.amdgcn_buffer_load": _buffer_load,
    "tirx.amdgcn_buffer_store": _buffer_store,
    "tirx.amdgcn_buffer_load_lds": _buffer_load_lds,
    "tirx.amdgcn_atomic": _atomic,
    "tirx.amdgcn_atomic_cas": _atomic_cas,
    "tirx.amdgcn_fence": _nop,
    "tirx.amdgcn_permlane_swap": _permlane_swap,
    "tirx.amdgcn_cvt_pk_bf16_f32": _cvt_pk_bf16,
}
