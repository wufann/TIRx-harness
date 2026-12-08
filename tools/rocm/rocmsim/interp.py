"""TIR -> Python closures, executed one wave (64 lanes, numpy rows) at a time.

Expressions compile to ``f(w) -> ndarray`` (shape (64,) or (64, lanes)); statements compile to
``Code`` objects that either run straight through (``run``) or are generators (``gen``) when
they contain a barrier or a loop that may spin, so that a workgroup's waves can be
interleaved at those points. ``w`` is the executing ``Wave``; ``w.mask`` is its EXEC mask.
"""

from __future__ import annotations

import numpy as np
import tvm_ffi

from . import dtypes as D
from .dtypes import LANES, Incomplete

LANE_IDS = np.arange(LANES)


class Code:
    __slots__ = ("gen", "run")

    def __init__(self, run=None, gen=None):
        self.run, self.gen = run, gen

    def iterate(self, w):
        """Generator running the statement (for callers that may yield)."""
        if self.gen is not None:
            yield from self.gen(w)
        else:
            self.run(w)


def where(node) -> str:
    loc = getattr(node, "loc", None)
    line = getattr(loc, "start_line", None)
    if line is None:
        return ""
    src = str(getattr(getattr(loc, "source_name", None), "name", "") or loc.source_name)
    src = src.split("(")[-1].split(",")[0] if "SourceName(" in src else src
    return f"{src}:{line}"


class LocalTensor:
    """A register array: (64, n * vl) scalars (``vl`` lanes per vector element)."""

    __slots__ = ("arr", "name", "vl")

    def __init__(self, name, dt, n, vl=1):
        self.name, self.vl = name, vl
        self.arr = np.zeros((LANES, n * vl), dt)


class MemTensor:
    """A tensor in global memory or LDS: a Memory and a uniform byte base."""

    __slots__ = ("base", "dt", "mem", "name", "nelem", "vl")

    def __init__(self, name, mem, base, dt, nelem, vl=1):
        self.name, self.mem, self.base, self.dt, self.nelem = name, mem, base, dt, nelem
        self.vl = vl

    @property
    def esize(self):
        return self.dt.itemsize * self.vl


def _handle(obj) -> int:
    return obj.__chandle__()


def _op_name(call) -> str:
    return getattr(call.op, "name", str(call.op))


def _int_of(expr):
    """The value of an integer constant, else None."""
    if type(expr).__name__ != "IntImm":
        return None
    return int(expr.value)


def _trunc_div(a, b):
    b = np.where(b == 0, 1, b)
    q = np.abs(a) // np.abs(b)
    return np.where((a < 0) != (b < 0), -q, q).astype(a.dtype)


def _binary(name, dt):
    """numpy implementation of a TIR binary op with result element type ``dt``."""
    flt = dt is not None and D.is_float(dt)
    if name == "Add":
        return lambda a, b: a + b
    if name == "Sub":
        return lambda a, b: a - b
    if name == "Mul":
        return lambda a, b: a * b
    if name == "Div":
        return (lambda a, b: a / b) if flt else _trunc_div
    if name == "Mod":
        if flt:
            return np.fmod
        return lambda a, b: (a - _trunc_div(a, b) * np.where(b == 0, 1, b)).astype(a.dtype)
    if name == "FloorDiv":
        return (lambda a, b: np.floor(a / b)) if flt else (lambda a, b: a // np.where(b == 0, 1, b))
    if name == "FloorMod":
        return (
            (lambda a, b: a - np.floor(a / b) * b)
            if flt
            else (lambda a, b: a % np.where(b == 0, 1, b))
        )
    if name == "Min":
        return np.fmin if flt else np.minimum
    if name == "Max":
        return np.fmax if flt else np.maximum
    if name == "LShift":
        return lambda a, b: np.left_shift(a, b.astype(a.dtype))
    if name == "RShift":
        return lambda a, b: np.right_shift(a, b.astype(a.dtype))
    if name == "BitwiseAnd":
        return np.bitwise_and
    if name == "BitwiseOr":
        return np.bitwise_or
    if name == "BitwiseXor":
        return np.bitwise_xor
    if name in ("And",):
        return np.logical_and
    if name in ("Or",):
        return np.logical_or
    cmp = {
        "EQ": np.equal,
        "NE": np.not_equal,
        "LT": np.less,
        "LE": np.less_equal,
        "GT": np.greater,
        "GE": np.greater_equal,
    }
    if name in cmp:
        return cmp[name]
    return None


def _same_lanes(a, b):
    if a.ndim == b.ndim:
        return a, b
    if a.ndim == 1:
        return a[:, None], b
    return a, b[:, None]


class Compiler:
    """Compiles one function body; variables get slots in the wave's ``env`` list."""

    def __init__(self, ops, drop=()):
        self.ops = ops  # name -> builder(compiler, call) -> closure
        self.slots: dict = {}
        self.cache: dict = {}
        self.drop = set(drop)  # sync point ids compiled as no-ops (mutation tests)
        self.sync_points: list = []  # (id, kind, location) of barriers / waitcnts

    def slot(self, var) -> int:
        h = _handle(var)
        s = self.slots.get(h)
        if s is None:
            s = self.slots[h] = len(self.slots)
        return s

    # ------------------------------------------------------------------ expressions

    def expr(self, node):
        h = _handle(node)
        f = self.cache.get(h)
        if f is None:
            try:
                f = self.cache[h] = self._expr(node)
            except Incomplete as exc:
                if " in: " in str(exc):
                    raise
                raise Incomplete(f"{exc} in: {str(node)[:160]}") from None
        return f

    def _expr(self, node):
        kind = type(node).__name__
        if kind in ("IntImm", "FloatImm"):
            dt, lanes = D.parse(node.ty)
            const = D.full(node.value, dt, lanes)
            const.setflags(write=False)
            return lambda w: const
        if kind == "StringImm":
            s = node.value
            return lambda w: s
        if kind == "Var":
            s = self.slot(node)
            name = node.name

            def var(w):
                v = w.env[s]
                if v is None:
                    raise Incomplete(f"variable {name} read before it is bound")
                return v

            return var
        if kind == "Cast":
            dt, _ = D.parse(node.ty)
            f = self.expr(node.value)
            return lambda w: D.convert(f(w), dt)
        if kind in ("Not",):
            f = self.expr(node.a)
            return lambda w: np.logical_not(f(w))
        if kind == "BitwiseNot":
            f = self.expr(node.a)
            return lambda w: np.invert(f(w))
        if kind == "Select":
            c, t, e = (
                self.expr(node.condition),
                self.expr(node.true_value),
                self.expr(node.false_value),
            )

            def select(w):
                cond, a, b = c(w), t(w), e(w)
                if cond.ndim < a.ndim:
                    cond = cond[:, None]
                return np.where(cond, a, b)

            return select
        if kind == "Let":
            s, v, b = self.slot(node.var), self.expr(node.value), self.expr(node.body)

            def let(w):
                w.env[s] = v(w)
                return b(w)

            return let
        if kind == "Ramp":
            dt, lanes = D.parse(node.ty)
            base, stride = self.expr(node.base), self.expr(node.stride)
            steps = np.arange(lanes)
            return lambda w: (base(w)[:, None] + stride(w)[:, None] * steps).astype(dt)
        if kind == "Broadcast":
            _, lanes = D.parse(node.ty)
            v = self.expr(node.value)
            return lambda w: np.repeat(v(w)[:, None], lanes, axis=1)
        if kind == "Shuffle":
            vecs = [self.expr(x) for x in node.vectors]
            idx = [_int_of(i) for i in node.indices]
            if any(i is None for i in idx):
                raise Incomplete("Shuffle with non-constant indices")
            _, lanes = D.parse(node.ty)

            def shuffle(w):
                parts = [v(w) for v in vecs]
                cat = np.concatenate([p if p.ndim == 2 else p[:, None] for p in parts], axis=1)
                out = cat[:, idx]
                return out[:, 0] if lanes == 1 else out

            return shuffle
        if kind == "TensorLoad":
            return self._tensor_load(node)
        if kind == "Call":
            name = _op_name(node)
            builder = self.ops.get(name)
            if builder is None:
                raise Incomplete(f"call {name}")
            return builder(self, node)
        fn = _binary(kind, None if kind in ("And", "Or") else D.parse(node.ty)[0])
        if fn is not None:
            a, b = self.expr(node.a), self.expr(node.b)
            dt = D.parse(node.ty)[0]

            def binop(w):
                x, y = _same_lanes(a(w), b(w))
                r = fn(x, y)
                return r if r.dtype == dt else r.astype(dt)

            return binop
        raise Incomplete(f"expression {kind}")

    def _tensor_load(self, node):
        s = self.slot(node.source)
        if len(node.indices) != 1:
            raise Incomplete("multi-dimensional tensor access (expected flattened TIR)")
        idx = self.expr(node.indices[0])
        dt, lanes = D.parse(node.ty)

        def load(w):
            t = w.env[s]
            i = idx(w)
            if isinstance(t, LocalTensor):
                return w.local_read(t, i)
            off = t.base + i.astype(np.int64) * t.esize
            return w.mem_read(t.mem, off, t.dt, lanes, contiguous=t.vl > 1)

        return load

    # ------------------------------------------------------------------ statements

    def stmt(self, node) -> Code:
        kind = type(node).__name__
        method = getattr(self, "_s_" + kind, None)
        if method is None:
            raise Incomplete(f"statement {kind}")
        return method(node)

    def _seq(self, stmts) -> Code:
        codes = [self.stmt(s) for s in stmts]
        if all(c.gen is None for c in codes):
            runs = [c.run for c in codes]

            def run(w):
                for r in runs:
                    r(w)

            return Code(run=run)

        def gen(w):
            for c in codes:
                if c.gen is not None:
                    yield from c.gen(w)
                else:
                    c.run(w)

        return Code(gen=gen)

    def _s_SeqStmt(self, node):
        return self._seq(list(node.seq))

    def _s_Evaluate(self, node):
        value = node.value
        at = where(node)
        if type(value).__name__ == "Call":
            name = _op_name(value)
            intrin = self.ops.intrinsic_name(value)
            if intrin in ("llvm.amdgcn.s.barrier", "llvm.amdgcn.s.waitcnt") or name in (
                "tirx.tvm_storage_sync",
                "tirx.storage_sync",
            ):
                sid = len(self.sync_points)
                kind = "barrier"
                if intrin.endswith("waitcnt"):
                    imm = _int_of(value.args[1])
                    vm = None if imm is None else (imm & 0xF) | (((imm >> 14) & 3) << 4)
                    lgkm = None if imm is None else (imm >> 8) & 0xF
                    parts = [
                        f"vmcnt({vm})" if vm is not None and vm < 63 else "",
                        f"lgkmcnt({lgkm})" if lgkm is not None and lgkm < 15 else "",
                    ]
                    kind = "s_waitcnt " + (" ".join(p for p in parts if p) or "(none)")
                n = sum(1 for p in self.sync_points if p[1].split()[0] == kind.split()[0])
                label = at or f"{kind.split()[0]} #{n} in program order"
                self.sync_points.append((sid, kind, label))
                if sid in self.drop:
                    return Code(run=lambda w: None)
            if intrin == "llvm.amdgcn.s.barrier":

                def barrier(w):
                    w.loc = at
                    yield "barrier"

                return Code(gen=barrier)
            if name in ("tirx.tvm_storage_sync", "tirx.storage_sync"):

                def sync(w):
                    w.loc = at
                    yield "barrier"

                return Code(gen=sync)
        f = self.expr(value)

        def run(w):
            w.loc = at
            f(w)

        return Code(run=run)

    def _s_Bind(self, node):
        s = self.slot(node.var)
        at = where(node)
        value = node.value
        name = node.var.name
        if type(value).__name__ == "Call" and _op_name(value) in (
            "tirx.alloc_tensor",
            "tirx.decl_tensor",
        ):
            make = self.ops.tensor_maker(self, value, name)

            def bind_tensor(w):
                w.loc = at
                w.env[s] = make(w)

            return Code(run=bind_tensor)
        f = self.expr(value)

        def bind(w):
            w.loc = at
            w.env[s] = f(w)

        return Code(run=bind)

    def _s_TensorStore(self, node):
        s = self.slot(node.dest)
        if len(node.indices) != 1:
            raise Incomplete("multi-dimensional tensor store (expected flattened TIR)")
        idx, val = self.expr(node.indices[0]), self.expr(node.value)
        at = where(node)

        def store(w):
            w.loc = at
            t = w.env[s]
            i, v = idx(w), val(w)
            if isinstance(t, LocalTensor):
                w.local_write(t, i, v)
            else:
                off = t.base + i.astype(np.int64) * t.esize
                w.mem_write(t.mem, off, t.dt, v, contiguous=t.vl > 1)

        return Code(run=store)

    def _s_If(self, node):
        cond = self.expr(node.condition)
        then = self.stmt(node.then_case)
        other = self.stmt(node.else_case) if node.else_case is not None else None
        at = where(node)

        def split(w):
            c = cond(w)
            old = w.mask
            return old, old & c, old & ~c

        if then.gen is None and (other is None or other.gen is None):

            def run(w):
                w.loc = at
                old, mt, me = split(w)
                if mt.any():
                    w.mask = mt
                    then.run(w)
                if other is not None and me.any():
                    w.mask = me
                    other.run(w)
                w.mask = old

            return Code(run=run)

        def gen(w):
            w.loc = at
            old, mt, me = split(w)
            if mt.any():
                w.mask = mt
                yield from then.iterate(w)
            if other is not None and me.any():
                w.mask = me
                yield from other.iterate(w)
            w.mask = old

        return Code(gen=gen)

    def _s_For(self, node):
        s = self.slot(node.var)
        begin, end, step = self.expr(node.begin), self.expr(node.end), self.expr(node.step)
        body = self.stmt(node.body)
        dt = D.parse(node.var.ty)[0]
        at = where(node)

        def bounds(w):
            b, e, st = begin(w), end(w), step(w)
            m = w.mask
            uniform = (
                (b[m] == b[m][0]).all() and (e[m] == e[m][0]).all() and (st[m] == st[m][0]).all()
                if m.any()
                else True
            )
            return b, e, st, uniform

        def lane_iter(w, b, e, st):
            """Per-lane trip counts: lanes leave the loop as they finish."""
            old = w.mask
            i = b.copy()
            while True:
                active = old & (i < e)
                if not active.any():
                    break
                w.mask = active
                w.env[s] = i.astype(dt)
                yield
                i = i + st
            w.mask = old

        if body.gen is None:

            def run(w):
                w.loc = at
                b, e, st, uniform = bounds(w)
                if not w.mask.any():
                    return
                if uniform:
                    m = w.mask
                    lo, hi, inc = int(b[m][0]), int(e[m][0]), int(st[m][0])
                    for i in range(lo, hi, inc):
                        w.env[s] = D.full(i, dt)
                        body.run(w)
                else:
                    for _ in lane_iter(w, b, e, st):
                        body.run(w)

            return Code(run=run)

        def gen(w):
            w.loc = at
            b, e, st, uniform = bounds(w)
            if not w.mask.any():
                return
            if uniform:
                m = w.mask
                lo, hi, inc = int(b[m][0]), int(e[m][0]), int(st[m][0])
                for i in range(lo, hi, inc):
                    w.env[s] = D.full(i, dt)
                    yield from body.gen(w)
            else:
                for _ in lane_iter(w, b, e, st):
                    yield from body.gen(w)

        return Code(gen=gen)

    def _s_While(self, node):
        cond = self.expr(node.condition)
        body = self.stmt(node.body)
        at = where(node)

        def gen(w):
            old = w.mask
            n = 0
            while True:
                w.loc = at
                active = old & cond(w)
                if not active.any():
                    break
                w.mask = active
                yield from body.iterate(w)
                w.mask = old
                n += 1
                if n > w.sim.spin_limit:
                    w.spin(at)
                yield "spin"
            w.mask = old

        return Code(gen=gen)

    def _s_RegionStmt(self, node):
        name = node.op.name
        body = self.stmt(node.body)
        if name == "tirx.launch_thread":
            tag = node.args[0].value
            s = self.slot(node.body_params[0])
            extent = self.expr(node.args[1])

            def bind(w):
                w.env[s] = w.thread_index(tag, extent(w))

            if body.gen is None:

                def run(w):
                    bind(w)
                    body.run(w)

                return Code(run=run)

            def gen(w):
                bind(w)
                yield from body.gen(w)

            return Code(gen=gen)
        if name in ("tirx.compute_scope",):
            return body
        raise Incomplete(f"region {name}")

    def _s_AssertStmt(self, node):
        cond = self.expr(node.condition)
        at = where(node)

        def run(w):
            w.loc = at
            c = cond(w)
            if not np.asarray(c)[w.mask].all():
                w.finding("assert", "error", "assertion failed", at)

        return Code(run=run)

    def _s_Return(self, node):
        return Code(run=lambda w: None)


def walk(obj, visit):
    tvm_ffi.structural_walk(obj, visit)
