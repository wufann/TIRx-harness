"""rocmsim: a wave-level interpreter of lowered gfx950 TIR that checks synchronization.

It runs a compiled kernel's device TIR (after all TIRx lowering, just before LLVM) for a few
workgroups on the CPU: 64 lanes per wave as numpy rows, EXEC masks for control flow, the
waves of a workgroup interleaved at barriers. Alongside the values it tracks

- LDS races: a read or write by one wave of LDS another wave wrote / read with no barrier
  in between, or a DMA (``buffer_load ... lds``) still in flight because its wave did not
  wait (vmcnt) before the barrier;
- reads of LDS nothing wrote, accesses outside a global buffer / LDS allocation / register
  array (buffer loads past ``num_records`` read 0 as on the GPU and are not reported);
- loops that never finish (a wait on another workgroup or a missing wave), waves running
  different numbers of barriers.

Usage::

    import rocmsim
    with rocmsim.capture() as programs:
        f = kernel.compile()                 # or tvm_tirx.compile(func, target=...)
    res = programs[-1].run(*args, workgroups=[(0, 0, 0), (1, 0, 0)])
    print(res.format())
    print(rocmsim.parity(f, *gpu_args).format())   # also run on the GPU and compare

Operations without semantics stop the run with ``INCOMPLETE: <op>`` instead of guessing.
Values match the GPU bit for bit except for float rounding inside MFMA sums, transcendental
approximations (exp2 / rcp / ...) and FMA contraction (compare with a tolerance there).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np

from .dtypes import Incomplete
from .sim import Program, Result, _to_bytes, capture

__all__ = ["Incomplete", "Program", "Result", "capture", "parity", "parity_mode", "racecheck"]


def racecheck(compiled, *args, **kwargs) -> Result:
    """Simulate a compiled kernel (compiled inside ``capture``) on host copies of ``args``."""
    prog = getattr(compiled, "rocmsim_program", None)
    if prog is None:
        raise ValueError("compile the kernel inside rocmsim.capture() first")
    return prog.run(*args, **kwargs)


@dataclass
class Parity:
    sim: Result
    tensors: dict = field(default_factory=dict)  # name -> (compared, mismatched, max |diff|)

    @property
    def ok(self) -> bool:
        return not self.sim.incomplete and all(t[1] == 0 for t in self.tensors.values())

    def format(self) -> str:
        parts = [
            f"{n}: {c} compared, {m} differ"
            + (f" (max |diff| {d:.3g}, max |value| {g:.3g})" if m else "")
            for n, (c, m, d, g) in self.tensors.items()
        ]
        return "parity: " + ("; ".join(parts) or "nothing written") + "\n" + self.sim.format()


def _readback(arg):
    raw, dt, shape = _to_bytes(arg)
    return raw.view(dt).reshape(shape) if raw.size else raw


def _compare(prog_result, before, after, names, atol, rtol, ulp=4):
    out = {}
    for name, (raw_after, dt) in zip(names, after):
        mem = prog_result.memories.get(name)
        if mem is None:
            continue
        written = mem.written.copy()
        if prog_result.partial:
            written &= ~mem.atomic
        written = written.reshape(-1, dt.itemsize).all(axis=1)
        sim_vals = mem.data.view(dt)
        gpu_vals = raw_after.view(dt)
        idx = np.nonzero(written)[0]
        if idx.size == 0:
            continue
        a, b = sim_vals[idx], gpu_vals[idx]
        if dt.kind == "f":
            # MFMA sums round differently inside: allow a few ulps of the tensor's magnitude
            mag = float(np.nanmax(np.abs(b.astype(np.float64)))) if b.size else 0.0
            spacing = float(np.spacing(np.float32(mag))) if np.isfinite(mag) else 0.0
            close = np.abs(a.astype(np.float64) - b.astype(np.float64)) <= np.maximum(
                atol + rtol * np.abs(b.astype(np.float64)), ulp * spacing
            )
            same = close | (a == b) | (np.isnan(a) & np.isnan(b))
            diff = float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        else:
            same = a == b
            diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        mag = float(np.nanmax(np.abs(b.astype(np.float64)))) if dt.kind in "fiu" else 0.0
        out[name] = (int(idx.size), int((~same).sum()), diff, mag)
    return out


def parity(compiled, *args, atol=0.0, rtol=0.0, **kwargs) -> Parity:
    """Simulate on host copies of ``args``, run ``compiled`` on the GPU, compare every element
    the simulated workgroups wrote. ``atol`` / ``rtol`` apply to float tensors."""
    prog = getattr(compiled, "rocmsim_program", None)
    if prog is None:
        raise ValueError("compile the kernel inside rocmsim.capture() first")
    res = prog.run(*args, **kwargs)
    _gpu_call(compiled, *args)
    after = [(_to_bytes(a)[0], _to_bytes(a)[1]) for a in args]
    names = [p.name for p in prog.entry().params]
    return Parity(res, _compare(res, None, after, names, atol, rtol))


def _gpu_call(compiled, *args):
    call = getattr(type(compiled), "_rocmsim_gpu_call", None) or type(compiled).__call__
    call(compiled, *args)
    try:
        import torch

        torch.cuda.synchronize()
    except Exception:
        pass


@contextlib.contextmanager
def parity_mode(atol=1e-5, rtol=1e-5, max_workgroups=16, **kwargs):
    """Inside the block, every call of an Executable compiled under ``capture`` is also
    simulated and compared (the GPU result is what the caller sees). Yields the report list
    of (program, Parity or exception)."""
    from tvm_tirx.codegen import executable as E

    reports = []
    orig = E.Executable.__call__

    def call(self, *args, **kw):
        prog = getattr(self, "rocmsim_program", None)
        if prog is None or kw:
            return orig(self, *args, **kw)
        try:
            res = prog.run(*args, max_workgroups=max_workgroups, **kwargs)
        except Exception as exc:
            reports.append((prog, exc))
            return orig(self, *args, **kw)
        out = orig(self, *args, **kw)
        try:
            import torch

            torch.cuda.synchronize()
        except Exception:
            pass
        after = [(_to_bytes(a)[0], _to_bytes(a)[1]) for a in args]
        names = [p.name for p in prog.entry().params]
        reports.append((prog, Parity(res, _compare(res, None, after, names, atol, rtol))))
        return out

    E.Executable.__call__ = call
    E.Executable._rocmsim_gpu_call = orig
    try:
        yield reports
    finally:
        E.Executable.__call__ = orig
        del E.Executable._rocmsim_gpu_call
