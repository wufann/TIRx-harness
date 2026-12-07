"""Waves, workgroups and kernel launches; programs captured from tvm_tirx compiles."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np

from . import dtypes as D
from .dtypes import LANES, Incomplete
from .interp import LANE_IDS, Compiler, LocalTensor, MemTensor, _op_name, walk
from .memory import Findings, Lds, Memory, Ptr, byte_offsets
from .ops import OpTable


class Abort(Exception):
    """Stops one wave (spin limit, fatal finding)."""


# ------------------------------------------------------------------ wave


class Wave:
    def __init__(self, sim, wg, index: int, nslots: int):
        self.sim, self.wg, self.index = sim, wg, index
        self.env = [None] * nslots
        self.tids = index * LANES + LANE_IDS
        self.mask = self.tids < (wg.nthreads if wg is not None else LANES)
        self.vm: list = []  # outstanding vector-memory ops, oldest first (None or a DMA)
        self.loc = ""
        self.barriers = 0
        self.alloc_seq = 0

    # -- reporting

    def finding(self, check, severity, message, where=None):
        tag = f"wg {self.wg.block}, wave {self.index}: " if self.wg is not None else ""
        self.sim.findings.add(
            check,
            severity,
            tag + message if check == "spin" else message,
            where if where is not None else self.loc,
        )

    def spin(self, at):
        self.finding(
            "spin",
            "error",
            f"loop still running after {self.sim.spin_limit} iterations: a wait that is "
            "never satisfied (another workgroup, or a wave that never arrives)",
            at,
        )
        raise Abort()

    # -- threads

    def thread_index(self, tag, extent):
        if tag.startswith("blockIdx."):
            return D.full(self.wg.block["xyz".index(tag[-1])], np.int32)
        if tag.startswith("threadIdx."):
            x, y, _z = self.wg.block_dims
            k = "xyz".index(tag[-1])
            v = (self.tids % x, (self.tids // x) % y, self.tids // (x * y))[k]
            return v.astype(np.int32)
        if tag in ("vthread", "warp"):
            raise Incomplete(f"launch_thread {tag}")
        raise Incomplete(f"launch_thread {tag}")

    # -- registers

    @staticmethod
    def _columns(t, i):
        i = i.astype(np.int64)
        if t.vl > 1:
            i = (i if i.ndim == 2 else i[:, None]) * t.vl
            i = (i[:, :, None] + np.arange(t.vl)).reshape(LANES, -1)
        return i

    def local_read(self, t: LocalTensor, i):
        n = t.arr.shape[1]
        i = self._columns(t, i)
        bad = (i < 0) | (i >= n)
        if bad.any():
            m = self.mask if i.ndim == 1 else self.mask[:, None]
            if (bad & m).any():
                self.finding("oob", "error", f"register tensor {t.name}[{n}] indexed out of range")
            i = np.clip(i, 0, n - 1)
        if i.ndim == 1:
            return t.arr[LANE_IDS, i]
        return t.arr[LANE_IDS[:, None], i]

    def local_write(self, t: LocalTensor, i, v):
        n = t.arr.shape[1]
        i = self._columns(t, i)
        m = self.mask
        v = np.asarray(v)
        if v.shape != i.shape:
            v = np.broadcast_to(v if v.ndim != 1 or i.ndim == 1 else v[:, None], i.shape)
        if i.ndim == 1:
            if ((i < 0) | (i >= n))[m].any():
                self.finding("oob", "error", f"register tensor {t.name}[{n}] stored out of range")
            lanes = LANE_IDS[m]
            t.arr[lanes, np.clip(i[m], 0, n - 1)] = v[m]
        else:
            if ((i < 0) | (i >= n))[m].any():
                self.finding("oob", "error", f"register tensor {t.name}[{n}] stored out of range")
            lanes = LANE_IDS[m]
            t.arr[lanes[:, None], np.clip(i[m], 0, n - 1)] = v[m]

    # -- memory

    def mem_read(self, mem, offs, dt, lanes, contiguous=False):
        size = dt.itemsize
        if offs.ndim == 1 and lanes > 1 and contiguous:
            offs = offs[:, None] + np.arange(lanes)[None, :] * size
        b = self.read_bytes(mem, byte_offsets(offs, size), vmem=mem.kind == "global")
        return D.bitcast(b, dt, lanes if (offs.ndim == 2 or lanes > 1) else 1)

    def mem_write(self, mem, offs, dt, value, contiguous=False):
        value = np.asarray(value)
        if value.dtype != dt and not (value.dtype.itemsize == dt.itemsize):
            value = D.convert(value, dt)
        raw = np.ascontiguousarray(value).reshape(LANES, -1).view(np.uint8)
        if offs.ndim == 1 and raw.shape[1] > dt.itemsize and contiguous:
            n = raw.shape[1] // dt.itemsize
            offs = offs[:, None] + np.arange(n)[None, :] * dt.itemsize
        self.write_bytes(mem, byte_offsets(offs, dt.itemsize), raw, vmem=mem.kind == "global")

    def _bounds(self, mem, offs, active, what):
        if mem.kind == "lds":
            ok = self.wg.in_allocation(offs)
        else:
            ok = (offs >= 0) & (offs < mem.nbytes)
        bad = active & ~ok
        if bad.any():
            lane = int(np.nonzero(bad.any(axis=1))[0][0])
            o = int(offs[bad][0])
            where = "LDS" if mem.kind == "lds" else f"global buffer {mem.name} ({mem.nbytes} B)"
            self.finding("oob", "error", f"{what} outside {where}: byte offset {o} (lane {lane})")
        return active & ok

    def read_bytes(self, mem, offs, valid=None, vmem=False):
        active = np.repeat(self.mask[:, None], offs.shape[1], axis=1)
        if valid is not None:
            active &= valid
        active = self._bounds(mem, offs, active, "read")
        out = np.zeros(offs.shape, np.uint8)
        if mem.kind == "lds":
            self.wg.lds_read(self, offs[active])
        out[active] = mem.data[offs[active]]
        if vmem:
            self.vm.append(None)
        return out

    def write_bytes(self, mem, offs, data, valid=None, vmem=False):
        active = np.repeat(self.mask[:, None], offs.shape[1], axis=1)
        if valid is not None:
            active &= valid
        active = self._bounds(mem, offs, active, "write")
        if mem.kind == "lds":
            self.wg.lds_write(self, offs[active])
        o = offs[active]
        mem.data[o] = data[active]
        mem.written[o] = True
        if vmem:
            self.vm.append(None)

    def dma(self, src_mem, src, valid, lds_ptr, dst):
        if lds_ptr.mem.kind != "lds":
            raise Incomplete("DMA destination is not LDS")
        active = np.repeat(self.mask[:, None], src.shape[1], axis=1)
        readable = self._bounds(src_mem, src, active & valid, "DMA read")
        data = np.zeros(src.shape, np.uint8)
        data[readable] = src_mem.data[src[readable]]
        dst_ok = self._bounds(lds_ptr.mem, dst, active, "DMA write to LDS")
        o = dst[dst_ok]
        self.wg.lds_write(self, o, dma=True)
        lds_ptr.mem.data[o] = data[dst_ok]
        self.vm.append(("dma", o, self.wg.allocation_ids(o)))

    def wait_vm(self, n):
        while len(self.vm) > n:
            e = self.vm.pop(0)
            if e is not None:
                self.wg.complete_dma(self, e[1])

    def wait_lds_dma(self, ids):
        """LLVM's own wait before an LDS access that may alias this wave's DMA in flight."""
        last = -1
        for j, e in enumerate(self.vm):
            if e is not None and e[2] & ids:
                last = j
        if last >= 0:
            self.wait_vm(len(self.vm) - last - 1)

    def atomic(self, ptr, dt, update):
        size = dt.itemsize
        offs = byte_offsets(ptr.off, size)
        active = self._bounds(ptr.mem, offs, np.repeat(self.mask[:, None], size, axis=1), "atomic")
        lane_ok = active.all(axis=1)
        out = np.zeros(LANES, dt)
        mem = ptr.mem
        if mem.kind == "lds":
            self.wg.lds_read(self, offs[lane_ok])
            self.wg.lds_write(self, offs[lane_ok])
        else:
            self.vm.append(None)
        for lane in np.nonzero(lane_ok)[0]:
            o = offs[lane]
            old = mem.data[o].copy().view(dt)
            new = np.asarray(update(old, lane)).astype(dt).reshape(1)
            out[lane] = old[0]
            mem.data[o] = new.view(np.uint8)
            mem.written[o] = True
            mem.atomic[o] = True
        return out


# ------------------------------------------------------------------ workgroup


class Workgroup:
    def __init__(self, sim, block, block_dims):
        self.sim = sim
        self.block = block
        self.block_dims = block_dims
        self.nthreads = int(np.prod(block_dims))
        nwaves = (self.nthreads + LANES - 1) // LANES
        self.lds = Lds(nwaves)
        self.allocs: dict = {}
        self.loc_ids: dict = {}
        self.locs: list = [""]
        self.w_loc = np.zeros(self.lds.capacity, np.int32)
        self.waves = [Wave(sim, self, i, sim.nslots) for i in range(nwaves)]
        self._bases = np.zeros(0, np.int64)
        self._ends = np.zeros(0, np.int64)

    # -- LDS allocations

    def lds_tensor(self, name, dt, n, w, vl=1):
        key = (name, w.alloc_seq)
        w.alloc_seq += 1
        base = self.allocs.get(key)
        if base is None:
            base = self.allocs[key] = self.lds.allocate(name, n * dt.itemsize * vl)
            self._bases = np.array([a.base for a in self.lds.allocations], np.int64)
            self._ends = np.array([a.base + a.nbytes for a in self.lds.allocations], np.int64)
        return MemTensor(name, self.lds.mem, base, dt, n, vl)

    def in_allocation(self, offs):
        if self._bases.size == 0:
            return np.zeros(offs.shape, np.bool_)
        k = np.searchsorted(self._bases, offs, side="right") - 1
        kk = np.clip(k, 0, None)
        return (k >= 0) & (offs < self._ends[kk])

    def allocation_ids(self, offs):
        if offs.size == 0:
            return frozenset()
        k = np.searchsorted(self._bases, offs, side="right") - 1
        return frozenset(np.unique(k).tolist())

    def _alloc_name(self, off):
        a = self.lds.allocation_of(int(off))
        return a.name if a is not None else "?"

    def _loc_id(self, loc):
        i = self.loc_ids.get(loc)
        if i is None:
            i = self.loc_ids[loc] = len(self.locs)
            self.locs.append(loc)
        return i

    # -- LDS race shadow

    def lds_read(self, w, B):
        if B.size == 0:
            return
        w.wait_lds_dma(self.allocation_ids(B))
        lds, r, e = self.lds, w.index, self.lds.epoch
        pend = lds.pending[B]
        bad = (pend >= 0) & (pend != r)
        if bad.any():
            j = int(np.argmax(bad))
            self._race(
                w,
                B[j],
                f"wave {r} reads LDS that wave {pend[j]}'s DMA has not completed "
                "(the writer is missing s_waitcnt vmcnt before the barrier, or the barrier)",
            )
        ww = lds.w_wave[B]
        bad = (ww >= 0) & (ww != r) & (lds.w_epoch[B] >= e)
        if bad.any():
            j = int(np.argmax(bad))
            self._race(
                w, B[j], f"wave {r} reads LDS that wave {ww[j]} wrote with no barrier in between"
            )
        if not lds.init[B].all():
            j = int(np.argmax(~lds.init[B]))
            w.finding(
                "uninit", "review", f"read of LDS {self._alloc_name(B[j])} before anything wrote it"
            )
        lds.r_epoch[r, B] = e

    def lds_write(self, w, B, dma=False):
        if B.size == 0:
            return
        if not dma:
            w.wait_lds_dma(self.allocation_ids(B))
        lds, me, e = self.lds, w.index, self.lds.epoch
        others = np.delete(lds.r_epoch[:, B], me, axis=0) if lds.nwaves > 1 else None
        if others is not None and others.size and (others >= e).any():
            j = int(np.argmax((others >= e).any(axis=0)))
            self._race(
                w,
                B[j],
                f"wave {me} overwrites LDS another wave read with no barrier in "
                "between" + (" (DMA)" if dma else ""),
            )
        ww = lds.w_wave[B]
        bad = ((ww >= 0) & (ww != me) & (lds.w_epoch[B] >= e)) | (
            (lds.pending[B] >= 0) & (lds.pending[B] != me)
        )
        if bad.any():
            j = int(np.argmax(bad))
            self._race(
                w,
                B[j],
                f"waves {ww[j]} and {me} write the same LDS with no barrier in "
                "between" + (" (DMA)" if dma else ""),
            )
        lds.w_wave[B] = me
        lds.w_epoch[B] = e
        lds.init[B] = True
        self.w_loc[B] = self._loc_id(w.loc)
        if dma:
            lds.pending[B] = me

    def complete_dma(self, w, B):
        lds = self.lds
        mine = lds.pending[B] == w.index
        lds.pending[B[mine]] = -1
        lds.w_epoch[B[mine]] = lds.epoch

    def _race(self, w, off, message):
        other = self.locs[self.w_loc[off]]
        detail = f"LDS {self._alloc_name(off)} byte {int(off)}"
        w.finding(
            "race", "error", f"{message}; {detail}" + (f"; last write at {other}" if other else "")
        )

    # -- scheduling

    def run(self, code):
        gens = {w.index: self._wave(w, code) for w in self.waves}
        waiting, done = set(), set()
        n = len(self.waves)
        while len(done) < n:
            for i in range(n):
                if i in done or i in waiting:
                    continue
                try:
                    ev = next(gens[i])
                except StopIteration:
                    done.add(i)
                    continue
                if ev == "barrier":
                    waiting.add(i)
                    self.waves[i].barriers += 1
            live = set(range(n)) - done
            if live and live <= waiting:
                self.lds.epoch += 1
                waiting.clear()
        counts = {w.barriers for w in self.waves if w.mask.any()}
        if len(counts) > 1 and not any(getattr(w, "aborted", False) for w in self.waves):
            self.sim.findings.add(
                "barrier",
                "review",
                f"waves of workgroup {self.block} executed different numbers "
                f"of barriers: {[w.barriers for w in self.waves]}",
            )

    def _wave(self, w, code):
        try:
            yield from code.iterate(w)
        except Abort:
            w.aborted = True
            return
        w.wait_vm(0)


# ------------------------------------------------------------------ simulator


@dataclass
class Result:
    findings: list
    memories: dict  # param name -> Memory
    incomplete: str = ""
    launches: list = field(default_factory=list)
    sync_points: dict = field(default_factory=dict)  # kernel -> [(id, kind, location)]

    @property
    def errors(self):
        return [f for f in self.findings if f.severity == "error"]

    @property
    def partial(self) -> bool:
        """Some launch simulated only part of its grid (atomic results then differ)."""
        return any(len(b) < int(np.prod(g)) for _, g, _, b in self.launches)

    def format(self) -> str:
        head = f"rocmsim: {len(self.launches)} launch(es) {self.launches}, "
        if self.incomplete:
            head += f"INCOMPLETE: {self.incomplete}; "
        if not self.findings:
            return head + "no findings"
        n_err = len(self.errors)
        lines = [head + f"{n_err} error(s), {len(self.findings) - n_err} to review"]
        lines += [f.format() for f in self.findings]
        return "\n".join(lines)


def _to_bytes(arg):
    """(bytes array, dtype, shape) of a numpy / torch / tvm tensor argument."""
    if hasattr(arg, "numpy") and not hasattr(arg, "detach"):
        a = arg.numpy()
    elif hasattr(arg, "detach"):  # torch
        t = arg.detach().cpu().contiguous()
        if str(t.dtype) in ("torch.bfloat16",):
            t = t.view(__import__("torch").int16)
        elif "float8" in str(t.dtype):
            t = t.view(__import__("torch").uint8)
        a = t.numpy()
    else:
        a = np.asarray(arg)
    a = np.ascontiguousarray(a)
    return a.reshape(-1).view(np.uint8).copy(), a.dtype, a.shape


class Simulator:
    def __init__(self, program, workgroups=None, max_workgroups=3, spin_limit=100_000, drop=()):
        self.program = program
        self.drop = drop
        self.sync_points: dict = {}  # kernel name -> [(id, kind, location)]
        self.findings = Findings()
        self.workgroups = workgroups
        self.max_workgroups = max_workgroups
        self.spin_limit = spin_limit
        self.launches = []
        self.nslots = 0

    def choose(self, name, grid):
        total = int(np.prod(grid))
        sel = self.workgroups
        if isinstance(sel, dict):
            sel = sel.get(name)
        if sel is None:
            if total <= self.max_workgroups:
                ids = range(total)
            else:
                ids = sorted({0, 1, total - 1})
            sel = [(i % grid[0], (i // grid[0]) % grid[1], i // (grid[0] * grid[1])) for i in ids]
        return [tuple(b) + (0,) * (3 - len(b)) for b in sel]

    def launch(self, name, args, launch):
        func = self.program.device_function(name)
        drop = self.drop.get(name, ()) if isinstance(self.drop, dict) else self.drop
        comp = Compiler(OpTable(), drop)
        params = list(func.params)
        slots = [comp.slot(p) for p in params]
        code = comp.stmt(func.body)
        self.sync_points[name] = comp.sync_points
        self.nslots = len(comp.slots)
        grid = [launch.get(f"blockIdx.{d}", 1) for d in "xyz"]
        block = [launch.get(f"threadIdx.{d}", 1) for d in "xyz"]
        blocks = self.choose(name, grid)
        self.launches.append((name, tuple(grid), tuple(block), blocks))
        for b in blocks:
            wg = Workgroup(self, b, block)
            for w in wg.waves:
                for s, v in zip(slots, args):
                    w.env[s] = v
            wg.run(code)


class Program:
    """A compiled kernel's TIR: the host entry before ABI lowering and the device functions."""

    def __init__(self, host_mod, device_mod):
        self.host_mod = host_mod
        self.device_mod = device_mod

    def device_function(self, name):
        for gv, f in self.device_mod.functions.items():
            if gv.name_hint == name or str(f.attrs.get("global_symbol", "")) == name:
                return f
        raise KeyError(f"device function {name} not found")

    def entry(self):
        found = []
        for gv, f in self.host_mod.functions.items():
            calls = []
            walk(
                f.body,
                lambda o: calls.append(o)
                if type(o).__name__ == "Call" and _op_name(o) == "tirx.call_ffi_kernel"
                else None,
            )
            if calls:
                found.append(f)
        if len(found) != 1:
            raise Incomplete(f"expected one host entry calling kernels, found {len(found)}")
        return found[0]

    def run(self, *args, workgroups=None, max_workgroups=3, spin_limit=100_000, drop=()) -> Result:
        """Simulate the host entry with ``args`` (numpy / torch / tvm tensors, scalars).

        ``workgroups``: block indices to run per launch (a list, or a dict by kernel name);
        default all when there are at most ``max_workgroups``, else the first two and the
        last. ``drop``: sync point ids (``Result.sync_points``) to leave out, for checking
        that each barrier / wait is needed."""
        sim = Simulator(self, workgroups, max_workgroups, spin_limit, drop)
        f = self.entry()
        params = list(f.params)
        if len(args) != len(params):
            raise TypeError(f"{len(params)} arguments expected, got {len(args)}")
        comp = Compiler(HostOps(sim))
        memories = {}
        host = Wave(sim, None, 0, 0)
        bindings = []
        for p, a in zip(params, args):
            ty = p.ty
            if type(ty).__name__ == "TensorType":
                raw, np_dt, shape = _to_bytes(a)
                mem = Memory(p.name, raw.size, "global", raw)
                mem.np_dtype, mem.shape = np_dt, shape
                memories[p.name] = mem
                dt, _ = D.parse(ty.dtype)
                bindings.append((comp.slot(p), MemTensor(p.name, mem, 0, dt, None)))
                for dim, size in zip(ty.shape, shape if len(ty.shape) == len(shape) else [None]):
                    if type(dim).__name__ == "Var" and size is not None:
                        bindings.append((comp.slot(dim), D.full(size, np.int32)))
            else:
                dt, _ = D.parse(ty)
                bindings.append((comp.slot(p), D.full(a, dt)))
        incomplete = ""
        try:
            code = comp.stmt(f.body)
            host.env = [None] * len(comp.slots)
            for s, v in bindings:
                host.env[s] = v
            for _ in code.iterate(host):
                pass
        except Incomplete as exc:
            incomplete = str(exc)
        return Result(list(sim.findings), memories, incomplete, sim.launches, sim.sync_points)


class HostOps(OpTable):
    """The host entry: tensor data pointers and kernel launches."""

    def __init__(self, sim):
        super().__init__()
        self.sim = sim
        self.ops["tirx.call_ffi_kernel"] = self._launch
        self.ops["tirx.tensor_data_ptr"] = self._data
        self.ops["tirx.tensor_data"] = self._data

    def _data(self, comp, call):
        t = comp.expr(call.args[0])

        def f(w):
            x = t(w)
            return Ptr(x.mem, np.full(LANES, x.base, np.int64))

        return f

    def _launch(self, comp, call):
        name = call.args[0].value
        params = [str(x) for x in call.attrs["launch_params"]] if call.attrs is not None else []
        args = [comp.expr(a) for a in list(call.args)[1:]]
        n_launch = len(params)
        sim = self.sim

        def f(w):
            vals = [a(w) for a in args]
            kargs, dims = vals[: len(vals) - n_launch], vals[len(vals) - n_launch :]
            launch = {p: int(d[0]) for p, d in zip(params, dims)}
            with np.errstate(all="ignore"):
                sim.launch(name, kargs, launch)

        return f


# ------------------------------------------------------------------ capture


@contextlib.contextmanager
def capture():
    """Collect a Program for every tvm_tirx compile in the block; the Executable returned by
    the compile gets it as ``executable.rocmsim_program`` too."""
    import tvm_tirx
    import tvm_tirx.tirx._compile as C
    from tvm_tirx.codegen import executable as E

    programs, state = [], {}
    tr = tvm_tirx.tirx.transform
    orig_pass, orig_codegen, orig_init = (
        tr.MakePackedAPI,
        C._codegen_host_and_device,
        E.Executable.__init__,
    )

    def make_packed_api():
        inner = orig_pass()

        @tvm_tirx.ir.transform.module_pass(opt_level=0, name="rocmsim.CaptureHost")
        def grab(mod, ctx):
            state["host"] = mod
            return inner(mod)

        return grab

    def codegen(host, dev, target_host):
        rt = orig_codegen(host, dev, target_host)
        devmods = list(dev.values())
        if "host" in state and devmods:
            prog = Program(state.pop("host"), devmods[0])
            programs.append(prog)
            state["last"] = (rt, prog)
        return rt

    def init(self, mod):
        orig_init(self, mod)
        last = state.get("last")
        if last is not None and last[0] is mod:
            self.rocmsim_program = last[1]

    tr.MakePackedAPI, C._codegen_host_and_device, E.Executable.__init__ = (
        make_packed_api,
        codegen,
        init,
    )
    try:
        yield programs
    finally:
        tr.MakePackedAPI, C._codegen_host_and_device, E.Executable.__init__ = (
            orig_pass,
            orig_codegen,
            orig_init,
        )
