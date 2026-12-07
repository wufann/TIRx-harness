"""Global memory, LDS with a race shadow, and the findings they report.

LDS race model (per workgroup). ``epoch`` counts completed barriers. Per byte the shadow
keeps the last writer (wave, epoch), a DMA still in flight (the issuing wave), whether it was
ever written, and per wave the epoch of its last read. With ``r`` a reader, ``w`` a writer:

- read by r: error if another wave's DMA into the byte has not completed, if another wave
  wrote it in the current epoch (no barrier in between), or if it was never written;
- write by w: error if another wave read it or wrote it in the current epoch, or another
  wave's DMA into it is in flight.

A DMA (``buffer_load ... lds`` / ``global_load_lds``) writes at issue but stays in flight until
the issuing wave's vmcnt shows it complete; its epoch is the epoch at completion. Waves of
a workgroup run one after another between barriers, so every conflict is checked in both
orders by these epoch rules rather than by the schedule.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dtypes import LANES


@dataclass
class Finding:
    check: str  # race / uninit / oob / spin / hang / assert / incomplete
    severity: str  # error / review
    message: str
    where: str = ""
    count: int = 1

    def format(self) -> str:
        n = f" (x{self.count})" if self.count > 1 else ""
        at = f"\n      at: {self.where}" if self.where else ""
        return f"  [{self.severity}] {self.check}: {self.message}{n}{at}"


class Findings:
    def __init__(self, limit: int = 200):
        self.items: dict = {}
        self.limit = limit

    def add(self, check, severity, message, where=""):
        key = (check, message, where)
        f = self.items.get(key)
        if f is not None:
            f.count += 1
        elif len(self.items) < self.limit:
            self.items[key] = Finding(check, severity, message, where)

    def __iter__(self):
        return iter(self.items.values())

    def __len__(self):
        return len(self.items)


class Memory:
    """A byte array: one global buffer (a kernel argument) or one workgroup's LDS."""

    def __init__(self, name: str, nbytes: int, kind: str, data: np.ndarray | None = None):
        self.name = name
        self.kind = kind  # "global" / "lds"
        self.data = np.zeros(nbytes, np.uint8) if data is None else data
        self.written = np.zeros(nbytes, np.bool_)  # bytes the simulated workgroups wrote
        self.atomic = np.zeros(nbytes, np.bool_)  # bytes updated by atomics

    @property
    def nbytes(self) -> int:
        return self.data.shape[0]


class Ptr:
    """Per-lane byte addresses into one Memory."""

    __slots__ = ("mem", "off")

    def __init__(self, mem: Memory, off: np.ndarray):
        self.mem = mem
        self.off = off.astype(np.int64, copy=False)


@dataclass
class LdsAllocation:
    name: str
    base: int
    nbytes: int


@dataclass
class Lds:
    """One workgroup's LDS: data, allocations and the race shadow."""

    nwaves: int
    capacity: int = 160 * 1024
    mem: Memory = None
    allocations: list = field(default_factory=list)
    top: int = 0
    epoch: int = 0

    def __post_init__(self):
        n = self.capacity
        self.mem = Memory("lds", n, "lds")
        self.w_wave = np.full(n, -1, np.int16)
        self.w_epoch = np.full(n, -1, np.int32)
        self.pending = np.full(n, -1, np.int16)  # wave whose DMA into the byte is in flight
        self.init = np.zeros(n, np.bool_)
        self.r_epoch = np.full((self.nwaves, n), -1, np.int32)

    def allocate(self, name: str, nbytes: int) -> int:
        base = (self.top + 15) // 16 * 16
        if base + nbytes > self.capacity:
            raise MemoryError(f"LDS allocation {name} ({nbytes} B) exceeds {self.capacity} B")
        self.allocations.append(LdsAllocation(name, base, nbytes))
        self.top = base + nbytes
        return base

    def allocation_of(self, offset: int) -> LdsAllocation | None:
        for a in self.allocations:
            if a.base <= offset < a.base + a.nbytes:
                return a
        return None


def byte_offsets(off: np.ndarray, size: int) -> np.ndarray:
    """(lanes, n) element start offsets -> (lanes, n * size) byte offsets."""
    if off.ndim == 1:
        off = off[:, None]
    return (off[:, :, None] + np.arange(size)[None, None, :]).reshape(LANES, -1)


def gather(mem: Memory, offs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Bytes at ``offs`` (lanes, n) for active lanes (zeros elsewhere); bounds checked by caller."""
    out = np.zeros(offs.shape, np.uint8)
    if mask.any():
        out[mask] = mem.data[offs[mask]]
    return out


def scatter(mem: Memory, offs: np.ndarray, data: np.ndarray, mask: np.ndarray) -> None:
    """Write active lanes in lane order (a later lane wins, as for the hardware's ordering)."""
    if mask.any():
        o = offs[mask].reshape(-1)
        mem.data[o] = data[mask].reshape(-1)
        mem.written[o] = True
