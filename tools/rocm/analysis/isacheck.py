"""Static checks of gfx950 (MI350X / MI355X) kernel assembly.

Three checks over the final instruction stream:

- ``hazard``: a result read (or overwritten) before the hardware can forward it, where the
  ISA requires independent instructions or ``s_nop`` in between. A port of the GFX950 rules of
  LLVM ``GCNHazardRecognizer``: MFMA results read / overwritten by MFMA, VALU, VMEM or DS
  (by pass count), VALU results read by an MFMA, EXEC written before an MFMA / DPP / readlane,
  DPP and permlane operands, trans and partial (dst_sel / op_sel) results, VALU-written SGPRs
  read by VALU / VMEM, M0 before an LDS DMA, the data of a wide store overwritten.
- ``waitcnt``: a register read or overwritten before the load writing it has completed
  (``s_waitcnt vmcnt / lgkmcnt``), counted as LLVM ``SIInsertWaitcnts`` does: vmcnt in
  order; lgkmcnt in order unless a scalar load is pending, then only lgkmcnt(0) helps.
- ``spin``: a loop whose exit condition depends on global memory read inside the loop -- a
  workgroup waiting for another one (the ROCm task rules forbid it). ``error`` when the loop
  also has an atomic or ``s_sleep``, else ``review``.

LLVM pads / waits for the instructions it generates, so ``hazard`` and ``waitcnt`` findings
point at inline asm. Not checked: LDS races and DMA-to-LDS ordering between waves (needs
addresses), barriers in divergent control flow.

Usage:
  python isacheck.py FILE [FILE ...] [--kernel REGEX] [--check NAME] [--json OUT]
    FILE: .s assembly, or .co / .hsaco / .o (disassembled with llvm-objdump)
  Python: check_asm(text), check_compiled(module), capture_compiles()
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isa_model as im
import isa_stats

# ---------------------------------------------------------------------------- report


@dataclass
class Finding:
    kernel: str
    check: str  # hazard / waitcnt / spin
    severity: str  # error / review
    message: str
    instr: str
    index: int  # instruction index within the kernel
    producer: str = ""
    inline_asm: bool = False  # the instruction or its producer is inline asm

    @property
    def kind(self) -> str:
        return self.message.split(":")[0]


@dataclass
class Report:
    findings: list = field(default_factory=list)
    kernels: int = 0

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    def extend(self, other: Report) -> None:
        self.findings += other.findings
        self.kernels += other.kernels

    def format(self, limit: int = 50) -> str:
        """Counts per kind of finding, then up to ``limit`` distinct sites (the same
        instruction pair in several compiled variants of a kernel is listed once)."""
        head = f"isacheck: {self.kernels} kernel(s), "
        if not self.findings:
            return head + "no findings"
        n_err = len(self.errors)
        out = [head + f"{n_err} error(s), {len(self.findings) - n_err} to review"]
        kinds = collections.Counter(
            (f.severity, f.check, f.kind, f.inline_asm) for f in self.findings
        )
        for (sev, check, kind, asm), n in kinds.most_common():
            out.append(f"  {n:5d} x [{sev}] {check}: {kind}" + (" (inline asm)" if asm else ""))
        sites = {}
        for f in self.findings:
            sites.setdefault((f.check, f.kind, f.instr, f.producer), f)
        for f in list(sites.values())[:limit]:
            asm = " (inline asm)" if f.inline_asm else ""
            out.append(f"  [{f.severity}] {f.check} {f.kernel} #{f.index}: {f.message}{asm}")
            out.append(f"      at:   {f.instr}")
            if f.producer:
                out.append(f"      from: {f.producer}")
        if len(sites) > limit:
            out.append(f"  ... {len(sites) - limit} more distinct sites")
        return "\n".join(out)


# ---------------------------------------------------------------------------- distances

_WINDOW = 20  # widest hazard window (16-pass XDL result read as SrcA / B on gfx950)


def _distances(kernel: im.Kernel, ins: im.Instr, limit: int = _WINDOW) -> dict:
    """Instruction index -> fewest wait states between it and ``ins`` over all paths (the
    wait states of the instructions strictly between them), for distances below ``limit``."""
    best: dict = {}
    b = kernel.block_of[ins.index]
    pos = next(k for k, x in enumerate(kernel.blocks[b].instrs) if x is ins)
    stack, entered = [(b, pos - 1, 0)], {}
    while stack:
        b, pos, acc = stack.pop()
        instrs = kernel.blocks[b].instrs
        while pos >= 0 and acc < limit:
            prev = instrs[pos]
            if best.get(prev.index, limit) > acc:
                best[prev.index] = acc
            acc += prev.wait_states
            pos -= 1
        if pos < 0 and acc < limit:
            for p in kernel.blocks[b].preds:
                if entered.get(p, limit) > acc:
                    entered[p] = acc
                    stack.append((p, len(kernel.blocks[p].instrs) - 1, acc))
    return best


# ---------------------------------------------------------------------------- hazards

_TRANS = re.compile(r"^v_(exp|log|rcp|rsq|sqrt|sin|cos)(_legacy|_iflag)?_f(16|32|64)")
_PERMLANE = re.compile(r"^v_permlane")
_RWLANE = re.compile(r"^v_(readlane|writelane)_b32")
_READLANE = re.compile(r"^v_(readlane|readfirstlane)_b32")
_VOP3P = re.compile(r"^v_(pk_|dot|fma_mix|mad_mix|mfma|smfmac)")
_MIX_TIED = re.compile(r"^v_(fma|mad)_mix(lo|hi)")
_FP8_CVT = re.compile(r"^v_cvt_(scalef32_)?(sr_)?(pk_)?(fp8|bf8)")
_FP4_SR_CVT = re.compile(r"^v_cvt_scalef32_sr_pk_fp4")
_DOT = re.compile(r"^v_dot")
_FMA64 = re.compile(r"^v_fmac?_f64")


def _vgprs(regs) -> set:
    return {r for r in regs if r[0] in ("v", "a")}


def _sgprs(regs) -> set:
    return {r for r in regs if r[0] in ("s", "vcc")}


def _regs(ins: im.Instr, i: int) -> set:
    return set(im.parse_registers(ins.operands[i])) if i < len(ins.operands) else set()


def _op_sel(ins: im.Instr) -> list:
    for x in ins.modifiers:
        if x.startswith("op_sel:["):
            return [int(v) for v in x[len("op_sel:[") : -1].split(",")]
    return []


def _partial_dst(p: im.Instr) -> bool:
    """getDstSelForwardingOperand: the result is merged into part of the destination."""
    m = p.mnem
    if not im.is_valu(m):
        return False
    if any(x.startswith("dst_sel:") and x != "dst_sel:DWORD" for x in p.modifiers):
        return True
    if _MIX_TIED.match(m) or _FP4_SR_CVT.match(m):
        return True
    sel = _op_sel(p)
    if _FP8_CVT.match(m):
        return any(sel[2:])
    return bool(sel) and not _VOP3P.match(m) and len(sel) == len(p.operands) and sel[-1] == 1


def _store_data(p: im.Instr):
    """(data registers, wait states) of a VMEM store / atomic wider than 64 bits."""
    m = p.mnem
    if not im.is_vmem(m) or not ("store" in m or im.is_atomic(m)):
        return None
    if m.startswith("buffer_"):
        data = _regs(p, 0)
        sgpr_soffset = bool(_sgprs(_regs(p, 3)))
        need = 1 if sgpr_soffset else 2
    else:
        data = _regs(p, 2 if im.atomic_returns(m, p.modifiers) and im.is_atomic(m) else 1)
        need = 2
    return (data, need) if len(_vgprs(data)) > 2 else None


def _xdl_n(passes: int) -> int:
    """GFX940_XDL_N_Pass* on gfx950: an XDL result read as SrcA / B or by VALU / memory."""
    return passes + 3 + (passes != 2)


def _overlapped_src_c(ci: im.MfmaInfo, pi: im.MfmaInfo) -> int:
    """getMFMAOverlappedSrcCWaitStates."""
    if ci.xdl and not pi.xdl:
        return 0
    if pi.dgemm:
        return 17 if pi.passes == 16 else 4
    if not pi.xdl:
        return pi.passes
    return pi.passes + 2 if ci.xdl else pi.passes + 1 + (pi.passes != 2)


def _same_mfma(c: im.Instr, p: im.Instr) -> bool:
    oc, op = im.mfma_operands(c), im.mfma_operands(p)
    return c.mnem == p.mnem and len(oc["a"]) == len(op["a"]) and len(oc["b"]) == len(op["b"])


def _mfma_read_need(c: im.Instr, p: im.Instr, regs: set, is_src_c: bool) -> int:
    """getMFMAReadWaitStates: MFMA ``c`` reads ``regs`` written by MFMA ``p``."""
    ci, pi = im.mfma_info(c), im.mfma_info(p)
    if is_src_c:
        if regs != im.mfma_operands(p)["dst"]:
            return _overlapped_src_c(ci, pi)
        need = 0
        if ci.dgemm and pi.dgemm and ci.passes == pi.passes == 4:
            need = 4
        elif pi.passes == 2:
            need = 2
        if not _same_mfma(c, p):  # accumulator forwarding only along one MFMA opcode
            need = max(need, _overlapped_src_c(ci, pi))
        return need
    if pi.dgemm:
        return 19 if pi.passes == 16 else 6
    return _xdl_n(pi.passes) if pi.xdl else pi.passes + 2


def _hazard_rules(c: im.Instr, p: im.Instr):
    """(wait states needed, description) of each rule that producer ``p`` triggers for ``c``."""
    cm, pm = c.mnem, p.mnem
    c_mfma, p_mfma = im.is_mfma(cm), im.is_mfma(pm)
    c_valu, p_valu = im.is_valu(cm), im.is_valu(pm)  # without MFMA ("legacy VALU")
    c_mem = im.is_vmem(cm) or im.is_ds(cm)
    p_exec = p_valu and bool(p.defs & im.EXEC)

    if c_mfma:  # checkMAIHazards90A
        if p_exec:
            yield 4, "EXEC written by a VALU before an MFMA"
        if p_valu and not _DOT.match(pm) and p.defs & c.explicit:
            yield 2, "VALU result read by an MFMA"
        if p_mfma:
            pdst = im.mfma_operands(p)["dst"]
            for i in range(1, len(c.operands)):
                regs = _regs(c, i)
                if regs & pdst:
                    name = {1: "SrcA", 2: "SrcB", 3: "SrcC"}.get(i, "a scale operand")
                    yield _mfma_read_need(c, p, regs, i == 3), f"MFMA result read as {name}"

    if c_valu or c_mfma:  # checkVALUHazards (MFMA is a VALU there)
        if _TRANS.match(pm) and not _TRANS.match(cm) and p.defs & c.explicit:
            yield 1, "trans result read by a non-trans VALU"
        if _partial_dst(p) and _vgprs(p.defs) & (c.uses | c.defs):
            yield 1, "partially written result (dst_sel / op_sel) used by the next VALU"
        if (p_valu or p_mfma) and p.defs & _sgprs(c.uses):
            yield 2, "VALU-written SGPR / VCC read by a VALU"
        if _READLANE.match(cm) and p_valu and p.defs & _regs(c, 1):
            yield 1, "VALU result read by readlane"
        if (_READLANE.match(cm) or _RWLANE.match(cm)) and p_exec:
            yield 4, "EXEC written by a VALU before a readlane / writelane"
        store = _store_data(p)
        if store and _vgprs(c.defs) & store[0]:
            yield store[1], "store data overwritten by a VALU while the store reads it"

    if _RWLANE.match(cm) and p_valu and p.defs & _sgprs(_regs(c, 2)):
        yield 4, "lane select SGPR written by a VALU"  # checkRWLaneHazards

    if c_valu and im.is_dpp(cm, c.modifiers):  # checkDPPHazards
        if p.defs & {r for r in c.uses if r[0] == "v"}:
            yield 2, "VGPR written before a DPP read"
        if p_exec:
            yield 5, "EXEC written by a VALU before a DPP instruction"

    if _PERMLANE.match(cm):  # checkPermlaneHazards (gfx950)
        if p_valu and p.defs & {r for r in c.explicit if r[0] == "v"}:
            yield 2, "VALU result read by a permlane"
        if pm.startswith("v_cmpx"):
            yield 4, "v_cmpx writes EXEC before a permlane"

    if im.is_vmem(cm) and (p_valu or p_mfma) and p.defs & {r for r in c.uses if r[0] not in "va"}:
        yield 5, "VALU-written SGPR / EXEC read by a VMEM instruction"  # checkVMEMHazards

    if im.is_lds_dma(cm, c.modifiers) and pm.startswith("s_") and ("m0", 0) in p.defs:
        yield 1, "M0 written by a SALU before an LDS DMA"  # checkReadM0Hazards

    if c_valu or c_mem:  # checkMAIVALUHazards
        if _DOT.match(pm):
            hit = p.defs & c.explicit
            if hit and (pm != cm or hit - _regs(c, 3)):
                yield 3, "dot result read by a VALU"
            if pm != cm and p.defs & c.defs:
                yield 3, "dot result overwritten by a VALU"
        if p_mfma:
            pi = im.mfma_info(p)
            pdst = im.mfma_operands(p)["dst"]
            if c.explicit & pdst:
                if pi.dgemm:
                    need = (9 if c_mem else 6) if pi.passes == 4 else (18 if c_mem else 19)
                else:
                    need = _xdl_n(pi.passes) if pi.xdl else pi.passes + 2
                yield need, "MFMA result read before it is written back"
            if c.defs & pdst:
                if pi.dgemm:
                    need = 6 if pi.passes == 4 else 11
                else:
                    need = _xdl_n(pi.passes) if pi.xdl else pi.passes + 2
                yield need, "MFMA result overwritten before it is written back"
            if pi.xdl and not pi.dgemm and c.defs & im.mfma_operands(p)["c"]:
                need = {2: 1, 4: 3, 8: 7}.get(pi.passes, 15)
                yield need, "SrcC overwritten while the MFMA reads it"
        if _FMA64.match(cm) and p_mfma and im.mfma_info(p).dgemm:
            yield 2, "f64 FMA right after a DGEMM"


def check_hazards(kernel: im.Kernel) -> list:
    out = []
    for c in kernel.instrs:
        if not c.mnem.startswith(("v_", "global_", "buffer_", "flat_", "scratch_", "ds_")):
            continue
        worst = None
        for idx, d in _distances(kernel, c).items():
            p = kernel.instrs[idx]
            for need, what in _hazard_rules(c, p):
                if need > d and (worst is None or need - d > worst[0] - worst[1]):
                    worst = (need, d, what, p)
        if worst:
            need, d, what, p = worst
            out.append(
                Finding(
                    kernel.name,
                    "hazard",
                    "error",
                    f"{what}: needs {need} wait states, has {d}",
                    c.text,
                    c.index,
                    p.text,
                    c.inline_asm or p.inline_asm,
                )
            )
    return out


# ---------------------------------------------------------------------------- waitcnt

_CAP = {"vm": 63, "lgkm": 15}


def _counter_events(ins: im.Instr) -> list:
    """(counter, destination registers, is a scalar load) issued by ``ins``."""
    m, mods = ins.mnem, ins.modifiers
    if im.is_vmem(m):
        no_dest = (
            im.is_lds_dma(m, mods)
            or "store" in m
            or (im.is_atomic(m) and not im.atomic_returns(m, mods))
        )
        return [("vm", set() if no_dest else _regs(ins, 0), False)]
    if im.is_ds(m):
        return [("lgkm", set(ins.defs), False)]
    if im.is_smem(m):
        return [("lgkm", set() if "store" in m else _regs(ins, 0), True)]
    if m.startswith("s_sendmsg"):
        return [("lgkm", set(), False)]
    return []


def _wait_counts(ins: im.Instr) -> dict:
    """counter -> count a s_waitcnt waits for."""
    found = dict(re.findall(r"\b(vm|lgkm)cnt\((\d+)\)", ins.text))
    if found:
        return {c: int(n) for c, n in found.items()}
    try:
        imm = int(ins.operands[0], 0)
    except (IndexError, ValueError):
        return {}
    vm = (imm & 0xF) | (((imm >> 14) & 0x3) << 4)
    lgkm = (imm >> 8) & 0xF
    return {c: n for c, n in (("vm", vm), ("lgkm", lgkm)) if n < _CAP[c]}


@dataclass
class _Pending:
    """Per counter: events outstanding, and per register the number of events issued after
    the one writing it (the score brackets of LLVM SIInsertWaitcnts)."""

    out: dict = field(default_factory=lambda: {"vm": 0, "lgkm": 0})
    after: dict = field(default_factory=lambda: {"vm": {}, "lgkm": {}})
    who: dict = field(default_factory=dict)  # (counter, register) -> producer
    smem: bool = False  # a scalar load is pending: lgkmcnt completes out of order

    def copy(self) -> _Pending:
        return _Pending(
            dict(self.out), {c: dict(r) for c, r in self.after.items()}, dict(self.who), self.smem
        )

    def pending(self, c: str, reg) -> bool:
        a = self.after[c].get(reg)
        return a is not None and a < self.out[c]

    def issue(self, c: str, dest: set, smem: bool, ins: im.Instr) -> None:
        regs = self.after[c]
        for r in list(regs):
            regs[r] += 1
            if regs[r] >= _CAP[c]:
                del regs[r]
        self.out[c] = min(self.out[c] + 1, _CAP[c])
        for r in dest:
            regs[r] = 0
            self.who[(c, r)] = ins
        self.smem |= smem

    def wait(self, c: str, n: int) -> None:
        if c == "lgkm" and self.smem and n > 0:
            return  # out of order: only lgkmcnt(0) shows that a given event completed
        self.out[c] = min(self.out[c], n)
        regs = self.after[c]
        for r in [r for r, a in regs.items() if a >= n]:
            del regs[r]
        if c == "lgkm":
            self.smem = False

    def merge(self, other: _Pending) -> bool:
        changed = False
        for c in ("vm", "lgkm"):
            if other.out[c] > self.out[c]:
                self.out[c], changed = other.out[c], True
            for r, a in other.after[c].items():
                if a < self.after[c].get(r, _CAP[c]):
                    self.after[c][r], changed = a, True
                    self.who[(c, r)] = other.who.get((c, r))
        if other.smem and not self.smem:
            self.smem, changed = True, True
        return changed


def check_waitcnt(kernel: im.Kernel) -> list:
    out, reported = [], set()
    n = len(kernel.blocks)
    if not n:
        return out
    state_in = [None] * n
    state_in[0] = _Pending()
    work = [0]
    while work:
        b = work.pop()
        st = state_in[b].copy()
        for ins in kernel.blocks[b].instrs:
            if ins.mnem == "s_waitcnt":
                for c, cnt in _wait_counts(ins).items():
                    st.wait(c, cnt)
                continue
            events = _counter_events(ins)
            own = {c for c, _, _ in events}
            for c in ("vm", "lgkm"):
                for r in sorted((ins.uses | ins.defs) - im.EXEC):
                    if not st.pending(c, r):
                        continue
                    write_only = r in ins.defs and r not in ins.uses
                    if write_only and c in own and not (c == "lgkm" and st.smem):
                        continue  # in-order counter: this write lands after the pending one
                    if (ins.index, c) in reported:
                        continue
                    reported.add((ins.index, c))
                    prod = st.who.get((c, r))
                    out.append(
                        Finding(
                            kernel.name,
                            "waitcnt",
                            "error",
                            f"register {'overwritten' if write_only else 'read'} before the "
                            f"load writing it completes: {r[0]}{r[1]}, needs s_waitcnt {c}cnt"
                            f"({0 if c == 'lgkm' and st.smem else st.after[c][r]})",
                            ins.text,
                            ins.index,
                            prod.text if prod else "",
                            ins.inline_asm or bool(prod and prod.inline_asm),
                        )
                    )
            for c, dest, smem in events:
                st.issue(c, dest, smem, ins)
        for s in kernel.blocks[b].succs:
            if state_in[s] is None:
                state_in[s] = st.copy()
                work.append(s)
            elif state_in[s].merge(st):
                work.append(s)
    return out


# ---------------------------------------------------------------------------- spin


def _global_read(ins: im.Instr) -> bool:
    m = ins.mnem
    if im.is_vmem(m) and im.is_atomic(m):
        return im.atomic_returns(m, ins.modifiers)
    if im.is_vmem(m):
        return "load" in m and not im.is_lds_dma(m, ins.modifiers)
    # scalar loads go through the non-coherent scalar cache unless glc: kernel arguments and
    # read-only data that LLVM reloads inside loops
    return im.is_smem(m) and "load" in m and "glc" in ins.modifiers


def _coherent(ins: im.Instr) -> bool:
    """A load asking to see other agents' writes (scope bits) or an atomic."""
    return im.is_atomic(ins.mnem) or bool({"sc0", "sc1", "glc"} & set(ins.modifiers))


def _exit_slice_sources(kernel: im.Kernel, head: int, body: set) -> list:
    """Global reads in the loop whose values reach a branch that leaves or repeats the loop:
    a backward slice over the loop body (around the back edge), following the definitions
    that reach each needed register."""
    seeds = {}
    for b in body:
        last = kernel.blocks[b].instrs[-1]
        succs = kernel.blocks[b].succs
        if last.mnem.startswith("s_cbranch") and (
            head in succs or any(s not in body for s in succs)
        ):
            seeds[b] = set(last.uses)
    needed_in = {b: set() for b in body}
    sources, work = [], list(body)
    while work:
        b = work.pop()
        needed = set(seeds.get(b, ()))
        for s in kernel.blocks[b].succs:
            if s in body:
                needed |= needed_in[s]
        for ins in reversed(kernel.blocks[b].instrs):
            if not ins.defs & needed:
                continue
            if _global_read(ins) and ins not in sources:
                sources.append(ins)
            # only an instruction writing EXEC makes EXEC part of the value it computes
            uses = ins.uses if ins.defs & im.EXEC else ins.uses - im.EXEC
            needed = (needed - ins.defs) | uses
        if needed != needed_in[b]:
            needed_in[b] = needed
            work.extend(p for p in kernel.blocks[b].preds if p in body)
    return sources


def check_spin(kernel: im.Kernel) -> list:
    out, heads = [], set()
    for head, body in im.loops(kernel):
        if head in heads:
            continue
        instrs = [i for b in sorted(body) for i in kernel.blocks[b].instrs]
        sources = _exit_slice_sources(kernel, head, body)
        if not sources:
            continue
        heads.add(head)
        blocking = any(i.mnem == "s_sleep" or im.is_atomic(i.mnem) for i in instrs) or any(
            _coherent(i) for i in sources
        )
        first = kernel.blocks[head].instrs[0]
        out.append(
            Finding(
                kernel.name,
                "spin",
                "error" if blocking else "review",
                "loop exit depends on global memory read in the loop"
                + (" (coherent load / atomic / s_sleep)" if blocking else "")
                + ": waiting on another workgroup is not allowed",
                first.text,
                first.index,
                sources[0].text,
            )
        )
    return out


# ---------------------------------------------------------------------------- entry points

CHECKS = {"hazard": check_hazards, "waitcnt": check_waitcnt, "spin": check_spin}

# llvm-objdump prints AMDGPU addresses in a trailing comment: "\tINSTR  // 0000001A38: BF87..."
_OBJDUMP_LINE = re.compile(r"^\s+([a-z_]\S*(?:\s[^/]*?)?)\s*//\s*([0-9A-Fa-f]+):")


def _with_addresses(text: str) -> str:
    """Rewrite objdump instruction lines as "addr: INSTR" (what split_kernels reads), so that
    numeric branch offsets resolve."""
    out = []
    for line in text.splitlines():
        m = _OBJDUMP_LINE.match(line)
        out.append(f"{int(m.group(2), 16):x}: {m.group(1)}" if m else line)
    return "\n".join(out)


def check_asm(text: str, kernel: str | None = None, checks=tuple(CHECKS), funcs=None) -> Report:
    """Check every kernel in assembly / llvm-objdump text (``funcs``: kernel symbol names
    of an objdump listing, see ``isa_stats.func_symbols``)."""
    report = Report()
    if funcs is None:  # LLVM assembly: functions are typed; other labels are metadata keys
        funcs = set(re.findall(r"^\s*\.type\s+([\w.$]+),\s*@function", text, re.M)) or None
    text = re.sub(r"(?ms)^\s*\.amdgpu_metadata\b.*?^\s*\.end_amdgpu_metadata\b", "", text)
    text = im.mark_inline_asm(_with_addresses(text))
    for name, lines in isa_stats.split_kernels(text, funcs).items():
        if kernel and not re.search(kernel, name):
            continue
        k = im.build_kernel(name, lines)
        report.kernels += 1
        for c in checks:
            report.findings += CHECKS[c](k)
    return report


def module_asm(compiled) -> str:
    """AMDGPU assembly of the device modules imported by a compiled tvm_tirx module (the
    result of ``tvm_tirx.compile``, or its ``.mod``)."""
    root = getattr(compiled, "mod", compiled)
    texts, stack = [], list(getattr(root, "imports", []))
    while stack:
        m = stack.pop()
        stack.extend(getattr(m, "imports", []))
        with contextlib.suppress(Exception):
            text = m.inspect_source("asm")
            if ".amdhsa" in text or "amdgcn" in text:
                texts.append(text)
    return "\n".join(texts)


def check_compiled(compiled, **kwargs) -> Report:
    return check_asm(module_asm(compiled), **kwargs)


@contextlib.contextmanager
def capture_compiles():
    """Collect the modules compiled by ``tvm_tirx.compile`` / ``tvm_tirx.tirx.compile`` in the
    block (the yielded list fills as they are compiled)."""
    import tvm_tirx  # pylint: disable=import-outside-toplevel

    captured, patched = [], []
    owners = [tvm_tirx]
    with contextlib.suppress(Exception):
        owners.append(tvm_tirx.tirx)
    for owner in owners:
        fn = getattr(owner, "compile", None)
        if fn is None:
            continue

        def wrapper(*args, _fn=fn, **kw):
            result = _fn(*args, **kw)
            if all(result is not r for r in captured):
                captured.append(result)
            return result

        owner.compile = wrapper
        patched.append((owner, fn))
    try:
        yield captured
    finally:
        for owner, fn in patched:
            owner.compile = fn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--kernel", help="regex selecting kernels")
    ap.add_argument("--check", action="append", choices=sorted(CHECKS), help="default: all")
    ap.add_argument("--json", help="write the findings as JSON")
    args = ap.parse_args(argv)
    report = Report()
    for path in args.files:
        text = isa_stats.disasm(path)
        funcs = isa_stats.func_symbols(path)
        report.extend(check_asm(text, args.kernel, tuple(args.check or CHECKS), funcs))
    print(report.format(limit=10**6))
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(f) for f in report.findings], indent=1))
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
