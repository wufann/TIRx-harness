"""A small model of gfx950 (CDNA4) assembly for static checks: instructions with their
register definitions and uses, basic blocks and the control-flow graph, MFMA classes.

Input is the text LLVM prints (``inspect_source("asm")`` of a compiled module, a ``.s``
file) or llvm-objdump output, split into kernels by ``isa_stats.split_kernels``.

Definitions and uses are derived per instruction class from the operand order the assembler
prints (destination first). They cover what TVMScript / TIRx-lite kernels emit; operands of
an instruction outside these classes all count as uses, so an unknown instruction never
hides a definition from a check that looks for producers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------- registers

# A register is (file, index): "v" arch VGPR, "a" AGPR, "s" SGPR, or a special register
# ("vcc", "exec": index 0 / 1 for the 32-bit halves; "m0", "scc").
_RANGE = re.compile(r"^([vas])\[(\d+):(\d+)\]$")
_SINGLE = re.compile(r"^([vas])(\d+)$")
_SPECIAL = {
    "vcc": (("vcc", 0), ("vcc", 1)),
    "vcc_lo": (("vcc", 0),),
    "vcc_hi": (("vcc", 1),),
    "exec": (("exec", 0), ("exec", 1)),
    "exec_lo": (("exec", 0),),
    "exec_hi": (("exec", 1),),
    "m0": (("m0", 0),),
    "scc": (("scc", 0),),
}
EXEC = set(_SPECIAL["exec"])
VCC = set(_SPECIAL["vcc"])
SCC = {("scc", 0)}


def parse_registers(token: str) -> tuple:
    """Registers named by one operand token (empty for immediates, labels, modifiers)."""
    t = token.strip().lstrip("-").strip("|")
    for wrap in ("abs(", "neg(", "sext("):
        if t.startswith(wrap) and t.endswith(")"):
            t = t[len(wrap) : -1]
    m = _RANGE.match(t)
    if m:
        f, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
        return tuple((f, i) for i in range(lo, hi + 1))
    m = _SINGLE.match(t)
    if m:
        return ((m.group(1), int(m.group(2))),)
    return _SPECIAL.get(t, ())


def split_operands(text: str) -> tuple[str, list[str], list[str]]:
    """(mnemonic, operands, modifiers). Operands are comma separated; modifiers (offset:16,
    sc0, lds, op_sel:[..], row_ror:8, cbsz:4) follow the last operand after a space."""
    parts = text.split(None, 1)
    mnem, rest = parts[0], (parts[1] if len(parts) > 1 else "")
    tokens = [t.strip() for t in re.split(r",(?![^\[]*\])", rest) if t.strip()]
    operands, modifiers = [], []
    for i, tok in enumerate(tokens):
        words = tok.split()
        if i == len(tokens) - 1 and len(words) > 1:
            operands.append(words[0])
            modifiers.extend(words[1:])
        else:
            operands.append(tok)
    return mnem, operands, modifiers


# ---------------------------------------------------------------------------- classes


def is_mfma(m: str) -> bool:
    return m.startswith(("v_mfma", "v_smfmac"))


def is_valu(m: str) -> bool:
    return m.startswith("v_") and not is_mfma(m)


def is_vmem(m: str) -> bool:
    return m.startswith(("global_", "buffer_", "flat_", "scratch_"))


def is_ds(m: str) -> bool:
    return m.startswith("ds_")


def is_smem(m: str) -> bool:
    return bool(re.match(r"s_(load|buffer_load|store|buffer_store|dcache|memtime|memrealtime)", m))


def is_lds_dma(m: str, modifiers) -> bool:
    """A VMEM load whose destination is LDS (no register result)."""
    return m.startswith("global_load_lds") or (is_vmem(m) and "lds" in modifiers)


def is_atomic(m: str) -> bool:
    return "atomic" in m and (is_vmem(m) or is_ds(m))


def atomic_returns(m: str, modifiers) -> bool:
    """gfx940+: the sc0 bit of a VMEM atomic requests the pre-op value (the former glc)."""
    if is_ds(m):
        return "_rtn" in m
    return "sc0" in modifiers or "glc" in modifiers


_DPP = re.compile(
    r"^(quad_perm:|row_shl:|row_shr:|row_ror:|row_mirror|row_half_mirror|row_bcast|wave_shl|"
    r"wave_rol|wave_shr|wave_ror)"
)


def is_dpp(m: str, modifiers) -> bool:
    return m.endswith("_dpp") or any(_DPP.match(x) for x in modifiers)


_NO_DEF = re.compile(
    r"^s_(waitcnt|barrier|nop|sleep|setprio|branch|cbranch|endpgm|sched|dcache|trap|sendmsg|"
    r"setreg|cmp|bitcmp|ttrace|icache|wakeup|set_gpr_idx|code_end)"
)
_SCC_DEF = re.compile(
    r"^s_(add_|sub_|and_|or_|xor_|andn2|orn2|nand|nor|xnor|lshl|lshr|ashr|bfe|not_|abs_|min_|"
    r"max_|absdiff|addc|subb|cmp|bitcmp)"
)
_SCC_USE = re.compile(r"^s_(cselect|addc|subb|cmov|cbranch_scc)")
_DS_DEF = re.compile(r"^ds_(read|load|bpermute|permute|swizzle|consume|append)")
_RMW_DST = re.compile(r"^v_(fmac|mac_|dot2c|writelane)")
_SECOND_DEF = re.compile(r"^v_(\w+_co_|mad_u64|mad_i64|div_scale)")
_SWAP = re.compile(r"^v_(swap_b32|permlane(16|32)_swap)")


@dataclass
class Instr:
    """One instruction: mnemonic, raw text, operands, register definitions and uses."""

    index: int
    mnem: str
    text: str
    operands: list
    modifiers: list
    addr: int | None = None
    defs: set = field(default_factory=set)
    uses: set = field(default_factory=set)
    explicit: set = field(default_factory=set)  # the uses named by operands
    target: str | int | None = None  # branch target: a label, or an address (objdump input)
    inline_asm: bool = False  # between LLVM's ;;#ASMSTART / ;;#ASMEND markers

    @property
    def wait_states(self) -> int:
        """Wait states this instruction gives a later one (s_nop N -> N + 1, else 1)."""
        if self.mnem == "s_nop":
            try:
                return int(self.operands[0], 0) + 1
            except (IndexError, ValueError):
                return 1
        return 1

    def is_branch(self) -> bool:
        return self.mnem == "s_branch" or self.mnem.startswith("s_cbranch")

    def ends_block(self) -> bool:
        return self.is_branch() or self.mnem.startswith(("s_endpgm", "s_setpc"))


def _classify(ins: Instr) -> None:
    m, mods = ins.mnem, ins.modifiers
    regs = [parse_registers(o) for o in ins.operands]
    if (
        _NO_DEF.match(m)
        or ((is_vmem(m) or is_ds(m)) and ("store" in m or "write" in m))
        or is_lds_dma(m, mods)
        or (is_atomic(m) and not atomic_returns(m, mods))
        or (is_ds(m) and not is_atomic(m) and not _DS_DEF.match(m))
    ):
        first_def = False
    else:
        first_def = bool(regs)
    defs, uses = set(), set()
    if first_def:
        defs.update(regs[0])
        rest = regs[1:]
        # second result (carry-out, 64-bit product high half): v_add_co_u32 v1, vcc, ...
        if _SECOND_DEF.match(m) and rest and rest[0] and rest[0][0][0] in ("s", "vcc"):
            defs.update(rest[0])
            rest = rest[1:]
        for r in rest:
            uses.update(r)
        if _RMW_DST.match(m):
            uses.update(regs[0])
        if _SWAP.match(m):  # both operands are read and written
            defs.update(*rest)
            uses.update(regs[0])
    else:
        for r in regs:
            uses.update(r)
    explicit = set(uses)
    if _SCC_DEF.match(m):
        defs |= SCC
    if _SCC_USE.match(m):
        uses |= SCC
    if "saveexec" in m or m.startswith("v_cmpx"):
        defs |= EXEC
        uses |= EXEC
    if m.startswith("s_cbranch_vcc"):
        uses |= VCC
    if m.startswith("s_cbranch_exec"):
        uses |= EXEC
    if is_valu(m) or is_mfma(m) or is_vmem(m) or is_ds(m):
        uses |= EXEC
    if is_lds_dma(m, mods):
        uses.add(("m0", 0))
    ins.defs, ins.uses, ins.explicit = defs, uses, explicit
    if ins.is_branch() and ins.operands:
        t = ins.operands[0]
        numeric = re.fullmatch(r"-?(0x)?[0-9a-fA-F]+", t)
        ins.target = int(t, 0) if numeric and ins.addr is not None else t


def parse_instr(index: int, text: str, addr: int | None = None) -> Instr:
    mnem, operands, modifiers = split_operands(text)
    ins = Instr(index, mnem, text, operands, modifiers, addr=addr)
    _classify(ins)
    if isinstance(ins.target, int):  # objdump: simm16 dwords relative to the next instruction
        rel = ins.target - (1 << 16) if ins.target >= 1 << 15 else ins.target
        ins.target = addr + 4 + 4 * rel
    return ins


# ---------------------------------------------------------------------------- MFMA

_MFMA_NAME = re.compile(r"^v_(mfma|smfmac)(?:_scale)?_([a-z0-9]+)_(\d+)x(\d+)x(\d+)_?(\w*)$")


@dataclass(frozen=True)
class MfmaInfo:
    """Passes and pipeline class (LLVM SIDPGFX950FullSpeedModel, SIInstrInfo::isXDL)."""

    passes: int
    xdl: bool  # false for SGEMM (f32 inputs) and DGEMM (f64)
    dgemm: bool


def mfma_info(ins: Instr) -> MfmaInfo:
    """Pass count of an MFMA on gfx950: 4x4 2; 16x16 4 (the K=1 / 4 forms 8); 32x32 8 (the
    K=1 / 2 / 4 forms 16); f64 16x16 16, 4x4 4; scaled f8f6f4 twice as many with an fp8 / bf8
    operand (cbsz / blgp 0 or 1)."""
    m = _MFMA_NAME.match(ins.mnem)
    if not m:
        raise ValueError(f"not an MFMA: {ins.text}")
    kind, d, M, _N, K, types = m.groups()
    M, K = int(M), int(K)
    if d == "f64":
        return MfmaInfo(4 if M == 4 else 16, xdl=False, dgemm=True)
    if kind == "smfmac":
        return MfmaInfo(4 if M == 16 else 8, xdl=True, dgemm=False)
    if "f8f6f4" in types:
        fmt = {"cbsz": 0, "blgp": 0}
        for mod in ins.modifiers:
            k, _, v = mod.partition(":")
            if k in fmt:
                fmt[k] = int(v, 0)
        scale = 2 if min(fmt.values()) <= 1 else 1
        return MfmaInfo((4 if M == 16 else 8) * scale, xdl=True, dgemm=False)
    xf32 = types.startswith("xf32")
    if M == 4:
        passes = 2
    elif M == 16:
        passes = 8 if K in (1, 4) and not xf32 else 4
    else:
        passes = 16 if K in (1, 2, 4) and not xf32 else 8
    return MfmaInfo(passes, xdl=types != "f32", dgemm=False)


def mfma_operands(ins: Instr) -> dict:
    """dst / a / b / c register sets of an MFMA (v_mfma_scale adds two scale operands)."""
    regs = [set(parse_registers(o)) for o in ins.operands]
    return {n: (regs[i] if i < len(regs) else set()) for i, n in enumerate(("dst", "a", "b", "c"))}


# ---------------------------------------------------------------------------- CFG


@dataclass
class Block:
    label: str | None
    instrs: list
    succs: list = field(default_factory=list)
    preds: list = field(default_factory=list)


@dataclass
class Kernel:
    name: str
    instrs: list
    blocks: list

    def __post_init__(self):
        self.block_of = {i.index: b for b, blk in enumerate(self.blocks) for i in blk.instrs}


# Stand-ins for LLVM's inline-asm comments, which split_kernels would drop (see mark_inline_asm).
ASM_START, ASM_END = "__asm_start", "__asm_end"


def mark_inline_asm(text: str) -> str:
    """Keep LLVM's ``;;#ASMSTART`` / ``;;#ASMEND`` comments as marker lines for build_kernel."""
    text = re.sub(r"(?m)^\s*;;#ASMSTART\s*$", "\t" + ASM_START, text)
    return re.sub(r"(?m)^\s*;;#ASMEND\s*$", "\t" + ASM_END, text)


def build_kernel(name: str, lines) -> Kernel:
    """A kernel from ``isa_stats.split_kernels`` entries: (addr, mnemonic, text), labels as
    (addr, "<label>", name), inline asm between ASM_START / ASM_END marker entries."""
    instrs, items, in_asm = [], [], False
    for addr, mnem, text in lines:
        if mnem == "<label>":
            items.append(("label", text))
        elif mnem in (ASM_START, ASM_END):
            in_asm = mnem == ASM_START
        else:
            ins = parse_instr(len(instrs), text, addr)
            ins.inline_asm = in_asm
            instrs.append(ins)
            items.append(("ins", ins))
    targets = {i.target for i in instrs if isinstance(i.target, int)}
    blocks, cur = [], None

    def start(label=None):
        nonlocal cur
        cur = Block(label, [])
        blocks.append(cur)

    for kind, x in items:
        if kind == "label":
            start(x)
            continue
        if cur is None or (cur.instrs and cur.instrs[-1].ends_block()) or x.addr in targets:
            start(f"@{x.addr:#x}" if x.addr in targets else None)
        cur.instrs.append(x)
    blocks = [b for b in blocks if b.instrs]
    by_label = {b.label: i for i, b in enumerate(blocks) if b.label}
    by_addr = {b.instrs[0].addr: i for i, b in enumerate(blocks) if b.instrs[0].addr is not None}
    for i, b in enumerate(blocks):
        last = b.instrs[-1]
        if last.mnem.startswith(("s_endpgm", "s_setpc")):
            continue
        if last.target is not None:
            t = (
                by_addr.get(last.target)
                if isinstance(last.target, int)
                else by_label.get(last.target)
            )
            if t is not None:
                b.succs.append(t)
        if last.mnem != "s_branch" and i + 1 < len(blocks):
            b.succs.append(i + 1)
    for i, b in enumerate(blocks):
        for s in b.succs:
            blocks[s].preds.append(i)
    return Kernel(name, instrs, blocks)


def loops(kernel: Kernel) -> list:
    """Natural loops (header block, body block set), one per back edge."""
    n = len(kernel.blocks)
    dom = [set(range(n)) for _ in range(n)]
    if n:
        dom[0] = {0}
    changed = True
    while changed:
        changed = False
        for i in range(1, n):
            preds = kernel.blocks[i].preds
            new = (set.intersection(*(dom[p] for p in preds)) if preds else set()) | {i}
            if new != dom[i]:
                dom[i], changed = new, True
    found = []
    for tail in range(n):
        for head in kernel.blocks[tail].succs:
            if head in dom[tail]:
                body, stack = {head, tail}, [tail]
                while stack:
                    for p in kernel.blocks[stack.pop()].preds:
                        if p not in body:
                            body.add(p)
                            stack.append(p)
                found.append((head, body))
    return found
