# The T.amdgcn dialect

`T.amdgcn.<name>(...)` inside TVMScript; source `tvm_tirx/backend/rocm/amdgcn.py`.
Entries lower to `llvm.amdgcn.*` intrinsics, or to LLVM inline asm where no intrinsic
exists. LLVM still schedules and inserts waits around them (see llvm-amdgpu.md).

## Matrix

| Call | Instruction | Operands (per lane) |
|---|---|---|
| `mfma(shape, dtype, a, b, c)` | `v_mfma_<d>_<shape>_<dtype>` | 23 forms, all checked against numpy (tamdgcn-coverage.md): f32 16x16x4 / 32x32x2 (`float32`); f16 16x16x16 / 32x32x8 (`float16x4`), 16x16x32 / 32x32x16 (`float16x8`); bf16 same shapes (`int16x4` / `int16x8`); i8 16x16x32 / 32x32x16 (`int64`), 16x16x64 / 32x32x32 (`int32x4`), result `int32xN`; fp8 / bf8 / fp8_bf8 / bf8_fp8 16x16x32 / 32x32x16 (`int64`); f64 16x16x4 (`float64`, result `float64x4`) |
| `mfma_scale(shape, a, b, c, scale_a, scale_b, fmt_a="fp4", fmt_b="fp4", opsel_a=0, opsel_b=0)` | `v_mfma_scale_f32_{16x16x128,32x32x64}_f8f6f4` | fp4: a, b `int32x4` (32 values), fp8: `int32x8`; scales `int32`, byte `opsel` used |
| `mfma_scale_acc(..., wait=False, guard=2)` | same, inline asm, accumulator tied in place in AGPRs | as `mfma_scale` |

Lane layout of every `mfma` form (wave64, `kpl = M * K / 64` consecutive K values per lane):
A row `l % M`, k `(l // M) * kpl .. +kpl`; Bt row `l % N`, same k; D 16x16: col `l % 16`,
rows `(l // 16) * 4 + i`; D 32x32: col `l % 32`, row `(i // 4) * 8 + (l // 32) * 4 + i % 4`.
**Exception, f64 16x16x4: D rows are `l // 16 + 4 * i`** (interleaved; measured).

Scale operands: constant zero scales make LLVM select the unscaled
`v_mfma_f32_<shape>_f8f6f4`, which does not scale at all, while a zero computed at run time
is E8M0 2^-127 per operand (both measured). Pass 127 for a unit scale. With unit scales
and `fmt="fp8"` the 16x16x128 scaled MFMA is a plain fp8 MFMA with 4x the K of
`mfma("16x16x32", "fp8")`: an fp8 attention kernel measured ~30% faster on its QK and PV
steps (prefill 79 -> 56 us).

Usage: `acc[T.Ramp(i * 4, 1, 4)] = T.amdgcn.mfma("16x16x32", "bf16", af[...], bf[...], acc[T.Ramp(i * 4, 1, 4)])`.
`MFMA`, `MFMA_SCALE`, `MX_FORMAT` hold the tables; tamdgcn-coverage.md lists every
`T.amdgcn` call with the instruction it produces and the test that checks it.

`mfma_scale_acc` exists because LLVM never selects a scaled MFMA with dst == srcC: a
kernel with many accumulators then needs a second register set and copies / spills
them. The asm hides the MFMA from LLVM's hazard recognizer in both directions:

- before it, operands written by a VALU (scales computed in registers, LLVM's own
  `v_accvgpr_mov` copies of the accumulator) need 2 wait states. `guard=2` (default) puts
  `s_nop 1` in front of the MFMA inside the asm. It costs about 2-3% on the MXFP4 GEMMs;
  pass `guard=0` only where isacheck shows the kernel clean without it. A different MFMA
  opcode writing the accumulator just before needs `guard=6`.
- after it, do not read the result outside another MFMA until it has been written back —
  `wait=True` puts the required `s_nop`s inside the same asm block (a separate asm `s_nop`
  can be reordered away).

The LLVM in the image also misses one rule for its own MFMAs: two *different* MFMA opcodes
sharing an accumulator back to back need up to 6 wait states (fixed upstream in 2026-10).
Keep such chains on separate accumulators, or let isacheck confirm the distance.

## Memory

| Call | Instruction | Notes |
|---|---|---|
| `global_load_lds(src_addr, lds_addr, size=16, offset=0, aux=0)` | `global_load_lds_dword{,x2,x3,x4}` | lane i copies `size` bytes from its `src_addr` to `lds_addr + offset + i*size`; `lds_addr` must be wave-uniform (goes to M0); tracked by vmcnt |
| `buffer_load_lds(base_addr, num_records, lds_addr, voffset, soffset=0, size=16, offset=0, aux=0)` | `buffer_load_dword* ... lds` | raw buffer resource over `[base, base+num_records)` built in SGPRs; per-lane 32-bit `voffset` (keep it loop-invariant), uniform `soffset` carries the moving part; out-of-range lanes read 0 |
| `load(ptr, ty, nt=False, scope=None, order="relaxed")` | `global_load_dword*` / `ds_read_b*` | `scope` makes it an atomic load (at most 8 bytes): workgroup / agent / system -> `sc0` / `sc1` / `sc0 sc1`; `order="acquire"` invalidates stale lines |
| `store(ptr, value, nt=False, scope=None, order="relaxed")` | `global_store_dword*` / `ds_write_b*` | as `load`; `order="release"` writes back earlier stores first |
| `buffer_load(...)` / `buffer_store(...)` `aux=` | `buffer_*_dword*` | cache policy for any width: `CPOL.SC0` / `SC1` / `NT`, scopes `CPOL.WORKGROUP` / `AGENT` / `SYSTEM` |
| `ds_read_tr16_b64(lds_addr)` | `ds_read_b64_tr_b16` | transposing LDS read, `int16x4` (4 x 16-bit) |
| `ds_read_tr8_b64(lds_addr)` | `ds_read_b64_tr_b8` | `int32x2` (8 x 8-bit, e.g. fp8 V^T) |
| `ds_read_tr4_b64(lds_addr)` | `ds_read_b64_tr_b4` | `int32x2` (16 x 4-bit, fp4) |
| `ds_read_tr6_b96(lds_addr)` | `ds_read_b96_tr_b6` | `int32x3` (16 x 6-bit, fp6); row addresses 16-byte aligned |

Addresses are `T.address_of(buf[index])`. Ordinary loads / stores of `T.Ramp`
vectors produce `global_load_dwordx4`, `ds_read_b128`, `ds_write_b128` etc.

Transposing reads (measured on MI355X): each lane passes the address of a row of N elements
(N = 4 / 8 / 16 / 16 for the 16 / 8 / 4 / 6-bit forms). Within each 16-lane block starting at
lane B, lane l receives as its element e = 0..N-1 element `l mod N` of the row of lane
`B + (16 / N) * e + (l mod 16) // N`. With N = 16 that is a plain 16 x 16 transpose of the
block. EXEC must be all ones.

## Atomics and the memory model

| Call | Effect |
|---|---|
| `atomic(op, ptr, value, scope="agent", order="relaxed")` | LLVM `atomicrmw` on global or LDS memory, returns the old value; `op` add / sub / and / or / xor / max / min / umax / umin / xchg (integers), fadd / fmax / fmin (floats) |
| `atomic_cas(ptr, compare, value, scope=, order=)` | compare-and-swap, returns the old value |
| `fence(order="acq_rel", scope="agent")` | LLVM `fence` |

Scopes: `wavefront`, `workgroup`, `agent` (the whole GPU), `system`. Orders: `relaxed`,
`acquire`, `release`, `acq_rel`, `seq_cst`. LLVM inserts the gfx950 cache maintenance: an
agent-scope release writes back this wave's earlier stores (`buffer_wbl2 sc1`) and an acquire
invalidates stale lines (`buffer_inv sc1`). That is what makes data written on one XCD visible
on another; plain accesses and `sc0`-only atomics stay inside one XCD's L2.

Merging split results without waiting (the last arriver merges): every split stores its
partial with plain stores, then one lane takes a ticket with
`old = atomic("add", ticket_ptr, 1, scope="agent", order="acq_rel")`; the workgroup that sees
`old == splits - 1` reads all partials (plain loads after the acquire), writes the result and
resets the ticket with `store(ticket_ptr, 0, scope="agent")`. With several waves per
workgroup, every wave must finish its partial stores before the ticket (`s_waitcnt(vmcnt=0)`
then `s_barrier()`), and the merging workgroup broadcasts `old` (LDS or `readlane`) before any
wave reads partials. No workgroup ever waits for another. Tested in
tests/python/backend/rocm/codegen/test_amdgcn_memory.py (8 splits on 8 different XCDs).

Cost: an agent-scope release (`buffer_wbl2 sc1`) is not free and is paid by every workgroup
that issues it. Measured on MI355X with each workgroup storing 1 KB and then releasing: 1024
workgroups 7 -> 17 us, 8192 workgroups 7 -> 111 us (about 13 ns per workgroup), independent
of how the caches were flushed before the call. With many workgroups a separate merge kernel
(2-4 us) is usually cheaper than a last-arriver merge. A `fence("release" / "acquire",
"agent")` lowers to `buffer_wbl2` / `buffer_inv` of the XCD's whole L2: a last-arriver
merge fenced that way measured 2.7x slower than per-access `scope="agent"` stores / loads
(sc1) plus `s_waitcnt vmcnt(0)` before the ticket atomic, and even that was slower than
a separate combine launch for split-K partials.

## Synchronization and scheduling

| Call | Effect |
|---|---|
| `s_waitcnt(vmcnt=None, expcnt=None, lgkmcnt=None)` | wait until at most N operations of each named counter are outstanding (omitted = not waited) |
| `s_barrier()` | workgroup barrier (LLVM drops it for single-wave workgroups) |
| `s_setprio(p)` | wave issue priority 0..3 |
| `s_sleep(n)` | about 64*n cycles |
| `sched_barrier(mask)` | scheduler fence; only classes in `mask` may cross |
| `sched_group_barrier(mask, size, sync_id)` | request a group of `size` instructions of class `mask`; consecutive calls with one `sync_id` form an ordered pipeline |

`SG` masks: `ALU VALU SALU MFMA VMEM VMEM_READ VMEM_WRITE DS DS_READ DS_WRITE TRANS`.

## Cross-lane

32-bit values (int32 / uint32 / float32; same-width types are bitcast).

| Call | Instruction | Effect |
|---|---|---|
| `ds_bpermute(addr, v)` | `ds_bpermute_b32` | pull: lane i gets `v` of lane `addr_i / 4` (mod 64); LDS crossbar, no LDS memory, lgkmcnt |
| `ds_permute(addr, v)` | `ds_permute_b32` | push: lane i sends `v` to lane `addr_i / 4` |
| `ds_swizzle(v, pattern)` | `ds_swizzle_b32` | immediate pattern; `swizzle_bitmask(and, or, xor)` builds the 32-lane mode (`xor_mask=1`: swap neighbours, `0x10`: swap halves) |
| `update_dpp(old, src, ctrl, row_mask=0xF, bank_mask=0xF, bound_ctrl=False)` | `v_mov_b32_dpp` | lane-shuffle as a VALU source modifier, no LDS; `ctrl` from `DPP` |
| `permlane16_swap(a, b)` | `v_permlane16_swap_b32` (gfx950) | odd 16-lane rows of `a` <-> even rows of `b`; returns new `(a, b)` as a 2-vector |
| `permlane32_swap(a, b)` | `v_permlane32_swap_b32` (gfx950) | lanes 32..63 of `a` <-> lanes 0..31 of `b`; returns new `(a, b)` |
| `readlane(v, lane)` / `writelane(v, lane, old)` | `v_readlane_b32` / `v_writelane_b32` | one lane to a uniform value / a uniform value into one lane |

`DPP` controls (a row is 16 lanes): `quad_perm(a, b, c, d)`, `row_shl(k)`, `row_shr(k)`,
`row_ror(k)` (k = 1..15), `ROW_MIRROR`, `ROW_HALF_MIRROR`, `ROW_BCAST15` (row_mask 0xA),
`ROW_BCAST31` (row_mask 0xC), `WAVE_SHL1`, `WAVE_ROL1`, `WAVE_SHR1`, `WAVE_ROR1`. Out-of-range
source lanes give 0 with `bound_ctrl`, else keep `old`.

A 16x16 MFMA output row lives in one DPP row (lane l%16 = column), so a row reduction is four
steps: `m = max(m, update_dpp(m, m, DPP.row_ror(k)))` for k = 8, 4, 2, 1 leaves the row max in
every lane. Across the four rows (lane l//16) use `permlane16_swap` / `permlane32_swap`,
`ROW_BCAST*` or `ds_swizzle`.

## Transcendental unit

| Call | Instruction |
|---|---|
| `exp2(x)` | `v_exp_f32` (2^x; for e^x scale by log2 e) |
| `log2(x)` | `v_log_f32` |
| `rcp(x)` | `v_rcp_f32` |
| `rsq(x)` | `v_rsq_f32` |

Hardware approximations (about 1 ulp), single instructions issued on the TRANS pipe
(`SG.TRANS` in scheduling groups).

## Lanes, conversion, escape hatch

| Call | Effect |
|---|---|
| `readfirstlane(v)` | `v_readfirstlane_b32`, value of the first active lane as a uniform `int32` |
| `cvt_pk_bf16_f32(lo, hi)` | two f32 -> packed bf16x2 (RNE) in an `int32`, `lo` in bits 15:0 |
| `cvt_scalef32_pk_fp8_f32(a, b, scale, old=None, hi=False, fmt="fp8")` | `a / scale`, `b / scale` -> fp8 (e4m3fn) or `fmt="bf8"` (e5m2), RNE, overflow -> NaN / inf (no saturation), into 16-bit word `hi` of `old` (`a` low byte); returns the `int32` |
| `cvt_scalef32_pk_f32_fp8(src, scale, hi=False, fmt="fp8")` | the two fp8 / bf8 bytes of word `hi` of `src`, times `scale` -> `float32x2` |
| `cvt_scalef32_pk_fp4_f32(a, b, scale, old=None, byte=0)` | `a / scale`, `b / scale` -> fp4 (e2m1, RNE, saturating at 6, -0 keeps its sign) into byte `byte` of `old` (`a` low nibble) |
| `cvt_scalef32_pk_f32_fp4(src, scale, byte=0)` | the two fp4 values of byte `byte` of `src`, times `scale` -> `float32x2` |
| `perm(a, b, sel)` | `v_perm_b32`: result byte i = byte `sel_i` of `{a, b}` (`b` bytes 0..3, `a` 4..7); selector 12 -> 0x00, >= 13 -> 0xff, 8..11 -> sign of b byte 1 / 3, a byte 1 / 3 |
| `T.Cast("float32xN", <float8_e4m3fn / e5m2 xN>)` and back | `v_cvt_pk_f32_fp8` / `v_cvt_pk_fp8_f32` (`_bf8` for e5m2); a plain cast, no dialect call (see tvmscript-rocm.md, Types) |
| `asm(text, constraints, *args, ty="void", side_effects=True)` | LLVM inline asm; `$0..` operands, constraints `v` / `s` / `a` (AGPR), `=` outputs, tied `"0"`, clobbers `~{m0}` |

Inline asm is opaque to LLVM's hazard recognizer and scheduler model: account for MFMA
result latency and M0 / exec side effects yourself. `tools/rocm/analysis/isacheck.py`
(tirx-rocm-debug-kernel, static ISA check) finds missing wait states and waits around asm.
