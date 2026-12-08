# What the LLVM AMDGPU backend does with explicit control

TIRx compiles ROCm kernels through LLVM (AMD LLVM 23 in the sglang ROCm 10 images).
Everything below was measured on gfx950 with tvm-tirx `rocm-gfx950`.

## Kept as written

- `s_waitcnt`, `s_setprio`, `s_barrier` stay where they are written. LLVM only **adds**
  waits that data dependences need (SIInsertWaitcnts); it never removes yours.
- `sched_group_barrier` patterns are followed (e.g. `load x2 -> MFMA` repeated appears in
  that order) as long as the requested instructions exist in the region.
- `s_barrier` is deleted when the workgroup is a single wave.

## Waits LLVM adds

- Any use of a value produced by an outstanding load gets the minimal `vmcnt` /
  `lgkmcnt`. If an MFMA consumes the load issued right before it, you get `vmcnt(0)`
  there regardless of your schedule.
- LDS reads after DMAs into the **same LDS allocation** wait for all DMAs (LLVM cannot
  tell which part a DMA writes). Give each stage its own allocation.
- Without `s_setprio` around the MFMA block, LLVM inserted about 20 `lgkmcnt(0)` per
  iteration in a 4-wave GEMM; with it, the loop kept the intended waits.

## Register classes

- 256 accumulator floats per lane need AGPRs. That takes both the function attribute
  `amdgpu-agpr-alloc` (non-zero, e.g. `"256"`, via `rocm.llvm_fn_attrs`) **and** the
  backend option `-amdgpu-mfma-vgpr-form=0` (target `llvm-options:
  ["amdgpu-mfma-vgpr-form=0"]`). With only one of them LLVM uses the VGPR form and
  copies accumulators between VGPRs and AGPRs every iteration.
- Scaled MFMAs (`v_mfma_scale_*`) are never selected with dst == srcC; use
  `mfma_scale_acc` (inline asm, accumulator tied) to accumulate in place.
- **AGPR copy storms**: some schedules make the register allocator move hundreds of
  accumulators per iteration (`v_accvgpr_read/write`, `v_accvgpr_mov`). Observed
  triggers: DMAs issued in the SGPR-base + VGPR-offset form via inline asm or zext
  offsets; forcing single fillers between MFMAs with SALU groups in
  `sched_group_barrier`; `s_setprio` combined with a cross-stage-prefetch loop shape.
  Always count `v_accvgpr` in the main loop after a schedule change — a storm costs
  more than any scheduling gain.

## Scheduling limits

- The machine scheduler may cluster fillers (DMAs, `ds_read`, M0 writes) instead of
  spreading one per MFMA gap, and may sink `ds_read`s next to their consumer. The
  best measured LLVM-scheduled BF16 GEMM issues an MFMA every ~22 cycles where
  hipBLASLt manages ~16.6.
- Backend scheduler options tried without benefit: `amdgpu-igrouplp-exact-solver`,
  `amdgpu-sched-strategy=max-ilp`, `amdgpu-use-amdgpu-trackers`,
  `amdgpu-disable-unclustered-high-rp-reschedule`.
- `amdgpu-waves-per-eu` and `amdgpu-agpr-alloc` change register budgets; check the
  `.vgpr_count` / `.agpr_count` / spill counts in the assembly metadata.

## Known gaps of this LLVM (hazards it does not pad)

The image's AMD LLVM (23.0git, ROCm/llvm-project 8f497e0) predates some upstream hazard
fixes. The static ISA check after every benchmark reports these as errors without the
`(inline asm)` tag:

- **MFMA accumulators that partially overlap** (`MFMA result read as SrcC: needs 6, has
  4`): the register allocator sometimes rotates a chain of MFMAs through overlapping
  registers (`v[22:25]` then `v[20:23]` then srcC `v[20:23]`). LLVM measures the wait only
  from the nearest MFMA writing the register, so an earlier MFMA that wrote part of it 4
  slots back gets too few wait states (the ISA needs 6 for a 4-pass XDL op). Fixed
  upstream in llvm-project #225989 (Oct 2026). Seen in an fp8 16x16x32 QK chain; it went
  away when the chain changed (16x16x128 MFMA, different accumulator count). The same
  fix covers VALU / memory instructions overwriting or reading an MFMA result that an
  earlier, overlapping MFMA also wrote (`MFMA result overwritten before it is written
  back` on a `v_accvgpr_read`, seen in the same kernel).
  Workarounds: change the MFMA chain (accumulator count / order, MFMA shape) until the
  check is clean; or add the backend option `amdgpu-mfma-padding-ratio=100`
  (`txl.rocm.KernelAttributes(llvm_options=("amdgpu-mfma-padding-ratio=100",))`), which
  pads neighbouring MFMAs with `s_nop`: measured 36 -> 11 errors in that kernel at no
  measurable cost (within 0.5%), but LLVM only pads at an occupancy of 2+ waves per SIMD,
  so it is not a complete fix.
- **Two different MFMA opcodes sharing an accumulator back to back** (e.g. a bf16 MFMA
  then a scaled MFMA on the same registers) need the overlapped wait too (upstream
  #218363). Keep such chains on separate accumulators.

Inline asm adds its own gap: LLVM pads nothing around `mfma_scale_acc` (or any asm MFMA),
so when register pressure makes it **spill or copy an accumulator** right after an asm MFMA
(`scratch_store_dwordx4 a[0:3]`, `v_accvgpr_read`), the copy may read the accumulator before
the MFMA wrote it back. Seen in an 8-wave ping-pong MXFP4 kernel with a copy of the main loop
per wave group (256 registers per wave, spills at the join); one shared copy
(`PingPong.run(..., per_group=False)`) removed the spills and the hazard. The static check
reports it with the `(inline asm)` tag.

## Placement LLVM chooses

- Global loads whose address does not depend on the loop (e.g. Q fragments) are hoisted
  into the entry block, ahead of LDS DMAs you issue first, even across `sched_barrier`;
  putting them inside a conditional block (`txl.if_`) keeps them after the DMA.
- `ds_read` / `ds_write` immediate offsets are 16-bit: LDS stages above 64 KB force an
  extra `v_add_u32` per fragment address (rematerialized under register pressure).

## Reading the result

The assembly (`inspect_source("asm")`) ends with kernel metadata: `.sgpr_count`,
`.vgpr_count`, `.agpr_count`, `.group_segment_fixed_size` (LDS bytes),
`.private_segment_fixed_size` (scratch: spills), occupancy hints. Check them along with
the main-loop instruction counts after every structural change.
