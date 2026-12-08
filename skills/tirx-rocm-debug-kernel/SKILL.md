---
name: tirx-rocm-debug-kernel
description: >
  Debug and validate runnable gfx950 (MI350X / MI355X) TIRx kernels: wrong results,
  nondeterminism, hangs, GPU memory faults, and waitcnt / barrier / LDS-sharing or
  inline-asm hazards. Use for any failure or suspect result, and after changes to
  synchronization, LDS layout, or numerics.
---

# Debug a TIRx Kernel on gfx950

Work from a runnable case and evidence. Pick an idle GPU (`rocm-smi --showuse
--showmemuse`), set `HIP_VISIBLE_DEVICES`, and wrap every GPU command in
`timeout -s KILL <seconds>`: a hung kernel ignores SIGTERM.

## 1. Reproduce small

- Shrink to the smallest shape the kernel supports (one or two workgroups) and compare
  against a float32 torch reference in a standalone script.
- Print the error map, not just the max: which rows / columns / tiles are wrong. Map the
  pattern to the structure — a 16x16 block is one MFMA tile; rows `(l//16)*4..+4` of a
  column are one lane's accumulators; a 128x128 block is one wave; whole workgroup tiles
  are a stage / DMA / indexing problem.
- Run the same inputs several times. Results that change between runs are a race
  (missing wait or barrier), not an arithmetic error.

## 2. Synchronization checklist

For every LDS buffer, check in the generated ISA (`inspect_source("asm")`):

- **DMA -> read**: `s_waitcnt vmcnt(n)` covering this wave's DMAs into the buffer, then
  `s_barrier` (other waves' DMAs), before the first `ds_read` of it.
- **read -> overwrite**: a barrier after every wave's last `ds_read` of the old contents
  and before the DMA or `ds_write` that refills it.
- **vmcnt arithmetic**: count all vector-memory loads issued after the stage you wait
  for, including scale / auxiliary loads, not only the main DMAs.
- **ds_write -> ds_read** across waves: `lgkmcnt(0)` + barrier.
- **Inline asm**: LLVM does not track hazards or waits for values produced inside
  `T.amdgcn.asm`. A result of `mfma_scale_acc` read outside an MFMA needs `wait=True`
  (its inputs are covered by the default `guard=2`);
  an asm that writes M0 must declare `~{m0}`; an asm load result needs your own
  `s_waitcnt` before use.
- Single-wave workgroups: LLVM deletes `s_barrier`; that is correct, not a bug.

## 3. Static ISA check

`tools/rocm/analysis/isacheck.py` checks the final assembly. The benchmark adapter runs it
on every kernel a candidate compiles and prints a `# Static ISA check` section after the
results. It does not change the score, but its errors are real defects: a hazard or a
missing wait can corrupt results on some inputs or GPUs even when every correctness check
passes; errors without the `(inline asm)` tag come from known LLVM gaps (tirx-rocm-wiki,
llvm-amdgpu.md). Run it yourself on one kernel:

```python
import sys; sys.path.insert(0, "tools/rocm/analysis")
import isacheck
print(isacheck.check_compiled(compiled).format())  # compiled = tvm_tirx.compile(...) result
```

or `python tools/rocm/analysis/isacheck.py k.s [k.co ...] [--kernel REGEX]` on an assembly
file or code object. It reports:

- `hazard`: a result used before the hardware can forward it — independent instructions or
  `s_nop N` (N+1 wait states) must separate them. The rules are LLVM's for gfx950: an MFMA
  result read / overwritten by MFMA, VALU or memory (8 / 12 / 20 wait states for 4 / 8 / 16
  pass XDL ops), a VALU result read by an MFMA (2), DPP, permlane, readlane, trans and
  `op_sel` / `dst_sel` results, VALU-written SGPRs, M0 before an LDS DMA, the data of a wide
  store. LLVM pads its own instructions, so a finding means inline asm (`T.amdgcn.asm`,
  `mfma_scale_acc`, `call_llvm_inline_asm`) whose neighbor came too early; such findings
  are tagged `(inline asm)`. LLVM also does not pad *before* an asm block: operands written
  by a VALU just before it (including LLVM's own `v_accvgpr_mov` copies of a tied
  accumulator) need 2 wait states before an asm MFMA reads them (`mfma_scale_acc` pads
  them itself unless called with `guard=0`).
- `waitcnt`: a register read or overwritten while a load into it is in flight (vmcnt
  completes in order; lgkmcnt only in order while no scalar load is pending). Again from
  inline asm loads, or from an asm `s_waitcnt` you count yourself.
- `spin`: a loop that exits on a value loaded from global memory inside the loop: waiting
  for another workgroup. `error` with an atomic or `s_sleep` in the loop, else `review`.

It cannot see LDS races between waves (addresses are unknown statically): the simulator
below does.

## 4. LDS races: simulate with rocmsim

`tools/rocm/rocmsim` runs the kernel's lowered TIR on the CPU for a few workgroups (64
lanes per wave, EXEC masks, the waves of a workgroup interleaved at barriers) and checks
every LDS access against the other waves. The benchmark adapter simulates the first two
kernel calls of every candidate run and prints a `# rocmsim check` section (no effect on
the score; its errors are defects like the static check's). Run it yourself on other
inputs or workgroups:

```python
import sys; sys.path.insert(0, "tools/rocm")
import rocmsim
with rocmsim.capture():
    f = kernel.compile()                      # or tvm_tirx.compile(func, target=...)
res = rocmsim.racecheck(f, *args)             # host copies; numpy / torch / tvm tensors
print(res.format())                           # findings with source lines
print(rocmsim.parity(f, *gpu_args).format())  # simulate, run on the GPU, compare outputs
```

- `race` (error): a wave reads LDS another wave wrote, or overwrites LDS another wave read,
  with no barrier in between; or reads LDS whose DMA (`buffer_load ... lds`) the issuing
  wave had not waited for (`s_waitcnt vmcnt`) before the barrier.
- `oob` (error): access outside a global buffer, LDS allocation or register array (buffer
  loads past `num_records` read 0 as on the GPU and are not reported).
- `uninit` (review): LDS read before anything wrote it. `spin` (error): a loop still
  running after `spin_limit` iterations (waiting for another workgroup). `barrier`
  (review): waves ran different numbers of barriers.
- `workgroups=[(bx, by, bz), ...]` picks the blocks (default: all if at most 3, else the
  first two and the last); a few seconds per GEMM tile.
- `rocmsim.removable(f, *args)` tries every barrier / waitcnt: it lists the ones whose
  removal adds no finding and changes no output, then which of them can go together
  (`print(rep.format())`; `kernels=[...]`, `workgroups=...` as for `racecheck`). A clean
  baseline is required; waits on `lgkmcnt` alone are not tried (the simulator completes
  LDS accesses at once, so it cannot judge them). Useful for trimming a working schedule: removing the points one
  run found unneeded made that kernel ~6% faster with identical GPU output.
- `drop=[id]` leaves out barrier / waitcnt number `id` (`res.sync_points` lists them with
  source lines): a sync point whose removal reports nothing is not protecting anything on
  those inputs and workgroups, and is a candidate to delete (confirm on the GPU and check
  the rows that take other code paths). The converse is not a GPU test: a removal that
  races may still pass on the GPU for many runs because the timing never exposes it.
- `INCOMPLETE: <op>` means an operation without simulator semantics (e.g. an unusual
  inline asm instruction); nothing after it ran.
- Values are bit-exact except float MFMA sums (the hardware's internal rounding is not
  modelled: fp32 outputs can differ in the last bits, bf16 / fp16 outputs rarely),
  transcendentals (`exp2`, `rcp`, ...) and FMA contraction.

## 5. Numerics checklist

- bf16 data are int16 bit patterns; fp16 uses `float16`. A buffer declared `bfloat16`
  is legalized to f32 and breaks byte-level layouts.
- MFMA lane layouts (tirx-rocm-wiki gfx950.md): wrong k-grouping (`(l//16)*8`) or a
  swapped A/Bt role transposes or permutes the result in recognizable ways.
- FP4: the even K element is the low nibble; E8M0 scale = 2^(byte - 127); the scale byte
  a lane uses is selected by `opsel`.
- `cvt_pk_bf16_f32` rounds to nearest even; torch's `.to(torch.bfloat16)` does too.
- Swizzled LDS: the reader must apply the same `chunk ^ f(row)` as the writer.

## 6. Hangs and faults

- Hang: usually a barrier not reached by every wave (barrier inside a wave-divergent
  branch, different trip counts per wave) or a wait that can never be satisfied. Kill
  with `timeout -s KILL`, then confirm the GPU is idle again with `rocm-smi`.
- `Memory access fault by GPU node-N ... Page not present or supervisor privilege`:
  an out-of-bounds global address. Re-run with `AMD_SERIALIZE_KERNEL=3` and
  `HIP_LAUNCH_BLOCKING=1` to pin the faulting launch, and `AMD_LOG_LEVEL=3` for runtime
  logs. Check index math at tile edges and the `num_records` of buffer resources
  (out-of-range buffer loads return 0 instead of faulting — a silent wrong result).
- GPU core dumps are disabled in the dev environment (`HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`):
  a fault prints its report but writes no `gpucore.<pid>.gpu` (0.2-1.5 GB each). For a
  post-mortem, rerun the one failing command with `HSA_DISABLE_COREDUMP_ON_EXCEPTION=0` in a
  scratch directory and delete the core file afterwards.
- `rocgdb` (on PATH in the sglang ROCm images) can attach to a hung process
  (`rocgdb -p <pid>`, then `info agents`, `info dispatches`, `info threads` and `bt`
  on a wave) to show which instruction each wave is stuck at.

## 7. Validate

After a fix: the standalone small-shape check, several repeated runs, then the task's
benchmark command (its correctness gate runs multiple times and after timing).
