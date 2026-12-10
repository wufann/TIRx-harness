# TIRx-lite on ROCm (gfx950)

The authoring language for ROCm tasks. Full guide: the "ROCm (gfx950)" section of
`tirx_kernels/tirx_lite/README.md`
(`python -c "import tirx_kernels.tirx_lite as t, os; print(os.path.dirname(t.__file__))"`).
Canonical kernels: `tirx_kernels/rocm/txl_bf16_gemm.py`, `txl_mxfp4_gemm.py` (bit-identical
and as fast as their TVMScript counterparts); `txl_bf16_gemm_pingpong.py` / `txl_mxfp4_gemm_pingpong.py`
are the same GEMMs on the 8-wave `PingPong` schedule; `txl_bf16_gemm_rowsplit.py` uses an
`LdsRing` with regions for 1.5 stages of DMA lookahead (the fastest on full grids, see
kernels.md).

## Skeleton

```python
import tirx_kernels.tirx_lite as txl   # no `from __future__ import annotations`

@txl.kernel()
def k(A: txl.Tensor((M * K,), "int16"), C: txl.Tensor((M * N // 2,), "int32")):
    txl.device_entry(
        launch=txl.rocm.LaunchConfig(grid=(N // 256, M // 256), block=256),
        kernel_attrs=txl.rocm.KernelAttributes(agpr_accumulators=True),
    )
    bn, bm = txl.cta_id()                 # Array for a multi-dimensional grid
    w, lane = txl.wave_id(), txl.lane_id()
    As0 = txl.alloc_tensor((256 * 64,), "int16", scope="shared")   # one allocation per stage
    acc = txl.alloc_local((256,), "float32")
    ...
f = k.compile()                           # gfx950 target + the entry's llvm-options
```

## Rules that differ from TVMScript

- **Memory only through instructions.** Global and LDS tensors may not be indexed
  (`lds[i]` fails the low-level IR contract); use `txl.amdgcn.load(buf.ptr_to([i]), "int16x8")`,
  `txl.amdgcn.store(ptr, value)`, `buffer_load` / `buffer_store`, `buffer_load_lds` /
  `global_load_lds`. Register tensors (`alloc_local`) are indexed directly.
- **Bind once.** A value-returning instruction assigned to a Python variable is re-emitted at
  every use. Store it: `txl.tensor_store(frag, [txl.Ramp(o, 1, 8)], txl.amdgcn.load(...))`.
  MFMA results likewise: `txl.tensor_store(acc, [tile], txl.amdgcn.mfma(..., acc[tile]))`.
- **Python control flow is trace time.** `for` / `if` in Python unroll and specialize;
  runtime loops are `with txl.serial(n) as i:`, runtime branches
  `with txl.if_(cond), txl.then_():` / `with txl.else_():`. Helpers are plain Python
  functions (no `@T.inline`).
- **Coordinates.** `txl.wave_id()` (64 lanes, wave-uniform), `txl.lane_id()` (0..63),
  `txl.thread_id()`, `txl.cta_id()`. `txl.warp_id()` is CUDA's 32-lane warp and raises here.
- **CUDA-only pieces**: `txl.smem_pool()` raises on a ROCm entry; so do `txl.warp_id()`,
  `txl.warp_id_in_role()` and the register parts of `txl.specialize` (below). `txl.ptx` /
  `txl.cuda` instructions are CUDA instructions and do not compile for gfx950.

## Wave roles (`txl.specialize`)

```python
sp = txl.specialize()
producer = sp.role("producer", waves=[0])            # contiguous wave ranges
consumer = sp.role("consumer", waves=[1, 2, 3], prio=1)
with producer:                                       # if wave_id == 0
    ...
with consumer:                                       # else if 1 <= wave_id <= 3
    w = txl.wave_id_in_role()                        # 0..2; txl.tid_in_role() 0..191
txl.amdgcn.s_barrier()                               # at workgroup scope: every wave
```

- Guards compare the `readfirstlane`'d wave id, so they are scalar branches. The roles must
  partition `0 .. waves - 1` (checked when the entry closes); adjacent role blocks become one
  if / else-if chain (`txl.specialize(chain_dispatch=False)` keeps them separate).
- `prio=` emits `s_setprio(prio)` at the start of each role block and `s_setprio(0)` at its
  end. CDNA has no `setmaxnreg`: `regs=`, `warpgroup` and `register_scope` raise.
- Every wave must pass the same number of `s_barrier`s; put barriers at workgroup scope or
  give every role the same count. A wave's LDS writes another wave reads after a barrier
  need `s_waitcnt lgkmcnt(0)` before that barrier.

## Pipeline helpers (`txl.rocm`)

- `LdsRing(slots)`: `slots[i]` is a buffer or tuple of buffers per stage. `issued(stage, n)`
  after issuing the stage's `n` vector-memory loads; `other_loads(n)` for loads outside the ring
  (they count toward vmcnt too); `acquire(stage)` emits `s_waitcnt vmcnt(<loads issued after
  that stage>)` + `s_barrier` and returns the slot. Stage numbers are trace-time integers: unroll
  the stage loop by the slot count inside a `txl.serial` loop (see `txl_bf16_gemm.py`).
- Regions: `LdsRing(slots, regions=("x", "y"))` with `slots[i] = {"x": buf, "y": buf}` lets
  parts of a slot be filled and released separately: `issued(stage, n, region)`,
  `sync((stage, region), ...)` (one wait covering all listed regions + `s_barrier`),
  `read(stage, region)` (marks the read, returns the buffer), `wait(...)` (no barrier),
  `acquire(stage, region)` = `sync` + `read`.
- Trace-time checks: reading a region before a `sync` covered its loads, and refilling a
  region that was read since the last barrier, both raise -- the two ways a hand-written
  `s_waitcnt` / `s_barrier` schedule races.
- `PingPong(txl.wave_id(), num_waves=8, prio=1)`: two groups of waves (`wave_id // 4`; one
  wave of each group per SIMD) run the same program one phase apart, so one group's memory
  phase overlaps the other's MFMAs (HipKittens' 8-wave schedule):

  ```python
  pp = txl.rocm.PingPong(txl.wave_id(), num_waves=8)
  def program(group):                     # traced once per group (0 / 1)
      with txl.serial(KT) as k:
          with pp.memory(lgkmcnt=0):      # ds_reads / DMAs; optional wait; s_barrier
              ...
          with pp.compute():              # s_setprio 1; MFMAs; s_setprio 0; s_barrier
              ...
  pp.run(program)                         # if group 0: body; barrier  else: barrier; body
  ```

  `pp.wave_in_group()` is the wave's index in its group. `pp.run(program, per_group=False)`
  traces `program` once with `group` a runtime value (lead barrier under `if group == 1`,
  tail under `if group == 0`): one copy of the loop, which avoids the register spills two
  copies can cause; waits are then the same for both groups. Worked example:
  `txl_bf16_gemm_pingpong.py` (keep `prio`: without `s_setprio` it is about a third slower
  at 8192^3). Trace-time checks: both groups emit
  the same phase sequence (the barriers pair up), phases alternate memory / compute and do not
  nest. Barriers inside a phase (`s_barrier`, `LdsRing.sync`) break the pairing; wait with
  `vmcnt=` / `lgkmcnt=` on the phase or `LdsRing.wait` instead. A loop body must hold an even
  number of phases, and both groups must run it equally often.
- `interleave(n_mfma, fillers, lead=(mask, n))` emits `sched_group_barrier` groups placing one
  filler (`SG.DS_READ`, `SG.VMEM_READ`, ...) between near-equal runs of MFMAs; `alternate(a, b)`
  merges filler lists round-robin.
- `KernelAttributes(agpr_accumulators=..., waves_per_eu=..., llvm_fn_attrs=..., llvm_options=...)`.
