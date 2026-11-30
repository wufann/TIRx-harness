# TIRx-lite on ROCm (gfx950)

The authoring language for ROCm tasks. Full guide: the "ROCm (gfx950)" section of
`tirx_kernels/tirx_lite/README.md`
(`python -c "import tirx_kernels.tirx_lite as t, os; print(os.path.dirname(t.__file__))"`).
Canonical kernels: `tirx_kernels/rocm/txl_bf16_gemm.py`, `txl_mxfp4_gemm.py` (bit-identical
and as fast as their TVMScript counterparts).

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
- **CUDA-only pieces**: `txl.smem_pool()` and `txl.specialize()` raise on a ROCm entry;
  `txl.ptx` / `txl.cuda` instructions are CUDA instructions and do not compile for gfx950.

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
- `interleave(n_mfma, fillers, lead=(mask, n))` emits `sched_group_barrier` groups placing one
  filler (`SG.DS_READ`, `SG.VMEM_READ`, ...) between near-equal runs of MFMAs; `alternate(a, b)`
  merges filler lists round-robin.
- `KernelAttributes(agpr_accumulators=..., waves_per_eu=..., llvm_fn_attrs=..., llvm_options=...)`.
