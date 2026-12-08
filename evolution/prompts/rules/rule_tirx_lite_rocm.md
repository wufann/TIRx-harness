- This task runs on gfx950 (AMD Instinct MI355X): declare the entry with
  `txl.device_entry(launch=txl.rocm.LaunchConfig(grid=..., block=...),
  kernel_attrs=txl.rocm.KernelAttributes(...))` and spell instructions through
  `txl.amdgcn` (MFMA / scaled MFMA, `load` / `store`, `buffer_load` / `buffer_store`,
  DMA into LDS, waits, barriers, scheduling groups). `txl.amdgcn.asm` may express
  single instructions the dialect lacks; do not write a kernel's main loop or whole
  body as one inline-asm block. `txl.rocm.LdsRing`, `txl.rocm.PingPong` and
  `txl.rocm.interleave` are the pipeline helpers; `txl.specialize` roles own wave
  ranges (no `regs=`); `txl.smem_pool` is CUDA-only.
- Convert numbers with plain casts, not inline asm: `txl.cast(v, "float32x8")` on a
  `float8_e4m3fn` / `float8_e5m2` vector (loaded as such, or
  `txl.reinterpret(word, ty="float8_e4m3fnx4")`) lowers to `v_cvt_pk_f32_fp8` /
  `_bf8`, and a cast to fp8 to `v_cvt_pk_fp8_f32` (round to nearest even); pack bf16
  with `txl.amdgcn.cvt_pk_bf16_f32`. LLVM does not see hazards inside
  `txl.amdgcn.asm`: an asm result consumed by an MFMA can silently read a stale value.
- Workgroups must not wait for each other. No workgroup may spin or block on progress
  made by another workgroup (counters polled in a loop, grid-wide barriers), and
  correctness must not depend on which XCD or CU a workgroup runs on, on co-residency,
  or on dispatch order. Mapping work to XCDs for cache locality is fine as a performance
  choice. Merge split results with a separate kernel, or let the last-arriving workgroup
  merge without waiting (`txl.amdgcn.atomic("add", ticket, 1, scope="agent",
  order="acq_rel")`, see the tirx-rocm-wiki dialect page). Scratch
  state may carry over between calls only if every call leaves it ready for the next
  (e.g. the last arriver resets its counter); a call must not depend on a host-side
  call count.
- Do not call hipBLASLt / rocBLAS, aiter, Composable Kernel, Triton, FlyDSL,
  torch.matmul or other PyTorch tensor operators, HIP C++ or another runtime for
  production computation, and do not load prebuilt code objects.
- The gfx950 kernels under `tirx_kernels/rocm/` (`txl_*.py` in TIRx-lite) are
  reference material: study, copy and modify them freely, but a candidate must be
  self-contained -- copy what you use into its own `solution.py` instead of importing
  a `tirx_kernels.rocm` kernel module.
