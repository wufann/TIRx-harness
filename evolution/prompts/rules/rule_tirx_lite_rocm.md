- This task runs on gfx950 (AMD Instinct MI355X): declare the entry with
  `txl.device_entry(launch=txl.rocm.LaunchConfig(grid=..., block=...),
  kernel_attrs=txl.rocm.KernelAttributes(...))` and spell instructions through
  `txl.amdgcn` (MFMA / scaled MFMA, `load` / `store`, `buffer_load` / `buffer_store`,
  DMA into LDS, waits, barriers, scheduling groups). `txl.amdgcn.asm` may express
  single instructions the dialect lacks; do not write a kernel's main loop or whole
  body as one inline-asm block. `txl.rocm.LdsRing` and `txl.rocm.interleave` are the
  pipeline helpers; `txl.smem_pool` and `txl.specialize` are CUDA-only.
- Do not call hipBLASLt / rocBLAS, aiter, Composable Kernel, Triton, FlyDSL,
  torch.matmul or other PyTorch tensor operators, HIP C++ or another runtime for
  production computation, and do not load prebuilt code objects.
- The gfx950 kernels under `tirx_kernels/rocm/` (`txl_*.py` in TIRx-lite) are
  reference material: study, copy and modify them freely, but a candidate must be
  self-contained -- copy what you use into its own `solution.py` instead of importing
  a `tirx_kernels.rocm` kernel module.
