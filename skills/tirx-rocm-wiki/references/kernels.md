# gfx950 kernels in tirx_kernels/rocm

Installed with the run's kernel package
(`python -c "import tirx_kernels.rocm as m; print(m.__path__[0])"`). Study, copy and
modify them; a candidate must carry its own copy rather than import them.

`txl_bf16_gemm.py` and `txl_mxfp4_gemm.py` are the TIRx-lite forms of the recommended
variants below (same algorithm, bit-identical results, same speed); start from those when
writing TIRx-lite. The TVMScript files keep the full variant sets and their measurements.

## txl_bf16_gemm_pingpong.py — BF16 GEMM, 8-wave ping-pong

`make_bf16_gemm_pingpong(M, N, K, prio=1)`: same interface, tile and LDS ring as
`txl_bf16_gemm.py`, but 8 waves of 128x64 (128 AGPRs) scheduled with `txl.rocm.PingPong`.
Per stage: R0 reads both substeps' fragments (then `lgkmcnt(0)`), C0 substep-0 MFMAs, R1
issues this wave's DMAs of stage k + 2, C1 substep-1 MFMAs; the groups run one phase
apart, so on each SIMD one wave issues MFMAs (`s_setprio 1`) while the other does memory
work. Stage k + 1 is awaited (`vmcnt(8)`) at the end of group 1's R1 and group 0's C1.
Main loop unrolled by the two slots; the last two stages are peeled (no DMAs).

`per_group=False` (default) traces one copy of the program for both groups
(`PingPong.run(program, per_group=False)`; both groups wait in R1); `per_group=True` traces
a copy per group, equally fast but with a few spilled registers.

Measured on MI355X against `txl_bf16_gemm.py` (4 waves x 128x128, interleaved schedule):

| Shape | warm (`bench`) | cold (512 MB read flush, median) |
|---|---|---|
| 4096^3 | 1254 -> 1272 TFLOPS | 1.18-1.21x, on par with hipBLASLt |
| 8192^3 | 1415 -> 1509 TFLOPS (96% of hipBLASLt) | 1.07-1.10x |
| 4096x4096x11008 | 1400 -> 1461 | 1.20-1.26x |
| 2048x11008x4096 | 1027 -> 1086 | 1.14-1.18x |
| 1024^3 | - | 1.21x (both far from hipBLASLt: 16 tiles) |

Without `s_setprio` (`prio=None`) 8192^3 drops to 0.97 ms from 0.73 ms: the priority is what
lets the computing group win issue. Two waves per SIMD hide DMA latency that the 4-wave
kernel exposes (the cold-cache gain is larger than the warm one).

## txl_mxfp4_gemm_pingpong.py — MXFP4 GEMM, 8-wave ping-pong

`make_mxfp4_gemm_pingpong(M, N, K, prio=1, per_group=False)`: `txl_mxfp4_gemm.py`'s data
path (pre-shuffled scales, `mfma_scale_acc` in AGPRs) on the schedule above; R0 also reads
the stage's scale bytes, R1 issues the stage k + 2 data and scale DMAs (10 per wave).
Against the 4-wave `txl_mxfp4_gemm.py` (MI355X, two rounds): 8192^3 1.05-1.07x warm
(~4100 TFLOPS) / 1.09-1.10x cold; 4096^3 1.03x / 1.06-1.08x; 4096x4096x16384 1.06-1.13x /
1.02-1.05x; 2048x8192x8192 1.02-1.18x / 1.08-1.11x. Keep `per_group=False` here: with a
copy per group LLVM spills accumulators right after inline-asm MFMAs (a hazard, see
llvm-amdgpu.md).

## bf16_gemm.py — BF16 TN GEMM

`make_gemm_v1(M, N, K, variant)` returns a `@T.function` computing
C = A @ Bt^T with A [M*K] and Bt [N*K] as int16 bit patterns, C as bf16 packed in
int32 (`out="bf16"`) or fp32. Compile with `target_for(variant)` (adds
`amdgpu-mfma-vgpr-form=0` for AGPR variants). Requires M, N multiples of the tile and
K a multiple of 2*BK.

Variant knobs (`BASE` and `VARIANTS`):

| Knob | Meaning |
|---|---|
| `BM, BN, BK`, `waves` | workgroup tile; wave grid (2x2 = 4 waves of 128x128, 2x4 = 8 waves of 128x64) |
| `agpr` | accumulators in AGPRs (needed for 128x128 wave tiles) |
| `early` | next stage's DMAs right after the barrier instead of in the last substep |
| `prio` | `s_setprio 1` around the MFMA block |
| `bdma` | `buffer_load_lds` with loop-invariant voffset (hipBLASLt form) instead of `global_load_lds` |
| `lds_epi` | bf16 epilogue staged through swizzled LDS, 16-byte stores |
| `out` | `f32`, `f32t` (operands swapped, one 16 B store per tile), `bf16` |
| `sdma`, `zdma`, `fine`, `spread`, `m0split` | schedules kept as negative results (AGPR copy storms or longer MFMA gaps) |

Measured on MI355X (cold-ish, best of 3): `w4e_prio_bf16_agpr_bdma_lepi` 1288 TFLOPS at
4096^3 (~95-99% of hipBLASLt), 1440 TFLOPS at 8192^3 (88%). For grids smaller than one
256x256 tile per CU, `t128_*` (128x128 tiles) wins. `dispatch.py` tunes these variants
plus the ping-pong kernel (`txl_pingpong`) and holds the fallback heuristic: ping-pong when
the 256x256 tiles fill the 256 CUs (best on all 9 such shapes measured, 5-14% over
`w4e_prio_bf16_agpr`), else `t128_w8_bk128` while the 128x128 tiles fit in one wave of CUs,
else `t128_w4_bk64` (best or within 1% on all 17 shapes).

Structure to reuse: per-stage LDS allocations with the stage helper called twice per
loop iteration, 16-byte DMA chunks XOR-swizzled (`chunk ^ (row % 8)`), substep-1
fragments read during substep-0 MFMAs, the schedule emitted by a plain Python function
(`emit_schedule`) as `sched_group_barrier` groups.

## mxfp4_gemm.py — MXFP4 TN GEMM

`make_mxfp4_gemm(M, N, K, variant)`: A [M, K/2] and B [N, K/2] fp4 bytes and E8M0
scales SA [M, K/32], SB [N, K/32], all passed as int32 views; bf16 output packed in
int32. Same skeleton as the BF16 kernel: one 256-element K stage is 128 bytes per row,
exactly a BF16 BK=64 stage, so the data path is reused; scales come in by DMA into small
LDS buffers. Requires M, N multiples of 256 and K a multiple of 512.

| Variant | Mechanism | 8192^3 TFLOPS |
|---|---|---|
| `w4` | raw scales, per-lane shifts select the scale byte | 3241 |
| `w4s` | scales pre-shuffled (`shuffle_scales`) -> one u16 read per tile, `opsel` = substep | 3533 |
| `w4sa_noprio` | + `mfma_scale_acc` (accumulate in place), no setprio | ~4000-4100 (78-80% of aiter) |
| `w4sab*` | + B pre-shuffled (`shuffle_b`) straight into VGPRs | no gain over `w4sa_noprio` |

`random_mxfp4` makes test data; `shuffle_scales` / `shuffle_b` are host-side layout
transforms (fine for weights; activation scales must be handled inside the timed call).

## common.py

`bench(fn)` (event timing), `loop_summary(asm)` (instruction counts and waits of the
main loop), `spread(total, groups)`.
