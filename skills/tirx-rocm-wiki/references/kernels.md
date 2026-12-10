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

Limits measured on an FP16 GEMM shape set (cold-cache official timer): the 4-wave kernel
compared above has one stage of DMA lookahead. A 4-wave 128x128-per-wave kernel that
refills half a slot at a time (two regions per slot, `LdsRing(..., regions=...)`, giving
1.5 stages of lookahead) was ~1% faster overall than the tuned ping-pong kernel. On the
largest shapes 8 waves of 128x64 read 1/3 more LDS per flop than 4 waves of 128x128, which
costs under the 1400 W power cap; ping-pong wins on latency, the 4-wave region ring on LDS
traffic.

Other tiles: `make_bf16_gemm_pingpong(M, N, K, BM, BN, BK)` with BM in {128, 256}, BN in
{128, 192, 256}, BK in {64, 128} (two stages must fit in 160 KB: no 128x256 / 256x128 at
BK=128). Wave tile (BM/2) x (BN/4); the epilogue packs the wave tiles into the stage
buffers (chunk swizzle by XOR for power-of-two chunk counts, by rotation for 192). N need
only be a multiple of 8: the last tile column may be partial (the Bt resource is clamped,
so loads past N read zero, and the stores past N are masked). 128x256 (BK=64) and 128x128
(BK=64) beat every TVMScript `t128_*` variant on every mid / small shape measured;
256x192 fixes tile quantization (2048x11008x4096: 344 tiles of 256x256 = 1.34 waves, 464
of 256x192 = 1.81; 90% -> 96% of hipBLASLt warm, 88% -> 101% cold in an A/B run);
256x128 and BK=128 never won.

`group_m=4` (default) reorders tiles for the XCDs: workgroup L runs on XCD L % 8, so each
XCD gets a contiguous range of logical tiles, walked `group_m` tile rows at a time, and the
workgroups sharing an L2 share A rows and B columns. Same-run A/B against the launch order
(warm / cold, % of hipBLASLt): 8192x2048x4096 90 -> 94 / 97 -> 98, 4096x11008x4096
90 -> 96 / 92 -> 97, 2048x11008x4096 82 -> 85 / 78 -> 82, 8192x4096x2048 87 -> 90; neutral
on 8192^3 and 4096^3; `group_m=16` is worse.

## txl_bf16_gemm_rowsplit.py — BF16 GEMM, 4 waves, region-refilled ring

`make_bf16_gemm_rowsplit(M, N, K, prio=1, group_m=4)`: 256x256x64 tiles, 4 waves x 128x128
(AGPR accumulators), a two-slot `LdsRing` whose slots have two regions: `a` = B tile + the
first 64 A rows of each wave row, `b` = the other A rows, each its own allocation. A stage
is computed in two halves by A rows; barrier Y_k (before half a) frees region a of stage k,
barrier X_k (before half b) frees region b, and each region of stage k + 2 is issued right
after the barrier that frees it: 1.5 stages of DMA lookahead instead of 1. Fragments are
read one half ahead between the current half's MFMAs (two register sets each for A and B;
both substeps of an accumulator back to back).

Against the ping-pong kernel on full-grid shapes (MI355X, % of hipBLASLt, warm / cold):
8192^3 96 -> 100 / 96 -> 100, 4096^3 102 -> 102 / 100 -> 104, 4096x4096x11008
96 -> 98 / 93 -> 98, 4096x11008x4096 95 -> 99 / 96 -> 100, 8192x2048x4096 94 -> 95 /
97 -> 102, 2048x8192x8192 97 -> 98 / 99 -> 103. 4 waves of 128x128 read 1/3 less LDS per
flop than 8 of 128x64, and the longer lookahead covers what the second wave per SIMD
covered in ping-pong.

## txl_mxfp4_gemm_pingpong.py — MXFP4 GEMM, 8-wave ping-pong

`make_mxfp4_gemm_pingpong(M, N, K, BM=256, BN=256, prio=1, per_group=False)` (tiles 256x256
or 128x128): `txl_mxfp4_gemm.py`'s data
path (pre-shuffled scales, `mfma_scale_acc` in AGPRs) on the schedule above; R0 also reads
the stage's scale bytes, R1 issues the stage k + 2 data and scale DMAs (10 per wave).
Against the 4-wave `txl_mxfp4_gemm.py` (MI355X, two rounds): 8192^3 1.05-1.07x warm
(~4100 TFLOPS) / 1.09-1.10x cold; 4096^3 1.03x / 1.06-1.08x; 4096x4096x16384 1.06-1.13x /
1.02-1.05x; 2048x8192x8192 1.02-1.18x / 1.08-1.11x. Keep `per_group=False` here: with a
copy per group LLVM spills accumulators right after inline-asm MFMAs (a hazard, see
llvm-amdgpu.md). Scale DMAs are spread so that every wave issues the same number per stage
(chunk j of 32 rows -- SA's, then SB's -- goes to wave j % 8; a round that straddles SA and
SB branches on the wave id), which keeps one `vmcnt` valid for all waves. On grids that
256x256 tiles do not fill, the 128x128 tile is 1.2-2.0x faster than the 4-wave kernel
(`dispatch.py --kind mxfp4`).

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
256x256 tile per CU, `t128_*` (128x128 tiles) beats the 256x256 variants.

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

## dispatch.py — shape -> kernel

`--tune [--kind bf16|mxfp4] [--cold]` measures every candidate on a shape list (warm, or
each call after a 512 MB read flush) and writes a JSON table; `heuristic(M, N, K)` /
`mxfp4_heuristic` are the rules distilled from it. BF16 candidates: the TVMScript variants
above, the ping-pong kernel as `pp{BM}x{BN}k{BK}` and the region-refill kernel as
`rs256x256k64`; MXFP4: `w4` (4-wave), `pp256`, `pp128`.

- BF16 (25 shapes, MI355X): the rule picks the best candidate, or one within 1% of it, on
  24 of 25 shapes warm and cold. It models each ping-pong tile's time as waves of tiles over
  the 256 CUs x tile area / the tile's full-GPU efficiency (256x256 1.0, 256x192 0.88,
  128x256 0.87, 128x128 0.78) and takes a smaller tile only if it is modelled at least 10%
  faster (a partly filled wave of big tiles runs faster than its full-GPU efficiency). In
  effect: 256x256 when its tiles fill the CUs, run on the 4-wave region-refill kernel
  (`rs256x256k64`; 4-18% over `w4e_prio_bf16_agpr`, up to 6% over ping-pong, 4% behind it
  on 8192x2048x4096); 256x192 ping-pong when 256x256 would leave a mostly empty last wave
  (2048x11008x4096, N = 5504 / 3072 shapes); else 128x256 ping-pong (5-28% over the best
  `t128_*`); else 128x128 ping-pong (5-15%).
- MXFP4 (15 shapes, warm): `pp256` if 256x256 tiles cover the CUs (5-9% over `w4`), else
  `pp128` (1.2-2.0x over `w4`); best on all 15.
- Against hipBLASLt (warm, the rule's pick): 8192^3 100%, 4096^3 104%, 4096x4096x11008
  99%; still behind on 3072x4096x4096 81% (0.75 wave), 2048x11008x4096 / 2048x5504x4096
  86-87%, 8192x2048x4096 91%, 8192x3072x4096 92%, 8192x4096x2048 94%.

## common.py

`bench(fn)` (warm, wall-clock over 30 calls), `bench_cold(fn)` (median of per-call event
times after a 512 MB read flush), `loop_summary(asm)` (instruction counts and waits of the
main loop), `spread(total, groups)`.
