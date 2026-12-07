#!/usr/bin/env python3
"""aiter gfx950 sparse-attention decode baseline for DeepSeek-V4 sparse MLA (ROCm).

aiter's ``pa_decode_sparse`` (its gfx950 Gluon kernel, the path SGLang's MI355X DSv4
backend takes for non-packed caches) consumes a paged latent cache [blocks, block, 512],
per-token CSR index lists into it, an optional second (compressed) cache with its own
lists, per-head attention sinks and an arbitrary softmax scale. The task contract maps
onto it exactly:

- bf16 rows: the HND pool [P, 1, page, 512] and the NHD pool [P, page, 1, 512] are both
  views of [P, page, 512].
- fp8 rows: Q goes in as bf16 (exact), and the scale-free e4m3 pools are repacked into
  aiter's 584 B per-token layout (448 e4m3 + the last 64 dims as bf16, exact) with every
  UE8M0 block scale 127 (= 1.0).
- Columns 0..127 are the SWA list of each token; the remaining columns, with entries
  at or past ``sparse_topk_lens`` set to -1, are the compressed list.

The call is SGLang's own (``hip_flash_mla.aiter_sparse_decode_fwd``): the kernel returns
split-KV partials (``skip_reduce=True``) that SGLang's ``gfx_sparse_split_reduce`` combines,
with one split from 1024 query tokens up. Measured on all 94 rows it is about 1% faster than
aiter's built-in reduce. The conversion runs in :func:`prepare`, outside timing; only the
attention (and the combine) is timed.
"""

from __future__ import annotations

import torch

SWA_TOPK = 128
# SGLang runs the kernel unsplit from this many query tokens (batch-invariant prefill).
SINGLE_SPLIT_MIN_TOKENS = 1024
NOPE_DIM = 448
# Per-page trailer of the fp8 layout: one 8-byte UE8M0 group per token (7 used).
TRAILER_BYTES = 8
TRAILER_SCALES = 7
UE8M0_ONE = 127


def pages_view(pool, kv_layout):
    """[P, 1, page, 512] (HND) or [P, page, 1, 512] (NHD) -> [P, page, 512] view."""

    return pool.squeeze(1) if str(kv_layout) == "HND" else pool.squeeze(2)


def fp8_trailer_cache(pages):
    """Repack a scale-free e4m3 cache [P, page, 512] into aiter's [P, page, 584] uint8 layout.

    Each page holds page x (448 e4m3 + 64 bf16) token rows followed by page x 8 bytes
    of UE8M0 scales. All scales are 1.0 and e4m3 -> bf16 is exact, so the repacked cache
    decodes to the same values.
    """

    num_pages, page, _ = pages.shape
    nope = pages[..., :NOPE_DIM].contiguous().view(torch.uint8)
    rope = pages[..., NOPE_DIM:].to(torch.bfloat16).contiguous().view(torch.uint8)
    rows = torch.cat([nope, rope], dim=-1).reshape(num_pages, -1)
    trailer = torch.zeros(num_pages, page, TRAILER_BYTES, dtype=torch.uint8, device=pages.device)
    trailer[..., :TRAILER_SCALES] = UE8M0_ONE
    return torch.cat([rows, trailer.reshape(num_pages, -1)], dim=1).reshape(num_pages, page, -1)


def uniform_indptr(num_tokens, width, device):
    """CSR offsets of ``num_tokens`` lists of ``width`` entries each."""

    return torch.arange(0, (num_tokens + 1) * width, width, dtype=torch.int32, device=device)


def compressed_lists(sparse_indices, sparse_topk_lens):
    """Columns 128.. of the index table with entries at or past the active length set to -1."""

    extra = sparse_indices[:, SWA_TOPK:].clone()
    columns = torch.arange(SWA_TOPK, sparse_indices.shape[1], device=sparse_indices.device)
    extra[columns[None, :] >= sparse_topk_lens[:, None]] = -1
    return extra


@torch.no_grad()
def prepare(
    query,
    swa_kv_cache,
    compressed_kv_cache,
    sparse_indices,
    sparse_topk_lens,
    seq_lens,
    cum_seq_lens_q,
    max_q_len,
    sinks,
    bmm1_scale,
    bmm2_scale,
    kv_layout="HND",
):
    """Build the ``pa_decode_sparse`` call (outside timing); returns ``(call, output shape)``."""

    if float(bmm2_scale) != 1.0:
        raise NotImplementedError("pa_decode_sparse has no output scale; bmm2_scale must be 1")
    num_heads, head_dim = query.shape[-2:]
    q = query.reshape(-1, num_heads, head_dim)
    num_tokens = q.shape[0]
    fp8 = query.dtype == torch.float8_e4m3fn

    def cache(pool):
        pages = pages_view(pool, kv_layout)
        return fp8_trailer_cache(pages) if fp8 else pages

    # sparse_topk_lens counts the 128 SWA slots, so it never cuts the SWA list.
    call = dict(
        q=q.to(torch.bfloat16),
        unified_kv=cache(swa_kv_cache),
        kv_indices=sparse_indices[:, :SWA_TOPK].reshape(-1).contiguous(),
        kv_indptr=uniform_indptr(num_tokens, SWA_TOPK, query.device),
        attn_sink=sinks.float(),
        softmax_scale=float(bmm1_scale),
        # Reuse split-K partial buffers across calls instead of allocating per call.
        use_lru_cache_partials=True,
        skip_reduce=True,
    )
    if num_tokens >= SINGLE_SPLIT_MIN_TOKENS:
        call["kv_splits"] = 1
    if compressed_kv_cache is not None and sparse_indices.shape[1] > SWA_TOPK:
        extra = compressed_lists(sparse_indices, sparse_topk_lens)
        call.update(
            extra_cache=cache(compressed_kv_cache),
            extra_indices=extra.reshape(-1).contiguous(),
            extra_indptr=uniform_indptr(num_tokens, extra.shape[1], query.device),
        )
    return call, tuple(query.shape)


@torch.no_grad()
def run_prepared(call, shape):
    """Kernel-only dispatch of the call built by :func:`prepare`, output in query's shape."""

    from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
    from sglang.kernels.ops.attention.sparse_decode_reduce_hip import gfx_sparse_split_reduce

    out = pa_decode_sparse(**call)
    if isinstance(out, tuple):  # split-KV partials (acc, m, l)
        out = gfx_sparse_split_reduce(*out, call["attn_sink"], torch.bfloat16)
    return out.view(shape)


@torch.no_grad()
def run(*contract_args):
    """Run the complete public task contract through aiter (preparation included)."""

    return run_prepared(*prepare(*contract_args))
