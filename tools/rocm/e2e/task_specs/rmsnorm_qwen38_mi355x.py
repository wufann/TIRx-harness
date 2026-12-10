"""Gemma RMSNorm of Qwen3.8-27B hidden states (hidden size 5120) on MI355X."""

NAME = "rmsnorm_qwen38_mi355x"
PACKAGE = "rmsnorm_qwen38"
OP_TYPE = "norm"
DESCRIPTION = """\
Implement Gemma RMSNorm on AMD Instinct MI355X (gfx950, CDNA4) for the Qwen3.8-27B
hidden size: y[t, :] = x[t, :] / sqrt(mean(x[t, :]^2) + 1e-6) * (1 + w), computed in
fp32 from bf16 x [T, 5120] and bf16 w [5120], written as bf16. T covers decode batches
(1-128 tokens) and prefill chunks (1024-32768 tokens)."""
AXES = ["T", "H"]
INPUTS = {
    "x": {"shape": ("T", "H"), "dtype": "bfloat16", "init": "randn"},
    "w": {"shape": ("H",), "dtype": "bfloat16", "init": "randn", "scale": 0.1},
}
OUTPUTS = {"y": {"shape": ("T", "H"), "dtype": "bfloat16"}}
WORKLOADS = [{"T": t, "H": 5120} for t in (1, 8, 32, 128, 1024, 4096, 16384, 32768)]
REFERENCE = """
@torch.no_grad()
def run(x, w):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (xf * rstd * (1.0 + w.float())).to(torch.bfloat16)
"""
SOTA = "torch"
ATOL = 1e-2
RTOL = 1e-2
MATCHED = 0.9999
GROUP_AXIS = "T"
SPEC_NOTES = """\
The baseline is the PyTorch reference above (eager, several kernels), so speedups mostly
measure fusion into one pass; a single memory-bound pass over x is the target."""
