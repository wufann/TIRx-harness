"""tools/rocm/analysis/isacheck.py: each rule fires on a short gfx950 snippet and stays quiet
once the required wait states / s_waitcnt are there."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/rocm/analysis"))
import isacheck


def check(body: str, checks=("hazard", "waitcnt", "spin")):
    text = "\t.text\n\t.globl\tk\nk:\n" + body + "\n\ts_endpgm\n.Lfunc_end0:\n"
    report = isacheck.check_asm(text, checks=checks)
    assert report.kernels == 1
    return report.findings


def messages(findings):
    return [f.message for f in findings]


MFMA = "v_mfma_f32_16x16x32_bf16 v[8:11], v[0:3], v[4:7], v[8:11]"


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        # inline-asm conversion feeding an MFMA (the mla-e2e-1 bug): VALU -> MFMA needs 2
        ("v_cvt_pk_bf16_f32 v0, v12, v13\n" + MFMA, "VALU result read by an MFMA: needs 2"),
        # MFMA result read by a VALU: 4-pass XDL needs 4 + 3 + 1 on gfx950
        (MFMA + "\nv_add_f32 v20, v8, v9", "read before it is written back: needs 8"),
        # mfma_scale_acc(wait=False) then a read: fp8 operands -> 8 passes -> 12
        (
            "v_mfma_scale_f32_16x16x128_f8f6f4 v[8:11], v[0:7], v[12:19], v[8:11], v20, v21\n"
            "v_mov_b32 v30, v8",
            "needs 12",
        ),
        # fp4 operands (cbsz / blgp 4) halve the passes
        (
            "v_mfma_scale_f32_16x16x128_f8f6f4 v[8:11], v[0:3], v[12:15], v[8:11], v20, v21 "
            "op_sel_hi:[0,0,0] cbsz:4 blgp:4\nv_mov_b32 v30, v8",
            "needs 8",
        ),
        # MFMA result as SrcA of the next MFMA
        (MFMA + "\nv_mfma_f32_16x16x32_bf16 v[12:15], v[8:11], v[4:7], 0", "SrcA: needs 8"),
        # two different MFMAs sharing an accumulator lose the forwarding path
        (
            MFMA + "\nv_mfma_f32_16x16x32_f16 v[8:11], v[0:3], v[4:7], v[8:11]",
            "SrcC: needs 6",
        ),
        # VALU overwriting an MFMA result (WAW) and an MFMA's SrcC (WAR)
        (MFMA + "\nv_mov_b32 v8, 0", "overwritten before it is written back: needs 8"),
        ("v_mfma_f32_16x16x32_bf16 v[24:27], v[0:3], v[4:7], v[8:11]\nv_mov_b32 v8, 0", "SrcC"),
        # EXEC written by a VALU before an MFMA
        ("v_cmpx_lt_f32_e32 vcc, v0, v1\n" + MFMA, "EXEC written by a VALU before an MFMA"),
        # DPP read of a VGPR written just before
        ("v_mov_b32 v1, v2\nv_add_f32_dpp v3, v1, v1 row_ror:4", "DPP read: needs 2"),
        # VALU-written VCC read by a VALU
        ("v_cmp_gt_f32_e32 vcc, v0, v1\nv_cndmask_b32_e32 v2, v3, v4, vcc", "VCC read by a VALU"),
        # trans result read by a non-trans VALU
        ("v_exp_f32_e32 v1, v0\nv_add_f32_e32 v2, v1, v1", "trans result"),
        # store data overwritten right after a 16-byte store
        ("global_store_dwordx4 v[0:1], v[4:7], off\nv_mov_b32_e32 v5, 0", "store data"),
        # M0 written by a SALU right before an LDS DMA
        ("s_mov_b32 m0, s2\nbuffer_load_dword v1, s[4:7], 0 offen lds", "M0 written"),
        # VALU-written SGPR as a VMEM operand
        ("v_readfirstlane_b32 s2, v0\nbuffer_load_dword v1, v2, s[4:7], s2 offen", "VMEM"),
        # lane select of a readlane written by a VALU
        ("v_readfirstlane_b32 s2, v0\nv_readlane_b32 s3, v1, s2", "lane select"),
    ],
)
def test_hazard_found(body, fragment):
    found = messages(check(body, ("hazard",)))
    assert any(fragment in m for m in found), found


@pytest.mark.parametrize(
    "body",
    [
        "v_cvt_pk_bf16_f32 v0, v12, v13\ns_nop 1\n" + MFMA,
        MFMA + "\ns_nop 7\nv_add_f32 v20, v8, v9",
        MFMA + "\n" + MFMA,  # same MFMA accumulating in place: forwarded
        MFMA + "\nv_mfma_f32_16x16x32_bf16 v[12:15], v[0:3], v[4:7], v[12:15]",  # independent
        "v_mov_b32 v1, v2\ns_nop 1\nv_add_f32_dpp v3, v1, v1 row_ror:4",
        "v_cmp_gt_f32_e32 vcc, v0, v1\ns_nop 1\nv_cndmask_b32_e32 v2, v3, v4, vcc",
        "global_store_dwordx4 v[0:1], v[4:7], off\ns_nop 1\nv_mov_b32_e32 v5, 0",
        "s_mov_b32 m0, s2\ns_nop 0\nbuffer_load_dword v1, s[4:7], 0 offen lds",
    ],
)
def test_hazard_clear(body):
    assert check(body, ("hazard",)) == []


def test_hazard_across_back_edge():
    body = (
        "s_mov_b32 s0, 4\n.LBB0_1:\nv_add_f32 v20, v8, v9\n"
        + MFMA
        + ("\ns_add_i32 s0, s0, -1\ns_cmp_lg_u32 s0, 0\ns_cbranch_scc1 .LBB0_1")
    )
    found = check(body, ("hazard",))
    assert len(found) == 1 and "needs 8 wait states, has 3" in found[0].message


def test_waitcnt():
    load = "global_load_dwordx2 v[4:5], v[0:1], off\nglobal_load_dword v6, v[2:3], off\n"
    assert check(load + "v_add_f32 v7, v4, v5", ("waitcnt",))
    assert check(load + "s_waitcnt vmcnt(1)\nv_add_f32 v7, v4, v5", ("waitcnt",)) == []
    found = check(load + "s_waitcnt vmcnt(1)\nv_add_f32 v7, v6, v6", ("waitcnt",))
    assert len(found) == 1 and "vmcnt(0)" in found[0].message
    # overwriting a register a load still writes
    assert check(load + "v_mov_b32 v6, 0", ("waitcnt",))
    # a later load to the same register lands after it (vmcnt is in order)
    assert check(load + "global_load_dword v6, v[2:3], off\ns_waitcnt vmcnt(0)", ("waitcnt",)) == []


def test_waitcnt_lgkm_out_of_order_with_smem():
    body = "s_load_dword s4, s[0:1], 0x0\nds_read_b32 v1, v0\ns_waitcnt lgkmcnt(1)\n"
    assert check(body + "v_add_f32 v2, v1, v1", ("waitcnt",))
    assert check(body + "s_waitcnt lgkmcnt(0)\nv_add_f32 v2, v1, v1", ("waitcnt",)) == []
    # without a scalar load in flight, LDS reads complete in order
    ds = "ds_read_b32 v1, v0\nds_read_b32 v2, v0 offset:4\ns_waitcnt lgkmcnt(1)\n"
    assert check(ds + "v_add_f32 v3, v1, v1", ("waitcnt",)) == []


def test_waitcnt_loop_carried():
    body = (
        "global_load_dword v1, v[2:3], off\n"
        ".LBB0_1:\ns_waitcnt vmcnt(0)\nv_add_f32 v4, v1, v1\n"
        "global_load_dword v1, v[2:3], off\ns_cbranch_scc1 .LBB0_1"
    )
    assert check(body, ("waitcnt",)) == []
    assert check(body.replace("s_waitcnt vmcnt(0)\n", ""), ("waitcnt",))


SPIN = (
    ".LBB0_1:\n{extra}global_load_dword v1, v[2:3], off{bits}\ns_waitcnt vmcnt(0)\n"
    "v_cmp_eq_u32_e32 vcc, 0, v1\ns_cbranch_vccnz .LBB0_1"
)


def test_spin():
    found = check(SPIN.format(extra="s_sleep 1\n", bits=""), ("spin",))
    assert [f.severity for f in found] == ["error"]
    # a device-coherent load (sc0 sc1) polls other agents' writes
    found = check(SPIN.format(extra="", bits=" sc0 sc1"), ("spin",))
    assert [f.severity for f in found] == ["error"]
    found = check(SPIN.format(extra="", bits=""), ("spin",))
    assert [f.severity for f in found] == ["review"]
    # a counted loop with loads that do not decide the exit
    counted = (
        "s_mov_b32 s0, 8\n.LBB0_1:\nglobal_load_dword v1, v[2:3], off\ns_waitcnt vmcnt(0)\n"
        "v_add_f32 v4, v1, v4\ns_add_i32 s0, s0, -1\ns_cmp_lg_u32 s0, 0\ns_cbranch_scc1 .LBB0_1"
    )
    assert check(counted, ("spin",)) == []
    # the SCC a loop branches on is redefined after a load-dependent s_and: not a spin
    masked = (
        "s_mov_b32 s0, 8\n.LBB0_1:\nglobal_load_dword v1, v[2:3], off\ns_waitcnt vmcnt(0)\n"
        "v_cmp_lt_i32_e64 s[2:3], -1, v1\ns_and_b64 vcc, vcc, s[2:3]\n"
        "s_add_i32 s0, s0, -1\ns_cmp_lg_u32 s0, 0\ns_cbranch_scc1 .LBB0_1"
    )
    assert check(masked, ("spin",)) == []
    # kernel arguments reloaded in a loop (scalar loads without glc) are not polling
    kernarg = (
        "s_mov_b32 s0, 0\n.LBB0_1:\ns_load_dword s4, s[0:1], 0x28\ns_waitcnt lgkmcnt(0)\n"
        "s_add_i32 s5, s5, 1\ns_cmp_lt_u32 s5, s4\ns_cbranch_scc1 .LBB0_1"
    )
    assert check(kernarg, ("spin",)) == []


def test_spin_through_readfirstlane_and_exec():
    body = (
        ".LBB0_1:\nglobal_atomic_add v1, v[2:3], v4, off sc0\ns_waitcnt vmcnt(0)\n"
        "v_readfirstlane_b32 s4, v1\ns_cmp_lt_u32 s4, 8\ns_cbranch_scc1 .LBB0_1"
    )
    assert [f.severity for f in check(body, ("spin",))] == ["error"]
    body = (
        "s_mov_b64 s[6:7], 0\n.LBB0_1:\nglobal_load_dword v1, v[2:3], off\n"
        "s_waitcnt vmcnt(0)\nv_cmp_ne_u32_e32 vcc, 0, v1\ns_or_b64 s[6:7], vcc, s[6:7]\n"
        "s_andn2_b64 exec, exec, s[6:7]\ns_cbranch_execnz .LBB0_1"
    )
    assert [f.severity for f in check(body, ("spin",))] == ["review"]


def test_objdump_listing():
    text = (
        "0000000000001900 <k>:\n"
        "\tglobal_load_dword v1, v[2:3], off                         // 000000001900: DC508000\n"
        "\ts_waitcnt vmcnt(0)                                        // 000000001908: BF8C0F70\n"
        "\tv_cmp_eq_u32_e32 vcc, 0, v1                               // 00000000190C: 7D940280\n"
        "\ts_cbranch_vccnz 65531                                     // 000000001910: BF87FFFB <k>\n"
        "\ts_endpgm                                                  // 000000001914: BF810000\n"
    )
    found = isacheck.check_asm(text, checks=("spin",), funcs={"k"}).findings
    assert [f.severity for f in found] == ["review"]
