"""tools/rocm/rocmsim: synchronization bugs planted in small gfx950 kernels are reported, the
correct versions are clean, and values match the GPU where one is available."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ml_dtypes")
tvm_tirx = pytest.importorskip("tvm_tirx")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/rocm"))
import rocmsim  # noqa: E402

from tvm_tirx.script import tirx as T  # noqa: E402

TARGET = {"kind": "rocm", "mcpu": "gfx950"}


def _has_gfx950():
    try:
        return tvm_tirx.rocm(0).exist and tvm_tirx.rocm(0).compute_version == "9.5"
    except Exception:
        return False


def compile_sim(func):
    try:
        with rocmsim.capture():
            f = tvm_tirx.compile(func, target=TARGET)
    except Exception as exc:
        pytest.skip(f"cannot compile for gfx950: {exc}")
    return f


def checks(result):
    assert not result.incomplete, result.incomplete
    return sorted({f.check for f in result.findings})


# ----------------------------------------------------------------------------- DMA ring


def _dma_exchange(wait: bool, barrier: bool, wait_after_barrier: bool = False):
    """Two waves DMA their half of X into LDS, then each reads the other wave's half."""

    @T.function
    def func(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 128) as tx:
                S = T.alloc_tensor(ty_args=[T.Tensor((128,), "int32", scope="shared")])
                T.amdgcn.buffer_load_lds(
                    T.address_of(X[0]),
                    512,
                    T.address_of(S[(tx // 64) * 64]),
                    (tx % 64) * 4,
                    (tx // 64) * 256,
                    size=4,
                )
                if wait:
                    T.amdgcn.s_waitcnt(vmcnt=0)
                if barrier:
                    T.amdgcn.s_barrier()
                if wait_after_barrier:
                    T.amdgcn.s_waitcnt(vmcnt=0)
                Y[tx] = T.amdgcn.load(T.address_of(S[(tx + 64) % 128]), "int32")

    return func


def test_dma_exchange_clean():
    f = compile_sim(_dma_exchange(wait=True, barrier=True))
    x = np.arange(128, dtype=np.int32) * 7
    res = rocmsim.racecheck(f, x, np.zeros(128, np.int32))
    assert checks(res) == [], res.format()
    np.testing.assert_array_equal(res.memories["Y"].data.view(np.int32), np.roll(x, 64))


@pytest.mark.parametrize(
    "wait, barrier, after, fragment",
    [
        (True, False, False, "no barrier in between"),
        (False, True, False, "DMA has not completed"),
        (False, True, True, "DMA has not completed"),
    ],
)
def test_dma_exchange_races(wait, barrier, after, fragment):
    f = compile_sim(_dma_exchange(wait, barrier, after))
    res = rocmsim.racecheck(f, np.arange(128, dtype=np.int32), np.zeros(128, np.int32))
    races = [x.message for x in res.findings if x.check == "race"]
    assert any(fragment in m for m in races), res.format()


# ----------------------------------------------------------------------------- ds_write


def _write_read(barrier: bool, overwrite: bool = False):
    @T.function
    def func(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 128) as tx:
                S = T.alloc_tensor(ty_args=[T.Tensor((128,), "int32", scope="shared")])
                S[tx] = X[tx]
                if barrier:
                    T.amdgcn.s_barrier()
                Y[tx] = S[(tx + 64) % 128]
                if overwrite:
                    S[tx] = 0  # the other wave may not have read it yet

    return func


def test_lds_write_read():
    f = compile_sim(_write_read(barrier=True))
    x = np.arange(128, dtype=np.int32)
    res = rocmsim.racecheck(f, x, np.zeros(128, np.int32))
    assert checks(res) == [], res.format()
    np.testing.assert_array_equal(res.memories["Y"].data.view(np.int32), np.roll(x, 64))
    res = rocmsim.racecheck(compile_sim(_write_read(barrier=False)), x, np.zeros(128, np.int32))
    assert "race" in checks(res)
    res = rocmsim.racecheck(compile_sim(_write_read(True, True)), x, np.zeros(128, np.int32))
    assert any("overwrites LDS another wave read" in m.message for m in res.findings)


# ----------------------------------------------------------------------------- bounds, init


def test_out_of_bounds_and_buffer_clamp():
    @T.function
    def func(X: T.Tensor((64,), "int32"), Y: T.Tensor((128,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as tx:
                Y[tx] = T.amdgcn.buffer_load(T.address_of(X[0]), 128, tx * 4, ty="int32")
                Y[64 + tx] = T.amdgcn.load(T.address_of(X[tx + 32]), "int32")

    f = compile_sim(func)
    x = np.arange(64, dtype=np.int32) + 1
    res = rocmsim.racecheck(f, x, np.zeros(128, np.int32))
    oob = [m for m in res.findings if m.check == "oob"]
    assert len(oob) == 1 and "global buffer X" in oob[0].message, res.format()
    y = res.memories["Y"].data.view(np.int32)
    np.testing.assert_array_equal(y[:64], np.where(np.arange(64) < 32, x, 0))


def test_uninitialized_lds_read():
    @T.function
    def func(Y: T.Tensor((64,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as tx:
                S = T.alloc_tensor(ty_args=[T.Tensor((64,), "int32", scope="shared")])
                Y[tx] = S[tx]

    res = rocmsim.racecheck(compile_sim(func), np.zeros(64, np.int32))
    assert checks(res) == ["uninit"]


# ----------------------------------------------------------------------------- spin


def test_cross_workgroup_spin():
    @T.function
    def func(flag: T.Tensor((1,), "int32"), Y: T.Tensor((2,), "int32")):
        with T.launch_thread("blockIdx.x", 2) as bx:
            with T.launch_thread("threadIdx.x", 64) as tx:
                if bx == 0:
                    while T.amdgcn.load(T.address_of(flag[0]), "int32", scope="agent") == 0:
                        T.amdgcn.s_sleep(1)
                else:
                    T.amdgcn.store(T.address_of(flag[0]), 1, scope="agent")
                if tx == 0:
                    Y[bx] = 1

    res = rocmsim.racecheck(
        compile_sim(func), np.zeros(1, np.int32), np.zeros(2, np.int32), spin_limit=1000
    )
    assert "spin" in checks(res), res.format()


# ----------------------------------------------------------------------------- GPU parity


@pytest.mark.skipif(not _has_gfx950(), reason="needs a gfx950 GPU")
def test_parity_with_gpu():
    f = compile_sim(_dma_exchange(wait=True, barrier=True))
    dev = tvm_tirx.rocm(0)
    x = tvm_tirx.runtime.tensor(np.arange(128, dtype=np.int32) * 3, dev)
    y = tvm_tirx.runtime.tensor(np.zeros(128, np.int32), dev)
    p = rocmsim.parity(f, x, y)
    assert p.ok and p.tensors["Y"][:2] == (128, 0), p.format()


# ----------------------------------------------------------------------------- mutation


KT = 6


def _region_ring():
    """TIRx-lite LdsRing: two waves stream KT stages through a 2-slot ring of two regions;
    each wave DMAs half of every region and reads the half the other wave loaded."""
    txl = pytest.importorskip("tirx_kernels.tirx_lite")

    @txl.kernel()
    def ring_sum(X: txl.Tensor((KT * 256,), "int32"), out: txl.Tensor((128,), "int32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=128))
        w, lane = txl.wave_id(), txl.lane_id()
        slots = [
            {r: txl.alloc_tensor((128,), "int32", scope="shared") for r in "ab"} for _ in range(2)
        ]
        ring = txl.rocm.LdsRing(slots, regions=("a", "b"))
        acc = txl.alloc_local((1,), "int32")
        v = txl.alloc_local((1,), "int32")
        txl.tensor_store(acc, [0], txl.int32(0))

        def fill(stage, region):
            base = stage * 256 + (0 if region == "a" else 128) + w * 64
            txl.amdgcn.buffer_load_lds(
                X.ptr_to([0]),
                KT * 256 * 4,
                ring.slot(stage, region).ptr_to([w * 64]),
                lane * 4,
                base * 4,
                4,
            )
            ring.issued(stage, 1, region)

        def consume(buf):
            txl.tensor_store(v, [0], txl.amdgcn.load(buf.ptr_to([(1 - w) * 64 + lane]), "int32"))
            txl.tensor_store(acc, [0], acc[0] + v[0])

        for st in range(2):
            fill(st, "a")
            fill(st, "b")
        ring.sync((0, "a"))
        consume(ring.read(0, "a"))
        for k in range(KT):
            ring.sync((k, "b"))
            if k + 2 < KT:
                fill(k + 2, "a")
            consume(ring.read(k, "b"))
            if k + 1 < KT:
                ring.sync((k + 1, "a"))
                if k + 2 < KT:
                    fill(k + 2, "b")
                consume(ring.read(k + 1, "a"))
        txl.amdgcn.store(out.ptr_to([w * 64 + lane]), acc[0])

    return ring_sum


def test_ring_every_wait_and_barrier_is_needed():
    """Clean as written; dropping any single s_waitcnt or s_barrier is reported."""
    try:
        with rocmsim.capture():
            f = _region_ring().compile()
    except Exception as exc:
        pytest.skip(f"cannot compile for gfx950: {exc}")
    x = np.random.default_rng(0).integers(-1000, 1000, KT * 256).astype(np.int32)
    res = rocmsim.racecheck(f, x, np.zeros(128, np.int32))
    assert checks(res) == [], res.format()
    expect = x.reshape(KT, 2, 2, 64).sum(axis=(0, 1))[::-1].reshape(128)
    np.testing.assert_array_equal(res.memories["out"].data.view(np.int32), expect)
    points = res.sync_points["ring_sum_kernel"]
    assert len(points) >= 2 * KT
    missed = []
    for sid, kind, _ in points:
        bad = rocmsim.racecheck(f, x, np.zeros(128, np.int32), drop=[sid])
        if not any(m.check == "race" for m in bad.findings):
            missed.append((sid, kind))
    assert not missed, missed


def _pingpong(kt=3):
    """TIRx-lite PingPong: 8 waves in two groups; per step a memory phase writes the group's
    LDS buffer and a compute phase reads the slot of the next wave of the group."""
    txl = pytest.importorskip("tirx_kernels.tirx_lite")

    @txl.kernel()
    def pingpong(x: txl.Tensor((kt * 512,), "int32"), out: txl.Tensor((512,), "int32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=512))
        lane = txl.lane_id()
        pp = txl.rocm.PingPong(txl.wave_id(), num_waves=8)
        w = pp.wave_in_group()
        bufs = [txl.alloc_tensor((256,), "int32", scope="shared") for _ in range(2)]
        acc = txl.alloc_local((1,), "int32")
        v = txl.alloc_local((1,), "int32")
        txl.tensor_store(acc, [0], txl.int32(0))

        def program(group):
            with txl.serial(kt) as k:
                with pp.memory(lgkmcnt=0):
                    src = x.ptr_to([k * 512 + group * 256 + w * 64 + lane])
                    txl.tensor_store(v, [0], txl.amdgcn.load(src, "int32"))
                    txl.amdgcn.store(bufs[group].ptr_to([w * 64 + lane]), v[0])
                with pp.compute(lgkmcnt=0):
                    nxt = bufs[group].ptr_to([((w + 1) % 4) * 64 + lane])
                    txl.tensor_store(v, [0], txl.amdgcn.load(nxt, "int32"))
                    txl.tensor_store(acc, [0], acc[0] + v[0])
            txl.amdgcn.store(out.ptr_to([group * 256 + w * 64 + lane]), acc[0])

        pp.run(program)

    return pingpong


def test_pingpong_phase_barriers_are_needed():
    """Clean as written; dropping a phase barrier races. The lead / tail barriers only offset
    the groups (each group has its own buffer), so dropping one of them does not."""
    try:
        with rocmsim.capture():
            f = _pingpong().compile()
    except Exception as exc:
        pytest.skip(f"cannot compile for gfx950: {exc}")
    x = np.random.default_rng(0).integers(-1000, 1000, 3 * 512).astype(np.int32)
    res = rocmsim.racecheck(f, x, np.zeros(512, np.int32))
    assert checks(res) == [], res.format()
    expect = np.roll(x.reshape(3, 2, 4, 64).sum(axis=0), -1, axis=1).reshape(512)
    np.testing.assert_array_equal(res.memories["out"].data.view(np.int32), expect)
    racy = []
    for sid, kind, _ in res.sync_points["pingpong_kernel"]:
        if kind != "barrier":
            continue
        bad = rocmsim.racecheck(f, x, np.zeros(512, np.int32), drop=[sid])
        racy.append(any(m.check == "race" for m in bad.findings))
    assert racy == [True, True, False, False, True, True], racy


def test_removable_sync_points():
    """A doubled barrier: either one alone can go, not both; the ring needs all of its own."""

    @T.function
    def func(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 128) as tx:
                S = T.alloc_tensor(ty_args=[T.Tensor((128,), "int32", scope="shared")])
                S[tx] = X[tx]
                T.amdgcn.s_barrier()
                T.amdgcn.s_barrier()
                Y[tx] = S[(tx + 64) % 128]

    f = compile_sim(func)
    rep = rocmsim.removable(f, np.arange(128, dtype=np.int32), np.zeros(128, np.int32))
    (name,) = rep.points
    assert len(rep.single[name]) == 2 and len(rep.together[name]) == 1, rep.format()

    try:
        with rocmsim.capture():
            ring = _region_ring().compile()
    except Exception as exc:
        pytest.skip(f"cannot compile for gfx950: {exc}")
    x = np.random.default_rng(0).integers(-1000, 1000, KT * 256).astype(np.int32)
    rep = rocmsim.removable(ring, x, np.zeros(128, np.int32))
    assert rep.single == {"ring_sum_kernel": []} and rep.together == {"ring_sum_kernel": []}
