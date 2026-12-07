"""The tirx-rocm-wiki copy of the T.amdgcn coverage table matches the dialect's generator."""

from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parents[2] / "skills/tirx-rocm-wiki/references/tamdgcn-coverage.md"


def test_coverage_doc_is_generated():
    gen = pytest.importorskip("tvm_tirx.backend.rocm.gen_coverage")
    assert DOC.read_text() == gen.generate(), (
        "regenerate: python -m tvm_tirx.backend.rocm.gen_coverage > " + str(DOC)
    )
