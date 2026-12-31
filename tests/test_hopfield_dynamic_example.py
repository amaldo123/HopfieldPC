"""Disk checkpoint and test-time read through the dynamic bank example."""

import runpy
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("write_source", ["forward", "settled"])
def test_example_resumes_exactly_and_reads_the_bank(
    tmp_path, monkeypatch, write_source
):
    monkeypatch.setattr(sys, "path", [str(EXAMPLES), *sys.path])
    example = runpy.run_path(str(EXAMPLES / "hopfield_dynamic_bank.py"))
    # The example asserts that the resumed run equals the uninterrupted one.
    direct, read, bank = example["run_example"](
        tmp_path / "checkpoint", write_source=write_source
    )
    assert 0 <= read <= 1 and direct > 0.5
    assert 2 <= int(bank.active_mask.sum()) <= 12
