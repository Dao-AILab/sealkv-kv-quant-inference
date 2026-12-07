"""CPU tests for sealkv.codebook: the packaged table's shape/statistics, its pinned hash, and
that the clean-room build reproduces it bitwise."""
import hashlib
import json
import os

import pytest
import torch

from sealkv import codebook

pytestmark = pytest.mark.cpu

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def test_packaged_file_hash():
    raw = codebook._DATA_FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == codebook._SHA256


def test_packaged_table_shape_and_stats():
    cb = codebook.load_codebook()
    assert cb.numel() == 1024
    assert cb.dtype == torch.bfloat16
    uniq = torch.unique(cb)
    assert uniq.numel() == 127
    cbf = cb.to(torch.float32)
    assert abs(cbf.mean().item()) < 1e-6
    assert abs(cbf.std(unbiased=False).item() - 2.000764) < 1e-6
    assert cbf.min().item() == -6.75
    assert cbf.max().item() == 6.75
    assert (cb == torch.zeros((), dtype=torch.bfloat16)).any()


def test_build_codebook_matches_packaged_bitwise():
    assert torch.equal(codebook.build_codebook(), codebook.load_codebook())


def test_equals_reference_table():
    """The packaged table's digest matches the digest of the reference CPTC codebook
    (``CPTCQuantizer(L=10).decoded_states``). See tests/fixtures/README.md."""
    path = os.path.join(FIXTURES, "codebook_reference.json")
    with open(path) as f:
        rec = json.load(f)
    cb = codebook.load_codebook()
    raw = cb.view(torch.int16).numpy().tobytes()
    assert hashlib.sha256(raw).hexdigest() == rec["sha256_bf16_le"]


def test_env_override(tmp_path, monkeypatch):
    alt = tmp_path / "alt.bin"
    cb = codebook.load_codebook()
    alt.write_bytes(cb.view(torch.int16).numpy().tobytes())
    monkeypatch.setenv("SEALKV_CODEBOOK", str(alt))
    cb2 = codebook.load_codebook()
    assert torch.equal(cb, cb2)
