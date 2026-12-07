"""Strict environment-variable parsing: ``sealkv.kernels._env.flag``, ``check_reduce_wide``,
and the encoder's ``SEALKV_ENC_CTX``/``SEALKV_ENC2_CTX`` validation via
``sealkv.kernels.encoders.parse_ctx_env``. All of this is pure Python, so the file runs
without a GPU.
"""
from __future__ import annotations

import pytest

from sealkv.kernels import _env

pytestmark = pytest.mark.cpu


# ------------------------------------------------------------------------------------- flag()
def test_flag_default_when_unset(monkeypatch):
    monkeypatch.delenv("SEALKV_TEST_FLAG", raising=False)
    assert _env.flag("SEALKV_TEST_FLAG", True) is True
    assert _env.flag("SEALKV_TEST_FLAG", False) is False


@pytest.mark.parametrize("value", ["1", "true", "True", "TRUE", "yes", "Yes", "on", "ON"])
def test_flag_true_values(monkeypatch, value):
    monkeypatch.setenv("SEALKV_TEST_FLAG", value)
    assert _env.flag("SEALKV_TEST_FLAG", False) is True


@pytest.mark.parametrize("value", ["", "0", "false", "False", "FALSE", "no", "No", "off", "OFF"])
def test_flag_false_values(monkeypatch, value):
    monkeypatch.setenv("SEALKV_TEST_FLAG", value)
    assert _env.flag("SEALKV_TEST_FLAG", True) is False


@pytest.mark.parametrize("value", ["2", "y", "n", "maybe", "-1", "truex"])
def test_flag_rejects_other_strings(monkeypatch, value):
    monkeypatch.setenv("SEALKV_TEST_FLAG", value)
    with pytest.raises(ValueError, match="SEALKV_TEST_FLAG"):
        _env.flag("SEALKV_TEST_FLAG", False)


@pytest.mark.parametrize("value", ["TRUE ", " true", "\ttrue\n"])
def test_flag_strips_whitespace_before_matching(monkeypatch, value):
    monkeypatch.setenv("SEALKV_TEST_FLAG", value)
    assert _env.flag("SEALKV_TEST_FLAG", False) is True


def test_flag_names_the_variable_in_the_error(monkeypatch):
    monkeypatch.setenv("SEALKV_TEST_FLAG", "2")
    with pytest.raises(ValueError) as exc:
        _env.flag("SEALKV_TEST_FLAG", False)
    assert "SEALKV_TEST_FLAG" in str(exc.value)
    assert "2" in str(exc.value)


def test_sealkv_vllm_env_flag_is_the_same_function():
    """``sealkv_vllm._env.flag`` is this same function. Skipped when the plugin is not
    importable."""
    sealkv_vllm_env = pytest.importorskip("sealkv_vllm._env")
    assert sealkv_vllm_env.flag is _env.flag


# --------------------------------------------------------------------- check_reduce_wide()
def test_check_reduce_wide_accepts_unset_and_valid(monkeypatch):
    monkeypatch.delenv("SEALKV_REDUCE_WIDE", raising=False)
    _env.check_reduce_wide()  # must not raise
    for value in ("0", "1"):
        monkeypatch.setenv("SEALKV_REDUCE_WIDE", value)
        _env.check_reduce_wide()  # must not raise


@pytest.mark.parametrize("value", ["true", "on", "yes", "", "2", "TRUE", "false"])
def test_check_reduce_wide_rejects_values_atoi_would_silently_misparse(monkeypatch, value):
    """``std::atoi`` reads each of these values as 0 (OFF), so the launcher would silently
    keep the one-warp merge. This check rejects them instead."""
    monkeypatch.setenv("SEALKV_REDUCE_WIDE", value)
    with pytest.raises(ValueError, match="SEALKV_REDUCE_WIDE"):
        _env.check_reduce_wide()


# ------------------------------------------------------- encoder SEALKV_ENC_CTX/SEALKV_ENC2_CTX
def test_enc_ctx_rejects_untested_two_pass_values(monkeypatch):
    """The Python wrapper accepts only tested ``SEALKV_ENC_CTX`` values. The untested narrowed
    two-pass values 48 and 32 raise ``ValueError`` here. ``tests/test_encoders.py`` checks the
    compiled launcher on a GPU."""
    encoders = pytest.importorskip("sealkv.kernels.encoders")
    for bad in (48, 32):
        monkeypatch.setenv("SEALKV_ENC_CTX", str(bad))
        with pytest.raises(ValueError, match="SEALKV_ENC_CTX"):
            encoders.parse_ctx_env("SEALKV_ENC_CTX", 4, 64)
    for good in (64, -32, -40, -48, -64):
        monkeypatch.setenv("SEALKV_ENC_CTX", str(good))
        assert encoders.parse_ctx_env("SEALKV_ENC_CTX", 4, 64) == good
    monkeypatch.delenv("SEALKV_ENC_CTX", raising=False)
    assert encoders.parse_ctx_env("SEALKV_ENC_CTX", 4, 64) == 64


def test_enc2_ctx_rejects_values_the_2bit_kernel_never_accepted(monkeypatch):
    """The K2 kernel has no narrowed two-pass variant to reject (only ``ctx=64`` exact, or a
    one-pass ``-E`` in ``{32, 48, 64, 96}``), so every OTHER integer -- including one that is a
    valid K4 one-pass value but not a K2 one -- must raise here too."""
    encoders = pytest.importorskip("sealkv.kernels.encoders")
    for bad in (-40, 48, 32, 100):
        monkeypatch.setenv("SEALKV_ENC2_CTX", str(bad))
        with pytest.raises(ValueError, match="SEALKV_ENC2_CTX"):
            encoders.parse_ctx_env("SEALKV_ENC2_CTX", 2, 64)
    for good in (64, -32, -48, -64, -96):
        monkeypatch.setenv("SEALKV_ENC2_CTX", str(good))
        assert encoders.parse_ctx_env("SEALKV_ENC2_CTX", 2, 64) == good


def test_enc_ctx_rejects_non_integer_values(monkeypatch):
    encoders = pytest.importorskip("sealkv.kernels.encoders")
    monkeypatch.setenv("SEALKV_ENC_CTX", "sixty-four")
    with pytest.raises(ValueError, match="SEALKV_ENC_CTX"):
        encoders.parse_ctx_env("SEALKV_ENC_CTX", 4, 64)
