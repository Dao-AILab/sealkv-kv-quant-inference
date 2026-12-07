"""CPU tests for ``sealkv.bits``: bit rate, byte accounting, and the per-slot memory formula."""
import pytest

from sealkv import bits

pytestmark = pytest.mark.cpu


def test_rate_bits_equation5():
    assert bits.rate_bits(4) == pytest.approx(4.40625, abs=1e-9)
    assert bits.rate_bits(3) == pytest.approx(3.40625, abs=1e-9)
    assert bits.rate_bits(2) == pytest.approx(2.40625, abs=1e-9)


def test_gptoss_accounting_constant():
    """A head dim of 64 gives 4.515625 bits/value. This is a hand computation, not a call to
    ``rate_bits(..., D=64)``, because the ``pi`` padding term is defined for the D=128 record
    layout and is not proportional to D."""
    value = 4 + 16 / 64 + (64 * 4 + 16) / (16 * 64)
    assert value == pytest.approx(4.515625, abs=1e-9)
    assert round(value, 2) == 4.52


def test_bytes_per_token_head():
    assert bits.bytes_per_token_head(4, 4) == 141
    assert bits.bytes_per_token_head(4, 2) == 109
    assert bits.bytes_per_token_head(2, 2) == 77
    assert bits.bytes_per_token_head(3, 3) == 109   # K3V3 gives the same size as K4V2
    assert bits.SLOT_B == {(4, 4): 141, (4, 2): 109, (2, 2): 77}


def test_bits_per_value_known_values():
    assert 8 * 141 / 256 == pytest.approx(4.40625, abs=1e-9)
    assert 8 * 109 / 256 == pytest.approx(3.40625, abs=1e-9)
    assert 8 * 77 / 256 == pytest.approx(2.40625, abs=1e-9)


def test_memory_reduction_headline_numbers():
    assert round(bits.BF16_BYTES / 141, 2) == 3.63     # K4V4 bytes vs BF16
    assert round(bits.BF16_BYTES / 109, 2) == 4.70      # K4V2 bytes vs BF16
    assert round(bits.BF16_BYTES / 77, 2) == 6.65       # K2V2 bytes vs BF16
    assert round(1 - 77 / 141, 2) == 0.45               # K2V2 bytes vs K4V4


def test_mean_record_layout():
    """132 content bytes (kmu[16] + vmu[16] + mus[1] words) + 12 pad bytes = 144 B; the pad
    contributes pi = 12*8 / (2 roles * 128 channels) = 0.375 bits/channel/role."""
    content_words = 16 + 16 + 1
    assert content_words * 4 == 132
    total_bytes = 144
    pad_bytes = total_bytes - content_words * 4
    assert pad_bytes == 12
    pi = pad_bytes * 8 / (2 * 128)
    assert pi == pytest.approx(0.375, abs=1e-12)
    assert bits.rate_bits(4, pi=pi) == pytest.approx(4.40625, abs=1e-9)


def test_per_slot_bytes_matches_wrapper_formula():
    def wrapper_formula(mml, kb, vb, nL=36, nkh=8, D=128):
        SM = max(32, ((mml - 384 + 31) // 32) * 32) + 32
        kw, vw = 128 * kb // 32, 128 * vb // 32
        return nL * nkh * (SM * (kw + vw) * 4 + 2 * 2 * SM + (SM // 16) * 36 * 4 + 2 * 2 * 384 * D)

    for mml in (384, 512, 1000, 4096, 16384, 32768, 65536, 100_000):
        for kb, vb in ((4, 4), (4, 2), (2, 2)):
            assert bits.per_slot_bytes(mml, kb, vb, 36, 8) == wrapper_formula(mml, kb, vb)
