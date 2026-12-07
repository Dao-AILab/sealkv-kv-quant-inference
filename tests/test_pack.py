"""CPU tests for sealkv.pack (K4 nibble packing) and the K2/V2 2-bit packers in codec2/codec3:
round trips and the exact bit positions each format contract promises."""
import pytest
import torch

from sealkv import codec2, codec3, pack

pytestmark = pytest.mark.cpu


def test_nibble_roundtrip():
    torch.manual_seed(0)
    sym = torch.randint(0, 16, (5, 3, 128), dtype=torch.uint8)
    words = pack.pack_nibbles_to_int32(sym)
    assert words.shape == (5, 3, 16) and words.dtype == torch.int32
    assert torch.equal(pack.unpack_int32_to_nibbles(words), sym)


def test_nibble_bit_positions():
    sym = torch.arange(128, dtype=torch.uint8).remainder(16).reshape(1, 128)
    words = pack.pack_nibbles_to_int32(sym)
    w = words.to(torch.int64) & 0xFFFFFFFF
    for d in range(128):
        nib = (w[0, d // 8] >> (4 * (d % 8))) & 0xF
        assert int(nib) == int(sym[0, d])


def test_k2_natural_pack_roundtrip():
    torch.manual_seed(1)
    sym = torch.randint(0, 4, (4, 128), dtype=torch.uint8)
    words = codec3.pack_k2(sym)
    assert words.shape == (4, 8) and words.dtype == torch.int32
    assert torch.equal(codec3.unpack_k2(words), sym)


def test_k2_natural_bit_positions():
    """symbol d -> word d // 16, bits 2 * (d % 16)."""
    sym = torch.arange(128, dtype=torch.uint8).remainder(4).reshape(1, 128)
    words = codec3.pack_k2(sym)
    w = words.to(torch.int64) & 0xFFFFFFFF
    for d in range(128):
        s = (w[0, d // 16] >> (2 * (d % 16))) & 0x3
        assert int(s) == int(sym[0, d])


def test_v2_storage_permutation_roundtrip():
    torch.manual_seed(2)
    sym = torch.randint(0, 4, (4, 128), dtype=torch.uint8)
    words = codec2.pack_v2(sym)
    assert words.shape == (4, 8) and words.dtype == torch.int32
    assert torch.equal(codec2.unpack_v2(words), sym)


def test_v2_storage_byte_perm_is_a_permutation():
    perm = codec2.storage_byte_perm()
    assert torch.equal(perm.sort().values, torch.arange(32))


def test_v2_k2_same_symbols_different_layout():
    """codec3.k2_from_v2_codes re-lays a V2 stream into K2 natural order carrying the SAME
    symbols (a cross-role invariant the codec relies on)."""
    torch.manual_seed(3)
    sym = torch.randint(0, 4, (6, 128), dtype=torch.uint8)
    vcodes = codec2.pack_v2(sym)
    kcodes_from_v = codec3.k2_from_v2_codes(vcodes)
    kcodes_direct = codec3.pack_k2(sym)
    assert torch.equal(kcodes_from_v, kcodes_direct)
