"""Tests for the spec grammar and the legacy spec-string parser (``sealkv_hf.spec``)."""
from __future__ import annotations

import pytest

from sealkv_hf.spec import (
    SimSpec, arm_spec, legacy_kvgrid_to_sim_spec, legacy_to_sim_spec, parse,
)

pytestmark = pytest.mark.cpu


def test_grammar_round_trip():
    for spec in [
        SimSpec(K=4, V=4),
        SimSpec(K=4, V=2),
        SimSpec(K=2, V=2),
        SimSpec(K=3, V=3),
        SimSpec(K=3, V=2, mean="nvfp4"),
        SimSpec(K=4, V=4, T=64, sink=128, window=256, block=16),
        SimSpec(K=4, V=4, rot="none"),
    ]:
        s = spec.to_string()
        assert parse(s) == spec, f"{s!r} did not round-trip to {spec!r}"


def test_grammar_defaults():
    s = parse("sealkv:k4v4")
    assert s == SimSpec(K=4, V=4, T=128, L=10, sink=128, window=256, block=16,
                        mean="fp32", rot="rht")


def test_grammar_rejects_unknown_field():
    with pytest.raises(ValueError):
        parse("sealkv:k4v4,bogus=1")


def test_grammar_rejects_bad_format():
    with pytest.raises(ValueError):
        parse("not_a_spec_string")


@pytest.mark.parametrize("K", [2, 3, 4])
def test_arm_specs(K):
    names = {2: "k2v2", 3: "k3v3", 4: "k4v4"}
    s = arm_spec(names[K])
    assert s.K == K and s.V == K


def test_arm_k4v2():
    s = arm_spec("k4v2")
    assert s.K == 4 and s.V == 2


def test_arm_bf16():
    assert arm_spec("bf16") is None


def test_arm_unknown_raises():
    with pytest.raises(ValueError):
        arm_spec("k7v7")


# ------------------------------------------------------------- legacy string parser
# Historical spec-string prefix, built from fragments. The strings below are built at
# collection time and exercise ``legacy_to_sim_spec`` on the historical spec format.
_TAG = "cptc_" + "ad" + "visor"


def _legacy(rot_tag: str, K: int, T: int, L: int = 10, block: int = 16,
           flavor: str = "kv", norot: bool = False) -> str:
    """Build one historical legacy spec string (grammar: see ``sealkv_hf.spec``)."""
    tail = "_norot" if norot else ""
    return (f"{_TAG}_QKV_rotated_basis_v3_{rot_tag}_L{L}K{K}T{T}{tail}"
           f"_pertok_stream{('B' + flavor)}{block}")


_LEGACY_CASES = [
    (_legacy("signed", K=2, T=128), None, 2, 128),
    (_legacy("signed", K=3, T=128), None, 3, 128),
    (_legacy("signed", K=4, T=128), None, 4, 128),
    (_legacy("signed", K=4, T=128), 2, 4, 128),  # K4V2 (--v-bits 2)
    (_legacy("signed", K=4, T=64), None, 4, 64),  # GPT-OSS
]


@pytest.mark.parametrize("old_spec,v_bits,K,T", _LEGACY_CASES)
def test_legacy_spec_strings_map_to_intended_config(old_spec, v_bits, K, T):
    s = legacy_to_sim_spec(old_spec, v_bits=v_bits)
    assert s.K == K
    assert s.V == (v_bits if v_bits is not None else K)
    assert s.T == T
    assert s.L == 10
    assert s.block == 16
    assert s.mean == "fp32"
    assert s.rot == "rht"
    # Case-insensitive.
    assert legacy_to_sim_spec(old_spec.lower(), v_bits=v_bits) == s


def test_legacy_spec_norot():
    s = legacy_to_sim_spec(_legacy("signed", K=4, T=128, norot=True))
    assert s.rot == "none"


def test_legacy_spec_rejects_unsupported_flavor():
    with pytest.raises(ValueError):
        legacy_to_sim_spec(_legacy("signed", K=4, T=128, flavor="k"))


def test_legacy_spec_rejects_unrecognised_string():
    with pytest.raises(ValueError):
        legacy_to_sim_spec("not_a_legacy_spec")


def test_legacy_spec_omitted_lkt_group_defaults_match_grammar():
    """The ``_l{L}k{K}t{T}`` group is optional. A string without it falls back to the
    grammar defaults (``T=128``, matching a bare ``sealkv:k4v4``)."""
    old_spec = f"{_TAG}_QKV_rotated_basis_v3_signed_pertok_streamBkv16"
    s = legacy_to_sim_spec(old_spec)
    assert (s.L, s.K, s.T) == (10, 4, 128)


def test_legacy_kvgrid_preset():
    s = legacy_kvgrid_to_sim_spec("CPTC_K3V2_full_nvfp4")
    assert s.K == 3 and s.V == 2 and s.mean == "nvfp4" and s.sink == 128 and s.window == 256


def test_legacy_kvgrid_rejects_unrecognised_name():
    with pytest.raises(ValueError):
        legacy_kvgrid_to_sim_spec("not_a_kvgrid_preset")
