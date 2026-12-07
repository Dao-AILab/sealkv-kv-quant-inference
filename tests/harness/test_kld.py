"""CPU checks for the KL-divergence harness: ``KLDStats`` math, chunking and scoring arithmetic,
bits/value accounting and arm construction. No GPU, model weights or ``transformers`` needed.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
import torch

from benchmarks.kld import arms as arms_mod
from benchmarks.kld import fetch_wikitext2
from benchmarks.kld import harness as H
from sealkv_hf.ablation_codecs import bits_per_value
from sealkv_hf.spec import legacy_kvgrid_to_sim_spec

pytestmark = pytest.mark.cpu


def test_kldstats_matches_direct_numpy():
    """``KLDStats.update``/``report`` on synthetic logits equals a direct NumPy computation
    of KL(P_ref || P_quant), mean and SE, and same-top-1 percentage."""
    g = torch.Generator().manual_seed(0)
    T, V = 37, 11
    logits_ref = torch.randn(T, V, generator=g)
    logits_q = logits_ref + 0.3 * torch.randn(T, V, generator=g)
    logp_ref = torch.log_softmax(logits_ref, dim=-1)
    logp_q = torch.log_softmax(logits_q, dim=-1)
    targets = torch.randint(0, V, (T,), generator=g)

    stats = H.KLDStats()
    stats.update(logp_ref, logp_q, targets)
    got = stats.report()

    p_ref = logp_ref.exp().numpy()
    lr = logp_ref.numpy()
    lq = logp_q.numpy()
    kld = (p_ref * (lr - lq)).sum(axis=-1)
    want_mean = float(kld.mean())
    want_se = float(kld.std(ddof=1) / math.sqrt(T))
    same_top1 = float((lr.argmax(-1) == lq.argmax(-1)).mean() * 100)

    # float32 tensor arithmetic (torch) vs. this test's own numpy recomputation can differ in
    # summation order at the last couple of significant digits; 1e-6 relative is tight enough
    # to catch a real formula bug while not chasing float32 rounding noise.
    assert got["tokens_scored"] == T
    assert got["mean_kld"] == pytest.approx(want_mean, rel=1e-6)
    assert got["se_kld"] == pytest.approx(want_se, rel=1e-6)
    assert got["same_top1_pct"] == pytest.approx(same_top1, rel=1e-6)
    # perplexity: exp(mean NLL) of the reference pass at its own targets, computed directly
    nll_ref = -lr[np.arange(T), targets.numpy()].mean()
    assert got["ppl_ref"] == pytest.approx(math.exp(nll_ref), rel=1e-6)


def test_kldstats_accumulates_across_chunks():
    """Two ``update`` calls (two chunks) pool into one set of statistics, matching a single
    call on the concatenation."""
    g = torch.Generator().manual_seed(1)
    chunks = []
    for _ in range(2):
        logp_ref = torch.log_softmax(torch.randn(5, 4, generator=g), dim=-1)
        logp_q = torch.log_softmax(torch.randn(5, 4, generator=g), dim=-1)
        targets = torch.randint(0, 4, (5,), generator=g)
        chunks.append((logp_ref, logp_q, targets))

    incremental = H.KLDStats()
    for lr, lq, t in chunks:
        incremental.update(lr, lq, t)

    pooled = H.KLDStats()
    pooled.update(torch.cat([c[0] for c in chunks]), torch.cat([c[1] for c in chunks]),
                 torch.cat([c[2] for c in chunks]))

    assert incremental.report()["mean_kld"] == pytest.approx(pooled.report()["mean_kld"], rel=1e-6)
    assert incremental.report()["tokens_scored"] == pooled.report()["tokens_scored"] == 10


# ============================================================================= chunking / schedule
def test_scored_positions_65504_over_32_chunks():
    """Protocol: n_ctx=4096, second half scored, 32 chunks -> 65,504 total."""
    first, last, n_scored = H.scored_positions(4096)
    assert (first, last) == (2048, 4094)
    assert n_scored == 2047
    assert n_scored * 32 == 65504


@pytest.mark.parametrize("n_ctx", [512, 4096])
def test_piece_schedule_covers_every_position_once(n_ctx):
    """The 16-token piece schedule tiles ``[0, n_ctx)`` with no gap or overlap -- the
    property that makes the reference and quantized passes' chunking identical."""
    starts = H.piece_schedule(n_ctx, piece=16)
    covered = set()
    for s in starts:
        covered.update(range(s, min(s + 16, n_ctx)))
    assert covered == set(range(n_ctx))
    assert len(starts) == n_ctx // 16


def test_load_wikitext2_tokens_chunking(tmp_path):
    """``load_wikitext2_tokens`` slices a corpus into non-overlapping ``n_ctx``-token chunks,
    BOS-prepended, honouring ``n_chunks``, on a tiny synthetic tokenizer (no HF download)."""
    text_path = tmp_path / "wiki.test.raw"
    text_path.write_text("hello world " * 200)

    class _Enc:
        def __init__(self, ids):
            self.input_ids = torch.tensor([ids])

    class _TinyTokenizer:
        bos_token_id = 999

        def __call__(self, text, return_tensors=None):
            # one token per character (deterministic, no vocabulary needed)
            return _Enc([ord(c) % 50 for c in text])

    tok = _TinyTokenizer()
    n_chars = len("hello world " * 200)
    chunks = H.load_wikitext2_tokens(tok, str(text_path), n_ctx=10, n_chunks=None)
    body = 10 - 1   # BOS eats one slot
    assert len(chunks) == n_chars // body
    for c in chunks:
        assert c.numel() == 10
        assert int(c[0]) == 999   # BOS prepended

    limited = H.load_wikitext2_tokens(tok, str(text_path), n_ctx=10, n_chunks=3)
    assert len(limited) == 3


def test_datasets_json_wikitext2_entry_matches_fetch_wikitext2_expectations():
    """``fetch_wikitext2.py`` reads ``datasets.json``'s ``wikitext2`` entry directly; this
    checks the entry has every field that script's ``fetch()``/``verify_only()`` use, that
    the URL template accepts the pinned commit, and that the pinned hashes are well-formed
    SHA-256 hex digests (64 hex chars) -- a schema/plumbing check, not a network call."""
    entry = fetch_wikitext2._load_entry()
    for key in ("url", "commit", "archive_member", "zip_sha256", "file_sha256", "extract_to"):
        assert entry.get(key), f"datasets.json wikitext2 entry missing {key!r}"
    assert "{commit}" in entry["url"]
    url = entry["url"].format(commit=entry["commit"])
    assert entry["commit"] in url and "{" not in url
    for h in (entry["zip_sha256"], entry["file_sha256"]):
        assert len(h) == 64 and all(c in "0123456789abcdef" for c in h.lower())
    assert entry["extract_to"] == "wikitext2/wiki.test.raw"


def test_fetch_wikitext2_verify_only_accepts_matching_hash_no_network(tmp_path):
    """``--verify-only`` checks a file already on disk against the pinned hash with no
    network access, and rejects one that does not match. ``_load_entry()`` re-reads
    ``datasets.json`` fresh each call, so mutating this test's own copy of the entry cannot
    leak into any other test."""
    entry = dict(fetch_wikitext2._load_entry())
    content = b"not the real corpus, just needs to hash-mismatch predictably"
    bad = tmp_path / entry["extract_to"]
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(content)
    assert fetch_wikitext2.verify_only(str(tmp_path), entry) == 1   # pinned hash != this content

    entry["file_sha256"] = hashlib.sha256(content).hexdigest()
    assert fetch_wikitext2.verify_only(str(tmp_path), entry) == 0   # now matches the patched pin


def test_load_wikitext2_tokens_raises_on_too_short_corpus(tmp_path):
    text_path = tmp_path / "tiny.raw"
    text_path.write_text("hi")

    class _Enc:
        def __init__(self, ids):
            self.input_ids = torch.tensor([ids])

    class _TinyTokenizer:
        bos_token_id = None

        def __call__(self, text, return_tensors=None):
            return _Enc([1, 2])

    with pytest.raises(ValueError):
        H.load_wikitext2_tokens(_TinyTokenizer(), str(text_path), n_ctx=4096, n_chunks=None)


# ============================================================================= bits/value accounting
@pytest.mark.parametrize("bits,expected", [(4, 5.125), (3, 4.125), (2, 3.125)])
def test_bf16_mean_bits_per_value(bits, expected):
    """BF16 block-mean accounting: K + 0.125 (per-token scale) + 1.0 (a 16-bit mean amortized
    over a 16-token block), giving 5.125 / 4.125 / 3.125 at K = 4 / 3 / 2."""
    assert bits_per_value(bits, block_mean=True, mean_fmt="bf16") == pytest.approx(expected)


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
def test_no_block_mean_bits_per_value_is_b_plus_eighth(bits):
    """Without a block mean, the cost is bits + 0.125 (the per-token BF16 scale, 16 bits over
    128 channels). The sink only changes which tokens are quantized, not this cost."""
    assert bits_per_value(bits, block_mean=False) == pytest.approx(bits + 0.125)


def test_nvfp4_and_nvfp8_mean_overheads():
    assert bits_per_value(4, block_mean=True, mean_fmt="nvfp4") == pytest.approx(4 + 0.125 + 4.5 / 16)
    assert bits_per_value(4, block_mean=True, mean_fmt="nvfp8") == pytest.approx(4 + 0.125 + 8.0 / 16)


def test_unknown_mean_format_rejected():
    with pytest.raises(ValueError):
        bits_per_value(4, block_mean=True, mean_fmt="fp8_e5m2")


@pytest.mark.parametrize("preset", sorted(arms_mod.PRESETS))
def test_every_preset_arm_has_a_name_and_positive_bits(preset):
    for arm in arms_mod.arms_for(preset):
        assert arm.name
        assert arm.bits > 0
        assert arm.preset == preset


def test_exact_arm_eff_bits_4_383():
    """The served codec's accounting is 4.383 bits/value: 4 code bits, plus 1 bf16 residual
    scale over 128 channels, plus 1 INT4 block mean with 1 bf16 scale over a 16 x 128 block."""
    assert arms_mod.EXACT_EFF_BITS_K4 == pytest.approx(4.383, abs=5e-4)


def test_kvgrid_arms_resolve_per_role_widths():
    """Every ``kvgrid`` arm resolves K and V independently in {2, 3, 4}. (2,2) and (4,4) are
    excluded, but K3V3 is a symmetric cell that is allowed, so at least one cell must have
    K != V."""
    specs = [legacy_kvgrid_to_sim_spec(arm.name) for arm in arms_mod.arms_for("kvgrid")]
    for spec in specs:
        assert spec.K in (2, 3, 4) and spec.V in (2, 3, 4)
        assert (spec.K, spec.V) not in {(2, 2), (4, 4)}
    assert any(spec.K != spec.V for spec in specs)


# ============================================================================= arm construction (CPU)
@pytest.mark.parametrize("preset,arm_name", [
    ("widths", "CPTC_K4V4_full_nvfp4"),
    ("widths", "sealkv_exact_k4"),
    ("kvgrid", "CPTC_K4V2_full_nvfp4"),
    ("components", "CPTC_K4V4_RHT_fp32mean"),
    ("components", "INT2_noRHT_fp32mean"),
])
def test_arm_instantiate_round_trips_one_block_on_cpu(preset, arm_name):
    """Every arm's ``quant_block_fn`` runs on a small CPU tensor of the right shape
    (1 batch, 2 heads, 16-token block, 128 channels) without error, preserving shape and
    dtype -- this is what the harness's ``install_swbms_streaming`` calls on every sealed
    block."""
    arm = next(a for a in arms_mod.arms_for(preset) if a.name == arm_name)
    fn, rotation = arm.instantiate()
    g = torch.Generator().manual_seed(0)
    block = torch.randn(1, 2, 16, 128, generator=g, dtype=torch.float32)
    for role in ("K", "V"):
        out = fn(block, role, 0)
        assert out.shape == block.shape
        assert out.dtype == block.dtype
        assert torch.isfinite(out).all()
    assert rotation is not None


# ============================================================================= structural checks
# These do not check a measured value against a printed number. They check that the shipped
# reference JSONs exist, share the right schema and scored-position count, and show the
# qualitative orderings that hold regardless of sampling noise.
