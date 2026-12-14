"""Radeon-only cross-format, stream and graph regression tests."""
import importlib

import pytest
import torch

from sealkv.codebook import load_codebook
from sealkv.kernels import native_hip, radeon
from tests.reference.dense_attention import fp32_attn, relerr

pytestmark = [pytest.mark.gpu, pytest.mark.radeon,
              pytest.mark.skipif(not torch.version.hip, reason="requires native Radeon HIP")]


@pytest.mark.parametrize("arm", ["k4v4", "k4v2", "k2v2"])
def test_ragged_native_and_partial_merge(monkeypatch, arm):
    # Use a preexisting packed frame. The reference materializes the independent
    # codec's dequantized middle, then applies ordinary FP32 softmax attention.
    bench = importlib.import_module("sealkv.bench." + arm)
    data = {k: t[:, :1].contiguous() for k, t in bench.make_args(3, 1024).items()}
    cb = load_codebook().cuda()
    oracle = importlib.import_module("tests._builders" if arm == "k4v4" else "tests.test_kernel_" + arm)
    k, v = oracle.deq_middle(data, cb)
    buffers = [data[name] for name in ("kh", "vh", "kc", "ks", "vc", "vs", "kt", "vt", "mean")]
    slots = torch.tensor([0, 2, 1], dtype=torch.int32, device="cuda")[1:]
    lengths = torch.zeros(3, dtype=torch.int32, device="cuda")
    lengths[2] = 0
    for backend in ("hip", "hip-direct"):
        monkeypatch.setenv("SEALKV_RADEON_BACKEND", backend)
        for group in range(1, 9):
            q = bench.make_args(2, 416, seed=group)["q"][:, :group].contiguous()
            out = torch.empty_like(q)
            partial = torch.empty((2, group, 16, 128), device="cuda")
            lse = torch.empty((2, group, 16), device="cuda")
            for length in (127, 128, 129, 353, 354, 355, 383, 384, 385, 415, 416, 417, 1009):
                lengths[1] = length
                end = max(128, (length + 31) // 32 * 32 - 256)
                ring = (torch.arange(min(end, length), length, device="cuda") - 128) % 256
                keys = torch.cat((data["kh"][1:2, :, :length], k[1:2, :, :end-128],
                                  data["kt"][1:2, :, ring]), dim=2)
                values = torch.cat((data["vh"][1:2, :, :length], v[1:2, :, :end-128],
                                    data["vt"][1:2, :, ring]), dim=2)
                ref = fp32_attn(q[1:], keys, values, 128 ** -.5)
                radeon.decode(q, *buffers, cb, None, True, out, None, lengths, partial, lse, slots)
                assert torch.equal(out[0], torch.zeros_like(out[0]))
                assert relerr(out[1:], ref) < .005, (arm, group, length, backend)
                assert torch.isneginf(lse[0]).all() and torch.count_nonzero(partial[0]) == 0
            if group == 4:
                out.fill_(23)
                radeon.decode(q, *buffers, cb, None, True, out, None, lengths, partial, lse, slots, merge=False)
                assert (out == 23).all()
                merged = (partial[1] * lse[1].softmax(-1).unsqueeze(-1)).sum(-2)
                assert relerr(merged.unsqueeze(0), ref) < .005


def test_rotation_stream_and_graph(monkeypatch):
    from sealkv_vllm import rot_kernels as rot
    stream = torch.cuda.Stream()
    torch.manual_seed(1201)
    rows = torch.randn(97, 7, 129, device="cuda", dtype=torch.bfloat16)[:, :, :128]
    ref, out = torch.empty_like(rows), torch.empty_like(rows)
    monkeypatch.setenv("SEALKV_RADEON_BACKEND", "reference")
    rot.rot_rows(rows, ref)
    stream.wait_stream(torch.cuda.current_stream())
    monkeypatch.setenv("SEALKV_RADEON_BACKEND", "hip")
    with torch.cuda.stream(stream):
        rot.rot_rows(rows, out)
        assert torch.equal(out, ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            rot.rot_rows(rows, out, inverse=True)
        rows.neg_()
        graph.replay()
        monkeypatch.setenv("SEALKV_RADEON_BACKEND", "reference")
        rot.rot_rows(rows, ref, inverse=True)
        assert torch.equal(out, ref)
    torch.cuda.current_stream().wait_stream(stream)


def test_codebook_dtype_and_stride(monkeypatch):
    from sealkv.kernels import encoders
    # Public encoder wrappers cast the caller's floating LUT to FP16.
    rows = torch.randn(17, 128, device="cuda", dtype=torch.float16)
    padded = torch.empty(2048, device="cuda", dtype=torch.float32)
    cb = padded[::2]
    cb.copy_(load_codebook().cuda().float())
    for fn in (encoders.viterbi_encode, encoders.viterbi2_encode):
        monkeypatch.setenv("SEALKV_RADEON_BACKEND", "reference")
        old = fn(rows, cb)
        monkeypatch.setenv("SEALKV_RADEON_BACKEND", "hip")
        assert torch.equal(fn(rows, cb), old)


@pytest.mark.parametrize("name", ["x_rows", "base", "u", "mus"])
@pytest.mark.parametrize("fault", ["dtype", "shape", "stride", "too_small", "storage"])
def test_block_mean_residual_rejects_invalid_buffers(monkeypatch, name, fault):
    from sealkv.kernels import encoders

    monkeypatch.setenv("SEALKV_RADEON_BACKEND", "hip")
    # A regression must fail the test before the raw-pointer kernel can write past a buffer.
    monkeypatch.setattr(native_hip, "launch", lambda *args: pytest.fail("unexpected HIP launch"))
    buffers = {
        "x_rows": torch.empty(2, 32, 128, dtype=torch.bfloat16, device="cuda"),
        "base": torch.empty(2, 32, 128, dtype=torch.float32, device="cuda"),
        "u": torch.empty(2, 2, 128, dtype=torch.uint8, device="cuda"),
        "mus": torch.empty(2, 2, dtype=torch.bfloat16, device="cuda"),
    }
    t = buffers[name]
    if fault == "dtype":
        buffers[name] = t.new_empty(t.shape, dtype=torch.bfloat16 if name == "base" else torch.float32)
    elif fault == "shape":
        buffers[name] = t.flatten()
    elif fault == "stride":
        buffers[name] = t.new_empty((*t.shape, 2))[..., 0]
    elif fault == "too_small":
        buffers[name] = t[:, :-1].contiguous()
    else:
        # A view can keep its original metadata after its backing storage shrinks.
        view = t.new_empty((t.numel() + 1,))[1:].view_as(t)
        view.untyped_storage().resize_(t.nbytes)
        buffers[name] = view
    with pytest.raises(ValueError, match=name):
        encoders.block_mean_residual(nb=2, **buffers)


def test_block_mean_residual_prompt_slice(monkeypatch):
    from sealkv import codec
    from sealkv.kernels import encoders

    monkeypatch.setenv("SEALKV_RADEON_BACKEND", "hip")
    # Keep the prompt's group stride and a nonzero storage offset. Only the first 32 rows are read.
    x = torch.randn(2, 192, 128, device="cuda", dtype=torch.bfloat16)[:, 128:]
    base = x.new_empty((2, 32, 128), dtype=torch.float32)
    u = x.new_empty((2, 2, 128), dtype=torch.uint8)
    mus = x.new_empty((2, 2))
    encoders.block_mean_residual(x, 2, base, u, mus)
    blocks = x[:, :32].reshape(2, 2, 16, 128)
    expected_u, expected_mus, mean = codec.int4_block_mean(blocks)
    assert torch.equal(u, expected_u)
    assert torch.equal(mus, expected_mus)
    assert torch.equal(base, (blocks.float() - mean.unsqueeze(-2)).reshape_as(base))

    monkeypatch.setattr(native_hip, "launch", lambda *args: pytest.fail("unexpected HIP launch"))
    with pytest.raises(ValueError, match="x_rows"):
        encoders.block_mean_residual(x[:, ::2], 2, base, u, mus)
    with pytest.raises(ValueError, match="nb"):
        encoders.block_mean_residual(x, -1, base, u, mus)


def test_empty_seal_preserves_pool(monkeypatch):
    from sealkv.kernels import encoders
    from sealkv_vllm import backend, seal_kernels
    monkeypatch.setenv("SEALKV_RADEON_BACKEND", "hip")
    device = torch.device("cuda")
    pool = backend.SealKVPool(1, 1, 416, 1, 128, 4, device)
    b = pool.b
    slots = pool.ident[:0]
    for name in ("L", "s", "mid_kc", "mid_vc", "mid_ks", "mid_vs", "mid_mean"):
        b[name].fill_(11)
    pool.seal_all(slots, 0, backend._codebook(device))
    res = b["res"][:0].view(2, 1, 0, 1, 128)
    assert seal_kernels.seal_mean(b["ring_k"], b["ring_v"], b["L"], b["mid_mean"], res, slots, 0) is res
    x = torch.empty(1, 0, 128, device=device, dtype=torch.bfloat16)
    encoders.block_mean_residual(x, 0, x.float(), x.to(torch.uint8), x[..., 0])
    for name in ("L", "s", "mid_kc", "mid_vc", "mid_ks", "mid_vs", "mid_mean"):
        assert torch.all(b[name] == 11)


def test_pool_interoperability_and_middle_fields(monkeypatch):
    # The service imports its chosen pair of widths once per process.
    # The qualification driver runs this test in each of the three environments.
    from sealkv_vllm import backend
    device = torch.device("cuda")
    torch.manual_seed(1201)
    cb = backend._codebook(device)
    inputs = [torch.randn(1, 1024, 128, device=device, dtype=torch.bfloat16) for _ in range(2)]
    q = torch.randn(1, 4, 128, device=device, dtype=torch.bfloat16)
    outputs = {}
    stores = {}
    fields = ("sink_k", "sink_v", "mid_kc", "mid_ks", "mid_vc", "mid_vs", "ring_k", "ring_v", "mid_mean")
    for writer in ("reference", "hip"):
        monkeypatch.setenv("SEALKV_RADEON_BACKEND", writer)
        pool = backend.SealKVPool(1, 1, 1056, 1, 128, 4, device)
        pool.prefill_store(0, 0, *inputs, cb)
        buffers = [pool.b[name][0] for name in fields]
        stores[writer] = buffers
        def read():
            return radeon.decode(q, *buffers, cb, None, True, None, None, pool.b["L"], None, None, pool.ident)
        for reader in ("reference", "hip"):
            monkeypatch.setenv("SEALKV_RADEON_BACKEND", reader)
            outputs[writer, reader] = read()
    for a, b in zip(stores["reference"], stores["hip"]):
        assert torch.equal(a, b)
    for reader in ("reference", "hip"):
        assert torch.equal(outputs["reference", reader], outputs["hip", reader])
    baseline = outputs["hip", "hip"]
    assert relerr(baseline, outputs["hip", "reference"].float()) < .005
    for side, mean_range in (("k", slice(0,16)), ("v", slice(16,32))):
        for field, target in (("codes", pool.b["mid_" + side + "c"]), ("scales", pool.b["mid_" + side + "s"]),
                              ("mean", pool.b["mid_mean"][..., mean_range])):
            original = target.clone()
            if field == "scales":
                target.neg_()
            else:
                target.bitwise_not_()
            assert not torch.equal(baseline, read()), (side, field)
            target.copy_(original)
    assert torch.equal(baseline, read())


@pytest.mark.parametrize("arm", ["k4v4", "k4v2", "k2v2"])
@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("backend", ["hip", "reference"])
@pytest.mark.parametrize("case", ["key_residual", "value_residual", "sink_padding", "ring_padding"])
def test_grouped_block_means_and_tail(monkeypatch, arm, balanced, backend, case):
    from sealkv import codec

    monkeypatch.setenv("SEALKV_RADEON_BACKEND", backend)
    bench = importlib.import_module("sealkv.bench." + arm)
    oracle = importlib.import_module("tests._builders" if arm == "k4v4" else "tests.test_kernel_" + arm)
    a = {k: torch.zeros_like(t[:, :1].contiguous()) for k, t in bench.make_args(1, 416).items()}
    a["q"] = torch.zeros((1, 4, 128), device="cuda", dtype=torch.bfloat16)
    cb = load_codebook().cuda()
    u = torch.full((1, 1, 2, 128), 8, device="cuda", dtype=torch.uint8)
    ku, vu = u.clone(), u.clone()
    kscale = torch.ones((1, 1, 2), device="cuda", dtype=torch.bfloat16)
    vscale = kscale.clone()
    length = 416
    # All-zero and all-one bitstreams select the shipped codebook's entries 0 and 1023
    # for every dimension in both 2-bit layouts and in the 4-bit layout.
    if case == "key_residual":
        a["q"].copy_(torch.tensor([1., .5, 1.5, 2.], device="cuda").view(1, 4, 1))
        ku.fill_(14)
        kscale.fill_(16)
        a["kc"][:, :, 1::2].fill_(-1)
        a["ks"].fill_(1 / 32)
        a["vc"][:, :, 1::2].fill_(-1)
        a["vs"].fill_(1)
    elif case == "value_residual":
        # Equal softmax mass cancels the two opposite means. Only the small residual remains.
        vu[:, :, 0].fill_(14)
        vu[:, :, 1].fill_(2)
        vscale.fill_(16)
        a["vc"][:, :, 1::2].fill_(-1)
        a["vs"].fill_(1 / 32)
    else:
        length = 7 if case == "sink_padding" else 401
        a["vh"].fill_(1)
        a["vt"].fill_(1)
        tail = torch.arange(length, (length + 15) // 16 * 16, device="cuda")
        values = a["vh"] if length < 128 else a["vt"]
        indices = tail if length < 128 else (tail - 128) % 256
        values[:, :, indices[::2]] = float("nan")
        values[:, :, indices[1::2]] = float("inf")

    a["mean"] = codec.pack_mean_records(ku, vu, kscale, vscale)
    km, vm = oracle.deq_middle(a, cb)
    middle = max(128, (length + 31) // 32 * 32 - 256)
    ring = (torch.arange(min(middle, length), length, device="cuda") - 128) % 256
    keys = torch.cat((a["kh"][:, :, :length], km[:, :, :middle-128], a["kt"][:, :, ring]), dim=2)
    values = torch.cat((a["vh"][:, :, :length], vm[:, :, :middle-128], a["vt"][:, :, ring]), dim=2)
    expected = fp32_attn(a["q"], keys, values, 128 ** -.5)
    if case == "key_residual":
        assert expected[0, 0, 0] > 1.7
    if case == "value_residual":
        assert expected.abs().min() > .005
    buffers = [a[name] for name in ("kh", "vh", "kc", "ks", "vc", "vs", "kt", "vt", "mean")]
    actual = radeon.decode(a["q"], *buffers, cb, None, balanced, None, length, None, None, None, None)
    torch.testing.assert_close(actual.float(), expected, atol=5e-5, rtol=5e-3)
