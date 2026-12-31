"""CPU-only checks for mixed-length serving capacity."""
import json

import pytest

from efficiency.serving.slot_capacity import main, middle_pages, replay, slot_capacity
from sealkv.bits import SLOT_B, per_slot_bytes

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("kb,vb", SLOT_B)
def test_mixed_lengths_partition_reserved_bytes(kb, vb):
    report = slot_capacity([128, 1024, 4096], 4096, 5, kb, vb)
    full = per_slot_bytes(4096, kb, vb, 36, 8)
    assert report["reserved_bytes"] == 6 * full
    assert report["dummy_bytes"] == full
    assert report["idle_bytes"] == 2 * full
    # The shortest slot still holds 32 rows plus the guard rows. The other
    # two slots hold 640 and 3712 middle rows respectively, plus guards.
    assert report["active_slack_bytes"] == (3712 - 32 + 3712 - 640) * SLOT_B[kb, vb] * 36 * 8
    assert report["right_sized_bytes"] + report["active_slack_bytes"] == 3 * full


def test_rounding_and_idle_slots():
    # 416 is the last length that fits the minimum 32 middle rows.
    assert slot_capacity([1, 384], 416, 2, 4, 2)["active_slack_bytes"] == 0
    report = slot_capacity([416, 417], 417, 2, 4, 2, 1, 1)
    assert report["active_slack_bytes"] == 32 * 109
    assert report["idle_bytes"] == 0
    idle = slot_capacity([], 417, 2, 4, 2, 1, 1)
    assert idle["idle_bytes"] == 2 * report["dummy_bytes"]
    assert idle["active_slack_bytes"] == idle["right_sized_bytes"] == 0


@pytest.mark.parametrize("lengths,limit,count", [([0], 32, 1), ([33], 32, 1), ([1, 2], 32, 1), ([], 0, 2)])
def test_invalid_snapshots(lengths, limit, count):
    with pytest.raises(ValueError):
        slot_capacity(lengths, limit, count, 4, 4)


def test_cli_reports_all_serving_widths(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["slot_capacity", "--max-model-len", "4096",
                                     "--max-num-seqs", "2", "--lengths", "4096", "4096"])
    main()
    reports = json.loads(capsys.readouterr().out)
    assert set(reports) == {"k4v4", "k4v2", "k2v2"}
    for report in reports.values():
        assert report["active_slack_bytes"] == report["idle_bytes"] == 0
        assert report["right_sized_bytes"] == 2 * report["dummy_bytes"]


def test_trace_capture_and_replay(tmp_path):
    from types import SimpleNamespace

    from sealkv_vllm.length_trace import record_lengths

    prefix = tmp_path / "capture"
    # A prompt and a decode share a step. Request order differs from physical rows.
    batch = SimpleNamespace(req_id_to_index={"a": 1, "b": 0}, num_computed_tokens_cpu=[385, 0])
    record_lengths(prefix, batch, {"a": 128, "b": 1})
    batch.req_id_to_index = {"b": 0}
    batch.num_computed_tokens_cpu = [386]
    record_lengths(prefix, batch, {"b": 1})
    record_lengths(prefix, batch, {})
    trace, = tmp_path.glob("capture.*.jsonl")
    assert trace.read_text().splitlines() == ["[128,386]", "[387]"]
    with trace.open() as lines:
        report = replay(lines, 512, 2, 1, 1)
    assert (report["steps"], report["max_active"], report["peak_middle_pages"]) == (2, 2, 3)
    for (k, v), row in SLOT_B.items():
        width = report["widths"][f"k{k}v{v}"]
        dummy = per_slot_bytes(512, k, v, 1, 1)
        assert width["reserved_bytes"] == dummy * 3
        assert width["paged_peak_bytes"] == dummy + 2 * 384 * 512 + 3 * 32 * row
        assert width["paged_mean_bytes"] == dummy + 2 * 384 * 512 + 2.5 * 32 * row


@pytest.mark.parametrize("page", [32, 64, 128, 256])
def test_page_demand_covers_ahead_writes_and_prefill(page):
    assert middle_pages(1, page) == 1
    assert middle_pages(353 + page, page) == 1
    assert middle_pages(354 + page, page) == 2
    for length in range(1, 8193):
        allocated = middle_pages(length, page) * page
        exposed = max(0, (length + 31) // 32 * 32 - 384)
        prefill = max(0, (length - 353 + 15) // 16 * 16)
        assert allocated >= max(exposed, prefill)
        assert allocated - page < max(1, prefill)


def test_replay_budget_includes_dummy():
    report = replay(["[1024]", "[512,1024]"], 1024, 2, 1, 1, budget_mib=1)
    for (k, v) in SLOT_B:
        width = report["widths"][f"k{k}v{v}"]
        assert width["max_fixed_seqs_in_budget"] == 2**20 // per_slot_bytes(1024, k, v, 1, 1) - 1
        assert width["paged_peak_fits_budget"]
    large = replay(["[8192]"], 8192, 1, budget_mib=1)["widths"]["k4v4"]
    assert large["max_fixed_seqs_in_budget"] == 0
    assert not large["paged_peak_fits_budget"]


@pytest.mark.parametrize("bad", ["null", "[1.5]", "[true]", "[0]", "[1025]", "[1,2,3]", "bad"])
def test_trace_errors_identify_line(bad):
    with pytest.raises(ValueError, match="trace line 2"):
        replay(["[100]", bad], 1024, 2)


def test_replay_rejects_missing_trace_or_invalid_geometry():
    with pytest.raises(ValueError, match="empty trace"):
        replay([], 1024, 2)
    with pytest.raises(ValueError, match="page size"):
        replay(["[512]"], 1024, 2, page_tokens=48)
    with pytest.raises(ValueError, match="budget"):
        replay(["[512]"], 1024, 2, budget_mib=0)


def test_fixed_context_plan_is_maximal_for_each_width():
    budget = 2048
    report = replay(["[1000,4291]"], 8192, 8, budget_mib=budget)
    assert report["max_observed_length"] == 4291
    for k, v in SLOT_B:
        cap = report["widths"][f"k{k}v{v}"]["fixed_context_cap"]
        assert 0 < cap <= 8192
        assert 9 * per_slot_bytes(cap, k, v, 36, 8) <= budget * 2**20
        if cap < 8192:
            assert 9 * per_slot_bytes(cap + 1, k, v, 36, 8) > budget * 2**20
    assert replay(["[1]"], 8192, 8, budget_mib=1)["widths"]["k4v4"]["fixed_context_cap"] == 0
