"""CPU-only checks for mixed-length serving capacity."""
import json

import pytest

from efficiency.serving.slot_capacity import main, slot_capacity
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
