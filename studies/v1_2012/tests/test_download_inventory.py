from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

spec = spec_from_file_location("download_check", Path(__file__).resolve().parents[1] / "tools" / "download_check.py")
check = module_from_spec(spec)
spec.loader.exec_module(check)


def test_access_and_transient_responses_remain_pending():
    codes = ["404", "401", "403", "500", "200", ""]
    gaps, pending = check.classify(list(enumerate(codes)), lambda code: code)
    assert gaps == [0]
    assert pending == [1, 2, 3, 4, 5]


def test_inventory_reconciles_holidays_orphan_markers_and_staged_files(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    dates = ["20261120", "20261123", "20261124", "20261125", "20261126", "20261127"]
    (tmp_path / "20261120.done").touch()
    (tmp_path / "20261123.done").touch()
    (tmp_path / "20261123.bin.zst").write_bytes(b"archived")
    (stage / "20261124.pcap.gz").touch()
    (stage / ".claim_20261125").mkdir()
    (stage / "20261127.pcap.gz").write_bytes(b"staged")
    held, closed, gaps, todo, details = check.iex_inventory(dates, tmp_path, stage, lambda day: "401")
    assert held == {"20261123", "20261127"} and closed == ["20261126"] and not gaps
    assert todo == ["20261120", "20261124", "20261125"] and details["blocked"]
    def recovered(day):
        return {"20261123": "200", "20261120": "404", "20261124": "403", "20261125": "200"}[day]
    _, _, gaps, pending, details = check.iex_inventory(dates, tmp_path, stage, recovered)
    assert gaps == ["20261120"] and pending == ["20261124", "20261125"]
    assert not details["blocked"] and details["access_denied_days"] == ["20261124"]
    def partial(day):
        return "200" if day == "20261125" else "401"
    *_, details = check.iex_inventory(dates, tmp_path, stage, partial)
    assert not details["blocked"] and details["fetchable_days"] == ["20261125"]
    assert details["control_status"] == "401"
