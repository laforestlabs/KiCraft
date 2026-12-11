import json
import os

import pytest

from kicraft.cli import triage


@pytest.mark.parametrize("pointer", ["current", "null", "missing", "archived", "symlink", "traversal"])
def test_triage_uses_only_current_erc_report(tmp_path, capsys, pointer):
    generated = tmp_path / "generated" / "BOARD"
    generated.mkdir(parents=True)
    old = generated / "BOARD_erc.rpt"
    old.write_text(json.dumps({"sheets": [{"violations": []}]}))
    fresh = generated / "BOARD.fresh_erc.rpt"
    fresh.write_text(json.dumps({"sheets": [{"violations": [
        {"severity": "error", "description": "current failure"}
    ]}]}))
    archived = generated / ".experiments" / "runs" / "old"
    archived.mkdir(parents=True)
    (archived / "archived_erc.rpt").write_text(fresh.read_text())
    (archived / "synthesis_check.json").write_text(json.dumps({
        "checks": [{"name": "9.12 ERC", "report_path": old.name}]
    }))
    (generated / "alias_erc.rpt").symlink_to(archived / "archived_erc.rpt")
    metadata = tmp_path / ".kicraft"
    metadata.mkdir()
    recorded = {
        "current": fresh.name, "null": None, "missing": "missing_erc.rpt",
        "archived": "archived_erc.rpt", "symlink": "alias_erc.rpt",
        "traversal": ".experiments/runs/old/archived_erc.rpt",
    }[pointer]
    (metadata / "synthesis_check.json").write_text(json.dumps({
        "checks": [{"name": "9.12 ERC", "report_path": recorded}]
    }))

    assert triage.main(["run", str(tmp_path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["erc"]
    if pointer == "current":
        assert result["path"] == str(fresh)
        assert [e["description"] for e in result["errors"]] == ["current failure"]
    else:
        assert result == {"present": False}


def test_triage_reports_current_pre_emission_check_without_reusing_old_erc(tmp_path, capsys):
    generated = tmp_path / "generated" / "BOARD"
    generated.mkdir(parents=True)
    (generated / "BOARD.kicad_sch").touch()
    old = generated / "BOARD_erc.rpt"
    old.write_text(json.dumps({"sheets": [{"violations": []}]}))
    os.utime(old, (100, 100))
    (tmp_path / "provenance.jsonl").write_text(json.dumps({
        "kind": "build_start", "ts": "1970-01-01T00:03:20+00:00",
    }) + "\n" + json.dumps({"kind": "build_done", "rc": 5}) + "\n")
    check = {"status": "failed", "checks": [{"name": "Synthesis input", "ok": False}]}
    metadata = tmp_path / ".kicraft"
    metadata.mkdir()
    path = metadata / "synthesis_check.json"
    path.write_text(json.dumps(check))
    os.utime(path, (201, 201))
    assert triage.main(["run", str(tmp_path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["synthesis_check"] == check
    assert data["erc"] == {"present": False}
    assert data["verdict"] == "build_done rc=5"
