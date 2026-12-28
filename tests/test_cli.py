import json

from olistsales.__main__ import main
from olistsales.config import REPORTS


def test_summary_without_results_is_graceful(tmp_path, monkeypatch, capsys):
    import olistsales.__main__ as m
    monkeypatch.setattr(m, "REPORTS", tmp_path)
    assert main(["summary"]) == 0
    assert "run" in capsys.readouterr().err


def test_summary_reads_results(capsys):
    p = REPORTS / "results.json"
    if not p.exists():
        return
    res = json.loads(p.read_text(encoding="utf-8"))
    assert len(res["tests"]) == 7
    assert main(["summary"]) == 0
    assert "H7" in capsys.readouterr().out
