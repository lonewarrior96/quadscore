from __future__ import annotations

import json
from pathlib import Path

import pytest

from quadscore import cli
from quadscore.datasets.synthetic import synthetic_pages
from quadscore.engines import EngineUnavailable
from quadscore.engines.base import Engine
from tests.conftest import OracleEngine


def _oracle(_name: str) -> Engine:
    return OracleEngine(synthetic_pages(2))


def test_run_then_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_engine", _oracle)
    out = tmp_path / "r.json"
    code = cli.main(
        [
            "run",
            "--engine",
            "tesseract",
            "--dataset",
            "synthetic",
            "--limit",
            "2",
            "--perturb",
            "rotate+3",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    assert code == 0
    run = json.loads(out.read_text())
    assert run["dataset"] == {"name": "synthetic", "split": "test", "n_pages": 2}
    assert "| oracle |" in capsys.readouterr().out

    md = tmp_path / "t.md"
    assert cli.main(["compare", str(out), "--out", str(md)]) == 0
    assert "rotate+3" in md.read_text()
    assert cli.main(["compare", str(out), "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["engine"] == "oracle"
    assert rows[0]["pages"] == 2


def test_run_reports_missing_engine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing(_name: str) -> Engine:
        raise EngineUnavailable("docTR is not installed: pip install 'quadscore[doctr]'")

    monkeypatch.setattr(cli, "get_engine", missing)
    assert cli.main(["run", "--engine", "doctr", "--dataset", "synthetic"]) == 2
    assert "pip install 'quadscore[doctr]'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--engine", "doctr", "--dataset", "synthetic", "--iou", "1.5"],
        ["run", "--engine", "doctr", "--dataset", "synthetic", "--perturb", "spin+3"],
        ["run", "--engine", "nope", "--dataset", "synthetic"],
    ],
)
def test_bad_arguments_exit_with_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2


def test_limit_must_be_positive() -> None:
    with pytest.raises(SystemExit, match="limit"):
        cli.main(["run", "--engine", "tesseract", "--dataset", "synthetic", "--limit", "0"])


def test_engines_lists_every_engine_without_loading_models(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from quadscore.engines import ENGINES, EngineSpec

    def boom() -> Engine:
        raise AssertionError("engines must not build models")

    for name, spec in list(ENGINES.items()):
        monkeypatch.setitem(ENGINES, name, EngineSpec(boom, spec.description, spec.missing))
    assert cli.main(["engines"]) == 0
    out = capsys.readouterr().out
    assert sorted(line.split()[0] for line in out.splitlines()) == sorted(ENGINES)


def test_default_output_name_includes_split_and_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "get_engine", _oracle)
    monkeypatch.chdir(tmp_path)
    assert (
        cli.main(["run", "--engine", "doctr", "--dataset", "synthetic", "--limit", "2", "--quiet"])
        == 0
    )
    assert (tmp_path / "results" / "doctr-synthetic-test-n2.json").exists()


def test_run_errors_on_empty_dataset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_engine", _oracle)
    monkeypatch.setattr(cli, "load_dataset", lambda *_a, **_k: iter([]))
    assert cli.main(["run", "--engine", "doctr", "--dataset", "funsd"]) == 2
    assert "no pages" in capsys.readouterr().err
