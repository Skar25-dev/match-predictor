import subprocess
import sys
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

from matchpredictor.data import download
from matchpredictor.web import __main__ as web_main
from tests.synthetic import synthetic_raw_two_divisions, write_as_csvs

ROOT = Path(__file__).parent.parent


@pytest.fixture
def started(monkeypatch):
    import uvicorn

    info = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: info.update(app=app, **kwargs))
    return info


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    write_as_csvs(synthetic_raw_two_divisions(), folder)
    return folder


def test_refresh_downloads_results_then_calendar(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(download, "main", lambda argv: calls.append(("results", argv)) or 0)
    monkeypatch.setattr(
        download, "download_fixtures", lambda path: calls.append(("fixtures", path)) or path
    )

    web_main.refresh_data(tmp_path / "raw", tmp_path / "fixtures.csv")

    assert [name for name, _ in calls] == ["results", "fixtures"]
    assert calls[0][1] == ["--out", str(tmp_path / "raw"), "--pause", "0.2"]  # sin --force
    assert calls[1][1] == tmp_path / "fixtures.csv"
    assert "Calendario actualizado" in capsys.readouterr().out


@pytest.mark.parametrize("error", [requests.ConnectionError("sin red"), ValueError("no es CSV")])
def test_refresh_survives_network_failures(tmp_path, monkeypatch, capsys, error):
    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(download, "main", lambda argv: 1)
    monkeypatch.setattr(download, "download_fixtures", failing)

    web_main.refresh_data(tmp_path, tmp_path / "f.csv")  # no debe lanzar

    out = capsys.readouterr().out
    assert "no se pudieron descargar los resultados" in out
    assert "no se pudo descargar el calendario" in out


def test_main_refreshes_before_loading_data(data_dir, tmp_path, monkeypatch, started):
    order = []
    monkeypatch.setattr(web_main, "refresh_data", lambda *args: order.append("refresh"))
    real_load = __import__("matchpredictor.data", fromlist=["load_all"]).load_all
    monkeypatch.setattr(
        "matchpredictor.data.load_all", lambda path: order.append("load") or real_load(path)
    )

    web_main.main(["--data", str(data_dir), "--fixtures", str(tmp_path / "f.csv"), "--refresh"])

    assert order == ["refresh", "load"]


def test_main_does_not_download_without_the_flag(data_dir, tmp_path, monkeypatch, started):
    monkeypatch.setattr(web_main, "refresh_data", lambda *a: pytest.fail("no debería descargar"))

    web_main.main(["--data", str(data_dir), "--fixtures", str(tmp_path / "f.csv")])

    assert "app" in started


def test_port_comes_from_the_environment(data_dir, tmp_path, monkeypatch, started):
    monkeypatch.setenv("PORT", "10000")

    web_main.main(["--data", str(data_dir), "--fixtures", str(tmp_path / "f.csv")])

    assert started["port"] == 10000


def test_explicit_port_wins_over_the_environment(data_dir, tmp_path, monkeypatch, started):
    monkeypatch.setenv("PORT", "10000")

    web_main.main(["--data", str(data_dir), "--port", "9000", "--fixtures", str(tmp_path / "f")])

    assert started["port"] == 9000


def test_default_port_without_environment(data_dir, tmp_path, monkeypatch, started):
    monkeypatch.delenv("PORT", raising=False)

    web_main.main(["--data", str(data_dir), "--fixtures", str(tmp_path / "f.csv")])

    assert started["port"] == 8000


# --- Configuración de Render -----------------------------------------------------------------
yaml = pytest.importorskip("yaml")


@pytest.fixture(scope="module")
def service():
    return yaml.safe_load((ROOT / "render.yaml").read_text())["services"][0]


def test_render_command_uses_flags_the_web_entrypoint_accepts(service):
    parts = service["dockerCommand"].split()
    assert parts[:3] == ["python", "-m", "matchpredictor.web"]
    help_text = subprocess.run(
        [sys.executable, "-m", "matchpredictor.web", "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    for flag in (p for p in parts if p.startswith("--")):
        assert flag in help_text


def test_render_is_free_docker_with_a_health_check_that_exists(service, data_dir):
    from matchpredictor.service import PredictorService
    from matchpredictor.web.app import create_app

    assert service["runtime"] == "docker" and service["plan"] == "free"
    assert (ROOT / service["dockerfilePath"]).exists()
    app = TestClient(create_app(PredictorService(synthetic_raw_two_divisions())))
    assert app.get(service["healthCheckPath"]).status_code == 200


def test_render_listens_on_all_interfaces(service):
    # dentro del contenedor, 127.0.0.1 no sería accesible desde fuera
    assert "--host 0.0.0.0" in service["dockerCommand"]
