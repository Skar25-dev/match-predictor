"""Arranca la web:  python -m matchpredictor.web --data data/raw"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path


def refresh_data(data_dir: str | Path, fixtures_path: str | Path) -> None:
    """Descarga resultados (completa los que falten y actualiza la temporada en curso) y calendario.

    Pensado para servidores sin disco persistente, donde los datos se pierden al reiniciar. Un
    fallo de red no impide arrancar si ya hay datos; si no los hay, ``load_all`` avisará.
    """
    import requests

    from matchpredictor.data import download

    code = download.main(["--out", str(data_dir), "--pause", "0.2"])
    if code != 0:
        print("Aviso: no se pudieron descargar los resultados; se usan los que haya en disco")
    try:
        download.download_fixtures(Path(fixtures_path))
        print(f"Calendario actualizado en {fixtures_path}")
    except (requests.RequestException, ValueError) as error:
        print(f"Aviso: no se pudo descargar el calendario ({error})")


def main(argv: Sequence[str] | None = None) -> int:
    import uvicorn

    from matchpredictor.data import load_all, load_fixtures
    from matchpredictor.service import PredictorService
    from matchpredictor.web.app import create_app

    parser = argparse.ArgumentParser(description="Servidor web de Match Predictor")
    parser.add_argument("--data", default="data/raw", help="directorio con los CSV")
    parser.add_argument("--host", default="127.0.0.1", help="usa 0.0.0.0 dentro de Docker")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", 8000)),
        help="por defecto la variable PORT (la fijan los servicios de alojamiento) o 8000",
    )
    parser.add_argument(
        "--fixtures",
        default="data/fixtures.csv",
        help="calendario de próximos partidos (python -m matchpredictor.data.download --fixtures)",
    )
    parser.add_argument(
        "--log",
        default="data/live_predictions.csv",
        help="registro de predicciones (python -m matchpredictor.evaluation.predictions_log)",
    )
    parser.add_argument(
        "--division-offset",
        type=float,
        default=0.0,
        help="un rating de Segunda equivale a (rating + d) en La Liga (ver evaluation.divisions)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="antes de arrancar, descarga resultados y calendario (para servidores sin disco)",
    )
    args = parser.parse_args(argv)

    if args.refresh:
        refresh_data(args.data, args.fixtures)
    print("Cargando datos y entrenando el modelo...")
    service = PredictorService(load_all(args.data), division_offset=args.division_offset)
    fixtures = None
    if Path(args.fixtures).exists():
        fixtures = load_fixtures(args.fixtures)
        print(f"Calendario: {len(fixtures)} partidos de {args.fixtures}")
    else:
        print(f"Sin calendario ({args.fixtures} no existe): la página Jornada quedará vacía")
    prediction_log = None
    if Path(args.log).exists():
        from matchpredictor.evaluation.predictions_log import read_log

        full_log = read_log(args.log)
        prediction_log = full_log[full_log["mode"] == "live"]
        print(f"Registro: {len(prediction_log)} predicciones de {args.log}")
    else:
        print(f"Sin registro ({args.log} no existe): la página Registro quedará vacía")
    print(f"Listo: temporada más reciente {service.latest_season}. http://{args.host}:{args.port}")
    uvicorn.run(
        create_app(service, fixtures, prediction_log=prediction_log),
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
