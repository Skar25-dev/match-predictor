"""Registro de predicciones: guarda lo que el modelo dice *antes* de cada partido y lo compara
después con el resultado y con el mercado.

    python -m matchpredictor.evaluation.predictions_log record      # guarda el calendario
    python -m matchpredictor.evaluation.predictions_log report      # compara con resultados
    python -m matchpredictor.evaluation.predictions_log replay --since 2026-08-01

``record`` lee ``data/fixtures.csv`` y añade al registro las predicciones de los partidos aún
no jugados. Un partido ya registrado no se vuelve a escribir: se conserva la primera predicción,
la que se hizo antes del partido y no se puede retocar con información posterior.

``replay`` simula el registro sobre partidos ya jugados: para cada semana entrena solo con los
partidos anteriores y predice los de esa semana (sin mirar el futuro). Sirve para tener datos
reales ya, y esas filas quedan marcadas con ``mode = replay``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from matchpredictor.evaluation.metrics import PROB_COLUMNS, brier_score, log_loss

DEFAULT_LOG_PATH = Path("data/predictions.csv")
LOG_COLUMNS = [
    "made_on",
    "mode",
    "division",
    "date",
    "home_team",
    "away_team",
    "model",
    "p_home",
    "p_draw",
    "p_away",
    "market_source",
    "m_home",
    "m_draw",
    "m_away",
    "g_home",
    "g_draw",
    "g_away",
]
GOALS_COLUMNS = ["g_home", "g_draw", "g_away"]
_KEY = ["date", "home_team", "away_team"]
# Los partidos futuros solo tienen cuotas de apertura: en la repetición se descartan las de cierre.
_CLOSING_ODDS = ("b365c", "avgc", "psc")


def entries_to_log(entries: list[dict], made_on: str, mode: str = "live") -> pd.DataFrame:
    """Filas de registro a partir de ``PredictorService.predict_fixtures`` (sin los errores)."""
    rows = []
    for entry in entries:
        if entry["error"] is not None:
            continue
        probs, market = entry["probabilities"], entry["market"] or {}
        goals = entry.get("goals_model") or {}
        rows.append(
            {
                "made_on": made_on,
                "mode": mode,
                "division": entry["division"],
                "date": entry["date"],
                "home_team": entry["home"],
                "away_team": entry["away"],
                "model": entry["model"],
                "p_home": probs["home"],
                "p_draw": probs["draw"],
                "p_away": probs["away"],
                "market_source": entry["market_source"],
                "m_home": market.get("home"),
                "m_draw": market.get("draw"),
                "m_away": market.get("away"),
                "g_home": goals.get("home"),
                "g_draw": goals.get("draw"),
                "g_away": goals.get("away"),
            }
        )
    return pd.DataFrame(rows, columns=LOG_COLUMNS)


def read_log(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path, dtype={"made_on": "string", "date": "string"})
    return log.reindex(columns=LOG_COLUMNS)  # los registros antiguos no tienen el modelo de goles


def append_to_log(path: str | Path, new: pd.DataFrame) -> int:
    """Añade al registro los partidos que aún no estaban y devuelve cuántos se añadieron.

    Si un partido ya está registrado se conserva la predicción original.
    """
    path = Path(path)
    current = read_log(path)
    known = set(zip(current["date"], current["home_team"], current["away_team"], strict=True))
    fresh = new[
        [
            key not in known
            for key in zip(new["date"], new["home_team"], new["away_team"], strict=True)
        ]
    ]
    fresh = fresh.drop_duplicates(_KEY)
    if not fresh.empty:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([current, fresh], ignore_index=True)[LOG_COLUMNS].to_csv(path, index=False)
    return len(fresh)


def settle(log: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Registro con el resultado real (``result``) de los partidos que ya se han jugado."""
    played = raw[["date", "home_team", "away_team", "home_goals", "away_goals", "result"]].copy()
    played["date"] = played["date"].dt.date.astype(str)
    merged = log.merge(played, on=_KEY, how="inner")
    return merged.reset_index(drop=True)


def score(settled: pd.DataFrame) -> pd.DataFrame:
    """Log-loss y Brier del modelo y del mercado en los mismos partidos (los que tienen cuotas)."""
    comparable = settled.dropna(subset=["m_home", "m_draw", "m_away"])
    rows = []
    for mode, group in [("todos", comparable), *comparable.groupby("mode")]:
        if group.empty:
            continue
        model = group[PROB_COLUMNS]
        market = group[["m_home", "m_draw", "m_away"]].set_axis(PROB_COLUMNS, axis=1)
        for name, probs in (("modelo", model), ("mercado", market)):
            rows.append(
                {
                    "registro": mode,
                    "predictor": name,
                    "partidos": len(group),
                    "log_loss": log_loss(probs, group["result"]),
                    "brier": brier_score(probs, group["result"]),
                }
            )
    return pd.DataFrame(rows)


def _match_losses(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Pérdida logarítmica de cada partido para el modelo y para el mercado."""
    column = {"H": 0, "D": 1, "A": 2}
    idx = group["result"].map(column).to_numpy()
    rows = np.arange(len(group))
    model = group[PROB_COLUMNS].to_numpy(dtype=float)[rows, idx]
    market = group[["m_home", "m_draw", "m_away"]].to_numpy(dtype=float)[rows, idx]
    return -np.log(np.clip(model, 1e-15, 1)), -np.log(np.clip(market, 1e-15, 1))


def gap_table(
    settled: pd.DataFrame, by: str | None = None, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Diferencia de log-loss modelo − mercado (positiva = el modelo es peor) con IC del 95 %.

    El intervalo sale de remuestrear partidos (bootstrap). ``by`` agrupa por una columna del
    registro (p. ej. ``division`` o ``model``). Si el intervalo contiene el 0, la diferencia no
    se distingue del ruido con esa muestra.
    """
    comparable = settled.dropna(subset=["m_home", "m_draw", "m_away"])
    groups = [("todos", comparable)] if by is None else list(comparable.groupby(by))
    rng = np.random.default_rng(seed)
    rows = []
    for key, group in groups:
        model_loss, market_loss = _match_losses(group)
        diff = model_loss - market_loss
        samples = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        means = diff[samples].mean(axis=1)
        rows.append(
            {
                "grupo": key,
                "partidos": len(diff),
                "modelo": model_loss.mean(),
                "mercado": market_loss.mean(),
                "diferencia": diff.mean(),
                "ic95_bajo": np.percentile(means, 2.5),
                "ic95_alto": np.percentile(means, 97.5),
            }
        )
    return pd.DataFrame(rows)


def _paired_interval(diff: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[samples].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_models(settled: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Modelo de goles y mezcla 50/50 frente al modelo principal (Elo) y al mercado.

    Solo cuentan los partidos con las tres predicciones. Cada fila es una diferencia de log-loss
    (``a`` menos ``b``; negativa = ``a`` es mejor) con su intervalo del 95 % por bootstrap.
    """
    columns = [*PROB_COLUMNS, "m_home", "m_draw", "m_away", *GOALS_COLUMNS]
    common = settled.dropna(subset=[c for c in columns if c in settled.columns])
    if common.empty or not set(columns) <= set(settled.columns):
        return pd.DataFrame(
            columns=["comparacion", "partidos", "a", "b", "diferencia", "ic95_bajo", "ic95_alto"]
        )
    outcome = common["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    rows_idx = np.arange(len(common))

    def losses(cols: list[str]) -> np.ndarray:
        taken = common[cols].to_numpy(dtype=float)[rows_idx, outcome]
        return -np.log(np.clip(taken, 1e-15, 1))

    elo = losses(PROB_COLUMNS)
    goals = losses(GOALS_COLUMNS)
    market = losses(["m_home", "m_draw", "m_away"])
    blend_probs = (
        common[PROB_COLUMNS].to_numpy(dtype=float) + common[GOALS_COLUMNS].to_numpy(dtype=float)
    ) / 2
    blend = -np.log(np.clip(blend_probs[rows_idx, outcome], 1e-15, 1))  # 50/50, pesos fijos
    rows = []
    for name, a, b in (
        ("goles − Elo", goals, elo),
        ("goles − mercado", goals, market),
        ("Elo − mercado", elo, market),
        ("mezcla 50/50 − Elo", blend, elo),
        ("mezcla 50/50 − mercado", blend, market),
    ):
        low, high = _paired_interval(a - b, n_boot, seed)
        rows.append(
            {
                "comparacion": name,
                "partidos": len(common),
                "a": float(a.mean()),
                "b": float(b.mean()),
                "diferencia": float((a - b).mean()),
                "ic95_bajo": low,
                "ic95_alto": high,
            }
        )
    return pd.DataFrame(rows)


def calibration_table(settled: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Calibración del modelo y del mercado: probabilidad dicha frente a frecuencia observada.

    Cada partido aporta tres puntos (local, empate, visitante): la probabilidad asignada y si
    ese resultado ocurrió. Se agrupan en ``n_bins`` tramos iguales de probabilidad y, en cada
    uno, se compara la media de lo dicho con la frecuencia con que pasó. Una predicción bien
    calibrada tiene ambas casi iguales. Devuelve ``predictor``, ``bin``, ``predicted``,
    ``observed`` y ``n``.
    """
    comparable = settled.dropna(subset=["m_home", "m_draw", "m_away"])
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    sources = {
        "modelo": ["p_home", "p_draw", "p_away"],
        "mercado": ["m_home", "m_draw", "m_away"],
    }
    for name, columns in sources.items():
        probs = comparable[columns].to_numpy(dtype=float)
        hits = np.column_stack([(comparable["result"] == o).to_numpy() for o in ("H", "D", "A")])
        flat_p, flat_hit = probs.ravel(), hits.ravel().astype(float)
        which = np.clip(np.digitize(flat_p, edges[1:-1]), 0, n_bins - 1)
        for index in range(n_bins):
            chosen = which == index
            if chosen.any():
                rows.append(
                    {
                        "predictor": name,
                        "bin": index,
                        "predicted": float(flat_p[chosen].mean()),
                        "observed": float(flat_hit[chosen].mean()),
                        "n": int(chosen.sum()),
                    }
                )
    return pd.DataFrame(rows, columns=["predictor", "bin", "predicted", "observed", "n"])


def summarize(log: pd.DataFrame, raw: pd.DataFrame, recent: int = 15) -> dict:
    """Resumen del registro para la web: totales, diferencia con el mercado y últimos partidos."""
    settled = settle(log, raw)
    comparable = settled.dropna(subset=["m_home", "m_draw", "m_away"])
    summary: dict = {
        "total": len(log),
        "settled": len(settled),
        "pending": len(log) - len(settled),
        "comparable": len(comparable),
        "gap": None,
        "calibration": [],
        "goals_comparison": [],
        "recent": [],
        "first_date": None,
        "last_date": None,
    }
    if settled.empty:
        return summary
    summary["first_date"], summary["last_date"] = settled["date"].min(), settled["date"].max()
    if not comparable.empty:
        row = gap_table(comparable).iloc[0]
        summary["gap"] = {
            "model": float(row["modelo"]),
            "market": float(row["mercado"]),
            "difference": float(row["diferencia"]),
            "low": float(row["ic95_bajo"]),
            "high": float(row["ic95_alto"]),
        }
        summary["calibration"] = calibration_table(comparable).to_dict("records")
        summary["goals_comparison"] = compare_models(settled).to_dict("records")
    column = {"H": "p_home", "D": "p_draw", "A": "p_away"}
    market_column = {"H": "m_home", "D": "m_draw", "A": "m_away"}
    for _, match in (
        settled.sort_values("date", ascending=False, kind="stable").head(recent).iterrows()
    ):
        outcome = match["result"]
        has_market = pd.notna(match["m_home"])
        summary["recent"].append(
            {
                "date": match["date"],
                "division": match["division"],
                "home": match["home_team"],
                "away": match["away_team"],
                "score": f"{int(match['home_goals'])}-{int(match['away_goals'])}",
                "result": outcome,
                "model": {
                    k: float(match[c])
                    for k, c in zip(("home", "draw", "away"), PROB_COLUMNS, strict=True)
                },
                "market": {
                    k: float(match[c])
                    for k, c in zip(
                        ("home", "draw", "away"), ("m_home", "m_draw", "m_away"), strict=True
                    )
                }
                if has_market
                else None,
                "model_on_result": float(match[column[outcome]]),
                "market_on_result": float(match[market_column[outcome]]) if has_market else None,
            }
        )
    return summary


def replay(raw: pd.DataFrame, since: str, step_days: int = 7) -> pd.DataFrame:
    """Predicciones de los partidos jugados desde ``since`` sin usar información posterior.

    Cada bloque de ``step_days`` días se predice con un modelo entrenado solo con los partidos
    anteriores al bloque.
    """
    from matchpredictor.data.loader import FIXTURE_COLUMNS
    from matchpredictor.service import PredictorService

    start = pd.Timestamp(since)
    target = raw[raw["date"] >= start]
    pieces = []
    block_start = start
    while block_start <= raw["date"].max():
        block_end = block_start + pd.Timedelta(days=step_days)
        block = target[(target["date"] >= block_start) & (target["date"] < block_end)]
        if not block.empty:
            history = raw[raw["date"] < block_start]
            fixtures = block.reindex(
                columns=[c for c in FIXTURE_COLUMNS if not c.startswith(_CLOSING_ODDS)]
            )
            entries = PredictorService(history).predict_fixtures(fixtures, with_goals_model=True)
            pieces.append(
                entries_to_log(entries, made_on=block_start.date().isoformat(), mode="replay")
            )
        block_start = block_end
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=LOG_COLUMNS)


def track_report(settled: pd.DataFrame) -> str:
    """Registra en MLflow la comparación global modelo-mercado del registro."""
    from matchpredictor.tracking import log_run

    row = gap_table(settled).iloc[0]
    goals = compare_models(settled)
    extra = {}
    if not goals.empty:
        by_name = goals.set_index("comparacion")
        extra = {
            "goals.log_loss": by_name.loc["goles − Elo", "a"],
            "goals_minus_elo": by_name.loc["goles − Elo", "diferencia"],
            "goals_minus_elo_ci_low": by_name.loc["goles − Elo", "ic95_bajo"],
            "goals_minus_elo_ci_high": by_name.loc["goles − Elo", "ic95_alto"],
            "goals_matches": float(by_name.loc["goles − Elo", "partidos"]),
        }
    modes = ",".join(sorted(settled["mode"].unique()))
    return log_run(
        run_name=f"registro {settled['date'].min()}..{settled['date'].max()}",
        params={
            "modes": modes,
            "first_match": settled["date"].min(),
            "last_match": settled["date"].max(),
        },
        metrics={
            "model.log_loss": row["modelo"],
            "market.log_loss": row["mercado"],
            "gap": row["diferencia"],
            "gap_ci_low": row["ic95_bajo"],
            "gap_ci_high": row["ic95_alto"],
            "matches": float(row["partidos"]),
            **extra,
        },
        tags={"kind": "prediction-log"},
    )


def main(argv: Sequence[str] | None = None) -> int:
    from matchpredictor.data import load_all, load_fixtures
    from matchpredictor.service import PredictorService

    parser = argparse.ArgumentParser(description="Registro de predicciones")
    parser.add_argument("command", choices=["record", "report", "replay"])
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--fixtures", default="data/fixtures.csv")
    parser.add_argument("--log", default=str(DEFAULT_LOG_PATH))
    parser.add_argument("--since", default=None, help="replay: fecha de inicio (AAAA-MM-DD)")
    parser.add_argument("--step-days", type=int, default=7, help="replay: días por bloque")
    parser.add_argument(
        "--track", action="store_true", help="report: registra la comparación en MLflow"
    )
    args = parser.parse_args(argv)

    raw = load_all(args.data)
    if args.command == "record":
        if not Path(args.fixtures).exists():
            print(f"No existe {args.fixtures}. Descárgalo con: ... download --fixtures")
            return 1
        entries = PredictorService(raw).predict_fixtures(
            load_fixtures(args.fixtures), with_goals_model=True
        )
        today = pd.Timestamp.today().date().isoformat()
        added = append_to_log(args.log, entries_to_log(entries, made_on=today))
        print(f"{added} predicciones nuevas guardadas en {args.log} ({len(entries)} en calendario)")
    elif args.command == "replay":
        if not args.since:
            print("Indica desde cuándo con --since AAAA-MM-DD")
            return 1
        added = append_to_log(args.log, replay(raw, args.since, args.step_days))
        print(f"{added} predicciones de repetición guardadas en {args.log}")
    else:
        settled = settle(read_log(args.log), raw)
        if settled.empty:
            print("Aún no hay partidos del registro con resultado.")
            return 0
        pd.set_option("display.width", 120)
        print(score(settled).round(4).to_string(index=False))
        print("\nDiferencia de log-loss modelo − mercado (positiva = el modelo es peor):")
        for title, by in (("global", None), ("por división", "division"), ("por modelo", "model")):
            print(f"\n-- {title} --")
            print(gap_table(settled, by).round(4).to_string(index=False))
        pending = len(read_log(args.log)) - len(settled)
        print(f"\nPartidos con resultado: {len(settled)} | pendientes de jugarse: {pending}")
        comparison = compare_models(settled)
        if not comparison.empty:
            print("\nModelo de goles (Dixon-Coles) frente al Elo y al mercado; log-loss, a − b:")
            print(comparison.round(4).to_string(index=False))
        if args.track:
            run_id = track_report(settled)
            print(f"Registrado en MLflow (run {run_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
