import math

import numpy as np
import pandas as pd
import pytest

from matchpredictor.evaluation import predictions_log as plog
from matchpredictor.service import PredictorService
from tests.synthetic import add_shots, synthetic_fixtures, synthetic_raw_two_divisions


@pytest.fixture(scope="module")
def raw():
    return add_shots(synthetic_raw_two_divisions())


def _live_log(raw, made_on="2030-01-01"):
    entries = PredictorService(raw).predict_fixtures(synthetic_fixtures(raw))
    return plog.entries_to_log(entries, made_on)


def test_entries_to_log_skips_errors_and_keeps_probabilities(raw):
    log = _live_log(raw)

    assert len(log) == 3  # el cuarto partido tiene un equipo desconocido
    assert list(log.columns) == plog.LOG_COLUMNS
    assert (log["mode"] == "live").all() and (log["made_on"] == "2030-01-01").all()
    assert log[plog.PROB_COLUMNS].sum(axis=1).tolist() == pytest.approx([1.0] * 3, abs=2e-4)
    no_odds = log[log["home_team"] == "U01"].iloc[0]
    assert pd.isna(no_odds["m_home"]) and pd.isna(no_odds["market_source"])


def test_append_keeps_the_first_prediction_of_each_match(tmp_path, raw):
    path = tmp_path / "log.csv"
    first = _live_log(raw, "2030-01-01")

    assert plog.append_to_log(path, first) == 3
    later = first.assign(made_on="2030-01-05", p_home=0.99, p_draw=0.005, p_away=0.005)
    assert plog.append_to_log(path, later) == 0  # ya registrados: no se tocan

    stored = plog.read_log(path)
    assert len(stored) == 3
    assert (stored["made_on"] == "2030-01-01").all() and (stored["p_home"] < 0.9).all()


def test_append_adds_only_new_matches(tmp_path, raw):
    path = tmp_path / "log.csv"
    first = _live_log(raw)
    plog.append_to_log(path, first.iloc[:2])

    assert plog.append_to_log(path, first) == 1
    assert len(plog.read_log(path)) == 3


def test_read_missing_log_is_empty(tmp_path):
    log = plog.read_log(tmp_path / "no_existe.csv")

    assert log.empty and list(log.columns) == plog.LOG_COLUMNS


def test_settle_matches_only_played_games(raw):
    played = raw.iloc[[5, 6]]
    log = pd.DataFrame(
        {
            "made_on": "2030-01-01",
            "mode": "live",
            "division": played["division"].to_numpy(),
            "date": played["date"].dt.date.astype(str).to_numpy(),
            "home_team": played["home_team"].to_numpy(),
            "away_team": played["away_team"].to_numpy(),
            "model": "elo",
            "p_home": 0.5,
            "p_draw": 0.3,
            "p_away": 0.2,
            "market_source": "b365",
            "m_home": 0.4,
            "m_draw": 0.3,
            "m_away": 0.3,
        }
    )
    pending = _live_log(raw)

    settled = plog.settle(pd.concat([log, pending], ignore_index=True), raw)

    assert len(settled) == 2
    assert settled["result"].tolist() == played["result"].tolist()


def test_score_compares_model_and_market_on_the_same_matches():
    settled = pd.DataFrame(
        {
            "mode": ["live", "live", "live"],
            "result": ["H", "D", "A"],
            "p_home": [0.8, 0.2, 0.2],
            "p_draw": [0.1, 0.6, 0.2],
            "p_away": [0.1, 0.2, 0.6],
            "m_home": [0.4, 0.3, 0.3],
            "m_draw": [0.3, 0.4, 0.3],
            "m_away": [0.3, 0.3, 0.4],
        }
    )
    extra = settled.iloc[[0]].assign(m_home=None, m_draw=None, m_away=None)

    table = plog.score(pd.concat([settled, extra], ignore_index=True))
    todos = table[table["registro"] == "todos"].set_index("predictor")

    assert todos.loc["modelo", "partidos"] == 3  # sin cuotas no entra
    expected_model = -sum(pd.Series([0.8, 0.6, 0.6]).map(math.log)) / 3
    assert todos.loc["modelo", "log_loss"] == pytest.approx(expected_model)
    expected_market = -sum(pd.Series([0.4, 0.4, 0.4]).map(math.log)) / 3
    assert todos.loc["mercado", "log_loss"] == pytest.approx(expected_market)
    assert todos.loc["modelo", "log_loss"] < todos.loc["mercado", "log_loss"]


def test_replay_never_uses_the_future_and_uses_opening_odds(raw):
    since = raw["date"].sort_values().iloc[len(raw) * 4 // 5]
    with_closing = raw.assign(avgc_home=1.5, avgc_draw=4.0, avgc_away=6.0)

    log = plog.replay(with_closing, since.date().isoformat(), step_days=30)

    assert not log.empty and (log["mode"] == "replay").all()
    assert (log["date"] >= since.date().isoformat()).all()
    assert since.date().isoformat() in set(log["date"])  # el primer día cuenta
    assert (log["made_on"] <= log["date"]).all()
    assert set(log["market_source"].dropna()) == {"b365"}  # cierre descartado
    assert log[plog.PROB_COLUMNS].sum(axis=1).tolist() == pytest.approx([1.0] * len(log), abs=2e-4)


def test_replay_prediction_equals_a_model_trained_only_on_the_past(raw):
    since = raw["date"].sort_values().iloc[len(raw) * 4 // 5]
    log = plog.replay(raw, since.date().isoformat(), step_days=10_000)  # un solo bloque

    row = log.iloc[0]
    past = raw[raw["date"] < since]
    direct = PredictorService(past).predict(row["home_team"], row["away_team"], row["division"])

    assert row["p_home"] == pytest.approx(direct["probabilities"]["home"], abs=1e-4)
    assert (log["made_on"] == since.date().isoformat()).all()


def test_replay_scores_end_to_end(raw):
    since = raw["date"].sort_values().iloc[len(raw) * 4 // 5]

    log = plog.replay(raw, since.date().isoformat())
    table = plog.score(plog.settle(log, raw))

    assert set(table["predictor"]) == {"modelo", "mercado"}
    assert (table["log_loss"] > 0.5).all() and (table["log_loss"] < 1.3).all()


def test_cli_record_replay_and_report(tmp_path, capsys, raw):
    from tests.synthetic import write_as_csvs

    data = tmp_path / "raw"
    data.mkdir()
    write_as_csvs(raw, data)
    log = tmp_path / "log.csv"
    since = raw["date"].sort_values().iloc[len(raw) * 4 // 5].date().isoformat()
    base = ["--data", str(data), "--log", str(log)]

    assert plog.main(["replay", *base, "--since", since]) == 0
    assert plog.main(["report", *base]) == 0
    out = capsys.readouterr().out
    assert "modelo" in out and "mercado" in out and "Partidos con resultado" in out

    assert plog.main(["replay", *base]) == 1  # falta --since
    assert plog.main(["record", *base, "--fixtures", str(tmp_path / "no.csv")]) == 1


def test_report_without_settled_matches(tmp_path, capsys, raw):
    from tests.synthetic import write_as_csvs

    data = tmp_path / "raw"
    data.mkdir()
    write_as_csvs(raw, data)

    assert plog.main(["report", "--data", str(data), "--log", str(tmp_path / "x.csv")]) == 0
    assert "Aún no hay" in capsys.readouterr().out


def _settled(model_probs, result="H", n=200, market=(0.5, 0.3, 0.2), **extra):
    return pd.DataFrame(
        {
            "result": [result] * n,
            "p_home": model_probs[0],
            "p_draw": model_probs[1],
            "p_away": model_probs[2],
            "m_home": market[0],
            "m_draw": market[1],
            "m_away": market[2],
            **extra,
        }
    )


def test_gap_is_model_minus_market_and_interval_excludes_zero_when_clear():
    # el modelo da 0,4 al resultado y el mercado 0,5: -ln(0,4) − -ln(0,5) = ln(1,25)
    table = plog.gap_table(_settled((0.4, 0.3, 0.3)))

    row = table.iloc[0]
    assert row["diferencia"] == pytest.approx(math.log(0.5 / 0.4))
    assert row["diferencia"] > 0
    assert row["ic95_bajo"] > 0  # todos los partidos pierden igual: sin ruido
    assert row["partidos"] == 200


def test_gap_interval_contains_zero_when_model_and_market_are_equivalent():
    # mitad de partidos favorece al modelo y mitad al mercado, con la misma magnitud
    a = _settled((0.6, 0.2, 0.2), "H", n=100, market=(0.4, 0.3, 0.3))
    b = _settled((0.4, 0.3, 0.3), "H", n=100, market=(0.6, 0.2, 0.2))

    row = plog.gap_table(pd.concat([a, b], ignore_index=True)).iloc[0]

    assert row["diferencia"] == pytest.approx(0.0, abs=1e-12)
    assert row["ic95_bajo"] < 0 < row["ic95_alto"]


def test_gap_by_group_separates_divisions_and_ignores_matches_without_odds():
    a = _settled((0.4, 0.3, 0.3), n=50, division="SP1")  # modelo peor
    b = _settled((0.6, 0.2, 0.2), n=50, division="SP2", market=(0.4, 0.3, 0.3))  # modelo mejor
    no_odds = _settled((0.1, 0.1, 0.8), n=10, division="SP1").assign(m_home=None)

    table = plog.gap_table(pd.concat([a, b, no_odds], ignore_index=True), by="division")
    by = table.set_index("grupo")

    assert by.loc["SP1", "partidos"] == 50 and by.loc["SP2", "partidos"] == 50
    assert by.loc["SP1", "diferencia"] > 0 > by.loc["SP2", "diferencia"]


def test_gap_is_reproducible():
    settled = _settled((0.4, 0.3, 0.3))
    settled.loc[::3, "result"] = "A"

    assert plog.gap_table(settled).equals(plog.gap_table(settled))


def test_report_prints_the_gap_tables(tmp_path, capsys, raw):
    from tests.synthetic import write_as_csvs

    data = tmp_path / "raw"
    data.mkdir()
    write_as_csvs(raw, data)
    log = tmp_path / "log.csv"
    since = raw["date"].sort_values().iloc[len(raw) * 4 // 5].date().isoformat()
    base = ["--data", str(data), "--log", str(log)]
    plog.main(["replay", *base, "--since", since])
    capsys.readouterr()

    plog.main(["report", *base])
    out = capsys.readouterr().out

    assert "ic95_bajo" in out and "por división" in out and "por modelo" in out


def test_gap_interval_matches_the_normal_approximation():
    rng = np.random.default_rng(1)
    n = 400
    results = rng.choice(["H", "D", "A"], size=n, p=[0.45, 0.27, 0.28])
    settled = pd.DataFrame(
        {
            "result": results,
            "p_home": 0.45,
            "p_draw": 0.27,
            "p_away": 0.28,
            "m_home": 0.5,
            "m_draw": 0.25,
            "m_away": 0.25,
        }
    )
    model_loss, market_loss = plog._match_losses(settled)
    diff = model_loss - market_loss
    half = 1.96 * diff.std(ddof=1) / np.sqrt(n)

    row = plog.gap_table(settled).iloc[0]

    assert row["ic95_bajo"] == pytest.approx(diff.mean() - half, abs=0.15 * half)
    assert row["ic95_alto"] == pytest.approx(diff.mean() + half, abs=0.15 * half)


# --- Calibración y resumen -------------------------------------------------------------------
def _calib_settled():
    # 10 partidos donde el modelo dice 0,8 / 0,1 / 0,1 y el local gana 8 de 10
    rows = []
    for i in range(10):
        rows.append(
            {
                "result": "H" if i < 8 else "A",
                "p_home": 0.8,
                "p_draw": 0.1,
                "p_away": 0.1,
                "m_home": 0.5,
                "m_draw": 0.3,
                "m_away": 0.2,
            }
        )
    return pd.DataFrame(rows)


def test_calibration_compares_what_was_said_with_what_happened():
    table = plog.calibration_table(_calib_settled())
    model = table[table["predictor"] == "modelo"].set_index("bin")

    # tramo 0,8-0,9: lo dicho (0,8) pasó 8 de 10 veces
    assert model.loc[8, "predicted"] == pytest.approx(0.8) and model.loc[8, "observed"] == 0.8
    assert model.loc[8, "n"] == 10
    # tramo 0,1-0,2: empates y visitantes con 0,1: pasó 2 de 20 (los 2 visitantes)
    assert model.loc[1, "predicted"] == pytest.approx(0.1) and model.loc[1, "n"] == 20
    assert model.loc[1, "observed"] == pytest.approx(2 / 20)
    assert model["n"].sum() == 30  # tres puntos por partido


def test_calibration_puts_probability_one_in_the_last_bin_and_ignores_matches_without_odds():
    settled = _calib_settled().iloc[:2].copy()
    settled["p_home"], settled["p_draw"], settled["p_away"] = 1.0, 0.0, 0.0
    no_odds = settled.assign(m_home=None, m_draw=None, m_away=None)

    table = plog.calibration_table(pd.concat([settled, no_odds], ignore_index=True), n_bins=10)
    model = table[table["predictor"] == "modelo"]

    assert model["n"].sum() == 6  # solo los 2 partidos con cuotas
    assert model[model["bin"] == 9]["n"].iloc[0] == 2  # 1,0 cae en el último tramo


def test_summarize_counts_pending_and_lists_recent_matches_newest_first(raw):
    played = raw.iloc[[5, 400, 800]]  # tres fechas distintas
    assert played["date"].nunique() == 3
    log = plog.entries_to_log([], "2030-01-01")
    rows = pd.DataFrame(
        {
            "made_on": "2026-01-01",
            "mode": "live",
            "division": played["division"].to_numpy(),
            "date": played["date"].dt.date.astype(str).to_numpy(),
            "home_team": played["home_team"].to_numpy(),
            "away_team": played["away_team"].to_numpy(),
            "model": "elo_sot",
            "p_home": 0.5,
            "p_draw": 0.3,
            "p_away": 0.2,
            "market_source": "avg",
            "m_home": 0.4,
            "m_draw": 0.3,
            "m_away": 0.3,
        }
    )
    pending = _live_log(raw)
    log = pd.concat([log, rows, pending], ignore_index=True)

    summary = plog.summarize(log, raw, recent=2)

    assert summary["total"] == 3 + len(pending)
    assert summary["settled"] == 3 and summary["pending"] == len(pending)
    assert summary["comparable"] == 3 and summary["gap"]["difference"] == pytest.approx(
        summary["gap"]["model"] - summary["gap"]["market"]
    )
    assert len(summary["recent"]) == 2
    dates = [m["date"] for m in summary["recent"]]
    assert dates == sorted(dates, reverse=True)
    assert dates[0] == played["date"].max().date().isoformat()
    first = summary["recent"][0]
    assert first["model_on_result"] == {"H": 0.5, "D": 0.3, "A": 0.2}[first["result"]]
    assert first["market_on_result"] == {"H": 0.4, "D": 0.3, "A": 0.3}[first["result"]]
    row = raw[
        (raw["home_team"] == first["home"])
        & (raw["away_team"] == first["away"])
        & (raw["date"].dt.date.astype(str) == first["date"])
    ].iloc[0]
    assert first["score"] == f"{row['home_goals']}-{row['away_goals']}"


def test_summarize_with_nothing_settled(raw):
    summary = plog.summarize(_live_log(raw), raw)

    assert summary["settled"] == 0 and summary["gap"] is None and summary["recent"] == []
    assert summary["pending"] == len(_live_log(raw))


# --- Modelo de goles en el registro ------------------------------------------------------------
def test_live_log_includes_goals_model_probabilities_only_when_asked(raw):
    service = PredictorService(raw)
    fixtures = __import__("tests.synthetic", fromlist=["x"]).synthetic_fixtures(raw)

    without = plog.entries_to_log(service.predict_fixtures(fixtures), "2030-01-01")
    with_goals = plog.entries_to_log(
        service.predict_fixtures(fixtures, with_goals_model=True), "2030-01-01"
    )

    assert without[plog.GOALS_COLUMNS].isna().all().all()
    assert with_goals[plog.GOALS_COLUMNS].notna().all().all()
    assert with_goals[plog.GOALS_COLUMNS].sum(axis=1).tolist() == pytest.approx([1.0] * 3, abs=3e-4)
    # no es la misma predicción que la del modelo principal
    assert not with_goals["g_home"].equals(with_goals["p_home"])


def test_old_log_files_without_goals_columns_still_load_and_extend(tmp_path, raw):
    old = _live_log(raw).drop(columns=plog.GOALS_COLUMNS)
    path = tmp_path / "old.csv"
    old.to_csv(path, index=False)

    loaded = plog.read_log(path)
    assert list(loaded.columns) == plog.LOG_COLUMNS and loaded["g_home"].isna().all()

    extra = _live_log(raw).iloc[:1].assign(home_team="OTRO", g_home=0.4, g_draw=0.3, g_away=0.3)
    assert plog.append_to_log(path, extra) == 1
    reread = plog.read_log(path)
    assert len(reread) == len(old) + 1 and reread["g_home"].notna().sum() == 1


def test_replay_and_cli_record_store_goals_model_predictions(tmp_path, raw):
    from tests.synthetic import write_as_csvs

    since = raw["date"].sort_values().iloc[len(raw) * 4 // 5].date().isoformat()
    log = plog.replay(raw, since)
    assert log[plog.GOALS_COLUMNS].notna().all().all()

    data = tmp_path / "raw"
    data.mkdir()
    write_as_csvs(raw, data)
    fixtures = tmp_path / "fixtures.csv"
    day = (raw["date"].max() + pd.Timedelta(days=9)).strftime("%d/%m/%Y")
    fixtures.write_text(
        f"Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A\nSP1,{day},20:00,T01,T02,2,3.4,3.8\n"
    )
    out = tmp_path / "log.csv"

    assert (
        plog.main(["record", "--data", str(data), "--fixtures", str(fixtures), "--log", str(out)])
        == 0
    )
    stored = plog.read_log(out)

    assert len(stored) == 1 and stored[plog.GOALS_COLUMNS].notna().all().all()


def _paired(n, goals_on_result, elo_on_result, market_on_result):
    def triple(on_result, result):
        other = (1 - on_result) / 2
        return [on_result if result == o else other for o in ("H", "D", "A")]

    results = ["H", "D", "A"] * (n // 3)
    rows = []
    for r in results:
        e, g, m = (triple(p, r) for p in (elo_on_result, goals_on_result, market_on_result))
        rows.append(
            dict(
                result=r,
                p_home=e[0],
                p_draw=e[1],
                p_away=e[2],
                g_home=g[0],
                g_draw=g[1],
                g_away=g[2],
                m_home=m[0],
                m_draw=m[1],
                m_away=m[2],
            )  # fmt: skip
        )
    return pd.DataFrame(rows)


def test_compare_models_reports_signed_differences_with_intervals():
    # goles da 0,6 al resultado, Elo 0,5 y mercado 0,7 (en todos los partidos)
    table = plog.compare_models(_paired(90, 0.6, 0.5, 0.7)).set_index("comparacion")

    assert table.loc["goles − Elo", "diferencia"] == pytest.approx(math.log(0.5 / 0.6))
    assert table.loc["goles − mercado", "diferencia"] == pytest.approx(math.log(0.7 / 0.6))
    assert table.loc["Elo − mercado", "diferencia"] == pytest.approx(math.log(0.7 / 0.5))
    assert table.loc["goles − Elo", "diferencia"] < 0  # el modelo de goles es mejor que el Elo
    assert table.loc["goles − Elo", "ic95_alto"] < 0  # y sin ruido: todos los partidos iguales
    assert (table["partidos"] == 90).all()
    assert table.loc["goles − Elo", "a"] == pytest.approx(-math.log(0.6))


def test_compare_models_ignores_rows_missing_any_prediction_and_handles_none():
    complete = _paired(30, 0.6, 0.5, 0.7)
    no_goals = _paired(30, 0.6, 0.5, 0.7).assign(g_home=None, g_draw=None, g_away=None)
    no_odds = _paired(30, 0.6, 0.5, 0.7).assign(m_home=None)

    table = plog.compare_models(pd.concat([complete, no_goals, no_odds], ignore_index=True))

    assert (table["partidos"] == 30).all() and len(table) == 5
    assert plog.compare_models(no_goals).empty


def test_report_prints_goals_model_comparison_when_available(tmp_path, capsys, raw):
    from tests.synthetic import write_as_csvs

    data = tmp_path / "raw"
    data.mkdir()
    write_as_csvs(raw, data)
    since = raw["date"].sort_values().iloc[len(raw) * 4 // 5].date().isoformat()
    base = ["--data", str(data), "--log", str(tmp_path / "log.csv")]
    plog.main(["replay", *base, "--since", since])
    capsys.readouterr()

    plog.main(["report", *base])

    out = capsys.readouterr().out
    assert "Modelo de goles" in out and "goles − Elo" in out and "Elo − mercado" in out


def test_compare_models_with_a_log_that_lacks_the_goals_columns_is_empty():
    assert plog.compare_models(_paired(30, 0.6, 0.5, 0.7).drop(columns=plog.GOALS_COLUMNS)).empty


def test_blend_row_uses_the_fixed_equal_average_of_elo_and_goals():
    # goles da 0,6 al resultado y Elo 0,5: la mezcla 50/50 da 0,55
    table = plog.compare_models(_paired(90, 0.6, 0.5, 0.7)).set_index("comparacion")

    assert table.loc["mezcla 50/50 − Elo", "diferencia"] == pytest.approx(math.log(0.5 / 0.55))
    assert table.loc["mezcla 50/50 − mercado", "diferencia"] == pytest.approx(math.log(0.7 / 0.55))
    assert table.loc["mezcla 50/50 − Elo", "a"] == pytest.approx(-math.log(0.55))
    # -log es convexa: la mezcla nunca pierde más que la media de sus dos componentes
    assert (
        table.loc["mezcla 50/50 − Elo", "a"]
        <= (table.loc["goles − Elo", "a"] + table.loc["goles − Elo", "b"]) / 2 + 1e-12
    )
