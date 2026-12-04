import numpy as np
import pandas as pd
import pytest

from matchpredictor.evaluation.metrics import PROB_COLUMNS, log_loss
from matchpredictor.models import DixonColes, FrequencyBaseline

TEAMS = [f"T{i:02d}" for i in range(16)]


def simulate(seasons=3, seed=0, division="SP1", attack=None, defence=None, home=0.3, mu=0.1):
    """Liga simulada con fuerzas conocidas: se juega ida y vuelta cada temporada."""
    rng = np.random.default_rng(seed)
    random_attack = dict(zip(TEAMS, rng.normal(0, 0.3, len(TEAMS)), strict=True))
    random_defence = dict(zip(TEAMS, rng.normal(0, 0.3, len(TEAMS)), strict=True))
    attack = attack if attack is not None else random_attack
    defence = defence if defence is not None else random_defence
    rows = []
    start = pd.Timestamp("2021-08-15")
    for season in range(seasons):
        for i, h in enumerate(TEAMS):
            for j, a in enumerate(TEAMS):
                if h == a:
                    continue
                lam = np.exp(mu + home + attack[h] - defence[a])
                other = np.exp(mu + attack[a] - defence[h])
                rows.append(
                    {
                        "division": division,
                        "season": f"s{season}",
                        "date": start
                        + pd.Timedelta(days=365 * season + (i * len(TEAMS) + j) % 300),
                        "home_team": h,
                        "away_team": a,
                        "home_goals": rng.poisson(lam),
                        "away_goals": rng.poisson(other),
                    }
                )
    games = pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)
    games["result"] = np.select(
        [games["home_goals"] > games["away_goals"], games["home_goals"] < games["away_goals"]],
        ["H", "A"],
        default="D",
    )
    return games, attack, defence


@pytest.fixture(scope="module")
def league():
    return simulate()


def test_probabilities_are_valid_and_sum_to_one(league):
    games, _, _ = league

    probs = DixonColes().fit(games).predict_proba(games.head(50))

    assert list(probs.columns) == PROB_COLUMNS and probs.index.equals(games.head(50).index)
    assert (probs >= 0).all().all()
    assert probs.sum(axis=1).tolist() == pytest.approx([1.0] * 50)


def test_recovers_team_strengths_and_home_advantage(league):
    games, attack, _ = league
    model = DixonColes(window_days=10_000, half_life_days=1e9).fit(games)

    fit = model.fits_["SP1"]
    estimated = [fit.attack[fit.teams[t]] for t in TEAMS]

    assert np.corrcoef(estimated, [attack[t] for t in TEAMS])[0, 1] > 0.8
    assert 0.15 < fit.home < 0.45  # el real es 0,3 (el ridge lo encoge un poco)


def test_stronger_team_is_favourite(league):
    games, attack, defence = league
    model = DixonColes(window_days=10_000, half_life_days=1e9).fit(games)
    strength = {t: attack[t] + defence[t] for t in TEAMS}
    best, worst = max(strength, key=strength.get), min(strength, key=strength.get)
    match = pd.DataFrame({"division": ["SP1"], "home_team": [best], "away_team": [worst]})

    probs = model.predict_proba(match).iloc[0]

    assert probs["p_home"] > 0.5 > probs["p_away"]


def test_beats_the_frequency_baseline_out_of_sample():
    games, _, _ = simulate(seasons=4, seed=3)
    train, test = games[games["season"] < "s3"], games[games["season"] == "s3"]

    dc = log_loss(DixonColes().fit(train).predict_proba(test), test["result"])
    freq = log_loss(FrequencyBaseline().fit(train).predict_proba(test), test["result"])

    assert dc < freq - 0.01


def test_matches_a_known_poisson_calculation():
    model = DixonColes(use_rho=False)

    # dos Poisson(1) independientes: P(empate) = e^-2 · I0(2) = 0,30853...
    probs = model._outcome_probabilities(np.array([1.0]), np.array([1.0]), 0.0)[0]

    assert probs[1] == pytest.approx(0.308508, abs=1e-4)
    assert probs[0] == pytest.approx(probs[2])
    assert probs.sum() == pytest.approx(1.0)


def test_negative_rho_raises_draws_as_dixon_and_coles_describe():
    model = DixonColes()
    lam, mu = np.array([1.1]), np.array([0.9])

    plain = model._outcome_probabilities(lam, mu, 0.0)[0]
    corrected = model._outcome_probabilities(lam, mu, -0.1)[0]

    assert corrected[1] > plain[1]  # más empates (0-0 y 1-1)
    assert corrected.sum() == pytest.approx(1.0)


def test_use_rho_false_fixes_rho_at_zero(league):
    games, _, _ = league

    assert DixonColes(use_rho=False).fit(games).fits_["SP1"].rho == 0.0


def test_recent_matches_weigh_more_than_old_ones():
    # T00 era muy fuerte hace dos años y flojísimo ahora
    base = {t: 0.0 for t in TEAMS}
    old, _, _ = simulate(seasons=1, seed=1, attack={**base, "T00": 1.0}, defence=base)
    new, _, _ = simulate(seasons=1, seed=2, attack={**base, "T00": -1.0}, defence=base)
    new["date"] += pd.Timedelta(days=700)
    games = pd.concat([old, new], ignore_index=True)
    match = pd.DataFrame({"division": ["SP1"], "home_team": ["T00"], "away_team": ["T01"]})

    recent = DixonColes(half_life_days=90).fit(games).predict_proba(match).iloc[0]["p_home"]
    flat = DixonColes(half_life_days=1e9).fit(games).predict_proba(match).iloc[0]["p_home"]

    assert recent < flat - 0.05


def test_window_drops_old_matches_and_unknown_teams_are_average(league):
    games, _, _ = league
    only_t00_recently = games.copy()
    # T00 solo juega en la primera temporada; con ventana corta queda fuera del ajuste
    keep = (only_t00_recently["home_team"] != "T00") & (only_t00_recently["away_team"] != "T00")
    last_year = only_t00_recently["date"] > only_t00_recently["date"].max() - pd.Timedelta(days=300)
    data = only_t00_recently[keep | ~last_year]
    model = DixonColes(window_days=300).fit(data)
    fit = model.fits_["SP1"]

    assert "T00" not in fit.teams
    match = pd.DataFrame({"division": ["SP1"], "home_team": ["T00"], "away_team": ["T01"]})
    expected = np.exp(fit.mu + fit.home - fit.defence[fit.teams["T01"]])  # ataque desconocido = 0
    assert model.expected_goals(match)["lambda_home"].iloc[0] == pytest.approx(expected)


def test_each_division_gets_its_own_fit_and_unfitted_divisions_fail(league):
    games, _, _ = league
    second, _, _ = simulate(seed=9, division="SP2", mu=-0.1)

    model = DixonColes().fit(pd.concat([games, second], ignore_index=True))

    assert set(model.fits_) == {"SP1", "SP2"}
    assert model.fits_["SP1"].mu != model.fits_["SP2"].mu
    with pytest.raises(ValueError, match="no está ajustado para la división SP3"):
        model.predict_proba(
            pd.DataFrame({"division": ["SP3"], "home_team": ["a"], "away_team": ["b"]})
        )


def test_fit_with_too_few_matches_fails_clearly(league):
    games, _, _ = league

    with pytest.raises(ValueError, match="No hay partidos suficientes"):
        DixonColes().fit(games.head(10))


def test_prediction_ignores_goals_of_the_matches_being_predicted(league):
    games, _, _ = league
    train, test = games[games["season"] < "s2"], games[games["season"] == "s2"].copy()
    model = DixonColes().fit(train)

    before = model.predict_proba(test)
    test["home_goals"], test["away_goals"] = 9, 0
    after = model.predict_proba(test)

    pd.testing.assert_frame_equal(before, after)


def test_team_table_is_sorted_by_total_strength(league):
    games, attack, defence = league
    table = DixonColes(window_days=10_000, half_life_days=1e9).fit(games).team_table("SP1")

    assert table["strength"].is_monotonic_decreasing and len(table) == len(TEAMS)
    best = max(TEAMS, key=lambda t: attack[t] + defence[t])
    assert best in table["team"].head(3).tolist()


def test_low_score_correction_factors_match_the_paper():
    from matchpredictor.models.poisson import _tau

    lam, mu, rho = np.array([1.2]), np.array([0.8]), -0.1
    cases = {
        (0, 0): 1 - 1.2 * 0.8 * rho,
        (0, 1): 1 + 1.2 * rho,
        (1, 0): 1 + 0.8 * rho,
        (1, 1): 1 - rho,
    }

    for (x, y), expected in cases.items():
        assert _tau(np.array([x]), np.array([y]), lam, mu, rho)[0] == pytest.approx(expected)
    assert _tau(np.array([2]), np.array([0]), lam, mu, rho)[0] == 1.0
    assert _tau(np.array([1]), np.array([2]), lam, mu, rho)[0] == 1.0
