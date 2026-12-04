import numpy as np
import pandas as pd
import pytest

from matchpredictor.evaluation.metrics import PROB_COLUMNS
from matchpredictor.models import Blend


class Fixed:
    """Modelo que siempre devuelve las mismas probabilidades y anota si se ajustó."""

    def __init__(self, probs):
        self.probs, self.fitted = probs, False

    def fit(self, games):
        self.fitted = True
        return self

    def predict_proba(self, games):
        return pd.DataFrame([self.probs] * len(games), index=games.index, columns=PROB_COLUMNS)


GAMES = pd.DataFrame({"x": [1, 2, 3]}, index=[10, 11, 12])


def test_equal_weights_average_the_probabilities_and_keep_the_index():
    blend = Blend([Fixed([0.6, 0.3, 0.1]), Fixed([0.2, 0.3, 0.5])]).fit(GAMES)

    probs = blend.predict_proba(GAMES)

    assert probs.index.tolist() == [10, 11, 12] and list(probs.columns) == PROB_COLUMNS
    assert probs.iloc[0].tolist() == pytest.approx([0.4, 0.3, 0.3])
    assert probs.sum(axis=1).tolist() == pytest.approx([1.0] * 3)


def test_weights_are_normalised_and_applied_to_the_right_model():
    blend = Blend([Fixed([1.0, 0.0, 0.0]), Fixed([0.0, 0.0, 1.0])], weights=[3, 1]).fit(GAMES)

    assert blend.weights.tolist() == pytest.approx([0.75, 0.25])
    assert blend.predict_proba(GAMES).iloc[0].tolist() == pytest.approx([0.75, 0.0, 0.25])


def test_fit_trains_every_component():
    parts = [Fixed([1 / 3] * 3), Fixed([1 / 3] * 3)]

    Blend(parts).fit(GAMES)

    assert all(part.fitted for part in parts)


ONE = Fixed([1, 0, 0])


@pytest.mark.parametrize(
    ("models", "weights"),
    [([], None), ([ONE], [1, 2]), ([ONE], [-1]), ([ONE], [0])],
)
def test_invalid_blends_are_rejected(models, weights):
    with pytest.raises(ValueError):
        Blend(models, weights)


def test_blend_of_real_models_is_valid_and_never_worse_than_the_average_loss():
    from matchpredictor.evaluation.metrics import log_loss
    from matchpredictor.models import DixonColes, FrequencyBaseline
    from tests.test_poisson import simulate

    games, _, _ = simulate(seasons=4, seed=5)
    train, test = games[games["season"] < "s3"], games[games["season"] == "s3"]
    dc, freq = DixonColes(), FrequencyBaseline()

    mixed = Blend([dc, freq]).fit(train).predict_proba(test)
    losses = [log_loss(m.predict_proba(test), test["result"]) for m in (dc, freq)]

    assert np.allclose(mixed.sum(axis=1), 1.0)
    assert log_loss(mixed, test["result"]) <= np.mean(losses) + 1e-12  # convexidad de -log
