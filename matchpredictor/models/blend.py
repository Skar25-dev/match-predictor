"""Mezcla de modelos: media ponderada de las probabilidades de varios modelos.

Con pesos iguales es la mezcla más simple posible. Los pesos se fijan de antemano (no se
ajustan con los datos de evaluación), para que la comparación con sus componentes sea honesta.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from matchpredictor.evaluation.metrics import PROB_COLUMNS


class Blend:
    def __init__(self, models: Sequence[object], weights: Sequence[float] | None = None):
        if not models:
            raise ValueError("Hace falta al menos un modelo para mezclar")
        weights = list(weights) if weights is not None else [1.0] * len(models)
        if len(weights) != len(models) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError(
                "Los pesos deben ser no negativos, sumar más de 0 y haber uno por modelo"
            )
        self.models = list(models)
        self.weights = np.array(weights, dtype=float) / sum(weights)

    def fit(self, games: pd.DataFrame) -> Blend:
        for model in self.models:
            model.fit(games)
        return self

    def predict_proba(self, games: pd.DataFrame) -> pd.DataFrame:
        parts = [model.predict_proba(games)[PROB_COLUMNS].to_numpy() for model in self.models]
        mixed = sum(w * p for w, p in zip(self.weights, parts, strict=True))
        return pd.DataFrame(mixed, index=games.index, columns=PROB_COLUMNS)
