"""Modelo de goles de Dixon-Coles (1997): cada equipo tiene un ataque y una defensa, y los goles
de cada lado siguen una Poisson. De los goles esperados sale la distribución de marcadores y de
ahí el 1X2.

    goles del local     ~ Poisson(exp(mu + h + ataque_local − defensa_visitante))
    goles del visitante ~ Poisson(exp(mu     + ataque_visitante − defensa_local))

Detalles del modelo:

* **Un ajuste por división.** Los equipos de La Liga y de Segunda solo se enfrentan entre sí
  dentro de su división, así que sus fuerzas no son comparables entre divisiones.
* **Peso por antigüedad.** Un partido pesa ``0,5 ** (días / semivida)``: lo reciente cuenta más.
* **Regularización.** Una penalización ridge lleva los ataques y defensas hacia 0 (el equipo
  medio). Equivale a suponer que la fuerza de un equipo tiene una desviación típica de
  ``1/sqrt(2*ridge)`` en escala logarítmica. Los equipos sin partidos en la ventana (recién
  ascendidos) se tratan como equipo medio de su división: es una limitación conocida, porque
  suelen ser más débiles.
* **Corrección de marcadores bajos** (``rho``): en el fútbol hay más 0-0 y 1-1, y menos 1-0 y 0-1,
  de lo que dice una Poisson independiente.

Interfaz como el resto de modelos: ``fit(games)`` y ``predict_proba(games)`` con ``games`` con
``division``, ``date``, ``home_team``, ``away_team`` y (para ajustar) ``home_goals`` y
``away_goals``. No usa Elo ni cuotas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from matchpredictor.evaluation.metrics import PROB_COLUMNS

_RHO_LIMIT = 0.3
_MIN_MATCHES = 30


@dataclass
class _DivisionFit:
    teams: dict[str, int]
    attack: np.ndarray
    defence: np.ndarray
    mu: float
    home: float
    rho: float


def _tau(x: np.ndarray, y: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    """Factor de corrección de Dixon-Coles para los marcadores 0-0, 0-1, 1-0 y 1-1."""
    tau = np.ones_like(lam, dtype=float)
    tau = np.where((x == 0) & (y == 0), 1.0 - lam * mu * rho, tau)
    tau = np.where((x == 0) & (y == 1), 1.0 + lam * rho, tau)
    tau = np.where((x == 1) & (y == 0), 1.0 + mu * rho, tau)
    return np.where((x == 1) & (y == 1), 1.0 - rho, tau)


class DixonColes:
    def __init__(
        self,
        half_life_days: float = 365.0,
        window_days: int = 1095,
        ridge: float = 5.0,
        use_rho: bool = True,
        max_goals: int = 10,
    ):
        self.half_life_days = half_life_days
        self.window_days = window_days
        self.ridge = ridge
        self.use_rho = use_rho
        self.max_goals = max_goals

    # --- ajuste ----------------------------------------------------------------------------
    def fit(self, games: pd.DataFrame) -> DixonColes:
        reference = games["date"].max()
        self.reference_date_ = reference
        self.fits_: dict[str, _DivisionFit] = {}
        for division, group in games.groupby("division"):
            recent = group[group["date"] > reference - pd.Timedelta(days=self.window_days)]
            if len(recent) >= _MIN_MATCHES:
                self.fits_[str(division)] = self._fit_division(recent, reference)
        if not self.fits_:
            raise ValueError("No hay partidos suficientes para ajustar el modelo de goles")
        return self

    def _fit_division(self, games: pd.DataFrame, reference: pd.Timestamp) -> _DivisionFit:
        teams = {
            name: i
            for i, name in enumerate(sorted(set(games["home_team"]) | set(games["away_team"])))
        }
        n = len(teams)
        home = games["home_team"].map(teams).to_numpy()
        away = games["away_team"].map(teams).to_numpy()
        x = games["home_goals"].to_numpy(dtype=float)
        y = games["away_goals"].to_numpy(dtype=float)
        age = (reference - games["date"]).dt.days.to_numpy(dtype=float)
        weight = 0.5 ** (age / self.half_life_days)
        log_fact = gammaln(x + 1) + gammaln(y + 1)

        def negative_log_likelihood(theta: np.ndarray) -> float:
            attack, defence = theta[:n], theta[n : 2 * n]
            mu, adv, rho = theta[2 * n], theta[2 * n + 1], theta[2 * n + 2]
            log_lh = mu + adv + attack[home] - defence[away]
            log_la = mu + attack[away] - defence[home]
            lam, mean_away = np.exp(log_lh), np.exp(log_la)
            log_pois = x * log_lh - lam - log_fact + y * log_la - mean_away
            if self.use_rho:
                log_pois = log_pois + np.log(np.clip(_tau(x, y, lam, mean_away, rho), 1e-9, None))
            penalty = self.ridge * (np.sum(attack**2) + np.sum(defence**2))
            return float(-(weight * log_pois).sum() + penalty)

        start = np.zeros(2 * n + 3)
        start[2 * n] = np.log(max(x.mean() + y.mean(), 0.5) / 2)
        bounds = [(None, None)] * (2 * n + 2) + [
            (-_RHO_LIMIT, _RHO_LIMIT) if self.use_rho else (0.0, 0.0)
        ]
        result = minimize(negative_log_likelihood, start, method="L-BFGS-B", bounds=bounds)
        theta = result.x
        return _DivisionFit(
            teams=teams,
            attack=theta[:n],
            defence=theta[n : 2 * n],
            mu=float(theta[2 * n]),
            home=float(theta[2 * n + 1]),
            rho=float(theta[2 * n + 2]),
        )

    # --- predicción ------------------------------------------------------------------------
    def expected_goals(self, games: pd.DataFrame) -> pd.DataFrame:
        """Goles esperados de local y visitante (``lambda_home``, ``lambda_away``)."""
        out = pd.DataFrame(index=games.index, columns=["lambda_home", "lambda_away"], dtype=float)
        for division, group in games.groupby("division"):
            fit = self._fit_for(str(division))
            a_home, d_home = self._strength(fit, group["home_team"])
            a_away, d_away = self._strength(fit, group["away_team"])
            out.loc[group.index, "lambda_home"] = np.exp(fit.mu + fit.home + a_home - d_away)
            out.loc[group.index, "lambda_away"] = np.exp(fit.mu + a_away - d_home)
        return out

    def _fit_for(self, division: str) -> _DivisionFit:
        if division not in self.fits_:
            raise ValueError(f"El modelo de goles no está ajustado para la división {division}")
        return self.fits_[division]

    @staticmethod
    def _strength(fit: _DivisionFit, names: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Ataque y defensa de cada equipo; los desconocidos valen 0 (equipo medio)."""
        index = names.map(fit.teams)
        known = index.notna().to_numpy()
        position = index.fillna(0).astype(int).to_numpy()
        return np.where(known, fit.attack[position], 0.0), np.where(
            known, fit.defence[position], 0.0
        )

    def predict_proba(self, games: pd.DataFrame) -> pd.DataFrame:
        goals = self.expected_goals(games)
        probs = np.empty((len(games), 3))
        for division in games["division"].unique():
            rows = (games["division"] == division).to_numpy()
            rho = self._fit_for(str(division)).rho
            lam = goals.loc[games.index[rows], "lambda_home"].to_numpy()
            mean_away = goals.loc[games.index[rows], "lambda_away"].to_numpy()
            probs[rows] = self._outcome_probabilities(lam, mean_away, rho)
        return pd.DataFrame(probs, index=games.index, columns=PROB_COLUMNS)

    def _outcome_probabilities(self, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
        k = np.arange(self.max_goals + 1)
        log_k = gammaln(k + 1)
        pmf_home = np.exp(k * np.log(lam)[:, None] - lam[:, None] - log_k)
        pmf_away = np.exp(k * np.log(mu)[:, None] - mu[:, None] - log_k)
        grid = pmf_home[:, :, None] * pmf_away[:, None, :]
        if self.use_rho:
            for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
                grid[:, x, y] *= np.clip(_tau(np.array(x), np.array(y), lam, mu, rho), 1e-9, None)
        grid /= grid.sum(axis=(1, 2), keepdims=True)
        home_win = np.tril(np.ones_like(grid[0]), -1).astype(bool)  # filas > columnas
        draw = np.eye(self.max_goals + 1, dtype=bool)
        away_win = np.triu(np.ones_like(grid[0]), 1).astype(bool)
        return np.column_stack([grid[:, mask].sum(axis=1) for mask in (home_win, draw, away_win)])

    # --- inspección ------------------------------------------------------------------------
    def team_table(self, division: str) -> pd.DataFrame:
        """Ataque, defensa y fuerza total (ataque + defensa) de cada equipo de una división."""
        fit = self._fit_for(division)
        table = pd.DataFrame(
            {"team": list(fit.teams), "attack": fit.attack, "defence": fit.defence}
        )
        table["strength"] = table["attack"] + table["defence"]
        return table.sort_values("strength", ascending=False, ignore_index=True)
