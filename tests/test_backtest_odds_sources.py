import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "backtest_odds_sources", Path(__file__).resolve().parents[1] / "scripts" / "backtest_odds_sources.py"
)
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)


def test_brier_and_log_loss_perfect_and_coin_flip():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert bt.brier(np.array([1.0, 0.0, 1.0, 0.0]), y) == 0.0
    assert bt.brier(np.full(4, 0.5), y) == pytest.approx(0.25)
    assert bt.log_loss(np.full(4, 0.5), y) == pytest.approx(np.log(2))


def test_accuracy_ignores_exact_coin_flips():
    p = np.array([0.7, 0.3, 0.5])
    y = np.array([1.0, 0.0, 1.0])  # both decided games called correctly
    assert bt.accuracy(p, y) == 1.0


def test_calibration_folds_underdog_side_onto_favored_side():
    # p=0.2 means the model favors the *other* team at 80%; that side won (y=0 for ours)
    cal = bt.calibration(np.array([0.2]), np.array([0.0]))
    assert cal.iloc[0]["predicted"] == pytest.approx(0.8)
    assert cal.iloc[0]["actual"] == 1.0


def test_paired_gap_sign_and_interval():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400).astype(float)
    sharp = np.clip(y * 0.8 + 0.1, 0, 1)  # informative
    flat = np.full(400, 0.5)
    gap = bt.paired_brier_gap(sharp, flat, y, n_boot=500)
    assert gap["gap"] < 0 and gap["hi"] < 0  # sharp clearly better than a coin flip


def test_best_blend_weight_picks_the_better_source():
    y = np.array([1.0, 0.0, 1.0, 1.0])
    good, bad = np.array([0.9, 0.1, 0.9, 0.9]), np.full(4, 0.5)
    table = bt.best_blend_weight(good, bad, y)
    assert table.loc[table["brier"].idxmin(), "w_a"] == 1.0


def test_norm_aliases_washington_and_jacksonville():
    assert bt.norm("Was") == bt.norm("WSH") == "WAS"
    assert bt.norm("jax") == bt.norm("JAC") == "JAX"


class _FakeEspn(bt.EspnHistory):
    def __init__(self):
        pass

    def week_events(self, year, week):
        return [{"id": "1", "home": "ATL", "away": "DET"}]

    def predictor_home_prob(self, event_id):
        return 0.195

    def first_play_home_prob(self, event_id):
        return None


def test_attach_espn_reorients_home_prob_to_the_favorite():
    games = pd.DataFrame([{"year": 2025, "week": 1, "favorite": "Det", "underdog": "Atl",
                           "yahoo_p": 0.7, "fav_won": 1}])
    out = bt.attach_espn(games, _FakeEspn(), workers=1)
    assert out.at[0, "espn_pred_p"] == pytest.approx(0.805)  # favorite is the away team
    assert pd.isna(out.at[0, "espn_wp0_p"])
