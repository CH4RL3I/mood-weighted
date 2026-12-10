from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from sentport import stats as performance
from sentport.stats import (
    bucket_returns,
    ic_stats,
    max_drawdown,
    sharpe_ci,
    spearman_ic,
    stationary_bootstrap_idx,
)


@pytest.mark.parametrize(
    ("returns", "expected"),
    [
        ([-0.20, 0.25], -0.20),
        ([0.25, -0.20, -0.10, 0.20], -0.28),
        ([0.10, 0.00, 0.05], 0.00),
    ],
)
def test_max_drawdown_includes_starting_capital(returns, expected):
    assert max_drawdown(pd.Series(returns)) == pytest.approx(expected)


def test_paired_sharpe_difference_for_scaled_returns_is_zero():
    returns = np.linspace(-0.02, 0.04, 24)
    result = sharpe_ci(
        pd.DataFrame({"reference": returns, "scaled": 2 * returns}),
        ref="reference",
        reps=100,
        seed=7,
    )

    assert result.loc["scaled", "sharpe_lo"] == pytest.approx(result.loc["reference", "sharpe_lo"])
    assert result.loc["scaled", "sharpe_hi"] == pytest.approx(result.loc["reference", "sharpe_hi"])
    assert result.loc["scaled", "dsharpe_lo"] == pytest.approx(0.0)
    assert result.loc["scaled", "dsharpe_hi"] == pytest.approx(0.0)
    assert pd.isna(result.loc["reference", "p_better"])


def test_spearman_ic_accepts_five_complete_pairs():
    signal = pd.Series([1, 2, 3, 4, 5, 6])
    forward_returns = pd.Series([5, 4, 3, 2, 1, np.nan])

    assert spearman_ic(signal, forward_returns) == pytest.approx(-1.0)
    assert np.isnan(spearman_ic(signal, forward_returns.mask(signal == 1)))


def test_ic_hit_rate_excludes_zero_and_missing_values():
    stats = ic_stats(pd.Series([0.3, 0.1, 0.0, -0.2, np.nan]), reps=100)

    assert stats["n"] == 4
    assert stats["mean_ic"] == pytest.approx(0.05)
    assert stats["hit_rate"] == pytest.approx(0.5)


def test_sharpe_bounds_annualize_sample_std_and_ties_are_not_wins(monkeypatch):
    def fixed_samples(n, reps, mean_block, rng):
        assert (n, reps, mean_block) == (3, 2, 4.0)
        return np.array([[0, 0, 1], [1, 1, 2]])

    monkeypatch.setattr(performance, "stationary_bootstrap_idx", fixed_samples)
    returns = pd.DataFrame({"strategy": [0.0, 0.02, -0.02], "reference": [0.0, 0.02, 0.04]})
    result = sharpe_ci(returns, ref="reference", reps=2, mean_block=4.0)

    annualization = np.sqrt(252 / 3)
    assert result.loc["reference", "sharpe_lo"] == pytest.approx(1.075 * annualization)
    assert result.loc["reference", "sharpe_hi"] == pytest.approx(3.925 * annualization)
    assert result.loc["strategy", "dsharpe_lo"] == pytest.approx(-3.4125 * annualization)
    assert result.loc["strategy", "dsharpe_hi"] == pytest.approx(-0.0875 * annualization)
    assert result.loc["strategy", "p_better"] == 0.0


def test_stationary_bootstrap_restarts_only_below_threshold_and_wraps_blocks():
    rng = Mock(spec=np.random.Generator)
    rng.integers.side_effect = [np.array([3, 0]), np.array([[0, 3, 0, 3], [0, 2, 1, 1]])]
    rng.random.return_value = np.array([[0, 0.51, 0.49, 0.50], [0, 0.49, 0.50, 0.51]])

    result = stationary_bootstrap_idx(4, reps=2, mean_block=2.0, rng=rng)

    np.testing.assert_array_equal(result, [[3, 0, 0, 1], [0, 2, 3, 0]])


def test_bucket_returns_center_each_date_and_skip_underfilled_dates():
    panel = pd.DataFrame(
        {"date": [1, 1, 2, 2, 3], "signal": [2, 1, 1, 2, 1], "fwd": [0.03, 0.01, 0.02, 0.06, 0.90]}
    )

    table, spread = bucket_returns(panel, n_bins=2)

    assert table["mean"].tolist() == pytest.approx([-0.015, 0.015])
    assert table["count"].tolist() == [2, 2]
    assert table["se"].tolist() == pytest.approx([0.005, 0.005])
    assert spread.index.tolist() == [1, 2]
    assert spread.tolist() == pytest.approx([0.02, 0.04])
