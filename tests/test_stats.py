import numpy as np
import pandas as pd
import pytest

from sentport.stats import max_drawdown, sharpe_ci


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
