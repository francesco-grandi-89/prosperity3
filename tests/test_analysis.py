import numpy as np
import pandas as pd
import pytest

from prosperity_lab.analysis import (
    ar1_fit, ar_oos, autocorr, bs_call, conversion_edges, cross_correlation, half_life, implied_vol,
)


def test_bid_ask_bounce_has_lag_one_autocorrelation_minus_half():
    # true price is a random walk, observed price = true + iid noise:
    # with noise >> signal, corr(Δp_t, Δp_{t-1}) -> -1/2
    rng = np.random.default_rng(0)
    p = np.cumsum(0.01 * rng.standard_normal(100_000)) + rng.standard_normal(100_000)
    assert autocorr(np.diff(p), 1)[0] == pytest.approx(-0.5, abs=0.02)


def test_ar1_and_half_life_recover_ou_parameters():
    rng = np.random.default_rng(1)
    phi, x = 0.9, np.zeros(50_000)
    for t in range(1, len(x)):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    est, mu = ar1_fit(x + 7.0)
    assert est == pytest.approx(phi, abs=0.01)
    assert mu == pytest.approx(7.0, abs=0.3)
    assert half_life(x) == pytest.approx(np.log(0.5) / np.log(phi), rel=0.1)


def test_ar_oos_on_independent_days():
    rng = np.random.default_rng(2)
    days = {d: np.cumsum(0.01 * rng.standard_normal(20_000)) + rng.standard_normal(20_000) for d in (1, 2)}
    r = ar_oos(days, 1, 2)
    assert r["coef"][0] == pytest.approx(-0.5, abs=0.03)
    assert r["r2_oos"] == pytest.approx(0.25, abs=0.03)


def test_implied_vol_inverts_black_scholes():
    S, K, T = 10_000, 10_250, 5 / 365
    price = float(bs_call(S, K, T, 0.17))
    assert implied_vol(price, S, K, T) == pytest.approx(0.17, abs=1e-8)
    assert np.isnan(implied_vol(S - K - 1, S + 0.0, K - 500, T))  # below intrinsic


def test_cross_correlation_detects_lead():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(5000)
    x = np.roll(y, 2)  # x[t] = y[t-2]: y leads by two ticks
    xc = cross_correlation(x, y, 4)
    assert xc.idxmax() == 2


def test_conversion_edges_sign_conventions():
    df = pd.DataFrame({"bid_price_1": [700.0], "ask_price_1": [702.0], "bidPrice": [690.0],
                       "askPrice": [691.5], "transportFees": [1.0], "exportTariff": [9.0],
                       "importTariff": [-3.0]})
    e = conversion_edges(df).iloc[0]
    assert e["import_cost"] == pytest.approx(691.5 + 1.0 - 3.0)  # a negative tariff is a subsidy
    assert e["import_edge"] == pytest.approx(700 - 689.5)
    assert e["export_edge"] == pytest.approx(690 - 1 - 9 - 702)
