"""Statistical analyses behind the trading strategies.

Every function takes the data frames returned by :mod:`prosperity_lab.data`
and returns plain numbers or data frames, so that results can be tested and
plotted separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

# --------------------------------------------------------------------------- #
# generic time-series tools
# --------------------------------------------------------------------------- #


def autocorr(x, max_lag: int = 10) -> np.ndarray:
    """Sample autocorrelation at lags 1..max_lag."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)] - np.nanmean(x)
    var = x @ x
    return np.array([x[:-k] @ x[k:] / var for k in range(1, max_lag + 1)])


def ar1_fit(x) -> tuple[float, float]:
    """Least-squares AR(1) ``x[t+1] - mu = phi (x[t] - mu) + eps``; returns (phi, mu)."""
    x = np.asarray(x, float)
    a, b = x[:-1], x[1:]
    phi, c = np.polyfit(a, b, 1)
    return float(phi), float(c / (1 - phi))


def half_life(x) -> float:
    """Mean-reversion half-life (in ticks) from an AR(1) fit."""
    phi, _ = ar1_fit(x)
    return float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.inf


def cross_correlation(x, y, max_lag: int = 20) -> pd.Series:
    """corr(x[t], y[t - lag]) for lag in [-max_lag, max_lag]; lag > 0 means y leads."""
    x, y = pd.Series(np.asarray(x, float)), pd.Series(np.asarray(y, float))
    return pd.Series({lag: x.corr(y.shift(lag)) for lag in range(-max_lag, max_lag + 1)})


# --------------------------------------------------------------------------- #
# KELP: microstructure noise in the mid price
# --------------------------------------------------------------------------- #


def filtered_mid(prices: pd.DataFrame, product: str, min_volume: int = 15) -> pd.Series:
    """Mid price of the best quotes with volume >= ``min_volume``.

    Small quotes placed inside the spread by noise bots make the naive mid
    jump back and forth; the large market-maker quotes are much more stable.
    Levels are scanned from 1 to 3; the series is forward filled.
    """
    p = prices[prices["product"] == product].sort_values(["day", "timestamp"])

    def best(row, side):
        for lvl in (1, 2, 3):
            if row[f"{side}_volume_{lvl}"] >= min_volume:
                return row[f"{side}_price_{lvl}"]
        return np.nan

    bid = p.apply(best, axis=1, side="bid")
    ask = p.apply(best, axis=1, side="ask")
    mid = ((bid + ask) / 2).to_numpy()
    return pd.Series(mid, index=pd.MultiIndex.from_frame(p[["day", "timestamp"]])).ffill()


def ar_oos(series_by_day: dict[int, np.ndarray], train: int, test: int, p: int = 1) -> dict:
    """Fit AR(p) on mid-price changes of day ``train``; out-of-sample R^2 on day ``test``.

    Also reports the R^2 of the zero forecast (always 0) for reference, so a
    positive value is genuine predictive power on unseen data.
    """

    def design(d):
        d = np.diff(np.asarray(d, float))
        X = np.column_stack([d[p - k - 1:len(d) - k - 1] for k in range(p)])
        return X, d[p:]

    Xtr, ytr = design(series_by_day[train])
    coef, *_ = np.linalg.lstsq(np.column_stack([Xtr, np.ones(len(Xtr))]), ytr, rcond=None)
    Xte, yte = design(series_by_day[test])
    pred = np.column_stack([Xte, np.ones(len(Xte))]) @ coef
    r2 = 1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2)
    return {"coef": coef[:-1], "intercept": coef[-1], "r2_oos": float(r2)}


# --------------------------------------------------------------------------- #
# picnic baskets: spread against the synthetic basket
# --------------------------------------------------------------------------- #

BASKETS = {
    "PICNIC_BASKET1": {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1},
    "PICNIC_BASKET2": {"CROISSANTS": 4, "JAMS": 2},
}


def basket_spread(mids: pd.DataFrame, basket: str) -> pd.Series:
    """Basket mid minus the mid of its constituents (wide mid table as input)."""
    synth = sum(w * mids[c] for c, w in BASKETS[basket].items())
    return (mids[basket] - synth).rename(f"{basket} spread")


def spread_stats(spread: pd.Series) -> pd.DataFrame:
    """Mean, std and AR(1) half-life of a spread, per day."""
    rows = {}
    for day, s in spread.groupby(level="day"):
        s = s.dropna().to_numpy()
        rows[day] = {"mean": s.mean(), "std": s.std(), "half_life_ticks": half_life(s)}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# VOLCANIC_ROCK vouchers: Black-Scholes implied volatility smile
# --------------------------------------------------------------------------- #

VOUCHER_STRIKES = {f"VOLCANIC_ROCK_VOUCHER_{k}": k for k in (9500, 9750, 10000, 10250, 10500)}


def bs_call(S, K, T, sigma, r: float = 0.0):
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_delta(S, K, T, sigma):
    d1 = (np.log(S / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1)


def implied_vol(price: float, S: float, K: float, T: float) -> float:
    """Black-Scholes implied volatility (NaN outside the no-arbitrage bounds)."""
    intrinsic = max(S - K, 0.0)
    if not (intrinsic < price < S) or T <= 0:
        return np.nan
    return brentq(lambda s: bs_call(S, K, T, s) - price, 1e-4, 5.0)


def volatility_smile(mids: pd.DataFrame, tte_days, step: int = 10, days_per_year: float = 365.0) -> pd.DataFrame:
    """Implied vol for every voucher, as a function of m = log(K/S)/sqrt(T).

    ``tte_days`` maps the data day to the days left to expiry at its start;
    within a day the time to expiry decreases linearly (1e6 timestamps = 1 day).
    T is measured in years of ``days_per_year`` days (annualised volatility).
    """
    rows = []
    sub = mids.iloc[::step]
    for (day, ts), row in sub.iterrows():
        T = (tte_days(day) - ts / 1_000_000) / days_per_year
        S = row["VOLCANIC_ROCK"]
        for name, K in VOUCHER_STRIKES.items():
            iv = implied_vol(row[name], S, K, T)
            rows.append({"day": day, "timestamp": ts, "strike": K, "m": np.log(K / S) / np.sqrt(T), "iv": iv})
    return pd.DataFrame(rows).dropna()


def fit_smile(smile: pd.DataFrame, deg: int = 2) -> np.ndarray:
    """Polynomial fit iv(m); coefficients with the highest power first."""
    return np.polyfit(smile["m"], smile["iv"], deg)


# --------------------------------------------------------------------------- #
# MAGNIFICENT_MACARONS: foreign market, sugar and sunlight
# --------------------------------------------------------------------------- #


def macarons_frame(prices: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    """Local MACARONS book joined with the conversion observations."""
    loc = prices[prices["product"] == "MAGNIFICENT_MACARONS"][
        ["day", "timestamp", "bid_price_1", "ask_price_1", "mid_price"]]
    return loc.merge(obs, on=["day", "timestamp"]).sort_values(["day", "timestamp"], ignore_index=True)


def conversion_edges(df: pd.DataFrame) -> pd.DataFrame:
    """Per-unit profit of the two conversion arbitrages, before any queue/fill risk.

    * import: buy abroad (ask + transport + import tariff), sell locally at the best bid;
    * export: buy locally at the best ask, sell abroad (bid - transport - export tariff).
    """
    import_cost = df["askPrice"] + df["transportFees"] + df["importTariff"]
    export_value = df["bidPrice"] - df["transportFees"] - df["exportTariff"]
    return pd.DataFrame({
        "import_edge": df["bid_price_1"] - import_cost,
        "export_edge": export_value - df["ask_price_1"],
        "import_cost": import_cost,
    })


def sugar_regression(df: pd.DataFrame) -> dict:
    """OLS of MACARONS mid on sugar price and sunlight index (levels)."""
    X = np.column_stack([df["sugarPrice"], df["sunlightIndex"], np.ones(len(df))])
    coef, *_ = np.linalg.lstsq(X, df["mid_price"], rcond=None)
    resid = df["mid_price"] - X @ coef
    r2 = 1 - resid.var() / df["mid_price"].var()
    return {"beta_sugar": coef[0], "beta_sunlight": coef[1], "intercept": coef[2],
            "r2": float(r2), "resid_std": float(resid.std())}
