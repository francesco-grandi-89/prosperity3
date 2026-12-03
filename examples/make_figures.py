"""Produce the figures of the README from the round-4 data.

    python examples/make_figures.py            # writes figures/*.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prosperity_lab.analysis import (
    BASKETS, autocorr, basket_spread, conversion_edges, cross_correlation, filtered_mid,
    fit_smile, macarons_frame, volatility_smile,
)
from prosperity_lab.data import DEFAULT_DATA_DIR, load_observations, load_prices, mid_prices

OUT = Path(__file__).resolve().parents[1] / "figures"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.4,
})


def kelp(prices, mids):
    naive = mids["KELP"]
    filt = filtered_mid(prices, "KELP")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
    win = slice(0, 300)
    t = naive.loc[1].index[win] / 100
    a.step(t, naive.loc[1].to_numpy()[win], where="post", color=MUTED, lw=1, label="naive mid (best quotes)")
    a.step(t, filt.loc[1].to_numpy()[win], where="post", color=BLUE, label="mid of quotes with volume ≥ 15")
    a.set(xlabel="tick (day 1)", ylabel="price", title="KELP: the naive mid is mostly bid-ask bounce")
    a.legend(loc="upper left")
    lags = np.arange(1, 6)
    acf_n = autocorr(np.diff(naive.loc[1].to_numpy()), 5)
    acf_f = autocorr(np.diff(filt.loc[1].to_numpy()), 5)
    b.bar(lags - 0.18, acf_n, 0.34, color=MUTED, label="naive mid")
    b.bar(lags + 0.18, acf_f, 0.34, color=BLUE, label="filtered mid")
    b.axhline(0, color=INK, lw=0.6)
    b.set(xlabel="lag (ticks)", ylabel="autocorrelation of Δmid", title="Autocorrelation of price changes")
    b.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "kelp_microstructure.png")


def baskets(mids):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=False)
    for ax, (name, color) in zip(axes, [("PICNIC_BASKET1", BLUE), ("PICNIC_BASKET2", ORANGE)]):
        s = basket_spread(mids, name)
        x = np.arange(len(s)) / 10_000
        ax.plot(x, s.to_numpy(), color=color, lw=0.8)
        for d in (1, 2):
            ax.axvline(d, color=MUTED, lw=0.6, ls=":")
        ax.axhline(0, color=INK, lw=0.6)
        recipe = " + ".join(f"{w} {c}" for c, w in BASKETS[name].items())
        ax.set_title(f"{name} − ({recipe})", fontsize=8)
        ax.set(xlabel="day", ylabel="spread")
        ax.set_xticks([0.5, 1.5, 2.5], ["1", "2", "3"])
    fig.tight_layout()
    fig.savefig(OUT / "basket_spreads.png")


def smile(mids):
    sm = volatility_smile(mids, tte_days=lambda d: 8 - d, step=20)
    coef = fit_smile(sm)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    colors = dict(zip(sorted(sm.strike.unique()), [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
    for k, g in sm.groupby("strike"):
        ax.scatter(g.m, g.iv, s=3, alpha=0.35, color=colors[k], label=f"K = {k}", rasterized=True)
    m = np.linspace(sm.m.min(), sm.m.max(), 200)
    ax.plot(m, np.polyval(coef, m), color=INK, lw=1.6,
            label=f"fit: {coef[0]:.3f} m² + {coef[1]:.3f} m + {coef[2]:.3f}")
    ax.set(xlabel="m = log(K/S) / √T", ylabel="implied volatility (annualised)",
           title="VOLCANIC_ROCK vouchers: implied-volatility smile")
    ax.set_ylim(0.1, 0.35)
    ax.legend(markerscale=4, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "volatility_smile.png")


def macarons(prices, obs):
    df = macarons_frame(prices, obs)
    xc = cross_correlation(df["mid_price"].diff(), df["sugarPrice"].diff(), 10)
    edges = conversion_edges(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.bar(xc.index, xc.to_numpy(), color=BLUE, width=0.7)
    a.axhline(0, color=INK, lw=0.6)
    a.set(xlabel="lag (ticks), > 0: sugar leads", ylabel="correlation",
          title="Δ MACARONS mid vs Δ sugar price")
    rel = df["ask_price_1"] - edges["import_cost"]
    b.hist(rel, bins=np.arange(-2, 14, 0.5), color=AQUA, edgecolor="white")
    b.set(xlabel="local best ask − import cost", ylabel="ticks",
          title="Room to sell locally above the import cost")
    fig.tight_layout()
    fig.savefig(OUT / "macarons.png")


def main():
    OUT.mkdir(exist_ok=True)
    prices = load_prices(DEFAULT_DATA_DIR, 4)
    obs = load_observations(DEFAULT_DATA_DIR, 4)
    mids = mid_prices(prices)
    kelp(prices, mids)
    baskets(mids)
    smile(mids)
    macarons(prices, obs)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
