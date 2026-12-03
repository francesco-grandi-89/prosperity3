"""Backtest the submitted algorithm on the round-4 data.

    python examples/run_backtest.py                      # days 1-3, summary table + figure
    python examples/run_backtest.py --days 2 --no-trade-matching
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prosperity_lab.backtest import load_trader, run_backtest
from prosperity_lab.data import DEFAULT_DATA_DIR

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "Resin + Kelp (market making)": ["RAINFOREST_RESIN", "KELP"],
    "Squid ink": ["SQUID_INK"],
    "Picnic baskets": ["PICNIC_BASKET1", "PICNIC_BASKET2", "CROISSANTS", "JAMS", "DJEMBES"],
    "Volcanic rock + vouchers": None,  # every VOLCANIC_ROCK* column
    "Macarons": ["MAGNIFICENT_MACARONS"],
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def grouped(pnl: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for name, cols in GROUPS.items():
        cols = cols or [c for c in pnl if c.startswith("VOLCANIC_ROCK")]
        out[name] = pnl[[c for c in cols if c in pnl]].sum(axis=1)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trader", default=ROOT / "submission" / "trader.py")
    ap.add_argument("--days", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--no-trade-matching", action="store_true",
                    help="fill only orders that cross the displayed book")
    args = ap.parse_args()

    factory = load_trader(args.trader)
    results = {d: run_backtest(factory, DEFAULT_DATA_DIR, 4, d,
                               match_trades=not args.no_trade_matching) for d in args.days}
    table = pd.DataFrame({f"day {d}": r.final_pnl for d, r in results.items()})
    table["total"] = table.sum(axis=1)
    print(table.round(0).astype(int).to_string())
    print("\nTotal:", int(table["total"].sum()))

    # cumulative PnL by strategy across consecutive days
    curves, offset = [], None
    for d, r in results.items():
        g = grouped(r.pnl)
        g.index = (d - 1) + g.index / 1_000_000
        if offset is not None:
            g = g + offset
        offset = g.iloc[-1]
        curves.append(g)
    curves = pd.concat(curves) / 1000
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    vr = "Volcanic rock + vouchers"
    a.plot(curves.index, curves[vr].to_numpy(), color=COLORS[3], lw=1.2)
    a.set(title=vr + " (directional)", ylabel="cumulative PnL (thousand SeaShells)")
    for (name, s), c in zip(curves.items(), COLORS):
        if name != vr:
            b.plot(s.index, s.to_numpy(), color=c, lw=1.4, label=name)
    b.set(title="All other products")
    b.legend(loc="upper left", fontsize=8)
    for ax in (a, b):
        for d in range(1, len(results)):
            ax.axvline(d, color="#999999", lw=0.6, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_xlabel("day")
        ax.set_xticks(np.arange(len(results)) + 0.5, [str(d) for d in results])
    fig.suptitle("Backtest of the round-4 submission (mark-to-mid)")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "backtest_pnl.png", dpi=130)


if __name__ == "__main__":
    main()
