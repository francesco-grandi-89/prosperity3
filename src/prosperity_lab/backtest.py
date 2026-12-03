"""Event-driven backtester for Prosperity 3 algorithms on historical data.

Matching rules (a simplified version of the exchange of the competition):

1. Each timestamp the algorithm sees the three-level order book of every
   product and returns orders.
2. If the orders for a product could push the position beyond its limit,
   all orders for that product are cancelled (competition rule).
3. Orders that cross the book are filled immediately against the displayed
   levels, at the book price.
4. The remaining volume is matched against the market trades printed at the
   same timestamp: a buy at price ``p`` fills against trades at prices ``<= p``
   (sells: ``>= p``), at the order price, up to the traded quantity.
5. Conversions (MAGNIFICENT_MACARONS) can only reduce the position, at most
   ``conversion_limit`` units per timestamp, at the foreign price including
   transport fees and tariffs; long positions pay a storage fee per tick.

Profit and loss is cash plus the position marked to the mid price.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import datamodel
from .datamodel import ConversionObservation, Observation, Order, OrderDepth, Trade, TradingState
from .data import load_observations, load_prices, load_trades

__all__ = ["POSITION_LIMITS", "BacktestResult", "load_trader", "run_backtest"]

POSITION_LIMITS = {
    "RAINFOREST_RESIN": 50, "KELP": 50, "SQUID_INK": 50,
    "CROISSANTS": 250, "JAMS": 350, "DJEMBES": 60,
    "PICNIC_BASKET1": 60, "PICNIC_BASKET2": 100,
    "VOLCANIC_ROCK": 400,
    "VOLCANIC_ROCK_VOUCHER_9500": 200, "VOLCANIC_ROCK_VOUCHER_9750": 200,
    "VOLCANIC_ROCK_VOUCHER_10000": 200, "VOLCANIC_ROCK_VOUCHER_10250": 200,
    "VOLCANIC_ROCK_VOUCHER_10500": 200,
    "MAGNIFICENT_MACARONS": 75,
}
CONVERTIBLE = "MAGNIFICENT_MACARONS"


@dataclass
class BacktestResult:
    """PnL time series per product, final positions and executed trades."""

    pnl: pd.DataFrame  # index: timestamp, columns: products
    positions: dict[str, int]
    trades: list[Trade] = field(default_factory=list)

    @property
    def final_pnl(self) -> pd.Series:
        return self.pnl.iloc[-1]

    @property
    def total(self) -> float:
        return float(self.final_pnl.sum())


def load_trader(path: str | Path) -> Callable[[], object]:
    """Factory of fresh ``Trader`` instances from a submission file.

    Submissions often keep their state in class attributes, so the module is
    re-imported for every backtest to start from a clean state.
    """
    path = Path(path)
    sys.modules.setdefault("datamodel", datamodel)

    def factory():
        spec = importlib.util.spec_from_file_location(f"submission_{id(object())}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Trader()

    return factory


def _order_depth(rows: pd.DataFrame) -> OrderDepth:
    od = OrderDepth()
    for lvl in (1, 2, 3):
        bp, bv = rows[f"bid_price_{lvl}"], rows[f"bid_volume_{lvl}"]
        ap, av = rows[f"ask_price_{lvl}"], rows[f"ask_volume_{lvl}"]
        if not np.isnan(bp):
            od.buy_orders[int(bp)] = int(bv)
        if not np.isnan(ap):
            od.sell_orders[int(ap)] = -int(av)
    return od


def run_backtest(
    trader_factory: Callable[[], object],
    data_dir: str | Path,
    round_: int,
    day: int,
    limits: dict[str, int] | None = None,
    conversion_limit: int = 10,
    storage_fee: float = 0.1,
    match_trades: bool = True,
    quiet: bool = True,
) -> BacktestResult:
    """Run one day of historical data through a trader.

    With ``match_trades=False`` only orders crossing the displayed book are
    filled (a conservative lower bound on passive market-making profits).
    """
    limits = {**POSITION_LIMITS, **(limits or {})}
    prices = load_prices(data_dir, round_, [day])
    trades = load_trades(data_dir, round_, [day])
    try:
        obs = load_observations(data_dir, round_, [day]).set_index("timestamp")
    except FileNotFoundError:
        obs = None

    books = {ts: g.set_index("product") for ts, g in prices.groupby("timestamp")}
    market = {ts: g for ts, g in trades.groupby("timestamp")}
    products = sorted(prices["product"].unique())

    trader = trader_factory()
    position = defaultdict(int)
    cash = defaultdict(float)
    own_prev: dict[str, list[Trade]] = {}
    market_prev: dict[str, list[Trade]] = {}
    trader_data = ""
    pnl_rows, executed = [], []

    for ts in sorted(books):
        book = books[ts]
        depths = {p: _order_depth(book.loc[p]) for p in book.index}
        observations = Observation()
        if obs is not None and ts in obs.index:
            o = obs.loc[ts]
            observations.conversionObservations[CONVERTIBLE] = ConversionObservation(
                *(float(o[c]) for c in ("bidPrice", "askPrice", "transportFees", "exportTariff",
                                        "importTariff", "sugarPrice", "sunlightIndex")))
        state = TradingState(trader_data, int(ts), {}, depths, own_prev, market_prev,
                             dict(position), observations)
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            out = trader.run(state)
        orders, conversions, trader_data = out if isinstance(out, tuple) and len(out) == 3 else (out, 0, "")

        own_now: dict[str, list[Trade]] = defaultdict(list)
        mkt_now = market.get(ts)
        for product, olist in (orders or {}).items():
            if not olist or product not in depths:
                continue
            lim = limits[product]
            buys = sum(o.quantity for o in olist if o.quantity > 0)
            sells = -sum(o.quantity for o in olist if o.quantity < 0)
            if position[product] + buys > lim or position[product] - sells < -lim:
                continue  # competition rule: the whole order list is rejected
            remaining_trades = [] if (mkt_now is None or not match_trades) else [
                [r.price, r.quantity] for r in mkt_now[mkt_now.symbol == product].itertuples()]
            for o in olist:
                fills = _match(o, depths[product], remaining_trades)
                for price, qty in fills:
                    position[product] += qty
                    cash[product] -= price * qty
                    t = Trade(product, price, qty, "SUBMISSION" if qty > 0 else "",
                              "" if qty > 0 else "SUBMISSION", int(ts))
                    own_now[product].append(t)
                    executed.append(t)

        # conversions: only to reduce an existing position
        if conversions and CONVERTIBLE in observations.conversionObservations:
            co = observations.conversionObservations[CONVERTIBLE]
            pos = position[CONVERTIBLE]
            n = int(np.clip(conversions, -min(max(pos, 0), conversion_limit), min(max(-pos, 0), conversion_limit)))
            if n > 0:  # buy abroad to cover a short
                cash[CONVERTIBLE] -= n * (co.askPrice + co.transportFees + co.importTariff)
            elif n < 0:  # sell abroad to close a long
                cash[CONVERTIBLE] -= n * (co.bidPrice - co.transportFees - co.exportTariff)
            position[CONVERTIBLE] += n
        if position[CONVERTIBLE] > 0:
            cash[CONVERTIBLE] -= storage_fee * position[CONVERTIBLE]

        mids = book["mid_price"]
        pnl_rows.append({p: cash[p] + position[p] * mids.get(p, np.nan) for p in products} | {"timestamp": ts})
        own_prev = dict(own_now)
        market_prev = {} if mkt_now is None else {
            s: [Trade(s, r.price, r.quantity, str(r.buyer), str(r.seller), int(ts)) for r in g.itertuples()]
            for s, g in mkt_now.groupby("symbol")}

    pnl = pd.DataFrame(pnl_rows).set_index("timestamp").fillna(0.0)
    return BacktestResult(pnl, dict(position), executed)


def _match(order: Order, depth: OrderDepth, market_trades: list[list[float]]) -> list[tuple[float, int]]:
    """Fill ``order`` against the book, then against the market trades (mutated)."""
    fills = []
    qty = abs(order.quantity)
    if order.quantity > 0:
        for price in sorted(depth.sell_orders):
            if price > order.price or qty == 0:
                break
            take = min(qty, -depth.sell_orders[price])
            if take:
                fills.append((price, take))
                depth.sell_orders[price] += take
                qty -= take
        for tr in market_trades:
            if qty == 0:
                break
            if tr[0] <= order.price and tr[1] > 0:
                take = min(qty, int(tr[1]))
                fills.append((order.price, take))
                tr[1] -= take
                qty -= take
        return fills
    for price in sorted(depth.buy_orders, reverse=True):
        if price < order.price or qty == 0:
            break
        take = min(qty, depth.buy_orders[price])
        if take:
            fills.append((price, -take))
            depth.buy_orders[price] -= take
            qty -= take
    for tr in market_trades:
        if qty == 0:
            break
        if tr[0] >= order.price and tr[1] > 0:
            take = min(qty, int(tr[1]))
            fills.append((order.price, -take))
            tr[1] -= take
            qty -= take
    return fills
