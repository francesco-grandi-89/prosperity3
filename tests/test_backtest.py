"""Unit tests of the matching engine on hand-made order books."""

import textwrap

import pandas as pd
import pytest

from prosperity_lab.backtest import _match, load_trader, run_backtest
from prosperity_lab.datamodel import Order, OrderDepth


def book():
    return OrderDepth(buy_orders={99: 5, 98: 10}, sell_orders={101: -4, 102: -10})


def test_buy_sweeps_book_levels_up_to_limit_price():
    fills = _match(Order("X", 102, 7), book(), [])
    assert fills == [(101, 4), (102, 3)]


def test_sell_stops_at_limit_price():
    fills = _match(Order("X", 99, -8), book(), [])
    assert fills == [(99, -5)]


def test_resting_order_fills_against_market_trades_at_own_price():
    trades = [[100.0, 3], [98.0, 10]]
    fills = _match(Order("X", 100, 6), book(), trades)
    # nothing crosses the book (best ask 101); trades at <= 100 fill at 100
    assert fills == [(100, 3), (100, 3)]
    assert trades == [[100.0, 0], [98.0, 7]]


def _write_day(tmp_path, rows, trades=()):
    d = tmp_path / "round9"
    d.mkdir()
    cols = ["day", "timestamp", "product"] + [f"{s}_{k}_{i}" for s in ("bid", "ask")
                                               for i in (1, 2, 3) for k in ("price", "volume")]
    recs = []
    for ts, bid, ask in rows:
        r = dict(day=1, timestamp=ts, product="KELP", bid_price_1=bid, bid_volume_1=10,
                 ask_price_1=ask, ask_volume_1=10, mid_price=(bid + ask) / 2, profit_and_loss=0)
        recs.append(r)
    df = pd.DataFrame(recs).reindex(columns=cols + ["mid_price", "profit_and_loss"])
    df.to_csv(d / "prices_round_9_day_1.csv", sep=";", index=False)
    pd.DataFrame(list(trades), columns=["timestamp", "buyer", "seller", "symbol", "currency", "price", "quantity"]
                 ).to_csv(d / "trades_round_9_day_1.csv", sep=";", index=False)
    return tmp_path


@pytest.fixture
def buy_once_trader(tmp_path):
    f = tmp_path / "trader.py"
    f.write_text(textwrap.dedent("""
        from datamodel import Order
        class Trader:
            done = False
            def run(self, state):
                if Trader.done:
                    return {}, 0, ""
                Trader.done = True
                return {"KELP": [Order("KELP", 101, QTY)]}, 0, ""
    """))
    return f


def test_pnl_is_marked_to_mid(tmp_path, buy_once_trader):
    buy_once_trader.write_text(buy_once_trader.read_text().replace("QTY", "5"))
    data = _write_day(tmp_path, [(0, 99, 101), (100, 104, 106)])
    res = run_backtest(load_trader(buy_once_trader), data, 9, 1)
    assert res.positions["KELP"] == 5
    assert res.final_pnl["KELP"] == pytest.approx(5 * (105 - 101))


def test_orders_beyond_position_limit_are_cancelled(tmp_path, buy_once_trader):
    buy_once_trader.write_text(buy_once_trader.read_text().replace("QTY", "60"))
    data = _write_day(tmp_path, [(0, 99, 101), (100, 104, 106)])
    res = run_backtest(load_trader(buy_once_trader), data, 9, 1)
    assert res.positions["KELP"] == 0  # KELP limit is 50


def test_trader_state_is_reset_between_runs(tmp_path, buy_once_trader):
    buy_once_trader.write_text(buy_once_trader.read_text().replace("QTY", "5"))
    data = _write_day(tmp_path, [(0, 99, 101), (100, 104, 106)])
    factory = load_trader(buy_once_trader)
    first = run_backtest(factory, data, 9, 1)
    second = run_backtest(factory, data, 9, 1)  # class attribute `done` must start False again
    assert first.positions == second.positions
