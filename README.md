# prosperity3

Trading algorithm, backtester and market analysis for
[IMC Prosperity 3](https://prosperity.imc.com) (2025), a two-week algorithmic trading
challenge on a simulated exchange with fifteen products.

The repository contains:

* `submission/trader.py`: the algorithm submitted in round 4, unchanged;
* `src/prosperity_lab/`: a small Python package with
  * a backtester that replays the historical order books through any `Trader` class,
  * the statistical analyses that motivated each strategy;
* `examples/`: scripts that reproduce the results and figures below;
* `data/round4/`: the historical data released by IMC for round 4 (three days).

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest                    # unit tests
python examples/run_backtest.py     # PnL of the submission on days 1-3 (about 2 min)
python examples/make_figures.py     # figures of this README
```

## The backtester

`prosperity_lab.backtest.run_backtest` feeds the algorithm one `TradingState` per
timestamp, with the three-level order book of every product, the previous own and
market trades, the position and the conversion observations. It reproduces the
exchange rules of the competition:

* orders that cross the book are filled immediately at the book prices;
* the remaining volume is matched against the market trades printed at the same
  timestamp, at the order price (this is how passive quotes get filled);
* if the orders for a product could breach its position limit, all of them are
  cancelled;
* MAGNIFICENT_MACARONS can be converted on a foreign market (at most 10 units per
  tick, only to reduce the position) paying transport fees and tariffs, and long
  positions pay a storage fee of 0.1 per unit per tick.

PnL is cash plus the position marked to the mid price. The algorithm module is
re-imported for every run, because submissions keep their state in class
attributes. Passing `match_trades=False` fills only orders that cross the book,
which gives a conservative lower bound on market-making profits.

## Results

Backtest of `submission/trader.py` on the round-4 data (PnL in SeaShells):

| Product group | Day 1 | Day 2 | Day 3 | Total |
|---|---:|---:|---:|---:|
| RAINFOREST_RESIN | 34,132 | 32,569 | 33,597 | 100,298 |
| KELP | 8,696 | 8,594 | 8,038 | 25,329 |
| SQUID_INK | 17,015 | 7,224 | 6,190 | 30,429 |
| Picnic baskets 1 + 2 | −17,623 | 12,434 | 107,928 | 102,739 |
| VOLCANIC_ROCK + 5 vouchers | 353,869 | 65,299 | 277,545 | 696,713 |
| MAGNIFICENT_MACARONS | 13,770 | 8,780 | 9,109 | 31,659 |
| **Total** | **409,859** | **134,900** | **442,407** | **987,167** |

![Backtest PnL](figures/backtest_pnl.png)

How to read these numbers:

* **The market-making strategies are the robust part.** RESIN and KELP earn an
  almost constant amount every day. Without fills against market trades their PnL
  drops to about 10k and 1.5k per day, so most of it comes from passive quotes,
  and the result depends on the fill model.
* **The VOLCANIC_ROCK result is a directional bet, not an arbitrage.** The strategy
  ends every day with the maximum short position in the rock (−400) and in all five
  vouchers (−200 each), and the rock fell from 10,516 to 9,920 over the three
  days. The same position would have lost a similar amount in a rising market.
* **This is an in-sample check.** The parameters were chosen while this data was
  available, so the backtest shows that the code runs as intended, not how it
  would perform on new data.

## Strategies and analysis

### RAINFOREST_RESIN: market making around a fixed fair value

The fair value is constant at 10,000. The algorithm takes every quote on the wrong
side of it and posts its own quotes one tick inside the best bid and ask, more
aggressively on the side that brings the position back towards zero.

### KELP: short-horizon prediction of the mid price

Changes of the mid price of KELP have a lag-1 autocorrelation of −0.48 and almost
none beyond, which suggests a predictable mean reversion. An AR(1) model fitted on
day 1 predicts the changes of day 2 with an out-of-sample R² of 0.23 (and day 2 → day 3: 0.23).

Most of this is bid-ask bounce, however. Small quotes placed inside the spread make
the naive mid jump back and forth while the quotes of the main market maker
(volume ≥ 15) barely move. With the mid computed from those quotes, the standard
deviation of the changes falls from 0.78 to 0.26, the lag-1 autocorrelation from
−0.48 to −0.25, and the out-of-sample R² from 0.23 to 0.05-0.07. The useful fair
value for quoting is therefore the filtered mid, and the remaining predictability
is small.

![KELP microstructure](figures/kelp_microstructure.png)

### SQUID_INK: mean reversion

The algorithm combines an ARIMA(4,2,0) forecast of the mid with an
Ornstein-Uhlenbeck z-score, and enters a position when the price is more than two
standard deviations away from its long-run mean.

### Picnic baskets: basket against its constituents

PICNIC_BASKET1 contains 6 CROISSANTS, 3 JAMS and 1 DJEMBES; PICNIC_BASKET2
contains 4 CROISSANTS and 2 JAMS. The spread between each basket and its
constituents mean-reverts, but slowly: the AR(1) half-life is 300 to 800 ticks,
and the mean of the spread changes from day to day (basket 1: +32, +97, −97). A
fixed entry threshold calibrated on earlier days is therefore exposed to these
shifts. The submission trades only the baskets, so the position is not hedged
with the constituents.

![Basket spreads](figures/basket_spreads.png)

### VOLCANIC_ROCK vouchers: implied-volatility smile

The vouchers are European calls on VOLCANIC_ROCK with strikes from 9,500 to
10,500. Inverting Black-Scholes and plotting the implied volatility against the
moneyness m = log(K/S)/√T puts all strikes and days on a single smile, well
described by a parabola. The algorithm prices each voucher with the fitted
volatility and trades the deviations, together with a mean-reversion model of the
rock itself. The time to expiry assumed here is 7, 6 and 5 days at the start of days 1, 2 and 3.

![Volatility smile](figures/volatility_smile.png)

### MAGNIFICENT_MACARONS: foreign market, sugar and sunlight

The local price moves together with the price of sugar (correlation of the changes
0.58 at lag 0, none at other lags), so sugar is a contemporaneous driver but not a
leading signal. A regression of the price level on sugar and sunlight explains
about 35% of its variance.

The main source of profit is the conversion: buying on the foreign market costs
`ask + transport fees + import tariff`, and the import tariff is negative. The
local best ask is usually 4 to 8 SeaShells above this cost, so the algorithm
quotes sell orders locally just above it and closes the short position by
conversion.

![Macarons](figures/macarons.png)

## Known issues of the submitted code

* The effective import cost is computed as `ask − importTariff + transport`; with
  the competition convention it is `ask + importTariff + transport`, so the cost is
  overestimated by twice the (negative) tariff and some conversion opportunities
  are missed.
* Parameters (fair values, trends, smile coefficients) are hard-coded constants
  calibrated by hand, and the variable `day` has to be changed before each round.

## Repository layout

```
submission/        trader.py (round-4 submission) and a datamodel.py stub
src/prosperity_lab data loaders, backtester, analyses
examples/          run_backtest.py, make_figures.py
tests/             unit tests (pytest)
data/round4/       prices, trades and observations, days 1-3
figures/           output of the examples
```

The historical data is provided by IMC for the competition.

## License

MIT for the code in this repository.
