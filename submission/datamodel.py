# Copy of prosperity_lab.datamodel so that trader.py can be imported stand-alone.
"""Minimal re-implementation of the Prosperity 3 ``datamodel`` interface.

Only the attributes used by trading algorithms are provided; the class and
field names follow the competition API so that a submission file
(``from datamodel import Order, OrderDepth, TradingState``) runs unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

Symbol = str
Product = str
Position = int


@dataclass
class Order:
    symbol: Symbol
    price: int
    quantity: int  # > 0 buy, < 0 sell

    def __repr__(self) -> str:
        return f"({self.symbol}, {self.price}, {self.quantity})"


@dataclass
class OrderDepth:
    """``buy_orders[price] = volume > 0``, ``sell_orders[price] = volume < 0``."""

    buy_orders: dict[int, int] = field(default_factory=dict)
    sell_orders: dict[int, int] = field(default_factory=dict)


@dataclass
class Trade:
    symbol: Symbol
    price: float
    quantity: int
    buyer: str = ""
    seller: str = ""
    timestamp: int = 0


@dataclass
class ConversionObservation:
    bidPrice: float
    askPrice: float
    transportFees: float
    exportTariff: float
    importTariff: float
    sugarPrice: float
    sunlightIndex: float


@dataclass
class Observation:
    plainValueObservations: dict[Product, float] = field(default_factory=dict)
    conversionObservations: dict[Product, ConversionObservation] = field(default_factory=dict)


@dataclass
class TradingState:
    traderData: str
    timestamp: int
    listings: dict
    order_depths: dict[Symbol, OrderDepth]
    own_trades: dict[Symbol, list[Trade]]
    market_trades: dict[Symbol, list[Trade]]
    position: dict[Product, Position]
    observations: Observation
