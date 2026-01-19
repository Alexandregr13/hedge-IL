"""
Deribit API client for options data.

Fetches BTC options data including:
- Available instruments (by expiration)
- Order book / best bid-ask
- Mark price and implied volatility

This is a read-only client for pricing; no trading functionality.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx


# Deribit API endpoints
DERIBIT_MAINNET = "https://www.deribit.com"
DERIBIT_TESTNET = "https://test.deribit.com"


@dataclass
class OptionInstrument:
    """Represents a single option instrument."""

    instrument_name: str
    strike: float
    option_type: str  # "call" or "put"
    expiration_timestamp: int  # Unix ms
    creation_timestamp: int
    is_active: bool
    min_trade_amount: float
    tick_size: float
    contract_size: float

    @property
    def expiration_date(self) -> datetime:
        """Expiration as datetime (UTC)."""
        return datetime.fromtimestamp(self.expiration_timestamp / 1000, tz=timezone.utc)

    @property
    def days_to_expiry(self) -> float:
        """Days until expiration."""
        now = datetime.now(timezone.utc)
        delta = self.expiration_date - now
        return delta.total_seconds() / 86400

    @classmethod
    def from_api(cls, data: dict) -> OptionInstrument:
        """Create from Deribit API response."""
        return cls(
            instrument_name=data["instrument_name"],
            strike=data["strike"],
            option_type=data["option_type"],
            expiration_timestamp=data["expiration_timestamp"],
            creation_timestamp=data["creation_timestamp"],
            is_active=data["is_active"],
            min_trade_amount=data["min_trade_amount"],
            tick_size=data["tick_size"],
            contract_size=data["contract_size"],
        )


@dataclass
class OptionQuote:
    """Option quote with bid/ask and Greeks."""

    instrument_name: str
    bid_price: float | None  # In BTC
    ask_price: float | None  # In BTC
    mark_price: float  # In BTC
    mark_iv: float  # Implied volatility (0-100 scale)
    underlying_price: float  # BTC/USD index
    timestamp: int

    # Greeks (if available)
    delta: float | None = None
    gamma: float | None = None
    vega: float | None = None
    theta: float | None = None

    @property
    def bid_usd(self) -> float | None:
        """Bid price in USD."""
        if self.bid_price is None:
            return None
        return self.bid_price * self.underlying_price

    @property
    def ask_usd(self) -> float | None:
        """Ask price in USD."""
        if self.ask_price is None:
            return None
        return self.ask_price * self.underlying_price

    @property
    def mark_usd(self) -> float:
        """Mark price in USD."""
        return self.mark_price * self.underlying_price

    @property
    def spread_pct(self) -> float | None:
        """Bid-ask spread as percentage of mark."""
        if self.bid_price is None or self.ask_price is None:
            return None
        if self.mark_price == 0:
            return None
        return (self.ask_price - self.bid_price) / self.mark_price * 100

    @classmethod
    def from_ticker(cls, data: dict) -> OptionQuote:
        """Create from ticker API response."""
        greeks = data.get("greeks", {})
        return cls(
            instrument_name=data["instrument_name"],
            bid_price=data.get("best_bid_price"),
            ask_price=data.get("best_ask_price"),
            mark_price=data["mark_price"],
            mark_iv=data.get("mark_iv", 0),
            underlying_price=data["underlying_price"],
            timestamp=data["timestamp"],
            delta=greeks.get("delta"),
            gamma=greeks.get("gamma"),
            vega=greeks.get("vega"),
            theta=greeks.get("theta"),
        )


@dataclass
class OrderBook:
    """Order book for an option."""

    instrument_name: str
    bids: list[tuple[float, float]]  # [(price, amount), ...]
    asks: list[tuple[float, float]]
    timestamp: int
    underlying_price: float

    @property
    def best_bid(self) -> tuple[float, float] | None:
        """Best bid (price, amount)."""
        return self.bids[0] if self.bids else None

    @property
    def best_ask(self) -> tuple[float, float] | None:
        """Best ask (price, amount)."""
        return self.asks[0] if self.asks else None

    @property
    def mid_price(self) -> float | None:
        """Mid price (BTC)."""
        if self.best_bid and self.best_ask:
            return (self.best_bid[0] + self.best_ask[0]) / 2
        return None

    @classmethod
    def from_api(cls, data: dict, underlying_price: float) -> OrderBook:
        """Create from API response."""
        return cls(
            instrument_name=data["instrument_name"],
            bids=[(b[0], b[1]) for b in data.get("bids", [])],
            asks=[(a[0], a[1]) for a in data.get("asks", [])],
            timestamp=data["timestamp"],
            underlying_price=underlying_price,
        )


class DeribitClient:
    """
    Deribit API client for options data.

    Usage:
        client = DeribitClient()
        instruments = client.get_instruments("BTC")
        quote = client.get_ticker("BTC-31MAR25-80000-C")
    """

    def __init__(
        self,
        testnet: bool = False,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = DERIBIT_TESTNET if testnet else DERIBIT_MAINNET
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._rate_limit_delay = 0.1  # 100ms between requests

    def __enter__(self) -> DeribitClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self._client.close()

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def _request(self, method: str, params: dict | None = None) -> dict:
        """Make API request."""
        url = f"{self.base_url}/api/v2/public/{method}"
        response = self._client.get(url, params=params)
        response.raise_for_status()
        data = response.json()

        if "error" in data:
            raise DeribitAPIError(data["error"])

        time.sleep(self._rate_limit_delay)
        return data["result"]

    def get_index_price(self, currency: str = "BTC") -> float:
        """Get current index price for currency."""
        result = self._request("get_index_price", {"index_name": f"{currency.lower()}_usd"})
        return result["index_price"]

    def get_instruments(
        self,
        currency: str = "BTC",
        kind: str = "option",
        expired: bool = False,
    ) -> list[OptionInstrument]:
        """
        Get all available instruments.

        Args:
            currency: "BTC" or "ETH"
            kind: "option" or "future"
            expired: Include expired instruments
        """
        result = self._request(
            "get_instruments",
            {"currency": currency, "kind": kind, "expired": str(expired).lower()},
        )
        return [OptionInstrument.from_api(item) for item in result]

    def get_instruments_by_expiry(
        self,
        currency: str = "BTC",
    ) -> dict[str, list[OptionInstrument]]:
        """
        Get instruments grouped by expiration date.

        Returns dict mapping expiry string (e.g., "31MAR25") to instruments.
        """
        instruments = self.get_instruments(currency)
        by_expiry: dict[str, list[OptionInstrument]] = {}

        for inst in instruments:
            # Extract expiry from instrument name: "BTC-31MAR25-80000-C"
            parts = inst.instrument_name.split("-")
            if len(parts) >= 2:
                expiry = parts[1]
                if expiry not in by_expiry:
                    by_expiry[expiry] = []
                by_expiry[expiry].append(inst)

        return by_expiry

    def get_ticker(self, instrument_name: str) -> OptionQuote:
        """Get current ticker/quote for an instrument."""
        result = self._request("ticker", {"instrument_name": instrument_name})
        return OptionQuote.from_ticker(result)

    def get_order_book(
        self,
        instrument_name: str,
        depth: int = 10,
    ) -> OrderBook:
        """Get order book for an instrument."""
        result = self._request(
            "get_order_book",
            {"instrument_name": instrument_name, "depth": depth},
        )
        # Get underlying price from the response
        underlying = result.get("underlying_price", 0)
        return OrderBook.from_api(result, underlying)

    def get_book_summary(
        self,
        currency: str = "BTC",
        kind: str = "option",
    ) -> list[dict]:
        """
        Get summary of all instruments (for quick overview).

        Returns list of dicts with mark_price, bid, ask, volume, etc.
        """
        result = self._request(
            "get_book_summary_by_currency",
            {"currency": currency, "kind": kind},
        )
        return result

    def get_expirations(self, currency: str = "BTC") -> list[str]:
        """Get list of available expiration dates."""
        instruments = self.get_instruments(currency)
        expiries = set()
        for inst in instruments:
            parts = inst.instrument_name.split("-")
            if len(parts) >= 2:
                expiries.add(parts[1])
        return sorted(list(expiries))

    def get_strikes_for_expiry(
        self,
        currency: str,
        expiry: str,
    ) -> list[float]:
        """Get available strikes for a specific expiration."""
        by_expiry = self.get_instruments_by_expiry(currency)
        if expiry not in by_expiry:
            return []
        strikes = set(inst.strike for inst in by_expiry[expiry])
        return sorted(list(strikes))

    def get_option_chain(
        self,
        currency: str,
        expiry: str,
    ) -> dict[float, dict[str, OptionQuote]]:
        """
        Get full option chain for an expiry.

        Returns dict: strike -> {"call": quote, "put": quote}
        """
        by_expiry = self.get_instruments_by_expiry(currency)
        if expiry not in by_expiry:
            return {}

        chain: dict[float, dict[str, OptionQuote]] = {}
        for inst in by_expiry[expiry]:
            try:
                quote = self.get_ticker(inst.instrument_name)
                strike = inst.strike
                if strike not in chain:
                    chain[strike] = {}
                chain[strike][inst.option_type] = quote
            except Exception:
                continue  # Skip failed quotes

        return chain


class DeribitAPIError(Exception):
    """Deribit API error."""

    def __init__(self, error: dict) -> None:
        self.code = error.get("code", 0)
        self.message = error.get("message", "Unknown error")
        super().__init__(f"Deribit API Error {self.code}: {self.message}")


# Convenience functions for quick access
def get_btc_price() -> float:
    """Get current BTC/USD index price."""
    with DeribitClient() as client:
        return client.get_index_price("BTC")


def get_btc_expirations() -> list[str]:
    """Get available BTC option expirations."""
    with DeribitClient() as client:
        return client.get_expirations("BTC")


def get_option_quote(instrument: str) -> OptionQuote:
    """Get quote for a single instrument."""
    with DeribitClient() as client:
        return client.get_ticker(instrument)
