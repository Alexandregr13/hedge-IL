"""
Deribit Trading Client for executing hedge orders.

This client handles:
- Authentication (API key + secret)
- Order placement (buy/sell options)
- Position management
- Account balance/margin checks

IMPORTANT: Requires API credentials. Use testnet for development!

Usage:
    trader = DeribitTrader(
        api_key="your_key",
        api_secret="your_secret",
        testnet=True,  # Use testnet first!
    )

    # Execute a hedge
    order = trader.buy_option("BTC-27MAR26-100000-C", amount=0.1)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from hedge_il.deribit_client import (
    DERIBIT_MAINNET,
    DERIBIT_TESTNET,
    OptionQuote,
    DeribitAPIError,
)
from hedge_il.replication_fit import FitResult, Strangle, VerticalSpreads


@dataclass
class OrderResult:
    """Result of an order placement."""
    order_id: str
    instrument_name: str
    direction: str  # "buy" or "sell"
    amount: float  # In BTC
    price: float  # In BTC per contract
    order_state: str  # "open", "filled", "cancelled", etc.
    filled_amount: float
    average_price: float

    @property
    def is_filled(self) -> bool:
        return self.order_state == "filled"

    @classmethod
    def from_api(cls, data: dict) -> OrderResult:
        order = data.get("order", data)
        return cls(
            order_id=order["order_id"],
            instrument_name=order["instrument_name"],
            direction=order["direction"],
            amount=order["amount"],
            price=order.get("price", 0),
            order_state=order["order_state"],
            filled_amount=order.get("filled_amount", 0),
            average_price=order.get("average_price", 0),
        )


@dataclass
class Position:
    """Current position in an instrument."""
    instrument_name: str
    size: float  # Positive = long, negative = short
    average_price: float
    mark_price: float
    realized_pnl: float
    unrealized_pnl: float

    @classmethod
    def from_api(cls, data: dict) -> Position:
        return cls(
            instrument_name=data["instrument_name"],
            size=data["size"],
            average_price=data.get("average_price", 0),
            mark_price=data.get("mark_price", 0),
            realized_pnl=data.get("realized_profit_loss", 0),
            unrealized_pnl=data.get("floating_profit_loss", 0),
        )


@dataclass
class AccountSummary:
    """Account balance and margin info."""
    equity: float  # Total equity in BTC
    balance: float  # Cash balance in BTC
    available_funds: float  # Available for trading
    initial_margin: float
    maintenance_margin: float
    margin_balance: float

    @classmethod
    def from_api(cls, data: dict) -> AccountSummary:
        return cls(
            equity=data["equity"],
            balance=data["balance"],
            available_funds=data.get("available_funds", 0),
            initial_margin=data.get("initial_margin", 0),
            maintenance_margin=data.get("maintenance_margin", 0),
            margin_balance=data.get("margin_balance", 0),
        )


class DeribitTrader:
    """
    Deribit trading client with authentication.

    WARNING: This can execute real trades! Use testnet=True for testing.
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        testnet: bool = True,
        timeout: float = 10.0,
    ) -> None:
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self.base_url = DERIBIT_TESTNET if testnet else DERIBIT_MAINNET
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._access_token: str | None = None
        self._token_expiry: int = 0

    def __enter__(self) -> DeribitTrader:
        self._authenticate()
        return self

    def __exit__(self, *args: Any) -> None:
        self._client.close()

    def close(self) -> None:
        self._client.close()

    # =========================================================================
    # Authentication
    # =========================================================================

    def _authenticate(self) -> None:
        """Authenticate and get access token."""
        params = {
            "grant_type": "client_credentials",
            "client_id": self.api_key,
            "client_secret": self.api_secret,
        }
        result = self._public_request("auth", params)
        self._access_token = result["access_token"]
        self._token_expiry = int(time.time()) + result["expires_in"] - 60

    def _ensure_authenticated(self) -> None:
        """Ensure we have a valid access token."""
        if self._access_token is None or time.time() > self._token_expiry:
            self._authenticate()

    def _public_request(self, method: str, params: dict | None = None) -> dict:
        """Make public API request (no auth needed)."""
        url = f"{self.base_url}/api/v2/public/{method}"
        response = self._client.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise DeribitAPIError(data["error"])
        return data["result"]

    def _private_request(self, method: str, params: dict | None = None) -> dict:
        """Make private API request (requires auth)."""
        self._ensure_authenticated()

        url = f"{self.base_url}/api/v2/private/{method}"
        headers = {
            "Authorization": f"Bearer {self._access_token}",
            "Content-Type": "application/json",
        }

        # Deribit private API uses GET with params in URL
        response = self._client.get(url, params=params, headers=headers)

        # If 400, try to get error message
        if response.status_code == 400:
            try:
                data = response.json()
                if "error" in data:
                    raise DeribitAPIError(data["error"])
            except:
                pass
            response.raise_for_status()

        response.raise_for_status()
        data = response.json()

        if "error" in data:
            raise DeribitAPIError(data["error"])
        return data["result"]

    # =========================================================================
    # Account Info
    # =========================================================================

    def get_account_summary(self, currency: str = "BTC") -> AccountSummary:
        """Get account balance and margin info."""
        result = self._private_request(
            "get_account_summary",
            {"currency": currency, "extended": "true"},
        )
        return AccountSummary.from_api(result)

    def get_positions(self, currency: str = "BTC") -> list[Position]:
        """Get all open positions."""
        result = self._private_request(
            "get_positions",
            {"currency": currency, "kind": "option"},
        )
        return [Position.from_api(p) for p in result]

    def get_position(self, instrument_name: str) -> Position | None:
        """Get position for specific instrument."""
        try:
            result = self._private_request(
                "get_position",
                {"instrument_name": instrument_name},
            )
            return Position.from_api(result)
        except DeribitAPIError:
            return None

    # =========================================================================
    # Order Placement
    # =========================================================================

    def buy_option(
        self,
        instrument_name: str,
        amount: float,
        order_type: Literal["limit", "market"] = "limit",
        price: float | None = None,
        reduce_only: bool = False,
    ) -> OrderResult:
        """
        Buy an option.

        Args:
            instrument_name: e.g., "BTC-27MAR26-100000-C"
            amount: Size in BTC (e.g., 0.1)
            order_type: "limit" or "market"
            price: Limit price in BTC (required for limit orders)
            reduce_only: Only reduce existing position

        Returns:
            OrderResult with order details
        """
        params = {
            "instrument_name": instrument_name,
            "amount": amount,
            "type": order_type,
            "reduce_only": str(reduce_only).lower(),
        }

        if order_type == "limit":
            if price is None:
                raise ValueError("Limit orders require a price")
            params["price"] = price

        result = self._private_request("buy", params)
        return OrderResult.from_api(result)

    def sell_option(
        self,
        instrument_name: str,
        amount: float,
        order_type: Literal["limit", "market"] = "limit",
        price: float | None = None,
        reduce_only: bool = False,
    ) -> OrderResult:
        """Sell an option (to close or short)."""
        params = {
            "instrument_name": instrument_name,
            "amount": amount,
            "type": order_type,
            "reduce_only": str(reduce_only).lower(),
        }

        if order_type == "limit":
            if price is None:
                raise ValueError("Limit orders require a price")
            params["price"] = price

        result = self._private_request("sell", params)
        return OrderResult.from_api(result)

    def cancel_order(self, order_id: str) -> dict:
        """Cancel an open order."""
        return self._private_request("cancel", {"order_id": order_id})

    def cancel_all_orders(self, currency: str = "BTC") -> int:
        """Cancel all open orders. Returns count cancelled."""
        result = self._private_request(
            "cancel_all_by_currency",
            {"currency": currency, "kind": "option"},
        )
        return result

    def get_order_state(self, order_id: str) -> OrderResult:
        """Get current state of an order."""
        result = self._private_request("get_order_state", {"order_id": order_id})
        return OrderResult.from_api(result)

    # =========================================================================
    # Hedge Execution
    # =========================================================================

    def execute_hedge(
        self,
        fit_result: FitResult,
        expiry: str,
        order_type: Literal["limit", "market"] = "limit",
        slippage_pct: float = 0.02,
    ) -> list[OrderResult]:
        """
        Execute a hedge structure by placing orders.

        Args:
            fit_result: Fitted hedge structure from replication_fit
            expiry: Deribit expiry string (e.g., "27MAR26")
            order_type: "limit" or "market"
            slippage_pct: Slippage buffer for limit orders (2% default)

        Returns:
            List of OrderResults for each leg
        """
        structure = fit_result.structure
        orders = []

        if isinstance(structure, Strangle):
            # Buy put
            if structure.n_put > 0:
                put_name = f"BTC-{expiry}-{int(structure.k_put)}-P"
                put_quote = self._get_quote(put_name)
                put_price = put_quote.ask_price * (1 + slippage_pct) if put_quote.ask_price else None

                order = self.buy_option(
                    put_name,
                    structure.n_put,
                    order_type=order_type,
                    price=put_price,
                )
                orders.append(order)

            # Buy call
            if structure.n_call > 0:
                call_name = f"BTC-{expiry}-{int(structure.k_call)}-C"
                call_quote = self._get_quote(call_name)
                call_price = call_quote.ask_price * (1 + slippage_pct) if call_quote.ask_price else None

                order = self.buy_option(
                    call_name,
                    structure.n_call,
                    order_type=order_type,
                    price=call_price,
                )
                orders.append(order)

        elif isinstance(structure, VerticalSpreads):
            # Put spread: buy higher strike, sell lower strike
            if structure.n_put > 0:
                # Long put
                put_long_name = f"BTC-{expiry}-{int(structure.k_put_long)}-P"
                order = self.buy_option(put_long_name, structure.n_put, order_type)
                orders.append(order)

                # Short put
                put_short_name = f"BTC-{expiry}-{int(structure.k_put_short)}-P"
                order = self.sell_option(put_short_name, structure.n_put, order_type)
                orders.append(order)

            # Call spread: buy lower strike, sell higher strike
            if structure.n_call > 0:
                # Long call
                call_long_name = f"BTC-{expiry}-{int(structure.k_call_long)}-C"
                order = self.buy_option(call_long_name, structure.n_call, order_type)
                orders.append(order)

                # Short call
                call_short_name = f"BTC-{expiry}-{int(structure.k_call_short)}-C"
                order = self.sell_option(call_short_name, structure.n_call, order_type)
                orders.append(order)

        return orders

    def _get_quote(self, instrument_name: str) -> OptionQuote:
        """Get quote for an instrument."""
        result = self._public_request("ticker", {"instrument_name": instrument_name})
        return OptionQuote.from_ticker(result)

    def check_hedge_cost(
        self,
        fit_result: FitResult,
        expiry: str,
    ) -> dict:
        """
        Check the cost of executing a hedge before placing orders.

        Returns dict with estimated costs and account info.
        """
        structure = fit_result.structure
        total_cost_btc = 0.0
        legs = []

        if isinstance(structure, Strangle):
            if structure.n_put > 0:
                put_name = f"BTC-{expiry}-{int(structure.k_put)}-P"
                quote = self._get_quote(put_name)
                cost = structure.n_put * (quote.ask_price or quote.mark_price)
                legs.append({
                    "instrument": put_name,
                    "side": "buy",
                    "amount": structure.n_put,
                    "price_btc": quote.ask_price or quote.mark_price,
                    "cost_btc": cost,
                })
                total_cost_btc += cost

            if structure.n_call > 0:
                call_name = f"BTC-{expiry}-{int(structure.k_call)}-C"
                quote = self._get_quote(call_name)
                cost = structure.n_call * (quote.ask_price or quote.mark_price)
                legs.append({
                    "instrument": call_name,
                    "side": "buy",
                    "amount": structure.n_call,
                    "price_btc": quote.ask_price or quote.mark_price,
                    "cost_btc": cost,
                })
                total_cost_btc += cost

        account = self.get_account_summary()
        spot = self._public_request("get_index_price", {"index_name": "btc_usd"})["index_price"]

        return {
            "legs": legs,
            "total_cost_btc": total_cost_btc,
            "total_cost_usd": total_cost_btc * spot,
            "account_equity_btc": account.equity,
            "available_funds_btc": account.available_funds,
            "sufficient_funds": account.available_funds >= total_cost_btc,
        }


# =============================================================================
# Convenience function
# =============================================================================

def execute_il_hedge(
    api_key: str,
    api_secret: str,
    fit_result: FitResult,
    expiry: str,
    testnet: bool = True,
    dry_run: bool = True,
) -> dict:
    """
    Execute an IL hedge on Deribit.

    Args:
        api_key: Deribit API key
        api_secret: Deribit API secret
        fit_result: Fitted hedge from fit_strangle() or fit_spreads()
        expiry: Deribit expiry (e.g., "27MAR26")
        testnet: Use testnet (recommended for testing)
        dry_run: If True, only check cost without placing orders

    Returns:
        Dict with cost info (dry_run) or order results (live)
    """
    with DeribitTrader(api_key, api_secret, testnet=testnet) as trader:
        # Check cost first
        cost_info = trader.check_hedge_cost(fit_result, expiry)

        if dry_run:
            return {
                "mode": "dry_run",
                **cost_info,
            }

        if not cost_info["sufficient_funds"]:
            return {
                "mode": "error",
                "error": "Insufficient funds",
                **cost_info,
            }

        # Execute
        orders = trader.execute_hedge(fit_result, expiry, order_type="limit")

        return {
            "mode": "live",
            "orders": [
                {
                    "order_id": o.order_id,
                    "instrument": o.instrument_name,
                    "amount": o.amount,
                    "state": o.order_state,
                }
                for o in orders
            ],
            **cost_info,
        }
