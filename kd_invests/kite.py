"""Kite authentication, account access and market reference data."""

from datetime import date, datetime
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from kiteconnect import KiteConnect

from .ledger import IST
from .market import MarketDataError, Quote


SESSION_PATH = Path.home() / ".config" / "kd-invests" / "kite-session.json"
RESOURCES = {
    "holdings": "holdings",
    "positions": "positions",
    "margins": "margins",
    "orders": "orders",
    "trades": "trades",
}


def login_url(api_key: str) -> str:
    return KiteConnect(api_key=api_key).login_url()


def save_session(api_key: str, api_secret: str, request_token: str, path: Path = SESSION_PATH) -> None:
    kite = KiteConnect(api_key=api_key)
    session = kite.generate_session(request_token, api_secret=api_secret)
    access_token = session.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise ValueError("Kite did not return an access token.")

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=".kite-session-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump({"api_key": api_key, "access_token": access_token}, file)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def client(path: Path = SESSION_PATH) -> KiteConnect:
    """Authenticated client from the saved session."""
    try:
        with path.open(encoding="utf-8") as file:
            session = json.load(file)
    except FileNotFoundError as exc:
        raise ValueError("No Kite session found. Run 'kd-invests kite login' first.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("Kite session file is invalid. Log in again.") from exc
    if not isinstance(session, dict) or not all(
        isinstance(session.get(key), str) and session[key]
        for key in ("api_key", "access_token")
    ):
        raise ValueError("Kite session file is incomplete. Log in again.")
    kite = KiteConnect(api_key=session["api_key"])
    kite.set_access_token(session["access_token"])
    return kite


def read_account(resource: str, path: Path = SESSION_PATH) -> Any:
    if resource not in RESOURCES:
        raise ValueError(f"Unsupported account resource: {resource}")
    return getattr(client(path), RESOURCES[resource])()


def tick_sizes(kite: KiteConnect) -> dict[str, float]:
    """Price tick of every NSE equity, keyed by trading symbol."""
    return {
        row["tradingsymbol"]: float(row["tick_size"])
        for row in kite.instruments(kite.EXCHANGE_NSE)
        if row.get("instrument_type") == "EQ" and float(row.get("tick_size") or 0) > 0
    }


def quotes(kite: KiteConnect, symbols: list[str]) -> dict[str, Quote]:
    """Last traded prices from Kite. Needs the paid Kite Connect plan."""
    data = kite.quote([f"NSE:{symbol}" for symbol in symbols])
    result = {}
    for symbol in symbols:
        entry = data.get(f"NSE:{symbol}")
        if not entry or not entry.get("last_price") or not entry.get("last_trade_time"):
            raise MarketDataError(f"Kite returned no quote for {symbol}.")
        result[symbol] = Quote(float(entry["last_price"]), entry["last_trade_time"].replace(tzinfo=IST))
    return result


def json_default(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON.")
