"""Ask a language model for orders that follow the investor's guidelines.

The model only proposes. Every proposal is checked by ``risk.review`` before
anything is traded, so nothing here is trusted to respect a limit.
"""

import json
import os
import re

import requests

from .config import Config
from .risk import BUY, SELL, Proposal


API_KEY_VARIABLE = "KD_INVESTS_LLM_API_KEY"
TIMEOUT_SECONDS = 300
INSTRUCTIONS = """You manage one investor's own equity portfolio on NSE: delivery only, no intraday trading, no derivatives.
Propose orders that follow the investor's guidelines and move holdings toward the target weights.

Rules:
- Buy only symbols listed under "ideas". Sell only symbols listed under "positions".
- Quantities are whole shares. Never sell more than a position's "sellable_quantity".
- Stay inside "limits". A risk engine discards any order that breaks them.
- Proposing no orders is correct when nothing is worth doing.

Reply with JSON only: "orders" is a list of {"symbol", "side" ("BUY" or "SELL"), "quantity", "reason"} and
"notes" is one or two plain sentences. Keep each reason to one sentence.

Investor guidelines:
"""
REPLY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["orders", "notes"],
    "properties": {
        "orders": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["symbol", "side", "quantity", "reason"],
                "properties": {
                    "symbol": {"type": "string"},
                    "side": {"type": "string", "enum": [BUY, SELL]},
                    "quantity": {"type": "integer"},
                    "reason": {"type": "string"},
                },
            },
        },
        "notes": {"type": "string"},
    },
}


class AgentError(RuntimeError):
    pass


def parse(content: str) -> tuple[list[Proposal], str]:
    """Read the model's reply, rejecting it whole if any order is malformed."""
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1])
    except (ValueError, TypeError) as exc:
        raise AgentError("The model did not reply with JSON.") from exc
    orders = data.get("orders") if isinstance(data, dict) else None
    if not isinstance(orders, list):
        raise AgentError('The model\'s reply has no "orders" list.')
    proposals = []
    for order in orders:
        if not isinstance(order, dict):
            raise AgentError("The model returned an order that is not an object.")
        symbol, side, quantity = order.get("symbol"), order.get("side"), order.get("quantity")
        reason = order.get("reason", "")
        if not isinstance(symbol, str) or not isinstance(side, str) or not isinstance(reason, str):
            raise AgentError(f"The model returned a malformed order: {order!r}")
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
            raise AgentError(f"The model returned an order without a whole-share quantity: {order!r}")
        if side.upper() not in (BUY, SELL):
            raise AgentError(f"The model returned an order with an unknown side: {order!r}")
        proposals.append(Proposal(symbol.strip().upper(), side.upper(), quantity, "agent", reason.strip()))
    notes = data.get("notes", "")
    return proposals, notes if isinstance(notes, str) else ""


def propose(config: Config, state: dict) -> tuple[list[Proposal], str]:
    """Send the portfolio state to the configured OpenAI-compatible endpoint."""
    headers = {}
    key = os.environ.get(API_KEY_VARIABLE)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        response = requests.post(
            config.agent.base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            timeout=TIMEOUT_SECONDS,
            json={
                "model": config.agent.model,
                "temperature": 0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "orders", "strict": True, "schema": REPLY_SCHEMA},
                },
                "messages": [
                    {"role": "system", "content": INSTRUCTIONS + config.agent.guidelines.strip()},
                    {"role": "user", "content": json.dumps(state)},
                ],
            },
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    except requests.RequestException as exc:
        raise AgentError(f"Could not reach the model at {config.agent.base_url}: {exc}") from exc
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AgentError("The model endpoint returned an unexpected response.") from exc
    if not isinstance(content, str):
        raise AgentError("The model endpoint returned an unexpected response.")
    return parse(content)
