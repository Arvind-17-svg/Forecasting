"""Groq-powered tool-calling layer for the Indian Stock Market Forecaster.

This module exposes the contents of ``store/forecasts.db`` (the ``leaderboard``
and ``forecasts`` tables produced by the forecasting pipeline) to a Groq LLM as
callable tools. A user can ask questions in plain English — e.g. "which model is
best for TCS?" or "show me the latest Reliance forecast" — and the model decides
which tool(s) to call, we run them against SQLite, and feed the results back so
the model can answer.

Usage
-----
    export GROQ_API_KEY=...           # or put it in a .env file at the repo root
    python LLM/llm_tool_calling.py "Which model has the lowest MAPE for INFY?"

    # or programmatically
    from LLM.llm_tool_calling import ForecastAgent
    agent = ForecastAgent()
    print(agent.chat("Compare all models for HDFCBANK by RMSE"))
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# store/forecasts.db lives at the repo root, one level up from this LLM/ folder.
DB_PATH = Path(__file__).resolve().parent.parent / "store" / "forecasts.db"

# llama-3.3-70b-versatile reliably supports parallel tool calling on Groq.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

VALID_METRICS = {"mae", "rmse", "mape"}

SYSTEM_PROMPT = (
    "You are a financial forecasting assistant for an Indian stock market "
    "forecasting project. You have tools to query a database of model "
    "backtest metrics (the leaderboard) and stored forecasts (actual vs. "
    "predicted prices) for NSE tickers such as RELIANCE, TCS, INFY, HDFCBANK. "
    "Always use the tools to ground your answers in real data — never invent "
    "ticker names, model names, metrics, or prices. Metrics are MAE, RMSE and "
    "MAPE, where lower is better. Prices are in INR. When a user names a ticker "
    "informally (e.g. 'reliance'), normalise it to the uppercase symbol the "
    "tools expect. Be concise and quantitative in your answers."
)


# ---------------------------------------------------------------------------
# Database access
# ---------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Forecast database not found at {DB_PATH}. Run the forecasting "
            "pipeline first to populate store/forecasts.db."
        )
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Tool implementations
#
# Each function returns a JSON-serialisable Python object. The agent loop turns
# the return value into a JSON string before handing it back to the model.
# ---------------------------------------------------------------------------

def list_tickers() -> list[str]:
    """Return every ticker symbol present in the leaderboard."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT ticker FROM leaderboard ORDER BY ticker"
        ).fetchall()
    return [r["ticker"] for r in rows]


def list_models() -> dict[str, list[str]]:
    """Return the distinct model names available in each table.

    The leaderboard and forecasts tables use slightly different model labels
    (e.g. 'arima' vs 'arima_multistep'), so both are reported.
    """
    with _connect() as conn:
        lb = conn.execute(
            "SELECT DISTINCT model FROM leaderboard ORDER BY model"
        ).fetchall()
        fc = conn.execute(
            "SELECT DISTINCT model FROM forecasts ORDER BY model"
        ).fetchall()
    return {
        "leaderboard_models": [r["model"] for r in lb],
        "forecast_models": [r["model"] for r in fc],
    }


def get_leaderboard(ticker: str) -> list[dict[str, Any]]:
    """Return all leaderboard rows (every model/regime) for a ticker."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT ticker, model, regime, mae, rmse, mape, horizon, params, "
            "run_date FROM leaderboard WHERE ticker = ? "
            "ORDER BY regime, mae",
            (ticker.upper(),),
        ).fetchall()
    return _rows_to_dicts(rows)


def get_best_model(ticker: str, metric: str = "mae") -> dict[str, Any]:
    """Return the single best-performing model for a ticker by the given metric.

    ``metric`` must be one of 'mae', 'rmse', 'mape' (lower is better).
    """
    metric = metric.lower()
    if metric not in VALID_METRICS:
        return {"error": f"Invalid metric '{metric}'. Choose from {sorted(VALID_METRICS)}."}
    with _connect() as conn:
        row = conn.execute(
            f"SELECT ticker, model, regime, mae, rmse, mape, horizon, run_date "
            f"FROM leaderboard WHERE ticker = ? AND {metric} IS NOT NULL "
            f"ORDER BY {metric} ASC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
    if row is None:
        return {"error": f"No leaderboard entries found for ticker '{ticker.upper()}'."}
    return {"metric": metric, **dict(row)}


def compare_models(ticker: str, metric: str = "mae") -> list[dict[str, Any]]:
    """Rank every model for a ticker by the given metric (best first)."""
    metric = metric.lower()
    if metric not in VALID_METRICS:
        return [{"error": f"Invalid metric '{metric}'. Choose from {sorted(VALID_METRICS)}."}]
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT model, regime, mae, rmse, mape FROM leaderboard "
            f"WHERE ticker = ? AND {metric} IS NOT NULL ORDER BY {metric} ASC",
            (ticker.upper(),),
        ).fetchall()
    return _rows_to_dicts(rows)


def get_forecast(ticker: str, model: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    """Return the most recent forecast rows (actual vs predicted) for a ticker.

    Optionally filter by ``model`` (matched flexibly, e.g. 'arima' matches
    'arima_multistep'). ``limit`` caps how many of the latest rows are returned.
    """
    limit = max(1, min(int(limit), 100))
    query = (
        "SELECT ticker, model, date, actual, yhat, yhat_lower, yhat_upper "
        "FROM forecasts WHERE ticker = ?"
    )
    params: list[Any] = [ticker.upper()]
    if model:
        query += " AND model LIKE ?"
        params.append(f"%{model.lower()}%")
    query += " ORDER BY date DESC LIMIT ?"
    params.append(limit)
    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
    return _rows_to_dicts(rows)


# Registry mapping tool name -> callable.
TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "list_tickers": list_tickers,
    "list_models": list_models,
    "get_leaderboard": get_leaderboard,
    "get_best_model": get_best_model,
    "compare_models": compare_models,
    "get_forecast": get_forecast,
}


# ---------------------------------------------------------------------------
# Tool schemas (sent to the model so it knows what it can call)
# ---------------------------------------------------------------------------

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_tickers",
            "description": "List all ticker symbols available in the forecast leaderboard.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_models",
            "description": "List the distinct model names available in the leaderboard and forecasts tables.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_leaderboard",
            "description": "Get all backtest leaderboard rows (every model and regime, with MAE/RMSE/MAPE) for a given ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "NSE ticker symbol, e.g. 'RELIANCE' or 'TCS'."}
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_best_model",
            "description": "Find the single best-performing model for a ticker by a chosen error metric (lower is better).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "NSE ticker symbol, e.g. 'INFY'."},
                    "metric": {
                        "type": "string",
                        "enum": ["mae", "rmse", "mape"],
                        "description": "Error metric to rank by. Defaults to 'mae'.",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_models",
            "description": "Rank every model for a ticker by a chosen error metric, best first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "NSE ticker symbol."},
                    "metric": {
                        "type": "string",
                        "enum": ["mae", "rmse", "mape"],
                        "description": "Error metric to rank by. Defaults to 'mae'.",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Get the most recent forecast rows (date, actual price, predicted price and confidence bounds) for a ticker, optionally filtered by model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "NSE ticker symbol."},
                    "model": {
                        "type": "string",
                        "description": "Optional model name to filter by, e.g. 'arima', 'prophet', 'lstm', 'naive'. Matched flexibly.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of latest rows to return (1-100). Defaults to 10.",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class ForecastAgent:
    """A small conversational agent that answers forecasting questions via Groq.

    The agent keeps message history across ``chat`` calls so follow-up questions
    work. It runs a tool-calling loop: send messages -> if the model requests
    tools, execute them and append the results -> repeat until the model returns
    a plain text answer.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        max_tool_rounds: int = 5,
    ) -> None:
        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Export it or add it to a .env file at "
                "the repo root."
            )
        self.client = Groq(api_key=api_key)
        self.model = model
        self.max_tool_rounds = max_tool_rounds
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    def reset(self) -> None:
        """Clear conversation history, keeping the system prompt."""
        self.messages = self.messages[:1]

    def _run_tool(self, name: str, arguments: str) -> str:
        """Execute a single tool call and return its result as a JSON string."""
        func = TOOL_FUNCTIONS.get(name)
        if func is None:
            return json.dumps({"error": f"Unknown tool '{name}'."})
        try:
            kwargs = json.loads(arguments) if arguments else {}
            result = func(**kwargs)
        except Exception as exc:  # surface errors to the model instead of crashing
            result = {"error": f"{type(exc).__name__}: {exc}"}
        return json.dumps(result, default=str)

    def chat(self, user_message: str, verbose: bool = False) -> str:
        """Send a user message and return the model's final text answer."""
        self.messages.append({"role": "user", "content": user_message})

        for _ in range(self.max_tool_rounds):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                temperature=0.2,
            )
            choice = response.choices[0].message

            # Append the assistant turn (may contain tool calls) to history.
            self.messages.append(choice.model_dump(exclude_none=True))

            if not choice.tool_calls:
                return choice.content or ""

            # Execute every requested tool and feed results back.
            for tool_call in choice.tool_calls:
                name = tool_call.function.name
                args = tool_call.function.arguments
                if verbose:
                    print(f"  -> tool: {name}({args})")
                result = self._run_tool(name, args)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": name,
                        "content": result,
                    }
                )

        return (
            "Stopped after the maximum number of tool-calling rounds without a "
            "final answer. Try rephrasing your question."
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import sys

    agent = ForecastAgent()

    if len(sys.argv) > 1:
        # One-shot mode: treat all args as a single question.
        question = " ".join(sys.argv[1:])
        print(agent.chat(question, verbose=True))
        return

    # Interactive REPL.
    print("Forecast assistant (Groq). Type 'exit' or Ctrl-D to quit.\n")
    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer = agent.chat(question, verbose=True)
        print(f"\nbot > {answer}\n")


if __name__ == "__main__":
    main()
