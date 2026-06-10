# Forecasting

Indian Stock Market Forecaster — backtests several models (naive, ARIMA, Prophet,
LSTM) on NSE tickers and serves the results through a Streamlit app with a
Groq-powered chat assistant.

## Setup

```bash
uv sync                       # install dependencies
export GROQ_API_KEY=gsk_...   # or put it in a .env file at the repo root
```

## Data

The raw datasets are **not** tracked in git (they are large and are listed in
`.gitignore`). To reproduce, download the Kaggle "Indian Stocks" archive and
unzip it into a `Data/` folder at the repo root so the following exist:

```
Data/archive (18)/indian_stocks_all_history.csv
Data/archive (18)/indian_stocks_time_series_matrix.csv
```

The forecasting pipeline reads these and writes model metrics + forecasts to
`store/forecasts.db` (small, tracked).

## Run

```bash
streamlit run app.py          # web UI + chat assistant

# or query the assistant directly from the CLI
python LLM/llm_tool_calling.py "Which model is best for TCS by MAPE?"
```
