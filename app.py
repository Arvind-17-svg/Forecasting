"""Streamlit UI for the Indian Stock Market Forecaster.

Run with:
    streamlit run app.py

Provides a chat assistant backed by the Groq tool-calling layer in
LLM/llm_tool_calling.py, which answers questions about model leaderboards and
stored forecasts in store/forecasts.db.
"""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from LLM.llm_tool_calling import (
    DEFAULT_MODEL,
    ForecastAgent,
    get_leaderboard,
    list_tickers,
)

load_dotenv()

st.set_page_config(page_title="Indian Stock Market Forecaster", page_icon="📈")
st.title("📈 Indian Stock Market Forecaster")


# ---------------------------------------------------------------------------
# Sidebar: config + quick leaderboard browse
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get a free key at console.groq.com. Or set GROQ_API_KEY in a .env file.",
    )
    model = st.text_input("Model", value=DEFAULT_MODEL)

    st.divider()
    st.header("Leaderboard")
    try:
        tickers = list_tickers()
        selected = st.selectbox("Ticker", tickers)
        if selected:
            st.dataframe(get_leaderboard(selected), use_container_width=True, hide_index=True)
    except Exception as exc:  # DB missing, etc.
        st.warning(f"Could not load leaderboard: {exc}")

    if st.button("Clear chat"):
        st.session_state.pop("messages", None)
        st.session_state.pop("agent", None)
        st.rerun()


# ---------------------------------------------------------------------------
# Chat assistant
# ---------------------------------------------------------------------------
st.subheader("Ask the forecasting assistant")
st.caption(
    "e.g. *Which model is best for TCS by MAPE?* · "
    "*Compare all models for HDFCBANK by RMSE* · "
    "*Show me the latest Reliance ARIMA forecast*"
)

# Display history (kept separately from the agent's internal message log so we
# only show user/assistant text turns, not raw tool calls).
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask about a ticker, model, or forecast...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not api_key:
        with st.chat_message("assistant"):
            st.error("Please provide a Groq API key in the sidebar to chat.")
        st.session_state.messages.append(
            {"role": "assistant", "content": "⚠️ No Groq API key provided."}
        )
    else:
        # Reuse a single agent across turns so conversation context persists.
        if "agent" not in st.session_state or st.session_state.get("agent_model") != model:
            st.session_state.agent = ForecastAgent(model=model, api_key=api_key)
            st.session_state.agent_model = model

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = st.session_state.agent.chat(prompt)
                except Exception as exc:
                    answer = f"Error: {exc}"
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
