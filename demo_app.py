"""Public sample viewer. No model execution or backtest replay."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="REGIME AI | Portfolio", layout="wide")
st.title("REGIME AI | Research portfolio")
page = st.radio("Dataset", ["Synthetic regimes", "Frozen research summary"], horizontal=True)
if page == "Synthetic regimes":
    st.caption("Synthetic teaching inputs. No market data or model estimates.")
    data = pd.read_csv(ROOT / "examples/synthetic_regimes.csv").set_index("month")
    st.line_chart(data)
else:
    st.caption("Historical simulation, 2025-01-02 to 2026-11-30. Same-OOS comparisons are descriptive.")
    data = pd.read_csv(ROOT / "results/14_performance_summary.csv")
    basis = st.radio("Cost basis", ["Net", "Gross"], horizontal=True)
    shown = data.loc[data.cost_basis.eq(basis), ["strategy_id", "total_return", "sharpe_ratio", "maximum_drawdown"]]
    st.dataframe(shown, hide_index=True, column_config={
        "total_return": st.column_config.NumberColumn("Cumulative return", format="percent"),
        "maximum_drawdown": st.column_config.NumberColumn("Maximum drawdown", format="percent"),
    })
