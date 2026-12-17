"""Presentation helpers shared by the final research views."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..components import krw, number, percent, percentage_points
from ..research_data import csv_bytes, table
from ..theme import COLORS, FONT

MODEL_LABELS = {"T01": "T01", "2026Q4": "Q4"}
SNAPSHOTS = {"A": "11/30 T01", "B": "11/30 Q4", "C": "12/14 T01", "D": "12/14 Q4"}
SELECTION = {"Top20": "Top20", "Hysteresis": "Hysteresis 20/30", "Loyalty": "Loyalty 0.03"}
ALLOCATION = {"EW": "EW", "MVO": "MVO", "HRP": "Constrained HRP"}
REFS = {"AI_TOP20_HRP_STANDARD": "Standard HRP · 참고",
        "AI_HYSTERESIS_20_25_EW": "Hysteresis 20/25 EW · 참고",
        "AI_HYSTERESIS_20_40_EW": "Hysteresis 20/40 EW · 참고",
        "AI_LOYALTY_001_EW": "Loyalty 0.01 EW · 참고", "AI_LOYALTY_002_EW": "Loyalty 0.02 EW · 참고",
        "AI_LOYALTY_005_EW": "Loyalty 0.05 EW · 참고"}
FIELDS = {
    "ticker": "종목코드", "stock_name": "종목명", "name": "종목명", "sector": "섹터", "market": "시장",
    "rank": "원본 AI 순위", "ai_rank": "원본 AI 순위", "original_ai_rank": "원본 AI 순위",
    "predicted_return_20d": "Transformer 예측수익률 (20거래일)", "predicted_return_20d_raw": "Transformer 예측수익률 (20거래일)",
    "loyalty_score": "Loyalty 보정 점수", "loyalty_adjusted_score": "Loyalty 보정 점수",
    "target_weight": "목표 비중", "actual_weight": "실제 모의 보유 비중", "selection_status": "선정 상태",
    "selection_reason": "선정 사유", "holding_status": "보유 상태", "signal_date": "신호일", "execution_date": "체결일",
    "total_return": "누적수익률", "cagr": "CAGR", "annualized_volatility": "연환산 변동성", "sharpe_ratio": "Sharpe",
    "sortino_ratio": "Sortino", "maximum_drawdown": "MDD", "calmar_ratio": "Calmar",
    "average_monthly_two_way_turnover": "월평균 양방향 회전율", "total_transaction_costs": "총 거래비용",
    "average_effective_stock_count": "평균 유효 종목 수", "holding_quantity": "수정주가 기준 가상 수량",
    "trade_quantity": "수정주가 기준 가상 체결 수량", "linked_contribution": "연결 기여도",
    "period_contribution": "월간 기여도", "adjusted_price_return": "보유 구간 수정주가 수익률",
}
RATES = {"predicted_return_20d", "predicted_return_20d_raw", "total_return", "cagr", "annualized_volatility",
         "maximum_drawdown", "target_weight", "actual_weight", "target_sector_weight", "actual_sector_weight",
         "average_monthly_two_way_turnover", "two_way_turnover", "one_way_turnover", "adjusted_price_return",
         "expected_portfolio_volatility", "maximum_stock_weight", "maximum_sector_weight",
         "maximum_actual_stock_weight", "maximum_actual_sector_weight", "benchmark_cumulative_return",
         "calibrated_return_20d", "component_risk_ratio", "positive_fraction", "inference_coverage"}
POINTS = {"linked_contribution", "period_contribution", "sector_return_contribution", "excess_cumulative_return",
          "selection_effect", "allocation_effect", "combined_effect", "interaction_difference",
          "annualized_return_difference", "volatility_difference", "mdd_difference"}
MONEY = {"final_nav", "total_transaction_costs", "total_transaction_cost", "trade_notional", "cash_balance",
         "execution_price", "market_value", "pnl", "commission", "slippage_cost", "sell_tax"}


def labels(include_reference=False):
    result = {r.strategy_id: f"{SELECTION[r.selection]} · {ALLOCATION[r.allocation]}"
              for r in table("registry").itertuples()}
    if include_reference:
        result.update(REFS)
    return result


def section(options, key):
    return st.radio("분석 구획", list(options), horizontal=True, key=key, label_visibility="collapsed")


def strategy_select(key, *, index=0, include_reference=False):
    mapping = labels(include_reference)
    return st.selectbox("전략", list(mapping), index=index, format_func=mapping.__getitem__, key=key)


def choice(key):
    coverage = table("ranking", columns=("signal_date", "model_id")).drop_duplicates()
    first, second = st.columns(2)
    with first:
        date = st.selectbox("추론 기준일", sorted(coverage.signal_date.unique()), key=key+"_date")
    with second:
        model = st.selectbox("모델", list(MODEL_LABELS), format_func=MODEL_LABELS.__getitem__, key=key+"_model")
    if date == "2026-11-30" and model == "2026Q4":
        st.info("11월 30일 Q4는 소급 추론입니다. 이 날짜의 운영 모델 성과를 의미하지 않습니다.")
    return date, model


def plot(fig, key, ylabel="", *, rate=False, height=340):
    fig.update_layout(template="plotly_dark", paper_bgcolor=COLORS["background"], plot_bgcolor=COLORS["background"],
                      font={"family": FONT, "color": COLORS["text"]}, height=height,
                      margin={"l": 48, "r": 24, "t": 18, "b": 48},
                      legend={"orientation": "h", "y": -0.22, "title_text": ""})
    fig.update_yaxes(title_text=ylabel, gridcolor=COLORS["border"], tickformat=".0%" if rate else None)
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def display(frame, columns=None, *, height=350, rates=(), points=(), money=()):
    data = frame[[c for c in columns if c in frame]].copy() if columns else frame.copy()
    if data.empty:
        st.info("선택한 조건에 표시할 승인 자료가 없습니다.")
        return
    for col in data:
        if col in RATES or col in rates:
            data[col] = data[col].map(percent)
        elif col in POINTS or col in points:
            data[col] = data[col].map(percentage_points)
        elif col in MONEY or col in money:
            data[col] = data[col].map(krw)
        elif pd.api.types.is_float_dtype(data[col]) and col not in {"unexplained_residual", "running_unexplained_residual"}:
            data[col] = data[col].map(lambda x: number(x, 4))
    st.dataframe(data.rename(columns=FIELDS), hide_index=True, width="stretch", height=height)


def signed_bars(frame, x, y, key, *, rate=True, ylabel=""):
    if frame.empty:
        st.info("표시할 자료가 없습니다.")
        return
    colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in frame[y]]
    fig = go.Figure(go.Bar(x=frame[x], y=frame[y], marker_color=colors))
    plot(fig, key, ylabel, rate=rate)


def heat(frame, key, *, center=False, percent_values=False, missing_text="자료 없음", height=390, annotate=False):
    if frame.empty:
        st.info("표시할 행렬이 없습니다.")
        return
    fig = px.imshow(frame.to_numpy(float), x=frame.columns.astype(str), y=frame.index.astype(str),
                    aspect="auto", color_continuous_scale="RdBu" if center else "Blues",
                    color_continuous_midpoint=0 if center else None,
                    labels={"color": "%" if percent_values else "값"})
    fmt = ".2%" if percent_values else ".3f"
    fig.update_traces(hovertemplate="%{y} · %{x}<br>%{z:"+fmt+"}<extra></extra>", hoverongaps=False)
    if annotate:
        text = [[(missing_text if pd.isna(v) else (percent(v) if percent_values else number(v, 2)))
                 for v in row] for row in frame.to_numpy()]
        fig.update_traces(text=text, texttemplate="%{text}")
    if percent_values:
        fig.update_layout(coloraxis_colorbar_tickformat=".0%")
    plot(fig, key, height=height)


def download(label, frame, key):
    st.download_button(label, csv_bytes(frame), file_name=key+".csv", mime="text/csv", key=key, on_click="ignore")


def methodology(message):
    st.caption(message)
