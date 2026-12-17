"""Shared visual tokens and local-font styling."""
import plotly.graph_objects as go
import streamlit as st

COLORS = {
    "background": "#0B1220", "sidebar": "#111C2D", "card": "#152033", "border": "#253349",
    "text": "#E2E8F0", "muted": "#94A3B8", "accent": "#60A5FA",
    "positive": "#34D399", "negative": "#F87171",
}
STRATEGY_COLORS = {
    "AI_Equal_Weight_Net": "#34D399", "AI_MVO_Net": "#60A5FA", "AI_MVO_Gross": "#60A5FA",
    "Mixed_TR_50_50": "#94A3B8", "Mixed_Price_50_50": "#94A3B8",
    "KOSPI": "#F59E0B", "KOSDAQ": "#A78BFA", "KOSPI200": "#FBBF24", "KOSDAQ150": "#C4B5FD",
    "KOSPI200_TR_Approx": "#FBBF24", "KOSDAQ150_TR_Approx": "#C4B5FD",
}
REGIME_COLORS = {"Expansion": "#34D399", "Neutral": "#FBBF24", "Contraction": "#F87171"}
FONT = '"Malgun Gothic", "Noto Sans KR", "Segoe UI", sans-serif'


def apply_theme():
    st.html(f"""
    <style>
    .stApp, [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] {{font-family:{FONT};}}
    [data-testid="stMainBlockContainer"] {{padding:3.6rem 3rem 2.25rem; max-width: 1660px;}}
    [data-testid="stSidebar"] {{border-right:1px solid {COLORS["border"]};}}
    [data-testid="stSidebar"] [role="radiogroup"] {{gap:.25rem;}}
    [data-testid="stSidebar"] label[data-baseweb="radio"] {{padding:.43rem .25rem; margin:0;}}
    .reg-brand {{color:{COLORS["text"]}; font-weight:800; font-size:1.45rem; letter-spacing:.08em;}}
    .reg-brand span {{color:{COLORS["accent"]};}}
    .reg-sidebar-sub {{color:{COLORS["muted"]}; font-size:.77rem; line-height:1.55; margin-top:.35rem;}}
    .reg-header h1 {{font-size:clamp(2rem,4vw,3rem); line-height:1.12; margin:.2rem 0 .65rem; font-weight:750;}}
    .reg-header p {{color:{COLORS["muted"]}; font-size:.95rem; margin:0 0 1.1rem;}}
    .reg-context {{display:flex; flex-wrap:wrap; gap:.55rem 1.3rem; color:{COLORS["muted"]};
       border-bottom:1px solid {COLORS["border"]}; padding:0 0 1.25rem; margin-bottom:.4rem; font-size:.82rem;}}
    .reg-context b {{color:{COLORS["text"]}; font-weight:600;}}
    .reg-card {{background:{COLORS["card"]}; border:1px solid {COLORS["border"]}; border-radius:10px;
       padding:1.15rem 1.2rem; min-height:125px;}}
    .reg-label {{color:{COLORS["muted"]}; font-size:.85rem;}}
    .reg-value {{font-size:clamp(1.45rem,2.7vw,2.1rem); line-height:1.25; font-weight:750;
       font-variant-numeric:tabular-nums; margin:.35rem 0;}}
    .reg-detail {{color:{COLORS["muted"]}; font-size:.76rem;}}
    .reg-source {{color:{COLORS["muted"]}; font-size:.76rem; overflow-wrap:anywhere;}}
    .market-index {{background:{COLORS["card"]}; border:1px solid {COLORS["border"]}; border-radius:10px;
        padding:.85rem 1rem 0; font-variant-numeric:tabular-nums;}}
    .market-index strong {{font-size:.95rem;}}
    .market-close {{font-size:1.65rem; font-weight:750; margin:.12rem 0 .15rem;}}
    .market-changes {{display:flex; flex-wrap:wrap; gap:.25rem .95rem; font-size:.8rem;
        color:{COLORS["muted"]}; padding-bottom:.5rem;}}
    .market-changes b {{font-weight:650;}}
    .reg-probabilities {{display:flex; gap:.6rem 1.2rem; flex-wrap:wrap; font-variant-numeric:tabular-nums;}}
    .reg-probabilities b {{color:{COLORS["text"]}; margin-left:.25rem;}}
    .reg-table-wrap {{overflow-x:auto; border:1px solid {COLORS["border"]}; border-radius:8px;}}
    .reg-risk-table {{width:100%; border-collapse:collapse; white-space:nowrap;}}
    .reg-risk-table th {{text-align:left; padding:.65rem; color:{COLORS["muted"]};}}
    .reg-risk-table td {{text-align:right; padding:.65rem; font-variant-numeric:tabular-nums;}}
    .reg-risk-table tr {{border-bottom:1px solid {COLORS["border"]};}}
    .reg-risk-table tbody tr:last-child {{border-bottom:0;}}
    .reg-risk-table td.favorable {{color:{COLORS["positive"]}; font-weight:650;}}
    [data-testid="stDataFrame"] {{border:1px solid {COLORS["border"]}; border-radius:8px;}}
    @media(max-width:850px) {{[data-testid="stMainBlockContainer"] {{padding:2.75rem 1.25rem 1.5rem;}}}}
    </style>
    """)


def style_chart(figure: go.Figure):
    figure.update_layout(
        template="plotly_dark", paper_bgcolor=COLORS["background"], plot_bgcolor=COLORS["background"],
        font={"family": FONT, "color": COLORS["text"], "size": 13},
        colorway=list(dict.fromkeys(STRATEGY_COLORS.values())), margin={"l": 38, "r": 20, "t": 28, "b": 36},
        legend={"orientation": "h", "x": 0, "y": 1.04, "xanchor": "left", "yanchor": "bottom"},
        hovermode="x unified",
    )
    figure.update_xaxes(gridcolor=COLORS["border"], tickfont={"color": COLORS["muted"]}, showgrid=False)
    figure.update_yaxes(gridcolor=COLORS["border"], tickfont={"color": COLORS["muted"]}, zerolinecolor=COLORS["border"])
    return figure
