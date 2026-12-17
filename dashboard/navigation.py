"""Sidebar navigation for the seven local application views."""
import streamlit as st

from .components import methodology
from .settings import SUBTITLE, service_settings
from .views import (ai_stock_selection, backtest_performance, factor_analysis, forward_performance,
                    market_dashboard, market_regime, portfolio_optimization)
from .views import integrated_performance, integrated_research

VIEWS = {
    "Market Dashboard": market_dashboard.render,
    "Market Regime": market_regime.render,
    "Factor Analysis": factor_analysis.render,
    "AI Stock Selection": ai_stock_selection.render,
    "Portfolio Optimization": portfolio_optimization.render,
    "Backtest Performance": backtest_performance.render,
    "Forward Performance": forward_performance.render,
}


def render():
    settings = service_settings()
    options = [page["name"] for page in settings["pages"]]
    with st.sidebar:
        st.markdown('<div class="reg-brand">REGIME <span>AI</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="reg-sidebar-sub">{SUBTITLE}</div>', unsafe_allow_html=True)
        st.divider()
        selection = st.radio("서비스 메뉴", options, key="service_menu", label_visibility="collapsed")
        st.divider()
        st.markdown("**모델 상태**")
        st.caption(f'{settings["historic_snapshot"]["trial"]} 역사 모델 · 동결')
        st.caption(f'2025Q1–2026Q4 Walk-forward · 저장 모델 {settings["oos_walk_forward"]["model_count"]}개')
        st.markdown("**데이터 기준일**")
        st.caption(settings["data_cutoff"])
        methodology("저장 산출물 기반 연구 대시보드")
    modern = {
        "AI Stock Selection": integrated_research.render_stock,
        "Portfolio Optimization": integrated_research.render_portfolio,
        "Backtest Performance": integrated_performance.render,
    }
    if selection in modern:
        legacy = st.toggle("이전 동결 분석 보기", key="research_legacy_view")
        (VIEWS[selection] if legacy else modern[selection])(settings)
    else:
        VIEWS[selection](settings)
        if selection == "Market Dashboard":
            integrated_performance.market_summary(settings)
