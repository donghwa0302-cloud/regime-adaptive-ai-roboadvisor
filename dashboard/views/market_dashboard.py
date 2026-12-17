"""Market prices, saved HMM regime, and frozen OOS performance."""
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import kpi, number, page_title, percent, percentage_points
from ..data_loader import DataError, catalog_table, load_table, require_cutoff
from ..theme import COLORS, REGIME_COLORS, STRATEGY_COLORS, style_chart

STRATEGIES = {
    "AI_Equal_Weight_Net": "AI Equal Weight Net",
    "AI_MVO_Net": "AI MVO Net",
    "Mixed_TR_50_50": "Mixed TR 50:50 · 근사",
    "AI_MVO_Gross": "AI MVO Gross",
    "KOSPI200": "KOSPI200 · 가격",
    "KOSDAQ150": "KOSDAQ150 · 가격",
    "KOSPI200_TR_Approx": "KOSPI200 TR · 근사",
    "KOSDAQ150_TR_Approx": "KOSDAQ150 TR · 근사",
    "Mixed_Price_50_50": "Mixed Price 50:50",
}
DEFAULT = tuple(STRATEGIES)[:3]
INDICES = ("KOSPI", "KOSDAQ", "KOSPI200", "KOSDAQ150")
REGIMES = {"Expansion": "확장", "Neutral": "중립", "Contraction": "둔화"}
PROBABILITY = {"Expansion": "p_expansion", "Neutral": "p_neutral", "Contraction": "p_contraction"}
RISK_COLUMNS = {
    "total_return": "누적수익률", "cagr": "CAGR", "annualized_volatility": "연환산 변동성",
    "sharpe_ratio": "Sharpe", "sortino_ratio": "Sortino", "maximum_drawdown": "MDD", "calmar_ratio": "Calmar",
}


def overview(settings):
    catalog, cutoff = settings["catalog"], settings["data_cutoff"]
    regime = catalog_table(catalog, "regime_daily", columns=("date", "dominant_regime", "has_hmm"),
                           date_filter="date", start=cutoff, end=cutoff)
    universe = catalog_table(catalog, "ranking_snapshot", columns=("date", "ticker", "is_member", "model_trial"),
                             date_filter="date", start=cutoff, end=cutoff)
    perf = catalog_table(catalog, "performance_full",
                         columns=("strategy", "start_date", "end_date", "comparison_period", *RISK_COLUMNS),
                         dates=("start_date", "end_date"),
                         numeric=tuple(RISK_COLUMNS))
    for frame, column in ((regime, "date"), (universe, "date"), (perf, "end_date")):
        require_cutoff(frame, column, cutoff)
    if (len(regime) != 1 or not bool(regime.iloc[0]["has_hmm"]) or universe["ticker"].duplicated().any()
            or not universe["model_trial"].eq(settings["model"]["selected_trial"]).all()
            or not perf["comparison_period"].eq("Full_OOS").all()
            or not perf["start_date"].eq(pd.Timestamp(settings["oos_period"][0])).all()
            or not perf["end_date"].eq(pd.Timestamp(cutoff)).all()):
        raise DataError("시장 국면, T01 스냅샷 또는 전체 OOS 기준 불일치")
    indexed = perf.set_index("strategy")
    if not indexed.index.is_unique or not set(STRATEGIES).issubset(indexed.index):
        raise DataError("전체 OOS 성과표의 전략 식별자 불일치")
    return regime.iloc[0]["dominant_regime"], int(universe["is_member"].sum()), indexed


def market_prices(settings):
    end = pd.Timestamp(settings["data_cutoff"])
    start = (end - pd.Timedelta(days=120)).date().isoformat()
    days = load_table("data/processed/trading_calendar.parquet", columns=("date",),
                      date_filter="date", start=start, end=settings["data_cutoff"])
    require_cutoff(days, "date", end)
    dates = pd.DatetimeIndex(days["date"].sort_values().tail(61), name="date")
    if len(dates) != 61 or not dates.is_unique:
        raise DataError("지수 비교용 61거래일 캘린더 부족")
    data = catalog_table(settings["catalog"], "market_indices", columns=("date", "index_name", "close"),
                         numeric=("close",), date_filter="date", start=dates[0].date().isoformat(),
                         end=end.date().isoformat())
    data = data[data["index_name"].isin(INDICES)]
    if data.duplicated(["date", "index_name"]).any():
        raise DataError("시장 지수의 거래일·지수 조합 중복")
    prices = data.pivot(index="date", columns="index_name", values="close").reindex(index=dates, columns=INDICES)
    return prices.where(prices.gt(0))


def index_metrics(prices):
    close = prices.iloc[-1]
    return pd.DataFrame({"close": close, "daily_return": close.div(prices.iloc[-2]).sub(1),
                         "return_20d": close.div(prices.iloc[-21]).sub(1)})


def render_indices(settings):
    st.subheader("주요 시장 지수")
    st.caption("가격지수 종가 · 최근 60거래일 추이")
    prices = market_prices(settings)
    metrics = index_metrics(prices)
    for column, name in zip(st.columns(4), INDICES, strict=True):
        row = metrics.loc[name]
        with column:
            changes = []
            for label, key in (("1일", "daily_return"), ("20일", "return_20d")):
                value = row[key]
                tone = "muted" if pd.isna(value) or value == 0 else "positive" if value > 0 else "negative"
                display = percent(value)
                changes.append(f'<span>{label} <b style="color:{COLORS[tone]}">{display}</b></span>')
            st.markdown(f'<div class="market-index"><strong>{name}</strong>'
                        f'<div class="market-close">{number(row["close"], 2)}</div>'
                        f'<div class="market-changes">{"".join(changes)}</div></div>', unsafe_allow_html=True)
            spark = style_chart(go.Figure(go.Scatter(x=prices.index[-60:], y=prices[name].iloc[-60:],
                mode="lines", line={"color": STRATEGY_COLORS[name], "width": 2}, connectgaps=False,
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.2f}<extra></extra>")))
            spark.update_layout(height=85, margin={"l": 3, "r": 3, "t": 5, "b": 3}, showlegend=False, hovermode="closest")
            spark.update_xaxes(visible=False, fixedrange=True)
            spark.update_yaxes(visible=False, fixedrange=True)
            st.plotly_chart(spark, theme=None, key=f"index_{name}", config={"displayModeBar": False})


def regime_history(settings):
    cutoff = pd.Timestamp(settings["data_cutoff"])
    first = (cutoff.to_period("M") - 11).start_time.date().isoformat()
    frame = catalog_table(settings["catalog"], "regime_daily",
                          columns=("date", "dominant_regime", "has_hmm", "hmm_effective_trading_date", *PROBABILITY.values()),
                          dates=("hmm_effective_trading_date",),
                          date_filter="date", start=first, end=settings["data_cutoff"])
    frame = frame[frame["has_hmm"].eq(True)].sort_values("date")
    require_cutoff(frame, "date", cutoff)
    monthly = frame.groupby(frame["date"].dt.to_period("M"), sort=True).tail(1)
    probs = monthly[list(PROBABILITY.values())].to_numpy(dtype=float)
    if (len(monthly) != 12 or not frame["date"].is_unique or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-6, rtol=0)
            or not frame["hmm_effective_trading_date"].le(frame["date"]).all()
            or not monthly["dominant_regime"].isin(REGIMES).all()):
        raise DataError("일별 적용 국면의 확률·월별 관측·정보 적용일 불일치")
    return monthly


def render_regime(settings):
    monthly = regime_history(settings)
    latest = monthly.iloc[-1]
    st.subheader("시장 국면 및 확률")
    st.caption("일별 적용 HMM 확률 · 최근 12개월의 각 마지막 거래일")
    labels = [
        f'<span style="color:{REGIME_COLORS[key]}">{key}<b>{percent(latest[column])}</b></span>'
        for key, column in PROBABILITY.items()
    ]
    st.markdown(f'<div class="reg-probabilities">{"".join(labels)}</div>', unsafe_allow_html=True)
    chart = style_chart(go.Figure())
    for key, col in PROBABILITY.items():
        chart.add_bar(x=monthly["date"].dt.strftime("%Y-%m"), y=monthly[col], name=f"{key} · {REGIMES[key]}",
                      marker_color=REGIME_COLORS[key], hovertemplate="%{x}<br>%{y:.4%}<extra>%{fullData.name}</extra>")
    chart.update_layout(barmode="stack", height=240, margin={"l": 38, "r": 18, "t": 32, "b": 32})
    chart.update_yaxes(range=[0, 1.001], tickformat=".0%", fixedrange=True)
    chart.update_xaxes(type="category", fixedrange=True)
    st.plotly_chart(chart, theme=None, key="regime_history", config={"displayModeBar": False})


def oos_series(settings, keys, period):
    start, end = settings["oos_period"]
    left, right = (start, end) if period == "전체" else (max(start, f"{period}-01-01"), min(end, f"{period}-12-31"))
    columns = tuple(f"cumulative_{key}" for key in keys)
    frame = catalog_table(settings["catalog"], "dashboard_series", columns=("date", *columns),
                          numeric=columns, date_filter="date", start=left, end=right).sort_values("date")
    if frame.empty or not frame["date"].is_unique:
        raise DataError("선택 구간의 OOS 거래일 누락 또는 중복")
    if right == end:
        require_cutoff(frame, "date", end)
    return frame


def render_oos(settings):
    st.subheader("OOS 누적수익률")
    start, end = settings["oos_period"]
    st.caption(f"{start} ~ {end} · 분기별 Walk-forward 역사적 모의투자 · Net은 거래비용 차감 후")
    left, right = st.columns([1, 3])
    with left:
        period = st.radio("표시 기간", ("전체", "2025", "2026"), horizontal=True, key="market_oos_period")
    with right:
        labels = st.multiselect("전략 및 벤치마크", list(STRATEGIES.values()),
                                default=[STRATEGIES[key] for key in DEFAULT], key="market_oos_series")
    st.caption("전체 OOS 시작점 기준 누적수익률 · 구간 선택 시 표시 범위만 변경")
    if not labels:
        st.info("표시 시계열 미선택")
        return
    keys = tuple(key for key, label in STRATEGIES.items() if label in labels)
    frame = oos_series(settings, keys, period)
    fig = style_chart(go.Figure())
    for key in keys:
        dash = "dash" if key.startswith("Mixed") or "TR_Approx" in key or key.endswith("_Gross") else "solid"
        fig.add_scatter(x=frame["date"], y=frame[f"cumulative_{key}"], name=STRATEGIES[key], mode="lines",
                        line={"color": STRATEGY_COLORS[key], "width": 2.3, "dash": dash}, connectgaps=False,
                        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2%}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(height=385)
    st.plotly_chart(fig, theme=None, key="market_oos_chart", config={"displayModeBar": False})


def risk_table(perf):
    return perf.loc[list(DEFAULT), list(RISK_COLUMNS)].rename(index=STRATEGIES, columns=RISK_COLUMNS)


def favorable_cells(table):
    styles = pd.DataFrame(False, index=table.index, columns=table.columns)
    for column in table:
        raw = table[column].dropna()
        if raw.empty:
            continue
        ranked = raw.abs() if column == "MDD" else raw
        best = ranked.min() if column in ("MDD", "연환산 변동성") else ranked.max()
        styles.loc[ranked[ranked.eq(best)].index, column] = True
    return styles


def render_risk(perf):
    st.subheader("전략별 위험 및 수익률")
    st.caption("전체 OOS · 누적수익률과 위험 지표는 동결 성과표 기준")
    table = risk_table(perf)
    pct_columns = ("누적수익률", "CAGR", "연환산 변동성", "MDD")
    favorable = favorable_cells(table)
    headers = "".join(f'<th scope="col">{escape(col)}</th>' for col in ("전략", *table.columns))
    rows = []
    for strategy, row in table.iterrows():
        cells = []
        for col, value in row.items():
            formatted = percent(value) if col in pct_columns else number(value, 3)
            css = ' class="favorable"' if favorable.loc[strategy, col] else ""
            cells.append(f"<td{css}>{escape(formatted)}</td>")
        rows.append(f'<tr><th scope="row">{escape(strategy)}</th>{"".join(cells)}</tr>')
    st.html(f'<div class="reg-table-wrap"><table class="reg-risk-table" aria-label="전략별 위험 및 수익률">'
            f'<thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    primary, benchmark = perf.loc[DEFAULT[0]], perf.loc[DEFAULT[2]]
    diff = primary["total_return"] - benchmark["total_return"]
    st.caption(f'동일가중의 혼합 TR 대비 수익률 차이 {percentage_points(diff)} · '
               f'연환산 변동성 {percent(primary["annualized_volatility"])} / 혼합 TR {percent(benchmark["annualized_volatility"])}')


def engine_metrics(settings):
    model, portfolio = settings["model"], settings["portfolio_rules"]
    kwargs = model["model_kwargs"]
    return {"factors": model["factor_count"], "masks": model["missing_mask_count"], "channels": kwargs["input_dim"],
            "lookback": model["lookback_days"], "horizon": model["prediction_horizon"], "layers": kwargs["num_layers"],
            "heads": kwargs["nhead"], "parameters": model["trainable_parameters"], "candidates": portfolio["top_k"],
            "rebalance": portfolio["rebalance_frequency"], "risk": settings["risk_estimator"]}


def render_engine(settings):
    st.subheader("AI 투자 엔진")
    m = engine_metrics(settings)
    for col, label, value in zip(st.columns(4), ("경제 팩터", "입력 기간", "예측 기간", "투자 후보"),
                                 (f'{m["factors"]}개', f'{m["lookback"]}거래일', f'{m["horizon"]}거래일',
                                  f'Top{m["candidates"]}'), strict=True):
        col.metric(label, value)
    with st.expander("모델 및 포트폴리오 설정"):
        st.markdown(f'**입력**　경제 팩터 {m["factors"]}개 · 결측 마스크 {m["masks"]}개 · {m["channels"]}채널')
        st.markdown(f'**Transformer**　Encoder {m["layers"]}층 · Attention Heads {m["heads"]}개 · '
                    f'학습 가능 파라미터 {number(m["parameters"])}개')
        risk = "Ledoit–Wolf" if m["risk"] == "LedoitWolf" else m["risk"]
        st.markdown(f'**포트폴리오**　{m["rebalance"].capitalize()} 리밸런싱 · 위험 추정 {risk}')


def top_five(settings):
    cutoff = settings["historic_snapshot"]["signal_date"]
    frame = catalog_table(settings["catalog"], settings["historic_snapshot"]["table_id"],
                          columns=("date", "ai_rank", "name", "ticker", "sector", "predicted_return_20d", "model_trial"),
                          numeric=("predicted_return_20d",), date_filter="date", start=cutoff, end=cutoff)
    if len(frame) != 20 or frame["ticker"].duplicated().any() or not frame["model_trial"].eq(settings["model"]["selected_trial"]).all():
        raise DataError("저장 T01 Top20 스냅샷 불일치")
    ordered = frame.sort_values("ai_rank")
    if ordered["ai_rank"].tolist() != list(range(1, 21)):
        raise DataError("저장 T01 Top20의 종목 순위 불일치")
    return ordered.head(5)


def render_top(settings):
    st.subheader("Top20 종목 미리보기")
    snapshot = settings["historic_snapshot"]
    st.caption(f'{snapshot["signal_date"]} · {snapshot["trial"]} 역사적 스냅샷 · 20거래일 모델 예측수익률')
    labels = {"ai_rank": "AI Rank", "name": "종목명", "ticker": "종목코드", "sector": "섹터",
              "predicted_return_20d": "20거래일 모델 예측수익률"}
    display = top_five(settings)[list(labels)].rename(columns=labels).astype(object)
    display[labels["predicted_return_20d"]] = display[labels["predicted_return_20d"]].map(percent)
    st.dataframe(display.where(display.notna(), "N/A"), hide_index=True, width="stretch")


def render(settings):
    cutoff = settings["data_cutoff"]
    page_title("Market Dashboard", "Quantitative Market Intelligence", cutoff)
    render_indices(settings)
    regime, count, perf = overview(settings)
    default = perf.loc[settings["default_strategy"]["performance_key"]]
    benchmark = perf.loc["Mixed_TR_50_50"]
    delta = default["total_return"] - benchmark["total_return"]
    st.subheader("핵심 지표")
    values = (
        ("Market Regime", REGIMES.get(regime, str(regime)), str(regime), "accent"),
        ("Investment Universe", f"{number(count)}개", "11월 30일 T01 순위 대상", "text"),
        ("AI Equal Weight OOS Return", percent(default["total_return"]),
         f"혼합 TR 대비 {percentage_points(delta)}", "positive" if default["total_return"] >= 0 else "negative"),
        ("AI Equal Weight Sharpe", number(default["sharpe_ratio"], 4), "전체 OOS · 무위험수익률 0", "text"),
    )
    for column, (label, value, detail, tone) in zip(st.columns(4), values, strict=True):
        with column:
            kpi(label, value, detail, tone=tone)

    render_regime(settings)
    render_oos(settings)
    render_risk(perf)
    render_engine(settings)
    render_top(settings)
    with st.expander("성과 해석 및 데이터 출처"):
        st.markdown(f'분기별 Walk-forward OOS 최종 신호일은 **{settings["oos_walk_forward"]["last_signal_date"]}**입니다. '
                    "11월 30일 T01 스냅샷은 별도 역사 모형 결과이며, 모델 예측수익률과 보정 기대수익률은 구분됩니다.")
        st.markdown("성과는 실제 계좌 성과가 아닌 역사적 모의투자 결과입니다. 혼합 TR은 근사 총수익지수이며, "
                    "전체 파이프라인의 엄격한 PIT 적합성은 인증되지 않았습니다.")
        st.markdown("AI Equal Weight는 동결 OOS에 기반한 기본 표시 전략입니다. 전략 우월성은 독립 검증되지 않았습니다.")
        st.caption("데이터 출처 · 저장 시장지수, HMM 국면, T01 순위 및 동결 OOS 성과 자료")
