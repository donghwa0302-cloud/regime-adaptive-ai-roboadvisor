"""Display the frozen quarterly walk-forward backtest and its diagnostics."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import backtest_data as bt
from ..components import kpi, number, page_title, percent, percentage_points
from ..data_loader import load_json, load_table
from ..theme import COLORS, REGIME_COLORS, STRATEGY_COLORS, style_chart

SECTIONS = ("Performance Overview", "Risk Analytics", "Return Attribution", "Trading & Execution", "Walk-forward Analysis")
WARM = "#FBBF24"


def plot(fig, key, height=360):
    style_chart(fig)
    fig.update_layout(height=height, margin={"l": 45, "r": 20, "t": 32, "b": 35})
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False})


def color(key):
    return "#A78BFA" if key == bt.GROSS else STRATEGY_COLORS.get(key, COLORS["accent"])


def table(frame, rates=(), points=(), units=(), **kwargs):
    view = frame.copy()
    for key in rates:
        view[key] = view[key].map(lambda x: percent(x, 4))
    for key in points:
        view[key] = view[key].map(lambda x: percentage_points(x, 4))
    for key in units:
        view[key] = view[key].map(lambda x: number(x))
    for key in view.columns[view.isna().any()]:
        view[key] = view[key].map(lambda x: "N/A" if pd.isna(x) else str(x))
    st.dataframe(view, width="stretch", **kwargs)


def fmt_day(day):
    return "N/A" if pd.isna(day) else pd.Timestamp(day).date().isoformat()


def line(frame, key, *, pct=True, title="", height=350):
    fig = go.Figure()
    for col in frame:
        fig.add_scatter(x=frame.index, y=frame[col], name=bt.STRATEGIES.get(col, col), mode="lines", line_color=color(col),
                        connectgaps=False)
    fig.update_yaxes(tickformat=".0%" if pct else ",.0f", title=title)
    plot(fig, key, height)


def cards(row, excess):
    labels = ("Cumulative Return", "Final NAV", "CAGR", "Sharpe Ratio", "Maximum Drawdown", "Benchmark Excess Return")
    values = (percent(row["total_return"], 4), number(row["final_nav"]) + "원", percent(row["cagr"], 4),
              number(row["sharpe_ratio"], 6), percent(row["maximum_drawdown"], 4), percentage_points(excess, 4))
    for col, title, value in zip(st.columns(6), labels, values, strict=True):
        with col:
            kpi(title, value, "전체 OOS · Mixed TR 대비" if title == labels[-1] else "전체 OOS · 최종 저장값")


def annual_chart(keys, key):
    data = bt.period_returns("yearly_returns", keys)
    fig = go.Figure()
    for strategy in keys:
        fig.add_bar(x=[str(year) + (" · 11월까지" if str(year) == "2026" else "") for year in data.index],
                    y=data[strategy], name=bt.STRATEGIES[strategy], marker_color=color(strategy))
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickformat=".0%")
    plot(fig, key, 310)
    return data


def overview(settings, perf, summary, selected, schedule):
    st.subheader("Performance Overview")
    start, end = map(pd.Timestamp, settings["oos_period"])
    st.caption(f'{fmt_day(start)} ~ {fmt_day(end)} · 초기 NAV {number(summary["initial_capital"])}원 · '
               f'평가 {int(perf["valuation_days"].iloc[0])}거래일 · 리밸런싱 {len(schedule)}회 · '
               f'첫 모의 체결 {summary["first_execution"]} · 마지막 신호 {fmt_day(schedule["signal_date"].iloc[-1])}.')
    st.caption("전체 OOS에는 첫 체결 전 현금 대기가 포함됩니다. 첫 체결 이후 별도 저장 성과는 첫 체결일 종가를 기준점으로 사용합니다.")
    left, right = st.columns(2)
    with left:
        extra = st.multiselect("추가 비교", list(bt.STRATEGIES), default=[bt.MVO],
                               format_func=bt.STRATEGIES.__getitem__, key="backtest_extra")
    with right:
        interval = st.date_input("차트 표시 기간", (start.date(), end.date()), min_value=start.date(), max_value=end.date(),
                                 key="backtest_range")
    mode = st.radio("누적수익률 기준", ("전체 OOS 기준", "선택 구간 재기준화"), horizontal=True, key="backtest_rebase")
    keys = tuple(dict.fromkeys([selected, bt.MAIN, *extra]))
    if len(interval) == 2:
        data = bt.daily(keys, ("nav", "cumulative")).loc[str(interval[0]):str(interval[1])]
        if data.empty:
            st.info("선택 범위의 저장 거래일 · N/A")
        else:
            returns = bt.return_view(data, keys, mode == "선택 구간 재기준화")
            base = data.index[0] if mode == "선택 구간 재기준화" else start
            st.caption(f"수익률 계산 기준 종가 {fmt_day(base)}. 상단 KPI는 전체 OOS 저장값입니다. NAV는 실제 저장 평가액입니다.")
            nav = data[[f"nav_{k}" for k in keys]].set_axis(keys, axis=1)
            line(nav, "oos_nav", pct=False, title="일별 NAV (원)")
            line(returns, "oos_cumulative", title="누적수익률")
            gap = returns[selected] - returns[bt.MAIN]
            line(gap.rename("누적수익률 차이").to_frame(), "oos_excess_line", title="Mixed TR 대비 차이 (%p)", height=255)
    st.caption("Mixed TR 50:50은 근사 총수익지수 두 개를 월말 종가에 50:50으로 재조정하며 거래비용을 제외합니다. "
               "Mixed Price 50:50은 같은 방식의 가격지수 조합입니다.")
    st.markdown("**전체 OOS 전략 및 벤치마크**")
    columns = ["total_return", "final_nav", "cagr", "annualized_volatility", "sharpe_ratio", "sortino_ratio", "maximum_drawdown", "calmar_ratio"]
    titles = ["누적수익률", "최종 NAV (원)", "CAGR", "연환산 변동성", "Sharpe", "Sortino", "MDD", "Calmar"]
    table(perf[columns].rename(index=bt.STRATEGIES).set_axis(titles, axis=1),
          rates=(titles[0], titles[2], titles[3], titles[6]), units=(titles[1],))
    st.caption("수익률·위험조정 지표는 높을수록, 변동성은 낮을수록 유리합니다. MDD는 0에 가까울수록 낙폭이 작습니다.")
    a, b = st.columns(2)
    for col, field, key, title in ((a, "final_nav", "oos_final_bar", "최종 NAV (원)"),
                                   (b, "total_return", "oos_return_bar", "누적수익률")):
        with col:
            order = perf[field].sort_values()
            fig = go.Figure(go.Bar(x=order, y=[bt.STRATEGIES[k] for k in order.index], orientation="h",
                                   marker_color=[color(k) for k in order.index]))
            fig.update_xaxes(title=title, tickformat=".0%" if field == "total_return" else ",.0f")
            plot(fig, key, 370)
    annual_chart(keys, "overview_year")
    with st.expander("첫 체결일 종가 기준 성과"):
        active = bt.final_table("performance_active_period").set_index("strategy").loc[list(keys)]
        table(active[["start_date", "end_date", "total_return", "annualized_volatility", "sharpe_ratio"]]
              .rename(index=bt.STRATEGIES), rates=("total_return", "annualized_volatility"))
        st.caption("첫 체결일 종가부터 재기준화한 성과입니다. 첫 체결일 종가에 반영된 장중 손익과 비용은 기준 NAV에 포함됩니다.")


def risk(perf, selected):
    st.subheader("Risk Analytics")
    cfg = bt.config()
    keys = tuple(dict.fromkeys((selected, bt.MAIN)))
    source = bt.daily(keys, ("nav", "drawdown", "return"))
    row = perf.loc[selected]
    metrics = ["annualized_volatility", "downside_volatility", "maximum_drawdown", "sharpe_ratio", "sortino_ratio", "calmar_ratio"]
    record = row[metrics].to_dict()
    rel = bt.relative(keys)
    for key in ("beta", "annualized_alpha", "tracking_error", "information_ratio"):
        record[key] = rel.at[selected, key] if selected in rel.index else np.nan
    labels = ["연환산 변동성", "Downside Risk", "MDD", "Sharpe", "Sortino", "Calmar",
              "Benchmark Beta", "연환산 Alpha", "Tracking Error", "Information Ratio"]
    table(pd.DataFrame([record]).set_axis(labels, axis=1), rates=(*labels[:3], labels[-3], labels[-2]), hide_index=True)
    st.caption(f'전체 OOS 종가 간 수익률 {int(row["return_observations"])}개 · 연 {cfg["annual_trading_days"]}거래일 · '
               "표본 표준편차(ddof=1) · 무위험수익률 0. 하방위험은 음의 수익률 부분의 제곱평균제곱근을 연환산합니다. "
               "초기 0 수익률을 넣는 별도 엔진 집계와 관측치 정의가 다릅니다.")
    if selected in rel.index:
        r = rel.loc[selected]
        st.caption(f'누적 초과수익률 {percentage_points(r["cumulative_excess_return"], 4)} · 연환산 Alpha {percent(r["annualized_alpha"], 4)}. '
                   "Alpha는 Mixed TR 대비 일별 회귀 절편 × 252이며, 누적수익률 차이나 통계적 유의성을 뜻하지 않습니다.")
    else:
        st.caption("상대 위험 지표는 저장된 AI 전략 비교에서 제공됩니다. 선택 벤치마크에는 N/A를 표시합니다.")
    peak, trough = row["mdd_peak_date"], row["mdd_trough_date"]
    recovered = bt.drawdown_window(source[f"nav_{selected}"], peak, trough)
    fig = go.Figure()
    for key in keys:
        fig.add_scatter(x=source.index, y=source[f"drawdown_{key}"], name=bt.STRATEGIES[key], mode="lines", line_color=color(key))
    fig.add_vrect(x0=peak, x1=trough, fillcolor="#F87171", opacity=.12, line_width=0)
    fig.add_vrect(x0=trough, x1=source.index[-1] if pd.isna(recovered) else recovered,
                  fillcolor=WARM, opacity=.10, line_width=0)
    fig.update_yaxes(tickformat=".0%")
    plot(fig, "oos_drawdown")
    st.caption(f'최대낙폭 고점 {fmt_day(peak)} · 저점 {fmt_day(trough)} · '
               f'고점 회복 {fmt_day(recovered) if pd.notna(recovered) else "N/A · 종료일까지 미회복"}.')
    days = st.radio("Rolling 거래일", (20, 60, 120), index=1, horizontal=True, key="backtest_rolling")
    returns = source[[f"return_{k}" for k in keys]].set_axis(keys, axis=1)
    vol, sharpe = bt.rolling(returns, days, cfg["annual_trading_days"])
    line(vol, "oos_rolling_vol", title=f"{days}D Rolling Volatility")
    line(sharpe, "oos_rolling_sharpe", pct=False, title=f"{days}D Rolling Sharpe")
    st.caption(f'유효 수익률 {days}개 미만과 표준편차가 0인 Sharpe는 N/A입니다.')
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for key in keys:
            fig.add_histogram(x=returns[key].dropna(), name=bt.STRATEGIES[key], marker_color=color(key), opacity=.65, histnorm="percent")
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title="일별 종가 간 수익률", tickformat=".1%")
        plot(fig, "oos_daily_hist")
    with right:
        fig = go.Figure()
        for key, point in perf.iterrows():
            fig.add_scatter(x=[point["annualized_volatility"]], y=[point["cagr"]], mode="markers",
                            marker={"color": color(key), "size": 10}, name=bt.STRATEGIES[key])
        fig.update_xaxes(title="연환산 실현 변동성", tickformat=".0%")
        fig.update_yaxes(title="CAGR", tickformat=".0%")
        plot(fig, "oos_risk_return")
    st.caption("저장 OOS에서 MVO Net의 실현 변동성은 동일가중보다 낮았고 Sharpe는 낮았으며 MDD는 더 깊었습니다.")


def attribution(selected):
    st.subheader("Return Attribution")
    keys = tuple(dict.fromkeys((selected, bt.EW, bt.MVO, bt.MAIN)))
    monthly = bt.period_returns("monthly_returns", keys)
    dates = pd.PeriodIndex(monthly.index, freq="M")
    heat = pd.DataFrame({"year": dates.year, "month": dates.month, "value": monthly[selected].to_numpy()})
    pivot = heat.pivot(index="year", columns="month", values="value").reindex(columns=range(1, 13))
    ext = np.nanmax(np.abs(pivot)) or 1
    text = pivot.map(lambda x: percent(x, 1)).to_numpy()
    fig = go.Figure(go.Heatmap(x=[f"{n}월" for n in pivot.columns], y=["2025", "2026 · 11월까지"], z=pivot.to_numpy(),
                               text=text, texttemplate="%{text}", zmin=-ext, zmax=ext,
                               colorscale=[[0, "#F87171"], [.5, "#172840"], [1, "#34D399"]],
                               hovertemplate="%{y} %{x}<br>%{text}<extra></extra>"))
    plot(fig, "oos_monthly_heat", 250)
    values = monthly[selected]
    a, b, c, d = st.columns(4)
    a.metric("상승 월", percent(values.gt(0).mean(), 1))
    b.metric("하락 월", percent(values.lt(0).mean(), 1))
    c.metric(f"최고 월 · {values.idxmax()}", percent(values.max(), 2))
    d.metric(f"최저 월 · {values.idxmin()}", percent(values.min(), 2))
    gap = (bt.period_returns("monthly_excess_returns", (selected,))[selected] if selected in (bt.EW, bt.MVO, bt.GROSS)
           else values - monthly[bt.MAIN])
    fig = go.Figure(go.Bar(x=gap.index, y=gap, marker_color=[color(bt.EW) if v >= 0 else COLORS["negative"] for v in gap]))
    fig.update_yaxes(title="월별 Mixed TR 초과수익률 (%p)", tickformat=".0%")
    plot(fig, "oos_monthly_excess")
    annual = annual_chart(keys, "attribution_year")
    table(annual.rename(index=lambda x: f"{x} · 11월까지" if str(x) == "2026" else str(x), columns=bt.STRATEGIES),
          rates=tuple(bt.STRATEGIES[k] for k in keys))
    st.caption("월별·연도별 수익률은 저장 일별 수익률의 복리 연결입니다. 2026년은 11월 30일까지입니다. "
               "종목·섹터별 실현 기여도는 체결·보유·비용을 포함한 배분 대사가 없어 표시하지 않습니다. "
               "리밸런싱 상세에서 선정 종목, 섹터 및 목표·체결 후 비중을 확인할 수 있습니다.")


def trading(settings, schedule):
    st.subheader("Trading & Execution")
    cfg = bt.oos_config()
    st.caption(f'월말 종가 신호 → 다음 거래일 시가 모의 체결 · AI Top{cfg["top_k"]} · 분기별 재학습 · 초기 NAV {number(cfg["initial_capital"])}원.')
    st.caption(f'수수료 {percent(cfg["commission_rate"], 3)} 양방향 · 슬리피지 {percent(cfg["slippage_rate"], 2)} '
               "매수 가격 가산·매도 가격 차감 · 매도세 "
               + " / ".join(f"{year} {percent(rate, 2)}" for year, rate in cfg["sell_tax_by_year"].items()) + ".")
    st.caption("매도를 먼저 처리하고 현금과 비용 제약에 따라 매수액을 비례 조정합니다. 미체결 매도는 보유에 남을 수 있으며 "
               "거래정지·유효 가격 결측 주문은 미체결 처리합니다. 평가 가격 결측에는 가용한 직전 평가 가격을 사용할 수 있습니다.")
    logs = bt.execution_logs()
    totals, monthly = bt.execution_costs()
    totals["filled"] = totals["buy_fills"] + totals["sell_fills"]
    costs = ["commission", "tax", "slippage", "total_cost"]
    table(totals.rename(index=bt.STRATEGIES), units=costs)
    stored = load_json(f"{bt.FINAL}/transaction_cost_analysis.json")
    st.caption(f'MVO Gross–Net 최종 NAV 차이 {number(stored["terminal_wealth_difference"], 2)}원 · '
               f'수익률 차이 {percentage_points(stored["cumulative_return_drag"], 4)}. '
               "거래비용 합계와 최종 자산 차이는 비용 이후의 운용 경로와 복리 효과로 달라집니다.")
    key = st.radio("체결 자료 전략", tuple(bt.EXECUTION), index=0, horizontal=True, format_func=bt.STRATEGIES.__getitem__,
                   key="execution_strategy")
    selected = logs[logs["strategy"].eq(key)].merge(monthly[monthly["strategy"].eq(key)]
                                                    [["execution_date", "buy_fills", "sell_fills"]],
                                                    on="execution_date", how="left", validate="one_to_one")
    fig = go.Figure()
    for field, label, shade in (("buy_notional", "매수", color(bt.EW)), ("sell_notional", "매도", color(bt.MVO))):
        fig.add_bar(x=selected["execution_date"], y=selected[field], name=label, marker_color=shade)
    fig.update_yaxes(title="월별 거래금액 (원)", tickformat=",.0f")
    plot(fig, "trade_notional")
    line(selected.set_index("execution_date")[["two_way_turnover", "half_turnover"]]
         .set_axis(["양방향 회전율", "편도 환산"], axis=1), "trade_turnover", title="회전율")
    st.caption("양방향 회전율은 매수와 매도 기준가 거래액의 합 ÷ 실행 직전 NAV입니다. 편도 환산은 그 절반입니다.")
    table(selected[["signal_date", "execution_date", "total_cost", "two_way_turnover", "half_turnover", "cash_weight",
                    "target_tracking_error_l1", "buy_fills", "sell_fills", "unfilled_order_count"]],
          rates=("two_way_turnover", "half_turnover", "cash_weight", "target_tracking_error_l1"), units=("total_cost",), hide_index=True)
    audit = bt.exposure_audit()
    st.caption(f'MVO 저장 목표 상한 준수 22/22회. 시가 체결 직후 상한 초과는 종목 '
               f'{audit["mvo_open_stock_cap_exceeded_months"]}회(최대 {percent(audit["mvo_max_open_stock_weight"], 4)}), '
               f'섹터 {audit["mvo_open_sector_cap_exceeded_months"]}회(최대 {percent(audit["mvo_max_open_sector_weight"], 4)}). '
               f'동일가중에는 MVO 섹터 상한을 강제하지 않아 목표 비중 초과 월이 {audit["equal_weight_target_sector_excess_months"]}회입니다.')
    st.subheader("Rebalance Explorer")
    by_date = schedule.set_index("signal_date", drop=False)
    signal = st.selectbox("신호일", list(by_date.index), index=len(by_date) - 1, format_func=fmt_day, key="rebalance_date")
    entry = by_date.loc[signal]
    positions, trades, unfilled, log, start_cash, prior_cash_weight = bt.explorer(entry, key)
    ranked = positions[positions["ai_rank"].notna()]
    probability = ranked[["p_expansion", "p_neutral", "p_contraction"]].iloc[0]
    regime = probability.idxmax().removeprefix("p_").title()
    st.markdown(f'{fmt_day(signal)} 신호 · {fmt_day(entry["execution_date"])} 체결 · {entry["model_quarter"]} · '
                f'<span style="color:{REGIME_COLORS[regime]}">거래 적용 국면 {regime}</span>', unsafe_allow_html=True)
    st.caption(f'실행 전 현금 {number(start_cash, 2)}원 · 직전 종가 현금 비중 {percent(prior_cash_weight, 4)} · '
               f'실행 후 현금 {number(log["cash_after"], 2)}원 ({percent(log["cash_weight"], 4)}).')
    headings = ["AI Rank", "종목명", "섹터", "20D 예측수익률", "순위 백분위", "EW 목표", "MVO 목표", "체결 직후 비중", "당일 종가 비중"]
    fields = ["ai_rank", "name", "sector", "predicted_return_20d", "percentile", "ew_target", "mvo_target", "executed_open_weight", "close_weight"]
    table(positions[fields].set_axis(headings, axis=1), rates=headings[3:])
    st.caption("체결 직후 비중은 저장 보유 수량을 수정시가로 평가하고 저장 실행 직후 NAV로 나눴습니다. "
               "수정시가가 없으면 저장된 직전 보유 평가가를 사용하며 대사가 성립할 때만 표시합니다. "
               "시가 체결 이후 가격 변동은 당일 종가 비중에 반영됩니다.")
    if positions["used_prior_mark"].any():
        st.caption("직전 보유 평가가 사용 · " + ", ".join(positions.index[positions["used_prior_mark"]].tolist()))
    with st.expander("리밸런싱 섹터 구성"):
        weights = ["ew_target", "mvo_target", "executed_open_weight", "close_weight"]
        groups = positions.assign(sector=positions["sector"].fillna("N/A")).groupby("sector")
        sectors = groups[weights].sum(min_count=1).join(groups["ai_rank"].count().rename("candidates"))
        labels = ["EW 목표", "MVO 목표", "체결 직후", "당일 종가", "후보 종목 수"]
        table(sectors.set_axis(labels, axis=1), rates=labels[:4])
        st.caption("당월 후보 밖 보유 종목의 섹터는 이 표에서 N/A로 분리합니다.")
    with st.expander(f"체결 {len(trades)}건 · 미체결 {len(unfilled)}건", expanded=True):
        table(trades[["ticker", "side", "reference_notional", "execution_notional", "commission", "tax", "slippage", "total_cost"]],
              units=("reference_notional", "execution_notional", "commission", "tax", "slippage", "total_cost"), hide_index=True)
        if unfilled.empty:
            st.caption("저장 미체결 주문 없음")
        else:
            table(unfilled[["ticker", "side", "requested_notional", "reason"]], units=("requested_notional",), hide_index=True)


def walk_forward(settings):
    st.subheader("Walk-forward Analysis")
    data = bt.quarters(settings)
    cfg = bt.oos_config()
    st.caption(f'분기마다 새 모델을 초기화하고 cutoff까지 가용한 라벨로 학습 구간을 확장했습니다. '
               f'고정 T01 설정 · {cfg["optimizer"]} · 학습률 {cfg["learning_rate"]} · Huber δ {cfg["huber_delta"]} · '
               f'Weight Decay {cfg["weight_decay"]} · Gradient Clip {cfg["gradient_clip_norm"]} · '
               f'Seed {cfg["seed"]} · {cfg["epochs"]} epochs.')
    st.caption("OOS에서 하이퍼파라미터를 재선택하지 않았습니다. 계획된 expanding 교차검증은 미실시이며, "
               "분기별 expanding-window 학습과 구분됩니다. 2026-11-30 T01 역사적 스냅샷은 별도입니다.")
    fig = go.Figure()
    for label, begin, end, shade in (("학습 신호", "first_signal_date", "last_signal_date", color(bt.MVO)),
                                      ("모델 적용", "deployment_start", "deployment_end", color(bt.EW))):
        fig.add_bar(y=data["quarter"], x=(data[end] - data[begin]).dt.total_seconds() * 1000,
                    base=data[begin].dt.strftime("%Y-%m-%d"), orientation="h", name=label, marker_color=shade,
                    customdata=data[[begin, end]].astype(str).to_numpy(),
                    hovertemplate="%{y}<br>%{customdata[0]} ~ %{customdata[1]}<extra>%{fullData.name}</extra>")
    fig.update_xaxes(type="date")
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(autorange="reversed")
    plot(fig, "walk_forward_timeline", 365)
    fig = go.Figure(go.Bar(x=data["quarter"], y=data["training_samples"], marker_color=color(bt.MVO)))
    fig.update_yaxes(title="학습 시퀀스 수")
    plot(fig, "walk_forward_samples", 275)
    fields = ["quarter", "first_signal_date", "last_signal_date", "last_label_available_date", "training_cutoff",
              "training_samples", "completed_epochs", "deployment_start", "deployment_end", "signal_count"]
    labels = ["분기", "첫 학습 신호", "마지막 학습 신호", "마지막 라벨 가용일", "학습 cutoff",
              "학습 시퀀스", "Epoch", "적용 시작", "적용 종료", "월별 신호 수"]
    table(data[fields].set_axis(labels, axis=1), hide_index=True)
    with st.expander("분기별 월말 신호 및 체결일"):
        table(bt.schedule(settings), hide_index=True)
    trade_returns = bt.daily((bt.EW, bt.MVO, bt.MAIN), ("return",))
    periods = trade_returns.index.to_period("Q")
    quarters = (1 + trade_returns).groupby(periods).prod() - 1
    quarters.columns = [bt.STRATEGIES[k] for k in (bt.EW, bt.MVO, bt.MAIN)]
    quarters.index = quarters.index.astype(str)
    st.markdown("**분기별 모의 운용 수익률**")
    table(quarters, rates=list(quarters))
    st.caption("일별 수익률을 달력 분기별로 복리 연결했습니다. 이전 모델 신호에서 이어진 포지션을 포함하며 개별 모델의 수익 기여도는 분리하지 않습니다. "
               "2026Q4는 11월 30일까지입니다.")
    accepted = bt.acceptance()
    infer, settle = accepted["80-D"], accepted["80-E"]
    with st.expander("Windows 재현 검증"):
        snapshot = accepted["80-A"]
        st.write(f'T01 역사적 스냅샷 추론의 엄격 검증 {snapshot["passed"]}/{snapshot["total"]} FAIL · 조건부 승인. '
                 f'Top20 구성과 순서는 각각 {snapshot["top20_membership"]}/20 및 {snapshot["top20_order"]}/20 일치했습니다.')
        st.write(f'분기별 모델 추론의 엄격 검증 {infer["passed"]}/{infer["total"]} FAIL · 후속 개발 조건부 승인. '
                 f'CPU/GPU 간 미세 예측 오차와 일부 순위 변동이 있었으며 전체 순위 일치율 {percent(infer["rank_match_rate"], 4)}. '
                 f'월별 Top20 구성 {infer["top20_membership_matches"]}/440, '
                 f'순서 {infer["top20_order_matches"]}/440 일치했습니다.')
        st.write(f'모의 투자 출력은 저장 예측과 Windows 예측 입력에서 재현됐습니다. 엄격 검증 {settle["passed"]}/{settle["total"]} FAIL · '
                 f'후속 개발 조건부 승인. 회계 잔차 비교 오차가 허용범위를 넘은 기록을 보존했습니다 '
                 f'(최대 {settle["max_settlement_residual_comparison_error_krw"]:.3e}원).')


def render(settings):
    page_title("Backtest Performance", "분기별 Walk-forward 모의 성과, 위험과 체결 분석", settings["data_cutoff"])
    performance, summary = bt.results(settings)
    schedule = bt.schedule(settings)
    st.caption("역사적 모의투자 결과 · 사후 관측된 OOS에 근거해 동일가중을 기본 표시 전략으로 설정했습니다.")
    selected = st.selectbox("성과 기준 전략", list(bt.STRATEGIES), format_func=bt.STRATEGIES.__getitem__, key="backtest_strategy")
    row = performance.loc[selected]
    cards(row, row["total_return"] - performance.at[bt.MAIN, "total_return"])
    chosen = st.radio("백테스트 분석 구획", SECTIONS, horizontal=True, label_visibility="collapsed", key="backtest_section")
    if chosen == SECTIONS[0]:
        overview(settings, performance, summary, selected, schedule)
    elif chosen == SECTIONS[1]:
        risk(performance, selected)
    elif chosen == SECTIONS[2]:
        attribution(selected)
    elif chosen == SECTIONS[3]:
        trading(settings, schedule)
    else:
        walk_forward(settings)
    with st.expander("연구 방법론 및 한계"):
        for item in bt.limitations()["items"]:
            st.markdown(f'- {item["detail_ko"]}')
        st.markdown("- 단순 팩터 전략 및 다른 ML 모델과의 비교는 미실시입니다. 성과의 통계적 유의성은 검증하지 않았습니다.\n"
                    "- 시가 체결 가능성은 일중 거래량으로 근사했습니다. 목표 비중과 체결 직후·당일 종가 비중은 시점과 산식이 다릅니다.\n"
                    "- 저장 결과는 역사적 모의투자이며 실제 운용 실적과 구분합니다.")
