"""Present the frozen, eight-session holdout as saved."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import forward_data as data
from ..components import kpi, number, page_title, percent, percentage_points
from ..theme import COLORS, STRATEGY_COLORS, style_chart

SECTIONS = ("Performance Overview", "Stock Selection Review", "Portfolio Attribution", "Evaluation Methodology")
PALETTE = {
    data.STRATEGIES[0]: STRATEGY_COLORS["AI_Equal_Weight_Net"],
    data.STRATEGIES[1]: STRATEGY_COLORS["AI_MVO_Net"],
    data.BENCHMARKS[0]: COLORS["muted"],
    data.BENCHMARKS[1]: STRATEGY_COLORS["KOSPI200"],
    data.BENCHMARKS[2]: STRATEGY_COLORS["KOSDAQ150"],
}
STOCK_LABELS = {
    "ai_rank": "AI Rank", "ticker": "종목코드", "name": "종목명", "sector": "섹터",
    "predicted_return_20d": "20거래일 예측수익률", "entry_open": "진입 시가",
    "evaluation_close": "종료 종가", "realized_return_partial_horizon": "8거래일 실현수익률",
    "direction": "등락",
}
STOCK_FORMATS = {"predicted_return_20d": ".4%", "realized_return_partial_horizon": ".4%",
                 "entry_open": ",.0f", "evaluation_close": ",.0f"}


def chart(figure, key, *, axis=None, horizontal=False):
    figure.update_layout(barmode="group")
    if axis:
        figure.update_xaxes(tickformat=axis) if horizontal else figure.update_yaxes(tickformat=axis)
    st.plotly_chart(style_chart(figure), key=key, width="stretch", config={"displaylogo": False})


def display_table(frame, labels, formats=None, *, key):
    formats = formats or {}
    columns = {name: st.column_config.NumberColumn(label, format=formats[name])
               if name in formats else label for name, label in labels.items()}
    st.dataframe(frame[list(labels)], column_config=columns, hide_index=True, width="stretch", key=key)


def nav_chart(daily, series, frozen, field):
    figure = go.Figure()
    for name, color, dash in series:
        path = data.path_with_open(daily, name, frozen)
        figure.add_scatter(x=path["time"], y=path[field], name=name, mode="lines+markers",
                           line={"color": color, "dash": dash},
                           marker={"symbol": ["diamond-open", *["circle"] * (len(path) - 1)],
                                   "size": [10, *[5] * (len(path) - 1)]},
                           customdata=path["observation"],
                           hovertemplate="%{x|%m-%d %H:%M} · %{customdata}<br>\u200b%{y:"
                           + (",.2f" if field == "nav" else ".4%") + "}")
    return figure


def bars(frame, label, field):
    colors = np.where(frame[field].gt(0), COLORS["positive"],
                      np.where(frame[field].lt(0), COLORS["negative"], COLORS["muted"]))
    return go.Figure(go.Bar(x=frame[field], y=frame[label], orientation="h", marker_color=colors))


def overview(strategy, frozen):
    benchmark = st.selectbox("비교 벤치마크", data.BENCHMARKS, key="forward_benchmark")
    metrics = data.strategy_metrics()
    row = metrics.loc[strategy]
    items = [
        ("Final NAV", f'{number(row["final_nav"], 2)}원', "종료일 종가 평가"),
        ("Cumulative Return", percent(row["cumulative_return"], 4), "진입 비용 반영"),
        ("Total Net P&L", f'{number(row["total_pnl"], 2)}원', "초기 자산 대비"),
        ("Benchmark Excess Return", percentage_points(row[f"excess_{benchmark}"], 4), benchmark),
        ("Maximum Drawdown", percent(row["maximum_drawdown"], 4), "평가 기간"),
        ("Daily Return Volatility", percent(row["daily_volatility"], 4), "8개 일별 수익률"),
    ]
    for column, item in zip(st.columns(len(items)), items):
        with column:
            kpi(*item)
    daily = data.daily_nav()
    series = [(name, PALETTE[name], "solid" if name == strategy else "dot") for name in (*data.STRATEGIES, benchmark)]
    st.caption("빈 마름모는 12월 1일 진입 비용 차감 전 시가 기준점입니다. 원형 점은 종가 관측치이며 Net 경로는 실제 저장 진입 비용을 반영합니다.")
    left, right = st.columns(2)
    with left:
        st.subheader("일별 NAV")
        chart(nav_chart(daily, series, frozen, "nav"), "forward_nav", axis=",.0f")
    with right:
        st.subheader("누적수익률")
        chart(nav_chart(daily, series, frozen, "cumulative_return"), "forward_cumulative", axis=".1%")
    left, right = st.columns(2)
    with left:
        st.subheader("일별 수익률")
        subset = daily[daily["strategy"].eq(strategy)]
        chart(go.Figure(go.Bar(x=subset["date"], y=subset["daily_return"], marker_color=PALETTE[strategy])),
              "forward_daily", axis=".1%")
    with right:
        st.subheader("Drawdown")
        chart(nav_chart(daily, series, frozen, "drawdown"), "forward_drawdown", axis=".1%")
    left, right = st.columns(2)
    with left:
        st.subheader("최종 자산 비교")
        values = pd.concat([metrics["final_nav"], data.benchmark_metrics()["final_nav"]])
        chart(go.Figure(go.Bar(x=values.index, y=values, marker_color=[PALETTE[n] for n in values.index])),
              "forward_final", axis=",.0f")
    with right:
        st.subheader("Gross / Net 수익률")
        fig = go.Figure()
        for name, field, color in (("Gross", "gross_return", COLORS["muted"]),
                                   ("Net", "cumulative_return", COLORS["accent"])):
            fig.add_bar(x=metrics.index, y=metrics[field], name=name, marker_color=color)
        chart(fig, "forward_gross_net", axis=".1%")
        st.caption("Gross 경로에는 진입 비용이 없으며 가격 벤치마크는 비용 없는 지수 비교입니다.")


def stock_review(frozen):
    frame = data.stocks(data.STRATEGIES[0])
    realized = "realized_return_partial_horizon"
    prediction = "predicted_return_20d"
    frame["direction"] = np.select([frame[realized].gt(0), frame[realized].lt(0)], ["상승", "하락"], default="보합")
    diagnostics = data.document("forward_selection_diagnostics")
    values = frame["direction"].value_counts().reindex(["상승", "하락", "보합"], fill_value=0)
    top = [frame.iloc[:n][realized].mean() for n in (5, 10, 20)]
    st.caption("20거래일 예측과 8거래일 부분 실현수익률을 원래 단위로 비교합니다. 상승 비율과 IC는 동결 Top20 내부 지표입니다.")
    items = [("상승 비율", percent(values.iloc[0] / len(frame), 0), f"{values.iloc[0]}/{len(frame)}종목"),
             ("Top20 평균 / 중앙값", f"{percent(top[-1], 4)} / {percent(frame[realized].median(), 4)}", "부분 실현수익률"),
             ("Pearson IC", number(diagnostics["pearson_ic"], 4), "Top20 내부"),
             ("Spearman Rank IC", number(diagnostics["spearman_ic"], 4), "Top20 내부")]
    for column, item in zip(st.columns(len(items)), items):
        with column:
            kpi(*item)
    left, right = st.columns(2)
    with left:
        st.subheader("상승 · 하락 · 보합")
        chart(go.Figure(go.Pie(labels=values.index, values=values, hole=.55, sort=False,
                               marker_colors=[COLORS["positive"], COLORS["negative"], COLORS["muted"]])),
              "forward_direction")
    with right:
        st.subheader("순위 구간별 평균 실현수익률")
        chart(go.Figure(go.Bar(x=["Top5", "Top10", "Top20"], y=top, marker_color=COLORS["accent"])),
              "forward_rank_buckets", axis=".1%")
    left, right = st.columns(2)
    with left:
        st.subheader("종목별 실현수익률")
        chart(bars(frame.sort_values(realized), "name", realized).update_layout(height=560),
              "forward_stock_returns", axis=".1%", horizontal=True)
    with right:
        st.subheader("예측과 부분 실현수익률")
        fig = go.Figure(go.Scatter(x=frame[prediction], y=frame[realized], text=frame["name"],
                                   mode="markers", marker={"color": COLORS["accent"], "size": 10}))
        fig.update_xaxes(title="20거래일 예측수익률", tickformat=".1%")
        fig.update_yaxes(title="8거래일 실현수익률")
        chart(fig, "forward_ic", axis=".1%")
    display_table(frame, STOCK_LABELS, STOCK_FORMATS, key="forward_stocks")
    st.download_button("Top20 상세 CSV 다운로드", data.csv_bytes(frame), "forward_top20.csv", "text/csv",
                       key="forward_stock_csv")
    names = frame.set_index("ticker")["name"]
    ticker = st.selectbox("종목별 가격 상세", names.index.tolist(), format_func=lambda code: f"{names[code]} · {code}",
                          key="forward_ticker")
    prices = data.stock_prices(ticker, frozen)
    fig = go.Figure(go.Candlestick(x=prices["date"], open=prices["open"], high=prices["high"],
                                   low=prices["low"], close=prices["close"]))
    fig.update_xaxes(rangeslider_visible=False, type="category")
    chart(fig, "forward_stock_price", axis=",.0f")


def portfolio(strategy):
    metrics = data.strategy_metrics().loc[strategy]
    frame = data.attribution(strategy, metrics)
    sectors = data.sector_contributions(frame)
    change = metrics["final_nav"] - metrics["initial_nav"]
    rows = [("종목 순손익 합계", frame["net_pnl"].sum()), ("최종 NAV 변화", change),
            ("손익 대사 차이", frame["net_pnl"].sum() - change),
            ("종료 평가금액 합계", frame["final_market_value"].sum()), ("잔여 현금", metrics["remaining_cash"]),
            ("최종 NAV", metrics["final_nav"]),
            ("자산 대사 차이", frame["final_market_value"].sum() + metrics["remaining_cash"] - metrics["final_nav"]),
            ("진입 거래비용", frame["total_cost"].sum())]
    st.caption("목표 비중은 저장 배분값입니다. 시가 체결 후 비중은 거래비용 차감 뒤의 시가 평가자산 기준입니다. 12월 10일 종가 평가에서 강제 매도와 매도세금은 발생하지 않았습니다.")
    left, right = st.columns(2)
    with left:
        st.subheader("종목별 순손익 기여")
        chart(bars(frame.sort_values("net_pnl"), "name", "net_pnl").update_layout(height=560),
              "forward_stock_pnl", axis=",.0f", horizontal=True)
    with right:
        st.subheader("섹터별 순손익 기여")
        chart(bars(sectors, "sector", "net_pnl"), "forward_sector_pnl", axis=",.0f", horizontal=True)
        display_table(sectors, {"sector": "섹터", "net_pnl": "순손익 (원)",
                               "portfolio_return_contribution": "수익률 기여"},
                      {"net_pnl": ",.2f", "portfolio_return_contribution": ".4%"}, key="forward_sectors")
    active = frame[frame["active"]]
    left, right = st.columns(2)
    for column, title, picks in ((left, "상위 손익 기여", active.nlargest(3, "net_pnl")),
                                 (right, "하위 손익 기여", active.nsmallest(3, "net_pnl"))):
        with column:
            st.subheader(title)
            display_table(picks, {"name": "종목명", "ticker": "종목코드", "net_pnl": "순손익 (원)"},
                          {"net_pnl": ",.2f"}, key=f"forward_{title}")
    st.subheader("동결 Top20 배분 및 손익")
    st.caption("미편입 후보도 부분 실현수익률을 표시합니다. 미편입 후보의 실제 투자금과 손익 기여는 0원입니다.")
    labels = {**STOCK_LABELS, "active": "편입", "target_weight": "목표 비중",
              "post_entry_weight": "시가 체결 후 비중", "closing_weight": "종료 비중",
              "adjusted_units": "모의 보유 수량", "execution_notional": "체결 금액 (원)",
              "entry_cash_outflow": "비용 포함 현금 유출 (원)", "total_cost": "진입 비용 (원)",
              "final_market_value": "종료 평가금액 (원)", "gross_pnl_same_units": "동일 수량 비용 전 손익 (원)",
              "net_pnl": "순손익 (원)", "portfolio_return_contribution": "수익률 기여"}
    labels.pop("direction")
    formats = {**STOCK_FORMATS, **{name: ".4%" for name in ("target_weight", "post_entry_weight",
                "closing_weight", "portfolio_return_contribution")},
               **{name: ",.2f" for name in ("execution_notional", "entry_cash_outflow", "total_cost",
                                          "final_market_value", "gross_pnl_same_units", "net_pnl")},
               "adjusted_units": ",.6f"}
    display_table(frame, labels, formats, key="forward_attribution")
    st.subheader("현금 및 NAV 대사")
    display_table(pd.DataFrame(rows, columns=["item", "krw"]), {"item": "항목", "krw": "금액 (원)"},
                  {"krw": ",.2f"}, key="forward_reconciliation")
    with st.expander("저장 모의 체결 및 미체결 내역"):
        trade_labels = dict(zip(data.TRADE, ("거래일", "종목코드", "방향", "기록 유형", "보유 수량",
                           "기준 시가", "체결 가격", "체결 금액", "수수료", "슬리피지", "세금", "총비용",
                           "거래 후 현금", "요청 금액", "사유")))
        trade_formats = {name: ",.2f" for name in data.TRADE[5:-1]}
        display_table(data.trades(strategy), trade_labels, {**trade_formats, "adjusted_units": ",.6f"},
                      key="forward_trades")


def methodology(frozen):
    quality = data.table("market_data_quality", ("ticker", "signal_close_matches"), equals=())
    commission = frozen["costs"]["commission_rate"]
    slippage = frozen["costs"]["slippage_rate"]
    snapshot = pd.Timestamp(frozen["snapshot_saved_at"]).strftime("%Y-%m-%d %H:%M:%S KST")
    freeze = pd.Timestamp(frozen["frozen_at_kst"]).strftime("%Y-%m-%d %H:%M:%S KST")
    st.subheader("동결 및 진입 조건")
    st.markdown(f"- **정보 기준일 {frozen['signal_date']}** 기준 T01 Top20 및 저장 비중을 사용했습니다.\n"
                f"- **T01 스냅샷 저장** {snapshot} · **신규 시세 조회 전 동결 기록 생성** {freeze}\n"
                "- **8거래일 평가** 2026-12-01 시가 진입, 2026-12-10 종가 평가. 기간 중 재학습, 종목 변경, 리밸런싱 없이 소수점 단위로 모의 보유했습니다.\n"
                f"- **비용** 수수료 {percent(commission, 3)}, 매수 슬리피지 {percent(slippage, 2)}. 종료일 종가 평가에는 강제 매도와 매도세금이 없습니다.")
    st.subheader("시세와 벤치마크")
    st.markdown(f"- Daum Finance 종목 OHLC와 Yahoo Finance 교차 검증 180/180, 저장 기준일 종가 일치 "
                f"{quality['signal_close_matches'].sum()}/{len(quality)}. 지수는 저장된 KOSPI200 FinanceDataReader KRX 캐시 및 KOSDAQ150 TradingView KRX 가격 계열을 사용합니다.\n"
                "- Mixed Price 50:50은 두 가격지수의 동일 초기 배분 비교입니다. 기존 OOS의 근사 TR 벤치마크와 배당 처리 기준이 다릅니다.")
    with st.expander("평가 범위와 해석상의 한계", expanded=True):
        st.markdown("- 사후 구성한 신규 기간 홀드아웃 모의투자입니다. 이 구간의 결과로 엄격한 사전 확정 Forward Test, 실시간 운용 실적 또는 모델 우월성을 입증할 수 없습니다.\n"
                    "- 기업행위 및 공식 현금배당 전수 대조와 실제 시가 유동성 확인은 완료되지 않았습니다.\n"
                    "- 8거래일 표본의 통계적 유의성 및 전체 파이프라인의 엄격한 PIT 적합성은 검증되지 않았습니다.\n"
                    "- 동일가중을 기본 전략으로 선택한 과정에는 기존 결과를 본 이후의 판단이 포함됩니다. 역사적 Alpha Score 범위 불일치는 보존되어 있습니다.")


def render(settings):
    frozen = data.document("frozen_investment_manifest")
    page_title("Forward Performance", "사후 구성한 신규 기간 홀드아웃 모의투자", frozen["signal_date"])
    st.caption(f"{frozen['entry']} 시가 ~ {frozen['evaluation_end']} 종가 · 8거래일 · 초기 NAV {number(frozen['initial_capital_krw'])}원")
    st.info("11월 30일 정보로 동결한 Top20을 8거래일간 평가했습니다. 스냅샷과 동결 기록은 평가 시작일 이후에 저장되었으며, 실제 운용 실적이나 통계적 우월성을 입증하는 평가로 해석할 수 없습니다.")
    section = st.radio("분석 구획", SECTIONS, horizontal=True, key="forward_section")
    if section in (SECTIONS[0], SECTIONS[2]):
        strategy = st.radio("전략", data.STRATEGIES, horizontal=True, key="forward_strategy")
        if section == SECTIONS[0]:
            overview(strategy, frozen)
        else:
            portfolio(strategy)
    elif section == SECTIONS[1]:
        stock_review(frozen)
    else:
        methodology(frozen)
