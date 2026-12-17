"""Final 3×3 performance, benchmark, stability and historical presentation."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from ..components import number, page_title, percent, percentage_points
from ..research_data import feature_summary, history, table
from . import research_history, research_ui as ui

TABS=("Performance Overview","Strategy Matrix","Benchmark Comparison","Trading & Holding Stability",
      "Historical Portfolio","Stock Attribution","Risk & Research Limitations")
DEFAULT=["AI_TOP20_EW","AI_HYSTERESIS_20_30_EW","AI_TOP20_MVO","AI_TOP20_HRP_CONSTRAINED"]
METRICS=["total_return","cagr","sharpe_ratio","maximum_drawdown","annualized_volatility",
         "total_transaction_costs","average_monthly_two_way_turnover","average_effective_stock_count"]
RESULT_KEYS=["전략","final_nav","total_return","cagr","annualized_volatility","sharpe_ratio","sortino_ratio",
             "maximum_drawdown","calmar_ratio","average_monthly_two_way_turnover","total_transaction_costs",
             "average_effective_stock_count"]
BENCH={"Universe_EW_Net":"Universe EW","KOSPI200_EW_Net":"KOSPI200 EW","KOSDAQ150_EW_Net":"KOSDAQ150 EW",
       "Mixed_EW_50_50_Net":"Mixed EW 50:50","Inference_Eligible_Universe_EW_Net":"Inference-Eligible Universe EW",
       "Mixed_TR_50_50":"Mixed TR 50:50"}
SELECTION_ORDER=list(ui.SELECTION)
ALLOCATION_ORDER=list(ui.ALLOCATION)


def chooser(key, *, cost=True, default=None):
    mapping=ui.labels()
    if cost:
        basis=st.radio("비용 기준",["Net","Gross"],horizontal=True,key=key+"_cost")
    else:
        basis="Net"
    selected=st.multiselect("표시 전략",list(mapping), default=default or DEFAULT,
                            format_func=mapping.__getitem__,key=key+"_strategies")
    if not selected:
        st.info("전략을 한 개 이상 선택해 주세요.")
    return basis,selected,mapping


def market_summary(settings):
    perf=table("performance",cost_basis="Net")
    summary=feature_summary()
    rep=perf.loc[perf.strategy_id.eq("AI_HYSTERESIS_20_30_EW")].iloc[0]
    ew=perf.loc[perf.strategy_id.eq("AI_TOP20_EW")].iloc[0]
    dates=table("ranking",columns=("signal_date",))
    st.subheader("OOS 관측 성과 기준 대표 전략")
    st.caption(f"시장 자료 기준일 {settings['data_cutoff']} · 최신 추론 기준일 {dates.signal_date.max()} · "
               f"OOS 평가 종료 {rep.end_date}")
    st.markdown(f"**Hysteresis 20/30 · EW**　{rep.start_date} ~ {rep.end_date} · "
                f"{summary['valuation_days']}거래일 · 월별 리밸런싱 {summary['rebalance_months']}회 · 기본 {summary['primary_strategies']}개 전략")
    cards=[("누적 순수익률",percent(rep.total_return)),("Sharpe",number(rep.sharpe_ratio,3)),
           ("MDD",percent(rep.maximum_drawdown)),("월평균 양방향 회전율",percent(rep.average_monthly_two_way_turnover))]
    for col,(label,value) in zip(st.columns(4),cards,strict=True): col.metric(label,value)
    st.caption(f"Top20 EW 누적 순수익률 {percent(ew.total_return)} · 대표 전략과의 차이 "
               f"{percentage_points(rep.total_return-ew.total_return)} · 동일 OOS의 관측 결과")
    values=perf.assign(전략=perf.strategy_id.map(ui.labels())).sort_values("total_return",ascending=False)
    ui.signed_bars(values,"전략","total_return","market_final_return",ylabel="9개 전략 누적 순수익률")


def overview():
    cost,ids,labels=chooser("bt_overview")
    if not ids:return
    p=table("performance",cost_basis=cost).assign(전략=lambda x:x.strategy_id.map(labels))
    rows=[]
    for name in ids:
        data=table("nav",strategy_id=name,cost_basis=cost,columns=("date","nav","cumulative_return"))
        data["drawdown"]=data.nav/data.nav.cummax()-1
        rows.append(data.assign(전략=labels[name]))
    nav=pd.concat(rows)
    for field,title,rate in [("nav","누적 NAV (원)",False),("cumulative_return","누적수익률",True),("drawdown","Drawdown",True)]:
        fig=px.line(nav,x="date",y=field,color="전략",labels={"date":"평가일"})
        fig.for_each_trace(lambda trace:trace.update(line_width=3.5 if "Hysteresis 20/30 · EW"==trace.name else 1.8))
        ui.plot(fig,"bt_overview_"+field,title,rate=rate)
    month=table("monthly",cost_basis=cost).loc[lambda x:x.strategy_id.isin(ids)]
    st.subheader("달력 월별 수익률")
    ui.heat(month.pivot(index="strategy_id",columns="period",values="total_return").rename(index=labels),
            "bt_month_heat",center=True,percent_values=True)
    year=table("yearly",cost_basis=cost).loc[lambda x:x.strategy_id.isin(ids)].assign(전략=lambda x:x.strategy_id.map(labels))
    st.subheader("연도별 수익률")
    ui.plot(px.bar(year,x="period",y="total_return",color="전략",barmode="group"),"bt_annual","수익률",rate=True)
    if not year.empty:
        st.caption(f"{year.period.max()}년은 OOS 종료일 {p.end_date.max()}까지입니다.")
    st.subheader("저장 성과표")
    ui.display(p.loc[p.strategy_id.isin(ids),RESULT_KEYS],height=360)


def matrix_values(metric):
    saved=table("matrix",cost_basis="Net",metric=metric)
    if not saved.empty:
        return saved.set_index("selection")[ALLOCATION_ORDER].reindex(SELECTION_ORDER)
    # CAGR is not separately stored in the matrix. Pivot the approved path metric.
    perf=table("performance",cost_basis="Net")
    return perf.pivot(index="selection",columns="allocation",values=metric).reindex(index=SELECTION_ORDER,columns=ALLOCATION_ORDER)


def matrix():
    metric=st.selectbox("3×3 지표",METRICS,format_func=lambda k:ui.FIELDS[k],key="bt_matrix_metric")
    data=matrix_values(metric)
    lower=metric in {"annualized_volatility","total_transaction_costs","average_monthly_two_way_turnover"}
    best=data.min().min() if lower else data.max().max()
    rows=[f"{ui.SELECTION[r]} · {ui.ALLOCATION[c]}" for r in data.index for c in data.columns
          if np.isclose(data.at[r,c],best,atol=1e-12,rtol=0)]
    st.success(("최솟값" if lower else "최댓값")+" · "+", ".join(rows))
    if metric=="maximum_drawdown":
        st.caption("MDD는 0에 가까울수록 낙폭 크기가 작습니다.")
    show=data.rename(index=ui.SELECTION,columns=ui.ALLOCATION)
    if metric=="total_transaction_costs":
        st.caption("단위 · 백만원")
        show=show/1_000_000
    ui.heat(show,"bt_strategy_matrix",percent_values=metric in ui.RATES,annotate=True,height=335)
    effect_metric=st.selectbox("관측 차이 지표",list(table("effects").metric.drop_duplicates()),
                               format_func=lambda k:ui.FIELDS.get(k,k),key="bt_effect_metric")
    e=table("effects",metric=effect_metric)
    e["선정"]=e.selection.map(ui.SELECTION)
    e["배분"]=e.allocation.map(ui.ALLOCATION)
    st.subheader("동일 OOS의 산술 차이")
    st.caption("Top20·EW 대비 선정 효과, 배분 효과, 결합 효과와 상호 차이입니다. 인과 효과나 통계적 상호작용 검정으로 해석할 수 없습니다.")
    cols=["선정","배분","selection_effect","allocation_effect","combined_effect","interaction_difference"]
    if effect_metric not in ui.RATES:
        for col in cols[2:]:
            e[col]=e[col].map(lambda x:f"{x:+,.0f}원" if effect_metric=="total_transaction_costs" else f"{x:+.4f}")
    ui.display(e,cols,height=360)


def benchmark():
    cost,ids,labels=chooser("bt_benchmark",cost=False,default=DEFAULT[:2])
    choices=st.multiselect("비교 벤치마크",list(BENCH),default=["Mixed_TR_50_50","Universe_EW_Net"],
                           format_func=BENCH.__getitem__,key="bt_benchmark_keys")
    st.caption("Mixed TR 50:50은 근사 총수익지수입니다. 주식 포트폴리오와 거래비용 기준이 다릅니다.")
    if not ids or not choices:return
    bm=table("benchmark_metrics").loc[lambda x:x.strategy.isin(choices)].assign(전략=lambda x:x.strategy.map(BENCH))
    p=table("performance",cost_basis="Net").loc[lambda x:x.strategy_id.isin(ids)].assign(전략=lambda x:x.strategy_id.map(labels))
    totals=pd.concat([p,bm],ignore_index=True)
    ui.signed_bars(totals,"전략","total_return","bt_benchmark_bar",ylabel="누적수익률")
    ui.display(totals,["전략","total_return","sharpe_ratio","maximum_drawdown","annualized_volatility"],height=265)
    rel=table("benchmark_comparison").loc[lambda x:x.strategy_id.isin(ids)&x.benchmark.isin(choices)].assign(
        전략=lambda x:x.strategy_id.map(labels),벤치마크=lambda x:x.benchmark.map(BENCH))
    ui.display(rel,["전략","벤치마크","excess_cumulative_return","tracking_error","information_ratio","sharpe_difference",
                   "annualized_return_difference","volatility_difference","mdd_difference"],rates=("tracking_error",),height=420)


def trading():
    cost,ids,labels=chooser("bt_trading",default=DEFAULT[:2])
    if not ids:return
    st.caption("회전율은 슬리피지 반영 전 기준 거래대금을 체결 직전 NAV로 나눈 값입니다. "
               "명시적 미체결 주문 기록이 없는 경로의 목표·보유 차이는 미체결 건수와 구분합니다.")
    turn=table("turnover",cost_basis=cost).loc[lambda x:x.strategy_id.isin(ids)].assign(전략=lambda x:x.strategy_id.map(labels))
    metric=st.radio("회전율 방식",["two_way_turnover","one_way_turnover"],format_func=lambda x:
                    "양방향" if x=="two_way_turnover" else "단방향",horizontal=True,key="bt_turnover_basis")
    ui.plot(px.line(turn,x="execution_date",y=metric,color="전략"),"bt_turnover","월별 회전율",rate=True)
    cost_rows=pd.concat([history("monthly_cost",name,cost,columns=("execution_date","total_transaction_cost")).assign(전략=labels[name])
                         for name in ids])
    ui.plot(px.line(cost_rows,x="execution_date",y="total_transaction_cost",color="전략"),"bt_cost_curve","월별 거래비용 (원)")
    totals=table("costs",cost_basis=cost).loc[lambda x:x.strategy_id.isin(ids)].assign(전략=lambda x:x.strategy_id.map(labels))
    ui.display(totals,["전략","total_transaction_costs","commission","slippage","sell_tax"],money=("slippage",),height=225)
    m=pd.concat([history("month_summary",name,cost,columns=("execution_date","retained_count","new_entry_count","exit_count","actual_stock_count"))
                 .assign(전략=labels[name]) for name in ids])
    measure=st.selectbox("월별 보유 변화",["retained_count","new_entry_count","exit_count","actual_stock_count"],format_func=lambda x:{
        "retained_count":"유지","new_entry_count":"신규 편입","exit_count":"편출","actual_stock_count":"실제 보유"}[x],key="bt_trading_measure")
    ui.plot(px.line(m,x="execution_date",y=measure,color="전략"),"bt_holding_stability","종목 수")
    stable=table("stability",cost_basis=cost).loc[lambda x:x.strategy_id.isin(ids)].assign(전략=lambda x:x.strategy_id.map(labels))
    ui.display(stable,["전략","average_holding_trading_days","average_actual_stock_count","average_retained_stocks",
                       "average_new_entries","hysteresis_retained_rank_21_30","bonus_induced_selection_count"])


def limitations():
    p=table("pareto").assign(전략=lambda x:x.strategy_id.map(ui.labels()),
                             구분=lambda x:x.pareto_efficient.map({True:"Pareto 경계",False:"지배되는 조합"}))
    fig=px.scatter(p,x="annualized_volatility",y="total_return",color="구분",text="code",hover_name="전략",
                   labels={"annualized_volatility":"연환산 변동성","total_return":"누적 순수익률"})
    fig.update_xaxes(tickformat=".0%")
    ui.plot(fig,"bt_risk_scatter","누적 순수익률",rate=True)
    ui.display(p,["전략","구분","total_return","annualized_volatility","sharpe_ratio","maximum_drawdown","average_effective_stock_count"])
    name=ui.strategy_select("bt_limit_strategy",index=2)
    r=table("risk",strategy_id=name,cost_basis="Net")
    day=st.selectbox("목표·실제 비중 비교일",sorted(r.execution_date.unique(),reverse=True),key="bt_limit_day")
    ui.display(r.loc[r.execution_date.eq(day)].drop_duplicates("signal_date"),
               ["execution_date","effective_stock_count","weight_hhi","maximum_stock_weight","maximum_sector_weight",
                "maximum_actual_stock_weight","maximum_actual_sector_weight","expected_portfolio_volatility"],height=125)
    alloc=table("registry",strategy_id=name).allocation.iat[0]
    checked=r.loc[r.execution_date.eq(day)].iloc[0]
    st.caption(("EW에는 목표 상한 미적용" if alloc=="EW" else
                "종목 10%·섹터 30% 목표 제약 "+("충족" if checked.maximum_stock_weight<=.100000001 and checked.maximum_sector_weight<=.300000001 else "초과"))
               +" · 실제 종가 비중은 체결과 가격 변동으로 달라질 수 있습니다.")
    st.subheader("연구 해석의 한계")
    st.markdown(
        "- 동일 OOS 자료를 활용한 사후 결합 비교이며, 결합 이후 별도 독립 평가 기간이 없습니다.\n"
        "- 기업행위는 근사 정산입니다. 실제 세무, 단주대금, 시장 충격 및 실시간 체결 가능성은 검증 범위 밖입니다.\n"
        "- 수정주가 기반 연구용 체결이며, 거래정지 및 미체결 기록에는 가용 범위의 한계가 있습니다.\n"
        "- HMM과 Transformer의 독립적 기여도는 별도로 검증되지 않았습니다. 전체 파이프라인의 엄격한 PIT 적합성은 인증되지 않았습니다.\n"
        "- Mixed TR은 근사 총수익지수입니다. 12월 14일 위험 추정에 필요한 수정주가 이력은 검증되지 않았습니다.\n"
        "- 과거 관측 성과는 미래 투자 성과를 보장하지 않습니다."
    )


def render(settings):
    page_title("Backtest Performance","9개 기본 전략의 OOS 모의 성과와 실제 모의 보유 내역",settings["data_cutoff"])
    mode=ui.section(TABS,"research_backtest_section")
    actions=(overview,matrix,benchmark,trading,research_history.render,research_history.attribution,limitations)
    actions[TABS.index(mode)]()
    with st.expander("연구 자료 출처 및 버전"):
        st.caption("승인 통합 전략 v3 · 역사 포트폴리오 참고 v2 · 승인 월별 재조정 벤치마크 자료")
