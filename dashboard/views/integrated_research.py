"""Final stock-selection and portfolio-allocation research sections."""
import pandas as pd
import plotly.express as px
import streamlit as st

from ..components import kpi, number, page_title, percent
from ..research_data import artifact, approved_path, filter_stocks, history, table
from . import research_ui as ui

AI_TABS = ("Latest AI Ranking", "Selection Policy Comparison", "Model Update Comparison", "Selection Stability")
PORTFOLIO_TABS = ("Portfolio Allocation", "Risk Diversification", "Optimization Comparison", "HRP Structure")
LIMITS = {
    "NOT_AVAILABLE": "12월 14일까지 일관된 수정주가 이력이 검증되지 않아 위험 기반 목표 비중을 산출하지 않았습니다.",
    "PASS": "저장된 가상 목표",
}
DECISIONS = {"RETAIN": "유지", "ENTRY": "신규 편입", "FALLBACK": "충원 편입",
             "EXIT": "편출", "NOT_SELECTED": "미선정", "PENDING_CLAIM": "정산 대기"}


def latest_ranking(date, model):
    return table("ranking", signal_date=date, model_id=model,
                 columns=("rank", "name", "ticker", "market", "sector", "predicted_return_20d_raw")).sort_values("rank")


def ranking():
    date, model = ui.choice("research_ranking")
    frame = latest_ranking(date, model)
    if date == "2026-12-14":
        saved = table("coverage", signal_date=date, model_id=model)
        if not saved.empty:
            info = saved.iloc[0]
            st.info(f"전체 유니버스 {info.latest_universe_size}개 중 유효 순위는 {info.inference_universe_size}개입니다. "
                    f"신규 편입 {info.excluded_new_members}개는 입력 이력 부족으로 제외되었습니다.")
    else:
        st.caption(f"저장된 유효 순위 {len(frame)}개")
    st.caption("Transformer의 20거래일 예측수익률입니다. 실현수익률, 보장수익률 및 MVO 보정 기대수익률과 구분됩니다.")
    c1,c2 = st.columns(2)
    with c1:
        n = st.selectbox("순위 범위", ["전체", 10, 20, 30, 50], format_func=lambda x: f"Top {x}" if isinstance(x,int) else x,
                         key="research_ranking_count")
    with c2:
        query = st.text_input("종목명 또는 종목코드", key="research_ranking_query")
    c1,c2 = st.columns(2)
    with c1:
        market = st.multiselect("시장", sorted(frame.market.dropna().unique()), key="research_ranking_market")
    with c2:
        sector = st.multiselect("섹터", sorted(frame.sector.dropna().unique()), key="research_ranking_sector")
    found = filter_stocks(frame if n=="전체" else frame.loc[frame["rank"].le(n)],query,market,sector,name="name")
    ui.display(found, height=470)


def latest_context(key):
    date, model = ui.choice(key)
    a,b = st.columns(2)
    with a:
        policy = st.selectbox("선정 정책", list(ui.SELECTION), format_func=ui.SELECTION.__getitem__, key=key+"_policy")
    with b:
        allocation = st.selectbox("비중 결정", list(ui.ALLOCATION), format_func=ui.ALLOCATION.__getitem__, key=key+"_alloc")
    registry = table("registry")
    strategy = registry.loc[registry.selection.eq(policy)&registry.allocation.eq(allocation), "strategy_id"].iat[0]
    frame = table("latest", signal_date=date, model_id=model, strategy_id=strategy)
    return date, model, strategy, frame


def status(frame, date):
    if frame.empty:
        st.info("선택한 조합의 가상 포트폴리오 자료가 없습니다.")
        return False
    rows = frame.loc[frame.target_selected.eq(True)]
    available = not rows.empty and rows.status.eq("PASS").all() and rows.target_weight.notna().all()
    st.caption("가상 목표 포트폴리오 · 실제 체결 " + str(int(frame.executed.sum())) + "건")
    if date == "2026-12-14":
        st.caption("11월 30일 종료 시점의 각 전략 보유를 가상으로 이어받았습니다.")
    if not available:
        reason = frame.weight_unavailable_reason.dropna()
        no_dec_risk = date == "2026-12-14" and frame.status.eq("NOT_AVAILABLE").any()
        st.warning("비중 미산출 (NOT_AVAILABLE) · " + (LIMITS["NOT_AVAILABLE"] if no_dec_risk else
                   (str(reason.iloc[0]) if not reason.empty else "승인된 위험 비중 자료가 없습니다.")))
    return available


def policy_comparison(allocation_view=False):
    date, model, strategy, frame = latest_context("research_allocation" if allocation_view else "research_policy")
    available = status(frame,date)
    if frame.empty:
        return
    rows = frame.loc[frame.target_selected.eq(True)].sort_values("allocation_candidate_order").copy()
    rows["기존 보유"] = rows.actual_signal_units.gt(0).map({True:"예",False:"아니요"})
    rows["선정 결과"] = rows.decision.map(DECISIONS).fillna(rows.decision)
    rows["유지 및 선정 기준"] = rows.reason.map({
        "settled holding within exit threshold":"실제 보유 · 원본 순위 30위 이내",
        "within adjusted selection cutoff":"보정 순위 기준 선정",
        "entered selection because of holding bonus":"보유 보너스로 보정 순위 내 진입",
        "available slot within entry threshold":"원본 진입 순위 내 신규 선정",
    }).fillna(rows["선정 결과"])
    rows["비중 상태"] = rows.status.map({"PASS":"산출", "NOT_AVAILABLE":"미산출"})
    st.caption("각 전략의 독립적인 보유 장부를 사용합니다. Loyalty 보너스는 선정 점수에 적용되며 배분 비중에 직접 반영되지 않습니다.")
    if allocation_view and available:
        sector = rows.groupby("sector",dropna=False).target_weight.sum().rename("비중").reset_index()
        totals = [("선정 후보",len(rows)),("양수 목표 비중",int(rows.target_weight.gt(1e-10).sum())),
                  ("최대 종목 비중",percent(rows.target_weight.max())),("최대 섹터 비중",percent(sector["비중"].max())),
                  ("목표 현금 비중",percent(max(0.,1-rows.target_weight.sum())))]
        for col,(key,value) in zip(st.columns(5),totals,strict=True):
            col.metric(key,value)
        a,b = st.columns(2)
        with a:
            ui.signed_bars(rows,"ticker","target_weight","latest_weight_bars",ylabel="종목별 목표 비중")
        with b:
            ui.signed_bars(sector,"sector","비중","latest_sector_bars",ylabel="섹터별 목표 비중")
    ui.display(rows,["ai_rank","name","ticker","sector","predicted_return_20d","loyalty_score","기존 보유",
                     "선정 결과","유지 및 선정 기준","target_weight","비중 상태"],height=480)


def model_comparison():
    st.info("11월 30일 Q4는 소급 추론입니다. 모델 업데이트 비교는 미래 성과 개선 여부를 검증한 결과와 구분됩니다.")
    a,b = st.columns(2)
    for slot,key,title in [(a,"overlap","Top20 공통 종목 수"),(b,"correlation","Spearman 순위 상관")]:
        with slot:
            st.subheader(title)
            m = table(key).set_index("Unnamed: 0").rename(index=ui.SNAPSHOTS,columns=ui.SNAPSHOTS)
            ui.heat(m,"model_"+key,annotate=True,height=330)
    data = table("ranking",columns=("snapshot","predicted_return_20d_raw"))
    data["사례"] = data.snapshot.map(ui.SNAPSHOTS)
    ui.plot(px.histogram(data,x="predicted_return_20d_raw",color="사례",barmode="overlay",opacity=.55,
                         labels={"predicted_return_20d_raw":"Transformer 원본 예측수익률"}),
            "pred_distribution","종목 수")
    stats = table("distribution")
    stats["양수 예측 종목 수"] = (stats.n*stats.positive_fraction).round().astype(int)
    stats["사례"] = stats.snapshot.map(ui.SNAPSHOTS)
    ui.display(stats,["사례","n","양수 예측 종목 수","positive_fraction","mean","top20_mean"],rates=("mean","top20_mean"),height=178)
    pair = table("common")
    lookup = {r.pair:f"{ui.SNAPSHOTS[r.left]} ↔ {ui.SNAPSHOTS[r.right]}" for r in pair.itertuples()}
    value = st.selectbox("비교할 모델·기준일 조합",list(lookup),format_func=lookup.__getitem__,key="research_model_pair")
    row = pair.loc[pair.pair.eq(value)].iloc[0]
    st.metric("공통 유효 종목 수", int(row.common_count))
    for field,title in (("top20_added","Top20 신규 편입"),("top20_excluded","Top20 제외"),
                        ("universe_added","유효 순위 신규"),("universe_excluded","유효 순위 제외")):
        with st.expander(title):
            st.write(str(row[field]) if pd.notna(row[field]) else "해당 종목 없음")


def stability():
    mapping = ui.labels()
    ids = ("AI_TOP20_EW","AI_HYSTERESIS_20_30_EW","AI_LOYALTY_003_EW")
    sections = []
    for key in ids:
        data = history("month_summary",key,"Net",columns=("execution_date","retained_count","new_entry_count"))
        sections.append(data.assign(전략=mapping[key]))
    values = pd.concat(sections)
    for col,label in [("retained_count","월별 유지 종목 수"),("new_entry_count","월별 신규 편입 종목 수")]:
        ui.plot(px.line(values,x="execution_date",y=col,color="전략",labels={"execution_date":"체결일"}),
                "policy_stability_"+col,label)
    turn = table("turnover",cost_basis="Net").loc[lambda data:data.strategy_id.isin(ids)]
    ui.plot(px.line(turn.assign(전략=turn.strategy_id.map(mapping)),x="execution_date",y="two_way_turnover",color="전략"),
            "policy_stability_turnover","양방향 회전율",rate=True)
    roll = table("stability",cost_basis="Net").loc[lambda x:x.strategy_id.isin(ids)].assign(전략=lambda x:x.strategy_id.map(mapping))
    ui.display(roll,["전략","average_retained_stocks","average_new_entries","average_holding_trading_days","bonus_induced_selection_count"])
    st.subheader("민감도 비교")
    st.caption("기본 정책은 Hysteresis 20/30 및 Loyalty 0.03입니다. 민감도 결과는 별도의 참고 비교입니다.")
    for key,col in [("hysteresis","exit_rank"),("loyalty","bonus")]:
        data = table(key).loc[lambda x:x.strategy_id.str.endswith("_Net")]
        ui.display(data,["strategy_id",col,"total_return","sharpe_ratio","maximum_drawdown","mean_two_way_turnover",
                         "total_transaction_costs"],rates=("mean_two_way_turnover",),height=215)


def render_stock(settings):
    page_title("AI Stock Selection","저장 Transformer 순위와 선정 정책 비교",settings["data_cutoff"])
    chosen = ui.section(AI_TABS,"research_ai_section")
    if chosen=="Latest AI Ranking": ranking()
    elif chosen=="Selection Policy Comparison": policy_comparison()
    elif chosen=="Model Update Comparison": model_comparison()
    else: stability()
    with st.expander("자료 출처와 기준일"):
        st.caption("승인된 T01/Q4 네 가지 추론 스냅샷과 통합 전략의 가상 포트폴리오 자료를 사용합니다.")


def risk_diversification():
    name = ui.strategy_select("optimization_risk_strategy", index=2)
    rows = table("risk",strategy_id=name,cost_basis="Net")
    if rows.empty:
        st.info("저장 위험 자료가 없습니다."); return
    days=sorted(rows.execution_date.unique(),reverse=True)
    day=st.selectbox("체결일",days,key="optimization_risk_day")
    sub=rows.loc[rows.execution_date.eq(day)].copy()
    v=sub.iloc[0]
    p=table("performance",strategy_id=name,cost_basis="Net").iloc[0]
    for col,(label,value) in zip(st.columns(4),[("OOS 실현 변동성",percent(p.annualized_volatility)),
            ("신호일 예상 연환산 변동성",percent(v.expected_portfolio_volatility)),
            ("유효 종목 수",number(v.effective_stock_count,2)),("종목 HHI",number(v.weight_hhi,4))],strict=True):
        col.metric(label,value)
    constrained=p.allocation in {"MVO","HRP"}
    ok=v.maximum_stock_weight<=.100000001 and v.maximum_sector_weight<=.300000001
    st.caption(f"목표 종목 최대 {percent(v.maximum_stock_weight)} · 섹터 최대 {percent(v.maximum_sector_weight)} · "
               + ("목표 제약 충족" if constrained and ok else "목표 제약 초과" if constrained else "EW 상한 미적용")
               + f" · 체결일 종가 최대 종목 {percent(v.maximum_actual_stock_weight)}")
    ui.signed_bars(sub.sort_values("component_risk_ratio",ascending=False),"ticker","component_risk_ratio",
                   "signed_risk",ylabel="포트폴리오 위험 기여 비율")
    ui.display(sub,["ticker","sector","target_weight","component_risk_contribution","component_risk_ratio"])


def optimization_comparison():
    data=table("hrp_metrics").loc[lambda x:x.strategy_id.isin(
        ["AI_TOP20_EW_Net","AI_TOP20_MVO_Net","AI_TOP20_HRP_STANDARD_Net","AI_TOP20_HRP_CONSTRAINED_Net"])]
    mapping=ui.labels(True)
    data=data.assign(전략=data.strategy_id.str.removesuffix("_Net").map(mapping))
    risk=table("hrp_risk").groupby("strategy_id").effective_stock_count.mean()
    data["유효 종목 수"]=data.strategy_id.map(risk)
    st.caption("동일한 Top20 후보에서 비중 결정만 비교합니다. 표준 HRP는 참고 전략이며 기본 매트릭스의 HRP는 제약 적용 HRP입니다.")
    ui.display(data,["전략","total_return","cagr","annualized_volatility","sharpe_ratio","maximum_drawdown","유효 종목 수"],height=240)
    weights=table("hrp_weights")
    day=st.selectbox("목표 비중 체결일",sorted(weights.execution_date.unique(),reverse=True),key="optimization_same_day")
    p=weights.loc[weights.execution_date.eq(day)].pivot(index=["ticker","name"],columns="strategy_id",values="target_weight").reset_index()
    p=p.rename(columns=mapping)
    ui.display(p,rates=tuple(mapping.values()),height=400)


def hrp_structure():
    st.caption("11월 30일 Q4 소급 추론 Top20의 저장 군집입니다. 다른 전략·날짜의 군집으로 해석할 수 없습니다.")
    chart=st.selectbox("군집 시각화",["Dendrogram","원본 상관행렬","재배열 상관행렬"],key="optimization_hrp_chart")
    file={"Dendrogram":"08_latest_hrp_dendrogram.png","원본 상관행렬":"09_latest_original_correlation.png",
          "재배열 상관행렬":"10_latest_reordered_correlation.png"}[chart]
    st.image(str(approved_path("hrp","figures/"+file)),width="stretch")
    data=table("clusters").loc[lambda x:x.row_type.eq("LEAF")]
    day=st.selectbox("OOS 제약 감사 신호일",sorted(data.signal_date.unique(),reverse=True),key="optimization_hrp_audit_day")
    ui.display(data.loc[data.signal_date.eq(day)].sort_values("leaf_position"),["ticker","original_position","leaf_position"],height=215)
    proj=table("projection",signal_date=day)
    ui.display(proj,["projection_required","projection_status","projection_l1_distance","projection_l2_distance",
                    "constrained_hrp_max_stock_weight","constrained_hrp_max_sector_weight"],
               rates=("constrained_hrp_max_stock_weight","constrained_hrp_max_sector_weight"),height=120)
    hrp=table("hrp_weights",signal_date=day)
    orders=hrp.loc[hrp.strategy_id.isin(["AI_TOP20_HRP_STANDARD","AI_TOP20_HRP_CONSTRAINED"])]
    weights=orders.pivot(index=["ticker","name"],columns="strategy_id",values="target_weight").reset_index().rename(columns=ui.labels(True))
    ui.display(weights,rates=tuple(ui.labels(True).values()),height=360)
    st.caption("제약 적용 HRP 목표의 종목 상한은 10%, 섹터 상한은 30%입니다.")


def render_portfolio(settings):
    page_title("Portfolio Optimization","동일가중, 평균–분산 최적화와 계층적 위험 배분",settings["data_cutoff"])
    chosen=ui.section(PORTFOLIO_TABS,"research_portfolio_section")
    if chosen=="Portfolio Allocation": policy_comparison(True)
    elif chosen=="Risk Diversification": risk_diversification()
    elif chosen=="Optimization Comparison": optimization_comparison()
    else: hrp_structure()
