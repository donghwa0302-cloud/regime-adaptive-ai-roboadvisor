"""Historical holdings, trade downloads and signed attribution."""
import pandas as pd
import plotly.express as px
import streamlit as st

from ..components import number, percent, percentage_points
from ..research_data import filter_stocks, history
from . import research_ui as ui

SNAPSHOT_NAMES = {"C_POST_OPEN":"체결 직후 실제 모의 보유", "D_EXECUTION_CLOSE":"체결일 종가 실제 모의 보유",
                  "A_SIGNAL_CLOSE":"신호일 종가 모의 보유", "B_PRE_OPEN":"시가 체결 직전 모의 보유",
                  "E_NEXT_PRE_OPEN":"다음 시가 체결 직전 모의 보유"}
TRANSITION = {"NEW_TARGET_ENTRY":"신규 목표 편입","RETAINED_TARGET":"목표 유지","TARGET_EXIT":"목표 편출",
              "ACTUAL_NEW_ENTRY":"신규 실제 보유","ACTUAL_RETAINED":"실제 보유 유지","ACTUAL_EXIT":"실제 보유 편출",
              "UNFILLED_EXIT":"편출 목표 미체결 보유","UNFILLED_ENTRY":"미편입","ZERO_TARGET_WEIGHT":"목표 비중 0",
              "CORPORATE_ACTION_TRANSFER":"기업행위 이전"}
HOLD = {"HELD":"보유 종목","CASH":"현금","PENDING_ENTITLEMENT":"정산 대기 권리"}
COMPONENT = {"STOCK":"주식", "TRANSACTION_COST":"거래비용", "CASH":"현금", "CORPORATE_ACTION":"기업행위",
             "OTHER_IDENTIFIED":"기타 대사 항목","UNEXPLAINED_RESIDUAL":"미설명 잔차"}


def detail_frame(strategy,cost,day):
    target=history("target",strategy,cost,execution_date=day)
    snaps=history("snapshots",strategy,cost,execution_date=day)
    transition=history("transitions",strategy,cost,execution_date=day)
    period=history("period",strategy,cost,execution_date=day,
                   columns=("ticker","adjusted_price_return","realized_unrealized_status"))
    attr=history("month_attribution",strategy,cost,calendar_month=day[:7],
                 columns=("ticker","component","period_contribution"))
    close=snaps.loc[snaps.snapshot_type.eq("D_EXECUTION_CLOSE"),
                     ["ticker","actual_weight","holding_status","stock_name","sector","market"]]
    # Include retained off-target holdings and exits while preserving stored target-field nulls.
    joined=target.merge(close,on="ticker",how="outer",suffixes=("","_close"),validate="one_to_one")
    for col in ("stock_name","sector","market"):
        joined[col]=joined[col].combine_first(joined.pop(col+"_close"))
    transitions=transition[["ticker","transition_statuses"]]
    joined=joined.merge(transitions,on="ticker",how="outer",validate="one_to_one")
    joined=joined.drop(columns="actual_weight").merge(close[["ticker","actual_weight"]],on="ticker",how="left",validate="one_to_one")
    extra=transition.set_index("ticker")
    for col in ("stock_name","sector","market"):
        joined[col]=joined[col].combine_first(joined.ticker.map(extra[col]))
    joined=joined.merge(period,on="ticker",how="left",validate="one_to_one")
    joined=joined.merge(attr.loc[attr.component.eq("STOCK"),["ticker","period_contribution"]],on="ticker",how="left",validate="one_to_one")
    joined["선정·보유 변화"]=joined.transition_statuses.fillna("").map(lambda value:" · ".join(TRANSITION.get(k,k) for k in value.split("|")))
    return joined.sort_values("original_ai_rank",na_position="last"),snaps,transition


def render():
    a,b=st.columns([2,1])
    with a:
        strategy=ui.strategy_select("historical_strategy",index=3,include_reference=True)
    with b:
        cost=st.radio("거래비용 기준",["Net","Gross"],horizontal=True,key="historical_cost")
    months=history("month_summary",strategy,cost)
    if months.empty:
        st.info("해당 전략의 월별 보유 자료가 없습니다.");return
    years=sorted(months.execution_date.str[:4].unique(),reverse=True)
    a,b=st.columns(2)
    with a:
        year=st.selectbox("연도",years,key="historical_year")
    with b:
        eligible=sorted(months.loc[months.execution_date.str.startswith(year),"execution_date"],reverse=True)
        day=st.selectbox("리밸런싱 월",eligible,format_func=lambda day:day[:7],key="historical_month")
    record=months.loc[months.execution_date.eq(day)].iloc[0]
    st.caption(f"신호일 {record.signal_date} · 체결일 {day} · 저장된 연구용 모의 포트폴리오")
    detail,snaps,trans=detail_frame(strategy,cost,day)
    cash=snaps.loc[snaps.snapshot_type.eq("D_EXECUTION_CLOSE")&snaps.ticker.eq("CASH"),"actual_weight"]
    counts=[("목표 선정",number(record.target_stock_count)),("양수 목표 비중",number(record.positive_target_weight_count)),
            ("종가 실제 보유",number(record.actual_stock_count)),("유지",number(record.retained_count)),
            ("신규 편입",number(record.new_entry_count)),("편출",number(record.exit_count)),
            ("종가 현금",percent(cash.iloc[0]) if not cash.empty else "자료 없음")]
    for col,(label,value) in zip(st.columns(4),counts[:4],strict=True):
        col.metric(label,value)
    for col,(label,value) in zip(st.columns(4),counts[4:]+[("저장 리밸런싱",number(len(months)))],strict=True):
        col.metric(label,value)
    a,b,c=st.columns(3)
    with a: query=st.text_input("종목명 또는 종목코드",key="historical_query")
    with b: markets=st.multiselect("시장",sorted(detail.market.dropna().unique()),key="historical_market")
    with c: sectors=st.multiselect("섹터",sorted(detail.sector.dropna().unique()),key="historical_sector")
    a,b,c=st.columns(3)
    with a:
        states=st.multiselect("편입·유지·편출",list(TRANSITION),format_func=TRANSITION.__getitem__,key="historical_transition")
    with b:
        holding=st.multiselect("보유 상태",list(HOLD),format_func=HOLD.__getitem__,key="historical_holding")
    with c:
        selection=st.selectbox("선정 상태",["전체","목표 선정","양수 목표 비중","목표 비중 0","목표 외"],key="historical_selection")
    f=filter_stocks(detail,query,markets,sectors)
    if states:
        f=f.loc[f.transition_statuses.fillna("").str.split("|").map(lambda v: bool(set(v)&set(states)))]
    if holding:
        f=f.loc[f.holding_status.isin(holding)]
    target=f.target_selected.eq(True)
    positive=f.target_weight.gt(1e-10)
    if selection!="전체":
        f=f.loc[{"목표 선정":target,"양수 목표 비중":positive,"목표 비중 0":target&~positive,"목표 외":~target}[selection]]
    options={"목표 포트폴리오":"target"}
    options.update({label:key for key,label in SNAPSHOT_NAMES.items() if key in set(snaps.snapshot_type)})
    options.update({"편입 및 편출 종목":"transitions","거래 원장":"ledger"})
    view=st.selectbox("포트폴리오 상세",list(options),key="historical_view")
    kind=options[view]
    cols=["original_ai_rank","stock_name","ticker","market","sector","predicted_return_20d","loyalty_adjusted_score",
          "target_weight","actual_weight","선정·보유 변화","selection_reason","adjusted_price_return","period_contribution"]
    if kind=="target":
        ui.display(f.loc[f.target_selected.eq(True)],cols,height=440)
    elif kind=="transitions":
        ui.display(f.loc[f.transition_statuses.fillna("").ne("")],cols,height=440)
    elif kind=="ledger":
        ledger=history("ledger",strategy,cost,execution_date=day)
        ui.display(ledger.loc[ledger.ticker.isin(f.ticker)],
                   ["trade_date","ticker","stock_name","side","trade_status","trade_reason","trade_quantity",
                    "execution_price","trade_notional","commission","slippage_cost","sell_tax"],height=440)
        st.caption("승인 원장에 기록된 모의 체결 및 미체결만 표시합니다. 미체결 주문 원장 미확인은 미체결 0건을 뜻하지 않습니다.")
    else:
        chosen=snaps.loc[snaps.snapshot_type.eq(kind)&snaps.ticker.isin(f.ticker)]
        ui.display(chosen,["snapshot_date","stock_name","ticker","sector","holding_status","holding_quantity",
                           "valuation_price","target_weight","actual_weight","market_value"],height=440)
    st.caption("수량·가격은 수정주가 기준 연구용 모의체결입니다. 상세 표의 실제 비중은 체결일 종가 기준이며, 기여도는 해당 달 달력 월간 기여도입니다.")
    selection_bars=f.loc[~f.ticker.isin(["CASH","PENDING_ENTITLEMENT"])&
                         (f.target_selected.eq(True)|f.actual_weight.gt(0))]
    bars=selection_bars[["ticker","target_weight","actual_weight"]].melt("ticker",var_name="구분",value_name="비중")
    bars["구분"]=bars["구분"].map({"target_weight":"목표","actual_weight":"종가 실제 모의 보유"})
    ui.plot(px.bar(bars,x="ticker",y="비중",color="구분",barmode="group",color_discrete_sequence=["#60A5FA","#34D399"]),
            "historical_weights","비중",rate=True)
    sector=history("sector",strategy,cost,execution_date=day)
    sector=sector.loc[sector[["target_sector_weight","actual_sector_weight"]].abs().sum(axis=1).gt(0)]
    chart=sector[["sector","target_sector_weight","actual_sector_weight"]].melt("sector",var_name="구분",value_name="비중")
    chart["구분"]=chart["구분"].map({"target_sector_weight":"목표","actual_sector_weight":"종가 실제 모의 보유"})
    ui.plot(px.bar(chart,x="sector",y="비중",color="구분",barmode="group",color_discrete_sequence=["#60A5FA","#34D399"]),
            "historical_sector_chart","섹터 비중",rate=True)
    ui.download("선택 월 상세 CSV",f,"historical_selected_month")
    if st.checkbox("전체 기간 다운로드 준비",key="historical_export_all"):
        for key,title in [("target","전체 OOS 월별 포트폴리오"),("ledger","전체 거래 원장"),("episodes","종목별 보유 기간")]:
            ui.download(title+" CSV",history(key,strategy,cost),"historical_export_"+key)
        st.caption("UTF-8 BOM CSV입니다. Excel에서 종목코드 열을 텍스트로 가져오면 선행 0을 보존할 수 있습니다.")
    heatmap(strategy,cost)


def heatmap(strategy,cost):
    st.subheader("전체 리밸런싱 보유 히트맵")
    frame=history("heatmap",strategy,cost,columns=("ticker","rebalance_month","actual_holding","actual_weight",
                  "holding_trading_days","snapshot_status"))
    if frame.empty:
        st.info("저장 히트맵 자료가 없습니다.");return
    episodes=history("episodes",strategy,cost,columns=("ticker","stock_name"))
    names=episodes.drop_duplicates("ticker").set_index("ticker").stock_name
    totals=frame.groupby("ticker").holding_trading_days.sum().sort_values(ascending=False,kind="stable")
    a,b,c=st.columns(3)
    with a: view=st.radio("표시 값",["보유 여부","실제 비중"],horizontal=True,key="historical_heat_value")
    with b: n=st.number_input("표시 종목 수",min_value=1,max_value=len(totals),value=min(30,len(totals)),key="historical_heat_n")
    with c: q=st.text_input("전체 히트맵 종목 검색",key="historical_heat_query").strip()
    codes=[t for t in totals.index if not q or q.casefold() in t.casefold() or q.casefold() in str(names.get(t,"")).casefold()][:int(n)]
    field="actual_holding" if view=="보유 여부" else "actual_weight"
    frame[field]=frame[field].astype(float).where(frame.snapshot_status.eq("OBSERVED"))
    matrix=frame.pivot(index="ticker",columns="rebalance_month",values=field).reindex(codes)
    matrix.index=[f"{names.get(t,t)} · {t}" if pd.notna(names.get(t)) else t for t in codes]
    st.caption("체결일 종가 기준 · 0은 미보유, 빈 셀은 자료 미확인입니다.")
    ui.heat(matrix,"historical_heat",percent_values=view=="실제 비중",height=max(320,min(920,len(codes)*21+120)))


def attribution():
    a,b,c=st.columns(3)
    with a: strategy=ui.strategy_select("stock_attr_strategy")
    with b: cost=st.radio("비용 기준",["Net","Gross"],horizontal=True,key="stock_attr_cost")
    with c: period=st.radio("기여도 기간",["전체 OOS","달력 월별"],horizontal=True,key="stock_attr_period")
    if period=="전체 OOS":
        frame=history("total_attribution",strategy,cost)
        years=None
        field="linked_contribution"
    else:
        data=history("month_attribution",strategy,cost,columns=("calendar_month",))
        if data.empty:
            st.info("월별 기여도 자료가 없습니다.");return
        years=st.selectbox("달력 월",sorted(data.calendar_month.unique(),reverse=True),key="stock_attr_month")
        frame=history("month_attribution",strategy,cost,calendar_month=years)
        ep=history("episodes",strategy,cost,columns=("ticker","stock_name")).drop_duplicates("ticker")
        frame=frame.merge(ep,on="ticker",how="left")
        field="period_contribution"
    recon=history("reconciliation",strategy,cost,**({"calendar_month":years} if years else {}))
    if frame.empty or recon.empty or not recon.attribution_status.eq("EXACT_RECONCILED").all():
        st.warning("이 기간에 대사된 기여도 자료를 표시할 수 없습니다.");return
    equity=frame.loc[frame.component.eq("STOCK")].assign(표시=lambda x:x.stock_name.fillna(x.ticker)+" · "+x.ticker)
    top=equity.nlargest(10,field)
    bottom=equity.nsmallest(10,field)
    a,b=st.columns(2)
    with a:
        st.subheader("상위 기여 종목")
        ui.display(top,["ticker","stock_name",field],height=365)
    with b:
        st.subheader("하위 기여 종목")
        ui.display(bottom,["ticker","stock_name",field],height=365)
    joined=pd.concat([top.head(7),bottom.head(7)]).drop_duplicates("ticker").assign(기여도_포인트=lambda x:x[field]*100)
    ui.signed_bars(joined,"표시","기여도_포인트","stock_attr_signed",rate=False,ylabel="수익 기여도 (%p)")
    component=frame.groupby("component",dropna=False)[field].sum().rename(field).reset_index()
    component["회계 항목"]=component.component.map(COMPONENT)
    ui.display(component,["회계 항목",field],height=260)
    a=history("daily_attribution",strategy,cost,columns=("component","sector","pnl"),
              **({"calendar_month":years} if years else {}))
    sector=a.loc[a.component.eq("STOCK")].groupby("sector",dropna=False).pnl.sum().rename("pnl").reset_index()
    sector[field]=sector.pnl/recon.sort_values("date").previous_nav.iloc[0]
    st.subheader("섹터별 기여도")
    ui.display(sector.sort_values(field,ascending=False),["sector",field],height=300)
    st.caption(f"최대 일별 미설명 잔차 {recon.unexplained_residual.abs().max():.3e}원 · 거래비용 별도 분리")
    st.info("종목 자체의 가격 수익률과 포트폴리오 기여도는 단위와 의미가 다릅니다. "
            "취득원가 로트 미확인으로 실현·미실현 손익은 미산출 (NOT_AVAILABLE)입니다.")
    ui.download("선택 기간 기여도 CSV",frame,"stock_attribution_export")
