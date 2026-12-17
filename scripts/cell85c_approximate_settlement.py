"""Cell 85-C approximate Mipo settlement, benchmark replay and sensitivity audit."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import cell85_equal_weight_benchmarks as old
from src.corporate_action_settlement import MergerResearchEngine, MergerTerms, SettlementEvidenceError

ROOT=old.ROOT
BASE=ROOT/"results/benchmark_comparison"
CELL85=BASE/"cell85"
CELL85B=BASE/"cell85b"
CP=ROOT/"checkpoints"
CHECKS=old.CHECKS
SCENARIOS=("SUCCESSOR_CLOSE","LAST_TRADE_FIXED")
MODE="FRACTIONAL_SHARE_CONVERSION"
SETTLEMENT="APPROXIMATE_RESEARCH_SETTLEMENT"


def save(path,value):
    pd.DataFrame(value).to_csv(path,index=False,encoding="utf-8-sig",mode="x")


def baseline():
    rows=old.csv(CELL85B/"19_original_file_integrity.csv")
    hashes=dict(zip(rows.relative_path,rows.after,strict=True))
    for suffix,folder in (("",CELL85),("b",CELL85B)):
        p=CP/f"cell85{suffix}_checkpoint.json"
        doc=old.read(p)
        old.need(f"Cell 85{suffix} BLOCKED preserved",doc["status"]=="BLOCKED")
        hashes.update({old.rel(folder/name):v for name,v in doc["files"].items()})
        hashes[old.rel(p)]=old.sha(p)
    current={k:old.sha(ROOT/k) if (ROOT/k).is_file() else None for k in hashes}
    old.need("Protected baseline hashes match",current==hashes,len(hashes))
    return hashes


def load_terms():
    evidence=old.read(CELL85B/"03_hd_hyundai_mipo_settlement_evidence.json")
    observed=(evidence["ticker"],evidence["successor_ticker"],evidence["exchange_ratio"],evidence["last_positive_volume_date"],
              evidence["effective_date"],evidence["settlement_available_date"],evidence["delisting_date"])
    old.need("Mipo identity, terms and dates match 85-B",
             observed==("010620","329180",.4059146,"2025-11-26","2025-12-01","2025-12-15","2025-12-15") and
             "20250827000428" in evidence["public_decision_source"] and
             evidence["share_delivery_date"] is None and evidence["direct_merger_factor_rows_2025_12"]==0,observed)
    source,successor,ratio,last,effective,delivery,_=observed
    audit=old.csv(CELL85B/"04_adjusted_quantity_validation.csv")
    path=ROOT/"data/raw/stock_price/stock_price.parquet"
    mark=pd.read_parquet(path,filters=[("date","==",pd.Timestamp(last)),("ticker","==",source)]).iloc[0]
    old.need("Observed old price adjustment ratio reconciles with 85-B",
             mark.volume>0 and np.allclose(audit.old_adjustment_ratio,mark.adj_close/mark.close))
    return MergerTerms(source,successor,ratio,pd.Timestamp(effective),pd.Timestamp(delivery),pd.Timestamp(last),
                       float(mark.close),float(mark.adj_close)),evidence


def unit_tests(out):
    d0,d1,d2,d3=pd.to_datetime(["2025-11-28","2025-12-01","2025-12-02","2025-12-15"])
    terms=MergerTerms("OLD","NEW",.45,d1,d3,d0,100,50)
    def engine(scenario):
        e=MergerResearchEngine(100,0,0,{"2025":0},terms=terms,scenario=scenario)
        e.positions.update(OLD=3,NEW=2)
        e.cash=0
        e.last_marks.update(OLD=50,NEW=50)
        return e
    mark=pd.DataFrame({"open":[80.],"close":[88.],"adj_open":[40.],"adj_close":[44.],"tradable":[True]},index=["NEW"])
    base=engine(SCENARIOS[0])
    base.advance(d1,mark)
    claims=3*.5*.45
    rows=[]
    def test(name,valid):
        rows.append(dict(test=name,status="PASS" if valid else "FAIL",scope="synthetic unit test"))
    test("old adjusted units to actual and exchange",np.isclose(base.pending_shares,claims)
         and np.isclose(base.ledger[0]["old_actual_shares"],1.5))
    base.advance(d1,mark)
    test("effective idempotence",len(base.ledger)==1)
    base.mark_close(d1,mark)
    test("same-day raw successor close",np.isclose(base.pending_records[-1]["pending_value"],claims*88))
    test("source removed and unique pending asset","OLD" not in base.positions and
         np.isclose(base.daily_records[-1]["nav"],2*44+claims*88))
    test("pending claim not cash or sellable",base.cash==0 and base.pending_records[-1]["available_cash"]==0
         and not base.pending_records[-1]["tradable"])
    base.rebalance(d1,d0,{"NEW":1.0},mark)
    test("pending valuation excluded from spendable cash and liquid target sizing",len(base.trades)==0 and
         base.rebalance_records[-1]["buy_notional"]==0 and base.rebalance_records[-1]["liquid_nav_before"]==80)
    missing=False
    try:
        base.mark_close(d2,mark)
    except SettlementEvidenceError:
        missing=True
    test("no mark from different session",missing)
    alt=engine(SCENARIOS[1]); alt.advance(d1,mark); alt.mark_close(d1,mark)
    test("fixed last traded value on alternative",alt.pending_records[-1]["pending_value"]==150)
    base.advance(d3,mark); base.advance(d3,mark)
    test("successor ratio conversion and fractional merge",np.isclose(base.positions["NEW"],2+claims/.5)
         and not float(base.positions["NEW"]).is_integer())
    test("no duplicate delivery or double valuation",len(base.ledger)==2 and base.pending_shares==0)
    test("no corporate transaction costs or turnover",all(r["transaction_cost"]==0 for r in base.ledger)
         and not base.trades and base.rebalance_records[-1]["two_way_turnover"]==0)
    base.mark_close(d3,mark)
    test("final NAV reconciles without artificial anchoring",
         np.isclose(base.daily_records[-1]["nav"],base.positions["NEW"]*44) and
         np.isclose(base.daily_records[-1]["daily_return"],base.daily_records[-1]["nav"]/(88+claims*88)-1))
    save(out/"02_settlement_unit_tests.csv",rows)
    old.need("All synthetic tests pass",all(r["status"]=="PASS" for r in rows),len(rows))


def replay(days,market,guards,targets,cfg,terms,scenario):
    result={}; unresolved=[]
    for name,t in targets.groupby("benchmark",sort=False):
        targets_by={d:(g.signal_date.iloc[0],dict(zip(g.ticker,g.target_weight,strict=True))) for d,g in t.groupby("execution_date")}
        for gross in (True,False):
            strategy=name+("_Gross" if gross else "_Net")
            fee=0 if gross else cfg["commission_rate"]
            slip=0 if gross else cfg["slippage_rate"]
            tax={y:0 if gross else v for y,v in cfg["sell_tax_by_year"].items()}
            e=MergerResearchEngine(cfg["initial_capital"],fee,slip,tax,terms=terms,scenario=scenario)
            stop=None
            for day in days:
                active=[v for v in guards.get(day,[]) if v.ticker!=terms.source and v.ticker in e.positions]
                if active:
                    for v in active:
                        unresolved.append(dict(scenario=scenario,strategy=strategy,date=day,ticker=v.ticker,
                                               reason="UNRESOLVED_OTHER_DELISTING_STOP",end_reason=v.end_reason,
                                               effective_date=v.effective_date,exchange_ratio=v.exchange_ratio,
                                               last_trade_date=v.last_trade_date,settlement_available_date=v.settlement_available_date,
                                               counterparty=v.counterparty,decision_source=v.decision_source,
                                               position_units=e.positions[v.ticker],last_valid_valuation=e.daily_records[-1]["date"],
                                               missing="Separate action authority, delivery/valuation terms and share basis for this event"))
                    stop=day
                    break
                try:
                    # Check opening/closing evidence before mutating the ledger or rebalance.
                    if day==terms.delivery and e.pending_shares:
                        if not e.can_trade(terms.successor,market[day]):
                            raise SettlementEvidenceError("Successor execution quote unavailable")
                    held=bool(e.pending_shares) or (day==terms.effective and terms.source in e.positions)
                    if held and terms.effective<=day<terms.delivery and scenario==SCENARIOS[0]:
                        e._price(market[day],"close")
                        if day in targets_by:
                            e._price(market[day],"open")
                    e.advance(day,market[day])
                    if day in targets_by:
                        sig,w=targets_by[day]
                        e.rebalance(day,sig,w,market[day])
                    e.mark_close(day,market[day])
                except SettlementEvidenceError as error:
                    unresolved.append(dict(scenario=scenario,strategy=strategy,date=day,ticker=terms.source,
                                           reason="MIPO_OBSERVED_MARK_MISSING",missing=str(error)))
                    stop=day
                    break
            nav=pd.DataFrame(e.daily_records).set_index("date")
            trades=pd.DataFrame(e.trades)
            logs=pd.DataFrame(e.rebalance_records)
            hold=pd.DataFrame(e.holdings_records)
            nav["transaction_cost"]=nav.index.map(trades.groupby("date").total_cost.sum()).fillna(0.)
            corp=pd.DataFrame(e.ledger)
            pending=pd.DataFrame(e.pending_records)
            old.check(f"{scenario}:{strategy}: full OOS",stop is None,stop,"BLOCKED")
            paths=days if stop is None else days[days<stop]
            old.need(f"{scenario}:{strategy}: session schedule",nav.index.equals(paths) and
                     list(logs.execution_date)==[d for d in targets_by if d in nav.index])
            old.need(f"{scenario}:{strategy}: total NAV and tradeable exposure accounting",
                     np.allclose(nav.nav,nav.cash+nav.stock_value+nav.pending_entitlement_value,atol=1e-6,rtol=1e-10) and
                     np.allclose(nav.daily_return.iloc[1:],nav.nav.pct_change().iloc[1:]) and nav.cash.ge(-1e-5).all() and
                     np.allclose(hold.groupby("date").market_value.sum().reindex(nav.index,fill_value=0),nav.stock_value))
            sold=trades.side.eq("SELL")
            cash_flow=np.where(sold,trades.execution_notional-trades.commission-trades.tax,-trades.execution_notional-trades.commission)
            old.need(f"{scenario}:{strategy}: cash ledger, costs and ordinary turnover",
                     np.allclose(np.cumsum(cash_flow)+cfg["initial_capital"],trades.cash_after_trade,atol=1e-5) and
                     np.allclose(trades[["commission","tax","slippage"]].sum(axis=1),trades.total_cost) and
                     np.allclose(logs.accounting_error,0,atol=1e-5) and
                     np.allclose(logs.two_way_turnover,(logs.buy_notional+logs.sell_notional)/logs.nav_before))
            if not corp.empty:
                old.need(f"{scenario}:{strategy}: one creation, one share delivery, no trade or double-booking",
                         corp.event.tolist()==["ENTITLEMENT_CREATED","FRACTIONAL_SHARES_DELIVERED"] and
                         corp.transaction_cost.eq(0).all() and corp.cash_effect.eq(0).all() and
                         not hold.loc[hold.date.ge(terms.effective),"ticker"].eq(terms.source).any() and
                         not trades.loc[trades.date.isin(corp.date),"ticker"].eq(terms.source).any() and
                         pending.date.tolist()==list(days[(days>=terms.effective)&(days<terms.delivery)]) and
                         not pending.tradable.any() and pending.available_cash.eq(0).all() and
                         np.isclose(corp.iloc[1].successor_units_before+corp.iloc[1].new_adjusted_units,corp.iloc[1].successor_units_after))
            result[strategy]=dict(nav=nav,trades=trades,logs=logs,holdings=hold,stopped=stop,pending=pending,ledger=corp)
            print(scenario,strategy,len(nav),stop,flush=True)
    return result,unresolved



def reproduction(out,base,terms):
    paths={"nav":"05_benchmark_daily_nav.parquet","trades":"07_benchmark_trades.parquet",
           "holdings":"08_benchmark_holdings.parquet","logs":"14_benchmark_turnover_summary.csv"}
    fields={"nav":["nav","cash","stock_value","daily_return","cumulative_return","transaction_cost"],
            "trades":["adjusted_units","reference_price","execution_price","reference_notional","execution_notional",
                      "commission","tax","slippage","total_cost","cash_after_trade"],
            "holdings":["adjusted_units","market_value","weight"],
            "logs":["nav_before","nav_after","total_cost","two_way_turnover","half_turnover","cash_after","buy_notional","sell_notional"]}
    pre=[]; full=[]
    for key,source in paths.items():
        path=CELL85/source
        saved=old.csv(path,parse_dates=["execution_date","signal_date"]) if key=="logs" else pd.read_parquet(path)
        date="execution_date" if key=="logs" else "date"
        keys=[date,*(["ticker","side"] if key=="trades" else ["ticker"] if key=="holdings" else ["signal_date"] if key=="logs" else [])]
        for strategy,item in base.items():
            actual=item[key].reset_index() if key=="nav" else item[key]
            expected=saved[saved.strategy.eq(strategy)]
            ranges=[("PRE_EVENT",actual[actual[date].lt(terms.effective)],expected[expected[date].lt(terms.effective)],pre)]
            if strategy.startswith("KOSDAQ150"):
                ranges.append(("FULL_OOS",actual,expected,full))
            for scope,a,b,dest in ranges:
                a=a.sort_values(keys).reset_index(drop=True)
                b=b.sort_values(keys).reset_index(drop=True)
                aligned=a[keys].equals(b[keys])
                if aligned:
                    delta=float(np.max(np.abs(a[fields[key]].to_numpy()-b[fields[key]].to_numpy()),initial=0))
                    condition=np.allclose(a[fields[key]],b[fields[key]],atol=1e-8,rtol=1e-10,equal_nan=True)
                else:
                    delta=None; condition=False
                dest.append(dict(strategy=strategy,dataset=key,scope=scope,original_rows=len(b),replay_rows=len(a),
                                 maximum_absolute_difference=delta,match=bool(condition)))
    save(out/"13_pre_event_reproduction.csv",pre)
    save(out/"14_kosdaq150_reproduction.csv",full)
    old.need("All pre-event NAV, positions, trades and turnover reconcile",all(v["match"] for v in pre),len(pre))
    old.need("KOSDAQ150 Gross/Net full period unchanged",len(full)==8 and all(v["match"] for v in full),len(full))


def pending_tables(base,alt):
    def collect(key):
        return pd.concat([r[key].assign(strategy=k,scenario=scenario)
                          for bundle,scenario in ((base,SCENARIOS[0]),(alt,SCENARIOS[1]))
                          for k,r in bundle.items() if not r[key].empty],ignore_index=True)
    return collect("ledger"),collect("pending")


def sensitivity(base,alt,cfg):
    annual=cfg["annual_trading_days"]
    rows=[]
    for name,r in base.items():
        s=alt[name]
        a,b=r["nav"].nav,s["nav"].nav
        old.need(f"{name}: sensitivity aligns observation dates",a.index.equals(b.index))
        ma,mb=old.metric75(a,annual),old.metric75(b,annual)
        delta=a-b
        asset=r["nav"].pending_entitlement_value-s["nav"].pending_entitlement_value
        old.need(f"{name}: no trading changes caused by pending marks",r["trades"].equals(s["trades"]))
        rows.append(dict(strategy=name,coverage="PARTIAL_STOPPED" if r["stopped"] is not None else "FULL_OOS",
                         first_date=a.index.min(),last_date=a.index.max(),base_scenario=SCENARIOS[0],alternative_scenario=SCENARIOS[1],
                         base_final_nav=float(a.iloc[-1]),alternative_final_nav=float(b.iloc[-1]),
                         final_nav_difference=float(delta.iloc[-1]),maximum_daily_nav_difference=float(delta.abs().max()),
                         maximum_daily_nav_difference_date=delta.abs().idxmax(),
                         maximum_pending_value_difference=float(asset.abs().max()),
                         return_difference=ma["total_return"]-mb["total_return"],
                         sharpe_difference=ma["sharpe_ratio"]-mb["sharpe_ratio"],
                         mdd_difference=ma["maximum_drawdown"]-mb["maximum_drawdown"]))
    return rows


def run(out,cp):
    terms,evidence=load_terms()
    assumptions=dict(settlement_mode=MODE,validation_mode="RESEARCH_APPROXIMATION",
                     settlement_status=SETTLEMENT,strict_actual_settlement_verified=False,
                     old_ticker=terms.source,successor=terms.successor,exchange_ratio=terms.ratio,
                     effective_date=str(terms.effective.date()),assumed_tradable_date=str(terms.delivery.date()),
                     no_separate_cash_consideration_assumed=True,fractional_shares_retained=True,no_trade_costs_on_conversion=True,
                     base_scenario=SCENARIOS[0],alternative_scenario=SCENARIOS[1],
                     price_basis="Same-session raw close for NAV; observed raw open for pending-session rebalance log only.",
                     rebalance_policy="Exclude pending value from deployable NAV and cash. Report total portfolio NAV and turnover denominator separately. Existing targets are unchanged.",
                     subsequent_events_policy="Original Cell 85 daily delisting guard for every other ticker. No replication of approved Mipo assumptions.",
                     unresolved_actual_terms=evidence["required_additional_evidence"])
    old.dump(out/"01_settlement_assumptions.json",assumptions)
    unit_tests(out)
    cfg=old.read(old.OOS/"frozen_oos_config.json")
    days,market,guards,source=old.load_market(cfg)
    targets=pd.read_parquet(CELL85/"04_benchmark_target_weights.parquet")
    schedule=old.csv(old.OOS/"monthly_schedule.csv",parse_dates=["signal_date","execution_date"])
    old.need("Consume unmodified Cell 85 target weights and 22 signal/execution dates",
             old.sha(CELL85/"04_benchmark_target_weights.parquet")==old.read(CP/"cell85_checkpoint.json")["files"]["04_benchmark_target_weights.parquet"]
             and targets[["signal_date","execution_date"]].drop_duplicates().sort_values("signal_date").reset_index(drop=True).equals(schedule[["signal_date","execution_date"]])
             and np.allclose(targets.groupby(["benchmark","signal_date"]).target_weight.sum(),1)
             and cfg["initial_capital"]==100000000 and len(days)==465)
    old.need("Settlement dates on evaluation calendar and raw successor prices agree with 85-B",
             terms.effective in days and terms.delivery in days and
             market[terms.delivery].at[terms.successor,"open"]==evidence["successor_open_and_close_on_listing"]["open"] and
             market[terms.delivery].at[terms.successor,"close"]==evidence["successor_open_and_close_on_listing"]["close"])
    base,unresolved=replay(days,market,guards,targets,cfg,terms,SCENARIOS[0])
    reproduction(out,base,terms)
    alt,other=replay(days,market,guards,targets,cfg,terms,SCENARIOS[1])
    ledger,pending=pending_tables(base,alt)
    differences=sensitivity(base,alt,cfg)
    nav=old.tagged(base,"nav")
    hold=old.tagged(base,"holdings")
    ret=nav[["date","strategy","daily_return","cumulative_return"]].copy()
    ret.loc[ret.date.eq(days[0]),"daily_return"]=np.nan
    ai_hold=[]
    for label,stem in zip(old.AI,("oos_equal_weight_holdings","oos_daily_holdings"),strict=True):
        ai_hold.append(pd.read_parquet(old.OOS/f"{stem}.parquet",columns=["date","ticker","weight"]).assign(strategy=label))
    # Treat entitlement as economic successor exposure only for the exposure comparison.
    p=pending.loc[pending.scenario.eq(SCENARIOS[0]),["date","strategy","successor","pending_value","nav"]].copy()
    p["weight"]=p.pending_value/p.nav
    p=p.rename(columns={"successor":"ticker"})[["date","strategy","ticker","weight"]]
    all_hold=pd.concat([hold[["date","strategy","ticker","weight"]],*ai_hold,p],ignore_index=True)
    grid=pd.concat([nav[["date","strategy"]],*(pd.DataFrame(dict(date=days,strategy=k)) for k in old.AI)])
    allocation=old.exposures(all_hold,grid,days)
    full,perf,period,yearly,regime,cost,compare,aligned,navs=old.performance(base,days,cfg,allocation)
    payload={
        "03_corporate_action_ledger.parquet":ledger,"04_pending_entitlement_daily.parquet":pending,
        "05_benchmark_daily_nav.parquet":nav,"06_benchmark_daily_returns.parquet":ret,
        "07_benchmark_trades.parquet":old.tagged(base,"trades"),"08_benchmark_holdings.parquet":hold,
        "09_benchmark_performance_summary.csv":perf,"10_ai_vs_benchmark_comparison.csv":compare,
        "11_benchmark_turnover_summary.csv":old.tagged(base,"logs"),"12_benchmark_transaction_costs.csv":cost,
        "15_settlement_sensitivity.csv":pd.DataFrame(differences),
        "16_unresolved_events.csv":pd.DataFrame(unresolved+other,columns=[
            "scenario","strategy","date","ticker","reason","end_reason","effective_date","exchange_ratio","last_trade_date",
            "settlement_available_date","counterparty","decision_source","position_units","last_valid_valuation","missing"])
    }
    for n,data in payload.items():
        if n.endswith(".parquet"):
            data.to_parquet(out/n,index=False)
            pd.testing.assert_frame_equal(data.reset_index(drop=True),pd.read_parquet(out/n),check_exact=True)
        else:
            save(out/n,data)
            old.need(f"{n} written and reloaded",len(old.csv(out/n))==len(data))
    old.figures(out,perf,period,yearly,allocation,aligned,navs)
    old.need("Nine scope-labelled figures created",len(list((out/"figures").glob("*.png")))==9)
    old.check("Strict actual settlement verification",False,"Fraction cash, actual delivery, charges and PIT pending mark not certified.","WARNING")
    ai=old.read(CELL85B/"23_cell85b_summary.json")
    old.check("Original AI rights issue warning carried forward",False,
              f"{ai['archived_ai_held_adjustment_observations']} affected strategy-event observations; AI series unchanged.","WARNING")
    old.dump(out/"19_dashboard_data_catalog.json",dict(
        status="RESEARCH_APPROXIMATION",strict_actual_settlement_verified=False,active_in_dashboard=False,
        comparison_periods="FULL_OOS and MATCHED_PREFIX_ONLY remain distinct",assumptions=old.rel(out/"01_settlement_assumptions.json"),
        datasets={n:old.rel(out/n) for n in payload},earlier_cell85b=old.rel(CELL85B/"21_dashboard_data_catalog.json")))
    with (out/"20_presentation_notes.md").open("x",encoding="utf-8") as f:
        f.write("# Cell 85-C 연구용 합병 정산\n\n"
                "HD현대미포의 효력일에 소수점 합병 권리를 만들고 상장 예정일까지 비유동 자산으로 관리했습니다. "
                "기본 시나리오는 해당 거래일 HD현대중공업 원종가, 비교 시나리오는 소멸기업 최종 실제 거래가격에 따른 가치 고정입니다. "
                "권리는 NAV에 포함하고 매도 및 매수 재원에서 제외했습니다. 합병과 일반 매매를 별도 원장으로 기록했습니다.\n\n"
                "정산 가정은 실제 증권계좌 정산 검증과 구분합니다. 다른 미해결 상장폐지는 같은 Cell 85 규칙으로 중단했습니다. "
                "완료되지 않은 전략은 같은 날짜까지의 AI 수치와만 비교합니다. 기존 AI 보유의 유상증자 경고는 Cell 85-B에서 보존했습니다. "
                "전략 차이에는 시장·섹터 노출과 체결 조건이 함께 반영됩니다.\n")
    return dict(assumptions=assumptions,source=source,full_period=[n for n,r in base.items() if r["stopped"] is None],
                stopped=[v for v in unresolved],base_last_dates={n:str(r["nav"].index[-1].date()) for n,r in base.items()},
                mipo_event_rows=len(ledger),pending_daily_rows=len(pending),sensitivity=differences,
                net_performance={k:r for k,r in full.items() if k.endswith("_Net") or k=="Mixed_TR_50_50"},
                selection_effect=compare.loc[compare.strategy.eq(old.AI[0]),["benchmark","scope","end","total_return_difference"]].to_dict("records"))


def main():
    out=BASE/"cell85c"; cp=CP/"cell85c_checkpoint.json"; i=1
    while out.exists() or cp.exists():
        i+=1
        out=BASE/f"cell85c_v{i}"
        cp=CP/f"cell85c_checkpoint_v{i}.json"
    before=baseline()
    out.mkdir(parents=True,exist_ok=False)
    result={}
    try:
        result=run(out,cp)
    except (RuntimeError,ValueError,KeyError,AssertionError,OSError) as e:
        import traceback
        traceback.print_exc()
        old.check("Workflow completed",False,f"{type(e).__name__}: {e}")
    after={k:old.sha(ROOT/k) if (ROOT/k).is_file() else None for k in before}
    modified=[k for k,h in before.items() if after[k]!=h]
    old.check("Original files and earlier benchmarks unchanged",not modified,len(before))
    save(out/"17_original_file_integrity.csv",[dict(relative_path=k,before=h,after=after[k],unchanged=h==after[k]) for k,h in before.items()])
    save(out/"18_validation_results.csv",CHECKS)
    counts={k:Counter(r["status"] for r in CHECKS)[k] for k in ("PASS","FAIL","BLOCKED","WARNING")}
    status="FAIL" if counts["FAIL"] else "BLOCKED" if counts["BLOCKED"] else "CONDITIONAL_ACCEPTANCE"
    result.update(cell="85-C",status=status,settlement_status=SETTLEMENT,strict_actual_settlement_verified=False,
                  checks=counts,total_checks=len(CHECKS),protected_count=len(before),original_files_modified=len(modified),
                  output=old.rel(out),checkpoint=old.rel(cp),next_step="사용자 검토 및 Cell 86 별도 승인")
    old.dump(out/"21_cell85c_summary.json",old.clean_json(result))
    new_sources=(Path(__file__),ROOT/"src/corporate_action_settlement.py")
    old.dump(cp,dict(cell="85-C",status=status,settlement_status=SETTLEMENT,strict_actual_settlement_verified=False,
                     previous_sha256=old.sha(CP/"cell85b_checkpoint.json"),output=old.rel(out),checks=counts,
                     source_sha256={old.rel(p):old.sha(p) for p in new_sources},
                     files={p.relative_to(out).as_posix():old.sha(p) for p in out.rglob("*") if p.is_file()}))
    print("REGIME AI — CELL 85-C BENCHMARK RECOVERY")
    for k,v in result.items():
        print(f"{k}: {v}")
    return 1 if counts["FAIL"] else 2 if counts["BLOCKED"] else 0


if __name__=="__main__":
    raise SystemExit(main())

