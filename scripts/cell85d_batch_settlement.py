"""Cell 85-D batch action audit, replay and comparison with frozen 85-C."""
from collections import Counter
from io import BytesIO
import re
from pathlib import Path

import numpy as np
import pandas as pd

import cell85_equal_weight_benchmarks as old
import cell85c_approximate_settlement as c85
from src.corporate_action_settlement_v2 import Action,BatchSettlementEngine,SettlementUnavailable

ROOT=old.ROOT
BASE=old.BASE
PREV=BASE/"cell85c"
PCP=ROOT/"checkpoints/cell85c_checkpoint.json"
TARGETS=BASE/"cell85/04_benchmark_target_weights.parquet"
MOD=ROOT/"src/corporate_action_settlement_v2.py"
SCENARIOS=c85.SCENARIOS
RESOLVED="RESOLVED_RESEARCH_APPROXIMATION"


def verified_baseline():
    doc=old.read(PCP)
    table=old.csv(PREV/"17_original_file_integrity.csv")
    h=dict(zip(table.relative_path,table.after,strict=True))
    h.update({old.rel(PREV/p):s for p,s in doc["files"].items()})
    h.update(doc["source_sha256"])
    h[old.rel(PCP)]=old.sha(PCP)
    old.need("Frozen 85-C and earlier protected hashes",doc["status"]=="BLOCKED" and
             all((ROOT/k).is_file() and old.sha(ROOT/k)==v for k,v in h.items()),len(h))
    return h


def next_session(days,date):
    i=days.searchsorted(date)
    return days[i] if i<len(days) else pd.NaT


def registry(days,market,targets):
    bd,za,md=old.archive_member("delisting_events.parquet")
    bc,zc,mc=old.archive_member("corporate_action_events.parquet")
    d=pd.read_parquet(BytesIO(bd)).loc[lambda f:f.delisting_date.between(days[0],days[-1])]
    c=pd.read_parquet(BytesIO(bc)).loc[lambda f:f.date.between(days[0],days[-1])]
    old.need("Original archive event coverage",len(d)==11 and len(c)==88 and d.ticker.is_unique and
             not c.duplicated(["ticker","date"]).any())
    mappings={"006390":("300720","한일시멘트"),"010620":("329180","현대중공업"),
              "042670":("267270","건설기계"),"049770":("006040","동원산업"),
              "057050":("005440","현대지에프홀딩스"),"299900":("291230","엔피")}
    identity=pd.read_parquet(old.PROC.parent/"raw/universe/universe.parquet",columns=["date","ticker","name"])
    life=old.csv(ROOT/"data/raw/quality_reports/ticker_life.csv",dtype={"ticker":str})
    factor_identity=old.csv(ROOT/"data/raw/quality_reports/corporate_action_factors.csv",dtype={"ticker":str})
    priorhold=pd.read_parquet(PREV/"08_benchmark_holdings.parquet",columns=["ticker","strategy"])
    audits=[]; actions=[]; blockers={}
    for r in d.itertuples(index=False):
        typ=("STOCK_MERGER" if "흡수합병" in r.end_reason else "CASH_ACQUISITION" if "현금교부" in r.end_reason
             else "STOCK_EXCHANGE" if "주식교환" in r.end_reason else "LIQUIDATION" if pd.notna(r.liquidation_trading_start) else "UNRESOLVED")
        key=f"DEL_{r.ticker}_{r.delisting_date:%Y%m%d}"
        match=re.search(r"\b(20\d{6})\d{6}\b",r.decision_source or "")
        available=pd.to_datetime(match[1],format="%Y%m%d") if match else pd.NaT
        effect=next_session(days,r.effective_date) if pd.notna(r.effective_date) else pd.NaT
        delivery=next_session(days,r.settlement_available_date) if pd.notna(r.settlement_available_date) else pd.NaT
        new,alias=mappings.get(r.ticker,(None,None))
        old_mark=market.get(r.last_trade_date,pd.DataFrame())
        mark=old_mark.loc[r.ticker] if r.ticker in old_mark.index else None
        basis=bool(mark is not None and mark.volume>0 and mark.close>0 and mark.adj_close>0 and
                   np.isclose(mark.close,r.final_price))
        eligible_date=bool(pd.notna(available) and pd.notna(effect) and pd.notna(delivery) and
                           available<=r.effective_date and r.last_trade_date<effect<=delivery and
                           r.settlement_available_date==delivery)
        reason=[]; quote=False; verify_identity=False; no_factor_overlap=None
        if not eligible_date: reason.append("effective/settlement/decision availability not jointly verified")
        if not basis: reason.append("old last-trade adjusted/raw basis not verified")
        if typ in ("STOCK_MERGER","STOCK_EXCHANGE"):
            if new and alias in str(r.counterparty):
                named=identity.loc[identity.ticker.eq(new)&identity.date.le(r.settlement_available_date),"name"]
                aliases=factor_identity.loc[factor_identity.ticker.eq(new)&pd.to_datetime(factor_identity.date).le(r.settlement_available_date),"name"]
                verify_identity=bool(pd.concat([named,aliases]).str.contains(alias,regex=False).any() or
                                     (new=="267270" and named.str.contains("HD건설기계",regex=False).any()))
            if not verify_identity: reason.append("successor mapping not corroborated in dated raw sources")
            if eligible_date and new:
                px=market[delivery]
                quote=new in px.index and bool(px.at[new,"tradable"])
                if quote:
                    q=px.loc[new]
                    quote=bool(q.open>0 and q.adj_open>0)
                for day in days[(days>=effect)&(days<delivery)]:
                    x=market[day]
                    quote=quote and new in x.index and bool(x.at[new,"close"]>0)
                no_factor_overlap=not c.loc[c.ticker.isin([r.ticker,new]) & c.date.between(effect,delivery)].shape[0]
            if not quote: reason.append("successor daily close or delivery open missing")
            if not no_factor_overlap: reason.append("price-adjustment overlap could double count")
            if not pd.notna(r.exchange_ratio) or r.exchange_ratio<=0:
                reason.append("confirmed share exchange ratio absent")
        elif typ=="CASH_ACQUISITION":
            if not pd.notna(r.cash_per_share) or r.cash_per_share<=0:
                reason.append("confirmed cash consideration absent")
        else:
            reason.append("no supported compulsory settlement proceeds; maintain actual tradable quote rules only")
        resolved=not reason
        if resolved:
            actions.append(Action(key,r.ticker,new,effect,delivery,available,float(mark.adj_close/mark.close),float(mark.close),
                                  float(r.exchange_ratio) if new else None,
                                  float(r.cash_per_share) if pd.notna(r.cash_per_share) else 0.))
        else:
            stop=next_session(days,r.delisting_date)
            if pd.notna(effect) and pd.notna(available) and available<=r.effective_date:
                stop=min(effect,stop)
            blockers.setdefault(stop,[]).append((key,r.ticker,"; ".join(reason)))
        audits.append(dict(event_id=key,event_type=typ,old_ticker=r.ticker,name=r.name,new_ticker=new,
                           effective_date=r.effective_date,effective_session=effect,delisting_date=r.delisting_date,
                           last_trade_date=r.last_trade_date,final_price=r.final_price,source_settlement_date=r.settlement_available_date,
                           assumed_tradable_date=delivery if resolved and new else pd.NaT,
                           cash_realization_session=delivery if resolved and not new else pd.NaT,
                           exchange_ratio=r.exchange_ratio,exchange_ratio_text=r.exchange_ratio_text,cash_per_share=r.cash_per_share,
                           information_available_date=available,source_counterparty=r.counterparty,settlement_basis=r.settlement_basis,
                           halt_periods=r.halt_periods,source_evidence=r.decision_source,related_disclosures=r.related_disclosures,
                           source_archive=za,source_member=md,identity_verified=verify_identity,delivery_and_pending_quotes=quote,
                           old_mark_verified=basis,old_adjustment_ratio=float(mark.adj_close/mark.close) if basis else None,
                           no_factor_overlap=no_factor_overlap,settlement_mode=("FRACTIONAL_SHARES" if new else "CONFIRMED_CASH") if resolved else "STOP_IF_HELD",
                           valuation_mode=("SUCCESSOR_RAW_CLOSE_OR_FIXED_SENSITIVITY" if new else "CASH_RECEIVABLE") if resolved else None,
                           assumption_flags="fractional shares; listing as tradability proxy; zero ordinary trade costs; if cash absent no additional cash assumed" if resolved and new
                           else "cash made available on sourced settlement session; no unverified costs" if resolved else None,
                           resolution_status=RESOLVED if resolved else "UNRESOLVED",unresolved_reason="; ".join(reason),
                           historical_target_count=int(targets.ticker.eq(r.ticker).sum()),
                           prior_held_strategies="|".join(sorted(set(priorhold.loc[priorhold.ticker.eq(r.ticker),"strategy"])))))
    adjustments=[]
    for r in c.itertuples(index=False):
        adjustments.append(dict(event_id=f"ADJ_{r.ticker}_{r.date:%Y%m%d}",event_type="PRICE_ADJUSTMENT_ONLY",old_ticker=r.ticker,
          new_ticker=None,effective_date=r.date,information_available_date=r.evidence_date,source_evidence=r.evidence,
          source_archive=zc,source_member=mc,source_event_type=r.event_type,source_adjustment_factor=r.event_factor,
          settlement_mode="NO_SEPARATE_BOOKING",valuation_mode="FROZEN_ADJUSTED_PRICE",resolution_status="PRICE_ADJUSTMENT_ONLY",
          assumption_flags="no assumed rights exercise; do not double book frozen price adjustment",
          historical_target_count=int(targets.ticker.eq(r.ticker).sum()),
          prior_held_strategies="|".join(sorted(set(priorhold.loc[priorhold.ticker.eq(r.ticker),"strategy"])))))
    audit=pd.DataFrame(audits+adjustments)
    old.need("Mipo and Infracore terms independently admitted",{"010620","042670"}<={a.source for a in actions})
    old.need("Only approved sourced event types post settlements",len(actions)==audit.resolution_status.eq(RESOLVED).sum() and
             not audit.event_id.duplicated().any())
    return audit,actions,blockers


def run_units(out):
    dt=pd.to_datetime(["2025-01-02","2025-01-03","2025-01-06","2025-01-07","2025-01-08"])
    a=Action("A","OLD","NEW",dt[1],dt[2],dt[0],.5,100,.25)
    b=Action("B","NEW","END",dt[2],dt[3],dt[0],2.,40,.5)
    h=Action("C","CASH",None,dt[1],dt[3],dt[0],.8,10,None,11)
    engine=BatchSettlementEngine(100,0,0,{"2025":0},actions=[a,b,h],scenario=SCENARIOS[0])
    engine.positions.update(OLD=3.,NEW=2.,CASH=2.)
    engine.cash=7.
    market=pd.DataFrame({"open":[40.,20.],"adj_open":[80.,40.],"close":[42.,21.],"adj_close":[84.,42.],"tradable":[True,True]},
                        index=["NEW","END"])
    tests=[]
    def ok(name,yes):
        tests.append(dict(test=name,status="PASS" if yes else "FAIL",scope="synthetic"))
    market.attrs["session_date"]=dt[1]
    engine.advance(dt[1],market); engine.advance(dt[1],market)
    engine.mark_close(dt[1],market)
    ok("same-day value, fractional conversion and cash receivable",
       np.isclose(engine.claims["A"].shares,.375) and np.isclose(engine.claims["C"].cash,17.6) and
       np.isclose(engine.daily_records[-1]["nav"],7+2*84+.375*42+17.6))
    ok("no sale, deployable cash or duplicate source",set(engine.positions)=={"NEW"} and len(engine.ledger)==2 and
       engine.cash==7 and all(x["available_cash"]==0 and not x["tradable"] for x in engine.pending_records))
    blocked=False
    try:
        engine.advance(dt[2],market)
    except SettlementUnavailable:
        blocked=True
    ok("future/stale quote stops without mutation",blocked and len(engine.ledger)==2)
    market.attrs["session_date"]=dt[2]
    engine.advance(dt[2],market)
    ok("chain includes existing and delivered fractional units",np.isclose(engine.claims["B"].shares,(2+.375/2)*2*.5)
       and "NEW" not in engine.positions and len(engine.claims)==2)
    market.attrs["session_date"]=dt[3]
    engine.advance(dt[3],market); engine.mark_close(dt[3],market)
    ok("cash settles on source day and merger carries fractional stock",np.isclose(engine.cash,24.6) and
       np.isclose(engine.positions["END"],(2+.375/2)/2) and not engine.claims)
    ok("no stock exchange fee or turnover",not engine.trades and all(x["transaction_cost"]==0 for x in engine.ledger))
    ok("no double valuation in closing NAV",np.isclose(engine.daily_records[-1]["nav"],24.6+engine.positions["END"]*42))
    try:
        Action("BAD","X",None,dt[0],dt[1],dt[2],1,1,None,1)
    except ValueError:
        ok("future decision unavailable at effective time",True)
    else:
        ok("future decision unavailable at effective time",False)
    try:
        BatchSettlementEngine(100,0,0,{},actions=[a,a],scenario=SCENARIOS[0])
    except ValueError:
        ok("duplicate stock conversion rejected",True)
    else:
        ok("duplicate stock conversion rejected",False)
    c85.save(out/"04_settlement_unit_tests.csv",tests)
    old.need("Batch synthetic tests pass",all(x["status"]=="PASS" for x in tests),len(tests))



def replay(days,market,targets,cfg,actions,blockers,scenario):
    results={}; stops=[]
    for base,g in targets.groupby("benchmark",sort=False):
        lookup={day:(r.signal_date.iloc[0],dict(zip(r.ticker,r.target_weight,strict=True)))
                for day,r in g.groupby("execution_date")}
        for mode in ("Gross","Net"):
            name=f"{base}_{mode}"
            gross=mode=="Gross"
            fee=0. if gross else cfg["commission_rate"]
            slip=0. if gross else cfg["slippage_rate"]
            tax={y:0. if gross else v for y,v in cfg["sell_tax_by_year"].items()}
            e=BatchSettlementEngine(cfg["initial_capital"],fee,slip,tax,actions=actions,scenario=scenario)
            stop=None
            for day in days:
                active=[r for r in blockers.get(day,[]) if r[1] in e.positions]
                if active:
                    stops.extend(dict(strategy=name,scenario=scenario,date=day,event_id=key,ticker=ticker,
                                      reason=reason,adjusted_units=e.positions[ticker]) for key,ticker,reason in active)
                    stop=day
                    break
                frame=market[day]
                try:
                    e.advance(day,frame)
                    if day in lookup:
                        signal,target=lookup[day]
                        e.rebalance(day,signal,target,frame)
                    e.mark_close(day,frame)
                except SettlementUnavailable as err:
                    stop=day
                    stops.append(dict(strategy=name,scenario=scenario,date=day,reason=str(err)))
                    break
            n=pd.DataFrame(e.daily_records).set_index("date")
            h=pd.DataFrame(e.holdings_records)
            t=pd.DataFrame(e.trades)
            r=pd.DataFrame(e.rebalance_records)
            l=pd.DataFrame(e.ledger)
            pending=pd.DataFrame(e.pending_records)
            n["transaction_cost"]=n.index.map(t.groupby("date").total_cost.sum()).fillna(0.)
            old.check(f"{scenario} {name}: full OOS",stop is None,stop,"BLOCKED")
            old.need(f"{scenario} {name}: OOS and rebalance dates",
                     n.index.equals(days if stop is None else days[days<stop]) and
                     list(r.execution_date)==[day for day in lookup if day in n.index])
            old.need(f"{scenario} {name}: NAV, holdings, returns and nonnegative cash",
                     np.allclose(n.cash+n.stock_value+n.pending_entitlement_value,n.nav,atol=1e-6,rtol=1e-10) and
                     np.allclose(h.groupby("date").market_value.sum().reindex(n.index,fill_value=0),n.stock_value) and
                     np.allclose(n.nav.pct_change().iloc[1:],n.daily_return.iloc[1:]) and n.cash.ge(-1e-5).all())
            if not pending.empty:
                p=pending.groupby("date").pending_value.sum()
                old.need(f"{scenario} {name}: claims isolated, valued once and matched to source entitlements",
                         not pending.tradable.any() and pending.available_cash.eq(0).all() and
                         np.allclose(p,n.loc[p.index,"pending_entitlement_value"]) and
                         not l.duplicated(["event_id","event"]).any() and
                         l.transaction_cost.eq(0).all() and not
                         h.merge(l.loc[l.event.eq("CREATED"),["source","date"]],
                                 left_on="ticker",right_on="source").eval('date_x >= date_y').any())
            sells=t.side.eq("SELL")
            cashflow=np.where(sells,t.execution_notional-t.commission-t.tax,-t.execution_notional-t.commission)
            corporate=(l.groupby("date").cash_effect.sum().cumsum().reindex(n.index).ffill().fillna(0)
                       if not l.empty else pd.Series(0.,index=n.index))
            cash=t.date.map(corporate).to_numpy()
            old.need(f"{scenario} {name}: cash ledger, statutory model costs and market turnover",
                     np.allclose(cfg["initial_capital"]+cash+np.cumsum(cashflow),t.cash_after_trade,atol=1e-5,rtol=1e-10) and
                     np.allclose(t.execution_notional*fee,t.commission) and
                     np.allclose(np.where(sells,t.execution_notional*t.date.dt.year.astype(str).map(tax),0),t.tax) and
                     np.allclose(t.reference_notional*slip,t.slippage,atol=1e-8) and
                     np.allclose(r.accounting_error,0,atol=1e-5) and
                     np.allclose((r.buy_notional+r.sell_notional)/r.nav_before,r.two_way_turnover))
            results[name]=dict(nav=n,holdings=h,trades=t,logs=r,ledger=l,pending=pending,stopped=stop)
            print(scenario,name,len(n),stop,flush=True)
    return results,stops


def reproduce(out,base,targets):
    names={"nav":"05_benchmark_daily_nav.parquet","holdings":"08_benchmark_holdings.parquet",
           "trades":"07_benchmark_trades.parquet","logs":"11_benchmark_turnover_summary.csv"}
    numeric={"nav":["nav","cash","stock_value","pending_entitlement_value","transaction_cost"],
             "holdings":["adjusted_units","market_value","weight"],
             "trades":["adjusted_units","reference_price","execution_price","total_cost","cash_after_trade"],
             "logs":["nav_before","nav_after","total_cost","two_way_turnover","half_turnover","cash_after"]}
    report=[]
    for key,file in names.items():
        path=PREV/file
        prior=old.csv(path,parse_dates=["execution_date","signal_date"]) if key=="logs" else pd.read_parquet(path)
        date="execution_date" if key=="logs" else "date"
        ids=[date,*(["ticker","side"] if key=="trades" else ["ticker"] if key=="holdings" else ["signal_date"] if key=="logs" else [])]
        for strategy,bundle in base.items():
            ref=prior[prior.strategy.eq(strategy)]
            new=bundle[key].reset_index() if key=="nav" else bundle[key]
            l=bundle["ledger"]
            diff=l.loc[l.source.ne("010620"),"date"].min() if not l.empty else pd.NaT
            if pd.notna(diff):
                ref=ref[ref[date].lt(diff)]
            end=ref[date].max()
            new=new[new[date].le(end)]
            a=ref.sort_values(ids).reset_index(drop=True)
            b=new.sort_values(ids).reset_index(drop=True)
            match=a[ids].equals(b[ids]) and np.allclose(a[numeric[key]],b[numeric[key]],atol=1e-8,rtol=1e-10,equal_nan=True)
            report.append(dict(strategy=strategy,dataset=key,cutoff=end,excluded_from=diff,prior_rows=len(a),replay_rows=len(b),
                               scope="FULL_OOS" if strategy.startswith("KOSDAQ150") else "BEFORE_FIRST_NEW_ACTION",
                               match=bool(match),max_abs=float(np.max(np.abs(a[numeric[key]].to_numpy()-b[numeric[key]].to_numpy()),initial=0)) if len(a)==len(b) else None))
    lprev=pd.read_parquet(PREV/"03_corporate_action_ledger.parquet").query("scenario == 'SUCCESSOR_CLOSE'")
    prior_claim=pd.read_parquet(PREV/"04_pending_entitlement_daily.parquet").query("scenario == 'SUCCESSOR_CLOSE'")
    for name,b in base.items():
        l=b["ledger"]
        oldl=lprev[lprev.strategy.eq(name)].sort_values("date")
        if oldl.empty:
            continue
        new=l[l.source.eq("010620")].sort_values("date")
        money=["entitlement_shares","old_adjusted_units","new_adjusted_units","successor_units_after","cash_effect","transaction_cost"]
        match=len(new)==len(oldl)==2 and new.date.tolist()==oldl.date.tolist() and np.allclose(new[money],oldl[money],equal_nan=True)
        report.append(dict(strategy=name,dataset="MIPO_LEDGER",scope="EXACT_DATES_AND_QUANTITIES",match=bool(match),prior_rows=len(oldl),replay_rows=len(new)))
        a=prior_claim[prior_claim.strategy.eq(name)].sort_values("date")
        p=b["pending"].loc[lambda p:p.source.eq("010620")].sort_values("date")
        match=a.date.tolist()==p.date.tolist() and np.allclose(a[["pending_value","nav"]],p[["pending_value","nav"]])
        report.append(dict(strategy=name,dataset="MIPO_PENDING",scope="CAPTURED_85C_PENDING_DAYS",match=bool(match),prior_rows=len(a),replay_rows=len(p)))
    exact=old.sha(TARGETS)==old.read(ROOT/"checkpoints/cell85_checkpoint.json")["files"][TARGETS.name]
    report.append(dict(strategy="ALL",dataset="TARGET_WEIGHTS",scope="UNMODIFIED_FROZEN_INPUT",match=exact,prior_rows=len(targets),replay_rows=len(targets)))
    c85.save(out/"16_previous_result_reproduction.csv",report)
    old.need("Prior common window, Mipo ledger and KOSDAQ full OOS reproduced",all(r["match"] for r in report),
             [r for r in report if not r["match"]])
    return report


def sensitivity(base,alt,cfg):
    rows=[]
    for name,a in base.items():
        b=alt[name]
        dates=a["nav"].index.intersection(b["nav"].index)
        x=a["nav"].loc[dates,"nav"]; y=b["nav"].loc[dates,"nav"]
        delta=x-y
        am,bm=(old.metric75(v,cfg["annual_trading_days"]) for v in (x,y))
        ap,bp=a["pending"],b["pending"]
        pair=ap.merge(bp,on=["date","event_id"],suffixes=("_base","_alt")) if not ap.empty and not bp.empty else pd.DataFrame()
        event_delta={} if pair.empty else (pair.pending_value_base-pair.pending_value_alt).abs().groupby(pair.event_id).max().to_dict()
        old.need("Scenario ordinary trades invariant through common valid dates: "+name,
                 a["trades"].loc[a["trades"].date.le(dates.max())].equals(b["trades"].loc[b["trades"].date.le(dates.max())]))
        rows.append(dict(strategy=name,scope="FULL_OOS" if a["stopped"] is None and b["stopped"] is None else "MATCHED_PREFIX_ONLY",
                         start=dates.min(),end=dates.max(),final_nav_difference=float(delta.iloc[-1]),
                         maximum_daily_nav_difference=float(delta.abs().max()),maximum_difference_date=delta.abs().idxmax(),
                         cumulative_return_difference=am["total_return"]-bm["total_return"],
                         sharpe_difference=am["sharpe_ratio"]-bm["sharpe_ratio"],mdd_difference=am["maximum_drawdown"]-bm["maximum_drawdown"],
                         event_maximum_value_differences=__import__("json").dumps(event_delta,ensure_ascii=False)))
    return pd.DataFrame(rows)



def run(out,cp):
    cfg=old.read(old.OOS/"frozen_oos_config.json")
    days,market,_,sources=old.load_market(cfg)
    for day,frame in market.items():
        frame.attrs["session_date"]=day
    target=pd.read_parquet(TARGETS)
    old.need("Frozen targets span 22 scheduled executions and original capital",
             target.execution_date.nunique()==22 and target.execution_date.min()==pd.Timestamp("2025-02-03") and
             len(days)==465 and cfg["initial_capital"]==100000000)
    reg,actions,blockers=registry(days,market,target)
    reg.to_parquet(out/"01_corporate_action_registry.parquet",index=False)
    c85.save(out/"02_corporate_action_source_audit.csv",reg)
    old.dump(out/"03_settlement_assumptions.json",dict(
        validation_mode="RESEARCH_APPROXIMATION",settlement_mode="APPROXIMATE_RESEARCH_SETTLEMENT",
        strict_actual_settlement_verified=False,sources=sources,
        baseline=SCENARIOS[0],sensitivity=SCENARIOS[1],
        acquisition_rules="Recorded fractional stock ratio or confirmed cash; no invented consideration or ordinary trading charges.",
        settlement_information_basis="Source decision filing day; non-session effective day takes its first subsequent session. Stock vendor listing day proxies delivery.",
        cash_and_valuation="Pending daily claim uses current raw close or frozen last actual traded value. Pending assets do not finance trading.",
        limitations="No strict confirmation of actual posting, tax or fractional cash. Price adjustments remain embedded in the frozen marks.",
        unresolved_policy="Stop only exposed strategy, through prior valid valuation. Other strategies continue."))
    run_units(out)
    base,stops=replay(days,market,target,cfg,actions,blockers,SCENARIOS[0])
    prev=reproduce(out,base,target)
    alternative,alt_stops=replay(days,market,target,cfg,actions,blockers,SCENARIOS[1])
    s=sensitivity(base,alternative,cfg)
    liver,pending=c85.pending_tables(base,alternative)
    nav=old.tagged(base,"nav")
    h=old.tagged(base,"holdings")
    ret=nav[["date","strategy","daily_return","cumulative_return"]].copy()
    ret.loc[ret.date.eq(days[0]),"daily_return"]=np.nan
    ai_hold=[]
    for label,stem in zip(old.AI,("oos_equal_weight_holdings","oos_daily_holdings"),strict=True):
        ai_hold.append(pd.read_parquet(old.OOS/f"{stem}.parquet",columns=["date","ticker","weight"]).assign(strategy=label))
    p=pending.loc[pending.scenario.eq(SCENARIOS[0]) & pending.successor.notna(),
                  ["date","strategy","successor","pending_value","nav"]].copy()
    p["weight"]=p.pending_value/p.nav
    grid=pd.concat([nav[["date","strategy"]],*(pd.DataFrame(dict(date=days,strategy=k)) for k in old.AI)])
    allocation=old.exposures(pd.concat([h[["date","strategy","ticker","weight"]],*ai_hold,
        p.rename(columns={"successor":"ticker"})[["date","strategy","ticker","weight"]]],ignore_index=True),grid,days)
    full,perf,period,yearly,regime,costs,compare,aligned,navs=old.performance(base,days,cfg,allocation)
    incomplete=perf.loc[perf.scope.ne("FULL_OOS")]
    matched=compare.loc[compare.scope.ne("FULL_OOS")]
    if not incomplete.empty:
        c85.save(out/"partial_period_performance.csv",incomplete)
        c85.save(out/"matched_prefix_comparison.csv",matched)
    audit_rows=stops+alt_stops
    ledger_ids=set(liver.event_id)
    old.need("Real ledger posts only resolved action IDs",ledger_ids <= {a.event_id for a in actions})
    unresolved=reg.loc[reg.resolution_status.eq("UNRESOLVED"),["event_id","old_ticker","effective_date","delisting_date",
                    "unresolved_reason","historical_target_count","prior_held_strategies"]].copy()
    hits=pd.DataFrame(audit_rows,columns=["strategy","scenario","date","event_id","ticker","reason","adjusted_units"])
    if not hits.empty:
        unresolved=unresolved.merge(hits,on="event_id",how="outer")
    files={"05_corporate_action_ledger.parquet":liver,"06_pending_entitlement_daily.parquet":pending,
           "07_benchmark_daily_nav.parquet":nav,"08_benchmark_daily_returns.parquet":ret,
           "09_benchmark_trades.parquet":old.tagged(base,"trades"),"10_benchmark_holdings.parquet":h,
           "11_benchmark_performance_summary.csv":perf.loc[perf.scope.eq("FULL_OOS")],
           "12_ai_vs_benchmark_comparison.csv":compare.loc[compare.scope.eq("FULL_OOS")],
           "13_benchmark_turnover_summary.csv":old.tagged(base,"logs"),"14_benchmark_transaction_costs.csv":costs,
           "15_settlement_sensitivity.csv":s,"17_unresolved_events.csv":unresolved}
    for file,frame in files.items():
        path=out/file
        if path.suffix==".parquet":
            frame.to_parquet(path,index=False)
            pd.testing.assert_frame_equal(frame.reset_index(drop=True),pd.read_parquet(path),check_exact=True)
        else:
            c85.save(path,frame)
            old.need(f"Reload {file}",len(old.csv(path))==len(frame))
    old.figures(out,perf,period,yearly,allocation,aligned,navs)
    old.need("Nine figures saved",len(list((out/"figures").glob("*.png")))==9)
    old.check("Actual settlement / true intraday availability verified",False,
              "Fractional research model and sourced date proxy; actual fees, booking, fraction disposal unverified.","WARNING")
    old.check("Rights exercise assumptions",False,"88 adjustment candidates retained in frozen adjusted prices; no exercise assumed.","WARNING")
    old.check("Prior AI exposure warnings retained",False,"Cell 85-B three observed AI capital-increase exposures; frozen AI performance retained.","WARNING")
    old.dump(out/"20_dashboard_data_catalog.json",dict(scope="RESEARCH_APPROXIMATION",active_in_dashboard=False,
             prior=old.rel(PREV/"19_dashboard_data_catalog.json"),strategy_completion={n:r["stopped"] is None for n,r in base.items()},
             datasets={n:old.rel(out/n) for n in files},full_and_matched_prefix_separate=True))
    with (out/"21_presentation_notes.md").open("x",encoding="utf-8") as f:
        f.write("# Cell 85-D 일괄 기업행위 연구 정산\n\n"
                "점검 대상은 상장폐지 11건과 수정주가 후보 88건입니다. 확인된 개별 주식교환비율 또는 현금 대가만 적용합니다. "
                "HD현대미포 및 HD현대인프라코어의 소수점 신주는 대기 기간에 비유동 권리로 관리했습니다. "
                "수정주가에 이미 반영된 가격 조정과 기업행위 원장 기록을 구분했습니다.\n\n"
                "기본 시나리오는 존속기업 당일 원종가, 비교 시나리오는 마지막 실제 소멸기업 거래가격 기준 가치 고정입니다. "
                "월별 목표와 일반 체결 규칙을 유지하고 대기 자산을 가용현금에 넣지 않았습니다. "
                "공시 접수일·상장일은 연구의 시점 근거로 사용했으며 실제 계좌 정산과 구분합니다. "
                "AI 성과 차이는 업종·시장 노출, 거래 가능성, 집중도 등의 영향도 포함합니다.\n")
    completed=[n for n,r in base.items() if r["stopped"] is None]
    cols=["benchmark","scope","end","total_return_difference","sharpe_ratio_difference"]
    power=compare.loc[compare.strategy.eq(old.AI[0]),cols].to_dict("records")
    return dict(delistings=int(reg.event_id.str.startswith("DEL").sum()),price_adjustments=int(reg.event_id.str.startswith("ADJ").sum()),
                resolved_registry=int(reg.resolution_status.eq(RESOLVED).sum()),unresolved_registry=int(reg.resolution_status.eq("UNRESOLVED").sum()),
                applied_event_ids=sorted(ledger_ids),preliminary_registry_unresolved=unresolved.to_dict("records"),
                infracore=reg.loc[reg.old_ticker.eq("042670")&reg.event_type.eq("STOCK_MERGER")].iloc[0].to_dict(),
                completed=completed,stopped=stops,alt_stopped=alt_stops,base_last_dates={n:str(r["nav"].index[-1].date()) for n,r in base.items()},
                prior_comparison_rows=len(prev),settlement_rows=len(liver),pending_rows=len(pending),
                full_oos_net={k:r for k,r in full.items() if (k.endswith("_Net") or k=="Mixed_TR_50_50") and r["scope"]=="FULL_OOS"},
                selection_effect=power,sensitivity=s.to_dict("records"))


def json_ready(value):
    import json
    if isinstance(value,dict):
        return {k:json_ready(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_ready(v) for v in value]
    if value is pd.NaT or value is pd.NA or isinstance(value,(float,np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value,np.generic):
        return value.item()
    return value


def main():
    out=BASE/"cell85d"; cp=ROOT/"checkpoints/cell85d_checkpoint.json"; i=1
    while out.exists() or cp.exists():
        i+=1
        out=BASE/f"cell85d_v{i}"; cp=ROOT/f"checkpoints/cell85d_checkpoint_v{i}.json"
    before=verified_baseline()
    out.mkdir(parents=True,exist_ok=False)
    results={}
    try:
        results=run(out,cp)
    except (ValueError,RuntimeError,KeyError,OSError,AssertionError) as exc:
        import traceback
        traceback.print_exc()
        old.check("Execution complete",False,f"{type(exc).__name__}: {exc}")
    after={k:old.sha(ROOT/k) if (ROOT/k).is_file() else None for k in before}
    diff=[k for k in before if before[k]!=after[k]]
    old.check("Protected assets unchanged after execution",not diff,len(before))
    c85.save(out/"18_original_file_integrity.csv",[dict(relative_path=k,before=h,after=after[k],unchanged=h==after[k]) for k,h in before.items()])
    c85.save(out/"19_validation_results.csv",old.CHECKS)
    n={k:Counter(r["status"] for r in old.CHECKS)[k] for k in ("PASS","FAIL","BLOCKED","WARNING")}
    status="FAIL" if n["FAIL"] else "BLOCKED" if n["BLOCKED"] or not results else "CONDITIONAL_ACCEPTANCE"
    results.update(cell="85-D",status=status,settlement_mode="APPROXIMATE_RESEARCH_SETTLEMENT",strict_actual_settlement_verified=False,
                   checks=n,total_checks=len(old.CHECKS),protected_files=len(before),original_files_modified=len(diff),
                   output=old.rel(out),checkpoint=old.rel(cp),next_step="Cell 86 별도 승인 대기")
    old.dump(out/"22_cell85d_summary.json",json_ready(results))
    old.dump(cp,dict(cell="85-D",status=status,checks=n,output=old.rel(out),previous_checkpoint_sha256=old.sha(PCP),
                     sources={old.rel(p):old.sha(p) for p in (MOD,Path(__file__))},
                     files={p.relative_to(out).as_posix():old.sha(p) for p in out.rglob("*") if p.is_file()}))
    print("REGIME AI — CELL 85-D FINAL BENCHMARK SUMMARY")
    for k,v in results.items():
        if k not in ("preliminary_registry_unresolved",):
            print(f"{k}: {v}")
    return 1 if status=="FAIL" else 2 if status=="BLOCKED" else 0


if __name__=="__main__":
    raise SystemExit(main())

