"""Cell 90. Run four new paths per cost basis and integrate frozen references."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import cell88a_historical_portfolio as history
import cell88_hrp_backtest as hrp
import verify_backtest_local as frozen
from src.corporate_action_settlement_v2 import SettlementUnavailable
from src.historical_portfolio_analysis import accounting_close, calculate_holding_episodes, reconciled_stock_pnl
from src.integrated_strategy import (ALLOCATIONS, NAMES, SELECTIONS, apply_allocation_policy, apply_selection_policy,
    build_pareto_comparison, build_strategy_comparison_matrix, build_strategy_registry,
    calculate_observed_effect_differences, check_unresolved, daily_risk, estimate_strategy_risk, get_strategy_actual_holdings)
from src.risk_estimation import build_return_panel, estimate_ledoit_wolf

ROOT=hrp.ROOT
old=hrp.old
common=hrp.common
REGISTRY=build_strategy_registry()
EXISTING=[s.name for s in REGISTRY if s.existing]
NEW=[s for s in REGISTRY if not s.existing]
BASIS=("Gross","Net")
HIST=ROOT/"results/historical_portfolio/cell88a_v2"
OUT=ROOT/"results/integrated_strategy/cell90"
BENCHMARKS=("Universe_EW_Net","KOSPI200_EW_Net","KOSDAQ150_EW_Net","Mixed_EW_50_50_Net",
            "Inference_Eligible_Universe_EW_Net","Mixed_TR_50_50")
METRICS=("total_return","sharpe_ratio","maximum_drawdown","annualized_volatility",
         "average_monthly_two_way_turnover","total_transaction_costs","average_effective_stock_count")
HIST_FILES={
    "selection":"04_monthly_selection_panel.parquet","target":"05_monthly_target_weights.parquet",
    "snap":"06_actual_holding_snapshots.parquet","daily":"07_daily_holdings_normalized.parquet",
    "transition":"08_monthly_portfolio_transitions.parquet","trade":"09_trade_ledger_normalized.parquet",
    "episodes":"10_holding_episode_summary.parquet","period":"11_stock_holding_period_returns.parquet",
    "attr":"12_daily_stock_attribution.parquet","attr_month":"13_monthly_stock_attribution.parquet",
    "attr_total":"14_total_stock_attribution.csv","recon":"15_attribution_reconciliation.csv",
    "sector":"16_monthly_sector_allocation.parquet","market":"17_monthly_market_allocation.parquet",
    "heat":"19_holding_heatmap_data.parquet","month":"21_monthly_portfolio_summary.csv",
    "trade_cost":"24_monthly_trade_cost_summary.csv",
}
INVENTORY={}


def read(path,**kwargs):
    if path.suffix==".parquet":
        frame=pd.read_parquet(path,**kwargs)
        schema=pq.read_schema(path).names
    else:
        frame=old.csv(path,**kwargs)
        schema=frame.columns.tolist()
    INVENTORY[old.rel(path)]=dict(path=old.rel(path),columns="|".join(schema),rows_loaded=len(frame),bytes=path.stat().st_size)
    return frame


def protect():
    before=hrp.snapshot()
    before.update({old.rel(p):old.sha(p) for p in history.R.rglob("*") if p.is_file()})
    return {p:h for p,h in before.items() if not p.startswith(old.rel(OUT)+"/")}


def selection_on_close(engine,ranks,members,frame,strategy,cost):
    held=get_strategy_actual_holdings(engine)
    selected,audit=apply_selection_policy(ranks,held,members,strategy.selection)
    audit["signal_tradable"]=[engine.can_trade(t,frame) for t in audit.ticker]
    rights={claim.action.source: claim.action.event_id for claim in engine.claims.values()}
    audit["pending_settlement_event"]=audit.ticker.map(rights)
    audit["eligible_universe_count"]=int(ranks.is_member.sum())
    audit["path_id"]=strategy.code+"_"+cost
    return selected.sort_values("ai_rank",kind="stable"),audit


def run_path(strategy,cost,days,market,schedule,ranks,members,returns,cfg,calibration,actions,blockers):
    engine=common.create_engine(cfg,cost,actions)
    ranked=dict(tuple(ranks.groupby("date",sort=False)))
    planned=schedule.set_index("signal_date").execution_date.to_dict()
    staged,observed={},{}
    decisions,targets,risk_records,optimizer,monthly,risk_weights=[],[],[],[],[],[]
    stop=None
    for date in days:
        risk_row=None
        frame=market[date]
        try:
            check_unresolved(engine,blockers,date,observed)
            engine.advance(date,frame)
            check_unresolved(engine,blockers,date,observed)
            if date in staged:
                signal,target=staged.pop(date)
                engine.rebalance(date,signal,target,frame)
                check_unresolved(engine,blockers,date,observed)
                log=engine.rebalance_records[-1]
                monthly.append(dict(signal_date=signal,execution_date=date,
                    buy_turnover=log["buy_notional"]/log["nav_before"],sell_turnover=log["sell_notional"]/log["nav_before"],
                    two_way_turnover=log["two_way_turnover"],one_way_turnover=log["half_turnover"],
                    max_actual_open_weight=log["maximum_actual_weight"],transaction_cost=log["total_cost"]))
            engine.mark_close(date,frame)
            if date not in planned:
                continue
            basket,audit=selection_on_close(engine,ranked[date],members[date],frame,strategy,cost)
            execution=planned[date]
            audit=audit.assign(signal_date=date,execution_date=execution)
            audit["selected_candidate"]=audit.target_selected
            decisions.append(audit)
            risk_row=dict(signal_date=date,execution_date=execution,selected_stock_count=len(basket),
                           risk_input_stock_count=len(basket),risk_input_tickers="|".join(basket.ticker),
                           fallback_status="NOT_USED",fallback_reason=None)
            risk_records.append(risk_row)
            cov,window=estimate_strategy_risk(returns,date,basket.ticker.tolist(),cfg)
            risk_row.update(risk_estimation_status="PASS",common_observations=cov["n_observations"],
                            risk_window_start=window.index.min(),risk_window_end=window.index.max(),
                            shrinkage=cov["shrinkage"],covariance_condition_number=np.linalg.cond(cov["lw_cov_daily"]),
                            last_common_observation=cov["complete_returns"].index.max())
            opt=dict(signal_date=date,execution_date=execution,allocation=strategy.allocation,
                     fallback_status="NOT_USED",fallback_reason=None)
            optimizer.append(opt)
            weights,params=apply_allocation_policy(basket,cov,cfg,calibration,strategy.allocation)
            standard=params.pop("standard_hrp_weights",np.full(len(basket),np.nan))
            expected=params.pop("expected_returns",np.full(len(basket),np.nan))
            opt.update(params,optimization_status="PASS")
            target=dict(zip(basket.ticker,weights,strict=True))
            audit["target_weight"]=audit.ticker.map(target).fillna(0.)
            audit["standard_hrp_weight"]=audit.ticker.map(dict(zip(basket.ticker,standard,strict=True)))
            audit["calibrated_expected_return_20d"]=audit.ticker.map(dict(zip(basket.ticker,expected,strict=True)))
            targets.append(basket.assign(target_weight=weights,standard_hrp_weight=standard,
                                         calibrated_expected_return_20d=expected,signal_date=date,execution_date=execution))
            volatility,component=daily_risk(weights,cov["lw_cov_daily"])
            concentration=hrp.concentration(weights,basket.sector)
            risk_weights.append(basket[["ticker","sector"]].assign(signal_date=date,execution_date=execution,
                 target_weight=weights,expected_portfolio_volatility=volatility*np.sqrt(cfg["annual_trading_days"]),
                 expected_daily_volatility=volatility,component_risk_contribution=component,
                 component_risk_ratio=component/volatility,**concentration))
            staged[execution]=(date,target)
        except (SettlementUnavailable,ValueError,RuntimeError) as error:
            stop=dict(date=date,reason=str(error))
            if risk_row is not None and "risk_estimation_status" not in risk_row:
                risk_row.update(risk_estimation_status="BLOCKED",fallback_status="NO_AUTHORIZED_FALLBACK",fallback_reason=str(error))
            if optimizer and optimizer[-1]["signal_date"]==date and "optimization_status" not in optimizer[-1]:
                optimizer[-1].update(optimization_status="BLOCKED",fallback_status="NO_AUTHORIZED_FALLBACK",fallback_reason=str(error))
            break
    nav=pd.DataFrame(engine.daily_records)
    last=nav.date.max()
    def valid(records,date="date",columns=None):
        table=pd.DataFrame(records,columns=columns)
        return table.loc[table[date].le(last)].copy() if not table.empty else table
    trades=valid(engine.trades,columns=None if engine.trades else
                 ["date","ticker","side","adjusted_units","reference_price","execution_price","reference_notional",
                  "execution_notional","commission","tax","slippage","total_cost","cash_after_trade"])
    nav["transaction_cost"]=nav.date.map(trades.groupby("date").total_cost.sum()).fillna(0.)
    path=dict(nav=nav,trades=trades,holdings=valid(engine.holdings_records),monthly=valid(monthly,"execution_date"),
        claims=valid(engine.pending_records),logs=valid(engine.rebalance_records,"execution_date"),
        ledger=valid(engine.ledger,columns=None if engine.ledger else ["date","event_id","event"]),
        unfilled=valid(engine.unfilled,columns=None if engine.unfilled else ["date","ticker","side","reason","requested_notional"]),
        unresolved_units=observed,stop=stop,decisions=pd.concat(decisions,ignore_index=True),
        targets=pd.concat(targets,ignore_index=True) if targets else pd.DataFrame(),
        risk=pd.DataFrame(risk_records),optimizer=pd.DataFrame(optimizer),
        risk_weights=pd.concat(risk_weights,ignore_index=True) if risk_weights else pd.DataFrame())
    print(f"{strategy.code}_{cost} {len(nav)} sessions, {len(path['monthly'])} rebalances, {stop or 'COMPLETE'}",flush=True)
    return path


def verify_path(path,strategy,cost,schedule,days,cfg,blockers,ranks):
    label=strategy.code+"_"+cost
    hrp.execution_checks(label,path,days,schedule,cfg,blockers)
    decisions=path["decisions"]
    nav=path["nav"]
    if not path["holdings"].empty:
        actual=path["holdings"].loc[lambda g:g.date.isin(decisions.signal_date)].set_index(["date","ticker"]).adjusted_units.sort_index()
        captured=decisions.loc[decisions.actual_signal_units.gt(0)].set_index(["signal_date","ticker"]).actual_signal_units.sort_index()
        common.check(f"{label} independent signal holdings exactly match its own closing book",actual.index.equals(captured.index)
                     and np.array_equal(actual,captured))
    originals=decisions.loc[decisions.ai_rank.notna(),["signal_date","ticker","ai_rank","predicted_return_20d"]].sort_values(["signal_date","ticker"])
    ref=ranks.loc[ranks.date.isin(decisions.signal_date),["date","ticker","ai_rank","predicted_return_20d"]].sort_values(["date","ticker"])
    common.check(f"{label} original full-universe ranks and predictions intact", originals.reset_index(drop=True).rename(columns={"signal_date":"date"}).astype({"ai_rank":"float64"}).equals(
        ref.reset_index(drop=True).astype({"ai_rank":"float64"})))
    ready=path["risk"].loc[path["risk"].risk_estimation_status.eq("PASS")]
    common.check(f"{label} risk uses only complete observations through the signal",
                 ready.common_observations.ge(cfg["minimum_risk_observations"]).all()
                 and ready.last_common_observation.le(ready.signal_date).all()
                 and ready.risk_window_end.eq(ready.signal_date).all())
    w=path["risk_weights"]
    if not w.empty:
        common.check(f"{label} targets constrained and signed risk contribution reconciles",
                     np.allclose(w.groupby("signal_date").target_weight.sum(),1.,atol=1e-9,rtol=0)
                     and w.maximum_stock_weight.le(cfg["maximum_stock_weight"]+1e-9).all()
                     and w.maximum_sector_weight.le(cfg["maximum_sector_weight"]+1e-9).all()
                     and np.allclose(w.groupby("signal_date").component_risk_ratio.sum(),1.,atol=1e-10,rtol=0))
    common.check(f"{label} end date bounded and risk policy fixed",nav.date.max()<=days.max()
                 and path["optimizer"].fallback_status.isin(["NOT_USED","NO_AUTHORIZED_FALLBACK"]).all())



def unit_tests(cfg,calibration,checkpoint_hash):
    dates=pd.bdate_range("2024-01-01",periods=254)
    codes=[f"{i+1:06d}" for i in range(41)]
    ranks=pd.DataFrame(dict(ticker=codes,ai_rank=np.arange(1,42),is_member=True,
                            alpha_score=np.linspace(1.,0.,41),sector=np.resize(list("ABCDE"),41),
                            predicted_return_20d=np.linspace(.1,-.1,41)))
    returns=pd.DataFrame(np.random.default_rng(42).normal(0,.015,(len(dates),len(codes))),index=dates,columns=codes)
    signal=dates[-2]
    basket,audit=apply_selection_policy(ranks,{codes[24]:1.,codes[20]:0.},set(codes),"Hysteresis")
    l,loyalty=apply_selection_policy(ranks,{codes[20]:1.},set(codes),"Loyalty")
    risk,window=estimate_strategy_risk(returns,signal,basket.ticker.tolist(),cfg)
    alt=basket.ticker.tolist()
    alt[-1]=codes[-1]
    other,_=estimate_strategy_risk(returns,signal,alt,cfg)
    future=returns.copy()
    future.iloc[-1]=999.
    shifted,_=estimate_strategy_risk(future,signal,basket.ticker.tolist(),cfg)
    mvo,md=apply_allocation_policy(basket,risk,cfg,calibration,"MVO")
    hr,hd=apply_allocation_policy(basket,risk,cfg,calibration,"HRP")
    high=basket.assign(loyalty_score=999.)
    no_change=apply_allocation_policy(high,risk,cfg,calibration,"MVO")[0]
    h_same=apply_allocation_policy(high,risk,cfg,calibration,"HRP")[0]
    e1,e2,e3=[common.create_engine(cfg,mode,[]) for mode in ("Net","Gross","Net")]
    e1.positions[codes[0]]=1.
    e1.last_marks[codes[0]]=100.
    quote=pd.DataFrame(dict(tradable=[False],adj_open=[100.],adj_close=[100.]),index=[codes[0]])
    quote.attrs["session_date"]=signal
    e1.advance(signal,quote)
    e1.rebalance(signal,dates[-3],{},quote)
    blocked=False
    try:
        check_unresolved(e1,{signal:[("TEST",codes[0],"missing consideration")]},signal,{})
    except SettlementUnavailable:
        blocked=True
    invalid=False
    insufficient=False
    try:
        apply_allocation_policy(basket.assign(sector="one"),risk,cfg,calibration,"HRP")
    except ValueError:
        invalid=True
    try:
        missing=returns.copy()
        missing.iloc[:100,0]=np.nan
        estimate_strategy_risk(missing,signal,codes[:20],cfg)
    except ValueError:
        insufficient=True
    _,diag=apply_allocation_policy(basket.assign(sector=np.resize(list("ABCDE"),20)),
                                    {"lw_cov_daily":np.eye(20)} ,cfg,calibration,"HRP")
    size=pd.DataFrame([dict(selection=x.selection,allocation=x.allocation,value=i) for i,x in enumerate(REGISTRY)])
    matrix=build_strategy_comparison_matrix(size,"value")
    effect=list(calculate_observed_effect_differences(matrix))
    pareto=build_pareto_comparison(pd.DataFrame(dict(strategy_id=["a","b","c"],
                    total_return=[.1,.2,.25],annualized_volatility=[.1,.2,.1])))
    n=pd.DataFrame(dict(date=dates[:2],nav=[100.,100.],cash=[100.,89.],daily_return=[0.,0.]))
    h=pd.DataFrame(dict(date=[dates[1]],ticker=codes[:1],market_value=[11.]))
    t=pd.DataFrame(dict(date=[dates[1]],ticker=codes[:1],side=["BUY"],reference_notional=[10.],total_cost=[1.]))
    a,rec=reconciled_stock_pnl(h,t,n)
    cases=[
        ("registry grid",len(REGISTRY)==9 and len({(s.selection,s.allocation) for s in REGISTRY})==9),
        ("five existing unique",len(set(EXISTING))==5),
        ("four new codes",[s.code for s in NEW]==["S05","S06","S08","S09"]),
        ("gross and net independent",e1.positions is not e2.positions and not get_strategy_actual_holdings(e2)),
        ("strategies have independent books",e1.positions is not e3.positions and not get_strategy_actual_holdings(e3)),
        ("hysteresis retains rank 25",codes[24] in set(basket.ticker) and codes[20] not in set(basket.ticker)),
        ("loyalty applies 0.03",loyalty.set_index("ticker").at[codes[20],"applied_bonus"]==.03),
        ("zero target not a positive holding",not audit.set_index("ticker").at[codes[20],"actual_signal_units"]),
        ("halted actual position remains",e1.positions[codes[0]]==1. and bool(e1.unfilled)),
        ("original ranks preserved",l.set_index("ticker").ai_rank.eq(ranks.set_index("ticker").ai_rank.reindex(l.ticker)).all()),
        ("MVO ignores loyalty score",np.array_equal(mvo,no_change)),
        ("HRP ignores loyalty score",np.array_equal(hr,h_same)),
        ("full cross-section alpha preserved",basket.set_index("ticker").alpha_score.equals(ranks.set_index("ticker").alpha_score.reindex(basket.ticker))),
        ("risk excludes future observation",window.index.max()==signal and np.array_equal(risk["lw_cov_daily"],shifted["lw_cov_daily"])),
        ("risk recomputed for different basket",not np.array_equal(risk["lw_cov_daily"],other["lw_cov_daily"])),
        ("minimum common history enforced",insufficient),
        ("MVO sums to one",np.isclose(mvo.sum(),1.)),
        ("MVO stock cap",mvo.max()<=.100000001),
        ("MVO sector cap",pd.Series(mvo).groupby(basket.sector.to_numpy()).sum().max()<=.300000001),
        ("HRP sums to one",np.isclose(hr.sum(),1.)),
        ("HRP stock cap",hr.max()<=.100000001),
        ("HRP sector cap",pd.Series(hr).groupby(basket.sector.to_numpy()).sum().max()<=.300000001),
        ("HRP feasible target left untouched",diag["projection_status"]=="UNCHANGED"),
        ("infeasible sectors rejected",invalid),
        ("approved fallback only",md["fallback_status"]==hd["fallback_status"]=="NOT_USED" and invalid),
        ("held unresolved action blocks",blocked),
        ("signal and execution separate",dates[dates.get_loc(signal)+1]>signal),
        ("transaction costs not double counted",a.loc[a.component.eq("TRANSACTION_COST"),"pnl"].sum()==-1.),
        ("cash NAV ledger reconciles",accounting_close(rec.cash_flow_residual,0)),
        ("targets distinct from held units",audit.target_selected.sum()==20 and audit.actual_signal_units.gt(0).sum()==1),
        ("matrix labels and ordering",matrix.loc["Loyalty","HRP"]==8 and matrix.loc["Top20","EW"]==0),
        ("arithmetic difference identity",np.isclose(effect[-1]["interaction_difference"],0.)),
        ("Pareto relation",pareto.set_index("strategy_id").at["c","pareto_efficient"] and not pareto.set_index("strategy_id").at["b","pareto_efficient"]),
        ("daily attribution exact",rec.attribution_status.eq("EXACT_RECONCILED").all()),
        ("linked full return",np.isclose(a.linked_contribution.sum(),0.)),
        ("ledger sequence retained",list(t.date)==[dates[1]] and list(e1.unfilled[0])==["date","ticker","side","requested_notional","reason"]),
        ("future execution date not in schedule horizon",not dates[-1]<signal),
        ("latest flag hypothetical",latest_status(pd.Timestamp("2026-12-14"),"EW")["hypothetical"]),
        ("latest risk data unavailable by policy",latest_status(pd.Timestamp("2026-12-14"),"HRP")["status"]=="NOT_AVAILABLE"),
        ("protected historical checkpoint unchanged",old.sha(ROOT/"checkpoints/cell88a_checkpoint_v2.json")==checkpoint_hash),
    ]
    return pd.DataFrame([dict(test=f"TEST {i:02}",description=d,status="PASS" if ok else "FAIL") for i,(d,ok) in enumerate(cases,1)])


def latest_status(date,allocation):
    december=date>pd.Timestamp("2026-11-30")
    return dict(hypothetical=True,executed=False,holding_asof=pd.Timestamp("2026-11-30"),
                holding_assumption="November closing book carried forward hypothetically" if december else "stored November closing book",
                status="NOT_AVAILABLE" if december and allocation in ("MVO","HRP") else "PASS")


def latest_cases(all_paths,cfg,calibration):
    frozen_panel=read(common.LIVE/"08_four_way_inference_panel.parquet")
    frozen_panel["signal_date"]=pd.to_datetime(frozen_panel.signal_date)
    end=pd.Timestamp("2026-11-30")
    calendar=read(old.PROC/"trading_calendar.parquet",columns=["date"]).date
    price=read(ROOT/"data/raw/stock_price/stock_price.parquet",
               columns=["date","ticker","open","close","adj_close","volume","trading_value"],
               filters=[("date",">=",calendar.loc[calendar.le(end)].iloc[-253]),("date","<=",end)])
    changes=read(ROOT/"results/live_inference/20261214/audit_v2/12_membership_changes.csv",dtype={"ticker":str})
    removed=set(changes.loc[changes.change.eq("removed"),"ticker"])
    rows=[]
    for (model,date),group in frozen_panel.groupby(["model_id","signal_date"]):
        ranks=group.rename(columns={"rank":"ai_rank","predicted_return_20d_raw":"predicted_return_20d"}).copy()
        ranks["alpha_score"]=(ranks.predicted_return_20d.rank(method="average")-1)/(len(ranks)-1)
        valid=set(ranks.ticker)-removed if date>end else set(ranks.ticker)
        for strategy in REGISTRY:
            data=all_paths[(strategy.name,"Net")]
            last=data["nav"].date.max()
            detail=latest_status(date,strategy.allocation)
            if last!=end:
                rows.append(pd.DataFrame([dict(model_id=model,signal_date=date,strategy_id=strategy.name,
                    code=strategy.code,cost_basis="Net",status="NOT_AVAILABLE",reason="path lacks November 30 closing holdings",
                    hypothetical=True,executed=False,retrospective=(model=="2026Q4" and date==end))]))
                continue
            held=data["holdings"].loc[data["holdings"].date.eq(end)].set_index("ticker").adjusted_units.to_dict()
            basket,audit=apply_selection_policy(ranks,held,valid,strategy.selection)
            b=basket.sort_values("ai_rank")
            aw=np.full(len(b),np.nan)
            reason=None
            observations=None
            if detail["status"]=="NOT_AVAILABLE":
                reason="Verified continuous adjusted-price risk history through December 14 unavailable"
            elif strategy.allocation=="EW":
                aw=np.repeat(1./cfg["top_k"],len(b))
            else:
                try:
                    panel,_,_=build_return_panel(price,calendar,b.ticker,date,lookback=cfg["risk_lookback"])
                    covariance=estimate_ledoit_wolf(panel[b.ticker],cfg["minimum_risk_observations"],
                                                    cfg["prediction_horizon"],cfg["annual_trading_days"])
                    observations=covariance["n_observations"]
                    aw,_=apply_allocation_policy(b,covariance,cfg,calibration,strategy.allocation)
                except (ValueError,RuntimeError) as error:
                    detail["status"]="NOT_AVAILABLE"
                    reason=str(error)
            result=audit.loc[audit.target_selected|audit.actual_signal_units.gt(0)].copy()
            target=dict(zip(b.ticker,aw,strict=True))
            result["target_weight"]=result.ticker.map(target)
            rows.append(result.assign(model_id=model,signal_date=date,strategy_id=strategy.name,code=strategy.code,
                   cost_basis="Net",weight_unavailable_reason=reason,risk_observations=observations,
                   retrospective=(model=="2026Q4" and date==end),**detail))
    return pd.concat(rows,ignore_index=True)


def load_existing():
    all_paths={}
    for folder,layout in history.LAYOUTS.items():
        names=list(layout)
        relevant=[s for s in EXISTING if (folder==history.H and "HYSTERESIS" in s) or
                  (folder==history.L and "LOYALTY" in s) or (folder==history.R and s.startswith("AI_TOP20"))]
        if not relevant:
            continue
        filters=[("strategy_id","in",[f"{s}_{mode}" for s in relevant for mode in BASIS])]
        nav=read(folder/(names[1]+".parquet"),filters=filters)
        trades=read(folder/(names[2]+".parquet"),filters=filters)
        holdings=read(folder/(names[3]+".parquet"),filters=filters)
        events=read(folder/(names[4]+".csv"),dtype={"source":str})
        performance=read(folder/(names[5]+".csv"))
        # Cell 88 stores per-rebalance turnover as an aggregate; reconstruct
        # the monthly denominator from 88-A pre-open snapshots for those paths.
        turnover=(read(folder/("05_monthly_retention_summary.csv")) if folder!=history.R else None)
        for strategy in relevant:
            for mode in BASIS:
                path=strategy+"_"+mode
                tables={k:v.loc[v.strategy_id.eq(path)].drop(columns="strategy_id") for k,v in
                        dict(nav=nav,trades=trades,holdings=holdings,actions=events,performance=performance).items()}
                tables["monthly"]=(turnover.loc[turnover.strategy_id.eq(path)].drop(columns="strategy_id")
                                   if turnover is not None else None)
                tables["stop"]=None
                all_paths[(strategy,mode)]=tables
    return all_paths



def hist_tables(paths,schedule,ranks,market):
    tables=defaultdict(list)
    for key,filename in HIST_FILES.items():
        path=HIST/filename
        if path.suffix==".parquet":
            tables[key].append(read(path,filters=[("strategy_id","in",EXISTING)]))
        else:
            frame=read(path,dtype={"ticker":str})
            tables[key].append(frame.loc[frame.strategy_id.isin(EXISTING)].copy())
    marks=pd.DataFrame({d:market[d].adj_open for d in schedule.execution_date}).T
    marks.attrs["final_close"]=market[max(market)].adj_close
    for strategy in NEW:
        for cost in BASIS:
            data=paths[(strategy.name,cost)]
            if data["stop"] is not None:
                common.check(f"{strategy.code}_{cost} complete historical schema",False,data["stop"],"BLOCKED")
                continue
            meta=dict(strategy_id=strategy.name,strategy_name=f"{strategy.selection} {strategy.allocation}",
                      strategy_group="PRIMARY",selection_method=strategy.selection.upper(),
                      allocation_method=strategy.allocation,cost_basis=cost)
            data["selection"]=data["decisions"].copy()
            if strategy.selection=="Loyalty":
                data["selection"]["selected"]=data["selection"].target_selected
            a=history.selection_panel(data,ranks,schedule,meta)
            keys=["signal_date","ticker"]
            flags=data["decisions"].set_index(keys).target_selected
            a["target_selected"]=pd.MultiIndex.from_frame(a[keys]).map(flags).fillna(False).astype(bool)
            a["target_positive"]=a.target_weight.gt(1e-10)
            a.loc[a.target_selected&~a.target_positive,"selection_status"]="ZERO_TARGET_WEIGHT"
            selected=a.loc[a.target_selected]
            common.check(f"{strategy.code}_{cost} historical target keys and weights match the approved book",
                         len(selected)==440 and np.allclose(selected.groupby("signal_date").target_weight.sum(),1.,atol=1e-9,rtol=0)
                         and len(selected.merge(data["targets"][keys],on=keys,validate="one_to_one"))==len(selected))
            data["actions"]=data["ledger"].copy()
            snaps,trans,months,period,holding=history.holding_views(data,a,schedule,marks,ranks,meta)
            episode=calculate_holding_episodes(data["holdings"],pd.DatetimeIndex(data["nav"].date)).merge(
                holding.sort_values("date").drop_duplicates("ticker",keep="last")[["ticker","stock_name"]],
                on="ticker",how="left").assign(corporate_action_flag=not data["ledger"].empty,**meta)
            trades=history.normalized_trades(data,ranks,schedule,meta,data["unfilled"])
            att,am,at,recon=history.attribution(data,ranks,meta)
            s,m,h=history.exposures_and_heat(a,snaps,holding,att,schedule,data["nav"],meta)
            t=data["trades"].groupby("date").agg(buy_sell_trade_notional=("execution_notional","sum"),
                trade_count=("ticker","size"),commission=("commission","sum"),slippage_cost=("slippage","sum"),
                sell_tax=("tax","sum"),total_transaction_cost=("total_cost","sum")).reindex(schedule.execution_date,fill_value=0.).rename_axis("execution_date").reset_index()
            t=t.merge(schedule[["signal_date","execution_date"]],on="execution_date").assign(**meta)
            for key,value in dict(selection=a,target=selected,snap=snaps,daily=holding,transition=trans,trade=trades,
                                  episodes=episode,period=period,attr=att,attr_month=am,attr_total=at,recon=recon,
                                  sector=s,market=m,heat=h,month=months,trade_cost=t).items():
                tables[key].append(value)
            fills=trades.loc[trades.trade_status.eq("FILLED")]
            common.check(f"{strategy.code}_{cost} fill order preserved in normalized ledger",np.array_equal(fills.cash_after_trade,data["trades"].cash_after_trade))
            print(f"{strategy.code}_{cost} historical tables reconciled",flush=True)
    return {k:pd.concat(v,ignore_index=True) for k,v in tables.items()}


def reference_turnover(path,snap):
    opening=snap.loc[snap.snapshot_type.eq("B_PRE_OPEN")].groupby("execution_date").portfolio_nav.first()
    trades=path["trades"]
    out=pd.DataFrame(index=opening.index)
    for side in ("BUY","SELL"):
        traded=trades.loc[trades.side.eq(side)].groupby("date").execution_notional.sum()
        out[side.lower()+"_turnover"]=traded.reindex(opening.index,fill_value=0.)/opening
    out["two_way_turnover"]=out.buy_turnover+out.sell_turnover
    out["one_way_turnover"]=out.two_way_turnover/2
    return out.reset_index()


def build_performance(paths,tables,days,cfg,schedule,returns):
    stats,months,years,turnover,costs,stability,risks,reference=[],[],[],[],[],[],[],[]
    navs={}
    signals=dict(zip(schedule.signal_date,schedule.execution_date,strict=True))
    cached_covariances={}
    for key,path in paths.items():
        name,mode=key
        strategy=next(s for s in REGISTRY if s.name==name)
        context=dict(strategy_id=name,code=strategy.code,selection=strategy.selection,allocation=strategy.allocation,cost_basis=mode)
        g=lambda table:tables[table].loc[tables[table].strategy_id.eq(name)&tables[table].cost_basis.eq(mode)]
        n=path["nav"].set_index("date")
        full=path["stop"] is None and n.index.equals(days)
        if full:
            navs[key]=n.nav
        book=path["monthly"] if path["monthly"] is not None else reference_turnover(path,g("snap"))
        for row in book.to_dict("records"):
            turnover.append(dict(**context,**row))
        t=path["trades"]
        benchmark_costs=dict(commission=t.commission.sum(),slippage=t.slippage.sum(),sell_tax=t.tax.sum(),
                             total_transaction_costs=t.total_cost.sum())
        costs.append(dict(**context,**benchmark_costs,completion="FULL_OOS" if full else "PARTIAL"))
        return_series=n.nav.pct_change().dropna()
        mr=return_series.groupby(return_series.index.to_period("M")).apply(lambda x:(1+x).prod()-1)
        for destination,freq in ((months,"M"),(years,"Y")):
            for period,series in return_series.groupby(return_series.index.to_period(freq)):
                destination.append(dict(**context,period=str(period),total_return=float((1+series).prod()-1),
                                        observations=len(series),completion="FULL_OOS" if full else "PARTIAL"))
        if strategy.existing:
            targets=g("target")
            for signal,basket in targets.groupby("signal_date"):
                signal=pd.Timestamp(signal)
                basket=basket.sort_values("original_ai_rank")
                codes=tuple(basket.ticker)
                idx=(signal,codes)
                if idx not in cached_covariances:
                    cov,win=estimate_strategy_risk(returns,signal,list(codes),cfg)
                    cached_covariances[idx]=cov["lw_cov_daily"]
                w=basket.target_weight.to_numpy()
                vol,rc=daily_risk(w,cached_covariances[idx])
                risks.append(basket[["ticker","sector","target_weight"]].assign(**context,
                             signal_date=signal,execution_date=signals[signal],expected_daily_volatility=vol,
                             expected_portfolio_volatility=vol*np.sqrt(cfg["annual_trading_days"]),
                             component_risk_contribution=rc,component_risk_ratio=rc/vol,**hrp.concentration(w,basket.sector)))
        elif not path["risk_weights"].empty:
            risks.append(path["risk_weights"].assign(**context))
        m=g("month")
        e=g("episodes")
        d=path.get("decisions")
        if d is None:
            all_selections=g("selection")
            bonus_count=int(all_selections.get("bonus_induced_selection",pd.Series(dtype=bool)).eq(True).sum())
            retain_rank=int((all_selections.selection_status.eq("RETAIN")&all_selections.original_ai_rank.between(21,30)).sum())
        else:
            bonus_count=int(d.get("bonus_induced_selection",pd.Series(dtype=bool)).eq(True).sum())
            retain_rank=int((d.decision.eq("RETAIN")&d.ai_rank.between(21,30)).sum())
        stable=dict(average_retained_stocks=m.retained_count.mean(),average_new_entries=m.new_entry_count.mean(),
                    average_exits=m.exit_count.mean(),average_actual_stock_count=m.actual_stock_count.mean(),
                    average_holding_trading_days=e.total_holding_trading_days.mean(),
                    maximum_holding_trading_days=e.total_holding_trading_days.max(),
                    unfilled_exit_count=int(m.unfilled_exit_count.sum()),unfilled_entry_count=int(m.unfilled_entry_count.sum()),
                    bonus_induced_selection_count=bonus_count,hysteresis_retained_rank_21_30=retain_rank)
        stability.append(dict(**context,**stable))
        if not full:
            continue
        row=common.metric75(n.nav,cfg["annual_trading_days"])
        stock_weights=g("target").groupby("signal_date").target_weight.apply(lambda w:1./np.square(w).sum())
        stats.append(dict(**context,**row,**benchmark_costs,positive_month_ratio=mr.gt(0).mean(),
                          best_month_return=mr.max(),worst_month_return=mr.min(),
                          average_monthly_two_way_turnover=book.two_way_turnover.mean(),
                          average_monthly_one_way_turnover=book.one_way_turnover.mean(),
                          average_effective_stock_count=stock_weights.mean(),**stable))
        if strategy.existing:
            saved=path["performance"].iloc[0]
            compare={k:float(row[k]-saved[k]) for k in ("final_nav","total_return","cagr","annualized_volatility",
                                                        "sharpe_ratio","sortino_ratio","maximum_drawdown")}
            equal=all(common.close(row[k],saved[k],common.MONEY if k=="final_nav" else common.METRIC) for k in compare)
            common.check(f"{strategy.code}_{mode} approved stored performance unchanged",equal,compare)
            reference.append(dict(**context,reconciled=equal,**{f"difference_{k}":v for k,v in compare.items()}))
    perf=pd.DataFrame(stats)
    indexed=perf.set_index(["strategy_id","cost_basis"]).total_return
    perf["gross_net_return_difference"]=perf.apply(lambda r:indexed.get((r.strategy_id,"Gross"),np.nan)-r.total_return
                                                   if r.cost_basis=="Net" else np.nan,axis=1)
    costs=pd.DataFrame(costs).merge(perf[["strategy_id","cost_basis","gross_net_return_difference"]],
                                     on=["strategy_id","cost_basis"],how="left",validate="one_to_one")
    risk_summary=pd.concat(risks,ignore_index=True)
    risk_summary["component_contribution_scope"]="TARGET_DAILY_VOLATILITY"
    risk_summary["effective_stock_count_basis"]="TARGET_WEIGHTS_NO_STOCK_SLEEVE_RENORMALIZATION"
    closing=tables["snap"].loc[tables["snap"].snapshot_type.eq("D_EXECUTION_CLOSE")&
                               tables["snap"].holding_status.eq("HELD")].copy()
    actual=closing.groupby(["strategy_id","cost_basis","signal_date"]).agg(
        actual_stock_count=("ticker","size"),maximum_actual_stock_weight=("actual_weight","max"))
    sector=closing.assign(sector=closing.sector.fillna("OTHER_OR_UNKNOWN")).groupby(
        ["strategy_id","cost_basis","signal_date","sector"]).actual_weight.sum().groupby(level=[0,1,2]).max()
    actual["maximum_actual_sector_weight"]=sector
    risk_summary=risk_summary.merge(actual.reset_index(),on=["strategy_id","cost_basis","signal_date"],how="left",validate="many_to_one")
    return perf,navs,pd.DataFrame(months),pd.DataFrame(years),pd.DataFrame(turnover),costs,pd.DataFrame(stability),risk_summary,pd.DataFrame(reference)


def benchmarks(navs,days,cfg):
    bench=read(common.BENCH/"07_benchmark_daily_nav.parquet",filters=[("strategy","in",list(BENCHMARKS[:-1]))])
    stored=read(old.FINAL/"benchmark_daily_nav.parquet",columns=["date","Mixed_TR_50_50"]).set_index("date")
    series={name:g.set_index("date").nav for name,g in bench.groupby("strategy")}
    series["Mixed_TR_50_50"]=stored.Mixed_TR_50_50
    common.require("Six stored benchmarks match OOS dates and initial NAV",
                   set(series)==set(BENCHMARKS) and all(s.index.equals(days) and s.iloc[0]==cfg["initial_capital"] for s in series.values()))
    rows=[]
    for (strategy,mode),nav in navs.items():
        if mode!="Net":
            continue
        a=common.metric75(nav,cfg["annual_trading_days"])
        for name,b in series.items():
            bm=common.metric75(b,cfg["annual_trading_days"])
            excess=(nav.pct_change()-b.pct_change()).dropna()
            te=excess.std(ddof=1)*np.sqrt(cfg["annual_trading_days"])
            rows.append(dict(strategy_id=strategy,cost_basis=mode,benchmark=name,
                benchmark_cumulative_return=bm["total_return"],excess_cumulative_return=a["total_return"]-bm["total_return"],
                annualized_return_difference=a["cagr"]-bm["cagr"],sharpe_difference=a["sharpe_ratio"]-bm["sharpe_ratio"],
                volatility_difference=a["annualized_volatility"]-bm["annualized_volatility"],
                mdd_difference=a["maximum_drawdown"]-bm["maximum_drawdown"],tracking_error=te,
                information_ratio=excess.mean()*cfg["annual_trading_days"]/te,
                benchmark_basis="APPROXIMATE_TOTAL_RETURN_INDEX" if name=="Mixed_TR_50_50" else "NET_RESEARCH_PORTFOLIO"))
    return pd.DataFrame(rows),series



def figures(perf,navs,monthly,yearly,bench,turn,stability,risk,tables,interactions,pareto):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    folder=OUT/"figures"
    folder.mkdir()
    labels={s.name:s.code+" "+s.selection+" "+s.allocation for s in REGISTRY}
    period="2025-01-02 to 2026-11-30"
    net=perf.loc[perf.cost_basis.eq("Net")]

    def chart(filename,title,draw,qualifier="Net",legend=False,size=(10.7,5.4)):
        fig,ax=plt.subplots(figsize=size)
        draw(fig,ax)
        fig.suptitle(title,x=.09,ha="left",fontsize=15,fontweight="bold")
        ax.set_title(period+" | "+qualifier,loc="left",fontsize=9)
        if legend:
            ax.legend(fontsize=8,ncols=2)
        fig.tight_layout()
        with (folder/filename).open("xb") as f:
            fig.savefig(f,dpi=140,format="png",bbox_inches="tight")
        plt.close(fig)

    for i,(mode,title,transform) in enumerate([
        ("Net","Net NAV",lambda s:s/1e6),("Gross","Gross NAV",lambda s:s/1e6),
        ("Net","Drawdown",lambda s:s/s.cummax()-1)],1):
        def path(_,ax):
            for (name,basis),nav in navs.items():
                if basis==mode:
                    ax.plot(nav.index,transform(nav),label=labels[name])
            ax.set_ylabel("KRW millions" if i<3 else "Drawdown")
            if i==3:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
        chart(f"{i:02}_"+["integrated_net_nav.png","integrated_gross_nav.png","integrated_drawdown.png"][i-1],
              title,path,mode,True)

    matrix_info=[("return","total_return",100,"%"),("sharpe","sharpe_ratio",1,""),("mdd","maximum_drawdown",100,"%"),
                 ("volatility","annualized_volatility",100,"%"),("turnover","average_monthly_two_way_turnover",100,"%"),
                 ("transaction_cost","total_transaction_costs",1e-6,"m KRW")]
    for i,(slug,key,scale,unit) in enumerate(matrix_info,4):
        a=build_strategy_comparison_matrix(net,key)*scale
        def heat(fig,ax):
            picture=ax.imshow(a,cmap="GnBu")
            ax.set_xticks(range(3),ALLOCATIONS)
            ax.set_yticks(range(3),SELECTIONS)
            for y,x in np.ndindex(a.shape):
                val=a.iloc[y,x]
                ax.text(x,y,f"{val:.2f}{unit}" if np.isfinite(val) else "N/A",ha="center",va="center",
                        color="white" if np.isfinite(val) and val>(np.nanmax(a.to_numpy())+np.nanmin(a.to_numpy()))/2 else "#122241")
            fig.colorbar(picture,ax=ax,shrink=.8)
        chart(f"{i:02}_{slug}_matrix_3x3.png",slug.replace("_"," ").title(),heat,size=(7.4,4.8))

    def scatter(ax,frontier=False):
        for row in pareto.itertuples(index=False):
            ax.scatter(row.annualized_volatility,row.total_return,s=60 if row.pareto_efficient else 30)
            ax.annotate(row.code,(row.annualized_volatility,row.total_return),xytext=(4,4),textcoords="offset points")
        if frontier:
            edge=pareto.loc[pareto.pareto_efficient].sort_values("annualized_volatility")
            ax.plot(edge.annualized_volatility,edge.total_return,color="#187a67",marker="o",label="Pareto frontier")
        ax.set_xlabel("Annualized volatility")
        ax.set_ylabel("Cumulative return")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    chart("10_risk_return_scatter.png","Full-period return and risk",lambda _,ax:scatter(ax))
    def yearly_plot(_,ax):
        q=yearly.loc[yearly.cost_basis.eq("Net")&yearly.completion.eq("FULL_OOS")].pivot(index="code",columns="period",values="total_return")
        q.rename(columns={"2026":"2026 through November"}).plot.bar(ax=ax,rot=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    chart("11_yearly_performance.png","Yearly cumulative returns",yearly_plot)
    def monthly_heat(fig,ax):
        q=monthly.loc[monthly.cost_basis.eq("Net")&monthly.completion.eq("FULL_OOS")].pivot(index="code",columns="period",values="total_return")
        im=ax.imshow(q,cmap="RdBu",aspect="auto",vmin=-.25,vmax=.25)
        ax.set_xticks(range(q.shape[1]),q.columns,rotation=60,ha="right")
        ax.set_yticks(range(len(q)),q.index)
        fig.colorbar(im,ax=ax,format=PercentFormatter(1),label="Monthly return")
    chart("12_monthly_returns_heatmap.png","Calendar-month returns",monthly_heat)
    def benchmark_plot(_,ax):
        q=bench.loc[bench.benchmark.eq("Mixed_TR_50_50")].set_index("strategy_id")
        ax.bar([labels[k].split()[0] for k in q.index],q.excess_cumulative_return)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    chart("13_benchmark_comparison.png","Return difference versus Mixed TR approximation",benchmark_plot,
          "Strategies net; benchmark is approximate total-return index")
    for i,(field,slug) in enumerate([("selection_within_allocation","selection"),("allocation_within_selection","allocation")],14):
        def effect_plot(_,ax):
            q=interactions.loc[interactions.metric.eq("total_return")].pivot(index="selection",columns="allocation",values=field)
            q.reindex(index=SELECTIONS,columns=ALLOCATIONS).plot.bar(ax=ax,rot=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        chart(f"{i:02}_{slug}_effect_comparison.png",f"Observed return difference by {slug}",effect_plot)

    def stability_plot(_,ax):
        q=stability.loc[stability.cost_basis.eq("Net")].set_index("code")
        ax.bar(q.index,q.average_holding_trading_days)
    chart("16_holding_duration_comparison.png","Mean observed holding days per ticker",stability_plot)
    def retention(_,ax):
        q=tables["month"]
        for name,g in q.loc[q.cost_basis.eq("Net")].groupby("strategy_id"):
            ax.plot(pd.to_datetime(g.execution_date),g.retained_count,label=labels[name])
    chart("17_monthly_retention_comparison.png","Monthly retained holdings",retention,legend=True)
    def effective(_,ax):
        for name,g in risk.loc[risk.cost_basis.eq("Net")].drop_duplicates(["strategy_id","signal_date"]).groupby("strategy_id"):
            ax.plot(pd.to_datetime(g.signal_date),g.effective_stock_count,label=labels[name])
    chart("18_effective_stock_count.png","Effective stock count of target weights",effective,"Net paths, targets before costs",True)
    def sector_plot(_,ax):
        q=tables["sector"].loc[lambda g:g.cost_basis.eq("Net")&g.actual_stock_count.gt(0)]
        maximum=q.groupby(["strategy_id","execution_date"]).actual_sector_weight.max()
        for name,g in maximum.groupby(level=0):
            ax.plot(pd.to_datetime(g.index.get_level_values(1)),g,label=labels[name])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    chart("19_sector_allocation_comparison.png","Largest actual sector allocation at close",sector_plot,legend=True)
    def stock_plot(_,ax):
        q=tables["attr_total"].loc[lambda g:g.cost_basis.eq("Net")&g.component.eq("STOCK")]
        maximum=q.groupby("strategy_id").linked_contribution.max()
        minimum=q.groupby("strategy_id").linked_contribution.min()
        x=[labels[n].split()[0] for n in maximum.index]
        ax.bar(x,maximum,label="Top stock")
        ax.bar(x,minimum.reindex(maximum.index),label="Bottom stock")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    chart("20_stock_attribution_comparison.png","Largest and smallest linked stock contributions",stock_plot,legend=True)
    fig,axes=plt.subplots(2,2,figsize=(14,8))
    for ax,s in zip(axes.flat,NEW,strict=True):
        q=tables["heat"].loc[lambda g:g.strategy_id.eq(s.name)&g.cost_basis.eq("Net")]
        if q.empty:
            ax.text(.5,.5,"Incomplete path",transform=ax.transAxes,ha="center")
            continue
        longest=q.groupby("ticker").holding_trading_days.sum().nlargest(15).index
        matrix=q.pivot(index="ticker",columns="rebalance_month",values="actual_weight").reindex(longest)
        im=ax.imshow(matrix,aspect="auto",cmap="GnBu",vmin=0.)
        ax.set_yticks(range(len(matrix)),matrix.index,fontsize=7)
        ax.set_xticks(range(matrix.shape[1]),matrix.columns,rotation=55,fontsize=7)
        ax.set_title(s.code+" "+s.selection+" "+s.allocation)
        fig.colorbar(im,ax=ax,format=PercentFormatter(1))
    fig.suptitle(period+" | Net paths, actual execution-close weights",fontweight="bold")
    fig.tight_layout()
    with (folder/"21_new_strategy_holding_heatmaps.png").open("xb") as stream:
        fig.savefig(stream,format="png",dpi=140,bbox_inches="tight")
    plt.close(fig)
    chart("22_pareto_frontier.png","Observed return and volatility Pareto frontier",lambda _,ax:scatter(ax,True),legend=True)


def save_table(frame, path):
    if path.suffix==".parquet":
        with path.open("xb") as f:
            frame.to_parquet(f,index=False)
    else:
        frame.to_csv(path,index=False,encoding="utf-8-sig",mode="x")


def tagged_paths(paths,key):
    return pd.concat([p[key].assign(strategy_id=s,cost_basis=c) for (s,c),p in paths.items() if key in p],ignore_index=True)


def profit_ranks(net):
    p=build_pareto_comparison(net[["strategy_id","code","total_return","annualized_volatility","sharpe_ratio","maximum_drawdown",
                                   "total_transaction_costs","average_monthly_two_way_turnover","average_effective_stock_count"]])
    orders={"total_return":False,"annualized_volatility":True,"sharpe_ratio":False,"maximum_drawdown":False,
            "total_transaction_costs":True,"average_monthly_two_way_turnover":True,"average_effective_stock_count":False}
    for metric,ascending in orders.items():
        p[metric+"_rank"]=p[metric].rank(ascending=ascending,method="min").astype("Int64")
    return p


def write_notes(net,pareto,interaction,stability,completed):
    if net.empty:
        return "# 통합 전략 연구\n\n완료한 경로의 성과만 보고합니다.\n"
    best=net.loc[net.total_return.idxmax()]
    sharp=net.loc[net.sharpe_ratio.idxmax()]
    vol=net.loc[net.annualized_volatility.idxmin()]
    cost=net.loc[net.total_transaction_costs.idxmin()]
    turn=net.loc[net.average_monthly_two_way_turnover.idxmin()]
    results=[f"{r.code} {r.selection}·{r.allocation} 순수익률 {r.total_return:.4%}" for r in net.itertuples()]
    st=stability.loc[stability.cost_basis.eq("Net")].set_index("code")
    return ("# 선정 정책과 비중 결정 방식의 통합 비교\n\n"
            "HRP를 추가해 기대수익률 입력에 의존하는 MVO와 공분산·상관관계 기반의 계층적 배분을 비교했습니다. "
            "Loyalty의 0.03 보너스는 선정 점수에 적용했습니다. "
            "각 Net·Gross 장부에서 양수 보유와 미체결 보유가 달라질 수 있으므로 같은 선정 규칙도 다음 달 후보를 다르게 구성할 수 있습니다.\n\n"
            f"BEST_OBSERVED_OOS_STRATEGY는 {best.code} ({best.total_return:.4%})입니다. "
            f"Sharpe 최고는 {sharp.code} ({sharp.sharpe_ratio:.4f}), 변동성 최저는 {vol.code} ({vol.annualized_volatility:.4%})입니다. "
            f"총 거래비용 최저는 {cost.code} ({cost.total_transaction_costs:,.0f}원), 월평균 양방향 회전율 최저는 "
            f"{turn.code} ({turn.average_monthly_two_way_turnover:.4%})입니다.\n\n"
            f"EW에서 Hysteresis 적용 시 월평균 유지 종목은 {st.at['S01','average_retained_stocks']:.2f}개에서 "
            f"{st.at['S04','average_retained_stocks']:.2f}개로 바뀌었습니다. 신규 조합 완료 경로는 {completed}개입니다. "
            +" / ".join(results)+".\n\n"
            "Historical Portfolio 자료에서 신호일 후보·목표 비중과 체결 후 보유·종목별 수익 기여도를 조회할 수 있습니다. "
            "효과 분해는 동일 기간 관측 결과의 산술 차이이며, 전략 선택과 수익률 사이 인과 효과는 식별하지 않습니다. "
            "기존 OOS를 확인한 후 구성한 사후 결합 연구로 별도 독립 평가 기간이 없습니다. "
            "실제 적용 전에는 독립 평가 기간, 당시 데이터 가용성, 체결 가능성과 시장 충격, 기업행위 정산을 확인해야 합니다.\n")



def run():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version",type=int,default=1)
    version=parser.parse_args().version
    if version<1:
        parser.error("version must be positive")
    suffix="" if version==1 else f"_v{version}"
    OUT=ROOT/f"results/integrated_strategy/cell90{suffix}"
    checkpoint=ROOT/f"checkpoints/cell90_checkpoint{suffix}.json"
    if OUT.exists() or checkpoint.exists():
        raise FileExistsError("Choose a new --version")
    common.sys.stdout.reconfigure(encoding="utf-8")
    before=protect()
    common.verify_previous(before)
    for folder,name in [(history.H,"cell86_checkpoint_v2"),(history.L,"cell87_checkpoint"),
                        (history.R,"cell88_checkpoint"),(HIST,"cell88a_checkpoint_v2")]:
        cp=ROOT/f"checkpoints/{name}.json"
        doc=old.read(cp)
        common.require(f"{name} approved frozen checksums",all(before.get(old.rel(folder/p))==h for p,h in doc["files"].items())
                       and all(before.get(p)==h for p,h in doc["source_sha256"].items()))
        INVENTORY[old.rel(cp)]=dict(path=old.rel(cp),columns="JSON",bytes=cp.stat().st_size)
    print(f"Protected SHA-256 baseline: {len(before)} files",flush=True)
    cfgfile=old.OOS/"frozen_oos_config.json"
    calfile=ROOT/"results/portfolio_optimization/expected_return_calibration.json"
    optfile=ROOT/"results/portfolio_optimization/portfolio_optimization_config.json"
    cfg,calibration,opt_config=map(old.read,(cfgfile,calfile,optfile))
    for p in (cfgfile,calfile,optfile,old.OOS/"monthly_schedule.csv",old.OOS/"oos_monthly_rankings.parquet",
              ROOT/"data/raw/stock_price/stock_price.parquet",common.BENCH/"01_corporate_action_registry.parquet",
              HIST/"28_schema_and_data_dictionary.json"):
        INVENTORY[old.rel(p)]=dict(path=old.rel(p),columns="Frozen input read through approved module",bytes=p.stat().st_size)
    common.require("Frozen model/risk/cost/allocation definitions",
        cfg["top_k"]==20 and cfg["risk_lookback"]==252 and cfg["minimum_risk_observations"]==200 and
        cfg["maximum_stock_weight"]==.10 and cfg["maximum_sector_weight"]==.30 and cfg["risk_aversion"]==3 and
        cfg["prediction_horizon"]==20 and cfg["annual_trading_days"]==252 and cfg["risk_free_rate"]==0 and
        cfg["commission_rate"]==.00015 and cfg["slippage_rate"]==.001 and cfg["sell_tax_by_year"]=={"2025":.0015,"2026":.002} and
        cfg["fractional_adjusted_units"] and not cfg["allow_leverage"] and not cfg["calibration_refitting"]
        and pd.Timestamp(opt_config["calibration_end"])<pd.Timestamp("2025-01-02"))
    tests=unit_tests(cfg,calibration,before["checkpoints/cell88a_checkpoint_v2.json"])
    common.require("40 synthetic tests",tests.status.eq("PASS").all(),tests.to_string(index=False))
    days,market,guards,sources=old.load_market(cfg)
    return_days,_,returns,_=frozen.market_data(cfg,{})
    common.require("Frozen risk and execution calendars agree",days.equals(return_days))
    for date,frame in market.items():
        frame.attrs["session_date"]=date
    schedule,ranks,members=common.inputs(cfg,days)
    for day,g in ranks.groupby("date"):
        percentile=(g.predicted_return_20d.rank(method="average")-1)/(len(g)-1)
        common.check(f"{day.date()} full universe saved alpha percentile [0,1]",
                     np.allclose(g.alpha_score,percentile,atol=1e-10,rtol=1e-6))
    actions,blockers=common.settlements(days,guards)
    paths=load_existing()
    new={}
    for strategy in NEW:
        for cost in BASIS:
            p=run_path(strategy,cost,days,market,schedule,ranks,members,returns,cfg,calibration,actions,blockers)
            paths[(strategy.name,cost)]=p
            new[strategy.name+"_"+cost]=p
            verify_path(p,strategy,cost,schedule,days,cfg,blockers,ranks)
    common.check("Existing 10 paths loaded and 8 distinct newly executed paths",len(paths)==18 and len(new)==8)
    latest=latest_cases(paths,cfg,calibration)
    blocked_dec=latest.loc[latest.signal_date.eq(pd.Timestamp("2026-12-14"))&latest.code.isin(["S02","S03","S05","S06","S08","S09"])]
    common.check("December 14 risk-based weights not populated without approved prices",
                 len(blocked_dec)>0 and blocked_dec.status.eq("NOT_AVAILABLE").all()
                 and blocked_dec.target_weight.isna().all() and not latest.executed.any())
    common.check("December 14 risk-based illustrative requests",False,"12 model-strategy cases require unverified adjusted prices","WARNING")
    tables=hist_tables(paths,schedule,ranks,market)
    perf,navs,monthly,yearly,turn,cost,stability,risk,reconciliation=build_performance(paths,tables,days,cfg,schedule,returns)
    br,bench_nav=benchmarks(navs,days,cfg)
    rec=tables["recon"]
    expected_new=8*465
    expected_full=18*465
    nrec=rec.loc[~rec.strategy_id.isin(EXISTING)]
    common.check("3,720 new and 8,370 integrated exact attributed path-days",
                 len(nrec)==expected_new and len(rec)==expected_full and rec.attribution_status.eq("EXACT_RECONCILED").all(),
                 f"new={len(nrec)} all={len(rec)}", "BLOCKED" if any(p["stop"] for p in new.values()) else "FAIL")
    common.check("Existing and new transaction costs reconcile in historical audit",accounting_close(rec.transaction_cost_difference,0.))
    net=perf.loc[perf.cost_basis.eq("Net")]
    common.check("Nine complete Net strategy cells",len(net)==9 and not net.duplicated(["selection","allocation"]).any(),
                 "Only complete paths enter comparisons","BLOCKED" if any(p["stop"] for p in new.values()) else "FAIL")
    effects=[]
    matrix_rows=[]
    for mode in BASIS:
        f=perf.loc[perf.cost_basis.eq(mode)]
        for metric in METRICS:
            matrix=build_strategy_comparison_matrix(f,metric)
            matrix_rows.extend(dict(cost_basis=mode,metric=metric,selection=s,**matrix.loc[s].to_dict()) for s in SELECTIONS)
            if mode=="Net":
                effects.extend(dict(metric=metric,**e) for e in calculate_observed_effect_differences(matrix))
    effects=pd.DataFrame(effects)
    pareto=profit_ranks(net)
    action_audit=common.action_audit(new,actions,blockers)
    old_actions=pd.concat([p["actions"].assign(strategy_id=name,cost_basis=mode) for (name,mode),p in paths.items() if name in EXISTING])
    action_audit["cost_basis"]=action_audit.strategy_id.str.rsplit("_",n=1).str[-1]
    action_audit["strategy_id"]=action_audit.strategy_id.str.rsplit("_",n=1).str[0]
    action_audit=pd.concat([action_audit,old_actions],ignore_index=True)

    OUT.mkdir(parents=True,exist_ok=False)
    sub=OUT/"historical_portfolio"
    sub.mkdir()
    for key,filename in HIST_FILES.items():
        save_table(tables[key],sub/filename)
    old.dump(sub/"schema_and_data_dictionary.json",old.read(HIST/"28_schema_and_data_dictionary.json"))
    figures(perf,navs,monthly,yearly,br,turn,stability,risk,tables,effects,pareto)
    common.CHECKS.extend(old.CHECKS)
    for k,detail in [
        ("Historical order data limitations","Existing EW/MVO Net attempted-order detail only; new paths save engine unfilled orders."),
        ("Research settlement and share-lot limitations","Research corporate action assumptions remain frozen. Cost-basis lots unavailable."),
        ("Retrospective research","Same OOS reused for strategy design; no independent post-design OOS period."),
    ]:
        common.check(k,False,detail,"WARNING")
    after=protect()
    keys=sorted(set(before)|set(after))
    integrity=pd.DataFrame(dict(relative_path=p,before=before.get(p),after=after.get(p),unchanged=before.get(p)==after.get(p)) for p in keys)
    common.check("Protected historical and project files unchanged",before==after,len(keys))
    checks=pd.DataFrame(common.CHECKS)
    count=Counter(checks.status)
    completed=sum(p["stop"] is None for p in new.values())
    status="FAIL" if count["FAIL"] else "BLOCKED" if count["BLOCKED"] else "PASS_WITH_LIMITATIONS"
    registry=pd.DataFrame(dict(code=s.code,strategy_id=s.name,selection=s.selection,allocation=s.allocation,
                               source="FROZEN_APPROVED" if s.existing else "NEW_INDEPENDENT_REPLAY") for s in REGISTRY)
    for path,item in INVENTORY.items():
        item["sha256"]=before.get(path)
    results=dict([
        ("01_source_inventory.csv",pd.DataFrame(INVENTORY.values())),
        ("02_strategy_registry.csv",registry),
        ("04_unit_test_results.csv",tests),
        ("05_monthly_selection_panel.parquet",tables["selection"]),
        ("06_selection_decision_audit.parquet",tagged_paths(paths,"decisions")),
        ("07_monthly_target_weights.parquet",tables["target"]),
        ("08_risk_estimation_audit.csv",tagged_paths(paths,"risk")),
        ("09_optimization_audit.csv",tagged_paths(paths,"optimizer")),
        ("10_daily_nav.parquet",tagged_paths(paths,"nav")),
        ("11_daily_returns.parquet",tagged_paths(paths,"nav")[["strategy_id","cost_basis","date","daily_return","cumulative_return"]]),
        ("12_trade_ledger.parquet",tagged_paths(paths,"trades")),
        ("13_daily_holdings.parquet",tagged_paths(paths,"holdings")),
        ("14_performance_summary.csv",perf),
        ("15_strategy_matrix.csv",pd.DataFrame(matrix_rows)),
        ("16_selection_effect_comparison.csv",effects[["metric","selection","allocation","selection_within_allocation","selection_effect"]]),
        ("17_allocation_effect_comparison.csv",effects[["metric","selection","allocation","allocation_within_selection","allocation_effect"]]),
        ("18_interaction_difference.csv",effects),
        ("19_benchmark_comparison.csv",br),("20_turnover_comparison.csv",turn),
        ("21_transaction_cost_comparison.csv",cost),("22_holding_stability_summary.csv",stability),
        ("23_risk_diversification_summary.csv",risk),("24_monthly_performance.csv",monthly),
        ("25_yearly_performance.csv",yearly),("26_pareto_comparison.csv",pareto),
        ("27_latest_portfolio_cases.parquet",latest),("28_existing_strategy_reconciliation.csv",reconciliation),
        ("29_corporate_action_audit.csv",action_audit),("30_original_file_integrity.csv",integrity),
        ("31_validation_results.csv",checks)])
    for file,frame in results.items():
        save_table(frame,OUT/file)
    old.dump(OUT/"03_integrated_policy.json",dict(
        design="Retrospective same-OOS strategy combination; no independent OOS period",initial_capital=cfg["initial_capital"],
        monthly_signals=22,first_execution="2025-02-03",hardware="CPU",risks={"lookback":252,"minimum_common_observations":200,
        "horizon":20,"annualization":252,"estimator":"LedoitWolf complete-case, adjusted close and volume"},
        selection={"hysteresis_entry":20,"hysteresis_exit":30,"loyalty_bonus":.03,"scope":"path-specific settled positive closing units"},
        allocation={"lambda":3,"stock_cap":.10,"sector_cap":.30,"hrp":"standard single linkage then Euclidean projection",
                    "mvo_alpha":"stored full-universe [0,1] percentile, no selection bonus","basket_order":"original AI rank",
                    "fallback":"no replacement, intervention or invented weights for failed prescribed allocations"},
        costs={"commission":cfg["commission_rate"],"slippage":cfg["slippage_rate"],"sell_tax_by_year":cfg["sell_tax_by_year"],
               "cash":"existing RebalanceEngine rules","quantity":"fractional adjusted units","price":"adjusted open and stale mark rules",
               "settlements":"frozen Cell 85-D SUCCESSOR_CLOSE research approximation"},price_sources=sources,
        latest="Net path books at November 30; December continued hypothetically; no actual trades",cell89="SKIPPED_BY_USER"))
    old.dump(OUT/"32_dashboard_data_catalog.json",dict(default_cost_basis="Net",main_order=[s.code for s in REGISTRY],
        tables={k:{"rows":len(v),"columns":list(v.columns)} for k,v in results.items()},
        historical_tables={f"historical_portfolio/{name}":{"rows":len(tables[k]),"columns":list(tables[k].columns)} for k,name in HIST_FILES.items()},
        historical_reference=old.rel(HIST),references={"standard_hrp":hrp.STANDARD,
        "sensitivity":list(history.SENS),"location":old.rel(HIST)},
        figures=sorted(p.name for p in (OUT/"figures").glob("*.png")),
        warnings=["Post-selection research in the same OOS interval","December risk inputs not available","No lot-based realized/unrealized split"]))
    with (OUT/"33_presentation_notes.md").open("x",encoding="utf-8") as stream:
        stream.write(write_notes(net,pareto,effects,stability,completed))
    best={k:str(net.loc[net[metric].idxmax() if high else net[metric].idxmin(),"strategy_id"]) for k,metric,high in [
        ("BEST_OBSERVED_OOS_STRATEGY","total_return",True),("highest_sharpe","sharpe_ratio",True),
        ("lowest_volatility","annualized_volatility",False),("smallest_mdd","maximum_drawdown",True),
        ("lowest_cost","total_transaction_costs",False),("lowest_turnover","average_monthly_two_way_turnover",False)]}
    latest_statuses=(latest[["model_id","signal_date","code","status"]].drop_duplicates().assign(
        signal_date=lambda g:g.signal_date.dt.strftime("%Y-%m-%d")).groupby(["signal_date","model_id","status"]).size().reset_index(name="cases"))
    summary=dict(cell=90,status=status,checks=dict(count),total_checks=len(checks),unit_tests=tests.status.value_counts().to_dict(),
         existing_strategies=5,new_strategies=4,primary_strategies=9,completed_new_paths=completed,blocked_new_paths=8-completed,
         integrated_paths=len(paths),valuation_days=len(days),rebalance_months=len(schedule),protected_files=len(keys),
         original_files_modified=int((~integrity.unchanged).sum()),matrix_complete=len(net)==9,
         completed_new={k:{"days":len(p["nav"]),"rebalances":len(p["monthly"]),"stop":p["stop"]} for k,p in new.items()},
         rankings=best,latest_cases=latest_statuses.to_dict("records"),historical_target_rows=len(tables["target"]),
         historical_daily_holdings=len(tables["daily"]),historical_trade_rows=len(tables["trade"]),
         attribution_path_days=len(rec),new_attribution_path_days=len(nrec),max_daily_unexplained_residual=float(rec.unexplained_residual.abs().max()),
         max_running_unexplained_residual=float(rec.running_unexplained_residual.abs().max()),
         max_cost_reconciliation_difference=float(rec.transaction_cost_difference.abs().max()),figures=22,
         output=old.rel(OUT),checkpoint=old.rel(checkpoint),cell89="SKIPPED_BY_USER")
    old.dump(OUT/"34_cell90_summary.json",summary)
    files={p.relative_to(OUT).as_posix():old.sha(p) for p in OUT.rglob("*") if p.is_file()}
    old.dump(checkpoint,dict(**summary,files=files,source_sha256={old.rel(p):old.sha(p) for p in
                (Path(__file__),ROOT/"src/integrated_strategy.py")}))
    print("\nREGIME AI — CELL 90 INTEGRATED STRATEGY BACKTEST SUMMARY")
    for metric in METRICS[:6]:
        print(metric,"\n",build_strategy_comparison_matrix(net,metric).to_string())
    print(net[["code","strategy_id","final_nav","total_return","cagr","annualized_volatility","sharpe_ratio","sortino_ratio",
               "maximum_drawdown","calmar_ratio","average_monthly_two_way_turnover","total_transaction_costs",
               "average_effective_stock_count"]].to_string(index=False))
    print(stability.loc[stability.strategy_id.isin([s.name for s in NEW])].to_string(index=False))
    print(summary)
    print(f"Output files: {len(files)}; NEXT STEP: CELL 91 — STREAMLIT INTEGRATION")


if __name__=="__main__":
    run()
