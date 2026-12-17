"""Historical point-in-time equal-weight benchmarks, using the unchanged Cell 74 engine."""
from collections import Counter
from io import BytesIO
import hashlib
import json
import sys
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.backtest_engine import RebalanceEngine
from verify_backtest_local import metric75, relative75

OOS=ROOT/"results/oos_backtest"
FINAL=ROOT/"results/final_performance"
PROC=ROOT/"data/processed"
PROTECTED=ROOT/"results/live_inference/20261214/integration_v2"
PRIOR=ROOT/"checkpoints/cell84b_checkpoint_v2.json"
BASE=ROOT/"results/benchmark_comparison"
NAMES=("Universe_EW","KOSPI200_EW","KOSDAQ150_EW","Mixed_EW_50_50","Inference_Eligible_Universe_EW")
AI=("AI_Equal_Weight_Net","AI_MVO_Net")
CHECKS=[]


def check(name,condition,detail="",severity="FAIL"):
    CHECKS.append(dict(check=name,status="PASS" if condition else severity,detail=str(detail)))
    return condition


def need(name,condition,detail=""):
    if not check(name,condition,detail):
        raise ValueError(f"{name}: {detail}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv(path,**kw):
    return pd.read_csv(path,encoding="utf-8-sig",float_precision="round_trip",**kw)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def dump(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)


def protection():
    d=read(PRIOR)
    need("84-B checked status and checksums", d["status"]=="CONDITIONAL_ACCEPTANCE" and
         len(d["files"])==17 and all(sha(PROTECTED/k)==h for k,h in d["files"].items()))
    t=csv(PROTECTED/"15_original_file_integrity.csv")
    paths=dict(zip(t.relative_path,t.after,strict=True))
    paths.update({rel(PROTECTED/k):h for k,h in d["files"].items()})
    paths[rel(PRIOR)]=sha(PRIOR)
    actual={k:sha(ROOT/k) if (ROOT/k).is_file() else None for k in paths}
    need("protected file hashes before",actual==paths,len(paths))
    return actual


def archive_member(name):
    for p in sorted((ROOT/"data/raw").glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            for entry in z.namelist():
                if Path(entry).name==name:
                    return z.read(entry),rel(p),entry
    raise FileNotFoundError(name)


def load_market(cfg):
    prices=ROOT/"data/raw/stock_price/stock_price.parquet"
    original,archive,entry=archive_member(prices.name)
    need("market bytes match Cell 74 archive",hashlib.sha256(original).hexdigest()==sha(prices))
    event_data,event_archive,event_entry=archive_member("delisting_events.parquet")
    events=pd.read_parquet(BytesIO(event_data))
    days=pd.DatetimeIndex(pd.read_parquet(PROC/"trading_calendar.parquet",columns=["date"]).date)
    start,end=pd.Timestamp(cfg["start_date"]),pd.Timestamp(cfg["end_date"])
    dates=days[(days>=start)&(days<=end)]
    p=pd.read_parquet(prices,columns=["date","ticker","open","close","adj_open","adj_close","volume","trading_value"],
                      filters=[("date",">=",start),("date","<=",end)])
    need("price keys, codes and actual valuation dates",not p.duplicated(["date","ticker"]).any()
         and p.ticker.str.fullmatch(r"[A-Z0-9]{6}").all() and set(p.date)==set(dates) and len(dates)==465)
    p["tradable"]=np.isfinite(p.adj_open)&p.adj_open.gt(0)&p.open.gt(0)&p.volume.gt(0)&p.trading_value.gt(0)
    market={d:g.set_index("ticker") for d,g in p.groupby("date")}
    guards={}
    for row in events.loc[events.delisting_date.between(start,end)].itertuples():
        pos=dates.searchsorted(row.delisting_date)
        if pos<len(dates):
            guards.setdefault(dates[pos],[]).append(row)
    return dates,market,guards,{"price_archive":archive,"price_member":entry,"events_archive":event_archive,"events_member":event_entry}


def construct_targets(dates,market,schedule):
    signals=set(schedule.signal_date)
    cols=["date","ticker","name","index_name","market","is_member","universe_snapshot_date",
          "universe_available_from_date","universe_effective_trading_date"]
    u=pd.read_parquet(PROC/"universe_daily.parquet",columns=cols,filters=[("date","in",sorted(signals))])
    need("point-in-time universe keys, dates and membership",
         set(u.date)==signals and u.is_member.eq(True).all() and u.ticker.str.fullmatch(r"[A-Z0-9]{6}").all() and
         not u.duplicated(["date","ticker"]).any() and u.index_name.isin(["KOSPI200","KOSDAQ150"]).all() and
         u.universe_snapshot_date.le(u.universe_available_from_date).all() and
         u.universe_available_from_date.le(u.universe_effective_trading_date).all() and
         u.universe_effective_trading_date.le(u.date).all())
    ref=pd.read_parquet(PROC/"rebalance_information_schedule.parquet").set_index("signal_date").loc[schedule.signal_date]
    need("22 execution dates match Cell 74 and processed schedule",
         len(schedule)==22 and schedule.signal_date.is_unique and schedule.execution_date.is_unique and
         np.array_equal(schedule.execution_date,ref.scheduled_execution_date) and
         all(dates[dates.searchsorted(r.signal_date,side="right")]==r.execution_date for r in schedule.itertuples()))
    need("point-in-time member counts and snapshot dates match information schedule",
         np.array_equal(u.groupby("date").size(),ref.actual_members) and
         np.array_equal(u.groupby("date").universe_snapshot_date.first(),ref.universe_snapshot_date))
    e=pd.read_parquet(OOS/"oos_monthly_rankings.parquet",columns=["date","ticker"])
    diag=check("frozen inference-eligible universe",set(e.date)==signals and not e.duplicated(["date","ticker"]).any()
               and len(e.merge(u[["date","ticker"]],on=["date","ticker"]))==len(e),len(e),"BLOCKED")
    names=NAMES if diag else NAMES[:-1]
    sectors=pd.read_parquet(PROC/"factors/factor_panel_clean_final_26.parquet",
                           columns=["date","ticker","sector"],filters=[("date","in",sorted(signals))])
    u=u.merge(sectors,on=["date","ticker"],how="left",validate="one_to_one")
    need("both indices represented on all signal dates",u.groupby("date").index_name.nunique().eq(2).all())
    targets=[]; audits=[]; rows=[]
    prior=set()
    for r in schedule.itertuples(index=False):
        g=u.loc[u.date.eq(r.signal_date)].copy()
        sig=market[r.signal_date].reindex(g.ticker)
        g["signal_observed_investable"]=(sig.close.gt(0)&sig.volume.gt(0)&sig.trading_value.gt(0)).to_numpy()
        g["execution_quote_eligible"]=g.ticker.map(market[r.execution_date].tradable).eq(True)
        g["inference_eligible"]=g.ticker.isin(e.loc[e.date.eq(r.signal_date),"ticker"])
        g["scheduled_execution_date"]=r.execution_date
        current=set(g.ticker)
        g["new_vs_prior_signal"]=g.ticker.isin(current-prior) if prior else pd.NA
        audits.append(g)
        row=dict(signal_date=r.signal_date,execution_date=r.execution_date,official_members=len(g),
                 universe_snapshot=g.universe_snapshot_date.iloc[0],information_available=g.universe_available_from_date.iloc[0],
                 effective_date=g.universe_effective_trading_date.iloc[0],
                 signal_investable=int(g.signal_observed_investable.sum()),execution_quote_eligible=int(g.execution_quote_eligible.sum()),
                 kospi200=int(g.index_name.eq("KOSPI200").sum()),kosdaq150=int(g.index_name.eq("KOSDAQ150").sum()),
                 entrants=" ".join(sorted(current-prior)) if prior else None,exits=" ".join(sorted(prior-current)) if prior else None)
        rows.append(row)
        prior=current
        for name in names:
            g0=g
            if name in ("KOSPI200_EW","KOSDAQ150_EW"):
                g0=g[g.index_name.eq(name.removesuffix("_EW"))]
            if name==NAMES[-1]:
                g0=g[g.inference_eligible]
            w=.5/g0.groupby("index_name").ticker.transform("size") if name==NAMES[3] else 1/len(g0)
            targets.append(g0[["ticker","index_name","market","sector"]].assign(benchmark=name,signal_date=r.signal_date,
                           execution_date=r.execution_date,target_weight=w))
    t=pd.concat(targets,ignore_index=True)
    need("weights nonnegative, unit sum, exactly equal within each sleeve",
         t.target_weight.gt(0).all() and np.allclose(t.groupby(["benchmark","signal_date"]).target_weight.sum(),1)
         and t[t.benchmark.ne(NAMES[3])].groupby(["benchmark","signal_date"]).target_weight.nunique().eq(1).all())
    mixed=t[t.benchmark.eq(NAMES[3])]
    need("Mixed market target 50:50",np.allclose(mixed.groupby(["signal_date","index_name"]).target_weight.sum(),.5))
    audit=pd.concat(audits,ignore_index=True)
    audit["new_vs_prior_signal"]=audit.new_vs_prior_signal.astype("boolean")
    return audit,pd.DataFrame(rows),t,names


def simulate(market,days,guards,target,names,cfg,warnings):
    results={}
    for base in names:
        by={d:(g.signal_date.iloc[0],dict(zip(g.ticker,g.target_weight,strict=True))) for d,g in
            target[target.benchmark.eq(base)].groupby("execution_date")}
        for gross in (True,False):
            name=base+("_Gross" if gross else "_Net")
            fee=0 if gross else cfg["commission_rate"]
            slip=0 if gross else cfg["slippage_rate"]
            tax={k:0 if gross else v for k,v in cfg["sell_tax_by_year"].items()}
            e=RebalanceEngine(cfg["initial_capital"],fee,slip,tax)
            stopped=None
            for day in days:
                active=[r for r in guards.get(day,[]) if r.ticker in e.positions]
                if active:
                    warnings.extend(dict(strategy=name,date=day,ticker=r.ticker,reason="unresolved_delisting_stop",
                                         last_trade_date=r.last_trade_date,delisting_date=r.delisting_date,
                                         units_at_stop=e.positions[r.ticker]) for r in active)
                    stopped=day
                    break
                if day in by:
                    signal,w=by[day]
                    e.rebalance(day,signal,w,market[day])
                e.mark_close(day,market[day])
            nav=pd.DataFrame(e.daily_records).set_index("date")
            trades=pd.DataFrame(e.trades)
            logs=pd.DataFrame(e.rebalance_records)
            holdings=pd.DataFrame(e.holdings_records)
            warnings.extend(pd.DataFrame(e.unfilled).assign(strategy=name).to_dict("records"))
            nav["transaction_cost"]=nav.index.map(trades.groupby("date").total_cost.sum()).fillna(0.0)
            expected=days[days<stopped] if stopped is not None else days
            check(f"{name}: calendar and schedule",nav.index.equals(expected) and
                  list(logs.execution_date)==list(d for d in by if d in nav.index))
            check(f"{name}: full OOS",stopped is None,stopped,"BLOCKED")
            check(f"{name}: NAV accounting and returns",nav.cash.ge(-1e-5).all() and
                  np.allclose(nav.cash+nav.stock_value,nav.nav,atol=1e-6,rtol=1e-10) and
                  np.allclose(nav.nav.pct_change().iloc[1:],nav.daily_return.iloc[1:]) and
                  np.allclose(logs.accounting_error,0,atol=1e-5,rtol=0) and
                  np.allclose(holdings.groupby("date").market_value.sum().reindex(nav.index,fill_value=0),nav.stock_value))
            sell=trades.side.eq("SELL")
            cash_delta=np.where(sell,trades.execution_notional-trades.commission-trades.tax,
                                -trades.execution_notional-trades.commission)
            check(f"{name}: costs, commissions, sale tax and cash ledger",
                  np.allclose(trades.execution_notional*fee,trades.commission) and
                  np.allclose(np.where(sell,trades.execution_notional*trades.date.dt.year.astype(str).map(tax),0),trades.tax) and
                  np.allclose(trades.reference_notional*slip,trades.slippage,atol=1e-8) and
                  np.allclose(trades.commission+trades.tax+trades.slippage,trades.total_cost) and
                  np.allclose(np.cumsum(cash_delta)+cfg["initial_capital"],trades.cash_after_trade,atol=1e-5,rtol=1e-10))
            check(f"{name}: no fill at unavailable quote",all(bool(market[d].at[t,"tradable"]) for d,t in
                                                         trades[["date","ticker"]].itertuples(index=False,name=None)))
            results[name]=dict(nav=nav,trades=trades,holdings=holdings,logs=logs,stopped=stopped)
            print(name,"valuations",len(nav),"stopped",stopped,flush=True)
    return results



def tagged(results,key):
    frames=[]
    for name,obj in results.items():
        frame=obj[key]
        if key=="nav":
            frame=frame.reset_index()
        frames.append(frame.assign(strategy=name))
    return pd.concat(frames,ignore_index=True)


def exposures(holdings,nav,days):
    keys=["date","ticker"]
    sectors=pd.read_parquet(PROC/"factors/factor_panel_clean_final_26.parquet",
                            columns=[*keys,"market","sector"],filters=[("date",">=",days.min()),("date","<=",days.max())])
    merged=holdings.merge(sectors,on=keys,how="left",validate="many_to_one")
    for k in ("market","sector"):
        merged[k]=merged[k].fillna("UNKNOWN")
    output={}
    for k in ("market","sector"):
        aggreg=merged.groupby(["date","strategy",k]).weight.sum().unstack(k,fill_value=0)
        grid=nav.set_index(["date","strategy"]).index
        output[k]=aggreg.reindex(grid,fill_value=0).sort_index()
    return output


def performance(results,days,cfg,allocation):
    annual=cfg["annual_trading_days"]
    need("Cell 75 zero risk-free and annualization configuration",
         cfg["risk_free_rate"]==0 and annual==read(FINAL/"final_performance_config.json")["annual_trading_days"])
    old=pd.read_parquet(FINAL/"performance_full_oos.parquet").set_index("strategy")
    aligned=pd.read_parquet(FINAL/"benchmark_daily_nav.parquet").set_index("date")
    need("Cell 75 existing series date grid",aligned.index.equals(days))
    navs={name:r["nav"].nav for name,r in results.items()}
    full={}
    regimes=pd.read_parquet(FINAL/"regime_daily_returns.parquet",columns=["date","regime"]).set_index("date").regime
    hmm=pd.read_parquet(ROOT/"data/regimes/regime_factor_panel_monthly.parquet",columns=["available_from_date","dominant_regime"])
    # Cell 75 labels represent the previous close's information for the close-to-close return.
    calendar=pd.read_parquet(PROC/"trading_calendar.parquet",columns=["date"]).date
    active=hmm.sort_values("available_from_date")
    current=pd.merge_asof(calendar.to_frame(),active,left_on="date",right_on="available_from_date",direction="backward").set_index("date")
    check("HMM return attribution uses previous session information",
          regimes.dropna().equals(current.dominant_regime.shift(1).reindex(days).loc[regimes.dropna().index].rename("regime")),
          "Frozen Cell 75 labels retained; date-based comparison documented if different.","WARNING")
    turnovers={k:csv(OOS/f,parse_dates=["execution_date"]).set_index("execution_date")
               for k,f in zip(AI,("equal_weight_rebalance_log.csv","rebalance_log.csv"),strict=True)}
    for k,v in results.items():
        turnovers[k]=v["logs"].set_index("execution_date")
    perf=[]; period=[]; yearly=[]; conditional=[]; costs=[]
    for name,nav in {**{k:aligned[k] for k in aligned},**navs}.items():
        stopped=name in results and results[name]["stopped"] is not None
        scope="PARTIAL_STOPPED" if stopped else "FULL_OOS"
        exact=metric75(nav,annual)
        if name in old.index:
            saved=old.loc[name]
            check(f"{name} saved Cell 75 metric reconciliation",
                  all(np.isclose(exact[key],saved[key],rtol=1e-6,atol=1e-8) for key in
                      ("total_return","cagr","annualized_volatility","sharpe_ratio","sortino_ratio","maximum_drawdown","calmar_ratio")))
            exact=saved.to_dict()
        else:
            check(f"{name} terminal return and MDD independently reconciled",np.isclose(exact["total_return"],
                  nav.iloc[-1]/nav.iloc[0]-1) and np.isclose(exact["maximum_drawdown"],(nav/nav.cummax()-1).min()))
        r=nav.pct_change(fill_method=None).dropna()
        view=results[name]["nav"] if name in results else None
        log=turnovers.get(name)
        win=[]
        for freq,label in (("M","MONTH"),("Q","QUARTER"),("Y","YEAR")):
            for bucket,group in r.groupby(r.index.to_period(freq)):
                value=float(np.prod(1+group)-1)
                row=dict(strategy=name,period_type=label,period=str(bucket),total_return=value,return_observations=len(group),
                         first_return_date=group.index.min(),last_return_date=group.index.max(),
                         final_period_truncated=bool(stopped and bucket==r.index[-1].to_period(freq)),scope=scope)
                (yearly if label=="YEAR" else period).append(row)
                if label=="MONTH":
                    win.append(value>0)
        gross_name=(name.removesuffix("_Net")+"_Gross") if name.endswith("_Net") else None
        gross=navs.get(gross_name,aligned[gross_name] if gross_name in aligned else None)
        drag=float((gross.iloc[-1]-nav.iloc[-1])/nav.iloc[0]) if gross is not None and gross.index.equals(nav.index) else None
        cash=view.cash_weight.mean() if view is not None else None
        holds=view.active_positions.mean() if view is not None else None
        if name in AI:
            source=OOS/("oos_equal_weight_nav.parquet" if name==AI[0] else "oos_daily_nav.parquet")
            stored=pd.read_parquet(source,columns=["cash_weight","active_positions"])
            cash=stored.cash_weight.mean(); holds=stored.active_positions.mean()
        cost=log.total_cost.sum() if log is not None else (0 if name not in navs and not name.startswith("AI_") else None)
        row=dict(strategy=name,scope=scope,data_end=nav.index.max(),**{k:exact[k] for k in
                 ("initial_nav","final_nav","total_return","cagr","annualized_volatility","sharpe_ratio","sortino_ratio","maximum_drawdown","calmar_ratio")},
                 monthly_win_rate=float(np.mean(win)),mean_two_way_turnover=log.two_way_turnover.mean() if log is not None else None,
                 mean_one_way_turnover=log.half_turnover.mean() if log is not None else None,
                 total_transaction_costs=cost,transaction_cost_drag=drag,mean_holdings_count=holds,mean_cash_weight=cash)
        perf.append(row)
        if log is not None:
            costs.append(dict(strategy=name,scope=scope,data_end=nav.index.max(),rebalances=len(log),total_cost=cost,
                              drag=drag,total_buy_notional=log.buy_notional.sum(),total_sell_notional=log.sell_notional.sum(),
                              mean_two_way_turnover=row["mean_two_way_turnover"],mean_one_way_turnover=row["mean_one_way_turnover"]))
        for label,group in r.groupby(regimes.reindex(r.index)):
            conditional.append(dict(strategy=name,scope=scope,regime=label,trading_days=len(group),mean_daily_return=group.mean(),
                conditional_compounded_return=np.prod(1+group)-1,annualized_conditional_volatility=group.std()*np.sqrt(annual),
                positive_day_ratio=group.gt(0).mean(),sufficient_sample_30_days=len(group)>=30))
        full[name]=row
    pairs=[]
    for ai in AI:
        for name in navs:
            if not name.endswith("_Net"):
                continue
            bn=navs[name]; ai_nav=aligned.loc[bn.index,ai]
            complete=bn.index.equals(days)
            comparable=pd.concat({ai:ai_nav,name:bn},axis=1)
            ra=metric75(ai_nav,annual); rb=metric75(bn,annual)
            relative=relative75(comparable,ai,name,annual)
            row=dict(strategy=ai,benchmark=name,scope="FULL_OOS" if complete else "MATCHED_PREFIX_ONLY",
                     full_oos_status="PASS" if complete else "BLOCKED",start=bn.index.min(),end=bn.index.max(),
                     **{k+"_difference":ra[k]-rb[k] for k in ("total_return","cagr","sharpe_ratio","maximum_drawdown","annualized_volatility")},
                     tracking_error=relative["tracking_error"],information_ratio=relative["information_ratio"])
            for field in ("two_way_turnover","half_turnover","total_cost"):
                a=turnovers[ai].loc[:bn.index.max(),field]; b=turnovers[name][field]
                row[field+"_difference"]=(a.sum()-b.sum()) if field=="total_cost" else (a.mean()-b.mean())
            for k,frame in allocation.items():
                left=frame.xs(ai,level="strategy").reindex(bn.index).mean()
                right=frame.xs(name,level="strategy").reindex(bn.index).mean()
                row[k+"_mean_weight_difference"]=json.dumps(left.subtract(right,fill_value=0).to_dict(),ensure_ascii=False)
            pairs.append(row)
    return full,pd.DataFrame(perf),pd.DataFrame(period),pd.DataFrame(yearly),pd.DataFrame(conditional),pd.DataFrame(costs),pd.DataFrame(pairs),aligned,navs


def figures(out,perf,period,yearly,allocation,aligned,navs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory=out/"figures"
    directory.mkdir()
    universe=[k+"_Net" for k in NAMES if k+"_Net" in navs]
    show=[*AI,*universe,"Mixed_TR_50_50"]
    def plot(number,name,title,draw):
        fig,ax=plt.subplots(figsize=(13,6))
        draw(ax)
        ax.set_title(title)
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(directory/f"{number:02d}_{name}.png",dpi=120)
        plt.close(fig)
    def path(ax,dd=False):
        for key in show:
            s=navs.get(key,aligned[key] if key in aligned else None)
            mark=" (stopped)" if len(s)<len(aligned) else ""
            y=(s/s.cummax()-1 if dd else s/s.iloc[0]-1)*100
            ax.plot(s.index,y,label=key+mark,linestyle="--" if mark else "-")
        ax.set_ylabel("%");ax.legend(fontsize=8,ncol=2)
    plot(1,"cumulative_return_comparison","Net cumulative return (lines end at last valid mark)",path)
    plot(2,"drawdown_comparison","Net drawdown (lines end at last valid mark)",lambda a:path(a,True))
    net=perf.loc[perf.strategy.isin(show)].set_index("strategy")
    complete=net[net.scope.eq("FULL_OOS")]
    def risk(ax):
        for key,r in complete.iterrows():
            ax.scatter(r.annualized_volatility*100,r.total_return*100,label=key)
        ax.set(xlabel="Annualized volatility (%)",ylabel="Cumulative return (%)")
        ax.legend(fontsize=8)
    plot(3,"risk_return_scatter","Full OOS risk and return",risk)
    def annual(ax):
        shown=yearly[yearly.strategy.isin(show)&~yearly.final_period_truncated]
        (shown.pivot(index="period",columns="strategy",values="total_return")*100).plot.bar(ax=ax)
        ax.set_ylabel("%");ax.legend(fontsize=8,ncol=2)
    plot(4,"annual_performance_comparison","Annual returns (2026 through Nov; truncated years omitted)",annual)
    def heat(ax):
        m=period.loc[period.period_type.eq("MONTH")&period.strategy.isin(show)&~period.final_period_truncated]
        m=m.pivot(index="strategy",columns="period",values="total_return")*100
        im=ax.imshow(m,aspect="auto",cmap="RdYlGn")
        ax.set_xticks(range(len(m.columns)),m.columns,rotation=60)
        ax.set_yticks(range(len(m.index)),m.index)
        ax.figure.colorbar(im,ax=ax,label="%")
    plot(5,"monthly_return_heatmap","Monthly net returns (truncated final months omitted)",heat)
    def bars(ax,col,unit,scale=1):
        x=net[col].dropna()*scale
        x.index=[i+(" (stopped)" if net.at[i,"scope"]!="FULL_OOS" else "") for i in x.index]
        x.plot.barh(ax=ax);ax.set_xlabel(unit)
    plot(6,"turnover_comparison","Mean two-way turnover (observed period)",lambda a:bars(a,"mean_two_way_turnover","%",100))
    plot(7,"transaction_cost_comparison","Total net strategy execution costs (observed period)",lambda a:bars(a,"total_transaction_costs","KRW"))
    plot(8,"benchmark_holdings_count","Mean daily holdings (includes pre-entry cash days)",lambda a:bars(a,"mean_holdings_count","Names"))
    def market(ax):
        m=allocation["market"].loc[(slice(None),[k for k in show if k!="Mixed_TR_50_50"]),:].groupby("strategy").mean()*100
        m.index=[i+(" (stopped)" if net.at[i,"scope"]!="FULL_OOS" else "") for i in m.index]
        m.plot.barh(stacked=True,ax=ax);ax.set_xlabel("% of NAV");ax.legend(fontsize=8)
    plot(9,"market_allocation_comparison","Mean realized market weights (observed period)",market)



def run(out,cp):
    cfg=read(OOS/"frozen_oos_config.json")
    dates,market,guards,sources=load_market(cfg)
    schedule=csv(OOS/"monthly_schedule.csv",parse_dates=["signal_date","execution_date"])
    universe,usummary,targets,names=construct_targets(dates,market,schedule)
    warning_rows=[]
    check("PIT source completeness is not certified",False,
          "Uses existing effective membership and dated availability; upstream provenance and revision history are limited.","WARNING")
    check("execution volume timing limitation",False,"Original execution rule uses full-day volume and turnover.","WARNING")
    check("cash dividend / adjusted-price convention",False,
          "Adjusted prices, no separate cash dividend reinvestment; complete dividend adjustment basis not verified.","WARNING")
    results=simulate(market,dates,guards,targets,names,cfg,warning_rows)
    nav=tagged(results,"nav")
    returns=nav[["date","strategy","daily_return","cumulative_return"]].copy()
    returns.loc[returns.date.eq(dates[0]),"daily_return"]=np.nan
    trades=tagged(results,"trades")
    holdings=tagged(results,"holdings")
    frozen_holdings=[]
    for name,stem in zip(AI,("oos_equal_weight_holdings","oos_daily_holdings"),strict=True):
        frozen_holdings.append(pd.read_parquet(OOS/f"{stem}.parquet",columns=["date","ticker","weight"]).assign(strategy=name))
    exposure_nav=pd.concat([nav[["date","strategy"]],*(pd.DataFrame({"date":dates,"strategy":k}) for k in AI)])
    allocation=exposures(pd.concat([holdings[["date","ticker","weight","strategy"]],*frozen_holdings]),exposure_nav,dates)
    full,perf,period,yearly,regime,costs,comp,aligned,navs=performance(results,dates,cfg,allocation)
    logs=tagged(results,"logs")
    warnings=pd.DataFrame(warning_rows)
    dump(out/"01_benchmark_config.json",dict(cell=85,original_configuration=cfg,actual_valuation_start=str(dates.min().date()),
         actual_valuation_end=str(dates.max().date()),first_execution=str(schedule.execution_date.min().date()),rebalance_count=len(schedule),
         sources=sources,delisting_policy="stop_and_audit_before_event; no invented recovery, settlement or cash",
         selection="signal-date effective official membership; no filter for suspended names, no sector limit; execution checks only at execution",
         signal_investable_diagnostic="positive signal-day unadjusted close, volume and value; never used to resize target",
         dividend="adjusted open/close; no separately reinvested cash dividends; adjustment coverage unverified",
         period_scope="Partial portfolios reported only through last valid valuation. Paired comparisons use the same dates.",
         transaction_cost_drag="gross minus net terminal wealth divided by initial NAV on the identical date grid",
         monthly_win_rate="positive months divided by observed months including flat pre-entry January and any observed truncated month",
         inference_eligible_benchmark="only frozen OOS ranking membership; no risk-window or Top20 selection filter"))
    stores={
        "02_historical_universe_audit.parquet":universe,"03_monthly_universe_summary.csv":usummary,
        "04_benchmark_target_weights.parquet":targets,"05_benchmark_daily_nav.parquet":nav,
        "06_benchmark_daily_returns.parquet":returns,"07_benchmark_trades.parquet":trades,
        "08_benchmark_holdings.parquet":holdings,"09_benchmark_monthly_performance.csv":period,
        "10_benchmark_yearly_performance.csv":yearly,"11_benchmark_regime_performance.csv":regime,
        "12_benchmark_performance_summary.csv":perf,"13_ai_vs_benchmark_comparison.csv":comp,
        "14_benchmark_turnover_summary.csv":logs,"15_benchmark_transaction_costs.csv":costs,
        "16_execution_warnings.csv":warnings,
    }
    for name,frame in stores.items():
        path=out/name
        if path.suffix==".parquet":
            frame.to_parquet(path,index=False)
            loaded=pd.read_parquet(path)
            try:
                pd.testing.assert_frame_equal(frame.reset_index(drop=True),loaded,check_exact=True)
            except AssertionError as error:
                check(f"reload {name}",False,error)
            else:
                check(f"reload {name}",True,len(loaded))
        else:
            frame.to_csv(path,index=False,encoding="utf-8-sig",mode="x")
            loaded=csv(path)
            check(f"reload {name}",list(loaded)==list(frame) and len(loaded)==len(frame),len(loaded))
    figures(out,perf,period,yearly,allocation,aligned,navs)
    check("nine PNG figures saved",len(list((out/"figures").glob("*.png")))==9 and
          all(p.stat().st_size>1000 for p in (out/"figures").glob("*.png")))
    dump(out/"19_dashboard_data_catalog.json",dict(
        attached_to_dashboard=False,checkpoint85=rel(cp),datasets={name:rel(out/name) for name in stores},
        quarterly_returns="09_benchmark_monthly_performance.csv where period_type=QUARTER",
        partial_scope="PARTIAL_STOPPED in performance; MATCHED_PREFIX_ONLY in comparisons"))
    stops=[dict(strategy=k,event_date=str(v["stopped"].date()),last_nav=str(v["nav"].index[-1].date()),
                tickers=sorted({r["ticker"] for r in warning_rows if r["strategy"]==k and r["reason"]=="unresolved_delisting_stop"}))
           for k,v in results.items() if v["stopped"] is not None]
    with (out/"20_presentation_notes.md").open("x",encoding="utf-8") as f:
        f.write("# Cell 85 동일비중 비교\n\n기존 Cell 74 체결 및 평가 규칙을 적용했습니다. 신호일 정보 가용일·효력일을 검증했고, "
                "구성종목에 60일 추론 조건이나 섹터 상한을 적용하지 않았습니다. Mixed는 체결 시 목표만 50:50으로 설정했습니다.\n\n"
                "미해결 상장폐지를 보유한 전략은 해당 날짜의 매매 전 중단했습니다. 중단 전략은 마지막 유효 NAV까지의 경로와 "
                "같은 기간 AI 대비 차이를 제공합니다. 기존 OOS 전체 기간 성과와 혼용하지 않습니다. "
                "상장폐지 손익을 0으로 채우거나 임의 정산하지 않았습니다.\n\n"
                "수정주가를 사용하고 별도 현금배당을 재투자하지 않았습니다. 일중 체결 가능성에 전체 거래량을 사용하는 "
                "기존 모형의 한계가 있습니다. AI와 EW의 차이에는 구성, 집중도, 시장·섹터 노출 및 체결 조건이 함께 반영됩니다.\n")
    comparison=comp[comp.strategy.eq(AI[0])]
    net={r["strategy"]:{k:r[k] for k in ("scope","total_return","cagr","annualized_volatility","sharpe_ratio",
                                         "maximum_drawdown","mean_holdings_count","total_transaction_costs",
                                         "mean_two_way_turnover","transaction_cost_drag")} for r in full.values()
         if r["strategy"].endswith("_Net") or r["strategy"]=="Mixed_TR_50_50"}
    return dict(oos_start=str(dates.min().date()),oos_end=str(dates.max().date()),first_execution=str(schedule.execution_date.min().date()),
                rebalance_count=len(schedule),initial_capital=cfg["initial_capital"],strategies=list(navs),
                historical_universe_snapshots=len(usummary),net_performance=net,delisting_stops=stops,
                execution_warnings=dict(Counter(warnings.reason)),selection_effect=comparison[
                    ["benchmark","scope","end","total_return_difference"]].to_dict("records"),
                dividend_treatment="Adjusted prices, no separate cash dividend reinvestment; incomplete confirmation.",
                annual_trading_days=cfg["annual_trading_days"],risk_free_rate=cfg["risk_free_rate"])


def clean_json(value):
    if isinstance(value,dict):
        return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean_json(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):
        return None
    return value


def main():
    out=BASE/"cell85"
    cp=ROOT/"checkpoints/cell85_checkpoint.json"
    ver=1
    while out.exists() or cp.exists():
        ver+=1
        out=BASE/f"cell85_v{ver}"
        cp=ROOT/f"checkpoints/cell85_checkpoint_v{ver}.json"
    before=protection()
    out.mkdir(parents=True,exist_ok=False)
    data={}
    try:
        data=run(out,cp)
    except (ValueError,RuntimeError,KeyError,FileNotFoundError,AssertionError) as error:
        import traceback
        traceback.print_exc()
        check("workflow completed",False,f"{type(error).__name__}: {error}","BLOCKED" if isinstance(error,FileNotFoundError) else "FAIL")
    after={k:sha(ROOT/k) if (ROOT/k).is_file() else None for k in before}
    modified=[k for k in before if before[k]!=after[k]]
    check("existing AI, Forward, scripts, source and results unchanged",not modified,len(before))
    pd.DataFrame([dict(relative_path=k,before=h,after=after[k],unchanged=h==after[k]) for k,h in before.items()]).to_csv(
        out/"17_original_file_integrity.csv",index=False,encoding="utf-8-sig",mode="x")
    pd.DataFrame(CHECKS).to_csv(out/"18_validation_results.csv",index=False,encoding="utf-8-sig",mode="x")
    counts={k:sum(r["status"]==k for r in CHECKS) for k in ("PASS","FAIL","BLOCKED","WARNING")}
    status="FAIL" if counts["FAIL"] else "BLOCKED" if counts["BLOCKED"] else "PASS"
    data=clean_json(dict(cell=85,status=status,check_count=len(CHECKS),checks=counts,protected_count=len(before),
                         original_files_modified=len(modified),output=rel(out),checkpoint=rel(cp),
                         next_step="사용자 검토 및 Cell 86 별도 승인 대기",**data))
    dump(out/"21_cell85_summary.json",data)
    dump(cp,dict(cell=85,status=status,output=rel(out),previous_checkpoint=rel(PRIOR),previous_sha256=sha(PRIOR),
                 script_sha256=sha(Path(__file__)),checks=counts,files={p.relative_to(out).as_posix():sha(p)
                   for p in out.rglob("*") if p.is_file()}))
    print("="*55+"\nREGIME AI — CELL 85 BENCHMARK SUMMARY\n"+"="*55)
    for k,v in data.items():
        print(f"{k}: {v}")
    return 1 if status=="FAIL" else 2 if status=="BLOCKED" else 0


if __name__=="__main__":
    raise SystemExit(main())

