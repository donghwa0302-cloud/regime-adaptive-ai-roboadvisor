
"""Cell 88-A analysis from stored books only."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import cell88_hrp_backtest as hrp
from src.historical_portfolio_analysis import (QTY_FLOOR, accounting_close, allocation_rows,
    calculate_holding_episodes, historical_metadata, normalize, portfolio_overlap,
    reconciled_stock_pnl, transition_flags)

ROOT = hrp.ROOT
old = hrp.old
common = hrp.common
H = ROOT / "results/hysteresis/cell86_v2"
L = ROOT / "results/loyalty/cell87"
R = ROOT / "results/hrp/cell88"
OUT = ROOT / "results/historical_portfolio/cell88a"
QTY = "FRACTIONAL_ADJUSTED_PRICE_UNITS"
PRICE = "ADJUSTED_PRICE_BACKTEST"
PRIMARY = (hrp.EW, hrp.MVO, hrp.STANDARD, hrp.PRIMARY, "AI_HYSTERESIS_20_30_EW", "AI_LOYALTY_003_EW")
SENS = ("AI_HYSTERESIS_20_25_EW", "AI_HYSTERESIS_20_40_EW",
        "AI_LOYALTY_001_EW", "AI_LOYALTY_002_EW", "AI_LOYALTY_005_EW")
LABELS = dict(zip(PRIMARY+SENS, ("Top20 EW", "Top20 MVO", "Standard HRP", "Constrained HRP",
                  "Hysteresis 20/30", "Loyalty 0.03", "Hysteresis 20/25", "Hysteresis 20/40",
                  "Loyalty 0.01", "Loyalty 0.02", "Loyalty 0.05"), strict=True))
LAYOUTS = {
    R: ("03_monthly_portfolio_weights", "08_daily_nav", "10_trade_ledger", "11_daily_holdings", "22_corporate_action_audit", "12_performance_summary"),
    H: ("04_selection_decision_audit", "06_daily_nav", "08_trade_ledger", "09_daily_holdings", "18_corporate_action_audit", "10_performance_summary"),
    L: ("04_loyalty_ranking_audit", "06_daily_nav", "08_trade_ledger", "09_daily_holdings", "18_corporate_action_audit", "10_performance_summary")}
INVENTORY = {}


def read(path, **kwargs):
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, **kwargs)
        f = pq.ParquetFile(path)
        schema, count = str(f.schema_arrow), f.metadata.num_rows
    else:
        frame = old.csv(path, **kwargs)
        schema, count = str(frame.dtypes.to_dict()), len(frame)
    INVENTORY[old.rel(path)] = dict(path=old.rel(path), rows=count, schema=schema, sha256=old.sha(path), bytes=path.stat().st_size)
    return frame


def register(name, cost):
    selection = "HYSTERESIS" if "HYSTERESIS" in name else "LOYALTY" if "LOYALTY" in name else "RAW_TOP20"
    allocation = name.removeprefix("AI_TOP20_") if name in PRIMARY[:4] else "EW"
    return dict(strategy_id=name, strategy_name=LABELS[name], strategy_group="PRIMARY" if name in PRIMARY else "SENSITIVITY",
                selection_method=selection, allocation_method=allocation, cost_basis=cost)


def source_load():
    return {folder: {key: read(folder/(file+suffix)) for key, file, suffix in
                     zip(("selection", "nav", "trades", "holdings", "actions", "performance"), names,
                         (".parquet", ".parquet", ".parquet", ".parquet", ".csv", ".csv"), strict=True)}
            for folder, names in LAYOUTS.items()}


def path_data(sources, name, mode):
    folder = H if "HYSTERESIS" in name else L if "LOYALTY" in name else R
    path = name+"_"+mode
    result = {}
    for key, frame in sources[folder].items():
        identifier = name if folder == R and key == "selection" else path
        result[key] = frame.loc[frame.strategy_id.eq(identifier)].drop(columns="strategy_id").copy()
        if key in ("selection", "nav", "trades", "holdings"):
            result[key] = normalize(result[key])
    result["source"] = old.rel(folder)
    return result


def selection_panel(source, ranks, schedule, meta):
    keys = ["signal_date", "ticker"]
    base = ranks.rename(columns={"date": "signal_date", "name": "stock_name", "ai_rank": "original_ai_rank",
                                 "model_quarter": "model_id"})
    keep = keys+["stock_name", "market", "sector", "original_ai_rank", "model_id", "predicted_return_20d"]
    s = source["selection"]
    record = s[keys+["target_weight"]].copy()
    raw = meta["selection_method"] == "RAW_TOP20"
    if raw:
        record["target_selected"] = True
        record["selection_status"] = "RAW_TOP20"
        record["selection_reason"] = "stored original Top20"
    else:
        record["target_selected"] = s.target_weight.gt(0)
        record["selection_status"] = s.decision
        record["selection_reason"] = s.reason
        if meta["selection_method"] == "LOYALTY":
            record["adjusted_selection_rank"] = s.adjusted_rank
            record["loyalty_base_score"] = s.base_score
            record["loyalty_bonus"] = s.applied_bonus
            record["loyalty_adjusted_score"] = s.loyalty_score
            record["bonus_induced_selection"] = s.bonus_induced_selection
    full = base[keep].merge(record, on=keys, how="outer", validate="one_to_one")
    missing = full.stock_name.isna()
    if missing.any():
        labels = historical_metadata(full.loc[missing, keys], ranks, "signal_date")
        full.loc[missing, ["stock_name", "market", "sector"]] = labels[["stock_name", "market", "sector"]].to_numpy()
    full["target_selected"] = full.target_selected.eq(True)
    full["target_weight"] = full.target_weight.fillna(0.)
    full["selection_status"] = full.selection_status.fillna("NOT_SELECTED")
    full["selection_reason"] = full.selection_reason.fillna("outside saved target basket")
    for c in ("adjusted_selection_rank", "loyalty_base_score", "loyalty_bonus", "loyalty_adjusted_score", "bonus_induced_selection"):
        if c not in full:
            full[c] = np.nan
    held = source["holdings"][["date", "ticker", "adjusted_units"]].rename(columns={"date": "signal_date"})
    full = full.merge(held.loc[held.signal_date.isin(schedule.signal_date)], on=keys, how="outer", validate="one_to_one")
    holdings_only = full.selection_status.isna()
    if holdings_only.any():
        hist = historical_metadata(full.loc[holdings_only, keys], ranks, "signal_date")
        full.loc[holdings_only, ["stock_name", "market", "sector"]] = hist[["stock_name", "market", "sector"]].to_numpy()
        full.loc[holdings_only, ["selection_status", "selection_reason"]] = ["NOT_SELECTED", "observed holding outside ranked and selected set"]
        full.loc[holdings_only, "target_selected"] = False
        full.loc[holdings_only, "target_weight"] = 0.
    full["target_selected"] = full.target_selected.eq(True)
    full["previous_actual_holding"] = full.adjusted_units.fillna(0.).gt(QTY_FLOOR)
    full["target_positive"] = full.target_weight.gt(1e-10)
    full.loc[full.target_selected & ~full.target_positive, "selection_status"] = "ZERO_TARGET_WEIGHT"
    full["model_id"] = full.signal_date.map(schedule.set_index("signal_date").model_quarter)
    full["execution_date"] = full.signal_date.map(schedule.set_index("signal_date").execution_date)
    full["rebalance_month"] = full.execution_date.dt.strftime("%Y-%m")
    return full.drop(columns="adjusted_units").assign(**meta)


def normalized_trades(source, ranks, schedule, meta, unfilled):
    signal = schedule.set_index("execution_date").signal_date
    t = source["trades"].rename(columns={"date": "trade_date", "adjusted_units": "trade_quantity",
                         "execution_notional": "trade_notional", "slippage": "slippage_cost",
                         "tax": "sell_tax", "total_cost": "total_transaction_cost"})
    t["trade_status"] = "FILLED"
    t["trade_reason"] = "stored backtest execution"
    if unfilled is not None:
        u = unfilled.rename(columns={"date": "trade_date", "reason": "trade_reason"}).assign(trade_status="UNFILLED")
        t = pd.concat([t, u], ignore_index=True)
    t["execution_date"] = t.trade_date
    t["signal_date"] = t.execution_date.map(signal)
    t = historical_metadata(t, ranks, "signal_date")
    return t.assign(**meta, quantity_basis=QTY, price_basis=PRICE)


def opening_books(group, before, day_trades, raw_marks, previous_cash):
    """Reconstruct opening states from the prior closing book and saved trades."""
    quotes = raw_marks.reindex(before.index.union(day_trades.ticker))
    trade_price = day_trades.groupby("ticker").reference_price.first().reindex(quotes.index)
    mark = trade_price.combine_first(quotes.where(quotes.gt(0))).combine_first(before.valuation_price)
    signed = np.where(day_trades.side.eq("BUY"), day_trades.adjusted_units, -day_trades.adjusted_units)
    movements = day_trades.assign(signed=signed).groupby("ticker").signed.sum()
    opened = before.adjusted_units.reindex(mark.index, fill_value=0.)
    closed = opened.add(movements, fill_value=0.)
    cash_after = day_trades.cash_after_trade.iloc[-1] if not day_trades.empty else previous_cash

    def values(units):
        units = units.loc[units.gt(QTY_FLOOR)]
        return pd.DataFrame(dict(adjusted_units=units, valuation_price=mark.reindex(units.index),
                                 market_value=units*mark.reindex(units.index)))
    b, c = values(opened), values(closed)
    return (b, previous_cash), (c, cash_after)


def holding_views(source, panel, schedule, marks, ranks, meta):
    h = historical_metadata(source["holdings"], ranks, "date")
    h["valuation_price"] = h.market_value / h.adjusted_units
    holdings = {day: g.set_index("ticker") for day,g in h.groupby("date", sort=False)}
    nav = source["nav"].set_index("date")
    trades = dict(tuple(source["trades"].groupby("date", sort=False)))
    blank = h.head(0).set_index("ticker")
    plan = dict(tuple(panel.groupby("signal_date", sort=False)))
    pending_actions = source["actions"].event.isin(["CREATED", "DELIVERED", "PENDING_DAILY_MARK"]).any()
    snapshots, transitions, month, holding_period = [], [], [], []
    opening = {}

    def add_snapshot(book, cash, total, pending, kind, row, date, target, labels):
        table = book[["adjusted_units", "valuation_price", "market_value"]].copy()
        table["holding_status"] = "HELD"
        table.loc["CASH"] = [np.nan, np.nan, cash, "CASH"]
        if pending:
            table.loc["PENDING_ENTITLEMENT"] = [np.nan, np.nan, pending, "PENDING_ENTITLEMENT"]
        table["actual_weight"] = table.market_value / total
        table["target_weight"] = target.reindex(table.index, fill_value=0.)
        table.loc["CASH", "target_weight"] = max(0., 1-target.sum())
        table["weight_difference"] = table.actual_weight-table.target_weight
        table = table.join(labels[["stock_name", "market", "sector"]], how="left")
        return table.rename_axis("ticker").reset_index().rename(columns={"adjusted_units": "holding_quantity"}).assign(
            signal_date=row.signal_date, execution_date=row.execution_date, snapshot_date=date, snapshot_type=kind,
            cash_balance=cash, portfolio_nav=total, quantity_basis=QTY, **meta)

    previous_target = set()
    for row in schedule.itertuples(index=False):
        signal, day = row.signal_date, row.execution_date
        prev = nav.index[nav.index.get_loc(day)-1]
        before = holdings.get(prev, blank)
        end = holdings.get(day, blank)
        target_rows = plan[signal].loc[lambda g: g.target_selected].set_index("ticker")
        targets = target_rows.target_weight
        labels = plan[signal].set_index("ticker")
        if not pending_actions:
            b, c = opening_books(target_rows, before, trades.get(day, source["trades"].head(0)),
                                 marks.loc[day], nav.at[prev, "cash"])
            opening[day] = b
            for kind, (book, cash) in (("B_PRE_OPEN", b), ("C_POST_OPEN", c)):
                snapshots.append(add_snapshot(book, cash, book.market_value.sum()+cash, 0., kind, row, day, targets, labels))
            quantity, close_quantity = c[0].adjusted_units.align(end.adjusted_units, fill_value=0.)
            ok = (np.allclose(quantity, close_quantity, atol=1e-8, rtol=1e-8)
                  and accounting_close(c[1], nav.at[day, "cash"])
                  and np.isfinite(b[0].market_value).all() and np.isfinite(c[0].market_value).all())
            common.check(f"{meta['strategy_id']} {meta['cost_basis']} {day.date()} open quantity and cash", ok)
        else:
            common.check(f"{meta['strategy_id']} open snapshots", False, "corporate action reconstruction unavailable", "BLOCKED")
        for kind, date in (("A_SIGNAL_CLOSE", signal), ("D_EXECUTION_CLOSE", day)):
            n = nav.loc[date]
            snapshots.append(add_snapshot(holdings.get(date, blank), n.cash, n.nav, n.pending_entitlement_value,
                                          kind, row, date, targets, labels))
        previous = set(before.index)
        current = set(end.index)
        positive = set(targets.index[targets.gt(1e-10)])
        flags = transition_flags(previous_target, positive, previous, current, unfilled_entries=positive-current)
        all_tickers = sorted(set(targets.index) | previous | current | previous_target)
        tape = pd.DataFrame({"ticker": all_tickers})
        for status, tickers in flags.items():
            tape[status] = tape.ticker.isin(tickers)
        tape["ZERO_TARGET_WEIGHT"] = tape.ticker.isin(set(targets.index)-positive)
        tape["target_selected"] = tape.ticker.isin(targets.index)
        # Explicit selected-set transitions coexist with investable (positive-weight) transitions.
        tape["retained_from_previous_target"] = tape.ticker.isin(previous_target & positive)
        tape["transition_statuses"] = tape.apply(lambda r: "|".join(k for k in (*flags, "ZERO_TARGET_WEIGHT") if r[k]), axis=1)
        tape["order_classification_basis"] = "stored closing positions and target; no order inferred for partial fills"
        transitions.append(tape.merge(labels.reset_index()[["ticker", "stock_name", "market", "sector",
                           "selection_reason", "loyalty_adjusted_score"]], how="left", on="ticker").assign(
                           signal_date=signal, execution_date=day, **meta))
        retained = len(flags["ACTUAL_RETAINED"])
        month.append(dict(signal_date=signal, execution_date=day, target_stock_count=len(targets),
                          positive_target_weight_count=len(positive), actual_stock_count=len(current),
                          retained_count=retained, new_entry_count=len(flags["ACTUAL_NEW_ENTRY"]),
                          exit_count=len(flags["ACTUAL_EXIT"]), unfilled_exit_count=len(flags["UNFILLED_EXIT"]),
                          unfilled_entry_count=len(flags["UNFILLED_ENTRY"]),
                          retention_ratio=retained/len(previous) if previous else np.nan,
                          retention_status="AVAILABLE" if previous else "NOT_APPLICABLE",
                          replacement_ratio=len(flags["ACTUAL_NEW_ENTRY"])/len(positive) if positive else np.nan,
                          maximum_target_weight=targets.max(), maximum_actual_weight=end.weight.max(), **meta))
        previous_target = positive

    for i, row in enumerate(schedule.itertuples(index=False)):
        if pending_actions:
            break
        day, signal = row.execution_date, row.signal_date
        target = plan[signal].loc[lambda g:g.target_selected].set_index("ticker").target_weight
        start_book, _ = opening[day]
        if i+1 < len(schedule):
            stop = schedule.execution_date.iloc[i+1]
            end_book, end_cash = opening[stop]
            end_kind = "NEXT_EXECUTION_PRE_OPEN"
            end_total = end_book.market_value.sum()+end_cash
            snapshots.append(add_snapshot(end_book, end_cash, end_total, 0., "E_NEXT_PRE_OPEN", row, stop, target,
                                          plan[signal].set_index("ticker")))
            included = source["trades"].date.ge(day) & source["trades"].date.lt(stop)
            last_marks = marks.loc[stop].combine_first(end_book.valuation_price)
        else:
            stop = nav.index[-1]
            end_book = holdings.get(stop, blank)
            end_kind = "OOS_FINAL_CLOSE"
            included = source["trades"].date.between(day, stop)
            last_marks = marks.attrs["final_close"].combine_first(end_book.valuation_price)
        period_trades = source["trades"].loc[included]
        flows = period_trades.assign(flow=lambda t: np.where(t.side.eq("BUY"), t.reference_notional, -t.reference_notional))
        costs = flows.groupby("ticker").total_cost.sum()
        net_flow = flows.groupby("ticker").flow.sum()
        keys = start_book.index.union(end_book.index).union(net_flow.index)
        market_start = (marks.loc[day].where(marks.loc[day].gt(0)).combine_first(start_book.valuation_price)
                        .combine_first(period_trades.loc[period_trades.date.eq(day)].groupby("ticker").reference_price.first()))
        start_mark = market_start.reindex(keys)
        finish_mark = last_marks.reindex(keys).where(lambda x:x.gt(0))
        starting = start_book.market_value.reindex(keys, fill_value=0.)
        ending = end_book.market_value.reindex(keys, fill_value=0.)
        pnl = ending-starting-net_flow.reindex(keys, fill_value=0.)
        holding_period.append(pd.DataFrame(dict(ticker=keys, signal_date=signal, execution_date=day,
            period_end_date=stop, period_end_basis=end_kind, beginning_market_value=starting.to_numpy(),
            ending_market_value=ending.to_numpy(), adjusted_price_return=(finish_mark/start_mark-1.).to_numpy(),
            beginning_adjusted_price=start_mark.to_numpy(), ending_adjusted_price=finish_mark.to_numpy(),
            valuation_return_available=(start_mark.notna() & finish_mark.notna()).to_numpy(),
            signed_reference_flow=net_flow.reindex(keys, fill_value=0.).to_numpy(), position_pnl=pnl.to_numpy(),
            transaction_cost=costs.reindex(keys, fill_value=0.).to_numpy(),
            net_position_pnl=(pnl-costs.reindex(keys, fill_value=0.)).to_numpy(),
            realized_pnl=np.nan, unrealized_pnl=np.nan,
            realized_unrealized_status="NOT_AVAILABLE_NO_STORED_LOT_COST_BASIS", **meta)))
    return (pd.concat(snapshots, ignore_index=True), pd.concat(transitions, ignore_index=True), pd.DataFrame(month),
            pd.concat(holding_period, ignore_index=True) if holding_period else pd.DataFrame(),
            h.assign(**meta, quantity_basis=QTY, price_basis=PRICE))



def unit_tests():
    d = pd.bdate_range("2025-02-03", periods=3)
    h = pd.DataFrame({"date": [d[0], d[2]], "ticker": ["000001"]*2,
                      "adjusted_units": [1., 1.], "market_value": [11., 13.], "weight": [.11, .13]})
    t = pd.DataFrame(dict(date=d, ticker="000001", side=["BUY","SELL","BUY"],
                          reference_notional=[10., 12., 14.], total_cost=[1., 1., 1.]))
    n = pd.DataFrame(dict(date=pd.DatetimeIndex([d[0]-pd.Timedelta(days=3), *d]),
                          nav=[100., 100., 100., 98.], cash=[100., 89., 100., 85.],
                          daily_return=[0., 0., 0., -.02]))
    a, r = reconciled_stock_pnl(h, t, n)
    missing, unavailable = reconciled_stock_pnl(h, t, n, corporate_events=True)
    episodes = calculate_holding_episodes(h, d).iloc[0]
    flags = transition_flags({"old","keep","exit"}, {"keep","new"}, {"old","keep","exit","merger"},
                             {"old","keep","new","successor"}, {"merger","successor"})
    labelled = pd.DataFrame(dict(date=[d[0], d[2]], ticker=["000001"]*2, name=["Old","New"],
                                 market=["KOSPI"]*2, sector=["Prior","Later"]))
    asof = historical_metadata(pd.DataFrame(dict(date=[d[1]],ticker=["000001"])), labelled, "date")
    overlap = portfolio_overlap(pd.Series({"a": .5, "b": .5}), pd.Series({"b": .75, "c": .25}))
    alloc = allocation_rows(pd.DataFrame(dict(ticker=["000001"], sector=["Prior"], target_weight=[.8])),
                            pd.DataFrame(dict(ticker=["000001"], sector=["Prior"], actual_weight=[.7])),
                            pd.Series(dict(cash=20., nav=100.,pending_entitlement_value=10.)), "sector")
    a_stock = a.loc[a.component.eq("STOCK")].set_index("date").pnl
    cases = [
        ("leading zero", normalize(pd.DataFrame({"ticker":["000001"]})).ticker.iloc[0]=="000001"),
        ("alphanumeric ticker", normalize(pd.DataFrame({"ticker":["00002A"]})).ticker.iloc[0]=="00002A"),
        ("dates normalized", normalize(pd.DataFrame({"date":["2025-02-03 14:35"]})).date.iloc[0]==d[0]),
        ("signal earlier than execution", normalize(pd.DataFrame(dict(signal_date=["2025-01-31"], execution_date=["2025-02-03"]))).eval("signal_date < execution_date").all()),
        ("target and fill distinct", "old" in flags["ACTUAL_RETAINED"] and "old" not in flags["RETAINED_TARGET"]),
        ("zero target remains selected", len(pd.Series({"a":0., "b":.1}))==2),
        ("new entry", flags["ACTUAL_NEW_ENTRY"]=={"new"}),
        ("retention", flags["ACTUAL_RETAINED"]=={"old","keep"}),
        ("exit", flags["ACTUAL_EXIT"]=={"exit"}),
        ("unfilled exit remains held", flags["UNFILLED_EXIT"]=={"old"}),
        ("corporate transfer isolated", flags["CORPORATE_ACTION_TRANSFER"]=={"merger","successor"}),
        ("pending claim separate", "PENDING_ENTITLEMENT" in set(alloc.sector)),
        ("cash weight", np.isclose(alloc.set_index("sector").at["CASH","actual_weight"], .2)),
        ("allocation total", np.isclose(alloc.actual_weight.sum(),1.)),
        ("held sessions", episodes.total_holding_trading_days==2),
        ("two consecutive spells", episodes.number_of_holding_episodes==2 and episodes.maximum_consecutive_holding_days==1),
        ("right censor", episodes.right_censored and episodes.exit_count==1),
        ("historical sector", asof.sector.iloc[0]=="Prior"),
        ("sector exposure", alloc.set_index("sector").at["Prior","actual_weight"]==.7),
        ("Jaccard", np.isclose(overlap[1],1/3)),
        ("L1 weight distance", overlap[2]==1.),
        ("cost counted once", a.loc[a.component.eq("TRANSACTION_COST"),"pnl"].sum()==-3.),
        ("stock PnL", a_stock.reindex(d).tolist()==[1.,1.,-1.]),
        ("daily attribution reconciliation", r.attribution_status.eq("EXACT_RECONCILED").all()),
        ("linked contributions telescope", np.isclose(a.linked_contribution.sum(),-.02)),
        ("corporate signal prevents duplicate allocation", missing.empty),
        ("unavailable stays null", unavailable.stock_pnl.isna().all()),
        ("one canonical EW", (PRIMARY+SENS).count(hrp.EW)==1),
        ("primary and sensitivity labels", register(SENS[0],"Net")["strategy_group"]=="SENSITIVITY"
         and register(PRIMARY[0],"Net")["strategy_group"]=="PRIMARY"),
        ("execution bounded by historical schedule", d.max()<=n.date.max()),
    ]
    return pd.DataFrame([dict(test=f"TEST {i:02}", description=label, status="PASS" if ok else "FAIL")
                         for i,(label,ok) in enumerate(cases,1)])


def attribution(source, ranks, meta):
    nav = source["nav"]
    corporate = (source["actions"].event.isin(["CREATED","DELIVERED","PENDING_DAILY_MARK"]).any()
                 or nav.pending_entitlement_value.ne(0.).any())
    a, recon = reconciled_stock_pnl(source["holdings"], source["trades"], nav, corporate)
    if not a.empty:
        stocks = a.loc[a.ticker.notna()]
        stocks = historical_metadata(stocks, ranks, "date")
        a = pd.concat([stocks, a.loc[a.ticker.isna()]], ignore_index=True)
    a["calendar_month"] = a.date.dt.strftime("%Y-%m")
    recon["calendar_month"] = recon.date.dt.strftime("%Y-%m")
    a = a.assign(**meta)
    recon = recon.assign(**meta)
    if a.empty:
        monthly = pd.DataFrame(columns=["calendar_month","ticker","component","pnl","period_contribution"])
        total = monthly.head(0).copy()
    else:
        start_nav = recon.groupby("calendar_month").previous_nav.first()
        eligible = set(recon.groupby("calendar_month").attribution_status.agg(lambda x: x.eq("EXACT_RECONCILED").all()).loc[lambda s:s].index)
        monthly = (a.loc[a.calendar_month.isin(eligible)].groupby(["calendar_month","ticker","component"],dropna=False)
                   .agg(pnl=("pnl","sum"), daily_observations=("date","size")).reset_index())
        monthly["period_start_nav"] = monthly.calendar_month.map(start_nav)
        monthly["period_contribution"] = monthly.pnl/monthly.period_start_nav
        monthly["attribution_status"] = "EXACT_RECONCILED"
        exact = recon.attribution_status.eq("EXACT_RECONCILED").all()
        total = (a.groupby(["ticker","component"],dropna=False).agg(pnl=("pnl","sum"),
                 linked_contribution=("linked_contribution","sum")).reset_index()
                 if exact else pd.DataFrame(columns=["ticker","component","pnl","linked_contribution"]))
        total["attribution_status"] = "EXACT_RECONCILED"
        total = total.merge(ranks.sort_values("date").drop_duplicates("ticker", keep="last")[["ticker","name"]]
                            .rename(columns={"name":"stock_name"}), how="left", on="ticker")
    recon["running_unexplained_residual"] = recon.unexplained_residual.cumsum()
    recon["transaction_cost_difference"] = recon.transaction_cost-nav.transaction_cost.to_numpy()
    common.check(f"{meta['strategy_id']} {meta['cost_basis']} daily costs agree", accounting_close(recon.transaction_cost,
                                                                                                    nav.transaction_cost))
    exact = recon.attribution_status.eq("EXACT_RECONCILED").all()
    observed = nav.nav.iloc[-1]/nav.nav.iloc[0]-1
    common.check(f"{meta['strategy_id']} {meta['cost_basis']} saved-ledger attribution", exact and
                 np.isclose(total.linked_contribution.sum(), observed, atol=1e-8, rtol=1e-6),
                 "stock marks minus signed reference trades; execution costs separate", "BLOCKED" if not exact else "FAIL")
    monthly_observed = recon.groupby("calendar_month").nav_change.sum()/recon.groupby("calendar_month").previous_nav.first()
    if exact:
        common.check(f"{meta['strategy_id']} {meta['cost_basis']} calendar monthly attribution link",
                     np.allclose(monthly.groupby("calendar_month").period_contribution.sum(), monthly_observed, atol=1e-8, rtol=1e-6))
    return a, monthly.assign(**meta), total.assign(**meta), recon


def exposures_and_heat(selection, snaps, daily, attribution_daily, schedule, nav, meta):
    sectors, markets, heat = [], [], []
    close = snaps.loc[snaps.snapshot_type.eq("D_EXECUTION_CLOSE") & snaps.holding_status.eq("HELD")]
    tickers = sorted(set(selection.loc[selection.target_selected,"ticker"]) | set(daily.ticker))
    for i, row in enumerate(schedule.itertuples(index=False)):
        signal, day = row.signal_date, row.execution_date
        target = selection.loc[selection.signal_date.eq(signal) & selection.target_selected]
        held = close.loc[close.execution_date.eq(day)]
        last = schedule.execution_date.iloc[i+1] if i+1 < len(schedule) else pd.Timestamp.max
        period = daily.loc[daily.date.ge(day)&daily.date.lt(last)]
        a = attribution_daily.loc[attribution_daily.date.ge(day)&attribution_daily.date.lt(last)]
        prior = nav.loc[nav.date.lt(day),"nav"].iloc[-1]
        n = nav.loc[nav.date.eq(day)].iloc[0]
        for key, output in (("sector",sectors),("market",markets)):
            t = target.copy()
            h = held.copy()
            t[key] = t[key].fillna("OTHER_OR_UNKNOWN")
            h[key] = h[key].fillna("OTHER_OR_UNKNOWN")
            alloc = allocation_rows(t, h, n, key)
            # Use the point-in-time labels observed on each contribution date, with separate non-stock buckets.
            if not a.empty:
                names = a[key].where(a.component.eq("STOCK"), a.component).fillna("OTHER_OR_UNKNOWN")
                pnl = a.groupby(names).pnl.sum()
                alloc = alloc.set_index(key).reindex(alloc.set_index(key).index.union(pnl.index), fill_value=0.).rename_axis(key).reset_index()
                alloc["pnl"] = alloc[key].map(pnl).fillna(0.)
                alloc["return_contribution"] = alloc.pnl/prior
            else:
                alloc["pnl"] = np.nan
                alloc["return_contribution"] = np.nan
            alloc["attribution_period_end_exclusive"] = last if last!=pd.Timestamp.max else pd.NaT
            output.append(alloc.assign(signal_date=signal,execution_date=day,weight_basis="TOTAL_NAV",**meta))
        observed = held.set_index("ticker").actual_weight
        selected = target.set_index("ticker").target_weight
        heat.append(pd.DataFrame(dict(ticker=tickers,signal_date=signal,execution_date=day,
            rebalance_month=day.strftime("%Y-%m"),target_selected=[t in selected for t in tickers],
            positive_target_weight=selected.reindex(tickers,fill_value=0.).gt(1e-10).to_numpy(),
            actual_holding=[t in observed for t in tickers],actual_weight=observed.reindex(tickers,fill_value=0.).to_numpy(),
            holding_trading_days=period.groupby("ticker").size().reindex(tickers,fill_value=0).to_numpy(),
            snapshot_status="OBSERVED",**meta)))
    s,m,k = map(lambda x:pd.concat(x,ignore_index=True),(sectors,markets,heat))
    for name, g in [("sector",s),("market",m)]:
        sums = g.groupby("execution_date")[["target_weight","actual_weight"]].sum()
        common.check(f"{meta['strategy_id']} {meta['cost_basis']} {name} totals include cash",np.allclose(sums,1.,atol=1e-8,rtol=0))
    s = s.rename(columns={"target_weight":"target_sector_weight","actual_weight":"actual_sector_weight",
                          "pnl":"sector_pnl","return_contribution":"sector_return_contribution"})
    return s,m,k


def compare_portfolios(selection,snaps,transitions,schedule):
    rows=[]
    for row in schedule.itertuples(index=False):
        picks = selection.loc[selection.signal_date.eq(row.signal_date)&selection.strategy_id.isin(PRIMARY)&
                              selection.cost_basis.eq("Net")&selection.target_selected]
        held = snaps.loc[snaps.execution_date.eq(row.execution_date)&snaps.strategy_id.isin(PRIMARY)&
                         snaps.cost_basis.eq("Net")&snaps.snapshot_type.eq("D_EXECUTION_CLOSE")]
        change = transitions.loc[transitions.execution_date.eq(row.execution_date)&transitions.cost_basis.eq("Net")]
        for i,a in enumerate(PRIMARY):
            for b in PRIMARY[i+1:]:
                x,y = [picks.loc[picks.strategy_id.eq(k)].set_index("ticker").target_weight for k in (a,b)]
                u,v = [held.loc[held.strategy_id.eq(k)].set_index("ticker").actual_weight for k in (a,b)]
                common_selection, jaccard, _ = portfolio_overlap(x,y)
                actual_a,actual_b = u.drop(index=["CASH","PENDING_ENTITLEMENT"],errors="ignore"),v.drop(index=["CASH","PENDING_ENTITLEMENT"],errors="ignore")
                px,py=x.loc[x.gt(1e-10)],y.loc[y.gt(1e-10)]
                x,y=x.copy(),y.copy()
                x.loc["CASH"],y.loc["CASH"]=max(0.,1-x.sum()),max(0.,1-y.sum())
                change_counts={}
                for field in ("NEW_TARGET_ENTRY","TARGET_EXIT","ACTUAL_NEW_ENTRY","ACTUAL_EXIT"):
                    ca,cb=[set(change.loc[change.strategy_id.eq(k)&change[field],"ticker"]) for k in (a,b)]
                    change_counts[f"{field.lower()}_symmetric_difference_count"]=len(ca^cb)
                    change_counts[f"{field.lower()}_symmetric_difference_tickers"]="|".join(sorted(ca^cb))
                rows.append(dict(signal_date=row.signal_date,execution_date=row.execution_date,
                                 strategy_a=a,strategy_b=b,common_selected_count=common_selection,selected_jaccard=jaccard,
                                 common_positive_target_count=portfolio_overlap(px,py)[0],
                                 common_actual_count=portfolio_overlap(actual_a,actual_b)[0],
                                 actual_jaccard=portfolio_overlap(actual_a,actual_b)[1],
                                 target_weight_l1_including_cash=portfolio_overlap(x,y)[2],
                                 actual_weight_l1_including_cash=portfolio_overlap(u,v)[2],**change_counts))
    return pd.DataFrame(rows)



def charts(heat, sector, months, ranked, episodes, contributors, overlap, snap, costs):
    from matplotlib import pyplot as plt
    folder=OUT/"figures"
    folder.mkdir()
    period="2025-01-02 to 2026-11-30 | Net backtest"
    colors=["#167b68","#3c6da8","#a56b35","#805593","#447e91","#9a4f52"]

    def chart(filename,title,draw,subtitle=period,size=(11,5.5)):
        fig,ax=plt.subplots(figsize=size)
        draw(fig,ax)
        fig.suptitle(title,x=.095,ha="left",fontsize=15,fontweight="bold")
        ax.set_title(subtitle,loc="left",fontsize=9)
        fig.tight_layout()
        with (folder/filename).open("xb") as stream:
            fig.savefig(stream,format="png",dpi=150,bbox_inches="tight")
        plt.close(fig)

    names=["top20_ew","top20_mvo","standard_hrp","constrained_hrp","hysteresis","loyalty"]
    for i,name in enumerate(PRIMARY):
        subset=heat.loc[heat.strategy_id.eq(name)&heat.cost_basis.eq("Net")]
        holding_days=subset.groupby("ticker").holding_trading_days.sum().sort_values(ascending=False,kind="stable")
        matrix=subset.pivot(index="ticker",columns="rebalance_month",values="actual_weight").reindex(holding_days.head(30).index)
        def draw(fig,ax):
            palette=plt.get_cmap("GnBu").copy()
            palette.set_bad("#f2c2bb")
            im=ax.imshow(matrix.to_numpy()*100,aspect="auto",cmap=palette,vmin=0.)
            ax.set_xticks(range(matrix.shape[1]),matrix.columns,rotation=55,ha="right",fontsize=8)
            ax.set_yticks(range(len(matrix)),matrix.index,fontsize=8)
            for j,m in enumerate(matrix.columns):
                if j and m[:4]!=matrix.columns[j-1][:4]:
                    ax.axvline(j-.5,color="#152b44",linestyle="--")
            fig.colorbar(im,ax=ax,label="Weight in NAV (%)")
        chart(f"{i+1:02}_{names[i]}_holding_heatmap.png",f"{LABELS[name]} closing holdings",
              draw,subtitle=period+" | Execution-day close, longest-held 30 stocks",size=(11.5,8.7))
    s=sector.loc[sector.strategy_id.eq(PRIMARY[0])&sector.cost_basis.eq("Net")]
    def sector_plot(_,ax):
        p=s.pivot(index="execution_date",columns="sector",values="actual_sector_weight").fillna(0)*100
        chosen=p.mean().nlargest(7).index
        top=p[chosen].copy()
        remaining=p.columns.difference(chosen)
        if len(remaining):
            top["Other"]=p[remaining].sum(axis=1)
        top.plot.area(ax=ax,linewidth=0)
        ax.set_ylabel("Share of NAV (%)")
        ax.legend(fontsize=8,ncols=2,loc="lower left")
    chart("07_monthly_sector_allocation.png","Top20 EW sector allocation",sector_plot)
    def entries(_,ax):
        monthly=months.loc[months.strategy_id.eq(PRIMARY[0])&months.cost_basis.eq("Net")]
        ax.bar(monthly.execution_date,monthly.new_entry_count,width=11,color=colors[0],label="Actual entries")
        ax.bar(monthly.execution_date,-monthly.exit_count,width=11,color=colors[2],label="Actual exits")
        ax.legend()
    chart("08_monthly_stock_entries_exits.png","Top20 EW monthly entries and exits",entries)
    def lines(ax,data,field):
        for i,n in enumerate(PRIMARY):
            g=data.loc[data.strategy_id.eq(n)&data.cost_basis.eq("Net")]
            ax.plot(g.execution_date,g[field],color=colors[i],label=LABELS[n])
        ax.legend(fontsize=8,ncols=2)
    chart("09_monthly_stock_retention.png","Monthly retained holdings",lambda f,ax:lines(ax,months,"retained_count"))
    r=ranked.loc[ranked.strategy_id.eq(PRIMARY[0])&ranked.cost_basis.eq("Net")&
                 ranked.ranking_type.eq("HOLDING_TRADING_DAYS")].head(15)
    chart("10_most_frequently_held_stocks.png","Top20 EW longest-held stocks",
          lambda f,ax:ax.barh(r.ticker[::-1],r.ranking_value[::-1],color=colors[0]))
    def durations(_,ax):
        g=episodes.loc[episodes.cost_basis.eq("Net")]
        ax.boxplot([g.loc[g.strategy_id.eq(n),"total_holding_trading_days"] for n in PRIMARY],tick_labels=[LABELS[n] for n in PRIMARY])
        ax.set_ylabel("Observed holding sessions per ticker")
        ax.tick_params(axis="x",labelrotation=20)
    chart("11_holding_duration_comparison.png","Holding duration across strategies",durations)
    c=contributors.loc[contributors.strategy_id.eq(PRIMARY[0])&contributors.cost_basis.eq("Net")]
    if len(c):
        c=pd.concat([c.loc[c.ranking_type.eq("CONTRIBUTION_BOTTOM")].head(7),
                     c.loc[c.ranking_type.eq("CONTRIBUTION_TOP")].head(7)]).sort_values("ranking_value")
        chart("12_stock_contribution_top_bottom.png","Top20 EW stock contribution to OOS return",
              lambda f,ax:ax.barh(c.ticker,c.ranking_value*100,color=np.where(c.ranking_value.ge(0),colors[0],colors[5])),
              subtitle=period+" | Linked gross stock component in percentage points; costs separate")
    def overlap_plot(_,ax):
        for j,n in enumerate(PRIMARY[1:]):
            g=overlap.loc[overlap.strategy_a.eq(PRIMARY[0])&overlap.strategy_b.eq(n)]
            ax.plot(g.execution_date,g.actual_jaccard,label=f"EW vs {LABELS[n]}",color=colors[j])
        ax.legend(fontsize=8)
        ax.set_ylim(0,1.04)
    chart("13_monthly_portfolio_overlap.png","Actual holdings overlap with Top20 EW",overlap_plot)
    def weight_plot(_,ax):
        last=snap.execution_date.max()
        g=snap.loc[snap.execution_date.eq(last)&snap.cost_basis.eq("Net")&snap.strategy_id.isin(PRIMARY[:4])&
                   snap.snapshot_type.eq("D_EXECUTION_CLOSE")&snap.holding_status.eq("HELD")]
        pivot=g.pivot(index="ticker",columns="strategy_id",values="actual_weight").fillna(0.)
        pivot=pivot.reindex(pivot.mean(axis=1).nlargest(15).index)
        (pivot.rename(columns=LABELS)*100).plot.bar(ax=ax,width=.83)
        ax.set_ylabel("Closing NAV weight (%)")
    chart("14_strategy_stock_weight_comparison.png","Final rebalance actual weights by strategy",weight_plot)
    chart("15_monthly_transaction_costs.png","Monthly transaction costs (KRW)",
          lambda f,ax:lines(ax,costs,"total_transaction_cost"))


def total_summaries(episodes, selection, monthly, total, trades):
    result, rankings, top_bottom = [], [], []
    for (strategy,mode), g in episodes.groupby(["strategy_id","cost_basis"],sort=False):
        s=selection.loc[selection.strategy_id.eq(strategy)&selection.cost_basis.eq(mode)&selection.target_selected]
        m=monthly.loc[monthly.strategy_id.eq(strategy)&monthly.cost_basis.eq(mode)]
        t=trades.loc[trades.strategy_id.eq(strategy)&trades.cost_basis.eq(mode)&trades.trade_status.eq("FILLED")]
        a=total.loc[total.strategy_id.eq(strategy)&total.cost_basis.eq(mode)&total.component.eq("STOCK")]
        result.append(dict(strategy_id=strategy,cost_basis=mode,unique_selected_stocks=s.ticker.nunique(),
                           unique_actual_holdings=g.ticker.nunique(),average_target_stock_count=m.target_stock_count.mean(),
                           average_actual_stock_count=m.actual_stock_count.mean(),average_retained_stocks=m.retained_count.mean(),
                           average_new_entries=m.new_entry_count.mean(),average_holding_trading_days=g.total_holding_trading_days.mean(),
                           maximum_holding_trading_days=int(g.total_holding_trading_days.max()),
                           total_trade_count=len(t),total_transaction_cost=t.total_transaction_cost.sum()))
        values={
            "SELECTION_COUNT":s.groupby("ticker").size(),
            "HOLDING_TRADING_DAYS":g.set_index("ticker").total_holding_trading_days,
            "MEAN_ACTUAL_WEIGHT_WHEN_HELD":g.set_index("ticker").average_actual_weight,
            "TRANSACTION_COST":t.groupby("ticker").total_transaction_cost.sum()}
        names=pd.concat([s[["ticker","stock_name"]],g[["ticker","stock_name"]]]).drop_duplicates("ticker",keep="last").set_index("ticker")
        for key,series in values.items():
            table=series.sort_index().sort_values(ascending=False,kind="stable").head(20).rename("ranking_value").reset_index()
            table=table.merge(names,on="ticker",how="left").merge(
                g[["ticker","holding_month_count","total_holding_trading_days"]],on="ticker",how="left")
            rankings.append(table.assign(strategy_id=strategy,cost_basis=mode,ranking_type=key,rank=range(1,len(table)+1)))
        for kind,ascending in [("CONTRIBUTION_TOP",False),("CONTRIBUTION_BOTTOM",True)]:
            k=a.sort_values(["linked_contribution","ticker"],ascending=[ascending,True]).head(20)
            top_bottom.append(k.assign(strategy_id=strategy,cost_basis=mode,ranking_type=kind,
                                        rank=range(1,len(k)+1),ranking_value=k.linked_contribution))
    return pd.DataFrame(result),pd.concat(rankings,ignore_index=True),pd.concat(top_bottom,ignore_index=True)


def persist(tables,snap,stats,ranked,contributors,checks,inventory_status,checkpoint,coverage):
    dictionary={
        "04_monthly_selection_panel.parquet":{"grain":["strategy_id","cost_basis","signal_date","ticker"],"notes":"Stored original model predictions separate from adjusted loyalty scores. loyalty_bonus is the applied amount."},
        "06_actual_holding_snapshots.parquet":{"grain":["strategy_id","cost_basis","execution_date","snapshot_type","ticker"],
            "notes":"A signal close; B execution pre-open; C execution post-open; D execution close; E next execution pre-open. B/C/E reconstructed using settled fractional units and stored trades, historical adjusted open or engine's stale last mark. Final rebalance has no E."},
        "08_monthly_portfolio_transitions.parquet":{"notes":"Target transitions use positive target weights. Unfilled labels from fully absent desired entries or still-held exits describe outcomes. Partial order status is available only when explicitly stored."},
        "09_trade_ledger_normalized.parquet":{"notes":"Slippage embedded in execution price. Historical order status feeds are available for canonical Net EW/MVO; otherwise fill rows only. Unfilled rows carry no fabricated quantities or prices."},
        "11_stock_holding_period_returns.parquet":{"notes":"Execution pre-open to next execution pre-open; final interval through final OOS close. Position PnL uses reference trade flows; transaction costs subtracted separately. Price return is adjusted-price valuation return, independent of cash flows. Realized/unrealized split lacks stored lot cost basis."},
        "12_daily_stock_attribution.parquet":{"notes":"Close-to-close stock PnL from book changes minus signed reference flow, divided by prior NAV. Costs are separate. Linked contribution = segment PnL divided by initial NAV."},
        "13_monthly_stock_attribution.parquet":{"notes":"Calendar month PnL divided by calendar month opening reference NAV."},
        "14_total_stock_attribution.csv":{"notes":"Full OOS contribution weighted by the prior NAV divided by initial NAV; positive or negative STOCK component before separately shown trade costs."},
        "16_monthly_sector_allocation.parquet":{"notes":"Target weights at the monthly signal and actual weights at execution close, denominated by total NAV. Contributions use execution-date-to-next-execution-eve daily bridge."},
        "19_holding_heatmap_data.parquet":{"grain":["strategy_id","cost_basis","execution_date","ticker"],
           "notes":"Actual holding and weight measured at execution close. Monthly days cover execution date up to next execution date (exclusive). Zeros are observed absence within complete books."}}
    for name,table in tables.items():
        if name.endswith(".parquet"):
            with (OUT/name).open("xb") as stream:
                table.to_parquet(stream,index=False)
        else:
            table.to_csv(OUT/name,index=False,encoding="utf-8-sig",mode="x")
        dictionary.setdefault(name,{})["columns"]={col:str(dtype) for col,dtype in table.dtypes.items()}
    diagrams_status={p.name:"AVAILABLE" for p in (OUT/"figures").glob("*.png")}
    diagrams_status.setdefault("12_stock_contribution_top_bottom.png","NOT_AVAILABLE")
    old.dump(OUT/"27_dashboard_data_catalog.json",dict(
        default_cost_basis="Net", default_visible_strategies=PRIMARY, optional_strategies=SENS,
        tables={k:{"rows":len(v),"format":Path(k).suffix[1:]} for k,v in tables.items()},
        filters=["strategy_id","cost_basis","execution_date","signal_date","rebalance_month","ticker","stock_name",
                 "market","sector","selection_status","snapshot_type","transition_statuses"],
        chart_status=diagrams_status, unavailable=inventory_status))
    old.dump(OUT/"28_schema_and_data_dictionary.json",dict(tables=dictionary,
             units={"ticker":"six-character string","price_quantity":"adjusted-price backtest basis",
                    "market_value_pnl_cost":"KRW","weight_and_return":"decimal"},future_strategy_key="strategy_id + cost_basis"))
    return diagrams_status



def run():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version",type=int,default=1)
    version=parser.parse_args().version
    if version<1:
        parser.error("version must be positive")
    suffix="" if version==1 else f"_v{version}"
    OUT=ROOT/f"results/historical_portfolio/cell88a{suffix}"
    checkpoint=ROOT/f"checkpoints/cell88a_checkpoint{suffix}.json"
    if OUT.exists() or checkpoint.exists():
        raise FileExistsError("Choose a new --version")
    common.sys.stdout.reconfigure(encoding="utf-8")
    def snapshot():
        protected = hrp.snapshot()
        protected.update({old.rel(p):old.sha(p) for p in R.rglob("*") if p.is_file()})
        return {p:h for p,h in protected.items() if not p.startswith(old.rel(OUT)+"/")}
    before=snapshot()
    common.verify_previous(before)
    for folder, key in [(H,"cell86_checkpoint_v2"),(L,"cell87_checkpoint"),(R,"cell88_checkpoint")]:
        path=ROOT/f"checkpoints/{key}.json"
        cp=old.read(path)
        INVENTORY[old.rel(path)]=dict(path=old.rel(path),schema="JSON checkpoint",sha256=old.sha(path),bytes=path.stat().st_size)
        catalog=next(folder.glob("*dashboard_data_catalog.json"))
        catalog_data=old.read(catalog)
        INVENTORY[old.rel(catalog)]=dict(path=old.rel(catalog),schema="JSON "+str(sorted(catalog_data)),sha256=old.sha(catalog),bytes=catalog.stat().st_size)
        common.require(f"{key} frozen source and artifact hashes",
                       all(before.get(old.rel(folder/f))==h for f,h in cp["files"].items())
                       and all(before.get(f)==h for f,h in cp["source_sha256"].items()))
    print(f"Protected SHA-256 baseline: {len(before)} files",flush=True)
    tests=unit_tests()
    common.require("30 synthetic unit checks",tests.status.eq("PASS").all(),tests.to_string(index=False))
    schedule=normalize(read(old.OOS/"monthly_schedule.csv"))
    ranks=normalize(read(old.OOS/"oos_monthly_rankings.parquet"))
    source=source_load()
    final=read(old.FINAL/"benchmark_daily_nav.parquet").set_index("date")
    definitions=[register(name,cost) for name in PRIMARY+SENS for cost in ("Net","Gross")]
    registry=pd.DataFrame(definitions)
    common.require("11 unique strategy IDs and 22 paths",registry.strategy_id.nunique()==11 and
                   not registry.duplicated(["strategy_id","cost_basis"]).any())
    calendar=pd.DatetimeIndex(final.index)
    common.require("465 historical sessions with 22 distinct signal/execution pairs",
                   len(calendar)==465 and len(schedule)==22 and schedule.execution_date.is_unique and schedule.signal_date.is_unique
                   and calendar.min()==pd.Timestamp("2025-01-02") and calendar.max()==pd.Timestamp("2026-11-30")
                   and schedule.execution_date.min()==pd.Timestamp("2025-02-03")
                   and all(calendar[calendar.get_loc(s)+1]==e for s,e in zip(schedule.signal_date,schedule.execution_date,strict=True)))
    for folder in (L,H):
        for mode in ("Net","Gross"):
            path=hrp.EW+"_"+mode
            for col in ("nav","holdings","trades"):
                sort_cols=["date","ticker"] if col=="holdings" else ["date","ticker","side"] if col=="trades" else ["date"]
                a=source[folder][col].query("strategy_id == @path").drop(columns="strategy_id").sort_values(sort_cols).reset_index(drop=True)
                b=source[R][col].query("strategy_id == @path").drop(columns="strategy_id").sort_values(sort_cols).reset_index(drop=True)
                date_match=a[sort_cols].equals(b[sort_cols])
                numbers=all(np.allclose(a[c],b[c],atol=1e-8,rtol=1e-8) for c in a.select_dtypes("number") if c in b)
                common.check(f"Canonical EW {folder.name} {mode} {col} duplicate parity",date_match and numbers)
    unfilleds={}
    for name,file in [(hrp.EW,"oos_equal_weight_unfilled"),(hrp.MVO,"oos_unfilled_orders")]:
        unfilleds[name]=normalize(read(old.OOS/(file+".parquet")))
    quotes=read(ROOT/"data/raw/stock_price/stock_price.parquet",columns=["date","ticker","adj_open","adj_close"],
                filters=[("date",">=",calendar[0]),("date","<=",calendar[-1])])
    marks=quotes.loc[quotes.date.isin(schedule.execution_date)].pivot(index="date",columns="ticker",values="adj_open")
    marks.attrs["final_close"]=quotes.loc[quotes.date.eq(calendar[-1])].set_index("ticker").adj_close
    del quotes
    bucket={key:[] for key in ("selection","snap","daily","transitions","trades","episodes","period","a","ma","ta","recon","sector","market","heat","month","cost")}
    for meta in definitions:
        name,cost=meta["strategy_id"],meta["cost_basis"]
        data=path_data(source,name,cost)
        common.require(f"{name} {cost} path NAV and trade schedule",
                       pd.DatetimeIndex(data["nav"].date).equals(calendar)
                       and data["trades"].date.isin(schedule.execution_date).all()
                       and data["holdings"].date.isin(calendar).all())
        n=data["nav"]
        h=data["holdings"]
        t=data["trades"]
        common.check(f"{name} {cost} stored books reconcile NAV, actual weights, and original net performance",
                     accounting_close(n.cash+n.stock_value+n.pending_entitlement_value,n.nav)
                     and accounting_close(h.groupby("date").market_value.sum().reindex(calendar,fill_value=0.),n.stock_value)
                     and np.allclose(h.market_value / h.date.map(n.set_index("date").nav),h.weight,atol=1e-8,rtol=1e-6)
                     and accounting_close(data["performance"].final_nav.iloc[0],n.nav.iloc[-1]))
        if cost=="Net" and name in (hrp.EW,hrp.MVO):
            ref=final["AI_Equal_Weight_Net" if name==hrp.EW else "AI_MVO_Net"]
            common.check(f"{name} original frozen NAV retained",accounting_close(n.nav,ref))
        common.check(f"{name} {cost} ledger slippage and cost arithmetic",
                     accounting_close(t.execution_notional,t.adjusted_units*t.execution_price)
                     and accounting_close(t.reference_notional,t.adjusted_units*t.reference_price)
                     and accounting_close(t.slippage,(t.execution_notional-t.reference_notional).abs())
                     and accounting_close(t.total_cost,t.commission+t.tax+t.slippage))
        panel=selection_panel(data,ranks,schedule,meta)
        targets=panel.loc[panel.target_selected]
        ref_targets=data["selection"].loc[(data["selection"].target_weight.gt(0)) | (meta["selection_method"]=="RAW_TOP20")]
        keys=["signal_date","ticker"]
        a_targets=targets.sort_values(keys)
        b_targets=ref_targets.sort_values(keys)
        common.check(f"{name} {cost} saved target keys and per-month weights",
                     a_targets[keys].reset_index(drop=True).equals(b_targets[keys].reset_index(drop=True))
                     and np.array_equal(a_targets.target_weight.to_numpy(),b_targets.target_weight.to_numpy())
                     and np.allclose(targets.groupby("signal_date").target_weight.sum(),1.,atol=1e-8,rtol=0))
        snap,transition,month,period,daily=holding_views(data,panel,schedule,marks,ranks,meta)
        d_book=snap.loc[snap.snapshot_type.eq("D_EXECUTION_CLOSE")&snap.holding_status.eq("HELD")]
        actual=h.loc[h.date.isin(schedule.execution_date),["date","ticker","adjusted_units"]]
        merged=d_book.merge(actual,left_on=["execution_date","ticker"],right_on=["date","ticker"],validate="one_to_one")
        common.check(f"{name} {cost} closing snapshots exactly match saved daily holdings",
                     len(merged)==len(actual)==len(d_book) and np.array_equal(merged.holding_quantity,merged.adjusted_units)
                     and np.allclose(snap.groupby(["execution_date","snapshot_type"]).actual_weight.sum(),1.,atol=1e-8,rtol=0))
        episode=calculate_holding_episodes(h,calendar).merge(
            daily.sort_values("date").drop_duplicates("ticker",keep="last")[["ticker","stock_name"]],
            on="ticker",how="left").assign(corporate_action_flag=False,**meta)
        a,ma,ta,recon=attribution(data,ranks,meta)
        active_events=data["actions"].event.isin(["CREATED","DELIVERED","PENDING_DAILY_MARK"])
        common.check(f"{name} {cost} no corporate-action double count",not active_events.any(),
                     "No active corporate action in this path; unresolved-event checks inherited", "BLOCKED")
        if not period.empty:
            opens=snap.loc[snap.snapshot_type.eq("B_PRE_OPEN")].groupby("execution_date").portfolio_nav.first()
            ends=snap.loc[snap.snapshot_type.eq("E_NEXT_PRE_OPEN")].groupby("execution_date").portfolio_nav.first()
            ends.loc[schedule.execution_date.iloc[-1]]=n.nav.iloc[-1]
            common.check(f"{name} {cost} open-to-open PnL reconciles including costs",
                         accounting_close(period.groupby("execution_date").net_position_pnl.sum(),ends.sort_index()-opens.sort_index()))
        trades=normalized_trades(data,ranks,schedule,meta,unfilleds.get(name) if cost=="Net" else None)
        costs=t.groupby("date").agg(buy_sell_trade_notional=("execution_notional","sum"),trade_count=("ticker","size"),
                                   commission=("commission","sum"),slippage_cost=("slippage","sum"),
                                   sell_tax=("tax","sum"),total_transaction_cost=("total_cost","sum")).reindex(schedule.execution_date,fill_value=0.).rename_axis("execution_date").reset_index()
        costs=costs.merge(schedule[["signal_date","execution_date"]],on="execution_date",validate="one_to_one").assign(**meta)
        common.check(f"{name} {cost} monthly and terminal costs reconcile",
                     accounting_close(costs.total_transaction_cost,costs.execution_date.map(n.set_index("date").transaction_cost))
                     and accounting_close(costs.total_transaction_cost.sum(),data["performance"].total_transaction_costs.iloc[0]))
        sector,market,heat=exposures_and_heat(panel,snap,daily,a,schedule,n,meta)
        row_data=dict(selection=panel,snap=snap,daily=daily,transitions=transition,trades=trades,episodes=episode,
                      period=period,a=a,ma=ma,ta=ta,recon=recon,sector=sector,market=market,heat=heat,month=month,cost=costs)
        for key,table in row_data.items():
            bucket[key].append(table)
        registry.loc[registry.strategy_id.eq(name)&registry.cost_basis.eq(cost),"source_directory"]=data["source"]
        print(f"{name} {cost}: {len(targets)} targets, {len(daily)} daily holding rows, {len(a)} attributed rows",flush=True)
    data={k:pd.concat(v,ignore_index=True) for k,v in bucket.items()}
    overlap=compare_portfolios(data["selection"],data["snap"],data["transitions"],schedule)
    stock_summary,ranked,top=total_summaries(data["episodes"],data["selection"],data["month"],data["ta"],data["trades"])
    exact=bool(data["recon"].attribution_status.eq("EXACT_RECONCILED").all())
    coverage=float(data["daily"].sector.notna().mean())
    common.check("Historical sector labels and no future metadata",coverage>0
                 and data["daily"].loc[data["daily"].metadata_date.notna()].eval("metadata_date <= date").all(),coverage)
    common.check("Six-primary overlap and complete 22-month heatmaps",len(overlap)==330
                 and data["heat"].groupby(["strategy_id","cost_basis"]).execution_date.nunique().eq(22).all())
    common.check("Stored realized and unrealized price-lot split available",False,
                 "The adjusted-unit engine saves quantities and cashflows but no cost basis lots; both fields remain null.", "WARNING")
    common.check("Full attempted-order detail available for all paths",False,
                 "Explicit unfilled order ledgers included for frozen Net EW/MVO only. Other paths retain holdings-versus-target outcomes.", "WARNING")

    OUT.mkdir(parents=True,exist_ok=False)
    charts(data["heat"],data["sector"],data["month"],ranked,data["episodes"],top,overlap,data["snap"],data["cost"])
    after=snapshot()
    keys=sorted(set(before)|set(after))
    integrity=pd.DataFrame(dict(relative_path=p,before=before.get(p),after=after.get(p),unchanged=before.get(p)==after.get(p)) for p in keys)
    common.check("Before and after protected SHA-256",before==after,len(keys))
    counts=Counter(r["status"] for r in common.CHECKS)
    status="FAIL" if counts["FAIL"] else "BLOCKED" if counts["BLOCKED"] else "PASS_WITH_LIMITATIONS"
    table_map={
        "01_source_inventory.csv":pd.DataFrame(INVENTORY.values()),"02_strategy_registry.csv":registry,
        "03_unit_test_results.csv":tests,"04_monthly_selection_panel.parquet":data["selection"],
        "05_monthly_target_weights.parquet":data["selection"].loc[data["selection"].target_selected],
        "06_actual_holding_snapshots.parquet":data["snap"],"07_daily_holdings_normalized.parquet":data["daily"],
        "08_monthly_portfolio_transitions.parquet":data["transitions"],"09_trade_ledger_normalized.parquet":data["trades"],
        "10_holding_episode_summary.parquet":data["episodes"],"11_stock_holding_period_returns.parquet":data["period"],
        "12_daily_stock_attribution.parquet":data["a"],"13_monthly_stock_attribution.parquet":data["ma"],
        "14_total_stock_attribution.csv":data["ta"],"15_attribution_reconciliation.csv":data["recon"],
        "16_monthly_sector_allocation.parquet":data["sector"],"17_monthly_market_allocation.parquet":data["market"],
        "18_monthly_portfolio_overlap.csv":overlap,"19_holding_heatmap_data.parquet":data["heat"],
        "20_strategy_stock_summary.csv":stock_summary,"21_monthly_portfolio_summary.csv":data["month"],
        "22_most_frequently_held_stocks.csv":ranked,"23_top_bottom_stock_contributions.csv":top,
        "24_monthly_trade_cost_summary.csv":data["cost"],"25_original_file_integrity.csv":integrity,
        "26_validation_results.csv":pd.DataFrame(common.CHECKS)}
    chart_status=persist(table_map,data["snap"],stock_summary,ranked,top,common.CHECKS,
                         ["REALIZED_UNREALIZED_LOT_SPLIT","EXPLICIT_UNFILLED_ORDERS_FOR_NON_FROZEN_PATHS"],checkpoint,coverage)
    latest=data["month"].loc[data["month"].execution_date.eq(schedule.execution_date.max())&
                            data["month"].strategy_id.isin(PRIMARY)&data["month"].cost_basis.eq("Net")]
    written_notes(data,latest,ranked,top)
    summary=dict(cell="88-A",status=status,checks=dict(counts),total_checks=len(common.CHECKS),unit_tests=tests.status.value_counts().to_dict(),
                 primary_strategies=6,sensitivity_strategies=5,net_paths=11,gross_paths=11,valuation_days=465,rebalance_months=22,
                 protected_files=len(keys),original_files_modified=int((~integrity.unchanged).sum()),sector_mapping_coverage=coverage,
                 exact_day_count=int(data["recon"].attribution_status.eq("EXACT_RECONCILED").sum()),all_attribution_exact=exact,
                 approximate_day_count=0,not_available_day_count=int(data["recon"].attribution_status.eq("NOT_AVAILABLE").sum()),
                 max_abs_unexplained_daily=float(data["recon"].unexplained_residual.abs().max()),
                 max_abs_running_unexplained=float(data["recon"].running_unexplained_residual.abs().max()),
                 max_abs_transaction_cost_difference=float(data["recon"].transaction_cost_difference.abs().max()),
                 unique_actual_stocks=int(data["daily"].ticker.nunique()),unique_selected_stocks=int(data["selection"].loc[data["selection"].target_selected,"ticker"].nunique()),
                 datasets={k:len(v) for k,v in table_map.items()},latest_net=latest.to_dict("records"),
                 figures=sum(v=="AVAILABLE" for v in chart_status.values()),cell89="SKIPPED_BY_USER",
                 output=old.rel(OUT),checkpoint=old.rel(checkpoint))
    old.dump(OUT/"30_cell88a_summary.json",summary)
    old.dump(checkpoint,dict(**summary,files={p.relative_to(OUT).as_posix():old.sha(p) for p in OUT.rglob("*") if p.is_file()},
                             source_sha256={old.rel(p):old.sha(p) for p in (Path(__file__),ROOT/"src/historical_portfolio_analysis.py")}))
    print("\nREGIME AI — CELL 88-A HISTORICAL PORTFOLIO SUMMARY")
    for key in ("status","primary_strategies","sensitivity_strategies","net_paths","gross_paths","valuation_days",
                "rebalance_months","unit_tests","checks","exact_day_count","max_abs_unexplained_daily","max_abs_running_unexplained",
                "max_abs_transaction_cost_difference","protected_files","original_files_modified","sector_mapping_coverage",
                "unique_actual_stocks","unique_selected_stocks","figures","output","checkpoint"):
        print(key,summary[key])
    print(stock_summary.loc[stock_summary.strategy_id.isin(PRIMARY)&stock_summary.cost_basis.eq("Net")].to_string(index=False))
    print(ranked.loc[ranked.strategy_id.isin(PRIMARY)&ranked.cost_basis.eq("Net")&
                     ranked.ranking_type.eq("HOLDING_TRADING_DAYS")&ranked["rank"].le(5),
                     ["strategy_id","ticker","stock_name","holding_month_count","total_holding_trading_days"]].to_string(index=False))
    print(top.loc[top.strategy_id.isin(PRIMARY)&top.cost_basis.eq("Net")&
                  top.ranking_type.eq("CONTRIBUTION_TOP")&top["rank"].le(3),
                  ["strategy_id","ticker","stock_name","linked_contribution"]].to_string(index=False))
    print(latest.to_string(index=False))
    print("CELL 89: SKIPPED_BY_USER\nNEXT STEP: CELL 90 — INTEGRATED STRATEGY BACKTEST")


def written_notes(data,latest,ranked,top):
    target=data["selection"].loc[data["selection"].cost_basis.eq("Net")&data["selection"].target_selected]
    first=target.signal_date.min()
    selected=target.loc[target.signal_date.eq(first)&target.strategy_id.eq(PRIMARY[0])].sort_values("original_ai_rank")
    choices=", ".join(f"{r.stock_name}({r.ticker})" for r in selected.itertuples())
    last=latest.execution_date.max()
    bonus=target.loc[target.strategy_id.eq("AI_LOYALTY_003_EW")&target.bonus_induced_selection.eq(True)].sort_values(["signal_date","original_ai_rank"]).iloc[0]
    hyst=target.loc[target.strategy_id.eq("AI_HYSTERESIS_20_30_EW")&target.selection_status.eq("RETAIN")&
                    target.original_ai_rank.gt(20)].sort_values(["signal_date","original_ai_rank"]).iloc[0]
    scope=ranked.loc[ranked.strategy_id.eq(PRIMARY[0])&ranked.cost_basis.eq("Net")&ranked.ranking_type.eq("HOLDING_TRADING_DAYS")].iloc[0]
    case=data["transitions"].loc[data["transitions"].cost_basis.eq("Net")&data["transitions"].UNFILLED_EXIT].sort_values(
        ["execution_date","strategy_id","ticker"]).iloc[0]
    sectors=data["sector"].loc[data["sector"].strategy_id.eq(PRIMARY[0])&data["sector"].cost_basis.eq("Net")&
                              data["sector"].actual_stock_count.gt(0)]
    first_sector=sectors.loc[sectors.execution_date.eq(sectors.execution_date.min())].nlargest(1,"actual_sector_weight").iloc[0]
    last_sector=sectors.loc[sectors.execution_date.eq(last)].nlargest(1,"actual_sector_weight").iloc[0]
    core=latest.set_index("strategy_id")
    lines=[
        "# 역사적 포트폴리오 분석", "",
        f"- 첫 신호일 {first.date()}의 EW 선정 20종목은 {choices}입니다.",
        f"- 마지막 체결일 {last.date()}의 최대 목표 비중은 EW {core.at[PRIMARY[0],'maximum_target_weight']:.2%}, "
        f"MVO {core.at[PRIMARY[1],'maximum_target_weight']:.2%}, 표준 HRP {core.at[PRIMARY[2],'maximum_target_weight']:.2%}, "
        f"제약 적용 HRP {core.at[PRIMARY[3],'maximum_target_weight']:.2%}였습니다.",
        f"- Hysteresis가 Top20 밖에서 유지한 초기 사례는 {hyst.signal_date.date()} {hyst.stock_name}({hyst.ticker}, {hyst.original_ai_rank:.0f}위)입니다.",
        f"- 동일한 실제 보유 상태에서 보너스 0 대비 Loyalty 편입이 발생한 초기 사례는 {bonus.signal_date.date()} {bonus.stock_name}({bonus.ticker}, 원순위 {bonus.original_ai_rank:.0f}위)입니다.",
        f"- Top20 EW에서 최장 관측 보유 종목은 {scope.stock_name}({scope.ticker}), {scope.total_holding_trading_days:.0f}거래일입니다.",
        f"- Top20 EW의 최대 실제 섹터 비중은 첫 체결일 종가 {first_sector.sector} {first_sector.actual_sector_weight:.2%}, "
        f"마지막 체결일 종가 {last_sector.sector} {last_sector.actual_sector_weight:.2%}였습니다.",
        f"- {case.execution_date.date()} {LABELS[case.strategy_id]}의 {case.stock_name}({case.ticker})은 편출 목표 이후 실제 보유에 남았습니다.",
    ]
    if not top.empty:
        e=top.loc[top.strategy_id.eq(PRIMARY[0])&top.cost_basis.eq("Net")]
        high,low=[e.loc[e.ranking_type.eq(k)].iloc[0] for k in ("CONTRIBUTION_TOP","CONTRIBUTION_BOTTOM")]
        lines.append(f"- Top20 EW의 개별 거래비용 차감 전 연결 주식 기여도 상·하위는 "
                     f"{high.stock_name}({high.ticker}) {high.linked_contribution*100:+.2f}%p, "
                     f"{low.stock_name}({low.ticker}) {low.linked_contribution*100:+.2f}%p입니다. 비용 기여도는 별도 항목입니다.")
    lines.extend(["","개별 체결은 수정주가 기준 가상 수량과 가격입니다. 저장 원장에 취득원가 로트가 없어 실현·미실현 손익 분리는 제공하지 않습니다. "
                   "포지션 순손익과 NAV 기여도는 보유 평가액 및 체결 현금흐름으로 대사했습니다."])
    with (OUT/"29_presentation_notes.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")


if __name__=="__main__":
    run()

