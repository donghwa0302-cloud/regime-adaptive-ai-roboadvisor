"""Replay the frozen monthly ranks with actual-holdings hysteresis."""
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cell85_equal_weight_benchmarks as old
from cell85d_batch_settlement import RESOLVED, next_session
from verify_backtest_local import METRIC, MONEY, PRICE, UNITS, metric75
from src.corporate_action_settlement_v2 import Action, BatchSettlementEngine, SettlementUnavailable
from src.hysteresis_selection import select_hysteresis_portfolio as select

OUT = ROOT / "results/hysteresis/cell86_v2"
CHECKPOINT = ROOT / "checkpoints/cell86_checkpoint_v2.json"
BENCH = ROOT / "results/benchmark_comparison/cell85d_v2"
LIVE = ROOT / "results/live_inference/20261130_q4/integration_v3"
BASE = "AI_TOP20_EW"
STRATEGIES = {BASE: 20, **{f"AI_HYSTERESIS_20_{k}_EW": k for k in (25, 30, 40)}}
PRIMARY = "AI_HYSTERESIS_20_30_EW_Net"
REFERENCE = ["AI_Equal_Weight_Net", "AI_MVO_Net", "Universe_EW_Net",
             "Inference_Eligible_Universe_EW_Net", "Mixed_EW_50_50_Net", "Mixed_TR_50_50"]
CHECKS = []


def check(name, ok, detail="", failure="FAIL"):
    CHECKS.append({"check": name, "status": "PASS" if ok else failure, "detail": str(detail)})
    return ok


def require(name, ok, detail=""):
    if not check(name, ok, detail):
        raise ValueError(f"{name}: {detail}")


def close(a, b, tol=METRIC):
    return np.allclose(a, b, atol=tol[0], rtol=tol[1])


def csv(frame, name):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig", mode="x")


def parquet(frame, name):
    with (OUT / name).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def tagged(bundle, key):
    return pd.concat([value[key].assign(strategy_id=name)
                      for name, value in bundle.items()], ignore_index=True)


def sha_snapshot():
    excluded = {Path(__file__).resolve(), ROOT / "src/hysteresis_selection.py", CHECKPOINT}
    folders = ("assets", "checkpoints", "dashboard", "data", "docs", "models", "notebooks",
               "pages", "results", "scripts", "src", "tools", ".streamlit")
    paths = set(p for p in ROOT.iterdir() if p.is_file())
    for folder in folders:
        paths.update(p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and not p.is_relative_to(OUT))
    return {old.rel(p): old.sha(p) for p in sorted(paths - excluded)}


def verify_previous(before):
    provenance = [(LIVE, "cell84c_checkpoint_v3", "19_original_file_integrity.csv"),
                  (BENCH, "cell85d_checkpoint_v2", "18_original_file_integrity.csv")]
    for folder, name, integrity in provenance:
        checkpoint = old.read(ROOT / f"checkpoints/{name}.json")
        original = old.csv(folder / integrity)
        hashes = dict(zip(original.relative_path, original.after, strict=True))
        hashes.update({old.rel(folder / name): digest for name, digest in checkpoint["files"].items()})
        require(f"{name} protected hashes", all(before.get(p) == h for p, h in hashes.items()), len(hashes))


def inputs(cfg, days):
    schedule = old.csv(old.OOS / "monthly_schedule.csv", parse_dates=["signal_date", "execution_date"])
    ranks = pd.read_parquet(old.OOS / "oos_monthly_rankings.parquet")
    targets = pd.read_parquet(old.OOS / "oos_monthly_targets.parquet")
    keys = ["date", "ticker"]
    require("Stored ranks and schedule coverage", len(ranks) == 7497 and len(schedule) == 22
            and ranks.model_quarter.nunique() == 8 and days.size == 465 and
            not ranks.duplicated(keys).any() and set(ranks.date) == set(schedule.signal_date))
    require("Month-end signal and next-session execution",
            schedule.signal_date.is_monotonic_increasing and schedule.signal_date.is_unique
            and schedule.execution_date.is_unique
            and schedule.execution_date.min() == pd.Timestamp("2025-02-03")
            and cfg["initial_capital"] == 100_000_000
            and all(day == days[days.to_period("M") == day.to_period("M")][-1]
                    and days[days.get_loc(day) + 1] == execution
                    for day, execution in zip(schedule.signal_date, schedule.execution_date, strict=True)))
    quarter_models = old.csv(old.OOS / "quarterly_training_summary.csv",
                             parse_dates=["training_cutoff", "last_label_available_date", "deployment_start"]).set_index("quarter")
    require("Model cutoffs and sequence dates precede or equal their signals",
            ranks.training_cutoff.le(ranks.date).all() and ranks.sequence_end_date.eq(ranks.date).all()
            and ranks.is_member.all() and np.isfinite(ranks.predicted_return_20d).all()
            and ranks.model_quarter.eq(ranks.date.map(schedule.set_index("signal_date").model_quarter)).all()
            and ranks.groupby("model_quarter").model_sha256.nunique().eq(1).all()
            and len(quarter_models) == 8
            and ranks.model_sha256.eq(ranks.model_quarter.map(quarter_models.model_sha256)).all()
            and ranks.training_cutoff.eq(ranks.model_quarter.map(quarter_models.training_cutoff)).all()
            and ranks.date.ge(ranks.model_quarter.map(quarter_models.deployment_start)).all()
            and quarter_models.last_label_available_date.le(quarter_models.training_cutoff).all()
            and quarter_models.future_label_count.eq(0).all())
    raw_top = ranks.loc[ranks.ai_rank.le(20), keys + ["ai_rank"]]
    stored = targets[keys + ["ai_rank"]]
    require("Baseline raw Top20 matches all 440 frozen EW candidate slots",
            len(raw_top) == len(stored) == 440 and
            raw_top.sort_values(keys).reset_index(drop=True).equals(
                stored.sort_values(keys).reset_index(drop=True)))
    universe = pd.read_parquet(old.PROC / "universe_daily.parquet",
                               columns=keys + ["universe_effective_trading_date"], filters=[("date", "in", list(schedule.signal_date))])
    members = {day: set(g.ticker) for day, g in universe.groupby("date")}
    require("Signal-day universe covers all saved eligible ranks",
            universe.universe_effective_trading_date.le(universe.date).all() and
            all(set(g.ticker) <= members.get(day, set()) for day, g in ranks.groupby("date")))
    return schedule, ranks, members


def settlements(days, guards):
    registry = pd.read_parquet(BENCH / "01_corporate_action_registry.parquet")
    unresolved = old.csv(BENCH / "17_unresolved_events.csv", dtype={"old_ticker": str})
    actions, blockers = [], {}
    for row in registry.loc[registry.resolution_status.eq(RESOLVED)].itertuples():
        successor = row.new_ticker if pd.notna(row.new_ticker) else None
        delivery = row.assumed_tradable_date if successor else row.cash_realization_session
        actions.append(Action(row.event_id, row.old_ticker, successor, row.effective_session,
                              delivery, row.information_available_date, row.old_adjustment_ratio,
                              row.final_price, row.exchange_ratio if successor else None,
                              row.cash_per_share if pd.notna(row.cash_per_share) else 0.))
    for row in registry.loc[registry.resolution_status.eq("UNRESOLVED")].itertuples():
        stop = next_session(days, row.delisting_date)
        if pd.notna(row.effective_session) and row.information_available_date <= row.effective_date:
            stop = min(stop, row.effective_session)
        blockers.setdefault(stop, []).append((row.event_id, row.old_ticker, row.unresolved_reason))
    require("Frozen corporate action registry and four unresolved guards",
            len(actions) == 7 and len(unresolved) == 4
            and {r[0] for group in blockers.values() for r in group} == set(unresolved.event_id)
            and {r.ticker for group in guards.values() for r in group} ==
                {a.source for a in actions} | set(unresolved.old_ticker))
    return actions, blockers


def create_engine(cfg, mode, actions):
    gross = mode == "Gross"
    return BatchSettlementEngine(
        cfg["initial_capital"], 0. if gross else cfg["commission_rate"],
        0. if gross else cfg["slippage_rate"],
        {year: 0. if gross else rate for year, rate in cfg["sell_tax_by_year"].items()},
        actions=actions, scenario=old.read(BENCH / "03_settlement_assumptions.json")["baseline"])


def unit_tests():
    day = pd.Timestamp("2025-01-31")
    ticks = [f"{i:06d}" for i in range(1, 46)]
    frame = pd.DataFrame({"ticker": ticks, "ai_rank": range(1, 46), "is_member": True})
    quote = pd.DataFrame({"adj_open": [100.], "adj_close": [100.], "tradable": [False]}, index=[ticks[30]])
    quote.attrs["session_date"] = day
    cfg = {"initial_capital": 1000., "commission_rate": 0., "slippage_rate": 0.,
           "sell_tax_by_year": {"2025": 0.}}
    engine = create_engine(cfg, "Net", [])
    engine.positions[ticks[30]] = 1.
    engine.last_marks[ticks[30]] = 100.
    engine.advance(day, quote)
    engine.rebalance(day, day - pd.Timedelta(days=1), {}, quote)
    frozen = engine.positions.get(ticks[30]) == 1. and not engine.trades and len(engine.unfilled) == 1

    action = Action("pending", ticks[30], None, day, day + pd.Timedelta(days=3), day, 1., 100., cash_per_share=200.)
    claim_engine = create_engine(cfg, "Net", [action])
    claim_engine.positions[ticks[30]] = 1.
    claim_engine.advance(day, quote)
    claim_engine.rebalance(day, day - pd.Timedelta(days=1), {}, quote)
    claim_engine.mark_close(day, quote)
    claim = claim_engine.daily_records[-1]
    no_rank = frame.copy()
    no_rank.loc[30, "ai_rank"] = np.nan
    nonmember = frame.copy()
    nonmember.loc[30, "is_member"] = False
    previous = dict.fromkeys(ticks[10:30], 1.)
    result = select(frame, previous)
    mixed = frame.assign(date=day)
    future = frame.assign(date=day + pd.Timedelta(days=1), ai_rank=range(45, 0, -1))
    historical = pd.concat([mixed, future])
    selected = lambda ranks=mixed: select(ranks.loc[ranks.date.eq(day)], {})
    cases = [
        ("initial Top20", select(frame, {}).selected_stocks == tuple(ticks[:20])),
        ("19 to 25 retained", ticks[24] in select(frame, {ticks[24]: 1}).retained_stocks),
        ("30 retained", ticks[29] in select(frame, {ticks[29]: 1}).retained_stocks),
        ("31 exits", ticks[30] in select(frame, {ticks[30]: 1}).exit_candidates),
        ("21 not a normal entry", ticks[20] not in select(frame, {}).selected_stocks),
        ("10 enters a vacancy", ticks[9] in select(frame, {ticks[29]: 1}).new_entries),
        ("20 retained suppress entry", len(result.retained_stocks) == 20 and not result.new_entries),
        ("15 retained and five slots filled", len(select(frame, dict.fromkeys(ticks[15:30], 1)).new_entries) == 5),
        ("missing rank stays null", pd.isna(select(no_rank, {ticks[30]: 1}).selection_audit.set_index("ticker").at[ticks[30], "ai_rank"])),
        ("halted holding survives exit attempt", frozen),
        ("nonmember exits policy but execution can fail", ticks[30] in select(nonmember, {ticks[30]: 1}).exit_candidates and frozen),
        ("cash for missing candidates", close(select(frame.iloc[:17], {}).selection_audit.target_weight.sum(), .85)),
        ("positive real units determine retention", select(frame, {ticks[21]: 0., ticks[25]: 1.}).retained_stocks == (ticks[25],)),
        ("pending claim isolated", claim["pending_entitlement_value"] == 200. and claim["cash"] == 1000.
         and not claim_engine.positions and not claim_engine.trades and claim_engine.pending_records[0]["available_cash"] == 0.),
        ("deterministic ordinal ordering", result.selected_stocks == select(frame.sample(frac=1, random_state=42), previous).selected_stocks),
        ("future ranks and holdings unavailable at signal", selected(historical).selected_stocks == selected().selected_stocks
         and ticks[25] not in selected(historical).selected_stocks),
        ("unique target names", len(set(result.selected_stocks)) == len(result.selected_stocks)),
        ("20/20 always gives raw Top20", set(select(frame, previous, exit_rank=20).selected_stocks) == set(ticks[:20])),
        ("fallback is explicit", select(no_rank.drop(index=range(5)), {}).fallback_entries == tuple(ticks[20:25])),
        ("capacity caps retained names", len(select(frame, dict.fromkeys(ticks[:30], 1)).retained_stocks) == 20),
    ]
    return pd.DataFrame([{"test": f"TEST {i:02}", "description": name, "status": "PASS" if ok else "FAIL"}
                         for i, (name, ok) in enumerate(cases, 1)])


def signal_selection(engine, ranks, members, frame, exit_rank):
    rows = ranks[["ticker", "ai_rank", "predicted_return_20d", "model_quarter"]].copy()
    held = {ticker for ticker, quantity in engine.positions.items() if quantity > 0}
    pending = {item.action.source: item.action.event_id for item in engine.claims.values()}
    rows = rows.set_index("ticker").reindex(sorted(set(rows.ticker) | held | set(pending))).reset_index()
    rows["is_member"] = rows.ticker.isin(members)
    rows["inference_available"] = rows.ai_rank.notna()
    rows["signal_tradable"] = [engine.can_trade(ticker, frame) for ticker in rows.ticker]
    rows["pending_settlement_event"] = rows.ticker.map(pending)
    result = select(rows, engine.positions, exit_rank=exit_rank)
    audit = result.selection_audit
    claims_only = audit.pending_settlement_event.notna() & audit.previous_actual_units.eq(0) & audit.target_weight.eq(0)
    audit.loc[claims_only, ["decision", "reason"]] = ["PENDING_CLAIM", "separate non-tradable entitlement"]
    return result


def execute_rebalance(engine, result, signal, day, frame, eligible_actions):
    before = set(engine.positions)
    audit = result.selection_audit.copy()
    held_at_signal = set(audit.loc[audit.previous_actual_units.gt(0), "ticker"])
    target = {ticker: .05 for ticker in result.selected_stocks}
    prior_orders = len(engine.unfilled)
    prior_trades = len(engine.trades)
    engine.rebalance(day, signal, target, frame)
    after = set(engine.positions)
    trades = pd.DataFrame(engine.trades[prior_trades:], columns=["ticker", "side"])
    unfilled = pd.DataFrame(engine.unfilled[prior_orders:], columns=["ticker", "side", "reason"])
    sold = set(trades.loc[trades.side.eq("SELL"), "ticker"])
    actual_exits = (before - after) & sold
    retained = set(result.retained_stocks)
    audit["signal_date"] = signal
    audit["execution_date"] = day
    audit["execution_tradable"] = [engine.can_trade(ticker, frame) for ticker in audit.ticker]
    audit["held_before_execution"] = audit.ticker.isin(before)
    audit["units_after_execution"] = audit.ticker.map(engine.positions).fillna(0.)
    audit["actual_exit_at_execution"] = audit.ticker.isin(actual_exits)
    audit["unfilled_exit"] = audit.ticker.isin((before - set(target)) & after)
    audit["unfilled_order_reason"] = audit.ticker.map(unfilled.groupby("ticker").reason.agg(" | ".join))
    audit["executed"] = True
    log = engine.rebalance_records[-1]
    ranks = audit.loc[audit.target_weight.gt(0), "ai_rank"]
    change = dict(
        signal_date=signal, execution_date=day, previous_actual_holdings_count=len(held_at_signal),
        retained_count=len(retained), new_entry_count=len(result.new_entries),
        exit_candidate_count=len(result.exit_candidates), actual_exit_count=len(actual_exits),
        fallback_count=len(result.fallback_entries), target_holdings_count=len(target),
        actual_holdings_count=len(after), retention_ratio=len(retained) / len(held_at_signal) if held_at_signal else np.nan,
        replacement_ratio=len(result.new_entries) / 20, mean_selected_rank=ranks.mean(), worst_selected_rank=ranks.max(),
        retained_outside_top20=int((audit.ticker.isin(retained) & audit.ai_rank.gt(20)).sum()),
        unfilled_exit_count=int(audit.unfilled_exit.sum()), unfilled_stock_count=unfilled.ticker.nunique(),
        target_cash_weight=1 - len(target) / 20, holdings_count_difference=len(after) - len(target),
        signal_to_execution_state_changed=before != held_at_signal,
        buy_turnover=log["buy_notional"] / log["nav_before"],
        sell_turnover=log["sell_notional"] / log["nav_before"],
        two_way_turnover=log["two_way_turnover"], one_way_turnover=log["half_turnover"],
        transaction_cost=log["total_cost"], trade_count=len(trades),
        active_corporate_actions="|".join(eligible_actions))
    return audit, change


def replay(days, market, schedule, ranks, members, cfg, actions, blockers, strategy, exit_rank, mode):
    engine = create_engine(cfg, mode, actions)
    known_ranks = dict(tuple(ranks.groupby("date", sort=False)))
    signals = dict(zip(schedule.signal_date, schedule.execution_date, strict=True))
    staged, audits, months = {}, [], []
    seen = {}
    stop = None
    for day in days:
        frame = market[day]
        try:
            def check_unresolved():
                for event_id, ticker, reason in blockers.get(day, ()):
                    seen[event_id] = float(engine.positions.get(ticker, 0.))
                    if seen[event_id] > 0:
                        raise SettlementUnavailable(f"{event_id} {ticker} held: {reason}")
            check_unresolved()
            engine.advance(day, frame)
            check_unresolved()
            if day in staged:
                signal, result = staged.pop(day)
                action_ids = [r["event_id"] for r in engine.ledger if r["date"] == day]
                audit, change = execute_rebalance(engine, result, signal, day, frame, action_ids)
                check_unresolved()
                audits.append(audit)
                months.append(change)
            engine.mark_close(day, frame)
            if day in signals:
                result = signal_selection(engine, known_ranks[day], members[day], frame, exit_rank)
                staged[signals[day]] = (day, result)
        except SettlementUnavailable as error:
            stop = {"date": day, "reason": str(error)}
            break
    nav = pd.DataFrame(engine.daily_records)
    end = nav.date.max()

    def completed(records, date="date", columns=None):
        table = pd.DataFrame(records, columns=columns)
        return table.loc[table[date].le(end)].copy() if not table.empty else table

    trades = completed(engine.trades)
    holdings = completed(engine.holdings_records)
    ledger = completed(engine.ledger, columns=None if engine.ledger else ["date", "event_id", "event"])
    claims = completed(engine.pending_records, columns=None if engine.pending_records else ["date", "event_id"])
    audit = pd.concat(audits, ignore_index=True)
    audit = audit.loc[audit.execution_date.le(end)]
    monthly = completed(months, "execution_date")
    logs = completed(engine.rebalance_records, "execution_date")
    nav["transaction_cost"] = nav.date.map(trades.groupby("date").total_cost.sum()).fillna(0.)
    name = f"{strategy}_{mode}"
    print(name, len(nav), len(monthly), stop or "COMPLETE", flush=True)
    return dict(nav=nav, trades=trades, holdings=holdings, ledger=ledger, claims=claims,
                audit=audit, monthly=monthly, logs=logs, stop=stop, unresolved_units=seen,
                unfilled=completed(engine.unfilled))


def verify_replay(name, replayed, days, schedule, blockers, cfg, exit_rank):
    nav, h, t, log, m, audit, ledger, claims = (
        replayed[k] for k in ("nav", "holdings", "trades", "logs", "monthly", "audit", "ledger", "claims"))
    complete = replayed["stop"] is None
    expected = days if complete else days[days < replayed["stop"]["date"]]
    check(f"{name} full OOS", complete, replayed["stop"], "BLOCKED")
    check(f"{name} valuation and monthly execution calendar",
          pd.DatetimeIndex(nav.date).equals(expected) and
          list(m.execution_date) == list(schedule.loc[schedule.execution_date.isin(expected), "execution_date"]) and
          t.date.isin(m.execution_date).all() and m.signal_date.lt(m.execution_date).all())
    targets = audit.loc[audit.target_weight.gt(0)]
    check(f"{name} target weights and unapplied cash",
          targets.target_weight.eq(.05).all() and not targets.duplicated(["signal_date", "ticker"]).any()
          and close(targets.groupby("signal_date").target_weight.sum().reindex(m.signal_date, fill_value=0)
                    + m.set_index("signal_date").target_cash_weight, 1.))
    check(f"{name} retention, new entries and fallback",
          targets.loc[targets.decision.eq("RETAIN"), "previous_actual_units"].gt(0).all()
          and targets.loc[targets.decision.eq("RETAIN"), "ai_rank"].le(exit_rank).all()
          and targets.loc[targets.decision.eq("ENTRY"), "ai_rank"].le(20).all()
          and targets.loc[targets.decision.eq("FALLBACK"), "ai_rank"].gt(20).all()
          and targets.loc[targets.decision.eq("FALLBACK"), "reason"].str.len().gt(0).all()
          and targets.is_member.all()
          and targets.loc[targets.signal_date.eq(schedule.signal_date.min()), "ai_rank"].le(20).all())
    signal_holdings = h.loc[h.date.isin(m.signal_date), ["date", "ticker", "adjusted_units"]]
    observed = audit.loc[audit.previous_actual_units.gt(0)].set_index(["signal_date", "ticker"]).previous_actual_units.sort_index()
    expected_units = signal_holdings.set_index(["date", "ticker"]).adjusted_units.sort_index()
    check(f"{name} actual shares match signal close book", observed.index.equals(expected_units.index)
          and close(observed, expected_units, UNITS) and h.adjusted_units.gt(0).all()
          and not h.duplicated(["date", "ticker"]).any())
    check(f"{name} failed exit preserved",
          audit.loc[audit.unfilled_exit, "units_after_execution"].gt(0).all()
          and audit.loc[audit.unfilled_exit, "unfilled_order_reason"].notna().all())
    check(f"{name} NAV and position valuation reconciliation",
          close(nav.cash + nav.stock_value + nav.pending_entitlement_value, nav.nav, (1e-6, 1e-10))
          and close(h.groupby("date").market_value.sum().reindex(nav.date, fill_value=0), nav.stock_value)
          and close(nav.nav.pct_change().iloc[1:], nav.daily_return.iloc[1:])
          and nav.cash.ge(-1e-5).all() and close(log.accounting_error, 0, (1e-5, 0)))
    sells = t.side.eq("SELL")
    gross = name.endswith("_Gross")
    fee = 0. if gross else cfg["commission_rate"]
    slip = 0. if gross else cfg["slippage_rate"]
    tax = 0. if gross else t.date.dt.year.astype(str).map(cfg["sell_tax_by_year"])
    cashflow = np.where(sells, t.execution_notional - t.commission - t.tax, -t.execution_notional - t.commission)
    corporate_cash = (ledger.groupby("date").cash_effect.sum().cumsum().reindex(nav.date).ffill().fillna(0.)
                      if not ledger.empty else pd.Series(0., index=nav.date))
    check(f"{name} transaction costs, cash ledger and notional turnover",
          close(t.commission, t.execution_notional * fee) and close(t.tax, np.where(sells, t.execution_notional * tax, 0))
          and close(t.slippage, t.reference_notional * slip)
          and close(t.total_cost, t[["commission", "tax", "slippage"]].sum(axis=1))
          and close(cfg["initial_capital"] + t.date.map(corporate_cash) + np.cumsum(cashflow),
                    t.cash_after_trade, (1e-5, 1e-10))
          and close(m.buy_turnover + m.sell_turnover, m.two_way_turnover)
          and close(m.two_way_turnover / 2, m.one_way_turnover))
    # Rebuild closing adjusted units independently from executions and action journals.
    movements = t[["date", "ticker"]].assign(delta=np.where(sells, -t.adjusted_units, t.adjusted_units))
    if not ledger.empty:
        created = ledger.loc[ledger.event.eq("CREATED")]
        delivered = ledger.loc[ledger.event.eq("DELIVERED") & ledger.successor.notna()]
        movements = pd.concat([movements, created[["date", "source"]].rename(columns={"source": "ticker"}).assign(delta=-created.old_adjusted_units),
                               delivered[["date", "successor"]].rename(columns={"successor": "ticker"}).assign(delta=delivered.new_adjusted_units)])
    quantities = movements.groupby(["date", "ticker"]).delta.sum().unstack(fill_value=0).reindex(nav.date, fill_value=0).cumsum()
    booked = h.pivot(index="date", columns="ticker", values="adjusted_units").reindex(nav.date).fillna(0.)
    quantities, booked = quantities.align(booked, axis=1, fill_value=0.)
    check(f"{name} adjusted units reconstructed from market and settlement movements", close(quantities, booked, UNITS))
    claim_valid = claims.empty or (not claims.tradable.any() and claims.available_cash.eq(0).all()
                                  and close(claims.groupby("date").pending_value.sum().reindex(nav.date, fill_value=0),
                                            nav.pending_entitlement_value))
    check(f"{name} no duplicate settlements and pending assets stay outside trading cash",
          not ledger.duplicated(["event_id", "event"]).any()
          and (ledger.empty or ledger.transaction_cost.eq(0).all()) and claim_valid)
    check(f"{name} four unresolved cases individually checked when reached",
          all(event in replayed["unresolved_units"] for day, group in blockers.items() if day <= nav.date.max()
              for event, _, _ in group)
          and (not complete or not any(replayed["unresolved_units"].values())),
          replayed["unresolved_units"])


def baseline_comparison(bundle, full, cfg):
    new = bundle[BASE + "_Net"]
    pairs = [
        ("daily NAV", new["nav"], "oos_equal_weight_nav", ["date"],
         {"nav": MONEY, "cash": MONEY, "stock_value": MONEY, "daily_return": METRIC, "cumulative_return": METRIC}),
        ("trades", new["trades"], "oos_equal_weight_trade_ledger", ["date", "ticker", "side"],
         {"adjusted_units": UNITS, "reference_price": PRICE, "execution_price": PRICE,
          "execution_notional": MONEY, "commission": MONEY, "slippage": MONEY, "tax": MONEY, "total_cost": MONEY}),
        ("closing positions", new["holdings"], "oos_equal_weight_holdings", ["date", "ticker"],
         {"adjusted_units": UNITS, "market_value": MONEY}),
        ("unfilled", new["unfilled"], "oos_equal_weight_unfilled", ["date", "ticker", "side", "reason"],
         {"requested_notional": MONEY}),
    ]
    rows = []
    for group, local, filename, keys, tolerances in pairs:
        saved = pd.read_parquet(old.OOS / (filename + ".parquet")).sort_values(keys).reset_index(drop=True)
        local = local.sort_values(keys).reset_index(drop=True)
        aligned = local[keys].equals(saved[keys])
        rows.append(dict(group=group, metric="keys", passed=check(f"EW {group} keys", aligned),
                         saved=len(saved), reproduced=len(local)))
        for col, tol in tolerances.items():
            diff = (local[col] - saved[col]).abs() if aligned else pd.Series(dtype=float)
            rows.append(dict(group=group, metric=col, passed=check(f"EW {group} {col}", aligned and close(local[col], saved[col], tol)),
                             max_abs_error=diff.max(), mean_abs_error=diff.mean(), atol=tol[0], rtol=tol[1]))
    stored = full.set_index("strategy").loc["AI_Equal_Weight_Net"]
    reproduced = metric75(new["nav"].set_index("date").nav, cfg["annual_trading_days"])
    for metric in ("final_nav", "total_return", "cagr", "annualized_volatility", "sharpe_ratio",
                   "sortino_ratio", "maximum_drawdown", "calmar_ratio"):
        tol = MONEY if metric == "final_nav" else METRIC
        a, b = reproduced[metric], stored[metric]
        rows.append(dict(group="performance", metric=metric, passed=check(f"EW {metric}", close(a, b, tol)),
                         reproduced=a, saved=b, max_abs_error=abs(a-b), atol=tol[0], rtol=tol[1]))
    return pd.DataFrame(rows)



def holding_spells(holdings, days):
    sequence = pd.Series(np.arange(len(days)), index=days)
    ordered = holdings.sort_values(["ticker", "date"]).copy()
    ordered["session"] = ordered.date.map(sequence)
    new_spell = ordered.groupby("ticker").session.diff().ne(1)
    spells = ordered.groupby(new_spell.cumsum()).date.agg(["size", "max"])
    return spells["size"].mean(), int(spells["max"].eq(days[-1]).sum())


def performance(bundle, days, cfg, benchmark):
    external = pd.read_parquet(BENCH / "07_benchmark_daily_nav.parquet")
    frozen = pd.read_parquet(old.FINAL / "benchmark_daily_nav.parquet").set_index("date")
    external = external.pivot(index="date", columns="strategy", values="nav")
    refs = {name: (external[name] if name in external else frozen[name]) for name in REFERENCE}
    navs = {name: data["nav"].set_index("date").nav for name, data in bundle.items() if data["stop"] is None}
    navs.update(refs)
    require("Comparator NAVs share the complete 465-session grid",
            all(series.index.equals(days) and series.notna().all() for series in navs.values()))
    comp = benchmark.set_index("strategy")
    rows, periods, costs, turns = [], {"M": [], "Y": []}, [], []
    for name, series in navs.items():
        stats = metric75(series, cfg["annual_trading_days"])
        for freq, group in periods.items():
            returns = series.pct_change().dropna()
            for period, part in returns.groupby(returns.index.to_period(freq)):
                group.append(dict(strategy_id=name, period=str(period), observations=len(part),
                                  total_return=(1 + part).prod() - 1))
        gross = navs.get(name.removesuffix("_Net") + "_Gross") if name.endswith("_Net") else None
        drag = (gross.iloc[-1] - series.iloc[-1]) / series.iloc[0] if gross is not None else np.nan
        if name in bundle:
            data = bundle[name]
            monthly = data["monthly"]
            trades = data["trades"]
            turnover = {f"mean_{side}_turnover": monthly[f"{side}_turnover"].mean()
                        for side in ("buy", "sell", "two_way", "one_way")}
            cost = dict(commission=trades.commission.sum(), slippage=trades.slippage.sum(),
                        sell_tax=trades.tax.sum(), total_transaction_costs=trades.total_cost.sum(),
                        gross_net_return_difference=drag)
            duration, censored = holding_spells(data["holdings"], days)
            turns.append(dict(strategy_id=name, **turnover, total_trade_count=len(trades),
                              average_holding_sessions=duration, right_censored_holding_spells=censored))
            costs.append(dict(strategy_id=name, **cost))
        else:
            ref = comp.loc[name]
            turnover = {k: ref[k] for k in ("mean_two_way_turnover", "mean_one_way_turnover")}
            cost = {"total_transaction_costs": ref.total_transaction_costs}
            drag = ref.transaction_cost_drag
            check(f"{name} comparator NAV matches saved performance", close(stats["total_return"], ref.total_return))
        rows.append(dict(strategy_id=name, **stats, **turnover, **cost, transaction_cost_drag=drag))
    costs = pd.DataFrame(costs)
    turns = pd.DataFrame(turns)
    for table, value, diff, ratio in [
        (costs, "total_transaction_costs", "cost_savings_krw", "cost_savings_ratio"),
        (turns, "mean_two_way_turnover", "two_way_turnover_reduction", "two_way_turnover_reduction_ratio"),
    ]:
        if not table.empty:
            reference = table.loc[table.strategy_id.eq(BASE + "_Net"), value]
            if len(reference):
                is_net = table.strategy_id.str.endswith("_Net")
                table.loc[is_net, diff] = reference.iat[0] - table.loc[is_net, value]
                table.loc[is_net, ratio] = table.loc[is_net, diff] / reference.iat[0]
    stats = pd.DataFrame(rows)
    if BASE + "_Net" in navs:
        base_return = stats.loc[stats.strategy_id.eq(BASE + "_Net"), "total_return"].iat[0]
        costs["net_return_difference"] = costs.strategy_id.map(stats.set_index("strategy_id").total_return) - base_return
        costs.loc[~costs.strategy_id.str.endswith("_Net"), "net_return_difference"] = np.nan
    return stats, navs, turns, costs, periods


def latest_case():
    pair = pd.read_parquet(LIVE / "16_hysteresis_input.parquet")
    for column in ("signal_date", "previous_signal_date"):
        pair[column] = pd.to_datetime(pair[column], format="%Y-%m-%d", errors="raise")
    changes = old.csv(ROOT / "results/live_inference/20261214/audit_v2/12_membership_changes.csv",
                      dtype={"ticker": str})
    removed = set(changes.loc[changes.change.eq("removed"), "ticker"])
    details = []
    summary = {}
    for model, ranks in pair.groupby("model_id"):
        held = set(ranks.loc[ranks.previous_top20_member, "ticker"])
        simple = set(ranks.loc[ranks.current_top20_member, "ticker"])
        current = ranks.rename(columns={"rank": "ai_rank", "raw_prediction": "predicted_return_20d"}).copy()
        current["is_member"] = ~current.ticker.isin(removed)
        selection = select(current, dict.fromkeys(held, 1.))
        audit = selection.selection_audit
        buffer = set(selection.selected_stocks)
        audit["baseline_selected"] = audit.ticker.isin(simple)
        audit["hysteresis_selected"] = audit.ticker.isin(buffer)
        audit["hypothetical_prior_top20"] = audit.ticker.isin(held)
        audit["additional_retention"] = audit.ticker.isin((held & buffer) - simple)
        audit["universe_exit"] = audit.ticker.isin(removed)
        audit["inference_unavailable_in_universe"] = audit.is_member & audit.ai_rank.isna()
        audit["model_id"] = model
        audit["hypothetical_only"] = True
        audit["q4_november_is_retrospective"] = model == "2026Q4"
        audit["scheduled_rebalance"] = False
        details.append(audit.loc[audit.hypothetical_prior_top20 | audit.baseline_selected | audit.hysteresis_selected])
        summary[model] = dict(
            baseline_overlap=len(held & simple), hysteresis_retained=len(selection.retained_stocks),
            stock_replacement_reduction=len(simple - held) - len(buffer - held),
            prior_universe_exits=len(held & removed),
            prior_inference_unavailable=int((audit.hypothetical_prior_top20 & audit.inference_unavailable_in_universe).sum()),
            fallback=len(selection.fallback_entries))
        check(f"{model} December hypothetical example", len(held) == len(simple) == len(buffer) == 20
              and ranks.signal_date.eq(pd.Timestamp("2026-12-14")).all()
              and ranks.previous_signal_date.eq(pd.Timestamp("2026-11-30")).all()
              and not set(buffer).intersection(removed))
    return pd.concat(details, ignore_index=True), summary


def action_audit(bundle, actions, blockers):
    rows = []
    for name, data in bundle.items():
        journal = data["ledger"]
        for action in actions:
            local = journal.loc[journal.event_id.eq(action.event_id)]
            if local.empty:
                rows.append(dict(strategy_id=name, event_id=action.event_id, source=action.source,
                                 date=action.effective, event="NO_SETTLEMENT_BOOKED"))
            else:
                rows.extend(local.assign(strategy_id=name).to_dict("records"))
        for day, group in blockers.items():
            for key, ticker, reason in group:
                units = data["unresolved_units"].get(key)
                status = "NOT_REACHED" if units is None else "BLOCKED_IF_HELD" if units > 0 else "UNHELD"
                rows.append(dict(strategy_id=name, event_id=key, source=ticker, date=day,
                                 event=status, adjusted_units=units, reason=reason))
        if data["stop"]:
            rows.append(dict(strategy_id=name, event="STRATEGY_STOPPED", **data["stop"]))
        rows.extend(data["claims"].assign(strategy_id=name, event="PENDING_DAILY_MARK").to_dict("records"))
    return pd.DataFrame(rows)


def figures(navs, monthly, costs, stats, cases):
    folder = OUT / "figures"
    folder.mkdir()
    net = {name: data for name, data in navs.items() if not name.endswith("_Gross")}
    local = monthly.loc[monthly.strategy_id.str.endswith("_Net")]
    short = {BASE + "_Net": "Top20 EW", PRIMARY: "Hyst. 20/30",
             "AI_HYSTERESIS_20_25_EW_Net": "Hyst. 20/25", "AI_HYSTERESIS_20_40_EW_Net": "Hyst. 20/40",
             "AI_Equal_Weight_Net": "Frozen AI EW", "AI_MVO_Net": "Frozen AI MVO",
             "Universe_EW_Net": "Universe EW", "Inference_Eligible_Universe_EW_Net": "Eligible EW",
             "Mixed_EW_50_50_Net": "Mixed EW", "Mixed_TR_50_50": "Mixed TR"}
    period = "2025-01-02 to 2026-11-30 | Net of modeled costs unless noted"
    def save(fig, ax, filename, title, ylabel, subtitle=period, percent=False, legend=False):
        fig.suptitle(title, x=.10, ha="left", fontsize=15, fontweight="bold")
        ax.set_title(subtitle, loc="left", fontsize=9, color="#48566c")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.22)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if legend:
            ax.legend(loc="best", fontsize=8, ncols=2)
        fig.autofmt_xdate()
        fig.tight_layout()
        with (folder / filename).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    for title, filename, ylabel, transform, percent in [
        ("Cumulative NAV", "01_cumulative_nav_comparison.png", "NAV (KRW millions)", lambda s: s / 1e6, False),
        ("Drawdown", "02_drawdown_comparison.png", "From previous peak", lambda s: s / s.cummax() - 1, True),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5))
        for name, data in net.items():
            ax.plot(data.index, transform(data), label=short.get(name, name), linewidth=2.3 if name == PRIMARY else 1.1,
                    linestyle="--" if name == "AI_Equal_Weight_Net" else "-")
        save(fig, ax, filename, title, ylabel, percent=percent, legend=True)
    for col, filename, title, ylabel, percent in [
        ("two_way_turnover", "03_monthly_turnover_comparison.png", "Monthly two-way turnover", "Buy + sell notional / opening NAV", True),
        ("retained_count", "05_monthly_stock_retention.png", "Monthly retention", "Retained stocks", False),
        ("replacement_ratio", "06_monthly_stock_replacement.png", "Monthly stock replacement", "New names / 20 target slots", True),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for name, group in local.groupby("strategy_id"):
            ax.plot(group.execution_date, group[col], marker=".", label=short[name])
        save(fig, ax, filename, title, ylabel, percent=percent, legend=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cost = costs.loc[costs.strategy_id.str.endswith("_Net")].set_index("strategy_id")
    bottom = np.zeros(len(cost))
    for col, label in [("commission", "Commission"), ("slippage", "Slippage"), ("sell_tax", "Sell tax")]:
        values = cost[col] / 1e6
        ax.bar(cost.index.map(short), values, bottom=bottom, label=label)
        bottom += values.to_numpy()
    save(fig, ax, "04_transaction_cost_comparison.png", "Total transaction costs", "KRW millions", legend=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    thresholds = stats.loc[stats.strategy_id.isin([f"{s}_Net" for s in STRATEGIES])]
    ax.bar(thresholds.strategy_id.map(short), thresholds.total_return, color=["#16816a" if n == PRIMARY else "#6396be" for n in thresholds.strategy_id])
    save(fig, ax, "07_hysteresis_threshold_sensitivity.png", "Prespecified exit-threshold sensitivity", "Full OOS cumulative return", percent=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    for row in stats.loc[~stats.strategy_id.str.endswith("_Gross")].itertuples():
        ax.scatter(row.annualized_volatility, row.cagr, s=55, label=short.get(row.strategy_id, row.strategy_id))
    ax.set_xlabel("Annualized daily volatility")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, "08_risk_return_comparison.png", "Annualized risk and return", "CAGR", percent=True, legend=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    locations = np.arange(len(cases))
    for i, key in enumerate(("baseline_overlap", "hysteresis_retained")):
        ax.bar(locations + (i - .5) * .35, [r[key] for r in cases.values()], width=.35,
               label=("Top20" if i == 0 else "Hysteresis 20/30"))
    ax.set_xticks(locations, cases.keys())
    save(fig, ax, "09_latest_hysteresis_case.png", "Illustrative stock retention", "Retained stocks",
         subtitle="2026-11-30 to 2026-12-14 | Hypothetical, before costs | November Q4 retrospective", legend=True)



def run():
    if OUT.exists() or CHECKPOINT.exists():
        raise FileExistsError(f"{OUT} or {CHECKPOINT} already exists")
    sys.stdout.reconfigure(encoding="utf-8")
    before = sha_snapshot()
    verify_previous(before)
    print(f"Protected SHA-256 baseline: {len(before)} files", flush=True)
    cfg = old.read(old.OOS / "frozen_oos_config.json")
    days, market, guards, sources = old.load_market(cfg)
    for day, frame in market.items():
        frame.attrs["session_date"] = day
    schedule, ranks, members = inputs(cfg, days)
    actions, blockers = settlements(days, guards)
    tests = unit_tests()
    require("Required automated unit scenarios", tests.status.eq("PASS").all(), tests.status.value_counts().to_dict())
    bundle = {}
    for strategy, exit_rank in STRATEGIES.items():
        for mode in ("Gross", "Net"):
            name = f"{strategy}_{mode}"
            bundle[name] = replay(days, market, schedule, ranks, members, cfg, actions, blockers, strategy, exit_rank, mode)
            verify_replay(name, bundle[name], days, schedule, blockers, cfg, exit_rank)
    frozen = pd.read_parquet(old.FINAL / "performance_full_oos.parquet")
    baseline = baseline_comparison(bundle, frozen, cfg)
    base_nav = bundle[BASE + "_Net"]["nav"].set_index("date").nav
    frozen_nav = pd.read_parquet(old.OOS / "oos_equal_weight_nav.parquet").set_index("date").nav
    combined_nav = pd.concat([base_nav.rename("reproduced"), frozen_nav.rename("saved")], axis=1)
    combined_nav["absolute_error"] = (combined_nav.reproduced - combined_nav.saved).abs()
    different = ~np.isclose(combined_nav.reproduced, combined_nav.saved, atol=MONEY[0], rtol=MONEY[1])
    first = combined_nav.loc[different].head(1).reset_index().to_dict("records")
    base_action_journal = bundle[BASE + "_Net"]["ledger"]
    compare = pd.concat([baseline, combined_nav.reset_index().assign(
        group="daily NAV detail", metric="nav", passed=~different, max_abs_error=combined_nav.absolute_error.to_numpy(),
        atol=MONEY[0], rtol=MONEY[1])], ignore_index=True)
    bench = old.csv(BENCH / "11_benchmark_performance_summary.csv")
    stats, navs, turnover, costs, periods = performance(bundle, days, cfg, bench)
    monthly = tagged(bundle, "monthly")
    audit = tagged(bundle, "audit")
    selected = audit.loc[audit.target_weight.gt(0)].copy()
    selected["selection_order"] = selected.assign(
        priority=selected.decision.map({"RETAIN": 0, "ENTRY": 1, "FALLBACK": 2})
    ).sort_values(["priority", "ai_rank"]).groupby(["strategy_id", "signal_date"]).cumcount() + 1
    nav = tagged(bundle, "nav")
    daily_returns = nav[["strategy_id", "date", "daily_return", "cumulative_return"]]
    latest, cases = latest_case()
    action_rows = action_audit(bundle, actions, blockers)
    stability = monthly.groupby("strategy_id").agg(
        average_retained=("retained_count", "mean"), average_new=("new_entry_count", "mean"),
        average_actual_exits=("actual_exit_count", "mean"), average_replacement_ratio=("replacement_ratio", "mean"),
        average_selected_rank=("mean_selected_rank", "mean"),
        total_retained_outside_top20=("retained_outside_top20", "sum"),
        fallback_entries=("fallback_count", "sum"),
        fallback_events=("fallback_count", lambda x: x.gt(0).sum()),
        unfilled_exit_events=("unfilled_exit_count", "sum"),
        unfilled_stock_events=("unfilled_stock_count", "sum")).reset_index()
    sensitivity = stats.merge(stability, on="strategy_id").merge(
        turnover[["strategy_id", "average_holding_sessions", "right_censored_holding_spells", "total_trade_count"]],
        on="strategy_id", how="left")
    sensitivity["exit_rank"] = sensitivity.strategy_id.str.rsplit("_", n=1).str[0].map(STRATEGIES)
    sensitivity["primary_policy"] = sensitivity.exit_rank.eq(30)
    for entry in old.CHECKS:
        CHECKS.append(entry)
    check("Research corporate actions retain Cell 85-D approximation", False,
          "Actual posting date, fractional cash and all tax implications remain unverified", "WARNING")
    if len(first):
        check("EW baseline attribution", False,
              f"First NAV difference {first}; settlement journal entries {len(base_action_journal)}", "WARNING")

    OUT.mkdir(parents=True, exist_ok=False)
    old.dump(OUT / "01_hysteresis_policy.json", dict(
        target_count=20, entry_rank=20, primary_exit_rank=30, prespecified_thresholds=STRATEGIES,
        holding_state="positive settled adjusted units at signal close", order="stored unique ordinal AI rank",
        sector_constraint="none for frozen EW", evaluation_sessions=465, schedule="monthly close to next session open",
        transaction_costs={key: cfg[key] for key in ("commission_rate", "slippage_rate", "sell_tax_by_year")},
        settlements="Cell 85-D SUCCESSOR_CLOSE approximation", market_sources=sources,
        replacement_ratio_definition="new target names / 20, including initial entry",
        holding_duration_definition="mean length of contiguous observed close-position spells, including right-censored spells",
        advance_order="settlements, scheduled open orders, close mark, close signal",
        missingness_audit="SKIPPED_BY_USER", unavailable_rank_policy="keep rank null; exit policy applies; engine determines execution",
        baseline_tolerance={"KRW": MONEY, "performance": METRIC, "adjusted_units": UNITS, "price": PRICE}))
    csv(tests, "02_unit_test_results.csv")
    parquet(selected, "03_monthly_selection.parquet")
    parquet(audit, "04_selection_decision_audit.parquet")
    csv(monthly, "05_monthly_retention_summary.csv")
    parquet(nav, "06_daily_nav.parquet")
    parquet(daily_returns, "07_daily_returns.parquet")
    parquet(tagged(bundle, "trades"), "08_trade_ledger.parquet")
    parquet(tagged(bundle, "holdings"), "09_daily_holdings.parquet")
    csv(stats, "10_performance_summary.csv")
    csv(turnover, "11_turnover_comparison.csv")
    csv(costs, "12_transaction_cost_comparison.csv")
    csv(sensitivity, "13_threshold_sensitivity.csv")
    csv(pd.DataFrame(periods["M"]), "14_monthly_performance.csv")
    csv(pd.DataFrame(periods["Y"]), "15_yearly_performance.csv")
    csv(latest, "16_latest_inference_case.csv")
    csv(compare, "17_baseline_reproduction.csv")
    csv(action_rows, "18_corporate_action_audit.csv")
    figures(navs, monthly, costs, stats, cases)

    after = sha_snapshot()
    protected = sorted(set(before) | set(after))
    integrity = pd.DataFrame(dict(relative_path=p, before=before.get(p), after=after.get(p),
                                  unchanged=before.get(p) == after.get(p)) for p in protected)
    csv(integrity, "19_original_file_integrity.csv")
    check("Protected file SHA-256 before and after", before == after, len(protected))
    counts = Counter(row["status"] for row in CHECKS)
    status = "FAIL" if counts["FAIL"] else "BLOCKED" if counts["BLOCKED"] else "PASS_WITH_LIMITATIONS"
    csv(pd.DataFrame(CHECKS), "20_validation_results.csv")
    table_files = sorted(list(OUT.glob("*.csv")) + list(OUT.glob("*.parquet")))
    old.dump(OUT / "21_dashboard_data_catalog.json", {
        "usage": "read-only research artifacts",
        "units": {"return": "decimal", "weight": "decimal", "cash_and_nav": "KRW", "quantity": "adjusted fractional units"},
        "ticker_dtype": "string, including alphanumeric codes",
        "tables": {p.name: {"columns": list(pd.read_csv(p, nrows=0).columns) if p.suffix == ".csv"
                           else list(pd.read_parquet(p).columns)} for p in table_files},
    })
    primary = sensitivity.loc[sensitivity.strategy_id.eq(PRIMARY)]
    cost_row = costs.loc[costs.strategy_id.eq(PRIMARY)]
    turnover_row = turnover.loc[turnover.strategy_id.eq(PRIMARY)]
    primary_text = ""
    if not primary.empty and not cost_row.empty and not turnover_row.empty:
        p, c, t = primary.iloc[0], cost_row.iloc[0], turnover_row.iloc[0]
        primary_text = (f"20/30 OOS 순수익률 {p.total_return:.4%}, 월평균 양방향 회전율 {p.mean_two_way_turnover:.4%}. "
                        f"기준 전략 대비 회전율 감소 {t.two_way_turnover_reduction_ratio:.4%}, "
                        f"비용 절감 {c.cost_savings_krw:,.2f}원, 순수익률 차이 {c.net_return_difference*100:+.4f}%p.\n")
    notes = ("# Hysteresis 종목 선정과 회전율\n\n"
             "월말 순위 20위 이내에서 진입하고 실제 보유 종목은 30위까지 유지하는 정책을 사용했습니다. "
             "다음 거래일 시가에 동일가중 목표를 적용했습니다. 최초 편입을 포함한 월별 종목 교체율은 신규 목표 편입 수를 20으로 나눴습니다. "
             "금액 기준 양방향 회전율은 매수 및 매도 거래대금을 체결 전 NAV로 나눴습니다.\n\n"
             + primary_text + "\n"
             "보유 기간은 종가 기준 연속 보유의 거래일 수입니다. OOS 종료일에 열린 보유 구간의 관측분을 포함합니다. "
             "기업행위는 Cell 85-D의 연구용 근사 정산을 적용했습니다. "
             "12월 비교는 가상 종목 선정이며 11월 Q4 순위는 소급 추론입니다. "
             "12월 14일은 정기 리밸런싱 일자가 아닙니다. "
             "저장된 순위의 역사적 PIT 한계가 적용됩니다.\n")
    with (OUT / "22_presentation_notes.md").open("x", encoding="utf-8") as stream:
        stream.write(notes)
    summary = dict(status=status, policy={"entry_rank": 20, "exit_rank": 30, "target_stocks": 20,
                   "holding_state_source": "actual settled units at signal close", "frequency": "monthly"},
                   unit_tests=tests.status.value_counts().to_dict(), checks=dict(counts), total_checks=len(CHECKS),
                   baseline_reproduction="PASS" if baseline.passed.all() else "FAIL",
                   baseline_first_nav_failure=first, protected_files=len(protected),
                   original_files_modified=int((~integrity.unchanged).sum()), rankings_rows=len(ranks),
                   model_quarters=int(ranks.model_quarter.nunique()), signal_dates=len(schedule), valuation_dates=len(days),
                   completion={n: {"sessions": len(r["nav"]), "rebalances": len(r["monthly"]), "stop": r["stop"]}
                               for n, r in bundle.items()},
                   latest_case=cases, execution_environment={"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
                   cell85e="SKIPPED_BY_USER", output=old.rel(OUT), checkpoint=old.rel(CHECKPOINT))
    old.dump(OUT / "23_cell86_summary.json", summary)
    old.dump(CHECKPOINT, dict(cell=86, **summary,
                             files={p.relative_to(OUT).as_posix(): old.sha(p) for p in sorted(OUT.rglob("*")) if p.is_file()},
                             source_sha256={old.rel(p): old.sha(p) for p in
                                            [Path(__file__), ROOT / "src/hysteresis_selection.py"]}))
    print("\nREGIME AI - CELL 86 HYSTERESIS SUMMARY\n", flush=True)
    for key in ("policy", "unit_tests", "completion"):
        print(key, summary[key])
    print("\nPERFORMANCE - FULL OOS NET\n",
          stats.loc[~stats.strategy_id.str.endswith("_Gross"),
                    ["strategy_id", "total_return", "cagr", "annualized_volatility", "sharpe_ratio",
                     "maximum_drawdown", "mean_two_way_turnover", "total_transaction_costs"]].to_string(index=False))
    print("\nTURNOVER, COST AND SELECTION STABILITY\n", primary_text,
          primary.to_string(index=False))
    for key in ("latest_case", "total_checks", "checks", "baseline_reproduction", "protected_files",
                "original_files_modified", "output", "checkpoint", "status"):
        print(key, summary[key])


if __name__ == "__main__":
    run()
