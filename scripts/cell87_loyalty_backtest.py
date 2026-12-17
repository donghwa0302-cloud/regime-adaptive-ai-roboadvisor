"""Cell 87 selection replay using the Cell 86 execution and accounting helpers."""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

import cell86_hysteresis_backtest_v2 as c86
from src.corporate_action_settlement_v2 import Action, SettlementUnavailable
from src.hysteresis_selection import select_hysteresis_portfolio
from src.loyalty_selection import select_loyalty_portfolio as select

ROOT = c86.ROOT
old = c86.old
BASE = c86.BASE
HYST = c86.PRIMARY
PRIMARY = "AI_LOYALTY_003_EW_Net"
BONUSES = {BASE: 0., "AI_LOYALTY_003_EW": .03, "AI_LOYALTY_001_EW": .01,
           "AI_LOYALTY_002_EW": .02, "AI_LOYALTY_005_EW": .05}
HYST_FOLDER = ROOT / "results/hysteresis/cell86_v2"
HYST_CHECKPOINT = ROOT / "checkpoints/cell86_checkpoint_v2.json"
OUT = ROOT / "results/loyalty/cell87"


def protect():
    snapshot = c86.sha_snapshot()
    snapshot.update({old.rel(p): old.sha(p) for p in HYST_FOLDER.rglob("*") if p.is_file()})
    snapshot.update({old.rel(p): old.sha(p) for p in
                     (ROOT / "src/hysteresis_selection.py", Path(c86.__file__), HYST_CHECKPOINT)})
    return {p: h for p, h in snapshot.items() if not p.startswith(old.rel(OUT) + "/")}


def signal_selection(engine, ranks, members, frame, bonus):
    rows = ranks[["ticker", "name", "ai_rank", "predicted_return_20d", "model_quarter"]].copy()
    held = {ticker for ticker, quantity in engine.positions.items() if quantity > 0}
    pending = {claim.action.source: claim.action.event_id for claim in engine.claims.values()}
    rows = rows.set_index("ticker").reindex(sorted(set(rows.ticker) | held | set(pending))).reset_index()
    rows["is_member"] = rows.ticker.isin(members)
    rows["inference_available"] = rows.ai_rank.notna()
    rows["signal_tradable"] = [engine.can_trade(ticker, frame) for ticker in rows.ticker]
    rows["pending_settlement_event"] = rows.ticker.map(pending)
    result = select(rows, engine.positions, loyalty_bonus=bonus)
    audit = result.selection_audit
    claims = audit.pending_settlement_event.notna() & ~audit.held_indicator & ~audit.selected
    audit.loc[claims, ["decision", "reason", "selection_reason"]] = [
        "PENDING_CLAIM", "separate non-tradable entitlement", "separate non-tradable entitlement"]
    return result


def execute_rebalance(engine, result, signal, day, frame, action_ids):
    audit, record = c86.execute_rebalance(engine, result, signal, day, frame, action_ids)
    selected = audit.loc[audit.selected]
    record.update(mean_original_ai_rank=selected.original_ai_rank.mean(),
                  worst_original_ai_rank=selected.original_ai_rank.max(),
                  mean_adjusted_rank=selected.adjusted_rank.mean(),
                  bonus_applied_count=int(audit.applied_bonus.gt(0).sum()),
                  bonus_induced_selection_count=int(audit.bonus_induced_selection.sum()),
                  zero_bonus_set_difference=int(audit.selected.ne(audit.zero_bonus_selected).sum()))
    return audit, record


def unit_tests():
    cfg = {"initial_capital": 1000., "commission_rate": 0., "slippage_rate": 0.,
           "sell_tax_by_year": {"2025": 0.}}
    day = pd.Timestamp("2025-01-31")
    codes = [f"{i:06d}" for i in range(1, 42)]
    frame = pd.DataFrame({"ticker": codes, "name": codes, "ai_rank": range(1, 42),
                          "predicted_return_20d": np.linspace(.4, -.4, 41),
                          "is_member": True, "model_quarter": "2025Q1"})
    positions = {codes[0]: 1., codes[20]: 2., codes[21]: 0.}
    result = select(frame, positions)
    audit = result.selection_audit.set_index("ticker")
    top20 = tuple(codes[:20])
    raw = frame.set_index("ticker")
    missing = frame.assign(ai_rank=frame.ai_rank.where(frame.ticker.ne(codes[-1])))
    excluded = frame.assign(is_member=frame.ticker.ne(codes[-1]))
    quote = pd.DataFrame({"adj_open": [100.], "adj_close": [100.], "tradable": [False]}, index=[codes[-1]])
    quote.attrs["session_date"] = day
    halted = c86.create_engine(cfg, "Net", [])
    halted.positions[codes[-1]] = 1.
    halted.last_marks[codes[-1]] = 100.
    halted.advance(day, quote)
    halted.rebalance(day, day - pd.Timedelta(days=1), {}, quote)
    action = Action("test", codes[-1], None, day, day + pd.Timedelta(days=3), day, 1., 100., cash_per_share=200.)
    engine = c86.create_engine(cfg, "Net", [action])
    engine.positions[codes[-1]] = 1.
    engine.advance(day, quote)
    engine.mark_close(day, quote)
    pending = signal_selection(engine, missing, set(codes), quote, .03).selection_audit.set_index("ticker")
    short = select(frame.head(17), {})
    one = select(frame.head(1), {})
    empty = select(frame.head(0), {codes[0]: 2.})
    tie = select(frame, {codes[20]: 1}, loyalty_bonus=.025).loyalty_rankings
    bad = []
    for value in (-.01, np.inf, -np.inf, np.nan):
        try:
            select(frame, {}, loyalty_bonus=value)
        except ValueError:
            bad.append(value)
    # Replay with a future rank and buy replacing every prior rank to check the close snapshot.
    future = day + pd.Timedelta(days=3)
    days = pd.DatetimeIndex([day, future], name="date")
    first = pd.DataFrame({"adj_open": 100., "adj_close": 100., "tradable": True}, index=codes)
    second = first.copy()
    first.attrs["session_date"] = day
    second.attrs["session_date"] = future
    ranks = pd.concat([frame.assign(date=day),
                       frame.assign(date=future, ai_rank=list(reversed(range(1, 42))))])
    schedule = pd.DataFrame({"signal_date": [day], "execution_date": [future]})
    dated = replay(days, {day: first, future: second}, schedule, ranks, {day: set(codes)},
                   cfg, [], {}, "UNIT", .03, "Net")["audit"]
    cases = [
        ("first base score is one", audit.at[codes[0], "base_score"] == 1.),
        ("last base score is zero", audit.at[codes[-1], "base_score"] == 0.),
        ("bonus applies to settled positive holdings", set(audit.index[audit.applied_bonus.gt(0)]) == {codes[0], codes[20]}),
        ("unheld bonus is zero", audit.loc[~audit.held_indicator, "applied_bonus"].eq(0.).all()),
        ("zero bonus reproduces Top20", select(frame, positions, loyalty_bonus=0.).selected_stocks == top20),
        ("initial book reproduces Top20", select(frame, {}).selected_stocks == top20),
        ("bonus score can exceed one", audit.at[codes[0], "loyalty_score"] == 1.03),
        ("original ordinal ranks preserved", audit.original_ai_rank.equals(raw.ai_rank)),
        ("original predictions preserved", audit.original_prediction.equals(raw.predicted_return_20d)),
        ("exact tie uses original ordinal rank", tie.loc[tie.ticker.isin(codes[19:21]), "ticker"].tolist() == codes[19:21]),
        ("missing ranks and scores stay null", pd.isna(select(missing, positions).selection_audit.iloc[-1].loyalty_score)
         and pd.isna(select(missing, positions).selection_audit.iloc[-1].adjusted_rank)),
        ("removed member remains ineligible", select(excluded, {codes[-1]: 1.}).selection_audit.iloc[-1].applied_bonus == 0.),
        ("halted exit order leaves position intact", halted.positions[codes[-1]] == 1. and not halted.trades and len(halted.unfilled) == 1),
        ("unfilled target has no bonus and real holding does", audit.at[codes[21], "applied_bonus"] == 0.
         and audit.at[codes[20], "applied_bonus"] == .03),
        ("pending claim receives no bonus", len(engine.claims) == 1 and not pending.at[codes[-1], "held_indicator"]
         and pending.at[codes[-1], "applied_bonus"] == 0. and pending.at[codes[-1], "decision"] == "PENDING_CLAIM"),
        ("unfilled slots preserve cash", c86.close(1 - short.selection_audit.target_weight.sum(), .15)),
        ("single candidate scores one", one.selection_audit.iloc[0].base_score == 1.),
        ("empty signal has no selection", not empty.selected_stocks and empty.exit_candidates == (codes[0],)),
        ("future rankings and execution holdings absent at signal", set(dated.loc[dated.selected, "ticker"]) == set(top20)
         and not dated.held_indicator.any() and dated.units_after_execution.gt(0).any()),
        ("target unique", len(set(result.selected_stocks)) == len(result.selected_stocks)),
        ("input order invariant", result.selected_stocks == select(frame.sample(frac=1, random_state=42), positions).selected_stocks),
        ("invalid bonuses rejected", len(bad) == 4),
        ("fixed allocations plus residual cash equal one", short.selection_audit.loc[short.selection_audit.selected, "target_weight"].eq(.05).all()
         and c86.close(short.selection_audit.target_weight.sum() + 3 / 20, 1.)),
        ("higher-ranked newcomer can replace incumbent", codes[0] in select(frame, {codes[-1]: 1.}).new_entries
         and codes[-1] in select(frame, {codes[-1]: 1.}).exit_candidates),
    ]
    return pd.DataFrame([dict(test=f"TEST {i:02}", description=name, status="PASS" if ok else "FAIL")
                         for i, (name, ok) in enumerate(cases, 1)])

def replay(days, market, schedule, ranks, members, cfg, actions, blockers, strategy, bonus, mode):
    engine = c86.create_engine(cfg, mode, actions)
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
                result = signal_selection(engine, known_ranks[day], members[day], frame, bonus)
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




def verify_selection(name, data, stored_ranks, bonus):
    audit = data["audit"]
    valid = audit.loc[audit.is_member & audit.original_ai_rank.notna()].copy()
    archived = stored_ranks[["date", "ticker", "ai_rank", "predicted_return_20d"]].rename(
        columns={"date": "signal_date"})
    compared = valid.merge(archived, on=["signal_date", "ticker"], validate="one_to_one")
    c86.check(f"{name} preserves complete original score and rank cross sections",
              len(compared) == len(valid) == int(archived.signal_date.isin(audit.signal_date).sum())
              and compared.original_ai_rank.eq(compared.ai_rank_y).all()
              and compared.original_prediction.eq(compared.predicted_return_20d_y).all())
    eligible = audit.is_member & audit.original_ai_rank.notna()
    c86.check(f"{name} positive settled shares gate applied bonus",
              audit.held_indicator.eq(audit.previous_actual_units.gt(0)).all()
              and audit.applied_bonus.eq(np.where(eligible & audit.held_indicator, bonus, 0.)).all()
              and audit.loc[~eligible, ["base_score", "loyalty_score", "adjusted_rank"]].isna().all(axis=None))
    correct = True
    for _, group in valid.groupby("signal_date"):
        n = len(group)
        base = (n - group.original_ai_rank) / (n - 1) if n > 1 else np.ones(n)
        key = {row.ticker: (-(Fraction(n - int(row.original_ai_rank), n - 1) if n > 1 else 1)
                            - Fraction(str(bonus)) * int(row.held_indicator), row.original_ai_rank, row.ticker)
               for row in group.itertuples()}
        order = sorted(key, key=key.get)
        ordered = group.sort_values("adjusted_rank")
        expected_selection = set(order[:20])
        expected_zero = set(group.nsmallest(20, "original_ai_rank").ticker)
        correct &= (c86.close(group.base_score, base, (1e-14, 0))
                    and c86.close(group.loyalty_score, group.base_score + group.applied_bonus, (1e-14, 0))
                    and ordered.ticker.tolist() == order
                    and ordered.adjusted_rank.tolist() == list(range(1, n + 1))
                    and set(group.loc[group.selected, "ticker"]) == expected_selection
                    and set(group.loc[group.zero_bonus_selected, "ticker"]) == expected_zero
                    and set(group.loc[group.bonus_induced_selection, "ticker"]) == expected_selection - expected_zero)
    c86.check(f"{name} scores, ties, adjusted ordering and same-state zero-bonus comparison", correct)
    first = audit.signal_date.min()
    opening = audit.loc[audit.signal_date.eq(first)]
    c86.check(f"{name} first selection has no holdings and matches original Top20",
              not opening.held_indicator.any() and opening.selected.eq(opening.zero_bonus_selected).all())


def latest_cases():
    pair = pd.read_parquet(c86.LIVE / "17_loyalty_input.parquet")
    for col in ("signal_date", "previous_signal_date"):
        pair[col] = pd.to_datetime(pair[col], format="%Y-%m-%d", errors="raise")
    prior_hyst = old.csv(HYST_FOLDER / "16_latest_inference_case.csv", dtype={"ticker": str})
    changes = old.csv(ROOT / "results/live_inference/20261214/audit_v2/12_membership_changes.csv", dtype={"ticker": str})
    removed = set(changes.loc[changes.change.eq("removed"), "ticker"])
    entrants = set(changes.loc[changes.change.eq("new_entrant"), "ticker"])
    results = []
    summary = {}
    for model, group in pair.groupby("model_id"):
        held = set(group.loc[group.previous_top20_member, "ticker"])
        baseline = set(group.loc[group.current_top20_member, "ticker"])
        ranks = group.rename(columns={"rank": "ai_rank", "raw_prediction": "predicted_return_20d",
                                      "previous_rank": "nov30_rank"}).copy()
        ranks["is_member"] = ~ranks.ticker.isin(removed)
        hyst = set(prior_hyst.loc[prior_hyst.model_id.eq(model) & prior_hyst.hysteresis_selected, "ticker"])
        checked_hyst = select_hysteresis_portfolio(ranks, dict.fromkeys(held, 1.)).selected_stocks
        out = select(ranks, dict.fromkeys(held, 1.), loyalty_bonus=.03)
        chosen = set(out.selected_stocks)
        audit = out.selection_audit.rename(columns={"original_ai_rank": "dec14_original_rank",
                                                    "adjusted_rank": "loyalty_adjusted_rank",
                                                    "held_indicator": "previous_hypothetical_holding",
                                                    "selected": "loyalty_selected"})
        audit["baseline_selected"] = audit.ticker.isin(baseline)
        audit["hysteresis_selected"] = audit.ticker.isin(hyst)
        audit["membership_status"] = np.select(
            [audit.ticker.isin(removed), audit.ticker.isin(entrants), audit.dec14_original_rank.isna()],
            ["UNIVERSE_EXIT", "NEW_MEMBER", "MEMBER_WITHOUT_CURRENT_RANK"], default="CONTINUING_MEMBER")
        audit["hypothetical_only"] = True
        audit["november_q4_retrospective"] = model == "2026Q4"
        audit["scheduled_rebalance"] = False
        results.append(audit)
        summary[model] = dict(baseline_retained=len(held & baseline), hysteresis_retained=len(held & hyst),
                              loyalty_retained=len(held & chosen), actual_trades_generated=0)
        c86.check(f"{model} normalized December example and stored Hysteresis match",
                  set(checked_hyst) == hyst and len(held) == len(baseline) == len(hyst) == len(chosen) == 20
                  and group.signal_date.eq(pd.Timestamp("2026-12-14")).all()
                  and group.previous_signal_date.eq(pd.Timestamp("2026-11-30")).all()
                  and audit.loc[audit.dec14_original_rank.isna(), ["loyalty_score", "loyalty_adjusted_rank"]].isna().all(axis=None))
    return pd.concat(results, ignore_index=True), summary


def read_hysteresis():
    get = lambda file: old.csv(HYST_FOLDER / file)
    perf = get("10_performance_summary.csv")
    nav = pd.read_parquet(HYST_FOLDER / "06_daily_nav.parquet")
    tables = {
        "stats": perf, "nav": nav, "monthly": get("05_monthly_retention_summary.csv"),
        "cost": get("12_transaction_cost_comparison.csv"), "turnover": get("11_turnover_comparison.csv"),
        "M": get("14_monthly_performance.csv"), "Y": get("15_yearly_performance.csv"),
    }
    return {k: v.loc[v.strategy_id.str.startswith("AI_HYSTERESIS_")].copy() for k, v in tables.items()}


def comparisons(stats, costs, turnover):
    indexed = stats.set_index("strategy_id")
    columns = {
        "total_return": "net_return", "sharpe_ratio": "sharpe", "maximum_drawdown": "mdd",
        "mean_two_way_turnover": "two_way_turnover", "total_transaction_costs": "transaction_costs",
    }
    ratios = []
    for name in indexed.index[indexed.index.str.startswith("AI_LOYALTY_") & indexed.index.str.endswith("_Net")]:
        line = {"strategy_id": name}
        for ref, tag in ((BASE + "_Net", "vs_top20"), (HYST, "vs_hysteresis_20_30")):
            if ref in indexed.index:
                for col, label in columns.items():
                    line[f"{label}_difference_{tag}"] = indexed.at[name, col] - indexed.at[ref, col]
        ratios.append(line)
    diff = pd.DataFrame(ratios, columns=None if ratios else ["strategy_id"])
    return costs.merge(diff, on="strategy_id", how="left"), turnover.merge(diff, on="strategy_id", how="left"), diff


def diagrams(navs, monthly, stats, cases):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    folder = OUT / "figures"
    folder.mkdir()
    names = {BASE + "_Net": "Top20 EW", HYST: "Hysteresis 20/30", PRIMARY: "Loyalty 0.03",
             "AI_MVO_Net": "AI MVO", "Mixed_TR_50_50": "Mixed TR (index)"}
    for bonus in (.01, .02, .05):
        names[f"AI_LOYALTY_{bonus*100:03.0f}_EW_Net"] = f"Loyalty {bonus:.2f}"
    period = "2025-01-02 to 2026-11-30 | Net of modeled costs, except Mixed TR index"

    def save(fig, ax, filename, title, ylabel, subtitle=period, pct=False, legend=False):
        fig.suptitle(title, x=.09, ha="left", fontsize=16, fontweight="bold")
        ax.set_title(subtitle, loc="left", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.23)
        if pct:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if legend:
            ax.legend(fontsize=8, ncols=2)
        fig.tight_layout()
        with (folder / filename).open("xb") as stream:
            fig.savefig(stream, dpi=145, format="png", bbox_inches="tight")
        plt.close(fig)

    core = [BASE + "_Net", HYST, PRIMARY, "AI_MVO_Net", "Mixed_TR_50_50"]
    for filename, title, ylabel, transform, pct in [
        ("01_cumulative_nav_comparison.png", "Cumulative NAV", "KRW millions", lambda s: s / 1e6, False),
        ("02_drawdown_comparison.png", "Drawdowns", "Drawdown", lambda s: s / s.cummax() - 1, True),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4.7))
        for name in core:
            if name in navs:
                series = navs[name]
                ax.plot(series.index, transform(series), label=names[name], linewidth=2 if name == PRIMARY else 1.3)
        save(fig, ax, filename, title, ylabel, pct=pct, legend=True)
    for column, filename, title, ylabel, pct in [
        ("two_way_turnover", "03_monthly_turnover_comparison.png", "Monthly turnover", "Two-way turnover", True),
        ("retained_count", "05_monthly_stock_retention.png", "Monthly stocks retained", "Stock count", False),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4.7))
        for name, group in monthly.loc[monthly.strategy_id.isin(core[:3])].groupby("strategy_id"):
            ax.plot(pd.to_datetime(group.execution_date), group[column], marker=".", label=names[name])
        save(fig, ax, filename, title, ylabel, pct=pct, legend=True)
    indexed = stats.set_index("strategy_id")
    core_stats = indexed.reindex(core[:3]).dropna(subset=["total_return"])
    fig, ax = plt.subplots(figsize=(9, 4.7))
    bottom = np.zeros(len(core_stats))
    for col, title in [("commission", "Commission"), ("slippage", "Slippage"), ("sell_tax", "Sell tax")]:
        values = core_stats[col].to_numpy() / 1e6
        ax.bar(core_stats.index.map(names), values, bottom=bottom, label=title)
        bottom += values
    save(fig, ax, "04_transaction_cost_comparison.png", "Trading costs", "KRW millions", legend=True)
    loyalty = indexed.loc[indexed.index.str.startswith("AI_LOYALTY_") & indexed.index.str.endswith("_Net")].sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.7))
    ax.bar(loyalty.index.map(names), loyalty.total_return, color=["#16836b" if n == PRIMARY else "#628db6" for n in loyalty.index])
    save(fig, ax, "06_loyalty_bonus_sensitivity.png", "Fixed bonus sensitivity", "Cumulative return", pct=True)
    fig, ax = plt.subplots(figsize=(9, 4.7))
    x = np.arange(len(core_stats))
    ax.bar(x - .18, core_stats.total_return, .36, label="Cumulative return")
    ax.bar(x + .18, core_stats.mean_two_way_turnover, .36, label="Monthly two-way turnover")
    ax.set_xticks(x, core_stats.index.map(names))
    save(fig, ax, "07_hysteresis_vs_loyalty.png", "Hysteresis and Loyalty", "Return or turnover", pct=True, legend=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, row in indexed.loc[indexed.index.isin(names)].iterrows():
        ax.scatter(row.annualized_volatility, row.cagr, s=48, label=names[name])
    ax.set_xlabel("Annualized volatility")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, "08_risk_return_comparison.png", "Risk and return", "CAGR", pct=True, legend=True)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    x = np.arange(len(cases))
    for i, (key, title) in enumerate(zip(("baseline_retained", "hysteresis_retained", "loyalty_retained"),
                                        ("Top20", "Hysteresis 20/30", "Loyalty 0.03"), strict=True)):
        ax.bar(x + (i - 1)*.24, [row[key] for row in cases.values()], .24, label=title)
    ax.set_xticks(x, list(cases))
    save(fig, ax, "09_latest_loyalty_case.png", "Illustrative stock retention", "Stock count",
         subtitle="2026-11-30 to 2026-12-14 | Hypothetical, before costs | November Q4 retrospective", legend=True)



def run():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=1)
    version = parser.parse_args().version
    if version < 1:
        parser.error("--version must be positive")
    suffix = "" if version == 1 else f"_v{version}"
    OUT = ROOT / f"results/loyalty/cell87{suffix}"
    checkpoint = ROOT / f"checkpoints/cell87_checkpoint{suffix}.json"
    if OUT.exists() or checkpoint.exists():
        raise FileExistsError("Choose a new --version to preserve existing output.")
    c86.sys.stdout.reconfigure(encoding="utf-8")

    before = protect()
    c86.verify_previous(before)
    previous = old.read(HYST_CHECKPOINT)
    c86.require("Cell 86 final source and output hashes",
                all(before.get(old.rel(HYST_FOLDER / p)) == h for p, h in previous["files"].items())
                and all(before.get(p) == h for p, h in previous["source_sha256"].items())
                and previous["status"] == "PASS_WITH_LIMITATIONS")
    print(f"Protected SHA-256 baseline: {len(before)} files", flush=True)
    cfg = old.read(old.OOS / "frozen_oos_config.json")
    days, market, guards, sources = old.load_market(cfg)
    for day, frame in market.items():
        frame.attrs["session_date"] = day
    schedule, ranks, members = c86.inputs(cfg, days)
    actions, blockers = c86.settlements(days, guards)
    tests = unit_tests()
    c86.require("All 24 required unit tests", tests.status.eq("PASS").all(), tests.to_string(index=False))
    latest, cases = latest_cases()

    bundle = {}
    for strategy, bonus in BONUSES.items():
        for mode in ("Gross", "Net"):
            name = f"{strategy}_{mode}"
            data = replay(days, market, schedule, ranks, members, cfg, actions, blockers, strategy, bonus, mode)
            bundle[name] = data
            c86.verify_replay(name, data, days, schedule, blockers, cfg, exit_rank=float("inf"))
            verify_selection(name, data, ranks, bonus)
    frozen = pd.read_parquet(old.FINAL / "performance_full_oos.parquet")
    baseline = c86.baseline_comparison(bundle, frozen, cfg)
    saved_nav = pd.read_parquet(old.OOS / "oos_equal_weight_nav.parquet").set_index("date").nav
    trial_nav = bundle[BASE + "_Net"]["nav"].set_index("date").nav
    baseline_nav_error = float((trial_nav - saved_nav).abs().max())
    if not baseline.passed.all():
        c86.check("Baseline discrepancy journal", False, bundle[BASE + "_Net"]["ledger"].to_dict("records"), "WARNING")
    bench = old.csv(c86.BENCH / "11_benchmark_performance_summary.csv")
    stats, navs, turnover, costs, periods = c86.performance(bundle, days, cfg, bench)
    hyst = read_hysteresis()
    for name, group in hyst["nav"].groupby("strategy_id"):
        series = group.set_index("date").nav
        if c86.check(f"{name} frozen comparative NAV grid", series.index.equals(days)):
            navs[name] = series
    for name in ("stats", "turnover", "cost", "M", "Y", "monthly"):
        hyst[name] = hyst[name].loc[hyst[name].strategy_id.isin(navs)]
    stats = pd.concat([stats, hyst["stats"]], ignore_index=True)
    turnover = pd.concat([turnover, hyst["turnover"]], ignore_index=True)
    costs = pd.concat([costs, hyst["cost"]], ignore_index=True)

    audit = c86.tagged(bundle, "audit")
    selected = audit.loc[audit.selected].sort_values(["strategy_id", "signal_date", "adjusted_rank"])
    monthly = c86.tagged(bundle, "monthly")
    nav = c86.tagged(bundle, "nav")
    turnover_source_columns = ["strategy_id", "mean_buy_turnover", "mean_sell_turnover",
                               "mean_two_way_turnover", "mean_one_way_turnover"]
    # Keep turnover/cost definitions alongside the comparators that published them.
    missing_refs = stats.loc[~stats.strategy_id.isin(turnover.strategy_id)]
    turnover = pd.concat([turnover, missing_refs[turnover_source_columns]], ignore_index=True)
    missing_costs = stats.loc[~stats.strategy_id.isin(costs.strategy_id)]
    costs = pd.concat([costs, missing_costs[["strategy_id", "total_transaction_costs", "transaction_cost_drag"]]],
                      ignore_index=True)
    costs, turnover, differences = comparisons(stats, costs, turnover)
    stability = monthly.groupby("strategy_id").agg(
        average_retained=("retained_count", "mean"), average_new=("new_entry_count", "mean"),
        average_replacement_ratio=("replacement_ratio", "mean"),
        average_original_rank=("mean_original_ai_rank", "mean"),
        bonus_applied_count=("bonus_applied_count", "sum"), bonus_induced_selection_count=("bonus_induced_selection_count", "sum"),
        total_retained_outside_top20=("retained_outside_top20", "sum"),
        unfilled_exit_events=("unfilled_exit_count", "sum"), zero_bonus_set_difference=("zero_bonus_set_difference", "sum")
    ).reset_index()
    sensitivity = stats.merge(stability, on="strategy_id").merge(
        turnover[["strategy_id", "average_holding_sessions", "right_censored_holding_spells", "total_trade_count"]],
        on="strategy_id").merge(differences, on="strategy_id", how="left")
    sensitivity["bonus"] = sensitivity.strategy_id.str.rsplit("_", n=1).str[0].map(BONUSES)
    c86.CHECKS.extend(old.CHECKS)
    c86.check("Research corporate action settlement limitation", False,
              "Actual posting dates, fractional cash and tax treatment have not been verified.", "WARNING")

    OUT.mkdir(parents=True, exist_ok=False)

    def csv(frame, filename):
        frame.to_csv(OUT / filename, index=False, encoding="utf-8-sig", mode="x")

    def pq(frame, filename):
        with (OUT / filename).open("xb") as stream:
            frame.to_parquet(stream, index=False)

    old.dump(OUT / "01_loyalty_policy.json", dict(
        strategy="AI_LOYALTY_003_EW", primary_bonus=.03, sensitivity_bonuses=[.01, .02, .05], target_count=20,
        target_weight=.05, holding_state="positive settled shares at monthly signal close",
        base_score="(N - rank) / (N - 1); one for singleton; null for ineligible",
        loyalty_score="base_score + loyalty_bonus * held_indicator for eligible ranks",
        ties="exact rational score descending, original rank ascending, ticker ascending",
        weight_policy="equal target weight, cash for empty slots", market_sources=sources,
        fee_config={k: cfg[k] for k in ("commission_rate", "slippage_rate", "sell_tax_by_year")},
        retrospective_design="Primary bonus set before Cell 87 execution with Cell 86 OOS results already known",
        baseline_tolerance={"KRW": c86.MONEY, "performance": c86.METRIC, "quantity": c86.UNITS, "price": c86.PRICE},
        holding_period="contiguous observed closing holding sessions including right-censored spells",
        cell85e="SKIPPED_BY_USER"))
    csv(tests, "02_unit_test_results.csv")
    pq(selected, "03_monthly_selection.parquet")
    pq(audit, "04_loyalty_ranking_audit.parquet")
    csv(monthly, "05_monthly_retention_summary.csv")
    pq(nav, "06_daily_nav.parquet")
    pq(nav[["strategy_id", "date", "daily_return", "cumulative_return"]], "07_daily_returns.parquet")
    pq(c86.tagged(bundle, "trades"), "08_trade_ledger.parquet")
    pq(c86.tagged(bundle, "holdings"), "09_daily_holdings.parquet")
    csv(stats, "10_performance_summary.csv")
    csv(turnover, "11_turnover_comparison.csv")
    csv(costs, "12_transaction_cost_comparison.csv")
    csv(sensitivity, "13_bonus_sensitivity.csv")
    for freq, filename in [("M", "14_monthly_performance.csv"), ("Y", "15_yearly_performance.csv")]:
        csv(pd.concat([pd.DataFrame(periods[freq]), hyst[freq]], ignore_index=True), filename)
    csv(latest, "16_latest_inference_case.csv")
    csv(baseline, "17_baseline_reproduction.csv")
    csv(c86.action_audit(bundle, actions, blockers), "18_corporate_action_audit.csv")
    diagrams(navs, pd.concat([monthly, hyst["monthly"]], ignore_index=True), stats, cases)

    after = protect()
    keys = sorted(set(before) | set(after))
    integrity = pd.DataFrame(dict(relative_path=p, before=before.get(p), after=after.get(p),
                                  unchanged=before.get(p) == after.get(p)) for p in keys)
    csv(integrity, "19_original_file_integrity.csv")
    c86.check("Full protected SHA-256 before and after", before == after, len(keys))
    counts = Counter(row["status"] for row in c86.CHECKS)
    status = "FAIL" if counts["FAIL"] else "BLOCKED" if counts["BLOCKED"] else "PASS_WITH_LIMITATIONS"
    csv(pd.DataFrame(c86.CHECKS), "20_validation_results.csv")
    import pyarrow.parquet as arrow_parquet
    catalog = {p.name: {"columns": list(pd.read_csv(p, nrows=0).columns) if p.suffix == ".csv"
                       else arrow_parquet.read_schema(p).names}
               for p in sorted(OUT.iterdir()) if p.suffix in (".csv", ".parquet")}
    old.dump(OUT / "21_dashboard_data_catalog.json",
             dict(tables=catalog, units={"returns_weights": "decimal", "nav_cost_cash": "KRW",
                                         "ticker": "six-character string", "shares": "fractional adjusted share units"}))
    notes = (
        "# Loyalty Weighting 종목 선정과 회전율\n\n"
        "월말 실제 보유 종목에 선정 점수 보너스 0.03을 적용하고, 선정된 각 종목에는 목표 비중 5%를 부여했습니다. "
        "0.03은 이번 실행 전에 고정했으며 당시 Cell 86의 OOS 결과는 이미 알려져 있었습니다. "
        "동일한 신호와 보유 상태에서 보너스 0을 적용한 경우를 비교했습니다.\n\n"
        "총 거래비용과 Gross·Net 수익률 차이는 별도 지표입니다. Gross·Net 차이는 종목 구성 변화의 인과효과를 식별하지 못합니다. "
        "Mixed TR은 근사 총수익지수이며 주식 전략과 거래비용 기준이 다릅니다. "
        "기업행위는 Cell 85-D의 연구용 근사 정산 기준을 사용했습니다. 실제 정산일, 단주대금, 세무 처리는 미검증입니다.\n\n"
        "12월 14일 비교는 정기 리밸런싱일이 아닌 날짜의 가상 선정 사례입니다. "
        "Q4의 11월 30일 순위는 소급 추론 결과입니다. 이 사례에서 체결은 0건입니다.\n"
    )
    with (OUT / "22_presentation_notes.md").open("x", encoding="utf-8") as stream:
        stream.write(notes)
    primary_rows = sensitivity.loc[sensitivity.strategy_id.eq(PRIMARY)].replace({np.nan: None}).to_dict("records")
    summary = dict(
        cell=87, status=status, primary_bonus=.03, sensitivity_bonuses=[.01, .02, .05], target_count=20,
        holding_state="actual positive settled quantities at signal close", frequency="monthly",
        baseline_reproduction="PASS" if baseline.passed.all() else "FAIL",
        baseline_daily_nav_max_error=baseline_nav_error, checks=dict(counts), total_checks=len(c86.CHECKS),
        unit_tests=tests.status.value_counts().to_dict(), rankings_rows=len(ranks), quarters=int(ranks.model_quarter.nunique()),
        protected_files=len(keys), original_files_modified=int((~integrity.unchanged).sum()),
        completion={name: {"sessions": len(r["nav"]), "rebalances": len(r["monthly"]), "stop": r["stop"]}
                    for name, r in bundle.items()},
        latest=cases, actual_latest_trades_generated=0, primary=primary_rows[0] if primary_rows else None,
        output=old.rel(OUT), checkpoint=old.rel(checkpoint), cell85e="SKIPPED_BY_USER")
    old.dump(OUT / "23_cell87_summary.json", summary)
    old.dump(checkpoint, dict(**summary,
                              files={p.relative_to(OUT).as_posix(): old.sha(p) for p in sorted(OUT.rglob("*")) if p.is_file()},
                              source_sha256={old.rel(p): old.sha(p) for p in (Path(__file__), ROOT / "src/loyalty_selection.py")}))
    print("\nREGIME AI — CELL 87 LOYALTY SUMMARY")
    for key in ("primary_bonus", "sensitivity_bonuses", "target_count", "holding_state", "frequency", "unit_tests", "completion"):
        print(key, summary[key])
    print("\nPERFORMANCE — FULL OOS NET\n", stats.loc[~stats.strategy_id.str.endswith("_Gross"),
          ["strategy_id", "total_return", "cagr", "annualized_volatility", "sharpe_ratio", "maximum_drawdown",
           "mean_two_way_turnover", "total_transaction_costs"]].to_string(index=False))
    print("\nTURNOVER, COST, HYSTERESIS COMPARISON AND SELECTION STABILITY")
    print(sensitivity.loc[sensitivity.strategy_id.eq(PRIMARY)].T.to_string(header=False))
    for key in ("latest", "actual_latest_trades_generated", "total_checks", "checks", "baseline_reproduction",
                "protected_files", "original_files_modified", "output", "checkpoint", "status"):
        print(key, summary[key])
    print("NEXT STEP: CELL 88 — HRP")


if __name__ == "__main__":
    run()
