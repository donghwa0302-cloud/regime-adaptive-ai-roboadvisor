"""Read-only transformations of stored portfolio books and trade journals."""
from itertools import combinations

import numpy as np
import pandas as pd

QTY_FLOOR = 1e-12
ACCOUNTING_KRW_ATOL = 1e-5  # existing backtest journal reconciliation
ACCOUNTING_RTOL = 1e-10
METRIC_TOL = (1e-8, 1e-6)  # frozen Cell 80-E comparisons


def normalize(frame):
    frame = frame.copy()
    if "ticker" in frame:
        if not frame.ticker.map(lambda t: isinstance(t, str)).all() or not frame.ticker.str.fullmatch(r"[A-Z0-9]{6}").all():
            raise ValueError("Expected preserved six-character ticker strings")
    for column in frame.columns.intersection(["date", "signal_date", "execution_date", "trade_date", "snapshot_date"]):
        frame[column] = pd.to_datetime(frame[column], errors="raise").dt.normalize()
    return frame


def historical_metadata(rows, history, date_column):
    """Resolve the last observed metadata at or before the requested date."""
    history = history.rename(columns={"date": "metadata_date", "name": "stock_name"})
    observations = history[["metadata_date", "ticker", "stock_name", "market", "sector"]]
    ordered = rows.assign(_order=np.arange(len(rows))).sort_values(date_column)
    return pd.merge_asof(ordered, observations.sort_values("metadata_date"), by="ticker",
                         left_on=date_column, right_on="metadata_date", direction="backward").sort_values("_order").drop(columns="_order")


def accounting_close(a, b):
    return np.allclose(a, b, atol=ACCOUNTING_KRW_ATOL, rtol=ACCOUNTING_RTOL)


def transition_flags(previous_target, target, before, after, transfers=(), unfilled_entries=()):
    previous_target, target, before, after, transfers, unfilled_entries = map(
        set, (previous_target, target, before, after, transfers, unfilled_entries))
    return {
        "NEW_TARGET_ENTRY": target - previous_target,
        "RETAINED_TARGET": target & previous_target,
        "TARGET_EXIT": previous_target - target,
        "ACTUAL_NEW_ENTRY": (after - before) - transfers,
        "ACTUAL_RETAINED": after & before,
        "ACTUAL_EXIT": (before - after) - transfers,
        "UNFILLED_EXIT": (before & after) - target,
        "UNFILLED_ENTRY": (target - after) & unfilled_entries,
        "CORPORATE_ACTION_TRANSFER": transfers,
    }


def calculate_holding_episodes(holdings, calendar):
    counts = []
    indexed = pd.Series(np.arange(len(calendar)), index=calendar)
    for ticker, table in holdings.loc[holdings.adjusted_units.gt(QTY_FLOOR)].groupby("ticker"):
        g = table.sort_values("date")
        runs = g.date.map(indexed).diff().ne(1).cumsum()
        lengths = g.groupby(runs).size()
        right_censored = g.date.iloc[-1] == calendar[-1]
        counts.append(dict(ticker=ticker, first_observed_holding_date=g.date.iloc[0],
                           last_observed_holding_date=g.date.iloc[-1], total_holding_trading_days=len(g),
                           holding_month_count=g.date.dt.to_period("M").nunique(),
                           number_of_holding_episodes=len(lengths), average_episode_length=lengths.mean(),
                           maximum_consecutive_holding_days=lengths.max(), average_actual_weight=g.weight.mean(),
                           maximum_actual_weight=g.weight.max(), entry_count=len(lengths),
                           exit_count=len(lengths)-int(right_censored), right_censored=right_censored))
    return pd.DataFrame(counts)


def reconciled_stock_pnl(holdings, trades, nav, corporate_events=False):
    """Bridge closing marks through signed reference trades and book costs once.

    A corporate action requires its own signed position journal. When present,
    this implementation retains the NAV and leaves stock attribution unavailable.
    """
    dates = pd.DatetimeIndex(nav.date)
    book = holdings.pivot(index="date", columns="ticker", values="market_value").reindex(dates).fillna(0.)
    flows = trades.assign(reference_flow=np.where(trades.side.eq("BUY"), trades.reference_notional,
                                                 -trades.reference_notional))
    traded = flows.groupby(["date", "ticker"]).reference_flow.sum().unstack(fill_value=0.)
    traded = traded.reindex(index=dates, columns=book.columns.union(traded.columns), fill_value=0.)
    book = book.reindex(columns=traded.columns, fill_value=0.)
    changes = book - book.shift(fill_value=0.)
    pnl = changes - traded
    day_cost = trades.groupby("date").total_cost.sum().reindex(dates, fill_value=0.)
    prior_nav = nav.set_index("date").nav.shift(fill_value=nav.nav.iloc[0])
    prior_cash = nav.set_index("date").cash.shift(fill_value=nav.cash.iloc[0])
    cash_residual = nav.set_index("date").cash - prior_cash + traded.sum(axis=1) + day_cost
    observed = nav.set_index("date").nav - prior_nav
    residual = observed - (pnl.sum(axis=1) - day_cost)
    valid = ((residual.abs() <= ACCOUNTING_KRW_ATOL) & (cash_residual.abs() <= ACCOUNTING_KRW_ATOL)
             & ((observed / prior_nav - nav.set_index("date").daily_return).abs() <= METRIC_TOL[0]))
    valid &= not corporate_events
    compare = pd.DataFrame(dict(date=dates, previous_nav=prior_nav, nav_change=observed,
                                stock_pnl=pnl.sum(axis=1).where(valid), transaction_cost=day_cost,
                                cash_pnl=pd.Series(0., index=dates).where(valid),
                                corporate_action_pnl=pd.Series(0., index=dates).where(valid),
                                other_identified_pnl=pd.Series(0., index=dates).where(valid),
                                unexplained_residual=(residual if not corporate_events else residual * np.nan),
                                cash_flow_residual=(cash_residual if not corporate_events else cash_residual * np.nan),
                                attribution_status=np.where(valid, "EXACT_RECONCILED", "NOT_AVAILABLE"))).reset_index(drop=True)
    active = (book.ne(0) | book.shift(fill_value=0.).ne(0) | traded.ne(0))
    rows = pnl.where(active & valid.to_numpy()[:, None]).stack().rename("pnl").rename_axis(["date", "ticker"]).reset_index()
    rows["component"] = "STOCK"
    zeros = [("TRANSACTION_COST", -day_cost), ("CASH", 0. * prior_nav),
             ("CORPORATE_ACTION", 0. * prior_nav), ("OTHER_IDENTIFIED", 0. * prior_nav),
             ("UNEXPLAINED_RESIDUAL", residual)]
    rows = pd.concat([rows, *[pd.DataFrame(dict(date=dates[valid], ticker=None, component=name, pnl=value[valid].to_numpy()))
                             for name, value in zeros]], ignore_index=True)
    rows["previous_nav"] = rows.date.map(prior_nav)
    rows["daily_contribution"] = rows.pnl / rows.previous_nav
    rows["linked_contribution"] = rows.pnl / nav.nav.iloc[0]
    rows["attribution_status"] = "EXACT_RECONCILED"
    return rows, compare


def portfolio_overlap(weights_a, weights_b):
    a, b = weights_a.align(weights_b, fill_value=0.)
    union = a.index.union(b.index)
    selected = weights_a.index.intersection(weights_b.index)
    return len(selected), len(selected)/len(union) if len(union) else np.nan, float((a-b).abs().sum())


def allocation_rows(targets, holdings, nav, classification):
    """Group each opening target and closing stock position by a dated classification."""
    target = targets.groupby(classification, dropna=False).agg(
        target_stock_count=("ticker", "count"), target_weight=("target_weight", "sum"))
    actual = holdings.groupby(classification, dropna=False).agg(
        actual_stock_count=("ticker", "count"), actual_weight=("actual_weight", "sum"))
    table = target.join(actual, how="outer").fillna(0.)
    table.loc["CASH"] = [0, max(0., 1-target.target_weight.sum()), 0, nav.cash / nav.nav]
    if nav.pending_entitlement_value:
        table.loc["PENDING_ENTITLEMENT"] = [0, 0., 0, nav.pending_entitlement_value / nav.nav]
    return table.rename_axis(classification).reset_index()


def build_portfolio_overlap(books):
    for (name_a, a), (name_b, b) in combinations(books.items(), 2):
        yield name_a, name_b, portfolio_overlap(a, b)
