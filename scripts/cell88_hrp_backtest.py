"""Cell 88 replays fixed Top20 baskets and audits HRP allocations."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, is_valid_linkage
from scipy.spatial.distance import squareform

import cell86_hysteresis_backtest_v2 as common
import verify_backtest_local as replay_ref
from src.corporate_action_settlement_v2 import SettlementUnavailable
from src.hrp_optimization import (build_hierarchical_clusters, calculate_cluster_variance,
                                  calculate_hrp_weights, correlation_to_distance, covariance_to_correlation,
                                  inverse_variance_weights, project_hrp_weights, validate_hrp_weights)
from src.portfolio_optimization import apply_rank_calibration, optimize_portfolio
from src.risk_estimation import build_return_panel, estimate_ledoit_wolf

ROOT = common.ROOT
old = common.old
EW = common.BASE
MVO = "AI_TOP20_MVO"
STANDARD = "AI_TOP20_HRP_STANDARD"
PRIMARY = "AI_TOP20_HRP_CONSTRAINED"
STRATEGIES = (EW, MVO, STANDARD, PRIMARY)
LOOKBACK, MIN_OBS, HORIZON, ANNUAL = 252, 200, 20, 252
STOCK_CAP, SECTOR_CAP = .10, .30
OUT = ROOT / "results/hrp/cell88"
CELL87 = ROOT / "results/loyalty/cell87"


def snapshot():
    hashes = common.sha_snapshot()
    frozen = (common.OUT, ROOT / "src/hysteresis_selection.py", Path(common.__file__),
              ROOT / "checkpoints/cell86_checkpoint_v2.json")
    for item in frozen:
        paths = item.rglob("*") if item.is_dir() else (item,)
        hashes.update({old.rel(p): old.sha(p) for p in paths if p.is_file()})
    return {p: h for p, h in hashes.items() if not p.startswith(old.rel(OUT) + "/")}


def unit_tests():
    cov = np.array([[1., .25], [.25, 4.]])
    corr = covariance_to_correlation(cov)
    d = correlation_to_distance(corr)
    identity = np.eye(4)
    h = calculate_hrp_weights(cov)
    uniform = np.repeat(.05, 20)
    sectors = np.repeat(list("ABCDE"), 4)
    stock_target = uniform.copy()
    stock_target[[0, 1]] = [.14, .01]
    stock_target[5] = 0.
    sector_target = np.r_[np.repeat(.095, 4), np.repeat(.03875, 16)]
    stock_projection = project_hrp_weights(stock_target, sectors)
    sector_projection = project_hrp_weights(sector_target, sectors)
    impossible = project_hrp_weights(uniform, ["A"] * 20)
    with patch("src.hrp_optimization.minimize") as mocked:
        mocked.return_value.success = False
        mocked.return_value.message = "synthetic solver failure"
        failed = project_hrp_weights(stock_target, sectors)
    labelled = pd.DataFrame(cov, index=["000001", "000002"], columns=["000001", "000002"])
    rev = labelled.iloc[::-1, ::-1]
    dates = pd.bdate_range("2024-01-01", periods=254)
    panel = pd.DataFrame(np.random.default_rng(42).normal(0, .01, size=(254, 2)), index=dates, columns=labelled.index)
    signal = dates[-2]
    original = risk_window(panel, signal)
    changed = panel.copy()
    changed.loc[dates[-1]] = 999.
    cfg = dict(initial_capital=1000., commission_rate=0., slippage_rate=0., sell_tax_by_year={"2025": 0.})
    date = pd.Timestamp("2025-02-03")
    quote = pd.DataFrame({"adj_open": [100., 200.], "adj_close": [100., 200.], "tradable": [False, True]},
                         index=labelled.index)
    quote.attrs["session_date"] = date
    engine = common.create_engine(cfg, "Net", [])
    engine.positions["000001"] = 1.
    engine.last_marks["000001"] = 100.
    engine.advance(date, quote)
    target = {"000002": .5}
    engine.rebalance(date, date - pd.Timedelta(days=3), target, quote)
    engine.mark_close(date, quote)
    bad = 0
    for matrix in (np.array([[np.nan]]), np.array([[np.inf]]), np.array([[0.]])):
        try:
            calculate_hrp_weights(matrix)
        except ValueError:
            bad += 1
    # The generic decision path reads sector and ticker but no expected-return field for HRP.
    basket = pd.DataFrame({"ticker": labelled.index.tolist(), "sector": ["x", "y"], "expected_return_20d": [1., 2.]})
    hrp_one = standard_for_basket(basket, cov)
    hrp_two = standard_for_basket(basket.assign(expected_return_20d=[-9., 50.]), cov)
    cases = [
        ("covariance to correlation", np.allclose(corr, [[1., .125], [.125, 1.]])),
        ("correlation one", correlation_to_distance(np.ones((2, 2)))[0, 1] == 0.),
        ("correlation zero", correlation_to_distance(np.eye(2))[0, 1] == np.sqrt(.5)),
        ("correlation minus one", correlation_to_distance([[1., -1.], [-1., 1.]])[0, 1] == 1.),
        ("symmetric distance", np.array_equal(d, d.T)),
        ("zero distance diagonal", not d.diagonal().any()),
        ("condensed length", len(squareform(correlation_to_distance(identity))) == 6),
        ("linkage structure", is_valid_linkage(build_hierarchical_clusters(correlation_to_distance(identity)))),
        ("leaf permutation", sorted(calculate_hrp_weights(identity).order) == list(range(4))),
        ("permutation reversible", np.array_equal(h.correlation[np.ix_(h.order, h.order)][np.ix_(np.argsort(h.order), np.argsort(h.order))], corr)),
        ("inverse variance allocation", np.allclose(inverse_variance_weights(cov), [.8, .2])),
        ("cluster variance", np.isclose(calculate_cluster_variance(cov, [0, 1]), .88)),
        ("two assets", np.allclose(h.weights, [.8, .2])),
        ("equal variance symmetric allocation", np.allclose(calculate_hrp_weights(identity).weights, .25)),
        ("low risk gets more weight", h.weights.iloc[0] > h.weights.iloc[1]),
        ("standard total weight", np.isclose(h.weights.sum(), 1.)),
        ("standard weights nonnegative", h.weights.ge(0.).all()),
        ("feasible target unchanged", np.array_equal(project_hrp_weights(uniform, sectors).weights, uniform)),
        ("stock cap projection", stock_projection.status == "PROJECTED" and stock_projection.weights.max() <= STOCK_CAP + 1e-9),
        ("sector cap projection", sector_projection.status == "PROJECTED" and validate_hrp_weights(sector_projection.weights, sectors)),
        ("infeasibility detected", impossible.status == "INFEASIBLE" and impossible.weights is None),
        ("solver failure has no fabricated target", failed.status == "SOLVER_FAILED" and failed.weights is None),
        ("ticker label mapping", np.allclose(calculate_hrp_weights(labelled).weights, calculate_hrp_weights(rev).weights.reindex(labelled.index))),
        ("repeatable linkage and weights", np.array_equal(h.linkage_matrix, calculate_hrp_weights(cov).linkage_matrix)
         and np.array_equal(h.weights, calculate_hrp_weights(cov).weights)),
        ("future returns excluded", original.equals(risk_window(changed, signal)) and original.index.max() == signal),
        ("expected return independent", np.array_equal(hrp_one.weights, hrp_two.weights)),
        ("covariance scale invariant", np.allclose(h.weights, calculate_hrp_weights(cov * 252).weights)),
        ("invalid matrix rejected", bad == 3),
        ("weights and realized holdings separated", engine.holdings_records[0]["ticker"] not in target),
        ("halted sale stays unfilled", engine.positions["000001"] == 1. and any(r["ticker"] == "000001" for r in engine.unfilled)),
    ]
    return pd.DataFrame([dict(test=f"TEST {i:02}", description=name, status="PASS" if ok else "FAIL")
                         for i, (name, ok) in enumerate(cases, 1)])


def risk_window(returns, signal):
    window = returns.loc[:signal].tail(LOOKBACK)
    if len(window) != LOOKBACK or window.index[-1] != signal:
        raise ValueError("Incomplete dated risk window")
    return window


def standard_for_basket(basket, matrix):
    codes = basket.ticker.tolist()
    return calculate_hrp_weights(pd.DataFrame(matrix, index=codes, columns=codes))


def risk_allocation(basket, risk, signal, hrp, projection, model):
    ticks = basket.ticker.tolist()
    cov = risk["lw_cov_daily"]
    cluster_rows = []
    for leaf_position, index in enumerate(hrp.order):
        cluster_rows.append(dict(signal_date=signal, model=model, row_type="LEAF", ticker=ticks[index],
                                 original_position=int(index), leaf_position=leaf_position))
    for i, (left, right, distance, size) in enumerate(hrp.linkage_matrix):
        cluster_rows.append(dict(signal_date=signal, model=model, row_type="LINK", node=len(ticks) + i,
                                 left_node=int(left), right_node=int(right), distance=distance, size=int(size)))
    splits = [dict(signal_date=signal, model=model, step=i, **row) for i, row in enumerate(hrp.splits, 1)]
    sector = basket.sector.tolist()
    std = hrp.weights.to_numpy()
    counts = pd.Series(std).groupby(sector).sum()
    projected = projection.weights
    record = dict(signal_date=signal, model=model, standard_hrp_max_stock_weight=std.max(),
                  standard_hrp_max_sector_weight=counts.max(),
                  stock_cap_violation_count=int((std > STOCK_CAP + 1e-9).sum()),
                  sector_cap_violation_count=int((counts > SECTOR_CAP + 1e-9).sum()),
                  projection_required=projection.status != "UNCHANGED", projection_success=projected is not None,
                  projection_status=projection.status, message=projection.message,
                  objective=projection.objective, maximum_constraint_violation=projection.maximum_violation,
                  constrained_hrp_max_stock_weight=projected.max() if projected is not None else None,
                  constrained_hrp_max_sector_weight=pd.Series(projected).groupby(sector).sum().max() if projected is not None else None,
                  projection_l1_distance=np.abs(projected - std).sum() if projected is not None else None,
                  projection_l2_distance=np.linalg.norm(projected - std) if projected is not None else None,
                  expected_volatility_difference=(np.sqrt(projected @ cov @ projected) - np.sqrt(std @ cov @ std))
                  if projected is not None else None)
    return cluster_rows, splits, record


def monthly_allocations(schedule, ranks, returns, cfg, calibration):
    reference = pd.read_parquet(old.OOS / "oos_monthly_targets.parquet")
    diagnostics = old.csv(old.OOS / "monthly_risk_diagnostics.csv", parse_dates=["signal_date"]).set_index("signal_date")
    rows, risks, clusters, splits, projections = [], {}, [], [], []
    failures = {}
    for row in schedule.itertuples(index=False):
        signal = row.signal_date
        basket = ranks.loc[ranks.date.eq(signal)].nsmallest(20, "ai_rank")
        frozen = reference.loc[reference.signal_date.eq(signal)].set_index("ticker").loc[basket.ticker]
        weights = {EW: np.full(20, .05), MVO: frozen.target_weight.to_numpy()}
        try:
            window = risk_window(returns[basket.ticker], signal)
            risk = estimate_ledoit_wolf(window, MIN_OBS, HORIZON, ANNUAL)
            risk.update(signal_date=signal, ticker_order=basket.ticker.tolist(), risk_window_start=window.index.min(),
                        risk_window_end=window.index.max())
            risks[signal] = risk
            past = risk["complete_returns"]
            ref = diagnostics.loc[signal]
            mu = apply_rank_calibration(basket.alpha_score, calibration)
            covariance = risk["lw_cov_horizon"]
            c86weights, _ = optimize_portfolio(mu, covariance, basket.sector.tolist(),
                                              risk_aversion=cfg["risk_aversion"], maximum_stock_weight=STOCK_CAP,
                                              maximum_sector_weight=SECTOR_CAP)
            common.check(f"{signal.date()} original MVO calibration, risk and optimizer parity",
                         (past.index.max() <= signal and len(past) == ref.risk_observations
                          and common.close(risk["shrinkage"], ref.shrinkage)
                          and common.close(mu, frozen.expected_return_20d)
                          and common.close(c86weights, weights[MVO], replay_ref.WEIGHT)),
                         float(np.max(np.abs(c86weights - weights[MVO]))))
            hrp = standard_for_basket(basket, risk["lw_cov_daily"])
            weights[STANDARD] = hrp.weights.to_numpy()
            projected = project_hrp_weights(weights[STANDARD], basket.sector.tolist())
            if projected.weights is None:
                failures[(PRIMARY, signal)] = projected.message
            else:
                weights[PRIMARY] = projected.weights
            c, s, p = risk_allocation(basket, risk, signal, hrp, projected, row.model_quarter)
            clusters.extend(c)
            splits.extend(s)
            projections.append(p)
            common.check(f"{signal.date()} matrix, permutation, bisection and standard weights",
                         np.array_equal(risk["ticker_order"], basket.ticker)
                         and common.close(hrp.correlation, risk["lw_correlation"], (1e-12, 0))
                         and np.isfinite(hrp.distance).all() and hrp.distance.min() >= 0 and hrp.distance.max() <= 1
                         and np.array_equal(hrp.distance, hrp.distance.T) and not hrp.distance.diagonal().any()
                         and is_valid_linkage(hrp.linkage_matrix) and sorted(hrp.order) == list(range(20))
                         and len(s) == 19 and validate_hrp_weights(weights[STANDARD]))
            common.check(f"{signal.date()} constrained target caps", projected.weights is not None
                         and validate_hrp_weights(projected.weights, basket.sector.tolist()),
                         projected.status, "BLOCKED")
        except (ValueError, RuntimeError) as error:
            for strategy in (STANDARD, PRIMARY):
                failures[(strategy, signal)] = str(error)
            common.check(f"{signal.date()} risk and allocation", False, error, "BLOCKED")
        for strategy, values in weights.items():
            rows.append(basket[["ticker", "name", "sector", "ai_rank", "model_quarter"]].assign(
                strategy_id=strategy, signal_date=signal, execution_date=row.execution_date, target_weight=values))
    return pd.concat(rows, ignore_index=True), risks, pd.DataFrame(clusters), pd.DataFrame(splits), pd.DataFrame(projections), failures



def replay(days, market, schedule, targets, cfg, actions, blockers, strategy, mode, failures):
    engine = common.create_engine(cfg, mode, actions)
    grouped = {day: basket for day, basket in targets.groupby("execution_date")}
    execution_to_signal = schedule.set_index("execution_date").signal_date.to_dict()
    monthly, seen = [], {}
    stop = None
    for day in days:
        frame = market[day]
        try:
            def check_exposure():
                for event, ticker, reason in blockers.get(day, ()):
                    seen[event] = float(engine.positions.get(ticker, 0.))
                    if seen[event] > 0:
                        raise SettlementUnavailable(f"{event} {ticker} held: {reason}")
            check_exposure()
            engine.advance(day, frame)
            check_exposure()
            if day in execution_to_signal:
                signal = execution_to_signal[day]
                if (strategy, signal) in failures:
                    raise SettlementUnavailable(f"No permissible allocation {signal.date()}: {failures[(strategy, signal)]}")
                basket = grouped[day]
                target = dict(zip(basket.ticker, basket.target_weight, strict=True))
                first = len(engine.trades)
                engine.rebalance(day, signal, target, frame)
                check_exposure()
                log = engine.rebalance_records[-1]
                target_active = {ticker for ticker, weight in target.items() if weight > 1e-10}
                book = set(engine.positions)
                monthly.append(dict(signal_date=signal, execution_date=day, target_cash_weight=0.,
                                    buy_turnover=log["buy_notional"] / log["nav_before"],
                                    sell_turnover=log["sell_notional"] / log["nav_before"],
                                    two_way_turnover=log["two_way_turnover"], one_way_turnover=log["half_turnover"],
                                    maximum_actual_weight_at_open=log["maximum_actual_weight"],
                                    actual_holdings_count=len(book), target_active_count=len(target_active),
                                    target_basket_count=len(target), trade_count=len(engine.trades)-first,
                                    actual_outside_target="|".join(sorted(book - target_active)),
                                    targets_not_held="|".join(sorted(target_active - book))))
            engine.mark_close(day, frame)
        except SettlementUnavailable as error:
            stop = dict(date=day, reason=str(error))
            break
    nav = pd.DataFrame(engine.daily_records)
    end = nav.date.max()

    def until_end(records, key="date", columns=None):
        frame = pd.DataFrame(records, columns=columns)
        return frame.loc[frame[key].le(end)].copy() if not frame.empty else frame

    trades = until_end(engine.trades, columns=None if engine.trades else ["date", "ticker", "side", "total_cost"])
    nav["transaction_cost"] = nav.date.map(trades.groupby("date").total_cost.sum()).fillna(0.)
    data = dict(nav=nav, trades=trades, holdings=until_end(engine.holdings_records),
                ledger=until_end(engine.ledger, columns=None if engine.ledger else ["date", "event_id", "event"]),
                claims=until_end(engine.pending_records), stop=stop, unresolved_units=seen,
                monthly=until_end(monthly, "execution_date"), logs=until_end(engine.rebalance_records, "execution_date"),
                unfilled=until_end(engine.unfilled, columns=None if engine.unfilled else
                                   ["date", "ticker", "side", "requested_notional", "reason"]))
    print(f"{strategy}_{mode} {len(nav)} {len(data['monthly'])} {stop or 'COMPLETE'}", flush=True)
    return data


def execution_checks(name, data, days, schedule, cfg, blockers):
    nav, t, holdings, m, log, ledger, claims = (
        data[key] for key in ("nav", "trades", "holdings", "monthly", "logs", "ledger", "claims"))
    limit = nav.date.max()
    expected = days[days <= limit]
    common.check(f"{name} full OOS", data["stop"] is None, data["stop"], "BLOCKED")
    common.check(f"{name} scheduled dates and no intramonth rebalance", pd.DatetimeIndex(nav.date).equals(expected)
                 and list(m.get("execution_date", [])) == list(schedule.loc[schedule.execution_date.le(limit), "execution_date"])
                 and t.date.isin(m.get("execution_date", [])).all())
    if t.empty:
        return
    common.check(f"{name} NAV, returns and nonnegative cash",
                 common.close(nav.cash + nav.stock_value + nav.pending_entitlement_value, nav.nav, (1e-6, 1e-10))
                 and common.close(nav.nav.pct_change().iloc[1:], nav.daily_return.iloc[1:])
                 and common.close(holdings.groupby("date").market_value.sum().reindex(nav.date, fill_value=0.), nav.stock_value)
                 and nav.cash.ge(-1e-5).all() and holdings.adjusted_units.gt(0).all()
                 and not holdings.duplicated(["date", "ticker"]).any())
    gross = name.endswith("_Gross")
    sells = t.side.eq("SELL")
    tax = 0. if gross else t.date.dt.year.astype(str).map(cfg["sell_tax_by_year"])
    fee = 0. if gross else cfg["commission_rate"]
    slip = 0. if gross else cfg["slippage_rate"]
    cashflow = np.where(sells, t.execution_notional - t.commission - t.tax, -t.execution_notional - t.commission)
    cash_events = (ledger.groupby("date").cash_effect.sum().cumsum().reindex(nav.date).ffill().fillna(0.)
                   if not ledger.empty else pd.Series(0., index=nav.date))
    common.check(f"{name} trade cost, cash journal, turnover",
                 common.close(t.commission, t.execution_notional * fee)
                 and common.close(t.slippage, t.reference_notional * slip)
                 and common.close(t.tax, np.where(sells, t.execution_notional * tax, 0.))
                 and common.close(t.total_cost, t[["commission", "slippage", "tax"]].sum(axis=1))
                 and common.close(cfg["initial_capital"] + t.date.map(cash_events) + np.cumsum(cashflow), t.cash_after_trade, (1e-5, 1e-10))
                 and common.close(m.buy_turnover + m.sell_turnover, m.two_way_turnover)
                 and common.close(log.accounting_error, 0., (1e-5, 0)))
    common.check(f"{name} settlement isolation and unresolved guard",
                 not ledger.duplicated(["event_id", "event"]).any()
                 and (ledger.empty or ledger.transaction_cost.eq(0).all())
                 and (claims.empty or (not claims.tradable.any() and claims.available_cash.eq(0.).all()
                      and common.close(claims.groupby("date").pending_value.sum().reindex(nav.date, fill_value=0.),
                                       nav.pending_entitlement_value)))
                 and all(event in data["unresolved_units"] for day, items in blockers.items() if day <= limit
                         for event, _, _ in items)
                 and (data["stop"] is not None or not any(data["unresolved_units"].values())),
                 data["unresolved_units"])


def concentration(weights, sectors):
    group = pd.Series(weights).groupby(np.asarray(sectors)).sum()
    hhi = float(np.square(weights).sum())
    return dict(maximum_stock_weight=float(max(weights)), maximum_sector_weight=float(group.max()),
                effective_stock_count=1./hhi, active_stock_count=int(np.count_nonzero(weights > 1e-10)),
                weight_hhi=hhi, sector_hhi=float(np.square(group).sum()))


def target_risk(weights, covariance):
    w = np.asarray(weights)
    vol = float(np.sqrt(w @ covariance @ w))
    marginal = covariance @ w / vol
    contribution = w * marginal
    return vol, marginal, contribution, contribution / vol


def risk_reports(weights, risks, navs, bundle, schedule, ranks):
    daily, contributions = [], []
    next_execution = dict(zip(schedule.execution_date, list(schedule.execution_date.iloc[1:]) + [pd.Timestamp.max], strict=True))
    sector_history = ranks.sort_values("date")
    for (strategy, signal), g in weights.groupby(["strategy_id", "signal_date"], sort=False):
        if signal not in risks:
            continue
        risk = risks[signal]
        basket = g.set_index("ticker").loc[risk["ticker_order"]]
        cov = risk["lw_cov_daily"]
        w = basket.target_weight.to_numpy()
        vol, marginal, contribution, ratio = target_risk(w, cov)
        common.check(f"{strategy} {signal.date()} signed risk contribution reconciliation",
                     common.close(contribution.sum(), vol, (1e-12, 0)) and common.close(ratio.sum(), 1., (1e-12, 0)))
        contributions.append(basket.reset_index()[["ticker", "sector", "target_weight"]].assign(
            strategy_id=strategy, signal_date=signal, marginal_risk_contribution=marginal,
            component_risk_contribution=contribution, risk_contribution_ratio=ratio))
        start = basket.execution_date.iloc[0]
        end = next_execution[start]
        known_sectors = sector_history.loc[sector_history.date.le(signal)].drop_duplicates("ticker", keep="last").set_index("ticker").sector
        for mode in ("Gross", "Net"):
            name = f"{strategy}_{mode}"
            data = bundle[name]
            n = data["nav"].set_index("date").nav
            realized = n.pct_change().loc[lambda r: (r.index >= start) & (r.index < end)]
            holdings = data["holdings"]
            period = holdings.loc[holdings.date.ge(start) & holdings.date.lt(end)].copy() if not holdings.empty else holdings
            stock_max = period.weight.max() if not period.empty else np.nan
            sector_max = np.nan
            unknown = 0
            if not period.empty:
                period["sector"] = period.ticker.map(known_sectors)
                unknown = int(period.sector.isna().sum())
                sector_max = period.groupby(["date", "sector"]).weight.sum().max()
            months = data["monthly"]
            matched = months.loc[months.execution_date.eq(start)] if not months.empty else months
            actual = {col: matched[col].iloc[0] if not matched.empty else None for col in
                      ("actual_outside_target", "targets_not_held", "actual_holdings_count", "maximum_actual_weight_at_open")}
            daily.append(dict(strategy_id=name, signal_date=signal, execution_date=start,
                              expected_portfolio_volatility=vol*np.sqrt(ANNUAL),
                              expected_daily_volatility=vol,
                              realized_portfolio_volatility=realized.std(ddof=1)*np.sqrt(ANNUAL),
                              realized_observations=len(realized), maximum_actual_stock_weight_at_close=stock_max,
                              maximum_actual_sector_weight_at_close_known=sector_max, unmapped_actual_sector_rows=unknown,
                              **actual, **concentration(w, basket.sector)))
    return pd.DataFrame(daily), pd.concat(contributions, ignore_index=True)


def latest(cfg, calibration):
    before = pd.Timestamp("2026-11-30")
    panel = pd.read_parquet(common.LIVE / "08_four_way_inference_panel.parquet")
    panel["signal_date"] = pd.to_datetime(panel.signal_date)
    calendar = pd.read_parquet(old.PROC / "trading_calendar.parquet", columns=["date"]).date
    price_cols = ["date", "ticker", "open", "close", "adj_close", "volume", "trading_value"]
    path = ROOT / "data/raw/stock_price/stock_price.parquet"
    prices = pd.read_parquet(path, columns=price_cols,
                             filters=[("date", ">=", calendar.loc[calendar.le(before)].iloc[-253]),
                                      ("date", "<=", before)])
    reports, arrays, details = [], {}, {}
    schemas = set()
    for file in (ROOT / "data/incoming/20261214").rglob("ohlcv_*_202612*.csv"):
        headers = tuple(pd.read_csv(file, encoding="utf-8-sig", nrows=0).columns)
        schemas.add(headers)
    has_adjusted_series = any({"adj_close", "adjusted_close", "수정종가"}.intersection(header) for header in schemas)
    for (model, date), group in panel.groupby(["model_id", "signal_date"]):
        basket = group.nsmallest(20, "rank").copy()
        if date > before:
            reason = (f"Saved validated adjusted-close history ends {prices.date.max():%Y-%m-%d}; "
                      f"December OHLCV files advertise an adjusted-close column: {has_adjusted_series}. "
                      "No verified, consistently adjusted series through December 14 for this Top20.")
            reports.append(basket[["ticker", "name", "sector", "rank"]].assign(
                signal_date=date, model=model, status="NOT_AVAILABLE", reason=reason,
                hypothetical_only=True, executed=False))
            continue
        returns, _, _ = build_return_panel(prices, calendar, basket.ticker, date, lookback=LOOKBACK)
        risk = estimate_ledoit_wolf(returns[basket.ticker], MIN_OBS, HORIZON, ANNUAL)
        hrp = standard_for_basket(basket, risk["lw_cov_daily"])
        projection = project_hrp_weights(hrp.weights, basket.sector.tolist())
        # Use Cell 74's full-universe [0,1] average-rank percentile for this explanatory case.
        percentile = ((group.predicted_return_20d_raw.rank(method="average") - 1) / (len(group) - 1)).loc[basket.index]
        mu = apply_rank_calibration(percentile, calibration)
        mvo, _ = optimize_portfolio(mu, risk["lw_cov_horizon"], basket.sector.tolist(),
                                    risk_aversion=cfg["risk_aversion"], maximum_stock_weight=STOCK_CAP,
                                    maximum_sector_weight=SECTOR_CAP)
        if model == "T01":
            saved = pd.read_parquet(ROOT / "results/risk_estimation/ledoit_wolf_covariance_daily.parquet")
            # Cell 71 covariance is saved with identical row and column ticker labels.
            saved = saved.loc[basket.ticker, basket.ticker]
            common.check("Latest T01 covariance agrees with frozen Cell 71", common.close(risk["lw_cov_daily"], saved, (1e-10, 1e-6)))
        weights_by_strategy = {EW: np.full(20, .05), MVO: mvo, STANDARD: hrp.weights.to_numpy(),
                               PRIMARY: projection.weights}
        for strategy, weights in weights_by_strategy.items():
            if weights is None:
                reports.append(basket[["ticker", "name", "sector", "rank"]].assign(
                    signal_date=date, model=model, strategy_id=strategy, status="BLOCKED",
                    reason=projection.message, hypothetical_only=True, executed=False))
                continue
            volatility, marginal, contribution, ratio = target_risk(weights, risk["lw_cov_daily"])
            reports.append(basket[["ticker", "name", "sector", "rank"]].assign(
                signal_date=date, model=model, strategy_id=strategy, status="PASS", target_weight=weights,
                original_model_prediction=basket.predicted_return_20d_raw, percentile_0_1=percentile,
                calibrated_return_20d=mu if strategy == MVO else np.nan,
                risk_contribution_ratio=ratio, component_risk_contribution=contribution,
                marginal_risk_contribution=marginal, expected_annual_volatility=volatility*np.sqrt(ANNUAL),
                observations=risk["n_observations"], window_start=returns.index.min(), window_end=returns.index.max(),
                hypothetical_only=True, executed=False, retrospective=(model == "2026Q4"),
                **concentration(weights, basket.sector)))
        key = model.replace("2026Q4", "Q4")
        arrays.update({f"{key}_{k}": v for k, v in dict(
            ticker_order=np.asarray(basket.ticker, dtype=str), observation_count=risk["n_observations"],
            covariance_daily=risk["lw_cov_daily"], covariance_20d=risk["lw_cov_horizon"],
            covariance_annual=risk["lw_cov_annual"], correlation=hrp.correlation,
            reordered_correlation=hrp.correlation[np.ix_(hrp.order, hrp.order)], distance=hrp.distance,
            linkage=hrp.linkage_matrix, leaf_order=hrp.order,
            shrinkage=risk["shrinkage"], condition_number=np.linalg.cond(risk["lw_cov_daily"]),
            minimum_eigenvalue=np.linalg.eigvalsh(risk["lw_cov_daily"]).min(),
            signal_date=np.asarray(str(date.date()))).items()})
        arrays.update({f"{key}_{strategy}_weights": w for strategy, w in weights_by_strategy.items() if w is not None})
        details[model] = dict(observations=int(risk["n_observations"]), projection=projection.status,
                              standard_max=float(hrp.weights.max()),
                              constrained_max=float(projection.weights.max()) if projection.weights is not None else None,
                              effective_stocks=float(1/np.square(projection.weights).sum()) if projection.weights is not None else None)
        common.check(f"{model} November risk date, observation count and hypothetical weights",
                     risk["n_observations"] >= MIN_OBS and returns.index.max() == date and projection.weights is not None,
                     projection.status, "BLOCKED")
    common.check("December 14 adjusted risk history available", False, "Both cases recorded as NOT_AVAILABLE", "BLOCKED")
    return pd.concat(reports, ignore_index=True), arrays, details



def compare_baselines(bundle, frozen, cfg):
    ew = common.baseline_comparison(bundle, frozen, cfg).assign(baseline=EW)
    refs = replay_ref.saved_bundle()
    reports, checks = [], {}
    for live_name, saved_name in [(MVO + "_Net", "AI_MVO_Net"), (MVO + "_Gross", "AI_MVO_Gross"),
                                  (EW + "_Net", "AI_Equal_Weight_Net")]:
        actual = bundle[live_name]
        ref = refs[saved_name]
        local_nav = actual["nav"].copy()
        if live_name == MVO + "_Net":
            for prefix, other in (("gross", MVO + "_Gross"), ("equal_weight", EW + "_Net")):
                fields = ["nav", "daily_return", "cumulative_return"]
                reference_columns = bundle[other]["nav"].set_index("date")[fields].add_prefix(prefix + "_")
                local_nav = local_nav.join(reference_columns, on="date")
            local_nav["running_peak"] = local_nav.nav.cummax()
            local_nav["drawdown"] = local_nav.nav / local_nav.running_peak - 1.
            local_nav["cumulative_transaction_cost"] = local_nav.transaction_cost.cumsum()
            common.check("Frozen MVO calendar labels",
                         ref["nav"].year.eq(ref["nav"].date.dt.year).all()
                         and ref["nav"].month.eq(ref["nav"].date.dt.strftime("%Y-%m")).all())
        money_fields = {"cash", "stock_value", "running_peak", "transaction_cost", "cumulative_transaction_cost"}
        replay_ref.table_compare(
            reports, checks, saved_name + ":NAV", local_nav, ref["nav"], ["date"],
            {col: common.MONEY if col in money_fields or col.endswith("nav") else
             (0, 0) if col in ("active_positions", "stale_mark_count") else common.METRIC
             for col in ref["nav"].columns if col not in ("date", "year", "month")})
        if "trades" in ref and live_name.startswith(MVO):
            for field, key_fields, tolerances in [
                ("trades", ["date", "ticker", "side"],
                 {col: {"adjusted_units": common.UNITS, "execution_price": common.PRICE, "reference_price": common.PRICE}.get(col, common.MONEY)
                  for col in ref["trades"].columns if col not in ("date", "ticker", "side")}),
                ("holdings", ["date", "ticker"], {"adjusted_units": common.UNITS, "market_value": common.MONEY, "weight": replay_ref.WEIGHT}),
                ("unfilled", ["date", "ticker", "side", "reason"], {"requested_notional": common.MONEY}),
                ("rebalance", ["signal_date", "execution_date"],
                 {col: common.MONEY if col in ("nav_before", "nav_after", "buy_notional", "sell_notional", "cash_after", "total_cost")
                  else common.METRIC for col in ref["rebalance"].columns if col not in ("signal_date", "execution_date")}),
            ]:
                source = actual["logs"] if field == "rebalance" else actual[field]
                replay_ref.table_compare(reports, checks, saved_name + ":" + field, source, ref[field], key_fields, tolerances)
        metric = common.metric75(actual["nav"].set_index("date").nav, cfg["annual_trading_days"])
        reference = frozen.set_index("strategy").loc[saved_name]
        for k in ("final_nav", "total_return", "cagr", "annualized_volatility", "maximum_drawdown", "sharpe_ratio", "sortino_ratio", "calmar_ratio"):
            result = replay_ref.error_row(pd.Series([metric[k]]), pd.Series([reference[k]]),
                                          common.MONEY if k == "final_nav" else common.METRIC)
            reports.append(dict(comparison=saved_name + ":performance", field=k, **result))
    result = pd.DataFrame(reports)
    result["baseline"] = np.where(result.comparison.str.startswith("AI_MVO"), MVO, EW)
    for row in result.itertuples(index=False):
        common.check(f"{row.comparison} {row.field}", row.status == "PASS")
    return pd.concat([ew, result.assign(passed=result.status.eq("PASS"))], ignore_index=True)


def risk_table(risks):
    return pd.DataFrame([dict(
        signal_date=signal, ticker_order=r["ticker_order"], observation_count=r["n_observations"],
        covariance_daily=r["lw_cov_daily"].tolist(), covariance_20d=r["lw_cov_horizon"].tolist(),
        covariance_annual=r["lw_cov_annual"].tolist(), correlation_matrix=r["lw_correlation"].tolist(),
        shrinkage=r["shrinkage"], condition_number=np.linalg.cond(r["lw_cov_daily"]),
        minimum_eigenvalue=np.linalg.eigvalsh(r["lw_cov_daily"]).min(),
        risk_window_start=r["risk_window_start"], risk_window_end=r["risk_window_end"],
        complete_observation_dates=r["complete_returns"].index.to_list()
    ) for signal, r in risks.items()])


def diagrams(stats, navs, monthly, diversification, projection, latest_report, arrays):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    folder = OUT / "figures"
    folder.mkdir()
    labels = {EW+"_Net": "Top20 EW", MVO+"_Net": "Top20 MVO", STANDARD+"_Net": "Standard HRP",
              PRIMARY+"_Net": "Constrained HRP", "AI_HYSTERESIS_20_30_EW_Net": "Hysteresis 20/30",
              "AI_LOYALTY_003_EW_Net": "Loyalty 0.03", "Mixed_TR_50_50": "Mixed TR (index)"}
    period = "2025-01-02 to 2026-11-30 | Net of modeled costs; Mixed TR is an index"
    latest_caption = "2026-11-30 | 2026Q4 retrospective | Ledoit-Wolf, single linkage | Targets before costs"

    def chart(file, title, ylabel, draw, pct=False, legend=False, caption=period, width=10):
        fig, ax = plt.subplots(figsize=(width, 5.4))
        draw(fig, ax)
        fig.suptitle(title, x=.08, ha="left", fontsize=15, fontweight="bold")
        ax.set_title(caption, loc="left", fontsize=9)
        ax.set_ylabel(ylabel)
        if pct:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if legend:
            ax.legend(fontsize=8, ncols=2)
        fig.tight_layout()
        with (folder / file).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def path_plot(ax, transform):
        for name, label in labels.items():
            if name in navs:
                a = navs[name]
                ax.plot(a.index, transform(a), label=label)
    chart("01_cumulative_nav_comparison.png", "Cumulative NAV", "KRW millions",
          lambda f, ax: path_plot(ax, lambda s: s / 1e6), legend=True)
    chart("02_drawdown_comparison.png", "Drawdown", "Drawdown",
          lambda f, ax: path_plot(ax, lambda s: s / s.cummax() - 1.), pct=True, legend=True)

    def risk_return(_, ax):
        for row in stats.loc[stats.strategy_id.isin(labels)].itertuples():
            ax.scatter(row.annualized_volatility, row.cagr, label=labels[row.strategy_id])
        ax.set_xlabel("Annualized volatility")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    chart("03_risk_return_comparison.png", "Risk and return", "CAGR", risk_return, pct=True, legend=True)

    def lines(ax, frame, value, date):
        for name, g in frame.loc[frame.strategy_id.isin(labels)].groupby("strategy_id"):
            ax.plot(pd.to_datetime(g[date]), g[value], label=labels[name])
    chart("04_monthly_turnover_comparison.png", "Monthly turnover", "Two-way turnover",
          lambda f, ax: lines(ax, monthly, "two_way_turnover", "execution_date"), pct=True, legend=True)
    local = stats.loc[stats.strategy_id.isin([s + "_Net" for s in STRATEGIES])]
    chart("05_transaction_cost_comparison.png", "Transaction costs", "Total KRW millions",
          lambda f, ax: ax.bar(local.strategy_id.map(labels), local.total_transaction_costs / 1e6))
    chart("06_effective_stock_count.png", "Effective stock count", "Inverse weight HHI",
          lambda f, ax: lines(ax, diversification, "effective_stock_count", "signal_date"),
          legend=True, caption="2025-01-02 to 2026-11-30 | Target weights before costs")
    focus = diversification.loc[diversification.strategy_id.isin([STANDARD + "_Net", PRIMARY + "_Net"])]

    def concentration_plot(_, ax):
        for name, group in focus.groupby("strategy_id"):
            ax.plot(group.signal_date, group.maximum_stock_weight, label=f"{labels[name]} stock")
            ax.plot(group.signal_date, group.maximum_sector_weight, linestyle="--", label=f"{labels[name]} sector")
        ax.axhline(STOCK_CAP, color="grey", linestyle=":")
        ax.axhline(SECTOR_CAP, color="grey", linestyle=":")
    chart("07_stock_sector_concentration.png", "Stock and sector concentration", "Maximum target weight",
          concentration_plot, pct=True, legend=True, caption="2025-01-02 to 2026-11-30 | Target weights before costs")

    ticks = arrays["Q4_ticker_order"]
    chart("08_latest_hrp_dendrogram.png", "Q4 stock clusters", "Correlation distance",
          lambda f, ax: dendrogram(arrays["Q4_linkage"], labels=ticks, ax=ax, leaf_rotation=90), caption=latest_caption)

    def heatmap(fig, ax, matrix, codes):
        h = ax.imshow(matrix, vmin=-1., vmax=1., cmap="RdBu_r")
        ax.set_xticks(range(len(codes)), codes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(codes)), codes, fontsize=7)
        fig.colorbar(h, ax=ax, label="Correlation")
    chart("09_latest_original_correlation.png", "Original rank order", "Ticker",
          lambda f, ax: heatmap(f, ax, arrays["Q4_correlation"], ticks), caption=latest_caption)
    chart("10_latest_reordered_correlation.png", "Hierarchical leaf order", "Ticker",
          lambda f, ax: heatmap(f, ax, arrays["Q4_reordered_correlation"], ticks[arrays["Q4_leaf_order"]]), caption=latest_caption)
    q4 = latest_report.loc[latest_report.model.eq("2026Q4") & latest_report.status.eq("PASS")]
    def by_ticker(ax, key):
        values = q4.pivot(index="ticker", columns="strategy_id", values=key).reindex(ticks)
        values.rename(columns={s: labels[s + "_Net"] for s in STRATEGIES}).plot.bar(ax=ax, width=.85)
    chart("11_latest_portfolio_weights.png", "Q4 target weights", "Target weight",
          lambda f, ax: by_ticker(ax, "target_weight"), pct=True, legend=True, caption=latest_caption, width=12)
    chart("12_latest_risk_contributions.png", "Q4 signed risk contributions", "Risk contribution ratio",
          lambda f, ax: by_ticker(ax, "risk_contribution_ratio"), pct=True, legend=True, caption=latest_caption, width=12)
    chart("13_hrp_constraint_projection.png", "Distance from standard HRP", "Euclidean weight distance",
          lambda f, ax: ax.plot(projection.signal_date, projection.projection_l2_distance, marker="."),
          caption="2025-01-02 to 2026-11-30 | Target weight projection before costs")



def run():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=1)
    version = parser.parse_args().version
    if version < 1:
        parser.error("version must be positive")
    suffix = "" if version == 1 else f"_v{version}"
    OUT = ROOT / f"results/hrp/cell88{suffix}"
    checkpoint = ROOT / f"checkpoints/cell88_checkpoint{suffix}.json"
    if OUT.exists() or checkpoint.exists():
        raise FileExistsError("Choose a new --version")
    common.sys.stdout.reconfigure(encoding="utf-8")
    before = snapshot()
    common.verify_previous(before)
    for folder, name in [(common.OUT, "cell86_checkpoint_v2"), (CELL87, "cell87_checkpoint")]:
        prev = old.read(ROOT / f"checkpoints/{name}.json")
        common.require(f"{name} committed output and code hashes",
                       all(before.get(old.rel(folder / p)) == h for p, h in prev["files"].items())
                       and all(before.get(p) == h for p, h in prev["source_sha256"].items()))
    print(f"Protected SHA-256 baseline: {len(before)} files", flush=True)
    tests = unit_tests()
    common.require("All 30 unit tests", tests.status.eq("PASS").all(), tests.to_string(index=False))
    cfg = old.read(old.OOS / "frozen_oos_config.json")
    risk_cfg = old.read(ROOT / "results/risk_estimation/risk_estimation_config.json")
    cal = old.read(ROOT / "results/portfolio_optimization/expected_return_calibration.json")
    common.require("Frozen Cell 71 and 74 risk and cap parameters",
                   (cfg["risk_lookback"], cfg["minimum_risk_observations"], cfg["prediction_horizon"],
                    cfg["annual_trading_days"], cfg["maximum_stock_weight"], cfg["maximum_sector_weight"])
                   == (LOOKBACK, MIN_OBS, HORIZON, ANNUAL, STOCK_CAP, SECTOR_CAP)
                   and risk_cfg["lookback_trading_days"] == LOOKBACK and risk_cfg["estimator"] == "LedoitWolf")
    days, market, guards, sources = old.load_market(cfg)
    independent_days, _, returns, _ = replay_ref.market_data(cfg, {})
    common.require("Cell 74 return and Cell 85-D execution date grids match", days.equals(independent_days))
    for date, frame in market.items():
        frame.attrs["session_date"] = date
    schedule, ranks, _ = common.inputs(cfg, days)
    actions, blockers = common.settlements(days, guards)
    weights, risks, clusters, splits, projection, failures = monthly_allocations(schedule, ranks, returns, cfg, cal)
    for strategy in STRATEGIES:
        selected = weights.loc[weights.strategy_id.eq(strategy)]
        reference = ranks.loc[ranks.ai_rank.le(20), ["date", "ticker"]]
        same = (len(selected) == len(reference) == 440
                and set(zip(selected.signal_date, selected.ticker)) == set(zip(reference.date, reference.ticker)))
        common.check(f"{strategy} common raw Top20 and long-only funded weights", same
                     and selected.target_weight.ge(-1e-9).all()
                     and common.close(selected.groupby("signal_date").target_weight.sum(), 1., (1e-9, 0)),
                     None, "BLOCKED" if any(s == strategy for s, _ in failures) else "FAIL")
    latest_report, arrays, latest_summary = latest(cfg, cal)

    bundle = {}
    for strategy in STRATEGIES:
        actual = weights.loc[weights.strategy_id.eq(strategy)]
        for mode in ("Gross", "Net"):
            name = f"{strategy}_{mode}"
            path = replay(days, market, schedule, actual, cfg, actions, blockers, strategy, mode, failures)
            bundle[name] = path
            execution_checks(name, path, days, schedule, cfg, blockers)
    frozen = pd.read_parquet(old.FINAL / "performance_full_oos.parquet")
    reproduction = compare_baselines(bundle, frozen, cfg)
    ew_ok = bool(reproduction.loc[reproduction.baseline.eq(EW), "passed"].all())
    mvo_ok = bool(reproduction.loc[reproduction.baseline.eq(MVO), "passed"].all())
    risk, contributions = risk_reports(weights, risks, None, bundle, schedule, ranks)
    bench = old.csv(common.BENCH / "11_benchmark_performance_summary.csv")
    stats, navs, turnover, costs, periods = common.performance(bundle, days, cfg, bench)
    for folder, name, summary_file, nav_file, month_file, year_file, log_file in [
        (common.OUT, "AI_HYSTERESIS_20_30_EW_Net", "10_performance_summary.csv", "06_daily_nav.parquet",
         "14_monthly_performance.csv", "15_yearly_performance.csv", "05_monthly_retention_summary.csv"),
        (CELL87, "AI_LOYALTY_003_EW_Net", "10_performance_summary.csv", "06_daily_nav.parquet",
         "14_monthly_performance.csv", "15_yearly_performance.csv", "05_monthly_retention_summary.csv"),
    ]:
        saved_stats = old.csv(folder / summary_file).query("strategy_id == @name")
        stats = pd.concat([stats, saved_stats], ignore_index=True)
        navs[name] = pd.read_parquet(folder / nav_file, filters=[("strategy_id", "=", name)]).set_index("date").nav
        common.check(f"{name} saved full OOS comparison", navs[name].index.equals(days)
                     and common.close(common.metric75(navs[name], ANNUAL)["total_return"], saved_stats.total_return.iloc[0]))
        for freq, fname in [("M", month_file), ("Y", year_file)]:
            periods[freq].extend(old.csv(folder / fname).query("strategy_id == @name").to_dict("records"))
        turnover = pd.concat([turnover, old.csv(folder / "11_turnover_comparison.csv").query("strategy_id == @name")], ignore_index=True)
        costs = pd.concat([costs, old.csv(folder / "12_transaction_cost_comparison.csv").query("strategy_id == @name")], ignore_index=True)

    risk_metrics = ["effective_stock_count", "maximum_stock_weight", "maximum_sector_weight", "expected_portfolio_volatility"]
    aggregated = risk.groupby("strategy_id")[risk_metrics].mean().add_prefix("mean_")
    stats = stats.merge(aggregated, left_on="strategy_id", right_index=True, how="left")
    indexed = stats.set_index("strategy_id")
    comparisons = {}
    metrics = ["total_return", "annualized_volatility", "sharpe_ratio", "maximum_drawdown",
               "mean_two_way_turnover", "total_transaction_costs", *("mean_" + k for k in risk_metrics[:3])]
    for name in (STANDARD, PRIMARY):
        current = name + "_Net"
        if current not in indexed.index:
            continue
        for ref in (EW, MVO, STANDARD):
            if ref == name or ref + "_Net" not in indexed.index:
                continue
            comparisons[f"{name}_vs_{ref}"] = {
                key: float(indexed.at[current, key] - indexed.at[ref + "_Net", key]) for key in metrics}
            for key in metrics:
                stats.loc[stats.strategy_id.eq(current), f"{key}_difference_vs_{ref}"] = comparisons[f"{name}_vs_{ref}"][key]
    common.CHECKS.extend(old.CHECKS)
    common.check("Corporate action research approximation", False,
                 "Actual settlement timing, fractional cash and tax unverified", "WARNING")

    OUT.mkdir(parents=True, exist_ok=False)

    def csv(frame, filename):
        frame.to_csv(OUT / filename, index=False, encoding="utf-8-sig", mode="x")

    def parquet(frame, filename):
        with (OUT / filename).open("xb") as stream:
            frame.to_parquet(stream, index=False)

    old.dump(OUT / "01_hrp_policy.json", dict(
        primary=PRIMARY, reference=STANDARD, count=20, lookback=LOOKBACK, min_complete=MIN_OBS,
        covariance="LedoitWolf (float64, complete case, no fill)", oos_close_filter="Cell 74 positive adjusted close and volume",
        latest_close_filter="Cell 71 valid positive open, close, adjusted close, volume and trading value",
        correlation_distance="sqrt((1-rho)/2)", linkage="single", stock_cap=STOCK_CAP, sector_cap=SECTOR_CAP,
        projection="squared Euclidean distance to standard HRP with long-only, full investment and caps",
        risk_failure="stop exposed strategy through prior valid close, no substitution or fabricated weights",
        mvo="replay saved Cell 74 targets; verify fixed original calibration, covariance and optimizer",
        latest_mvo="Cell 74 full-universe average rank percentile [0,1]; separate from historic Cell 70 [-1,1]",
        forecast_horizon=HORIZON, annual_sessions=ANNUAL, realized_vol="execution day through day before next execution; daily NAV pct-change std(ddof=1)*sqrt(252)",
        transaction_costs={key: cfg[key] for key in ("commission_rate", "slippage_rate", "sell_tax_by_year")},
        market_sources=sources, tolerance={"KRW": common.MONEY, "metrics": common.METRIC, "weight": replay_ref.WEIGHT},
        cell85e="SKIPPED_BY_USER", cell89="SKIPPED_BY_USER"))
    csv(tests, "02_unit_test_results.csv")
    parquet(weights, "03_monthly_portfolio_weights.parquet")
    parquet(risk_table(risks), "04_monthly_risk_estimation.parquet")
    parquet(clusters, "05_hierarchical_cluster_audit.parquet")
    parquet(splits, "06_recursive_bisection_audit.parquet")
    csv(projection, "07_constraint_projection_audit.csv")
    nav = common.tagged(bundle, "nav")
    parquet(nav, "08_daily_nav.parquet")
    parquet(nav[["date", "strategy_id", "daily_return", "cumulative_return"]], "09_daily_returns.parquet")
    parquet(common.tagged(bundle, "trades"), "10_trade_ledger.parquet")
    parquet(common.tagged(bundle, "holdings"), "11_daily_holdings.parquet")
    csv(stats, "12_performance_summary.csv")
    csv(turnover, "13_turnover_comparison.csv")
    csv(costs, "14_transaction_cost_comparison.csv")
    csv(risk, "15_risk_diversification_summary.csv")
    parquet(contributions, "16_risk_contribution.parquet")
    csv(pd.DataFrame(periods["M"]), "17_monthly_performance.csv")
    csv(pd.DataFrame(periods["Y"]), "18_yearly_performance.csv")
    csv(latest_report, "19_latest_portfolio_comparison.csv")
    with (OUT / "20_latest_hrp_risk_arrays.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    csv(reproduction, "21_baseline_reproduction.csv")
    csv(common.action_audit(bundle, actions, blockers), "22_corporate_action_audit.csv")
    diagrams(stats, navs, common.tagged(bundle, "monthly"), risk, projection, latest_report, arrays)

    after = snapshot()
    files = sorted(set(before) | set(after))
    integrity = pd.DataFrame(dict(relative_path=p, before=before.get(p), after=after.get(p),
                                  unchanged=before.get(p) == after.get(p)) for p in files)
    csv(integrity, "23_original_file_integrity.csv")
    common.check("Before and after protected hashes", before == after, len(files))
    counts = Counter(r["status"] for r in common.CHECKS)
    mandatory_blocked = any(r["stop"] for r in bundle.values()) or any(r["status"] == "BLOCKED" for r in common.CHECKS
                                                                       if not r["check"].startswith("December 14"))
    status = "FAIL" if counts["FAIL"] else "BLOCKED" if mandatory_blocked else "PASS_WITH_LIMITATIONS"
    csv(pd.DataFrame(common.CHECKS), "24_validation_results.csv")
    import pyarrow.parquet as pq
    catalog = {p.name: list(pd.read_csv(p, nrows=0).columns) if p.suffix == ".csv" else pq.read_schema(p).names
               for p in sorted(OUT.iterdir()) if p.suffix in (".csv", ".parquet")}
    old.dump(OUT / "25_dashboard_data_catalog.json", dict(columns=catalog, npz_keys=sorted(arrays),
             units={"weights_returns": "decimal", "covariance": "decimal-return squared", "NAV": "KRW"}))
    with (OUT / "26_presentation_notes.md").open("x", encoding="utf8") as stream:
        stream.write(
            "# 동일 Top20의 HRP 비중 비교\n\n"
            "EW, MVO, 표준 HRP 및 제약 적용 HRP는 월별 동일한 Top20을 사용합니다. MVO의 비중 0인 종목과 "
            "미체결에 따른 실제 보유 차이는 별도로 기록했습니다. 제약 적용 HRP는 종목 10%, 섹터 30% 상한을 "
            "표준 HRP에 대한 유클리드 투영으로 적용합니다. 위험 기여도는 부호를 보존합니다.\n\n"
            "최신 Q4 11월 30일 결과는 소급 추론 기반 가상 비교입니다. 12월 14일에는 검증된 수정주가 "
            "입력이 부족해 가중치를 산출하지 않았습니다. 실제 체결은 0건입니다. "
            "Mixed TR은 근사 총수익지수로 거래비용 기준이 다릅니다. 기업행위 정산은 연구용 근사입니다.\n")
    summary = dict(cell=88, status=status, unit_tests=tests.status.value_counts().to_dict(), checks=dict(counts),
                   total_checks=len(common.CHECKS), ew_reproduction="PASS" if ew_ok else "FAIL",
                   mvo_reproduction="PASS" if mvo_ok else "FAIL", protected_files=len(files),
                   original_files_modified=int((~integrity.unchanged).sum()),
                   ranking_rows=len(ranks), model_quarters=int(ranks.model_quarter.nunique()),
                   completion={n: dict(sessions=len(d["nav"]), rebalances=len(d["monthly"]), stop=d["stop"]) for n,d in bundle.items()},
                   projection=dict(required_months=int(projection.projection_required.sum()),
                                   successful_required_months=int((projection.projection_required & projection.projection_success).sum()),
                                   maximum_stock_weight=float(projection.constrained_hrp_max_stock_weight.max()),
                                   maximum_sector_weight=float(projection.constrained_hrp_max_sector_weight.max()),
                                   mean_l2_distance=float(projection.projection_l2_distance.mean())),
                   comparisons=comparisons, latest_november=latest_summary, latest_december="NOT_AVAILABLE",
                   output=old.rel(OUT), checkpoint=old.rel(checkpoint), cell89="SKIPPED_BY_USER")
    old.dump(OUT / "27_cell88_summary.json", summary)
    old.dump(checkpoint, dict(**summary, files={p.relative_to(OUT).as_posix(): old.sha(p) for p in OUT.rglob("*") if p.is_file()},
              source_sha256={old.rel(p): old.sha(p) for p in (Path(__file__), ROOT / "src/hrp_optimization.py")}))
    print("\nREGIME AI — CELL 88 HRP SUMMARY")
    print(f"Policy: {PRIMARY}, {LOOKBACK} days, minimum {MIN_OBS}, Ledoit-Wolf, single linkage, caps {STOCK_CAP}/{SECTOR_CAP}")
    print(stats.loc[~stats.strategy_id.str.endswith("_Gross"),
                   ["strategy_id", "total_return", "cagr", "annualized_volatility", "sharpe_ratio", "maximum_drawdown",
                    "mean_two_way_turnover", "total_transaction_costs"]].to_string(index=False))
    print(aggregated.to_string())
    for key in ("unit_tests", "completion", "projection", "comparisons", "latest_november", "latest_december",
                "checks", "total_checks", "ew_reproduction", "mvo_reproduction", "protected_files",
                "original_files_modified", "output", "checkpoint", "status", "cell89"):
        print(key, summary[key])
    print("NEXT STEP: CELL 90 — INTEGRATED STRATEGY BACKTEST")


if __name__ == "__main__":
    run()
