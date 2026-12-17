"""Cell 80-E: recalculate frozen performance and independently replay Cell 74."""

import json
import platform
import sys
import unicodedata
import zipfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from verify_risk_local import ROOT, LOCAL, check, integrity, read_json, sha256
from src.backtest_engine import RebalanceEngine, calculate_performance
from src.portfolio_optimization import apply_rank_calibration, optimize_portfolio, validate_weights

OOS = ROOT / "results/oos_backtest"
FINAL = ROOT / "results/final_performance"
OUT = LOCAL / "cell80e"
STRATEGIES = {"AI_MVO_Net": "oos_daily_nav", "AI_MVO_Gross": "oos_gross_nav",
              "AI_Equal_Weight_Net": "oos_equal_weight_nav"}
METRIC = (1e-8, 1e-6)
MONEY = (1.0, 1e-8)
WEIGHT = (1e-6, 1e-5)
ALPHA = (1e-10, 1e-6)
# Stored trade prices and adjusted fractional quantities are float64.
PRICE = (1e-8, 1e-8)  # adjusted KRW per adjusted unit
UNITS = (1e-8, 1e-8)  # adjusted fractional shares
TOL = 1e-7
FILES = (
    "local_saved_nav_metrics.csv", "local_backtest_reference_nav.parquet",
    "local_backtest_cpu_nav.parquet", "local_backtest_reference_trades.parquet",
    "local_backtest_cpu_trades.parquet", "local_backtest_reference_weights.parquet",
    "local_backtest_cpu_weights.parquet", "performance_comparison.csv", "daily_nav_comparison.parquet",
    "monthly_weight_comparison.csv", "transaction_cost_comparison.csv", "trade_reproduction_summary.csv",
    "backtest_difference_audit.json", "cell80d_acceptance_note.json", "validation_summary.json",
    "environment_summary.json",
)
UNFILLED = ["date", "ticker", "side", "requested_notional", "reason"]


def pdread(folder, stem):
    return pd.read_parquet(folder / (stem + ".parquet"))


def csv(folder, stem, **kwargs):
    return pd.read_csv(folder / (stem + ".csv"), float_precision="round_trip", **kwargs)


def prior_snapshot():
    paths = list((ROOT / "scripts").glob("verify_*_local.py"))
    paths = [p for p in paths if p.name != Path(__file__).name]
    for tag in "abcd":
        paths.extend(p for p in (LOCAL / f"cell80{tag}").iterdir() if p.is_file())
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(paths)}


def raw_zip(suffix, filename, columns):
    paths = [p for p in (ROOT / "data/raw").glob("*.zip")
             if unicodedata.normalize("NFC", p.name).endswith(suffix)]
    archive, = paths
    with zipfile.ZipFile(archive) as z:
        member, = [n for n in z.namelist() if Path(n).name == filename]
        with z.open(member) as source:
            return pd.read_parquet(source, columns=columns)


def ticker_code(series):
    return series.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)


def market_data(cfg, checks):
    cols = ["date", "ticker", "open", "close", "adj_open", "adj_close", "volume", "trading_value"]
    prices = raw_zip("데이터_20261208.zip", "stock_price.parquet", cols)
    events = raw_zip("2차_20261208.zip", "delisting_events.parquet", ["ticker", "delisting_date"])
    calendar = pd.DatetimeIndex(pdread(ROOT / "data/processed", "trading_calendar")["date"]).normalize().unique().sort_values()
    start, end = pd.Timestamp(cfg["start_date"]), pd.Timestamp(cfg["end_date"])
    days = calendar[(calendar >= start) & (calendar <= end)]
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    prices["ticker"] = ticker_code(prices["ticker"])
    prices = prices.loc[prices["date"].le(end)].copy()
    prices[cols[2:]] = prices[cols[2:]].apply(pd.to_numeric, errors="coerce")
    check(checks, "inputs:raw_price_keys", not prices.duplicated(["date", "ticker"]).any(), True)
    prices["tradable"] = (np.isfinite(prices["adj_open"]) & prices["adj_open"].gt(0)
                          & prices["open"].gt(0) & prices["volume"].gt(0) & prices["trading_value"].gt(0))
    prices["risk_close"] = prices["adj_close"].where(prices["adj_close"].gt(0) & prices["volume"].gt(0))
    closes = prices.pivot(index="date", columns="ticker", values="risk_close").reindex(calendar[calendar <= end])
    returns = closes.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    daily = {date: group.set_index("ticker") for date, group in prices[prices["date"].between(start, end)].groupby("date")}
    events["ticker"] = ticker_code(events["ticker"])
    events["delisting_date"] = pd.to_datetime(events["delisting_date"], errors="coerce").dt.normalize()
    guards = {}
    for row in events[events["delisting_date"].between(start, end)].itertuples():
        pos = days.searchsorted(row.delisting_date)
        if pos < len(days):
            guards.setdefault(days[pos], []).append(row.ticker)
    check(checks, "inputs:465_market_days", len(days) == 465 and all(d in daily for d in days), True)
    return days, daily, returns, guards


def rank_inputs(frozen, local, schedule, checks):
    keys = ["date", "ticker"]
    meta = frozen.drop(columns=["predicted_return_20d", "ai_rank", "alpha_score"])
    check(checks, "inputs:prediction_keys_and_model_metadata",
          len(local) == len(frozen) == 7497 and not local.duplicated(keys).any()
          and not frozen.duplicated(keys).any()
          and local["ticker"].str.fullmatch(r"[0-9A-Z]{6}", na=False).all()
          and local.sort_values(keys)[keys + ["model_quarter", "training_cutoff", "model_sha256"]].reset_index(drop=True)
          .equals(frozen.sort_values(keys)[keys + ["model_quarter", "training_cutoff", "model_sha256"]].reset_index(drop=True))
          and frozen["model_quarter"].eq(frozen["date"].dt.to_period("Q").astype(str)).all()
          and frozen["training_cutoff"].lt(frozen["date"]).all()
          and frozen["is_member"].eq(True).all() and frozen["has_hmm"].eq(True).all()
          and frozen["hmm_effective_trading_date"].le(frozen["date"]).all()
          and frozen["date"].nunique() == len(schedule) == 22, True)
    ranked = {}
    for label, source in [("B", frozen), ("C", local)]:
        table = meta.merge(source[keys + ["predicted_return_20d"]], on=keys, validate="one_to_one")
        table = table.sort_values(["date", "predicted_return_20d", "ticker"], ascending=[True, False, True]).reset_index(drop=True)
        scores = table.groupby("date")["predicted_return_20d"]
        table["alpha_score"] = (scores.rank(method="average") - 1) / (scores.transform("size") - 1)
        table["ai_rank"] = table.groupby("date").cumcount() + 1
        ranked[label] = table
    original = frozen.sort_values(["date", "ai_rank"]).reset_index(drop=True)
    check(checks, "B:stored_ranking_and_alpha_rule",
          ranked["B"]["ticker"].equals(original["ticker"])
          and np.allclose(ranked["B"]["alpha_score"], original["alpha_score"], atol=ALPHA[0], rtol=ALPHA[1]), True)
    return ranked


def target_weights(ranking, schedule, returns, cfg, calibration, checks, label):
    stock_cap, sector_cap, minimum = cfg["maximum_stock_weight"], cfg["maximum_sector_weight"], cfg["minimum_risk_observations"]

    def capacity(frame):
        return np.minimum(frame.groupby("sector").size().to_numpy() * stock_cap, sector_cap).sum()

    targets, records, skips = [], [], []
    target_map = {}
    for row in schedule.itertuples(index=False):
        signal, execution = row.signal_date, row.execution_date
        window = returns.loc[:signal].tail(cfg["risk_lookback"])
        if len(window) != 252 or window.index[-1] != signal:
            raise ValueError(f"Invalid risk window {signal}")
        ordered = ranking[ranking["date"].eq(signal)]
        selected, common = [], np.ones(len(window), dtype=bool)
        for idx, stock in ordered.iterrows():
            t = stock["ticker"]
            if t not in window or pd.isna(stock["sector"]) or not str(stock["sector"]).strip():
                skips.append((signal, t, stock["ai_rank"], None, "missing_risk_or_sector"))
                continue
            new_common = common & np.isfinite(window[t].to_numpy())
            if new_common.sum() < minimum:
                skips.append((signal, t, stock["ai_rank"], None, "insufficient_common_risk_history"))
                continue
            selected.append(idx)
            common = new_common
            if len(selected) == cfg["top_k"]:
                break
        basket = ordered.loc[selected].copy()
        if len(basket) != 20:
            raise ValueError(f"Insufficient candidates {signal}")
        replaced = 0
        while capacity(basket) < 1 - TOL:
            counts = basket.groupby("sector").size()
            excess = counts[counts * stock_cap > sector_cap + 1e-9].index
            removed = basket[basket["sector"].isin(excess)].sort_values("ai_rank", ascending=False).iloc[0]
            old_capacity = capacity(basket)
            base = basket[basket["ticker"].ne(removed["ticker"])]
            for i, candidate in ordered.iterrows():
                t = candidate["ticker"]
                if t in set(basket["ticker"]) or t not in window or pd.isna(candidate["sector"]):
                    continue
                proposed = pd.concat([base, ordered.loc[[i]]])
                if capacity(proposed) > old_capacity + 1e-9 and len(window[proposed["ticker"]].dropna()) >= minimum:
                    basket = proposed
                    replaced += 1
                    skips.append((signal, removed["ticker"], removed["ai_rank"], t, "sector_feasibility_replacement"))
                    break
            else:
                raise ValueError(f"Infeasible sector replacement {signal}")
        basket = basket.sort_values("ai_rank").copy()
        tickers, sectors = basket["ticker"].tolist(), basket["sector"].astype(str).tolist()
        complete = window[tickers].dropna()
        lw = LedoitWolf().fit(complete.to_numpy(dtype=np.float64))
        covariance = lw.covariance_ * cfg["prediction_horizon"]
        mu = apply_rank_calibration(basket["alpha_score"], calibration)
        # Cell 74 calls the existing optimizer with its default SLSQP tolerances.
        weights, diag = optimize_portfolio(mu, covariance, sectors, risk_aversion=cfg["risk_aversion"],
                                           maximum_stock_weight=stock_cap, maximum_sector_weight=sector_cap)
        ok, sector_weights = validate_weights(weights, sectors, stock_cap, sector_cap, TOL)
        equal = np.full(20, 1 / 20)
        equal_ok, equal_sector = validate_weights(equal, sectors, stock_cap, sector_cap, TOL)
        check(checks, f"{label}:targets:{signal.date()}",
              len(complete) >= minimum and all(ok.values()) and all(v for k, v in equal_ok.items() if k != "sector_cap")
              and diag["success"] and window.index.max() <= signal, True)
        basket = basket.assign(signal_date=signal, execution_date=execution, target_weight=weights,
                               equal_weight=equal, expected_return_20d=mu, risk_observations=len(complete),
                               replacement_count=replaced)
        targets.append(basket)
        target_map[execution] = (signal, dict(zip(tickers, weights)), dict(zip(tickers, equal)))
        records.append({"signal_date": signal, "execution_date": execution, "model_quarter": row.model_quarter,
                        "risk_window_start": window.index.min(), "risk_window_end": window.index.max(),
                        "risk_observations": len(complete), "shrinkage": float(lw.shrinkage_),
                        "minimum_eigenvalue": float(np.linalg.eigvalsh(covariance).min()), "replacement_count": replaced,
                        "maximum_selected_rank": int(basket["ai_rank"].max()), "expected_return_20d": float(weights @ mu),
                        "expected_volatility_20d": float(np.sqrt(weights @ covariance @ weights)),
                        "maximum_stock_weight": float(weights.max()), "maximum_sector_weight": max(sector_weights.values()),
                        "weight_sum": float(weights.sum()), "active_positions": int((weights > 1e-6).sum()),
                        "equal_maximum_sector_weight": max(equal_sector.values())})
    return pd.concat(targets, ignore_index=True), target_map, pd.DataFrame(records), pd.DataFrame(
        skips, columns=["signal_date", "ticker", "ai_rank", "replacement_ticker", "reason"])


def simulate(days, market, guard, target_map, cfg, checks, label):
    engines = {}
    for name in STRATEGIES:
        gross = name == "AI_MVO_Gross"
        engines[name] = RebalanceEngine(cfg["initial_capital"], 0.0 if gross else cfg["commission_rate"],
                                       0.0 if gross else cfg["slippage_rate"],
                                       {y: 0.0 for y in cfg["sell_tax_by_year"]} if gross else cfg["sell_tax_by_year"])
    for date in days:
        for ticker in guard.get(date, []):
            if any(ticker in e.positions for e in engines.values()):
                raise RuntimeError(f"Unresolved delisting {ticker} {date.date()}")
        for name, engine in engines.items():
            if date in target_map:
                signal, weights, equal = target_map[date]
                engine.rebalance(date=date, signal_date=signal, targets=equal if name == "AI_Equal_Weight_Net" else weights,
                                 market=market[date])
            engine.mark_close(date, market[date])
    records = {}
    for name, e in engines.items():
        nav, trades, rebalance, holdings = map(pd.DataFrame, (e.daily_records, e.trades, e.rebalance_records, e.holdings_records))
        nav["transaction_cost"] = nav["date"].map(trades.groupby("date")["total_cost"].sum()).fillna(0.0)
        check(checks, f"{label}:{name}:execution_accounting",
              len(rebalance) == 22 and len(nav) == 465 and nav["cash"].ge(-1e-5).all()
              and np.allclose(nav["cash"] + nav["stock_value"], nav["nav"], atol=1e-6, rtol=1e-10)
              and np.allclose(trades[["commission", "tax", "slippage"]].sum(axis=1), trades["total_cost"], atol=1e-8, rtol=1e-10)
              and np.allclose(rebalance["accounting_error"], 0, atol=1e-5, rtol=0)
              and (name != "AI_MVO_Gross" or trades["total_cost"].eq(0).all()))
        records[name] = {"nav": nav, "trades": trades, "rebalance": rebalance, "holdings": holdings,
                         "unfilled": pd.DataFrame(e.unfilled, columns=UNFILLED)}
    return records


def metric75(nav, annual):
    r = nav.pct_change(fill_method=None).dropna()
    ratio = nav.iloc[-1] / nav.iloc[0]
    cagr = ratio ** (annual / len(r)) - 1
    vol = r.std(ddof=1) * np.sqrt(annual)
    downside = np.sqrt(np.mean(np.minimum(r.to_numpy(), 0.0) ** 2)) * np.sqrt(annual)
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    return {"start_date": nav.index.min(), "end_date": nav.index.max(), "valuation_days": len(nav),
            "return_observations": len(r), "initial_nav": nav.iloc[0], "final_nav": nav.iloc[-1],
            "total_return": ratio - 1, "cagr": cagr, "annualized_volatility": vol, "downside_volatility": downside,
            "sharpe_ratio": r.mean() * annual / vol, "sortino_ratio": r.mean() * annual / downside,
            "maximum_drawdown": dd.min(), "calmar_ratio": cagr / abs(dd.min()),
            "positive_day_ratio": (r > 0).mean(), "best_daily_return": r.max(), "worst_daily_return": r.min(),
            "mdd_peak_date": nav.loc[:trough].idxmax(), "mdd_trough_date": trough}


def relative75(nav, strategy, benchmark, annual):
    pair = nav[[strategy, benchmark]]
    r = pair.pct_change(fill_method=None).dropna()
    rp, rb = r[strategy], r[benchmark]
    active = rp - rb
    beta = rp.cov(rb) / rb.var(ddof=1)
    alpha = rp.mean() - beta * rb.mean()
    tracking = active.std(ddof=1) * np.sqrt(annual)
    ps, bs = (pair.iloc[-1] / pair.iloc[0] - 1).tolist()
    corr = rp.corr(rb)
    return {"strategy_total_return": ps, "benchmark_total_return": bs, "cumulative_excess_return": ps - bs,
            "relative_wealth_return": (1 + ps) / (1 + bs) - 1, "annualized_alpha": alpha * annual,
            "daily_alpha": alpha, "beta": beta, "tracking_error": tracking,
            "information_ratio": active.mean() * annual / tracking, "correlation": corr, "r_squared": corr ** 2,
            "outperformance_day_ratio": (active > 0).mean(), "observations": len(r)}


def error_row(actual, reference, tol):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    err = a - b
    close = np.isclose(a, b, atol=tol[0], rtol=tol[1])
    return {"max_absolute_error": float(np.abs(err).max()) if err.size else 0.0,
            "mean_absolute_error": float(np.abs(err).mean()) if err.size else 0.0,
            "cumulative_absolute_error": float(np.abs(err).sum()), "cumulative_signed_error": float(err.sum()),
            "atol": tol[0], "rtol": tol[1], "status": "PASS" if close.all() else "FAIL"}


def scalar_rows(rows, checks, label, group, actual, reference):
    good = True
    for key, value in actual.items():
        ref = reference[key]
        if isinstance(value, pd.Timestamp):
            row = {"status": "PASS" if value == pd.Timestamp(ref) else "FAIL"}
            value, ref = str(value.date()), str(pd.Timestamp(ref).date())
        else:
            tol = MONEY if "nav" in key or any(x in key for x in ("notional", "total_cost", "transaction_cost", "commission", "tax", "slippage", "terminal_wealth")) else METRIC
            row = error_row(value, ref, tol)
        good &= row["status"] == "PASS"
        rows.append({"comparison": label, "group": group, "metric": key, "local": value, "reference": ref, **row})
    check(checks, f"{label}:{group}", good)


def table_compare(reports, checks, label, actual, ref, keys, tolerances):
    # Ordinal counter preserves repeated unfilled-order records within the same key.
    actual, ref = actual.copy(), ref.copy()
    for frame in (actual, ref):
        frame["_occurrence"] = frame.groupby(keys, dropna=False).cumcount()
    pairs = ref.merge(actual, on=keys + ["_occurrence"], how="outer", validate="one_to_one",
                      suffixes=("_reference", "_local"), indicator=True)
    good = pairs["_merge"].eq("both").all()
    reports.append({"comparison": label, "field": "keys", "reference_rows": len(ref), "local_rows": len(actual),
                    "unmatched_rows": int(pairs["_merge"].ne("both").sum()), "status": "PASS" if good else "FAIL"})
    matched = pairs[pairs["_merge"].eq("both")]
    date = next((k for k in keys if "date" in k), None)
    if date and not good:
        reports[-1]["first_difference"] = str(pairs.loc[pairs["_merge"].ne("both"), date].min())
    for field, tol in tolerances.items():
        a, b = matched[field + "_local"], matched[field + "_reference"]
        result = error_row(a, b, tol)
        deltas = a.to_numpy(dtype=float) - b.to_numpy(dtype=float)
        flags = ~np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), atol=tol[0], rtol=tol[1])
        diffs = matched.loc[flags]
        result["outside_tolerance_rows"] = len(diffs)
        if date and len(diffs):
            result["first_difference"] = str(diffs[date].min())
        if date and np.any(deltas != 0):
            result["first_nonzero_difference"] = str(matched.loc[deltas != 0, date].min())
        reports.append({"comparison": label, "field": field, **result})
        good &= result["status"] == "PASS"
    check(checks, label, good)
    return pairs.drop(columns="_occurrence")


def saved_bundle():
    net, gross, eq = STRATEGIES
    result = {key: {"nav": pdread(OOS, name)} for key, name in STRATEGIES.items()}
    for strategy, paths in {
        net: ("oos_trade_ledger", "rebalance_log", "oos_daily_holdings", "oos_unfilled_orders"),
        eq: ("oos_equal_weight_trade_ledger", "equal_weight_rebalance_log", "oos_equal_weight_holdings", "oos_equal_weight_unfilled"),
    }.items():
        trades, rebalance, holdings, unfilled = paths
        result[strategy].update(trades=pdread(OOS, trades), rebalance=csv(OOS, rebalance, parse_dates=["signal_date", "execution_date"]),
                                holdings=pdread(OOS, holdings), unfilled=pdread(OOS, unfilled))
    result[eq]["nav"]["transaction_cost"] = result[eq]["nav"]["date"].map(result[eq]["trades"].groupby("date")["total_cost"].sum()).fillna(0.0)
    result[gross]["nav"]["transaction_cost"] = 0.0
    return result


def cost74(bundle, annual):
    net, gross, eq = (bundle[s] for s in STRATEGIES)
    trades, log = net["trades"], net["rebalance"]
    c = {f"total_{k}": trades[k].sum() for k in ("commission", "tax", "slippage")}
    p = lambda record: calculate_performance(record["nav"], annual)["total_return"]
    c.update(total_transaction_cost=trades["total_cost"].sum(),
             mean_monthly_two_way_turnover=log["two_way_turnover"].mean(),
             mean_monthly_half_turnover=log["half_turnover"].mean(),
             gross_net_return_difference=p(gross) - p(net), equal_weight_total_transaction_cost=eq["trades"]["total_cost"].sum())
    return c


def cost75(bundle, capital):
    net, gross, _ = (bundle[s] for s in STRATEGIES)
    g, n = gross["nav"]["nav"].iloc[-1], net["nav"]["nav"].iloc[-1]
    log = net["rebalance"]
    return {"total_transaction_cost": net["nav"]["transaction_cost"].sum(), "gross_final_nav": g,
            "net_final_nav": n, "terminal_wealth_difference": g - n, "cumulative_return_drag": (g - n) / capital,
            "mean_two_way_turnover": log["two_way_turnover"].mean(), "mean_half_turnover": log["half_turnover"].mean(),
            "monthly_rebalances": len(log), "total_buy_notional": log["buy_notional"].sum(),
            "total_sell_notional": log["sell_notional"].sum()}


def evaluate_performance(bundle, bench, cfg, first_execution, label, checks, rows, costs):
    annual, capital = cfg["annual_trading_days"], cfg["initial_capital"]
    saved74 = csv(OOS, "performance_comparison").set_index("strategy")
    for name, content in bundle.items():
        scalar_rows(rows, checks, label, f"Cell74:{name}", calculate_performance(content["nav"], annual), saved74.loc[name])
    nav = bench.copy()
    for name, content in bundle.items():
        nav[name] = content["nav"].set_index("date")["nav"]
    active = nav.loc[first_execution:]
    active = active / active.iloc[0] * capital
    relative = pdread(FINAL, "relative_performance").set_index(["comparison_period", "strategy", "benchmark"]).sort_index()
    for period, frame, filename in [("Full_OOS", nav, "performance_full_oos"),
                                     ("Active_Close_To_Close", active, "performance_active_period")]:
        ref = pdread(FINAL, filename).set_index("strategy")
        for name in frame.columns if label == "A" else STRATEGIES:
            scalar_rows(rows, checks, label, f"Cell75:{period}:{name}", metric75(frame[name], annual), ref.loc[name])
        for strategy in STRATEGIES:
            for benchmark in relative.loc[(period, strategy)].index:
                scalar_rows(rows, checks, label, f"Cell75:{period}:{strategy}:{benchmark}",
                            relative75(frame, strategy, benchmark, annual), relative.loc[(period, strategy, benchmark)])
    returns = nav.pct_change(fill_method=None)
    for frequency, stem in [("Y", "yearly"), ("M", "monthly")]:
        period_returns = ((1 + returns).groupby(returns.index.to_period(frequency)).prod(min_count=1) - 1)
        period_returns.index = period_returns.index.astype(str)
        ref = pdread(FINAL, stem + "_returns").set_index("period")
        excess = pdread(FINAL, stem + "_excess_returns").set_index("period")
        original74 = csv(OOS, stem + "_performance").set_index("year" if frequency == "Y" else "month")
        for period, value in period_returns.iterrows():
            names = nav.columns if label == "A" else list(STRATEGIES)
            scalar_rows(rows, checks, label, f"Cell75:{stem}:{period}", value[names].to_dict(), ref.loc[period])
            scalar_rows(rows, checks, label, f"Cell75:{stem}_excess:{period}",
                        {s: value[s] - value["Mixed_TR_50_50"] for s in STRATEGIES}, excess.loc[period])
            index = int(period) if frequency == "Y" else period
            parts = {}
            for s, col in zip(STRATEGIES, ("net_return", "gross_return", "equal_weight_return"), strict=True):
                block = bundle[s]["nav"]
                part = block[block["date"].dt.to_period(frequency).astype(str).eq(period)]
                parts[col] = (1 + part["daily_return"]).prod() - 1
                if s == "AI_MVO_Net":
                    parts.update(end_nav=part["nav"].iloc[-1], transaction_cost=part["transaction_cost"].sum(),
                                 trading_days=len(part), mean_cash_weight=part["cash_weight"].mean())
            scalar_rows(rows, checks, label, f"Cell74:{stem}:{period}", parts, original74.loc[index])
    scalar_rows(costs, checks, label, "Cell74:cost_and_turnover", cost74(bundle, annual), read_json(OOS / "transaction_cost_summary.json"))
    scalar_rows(costs, checks, label, "Cell75:cost_and_turnover", cost75(bundle, capital), read_json(FINAL / "transaction_cost_analysis.json"))


def compare_runs(actual, ref, label, checks, report):
    daily = []
    for name in STRATEGIES:
        a, b = actual[name], ref[name]
        prefix = f"{label}:{name}"
        nav_cols = {"nav": MONEY, "cash": MONEY, "stock_value": MONEY, "daily_return": METRIC,
                    "cumulative_return": METRIC, "cash_weight": METRIC, "active_positions": (0, 0),
                    "stale_mark_count": (0, 0), "transaction_cost": MONEY}
        pair = table_compare(report, checks, prefix + ":daily_nav", a["nav"], b["nav"], ["date"], nav_cols)
        daily.append(pair.assign(comparison=label, strategy=name))
        if "trades" not in b:
            continue
        trade_cols = {field: MONEY for field in a["trades"].columns if field not in ("date", "ticker", "side")}
        trade_cols.update(adjusted_units=UNITS, reference_price=PRICE, execution_price=PRICE)
        table_compare(report, checks, prefix + ":trades", a["trades"], b["trades"], ["date", "ticker", "side"], trade_cols)
        table_compare(report, checks, prefix + ":unfilled", a["unfilled"], b["unfilled"],
                      ["date", "ticker", "side", "reason"], {"requested_notional": MONEY})
        table_compare(report, checks, prefix + ":holdings", a["holdings"], b["holdings"], ["date", "ticker"],
                      {"adjusted_units": UNITS, "market_value": MONEY, "weight": WEIGHT})
        table_compare(report, checks, prefix + ":rebalance", a["rebalance"], b["rebalance"], ["signal_date", "execution_date"],
                      {k: (0, 0) if k in ("unfilled_order_count", "active_positions") else
                       MONEY if k in ("nav_before", "nav_after", "buy_notional", "sell_notional", "cash_after", "total_cost")
                       else METRIC for k in a["rebalance"] if k not in ("signal_date", "execution_date")})
    return daily


def combine(bundle, key):
    return pd.concat([group[key].assign(strategy=name) for name, group in bundle.items()], ignore_index=True)


def drift_audit(bundle, targets, cfg):
    result = {}
    for name, rec in bundle.items():
        holdings = rec["holdings"].sort_values("date").copy()
        holdings["execution_date"] = pd.Series(targets["execution_date"].unique()).sort_values().to_numpy()[
            np.searchsorted(np.sort(targets["execution_date"].unique()), holdings["date"].to_numpy(), side="right") - 1]
        labels = targets[["execution_date", "ticker", "sector"]]
        holdings = holdings.merge(labels, on=["execution_date", "ticker"], how="left", validate="many_to_one")
        known = holdings.dropna(subset=["sector"])
        sector = known.groupby(["date", "sector"])["weight"].sum()
        result[name] = {
            "execution_open_maximum_actual_stock_weight": float(rec["rebalance"]["maximum_actual_weight"].max()),
            "close_stock_cap_excess_dates": int(holdings[holdings["weight"].gt(cfg["maximum_stock_weight"] + TOL)]["date"].nunique()),
            "close_sector_cap_excess_dates_using_known_target_sectors": int(sector[sector.gt(cfg["maximum_sector_weight"] + TOL)].index.get_level_values("date").nunique()),
            "holdings_rows_outside_current_target_with_sector_unmapped": int(holdings["sector"].isna().sum()),
        }
    return result


def save(name, data):
    path = OUT / name
    if path.suffix == ".parquet":
        with path.open("xb") as stream:
            data.to_parquet(stream, index=False)
    elif path.suffix == ".csv":
        pd.DataFrame(data).to_csv(path, mode="x", encoding="utf-8-sig", index=False)
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
            stream.write("\n")


def main():
    if any((OUT / name).exists() for name in FILES):
        raise FileExistsError(f"Existing Cell 80-E results in {OUT}")
    start, previous, checks = perf_counter(), prior_snapshot(), {}
    integrity(checks, "project_integrity_before", True)
    try:
        prior = read_json(LOCAL / "cell80d/validation_summary.json")
        check(checks, "cell80d:conditional_acceptance_baseline",
              (prior["checks_passed"], prior["checks_total"], prior["overall"], prior["exact_top20_months"]) == (171, 237, "FAIL", 22)
              and prior["model_execution"] == prior["top20_membership_reproduction"] == prior["top20_order_reproduction"] == "PASS", True)
        cfg = read_json(OOS / "frozen_oos_config.json")
        checkpoint = read_json(ROOT / "checkpoints/checkpoint_cell74.json")
        checkpoint75 = read_json(ROOT / "checkpoints/checkpoint_cell75.json")
        check(checks, "inputs:frozen_cell74_and_cell75_checkpoint", cfg == checkpoint["configuration"]
              and checkpoint["last_completed_cell"] == 74 and checkpoint75["last_completed_cell"] == 75
              and cfg["sell_tax_by_year"] == {"2025": 0.0015, "2026": 0.002}, True)
        schedule = csv(OOS, "monthly_schedule", parse_dates=["signal_date", "execution_date"])
        first = schedule["execution_date"].min()
        check(checks, "inputs:stored_rebalance_dates", len(schedule) == 22 and first == pd.Timestamp("2025-02-03"), True)
        baseline = saved_bundle()
        bench = pdread(FINAL, "benchmark_daily_nav").set_index("date")
        performance, costs, transport, target_reports = [], [], [], []
        t = perf_counter()
        for strategy, data in baseline.items():
            check(checks, f"A:{strategy}:saved_NAV_alignment",
                  np.array_equal(bench[strategy], data["nav"]["nav"])
                  and np.array_equal(bench.index, data["nav"]["date"]))
        evaluate_performance(baseline, bench, cfg, first, "A", checks, performance, costs)
        a_seconds = perf_counter() - t
        days, market, returns, guard = market_data(cfg, checks)
        check(checks, "inputs:signal_to_next_trading_open", all(days[days.searchsorted(row.signal_date, side="right")] == row.execution_date
              for row in schedule.itertuples()), True)
        frozen = pdread(OOS, "oos_monthly_rankings")
        local = pdread(LOCAL / "cell80d", "local_oos_predictions")
        comparison = pdread(LOCAL / "cell80d", "oos_prediction_comparison")
        stored = local.merge(comparison[["date", "ticker", "score_windows"]], on=["date", "ticker"], validate="one_to_one")
        check(checks, "inputs:cell80d_comparison_artifact",
              len(stored) == 7497 and np.array_equal(stored["score_windows"], stored["predicted_return_20d"]), True)
        ranked = rank_inputs(frozen, local, schedule, checks)
        cal = read_json(ROOT / "results/portfolio_optimization/expected_return_calibration.json")
        reference_targets = pdread(OOS, "oos_monthly_targets").assign(equal_weight=0.05)
        ref_risk = csv(OOS, "monthly_risk_diagnostics", parse_dates=["signal_date", "execution_date", "risk_window_start", "risk_window_end"])
        ref_skips = csv(OOS, "candidate_replacement_audit", dtype={"ticker": str, "replacement_ticker": str}, parse_dates=["signal_date"])
        results, targets, daily, target_tables, durations, drift = {}, {}, [], [], {}, {}
        target_cols = {"alpha_score": ALPHA, "expected_return_20d": METRIC, "target_weight": WEIGHT,
                       "equal_weight": WEIGHT, "risk_observations": (0, 0), "replacement_count": (0, 0)}
        for label in ("B", "C"):
            t = perf_counter()
            targets[label], target_map, risk, skips = target_weights(ranked[label], schedule, returns, cfg, cal, checks, label)
            results[label] = simulate(days, market, guard, target_map, cfg, checks, label)
            durations[label] = perf_counter() - t
            top = ranked[label].query("ai_rank <= 20")
            base_top = frozen.query("ai_rank <= 20").sort_values(["date", "ai_rank"])
            table_compare(target_reports, checks, label + ":raw_top20", top, base_top, ["date", "ticker"],
                          {"ai_rank": (0, 0), "alpha_score": ALPHA})
            pairs = table_compare(target_reports, checks, label + ":selected_targets", targets[label], reference_targets,
                                  ["signal_date", "execution_date", "ticker", "sector"], target_cols)
            target_tables.append(pairs.assign(comparison=label + "_vs_saved"))
            table_compare(target_reports, checks, label + ":candidate_replacement_audit", skips, ref_skips,
                          ["signal_date", "ticker", "reason", "replacement_ticker"], {"ai_rank": (0, 0)})
            table_compare(target_reports, checks, label + ":risk_diagnostics", risk, ref_risk,
                          ["signal_date", "execution_date", "risk_window_start", "risk_window_end", "model_quarter"],
                          {k: (0, 0) if k in ("risk_observations", "replacement_count", "maximum_selected_rank", "active_positions")
                           else METRIC for k in ref_risk.select_dtypes("number")})
            check(checks, label + ":selected_candidate_order", targets[label]["ticker"].tolist() == reference_targets["ticker"].tolist())
            daily.extend(compare_runs(results[label], baseline, label + ":vs_frozen", checks, transport))
            evaluate_performance(results[label], bench, cfg, first, label, checks, performance, costs)
            drift[label] = drift_audit(results[label], targets[label], cfg)
            drift[label]["equal_weight_target_sector_cap_excess_months"] = int(risk["equal_maximum_sector_weight"].gt(cfg["maximum_sector_weight"] + TOL).sum())
        daily.extend(compare_runs(results["C"], results["B"], "C:vs_B", checks, transport))
        pairs = table_compare(target_reports, checks, "C:targets_vs_B", targets["C"], targets["B"],
                              ["signal_date", "execution_date", "ticker", "sector"], target_cols)
        target_tables.append(pairs.assign(comparison="C_vs_B"))
        for name in STRATEGIES:
            actual, expected = results["C"][name], results["B"][name]
            scalar_rows(costs, checks, "C", f"{name}:cost_vs_B",
                        {"total_transaction_cost": actual["trades"]["total_cost"].sum()},
                        {"total_transaction_cost": expected["trades"]["total_cost"].sum()})
            scalar_rows(performance, checks, "C", f"{name}:Cell74_performance_vs_B",
                        calculate_performance(actual["nav"], cfg["annual_trading_days"]),
                        calculate_performance(expected["nav"], cfg["annual_trading_days"]))
    finally:
        integrity(checks, "project_integrity_after")
        check(checks, "previous_local_outputs_and_scripts_unchanged", previous == prior_snapshot())
    stages = {stage: "PASS" if all(v == "PASS" for k, v in checks.items() if k.startswith(stage + ":")) else "FAIL"
              for stage in ("A", "B", "C")}
    n_pass = sum(value == "PASS" for value in checks.values())
    summary = {"cell": "80-E", "stages": stages, "checks_passed": n_pass, "checks_total": len(checks),
               "overall": "PASS" if n_pass == len(checks) else "FAIL", "checks": checks,
               "prior_sha256": previous, "stage_seconds": {"A": a_seconds, **durations},
               "verification_seconds_before_output": perf_counter() - start,
               "tolerances": {"performance_and_returns": METRIC, "KRW": MONEY, "weights": WEIGHT, "alpha": ALPHA,
                              "adjusted_price_KRW_per_unit": PRICE, "fractional_adjusted_units": UNITS, "constraint": TOL}}
    failures = [r for r in transport + target_reports if r["status"] == "FAIL"]
    audit = {"drift": drift, "replay_differences_outside_tolerance": failures,
             "first_outside_tolerance_dated_difference": min((r["first_difference"] for r in failures if "first_difference" in r), default=None),
             "gross_frozen_comparison_scope": "Frozen gross daily NAV and performance are available. Gross orders, holdings and rebalance records are compared C vs B only.",
             "equal_weight_sector_policy": "Cell 74 did not impose the MVO sector limit on equal weight.",
             "holdings_drift_scope": "Open actual stock weight comes from rebalance records; close weights include market movement. Sector close totals cover currently mapped candidates only.",
             "benchmark_scope": "Cell 75 performance recomputed from frozen benchmark NAV; mixed TR remains approximate."}
    note = {"prior_cell": "80-D", "checks_passed": 171, "checks_total": 237, "strict_reproduction": "FAIL",
            "exact_top20_months": 22, "top20_membership_and_order_matches": 440,
            "conditional_approval": True, "approved_scope": "Cell 80-E"}
    env = {"platform": platform.platform(), "python": platform.python_version(), "python_executable": sys.executable,
           "device": "CPU", "risk_and_optimization_dtype": "float64",
           "packages": {k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")}}
    OUT.mkdir(parents=True, exist_ok=True)
    documents = ([r for r in performance + costs if r["comparison"] == "A"],
                 combine(results["B"], "nav"), combine(results["C"], "nav"),
                 combine(results["B"], "trades"), combine(results["C"], "trades"), targets["B"], targets["C"],
                 performance, pd.concat(daily, ignore_index=True), pd.concat(target_tables, ignore_index=True),
                 costs, transport, audit, note, summary, env)
    for name, data in zip(FILES, documents, strict=True):
        save(name, data)
    save("target_and_risk_comparison.csv", target_reports)
    for label in ("B", "C"):
        for key in ("holdings", "unfilled", "rebalance"):
            save(f"local_{label.lower()}_{key}.parquet", combine(results[label], key))
    print(f"{summary['overall']}: {n_pass}/{len(checks)} checks | {stages}")
    return 0 if summary["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
