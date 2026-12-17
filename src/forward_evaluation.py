"""One-entry evaluation of the frozen portfolio on a separately collected period."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.evaluate_forward_performance import CAPITAL, DATA, END, FROZEN, OUT, SIGNAL, START, digest, dump, now, parquet, read
from src.backtest_engine import RebalanceEngine

STRATEGIES = {"AI Equal Weight Net": "equal_weight", "AI MVO Net": "optimal_weight"}


def inputs():
    frozen, source = read(FROZEN), read(DATA / "market_data_source_manifest.json")
    path = OUT / "frozen_top20_weights.parquet"
    if (source["status"] != "READY" or source["frozen_manifest_sha256"] != digest(FROZEN)
            or frozen["frozen_top20_sha256"] != digest(path)
            or any(digest(DATA / k) != v for k, v in source["market_data_sha256"].items())):
        raise ValueError("Forward data or frozen portfolio integrity mismatch.")
    calendar = pd.read_csv(DATA / "forward_trading_calendar.csv", parse_dates=["date"])
    days = calendar.loc[calendar["evaluation_day"], "date"].tolist()
    if not days or days[0] != pd.Timestamp(START) or days[-1] != pd.Timestamp(END) or len(set(days)) != len(days):
        raise ValueError("Evaluation timing mismatch.")
    prices = pd.read_parquet(DATA / "forward_stock_prices.parquet")
    stocks = pd.read_parquet(path).sort_values("ai_rank")
    indices = pd.read_parquet(DATA / "forward_benchmark_prices.parquet")
    if (set(prices["date"]) != set([pd.Timestamp(SIGNAL), *days])
            or set(indices["date"]) != set(prices["date"])
            or prices.duplicated(["date", "ticker"]).any() or indices.duplicated(["date", "benchmark"]).any()):
        raise ValueError("Missing, duplicate, or out-of-period prices.")
    return frozen, source, stocks, prices, indices, days


def engine_run(frozen, stocks, markets, days, strategy, weight_column, gross):
    fees = frozen["costs"]
    engine = RebalanceEngine(CAPITAL, 0 if gross else fees["commission_rate"], 0 if gross else fees["slippage_rate"],
                             {} if gross else fees["sell_tax_by_year"])
    target = stocks.set_index("ticker")[weight_column].to_dict()
    engine.rebalance(days[0], pd.Timestamp(SIGNAL), target, markets[days[0]])
    for date in days:
        engine.mark_close(date, markets[date])
    label = strategy.removesuffix(" Net") + " Gross" if gross else strategy
    nav = pd.DataFrame(engine.daily_records).assign(strategy=label, kind="gross" if gross else "net")
    trade = pd.DataFrame(engine.trades).assign(strategy=label, record_type="executed")
    unfilled = pd.DataFrame(engine.unfilled).assign(strategy=label, record_type="unfilled")
    held = pd.DataFrame(engine.holdings_records).assign(strategy=label)
    if (not engine.trades or not trade["side"].eq("BUY").all() or not trade["date"].eq(days[0]).all()
            or nav["cash"].lt(-1e-5).any() or nav["stale_mark_count"].ne(0).any()
            or len(engine.rebalance_records) != 1):
        raise ValueError("Unexpected fill, stale price, or invalid portfolio cash.")
    return nav, trade, unfilled, held


def metrics(nav, entry_cost, active):
    path = np.r_[CAPITAL, nav["nav"].to_numpy()]
    previous = path[:-1]
    daily = path[1:] / previous - 1
    drawdown = path / np.maximum.accumulate(path) - 1
    return {"initial_nav": CAPITAL, "final_nav": float(path[-1]), "cumulative_return": float(path[-1] / CAPITAL - 1),
            "total_pnl": float(path[-1] - CAPITAL), "entry_transaction_cost": float(entry_cost),
            "remaining_cash": float(nav["cash"].iloc[-1]), "invested_holdings": active,
            "maximum_drawdown": float(drawdown.min()), "daily_volatility": float(daily.std(ddof=1)),
            "daily_observations": len(daily), "volatility_ddof": 1,
            "best_day": nav["date"].iloc[int(np.argmax(daily))].date().isoformat(), "best_day_return": float(daily.max()),
            "worst_day": nav["date"].iloc[int(np.argmin(daily))].date().isoformat(), "worst_day_return": float(daily.min())}


def benchmark_nav(indices, days):
    closes = indices.pivot(index="date", columns="benchmark", values="close").loc[days]
    opens = indices.loc[indices["date"].eq(days[0])].set_index("benchmark")["open"]
    ratios = closes.divide(opens)
    nav = CAPITAL * ratios.rename(columns={"KOSPI200": "KOSPI200 Price", "KOSDAQ150": "KOSDAQ150 Price"})
    nav["Mixed Price 50:50"] = CAPITAL * (.5 * ratios["KOSPI200"] + .5 * ratios["KOSDAQ150"])
    entries = []
    for strategy in nav:
        data = nav[strategy].rename("nav").rename_axis("date").reset_index()
        data["cash"] = 0.0
        entries.append(data.assign(strategy=strategy, kind="benchmark"))
    return entries


def stock_profit(stocks, prices, trade, holdings, strategy):
    opening = prices.loc[prices["date"].eq(pd.Timestamp(START))].set_index("ticker")["open"]
    closing = prices.loc[prices["date"].eq(pd.Timestamp(END))].set_index("ticker")["close"]
    frame = stocks.set_index("ticker").join(opening.rename("entry_open")).join(closing.rename("evaluation_close"))
    frame["realized_return_partial_horizon"] = closing / opening - 1
    trades = trade.set_index("ticker", verify_integrity=True)
    fields = ["adjusted_units", "reference_notional", "execution_notional", "commission", "tax", "slippage", "total_cost"]
    frame = frame.join(trades[fields]).fillna({k: 0 for k in fields})
    final = holdings.loc[holdings["date"].eq(pd.Timestamp(END))].set_index("ticker")["market_value"]
    frame["final_market_value"] = final.reindex(frame.index).fillna(0)
    frame["entry_cash_outflow"] = frame["execution_notional"] + frame["commission"] + frame["tax"]
    frame["gross_pnl_same_units"] = frame["final_market_value"] - frame["reference_notional"]
    frame["net_pnl"] = frame["final_market_value"] - frame["entry_cash_outflow"]
    frame["portfolio_return_contribution"] = frame["net_pnl"] / CAPITAL
    return frame.reset_index().assign(strategy=strategy)


def diagnostic(stock):
    ranks = stock.sort_values("ai_rank")
    values = ranks["realized_return_partial_horizon"]
    pred = ranks["predicted_return_20d"]
    enough = len(ranks) >= 3 and values.nunique() > 1 and pred.nunique() > 1
    return {"n_stocks": len(ranks), "mean_return": float(values.mean()), "median_return": float(values.median()),
            "up": int(values.gt(0).sum()), "down": int(values.lt(0).sum()), "unchanged": int(values.eq(0).sum()),
            "up_fraction": float(values.gt(0).mean()), "best_ticker": ranks.loc[values.idxmax(), "ticker"],
            "worst_ticker": ranks.loc[values.idxmin(), "ticker"],
            **{f"top{n}_mean": float(values.iloc[:n].mean()) for n in (5, 10, 20)},
            "pearson_ic": float(pred.corr(values, method="pearson")) if enough else None,
            "spearman_ic": float(pred.corr(values, method="spearman")) if enough else None,
            "definition": "Within frozen Top20 only, compare 20-session predictions with 8-session partial price returns."}


def evaluate():
    frozen, source, stocks, prices, indices, days = inputs()
    names = ("forward_daily_nav", "forward_daily_returns", "forward_stock_performance", "forward_trade_records",
             "forward_holdings", "forward_contributions")
    if any((OUT / (n + ".parquet")).exists() for n in names) or (OUT / "forward_data_catalog.json").exists():
        raise FileExistsError("Forward results already exist.")
    markets = {day: prices.loc[prices["date"].eq(day)].set_index("ticker").assign(
        adj_open=lambda x: x["open"], adj_close=lambda x: x["close"], tradable=lambda x: x["volume"].gt(0)) for day in days}
    benchmarks = benchmark_nav(indices, days)
    bench_stats = {f["strategy"].iloc[0]: metrics(f, 0, 0) for f in benchmarks}
    all_nav, trades, holdings, performance, stats = list(benchmarks), [], [], [], []
    for label, weight in STRATEGIES.items():
        net, fills, failures, held = engine_run(frozen, stocks, markets, days, label, weight, False)
        gross, gross_fills, gross_failures, gross_held = engine_run(frozen, stocks, markets, days, label, weight, True)
        pnl = stock_profit(stocks, prices, fills, held, label)
        net_metrics = metrics(net, fills["total_cost"].sum(), int(net["active_positions"].iloc[-1]))
        gross_metrics = metrics(gross, 0, int(gross["active_positions"].iloc[-1]))
        if (not np.isclose(pnl["net_pnl"].sum(), net_metrics["total_pnl"], atol=1e-6, rtol=0)
                or not np.isclose(CAPITAL - pnl["entry_cash_outflow"].sum(), net_metrics["remaining_cash"], atol=1e-6, rtol=0)):
            raise ValueError("Contribution or cash reconciliation failed.")
        stats.append({"strategy": label, **net_metrics, "gross_return": gross_metrics["cumulative_return"],
                      "unfilled_records": len(failures),
                      **{f"excess_{k}": net_metrics["cumulative_return"] - v["cumulative_return"] for k, v in bench_stats.items()}})
        all_nav.extend([net, gross])
        trades.extend([fills, failures, gross_fills, gross_failures])
        holdings.extend([held, gross_held])
        performance.append(pnl)
    nav = pd.concat(all_nav, ignore_index=True)
    nav["daily_return"] = nav.groupby("strategy")["nav"].pct_change().fillna(nav["nav"] / CAPITAL - 1)
    nav["cumulative_return"] = nav["nav"] / CAPITAL - 1
    nav["drawdown"] = nav["nav"] / nav.groupby("strategy")["nav"].cummax().clip(lower=CAPITAL) - 1
    pnl_frame = pd.concat(performance, ignore_index=True)
    tables = dict(zip(names, (nav, nav[["date", "strategy", "kind", "daily_return", "cumulative_return", "drawdown"]],
                             pnl_frame, pd.concat(trades, ignore_index=True), pd.concat(holdings, ignore_index=True),
                             pnl_frame[["ticker", "strategy", "gross_pnl_same_units", "net_pnl", "portfolio_return_contribution"]]),
                      strict=True))
    for name, frame in tables.items():
        parquet(OUT / f"{name}.parquet", frame)
    pd.DataFrame(stats).to_csv(OUT / "forward_strategy_summary.csv", mode="x", index=False, encoding="utf-8-sig")
    pd.DataFrame.from_dict(bench_stats, orient="index").rename_axis("benchmark").to_csv(
        OUT / "forward_benchmark_summary.csv", mode="x", encoding="utf-8-sig")
    diag = diagnostic(performance[0])
    dump(OUT / "forward_selection_diagnostics.json", diag)
    dump(OUT / "forward_performance_summary.json", {"status": "completed", "calculated_at_kst": now(),
         "holdout_start": START, "holdout_end": END, "trading_days": [day.date().isoformat() for day in days],
         "strategies": stats, "benchmarks": bench_stats, "diagnostics": diag, "data_status": source["status"]})
    dump(OUT / "forward_evaluation_config.json", {"signal_date": SIGNAL, "entry_open": START, "end_close": END,
         "capital": CAPITAL, "costs": frozen["costs"], "no_terminal_liquidation": True, "valuation": "raw closing prices",
         "mixed_benchmark": "Buy and hold 50:50 from index opening levels", "fractional_units": True, "daily_volatility_ddof": 1})
    catalog = {}
    for directory in (DATA, OUT):
        for path in sorted(directory.iterdir()):
            entry = {"path": path.relative_to(OUT.parent.parent).as_posix(), "sha256": digest(path)}
            if path.suffix == ".parquet":
                schema = pq.ParquetFile(path).schema_arrow
                entry["schema"] = {f.name: str(f.type) for f in schema}
            elif path.suffix == ".csv":
                entry["columns"] = pd.read_csv(path, nrows=0).columns.tolist()
            catalog[path.stem] = entry
    dump(OUT / "forward_data_catalog.json", {"status": "READY", "self_hash_excluded": True,
         "units": {"cash": "KRW", "rates": "decimal", "ticker": "string"}, "datasets": catalog})
    print(f"Forward evaluation saved for {len(days)} sessions.")
