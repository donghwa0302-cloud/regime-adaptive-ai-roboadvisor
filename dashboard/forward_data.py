"""Read the saved forward holdout artifacts through the shared dashboard cache."""
import pandas as pd

from .data_loader import DataError, load_json, load_table

BASE = "results/forward_performance"
AUDIT = "results/streamlit_development/cell81h"
STRATEGIES = ("AI Equal Weight Net", "AI MVO Net")
BENCHMARKS = ("Mixed Price 50:50", "KOSPI200 Price", "KOSDAQ150 Price")
IDENTITY = ("ai_rank", "ticker", "name", "sector", "predicted_return_20d",
            "entry_open", "evaluation_close", "realized_return_partial_horizon")
ACCOUNTING = ("equal_weight", "optimal_weight", "adjusted_units", "execution_notional",
              "entry_cash_outflow", "total_cost", "final_market_value", "gross_pnl_same_units",
              "net_pnl", "portfolio_return_contribution")
TRADE = ("date", "ticker", "side", "record_type", "adjusted_units", "reference_price",
         "execution_price", "execution_notional", "commission", "slippage", "tax",
         "total_cost", "cash_after_trade", "requested_notional", "reason")


def artifact(key):
    catalog = load_json(f"{BASE}/forward_data_catalog.json")
    if catalog.get("status") != "READY" or key not in catalog.get("datasets", {}):
        raise DataError(f"평가 자료를 확인할 수 없습니다 · {key}")
    return catalog["datasets"][key]["path"]


def table(key, columns, *, dates=(), equals=()):
    return load_table(artifact(key), columns=columns, dates=dates, equals=equals)


def document(key):
    return load_json(artifact(key))


def strategy_metrics():
    columns = ("strategy", "initial_nav", "final_nav", "cumulative_return", "total_pnl",
               "entry_transaction_cost", "remaining_cash", "invested_holdings",
               "maximum_drawdown", "daily_volatility", "daily_observations",
               "gross_return", *(f"excess_{b}" for b in BENCHMARKS))
    return table("forward_strategy_summary", columns).set_index("strategy").loc[list(STRATEGIES)]


def benchmark_metrics():
    return table("forward_benchmark_summary", ("benchmark", "final_nav", "cumulative_return")).set_index(
        "benchmark").loc[list(BENCHMARKS)]


def gross_name(strategy):
    return strategy.removesuffix("Net") + "Gross"


def daily_nav():
    columns = ("date", "strategy", "nav", "daily_return", "cumulative_return", "drawdown")
    return table("forward_daily_nav", columns, dates=("date",)).sort_values("date")


def path_with_open(daily, strategy, frozen):
    series = daily.loc[daily["strategy"].eq(strategy)].assign(
        time=lambda frame: frame["date"] + pd.Timedelta(hours=15, minutes=30),
        observation="거래일 종가")
    anchor = pd.DataFrame([{"time": pd.Timestamp(frozen["entry"]).normalize() + pd.Timedelta(hours=9),
                            "nav": frozen["initial_capital_krw"], "cumulative_return": 0.0,
                            "drawdown": 0.0, "observation": "진입 전 시가 기준점"}])
    return pd.concat([anchor, series], ignore_index=True)


def stocks(strategy, *, attribution=False):
    columns = (*IDENTITY, *ACCOUNTING) if attribution else IDENTITY
    frame = table("forward_stock_performance", columns, equals=(("strategy", strategy),)).sort_values("ai_rank")
    if len(frame) != 20 or not frame["ticker"].is_unique or frame["ai_rank"].tolist() != list(range(1, 21)):
        raise DataError("동결 Top20 순위 또는 종목코드가 올바르지 않습니다.")
    return frame


def stock_prices(ticker, frozen):
    return load_table(artifact("forward_stock_prices"), columns=("date", "open", "high", "low", "close"),
                      dates=("date",), date_filter="date", start=frozen["entry"], end=frozen["evaluation_end"],
                      equals=(("ticker", ticker),)).sort_values("date")


def attribution(strategy, metrics):
    frame = stocks(strategy, attribution=True)
    target = "equal_weight" if strategy == STRATEGIES[0] else "optimal_weight"
    opening_mark = frame["adjusted_units"] * frame["entry_open"]
    opening_nav = opening_mark.sum() + metrics["remaining_cash"]
    return frame.assign(target_weight=frame[target], active=frame["adjusted_units"].gt(0),
                        post_entry_weight=opening_mark / opening_nav,
                        closing_weight=frame["final_market_value"] / metrics["final_nav"])


def sector_contributions(frame):
    return frame.groupby("sector", dropna=False, as_index=False)[
        ["net_pnl", "portfolio_return_contribution"]].sum().sort_values("net_pnl")


def trades(strategy):
    return table("forward_trade_records", TRADE, dates=("date",), equals=(("strategy", strategy),))


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")
