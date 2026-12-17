"""Frozen OOS sources and presentation-only performance calculations."""
import numpy as np
import pandas as pd

from .data_loader import DataError, load_json, load_table

FINAL = "results/final_performance"
OOS = "results/oos_backtest"
HANDOFF = "results/local_verification/cell80f"
MAIN = "Mixed_TR_50_50"
EW, MVO, GROSS = "AI_Equal_Weight_Net", "AI_MVO_Net", "AI_MVO_Gross"
STRATEGIES = {
    EW: "AI Equal Weight Net", MVO: "AI MVO Net", GROSS: "AI MVO Gross",
    "KOSPI200": "KOSPI200 Price", "KOSDAQ150": "KOSDAQ150 Price",
    "KOSPI200_TR_Approx": "KOSPI200 TR Approx.", "KOSDAQ150_TR_Approx": "KOSDAQ150 TR Approx.",
    "Mixed_Price_50_50": "Mixed Price 50:50", MAIN: "Mixed TR 50:50",
}
EXECUTION = {
    EW: ("equal_weight_rebalance_log", "oos_equal_weight_trade_ledger", "oos_equal_weight_unfilled",
         "oos_equal_weight_holdings", "oos_equal_weight_nav"),
    MVO: ("rebalance_log", "oos_trade_ledger", "oos_unfilled_orders", "oos_daily_holdings", "oos_daily_nav"),
}


def final_table(name, **kwargs):
    return load_table(f"{FINAL}/{name}.parquet", **kwargs)


def oos_csv(name, **kwargs):
    return load_table(f"{OOS}/{name}.csv", **kwargs)


def at(path, date):
    day = pd.Timestamp(date).date().isoformat()
    return {"date_filter": path, "start": day, "end": day}


def config():
    return load_json(f"{FINAL}/final_performance_config.json")


def oos_config():
    return load_json(f"{OOS}/frozen_oos_config.json")


def results(settings):
    summary = load_json(f"{FINAL}/final_performance_summary.json")
    performance = final_table("performance_full_oos", dates=("start_date", "end_date", "mdd_peak_date", "mdd_trough_date"))
    performance = performance.set_index("strategy", verify_integrity=True).reindex(STRATEGIES)
    start, end = map(pd.Timestamp, settings["oos_period"])
    if (not performance["start_date"].eq(start).all() or not performance["end_date"].eq(end).all()
            or not performance["comparison_period"].eq("Full_OOS").all() or config()["primary_benchmark"] != MAIN
            or summary["oos_start"] != str(start.date()) or summary["oos_end"] != str(end.date())):
        raise DataError("최종 저장 성과의 전략 또는 기간이 일치하지 않습니다.")
    return performance, summary


def daily(keys, fields):
    columns = ("date", *(f"{field}_{key}" for key in dict.fromkeys(keys) for field in fields))
    data = final_table("streamlit_backtest_dashboard", columns=columns, dates=("date",)).set_index("date").sort_index()
    if not data.index.is_unique:
        raise DataError("저장 일별 성과에 중복 날짜가 있습니다.")
    return data


def schedule(settings):
    data = oos_csv("monthly_schedule", dates=("signal_date", "execution_date")).sort_values("signal_date")
    if (not data["signal_date"].is_unique or not data["execution_date"].is_unique
            or data["signal_date"].max() != pd.Timestamp(settings["oos_walk_forward"]["last_signal_date"])
            or not data["execution_date"].gt(data["signal_date"]).all()):
        raise DataError("월별 리밸런싱 일정이 OOS 기준과 일치하지 않습니다.")
    return data


def return_view(dates, keys, rebase):
    saved = dates[[f"nav_{k}" for k in keys]].set_axis(keys, axis=1)
    if rebase:
        return saved.divide(saved.iloc[0]) - 1
    return dates[[f"cumulative_{k}" for k in keys]].set_axis(keys, axis=1)


def relative(keys):
    data = final_table("relative_performance", equals=(("comparison_period", "Full_OOS"), ("benchmark", MAIN)))
    return data[data["strategy"].isin(keys)].set_index("strategy", verify_integrity=True)


def rolling(returns, size, annual):
    win = returns.rolling(size, min_periods=size)
    std = win.std(ddof=1)
    return std * np.sqrt(annual), win.mean() * np.sqrt(annual) / std.where(std > 0)


def drawdown_window(nav, peak, trough):
    subsequent = nav.loc[trough:]
    recovered = subsequent[subsequent.ge(nav.loc[peak])]
    return recovered.index[0] if len(recovered) else pd.NaT


def period_returns(name, keys):
    return final_table(name, columns=("period", *keys)).set_index("period").sort_index()


def execution_logs():
    frames = []
    for key, (log, *_) in EXECUTION.items():
        entry = oos_csv(log, dates=("signal_date", "execution_date"))
        frames.append(entry.assign(strategy=key))
    return pd.concat(frames, ignore_index=True)


def execution_costs():
    total, monthly = [], []
    for key, (_, trades, unfilled, _, _) in EXECUTION.items():
        columns = ("date", "side", "commission", "tax", "slippage", "total_cost")
        ledger = load_table(f"{OOS}/{trades}.parquet", columns=columns, dates=("date",))
        failures = load_table(f"{OOS}/{unfilled}.parquet", columns=("side",))
        ledger = ledger.assign(buy_fills=ledger["side"].eq("BUY"), sell_fills=ledger["side"].eq("SELL"))
        numeric = ["buy_fills", "sell_fills", *columns[2:]]
        total.append({"strategy": key, "unfilled": len(failures), **ledger[numeric].sum().to_dict()})
        monthly.append(ledger.groupby("date")[numeric].sum().rename_axis("execution_date").reset_index().assign(strategy=key))
    return pd.DataFrame(total).set_index("strategy"), pd.concat(monthly, ignore_index=True)


def exposure_audit():
    return load_json(f"{HANDOFF}/methodology_limitations.json")["execution_audit"]


def explorer(entry, strategy):
    signal, day = entry["signal_date"], entry["execution_date"]
    columns = ("date", "ticker", "name", "sector", "ai_rank", "predicted_return_20d", "alpha_score",
               "model_quarter", "p_expansion", "p_neutral", "p_contraction")
    ranking = load_table(f"{OOS}/oos_monthly_rankings.parquet", columns=columns, **at("date", signal))
    ranking = ranking.sort_values("ai_rank").head(20).set_index("ticker", verify_integrity=True)
    targets = load_table(f"{OOS}/oos_monthly_targets.parquet", columns=("ticker", "target_weight", "execution_date"),
                         dates=("execution_date",), **at("signal_date", signal)).set_index("ticker", verify_integrity=True)
    if set(ranking.index) != set(targets.index) or not targets["execution_date"].eq(day).all():
        raise DataError("월별 순위와 운용 후보가 다릅니다. 해당 일정의 후보 교체 자료를 확인해야 합니다.")
    ranking = ranking.join(targets["target_weight"]).rename(columns={"alpha_score": "percentile", "target_weight": "mvo_target"})
    ranking["ew_target"] = 1 / len(ranking)
    _, trades, failures, holdings, nav = EXECUTION[strategy]
    trade = load_table(f"{OOS}/{trades}.parquet", **at("date", day))
    unfilled = load_table(f"{OOS}/{failures}.parquet", **at("date", day))
    held = load_table(f"{OOS}/{holdings}.parquet", columns=("ticker", "adjusted_units", "weight"),
                      **at("date", day)).set_index("ticker", verify_integrity=True)
    prices = load_table("data/raw/stock_price/stock_price.parquet", columns=("ticker", "adj_open"),
                        **at("date", day)).set_index("ticker", verify_integrity=True)
    session = execution_logs().loc[lambda x: x["strategy"].eq(strategy) & x["signal_date"].eq(signal)].iloc[0]
    adjusted_open = prices["adj_open"].reindex(held.index)
    prior_mark = ~adjusted_open.gt(0) | ~np.isfinite(adjusted_open)
    if prior_mark.any():
        previous = load_table(f"{OOS}/{holdings}.parquet", columns=("date", "ticker", "market_value", "adjusted_units"),
                              date_filter="date", start=(day - pd.Timedelta(days=14)).date().isoformat(),
                              end=(day - pd.Timedelta(days=1)).date().isoformat())
        last = previous.sort_values("date").drop_duplicates("ticker", keep="last").set_index("ticker")
        adjusted_open = adjusted_open.where(~prior_mark, last["market_value"] / last["adjusted_units"])
    # Same-day close holdings carry the units after that morning's fills.
    opened = held["adjusted_units"] * adjusted_open / session["nav_after"]
    open_valid = (np.isfinite(opened).all() and adjusted_open.gt(0).all()
                  and np.isclose(opened.sum() + session["cash_weight"], 1, atol=1e-10, rtol=0)
                  and np.isclose(opened.max(), session["maximum_actual_weight"], atol=1e-10, rtol=0))
    if not open_valid:
        opened[:] = np.nan
    allocation = ranking.join(opened.rename("executed_open_weight"), how="outer").join(held["weight"].rename("close_weight"))
    allocation["used_prior_mark"] = allocation.index.isin(prior_mark[prior_mark].index)
    allocation["close_weight"] = allocation["close_weight"].fillna(0)
    if open_valid:
        allocation["executed_open_weight"] = allocation["executed_open_weight"].fillna(0)
    cash = load_table(f"{OOS}/{nav}.parquet", columns=("date", "cash_weight"), dates=("date",),
                      date_filter="date", start=(day - pd.Timedelta(days=14)).date().isoformat(),
                      end=day.date().isoformat()).sort_values("date")
    prior_day = cash.loc[cash["date"].lt(day), "cash_weight"]
    if len(trade):
        movement = trade["execution_notional"] * trade["side"].map({"BUY": -1, "SELL": 1}) - trade["commission"] - trade["tax"]
        cash_before = session["cash_after"] - movement.sum()
    else:
        cash_before = session["cash_after"]
    return allocation.sort_values("ai_rank", na_position="last"), trade, unfilled, session, float(cash_before), prior_day.iloc[-1]


def quarters(settings):
    dates = ("training_cutoff", "deployment_start", "first_signal_date", "last_signal_date", "last_label_available_date")
    training = oos_csv("quarterly_training_summary", dates=dates)
    segments = oos_csv("quarterly_schedule", dates=("deployment_end",))
    frame = training.merge(segments[["quarter", "deployment_end"]], on="quarter", validate="one_to_one")
    for row in frame.itertuples():
        manifest = load_json(f"models/transformer/walk_forward/{row.quarter}/training_summary.json")
        if (row.model_sha256 != manifest["model_sha256"] or row.training_samples != manifest["training_samples"]
                or row.last_label_available_date > row.training_cutoff or row.training_cutoff >= row.deployment_start
                or row.future_label_count != 0 or row.hyperparameter_retuned):
            raise DataError("분기별 학습 메타데이터와 라벨 가용일을 검증하지 못했습니다.")
    signals = schedule(settings)
    groups = signals.groupby("model_quarter")
    return frame.join(groups["signal_date"].agg(first_applied_signal="min", last_applied_signal="max",
                                                signal_count="size"), on="quarter")


def acceptance():
    return load_json(f"{HANDOFF}/local_acceptance_register.json")


def limitations():
    return load_json(f"{HANDOFF}/methodology_limitations.json")
