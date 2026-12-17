"""Read-only views of the saved T01 snapshot, training records, and validation."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from . import factor_data as fd, regime_data as rd
from .data_loader import DataError, load_json, load_table, project_path

RANK = "results/stock_ranking"
FINAL = "results/transformer_final"
OPT = "results/transformer_optimization"
MODELS = "models/transformer"
INITIAL = MODELS + "/cell66_initial_training"
TRIALS = MODELS + "/cell68_hyperparameter_optimization"
SEQUENCES = "data/processed/sequences"
PRICE = "data/raw/stock_price/stock_price.parquet"
FINANCIAL = "data/processed/pit/daily_financial_panel.parquet"
FORECAST = "predicted_return_20d"
ACTUAL = "actual_return_20d"
RANK_FIELDS = ("date", "ticker", "name", "market", "sector", "ai_rank", "ai_average_rank", "ai_percentile",
               "alpha_score", FORECAST, "observed_factor_count", "observed_factor_ratio", "selected_top20",
               "model_trial", "dominant_regime", "hmm_effective_trading_date", "market_cap")
TRIAL_FIELDS = ("selection_rank", "trial_id", "learning_rate", "huber_delta", "dropout", "weight_decay", "best_epoch",
                "mean_rank_ic", "mean_top20_excess", "mean_quantile_spread", "selection_score", "oos_used")


def ranking(settings):
    day = settings["historic_snapshot"]["signal_date"]
    summary = load_json(f"{RANK}/stock_ranking_summary.json")
    frames = [load_table(f"{RANK}/{name}.parquet", columns=RANK_FIELDS, date_filter="date", start=day, end=day)
              .sort_values("ai_rank").reset_index(drop=True) for name in ("latest_stock_ranking", "latest_top20_stocks")]
    all_stocks, top = frames
    n = len(all_stocks)
    if (n != summary["ranked_count"] or len(top) != summary["top_k"] or not all_stocks["ticker"].is_unique
            or not np.array_equal(all_stocks["ai_rank"], np.arange(1, n + 1))
            or not top.equals(all_stocks.loc[all_stocks["selected_top20"]].reset_index(drop=True))
            or not top.equals(all_stocks.head(len(top)))
            or not all_stocks["model_trial"].eq(settings["historic_snapshot"]["trial"]).all()
            or pd.Timestamp(summary["signal_date"]) != pd.Timestamp(day)):
        raise DataError("저장 순위와 Top20 스냅샷을 대조하지 못했습니다.")
    return all_stocks, top, summary


def distribution(stocks):
    values = stocks[FORECAST].astype("float64")
    return {"count": len(values), "mean": values.mean(), "std": values.std(ddof=0),
            "min": values.min(), "max": values.max(), "positive": int(values.gt(0).sum()),
            "negative": int(values.lt(0).sum()), "zero": int(values.eq(0).sum())}


def by_sector(stocks, top):
    index = stocks["sector"].fillna("N/A").value_counts().index
    full = stocks["sector"].fillna("N/A").value_counts().reindex(index, fill_value=0)
    picks = top["sector"].fillna("N/A").value_counts().reindex(index, fill_value=0)
    return pd.DataFrame({"universe_count": full, "top_count": picks, "universe_share": full / len(stocks),
                         "top_share": picks / len(top)}).rename_axis("sector").sort_values(
                             ["top_count", "universe_count"], ascending=False)


def table_at(relative, ticker, day, columns, **kwargs):
    if pd.Timestamp(day) > pd.Timestamp("2026-11-30"):
        raise DataError("역사적 스냅샷 기준일 이전 자료만 조회할 수 있습니다.")
    return load_table(relative, columns=("date", "ticker", *columns), date_filter="date", end=day,
                      start=kwargs.pop("start", day), equals=(("ticker", ticker),), **kwargs)


def stock_history(ticker, day, periods):
    if periods not in (60, 252):
        raise DataError("지원 조회 기간은 60 또는 252거래일입니다.")
    start = (pd.Timestamp(day) - pd.Timedelta(days=420)).date().isoformat()
    dates = load_table("data/processed/trading_calendar.parquet", columns=("date",), date_filter="date",
                       start=start, end=day).sort_values("date").tail(periods)
    if len(dates) != periods:
        raise DataError("선택 기간의 저장 거래일이 부족합니다.")
    prices = table_at(PRICE, ticker, day, ("close", "adj_close", "volume", "trading_value"),
                      start=dates["date"].iloc[0].date().isoformat())
    return dates.merge(prices.drop(columns="ticker"), how="left", on="date", validate="one_to_one")


def single(data):
    if len(data) > 1:
        raise DataError("동일 기준일·종목에 중복 행이 있습니다.")
    return data.iloc[0] if len(data) else pd.Series(dtype=object)


def financial(ticker, day):
    data = table_at(FINANCIAL, ticker, day,
                    ("market_cap", "event_date", "fiscal_date", "statement_type", "per", "pbr", "ev_ebitda"))
    row = single(data)
    dates = ("event_date", "fiscal_date")
    if any(pd.notna(row.get(key)) and pd.Timestamp(row[key]) > pd.Timestamp(day) for key in dates):
        raise DataError("기준일 이후 재무 정보가 연결되었습니다.")
    if pd.notna(row.get("event_date")) and pd.notna(row.get("fiscal_date")) and pd.notna(row.get("statement_type")):
        event = pd.Timestamp(row["event_date"]).date().isoformat()
        filings = load_table("data/processed/pit/financial_disclosure_events.parquet",
                             columns=("event_filing_date",), dates=("event_filing_date",), date_filter="event_date",
                             start=event, end=event, equals=(("ticker", ticker), ("statement_type", row["statement_type"]),
                                                           ("fiscal_date", pd.Timestamp(row["fiscal_date"]))))
        known = filings["event_filing_date"].dropna().unique()
        if len(known) == 1 and known[0] <= pd.Timestamp(event):
            row = row.copy()
            row["filing_date"] = known[0]
    return row


def profile(settings, ticker, day):
    if day != settings["historic_snapshot"]["signal_date"]:
        raise DataError("동적 팩터 프로파일은 저장 신호일에 한해 조회할 수 있습니다.")
    metadata = fd.universe(settings)
    factors = tuple(metadata.index)
    masks = tuple(settings["model"]["model_input_columns"][len(factors):])
    raw = single(table_at(f"{fd.BASE}/{fd.STAGES['Raw']}.parquet", ticker, day, factors,
                          numeric=factors))
    z = single(table_at(f"{fd.BASE}/{fd.STAGES['Z-score']}.parquet", ticker, day, factors,
                        numeric=factors))
    weighted = single(table_at(f"{fd.BASE}/factor_panel_regime_weighted_26.parquet", ticker, day, factors + masks))
    if raw.empty or z.empty or weighted.empty:
        raise DataError("종목의 저장 팩터 패널이 부족합니다.")
    active, _, _ = rd.current_regimes(settings)
    weights, _ = rd.factor_allocation(settings, active, start=day)
    relative_keys = fd.config("dynamic_factor_weighting_config")["factor_weight_map"]
    point = weights.iloc[-1]
    result = pd.DataFrame({"factor": factors, "name": metadata["english"].to_numpy(), "group": metadata["group"].to_numpy(),
                           "raw": raw[list(factors)].to_numpy(dtype=float), "zscore": z[list(factors)].to_numpy(dtype=float),
                           "relative_weight": [point["relative_" + relative_keys[factor]] for factor in factors],
                           "weighted_saved": weighted[list(factors)].to_numpy(dtype=float),
                           "mask": weighted[list(masks)].to_numpy(dtype=int)})
    observed = result["mask"].eq(1)
    if (not result["mask"].isin([0, 1]).all() or not observed.equals(result["zscore"].notna())
            or not result.loc[~observed, "weighted_saved"].eq(0).all()
            or not np.allclose(result.loc[observed, "weighted_saved"],
                               (result["zscore"] * result["relative_weight"])[observed], atol=2e-7, rtol=1e-6)):
        raise DataError("저장된 마스크와 동적 가중 팩터가 일치하지 않습니다.")
    return result.assign(raw_observed=result["raw"].where(observed),
                         weighted=result["weighted_saved"].where(observed))


def model_config():
    return load_json(f"{MODELS}/final_model/final_model_config.json")


def parameter_counts(cfg):
    m = cfg["model_kwargs"]
    d, ff, head, out = (m[key] for key in ("d_model", "dim_feedforward", "head_hidden_dim", "output_dim"))
    return {
        "Linear Input Projection": (m["input_dim"] + 1) * d,
        "Sinusoidal Positional Encoding": 0,
        "Transformer Encoder": (4 * d * d + 4 * d + (d + 1) * ff + (ff + 1) * d + 4 * d) * m["num_layers"],
        "Final LayerNorm": 2 * d,
        "Regression Head": (d + 1) * head + (head + 1) * out,
    }


def training_records(cfg):
    trial = cfg["selected_trial"]
    initial = load_json(f"{INITIAL}/training_summary.json")
    initial_config = load_json(f"{INITIAL}/production_training_config.json")
    picked = load_json(f"{TRIALS}/{trial}/trial_summary.json")
    history = load_table(f"{INITIAL}/training_history.csv", columns=("epoch", "train_loss", "validation_loss"))
    chosen = load_table(f"{TRIALS}/{trial}/training_history.csv", columns=("epoch", "train_huber_loss", "huber_loss"))
    return initial, initial_config, picked, history, chosen.rename(
        columns={"train_huber_loss": "train_loss", "huber_loss": "validation_loss"})


def training_splits():
    return fd.audit_table("sequence_split_summary")


def trials():
    return load_table(f"{OPT}/trial_leaderboard.csv", columns=TRIAL_FIELDS).sort_values("selection_rank")


def validation_summary():
    return load_json(f"{FINAL}/final_model_summary.json")


def validation_series():
    daily = load_table(f"{FINAL}/final_validation_daily.parquet", dates=("date",)).sort_values("date")
    yearly = load_table(f"{FINAL}/final_validation_yearly.csv").sort_values("year")
    if not daily["date"].dt.year.isin([2023, 2024]).all() or daily["date"].duplicated().any():
        raise DataError("저장 Validation 시계열의 기간 또는 날짜 중복 오류")
    return daily, yearly


@st.cache_data(show_spinner=False, max_entries=2)
def _validation_display(relative, stamp):
    # Read only the two return columns, cache the small display products.
    try:
        data = pq.read_table(project_path(relative), columns=[FORECAST, ACTUAL]).to_pandas()
    except (OSError, ValueError, TypeError) as error:
        raise DataError("저장 Validation 예측 자료 형식 오류") from error
    if data.empty or not np.isfinite(data.to_numpy()).all():
        raise DataError("저장 Validation 예측 또는 실현수익률 결측")
    scatter = data.sample(n=min(4500, len(data)), random_state=42).reset_index(drop=True)
    values = data.to_numpy(dtype=float)
    lo, hi = values.min(), values.max()
    edges = np.linspace(lo, hi, 67)
    histogram = pd.DataFrame({"left": edges[:-1], "right": edges[1:],
                              **{key: np.histogram(data[key], bins=edges)[0] for key in (FORECAST, ACTUAL)}})
    return scatter, histogram, len(data)


def validation_display():
    relative = f"{FINAL}/final_validation_predictions.parquet"
    stamp = project_path(relative).stat()
    return _validation_display(relative, (stamp.st_size, stamp.st_mtime_ns))
