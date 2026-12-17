"""Read-only views of the frozen HMM, macro panels, and availability calendar."""
import math

import numpy as np
import pandas as pd

from .data_loader import DataError, catalog_table, load_json, load_npz, load_table, require_cutoff

SPEC = "models/hmm/final_hmm_spec.json"
ARRAYS = "models/hmm/final_hmm_parameters.npz"
AVAILABILITY = "data/processed/hmm_availability_calendar.parquet"
RAW_MACRO = "data/raw/macro/macro_raw_extended.parquet"
MACRO_INPUT = "data/processed/macro_features_extended.parquet"
MACRO_META = "data/processed/macro_metadata_extended.json"
MACRO_SOURCE = "data/raw/macro/source_metadata.json"
WEIGHT_SPEC = "data/regimes/dynamic_weight_manifest.json"
CHARACTERISTICS = "results/metrics/hmm_final_state_characteristics.csv"
TRANSITION_HISTORY = "results/metrics/hmm_final_transition_history.csv"
SELECTION = "results/metrics/hmm_development_summary.csv"
REGIMES = ("Expansion", "Neutral", "Contraction")
PROBS = ("p_expansion", "p_neutral", "p_contraction")
GROUPS = ("Value", "Earnings Season", "Growth", "Trading", "Price Momentum", "Price Reversion", "Quality", "Risk & Size")
WEIGHTS = ("w_value", "w_earnings_season", "w_growth", "w_trading", "w_price_momentum",
           "w_price_reversion", "w_quality", "w_risk_size")
MACRO_LABELS = {
    "industrial_production": ("산업생산", "2020=100", "지수pt"),
    "exchange_rate": ("원/달러 환율", "원/USD", "원/USD"),
    "bond_yield_10y": ("국고채 10년물 금리", "연%", "%p"),
    "leading_index": ("경기선행지수", "2020=100", "지수pt"),
    "exports": ("수출", "천 USD", "천 USD"),
    "cpi": ("소비자물가지수", "2020=100", "지수pt"),
    "term_spread": ("장단기 금리차", "%p", "%p"),
    "vix": ("VIX", "지수pt", "지수pt"),
}
TRANSFORMS = {
    "yoy": ("전년 동월 대비 증가율", "%", "%p"),
    "growth_3m": ("3개월 전 대비 증가율", "%", "%p"),
    "change_3m": ("3개월 전 대비 금리 변화", "%p", "%p"),
    "level": ("10년물과 3년물 월평균 금리 차", "%p", "%p"),
    "log": ("월평균 VIX의 자연로그", "ln(지수)", "로그 단위"),
}


def validate_probabilities(frame):
    a = frame[list(PROBS)].to_numpy(dtype=float)
    if not len(a) or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any() or not np.allclose(a.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise DataError("저장 국면 확률 범위 또는 정규화 불일치")
    if not np.array_equal(np.asarray(REGIMES)[a.argmax(axis=1)], frame["dominant_regime"]):
        raise DataError("저장 우세 국면과 최대 확률 불일치")
    if not np.allclose(frame["regime_confidence"], a.max(axis=1), atol=1e-7, rtol=0):
        raise DataError("저장 Regime Confidence와 최대 확률 불일치")


def regime_series(settings, trading, start=None, *, include_weights=False):
    fields = ("date", "dominant_regime", "regime_confidence", *PROBS)
    extra = ("regime_month", "hmm_available_from_date", "hmm_effective_trading_date")
    cols = (*fields, "has_hmm", *extra, *(WEIGHTS if include_weights else ())) if trading else fields
    data = catalog_table(settings["catalog"], "regime_daily" if trading else "regime_monthly",
                         columns=cols, dates=extra if trading else (), date_filter="date", start=start,
                         end=settings["data_cutoff"]).sort_values("date")
    if trading:
        data = data[data["has_hmm"].eq(True)]
    if not data["date"].is_unique:
        raise DataError("국면 관측일 중복")
    validate_probabilities(data)
    if trading and not (data["regime_month"].lt(data["hmm_available_from_date"]).all()
                        and data["hmm_available_from_date"].le(data["hmm_effective_trading_date"]).all()
                        and data["hmm_effective_trading_date"].le(data["date"]).all()):
        raise DataError("거래 적용 국면의 관측월·가용일·적용일 순서 불일치")
    return data


def current_regimes(settings):
    cutoff = settings["data_cutoff"]
    daily = regime_series(settings, True, start=cutoff, include_weights=True)
    monthly = regime_series(settings, False, start=cutoff)
    for frame in (daily, monthly):
        require_cutoff(frame, "date", cutoff)
    available = load_table(AVAILABILITY, dates=("regime_month", "available_from_date", "effective_trading_date"))
    active, observation = daily.iloc[0], monthly.iloc[0]
    applied = available[available["regime_month"].eq(active["regime_month"])]
    pending = available[available["regime_month"].eq(observation["date"])]
    if (len(applied) != 1 or len(pending) != 1
            or applied["effective_trading_date"].iloc[0] != active["hmm_effective_trading_date"]
            or applied["available_from_date"].iloc[0] != active["hmm_available_from_date"]):
        raise DataError("저장 국면과 가용일 캘린더 불일치")
    return active, observation, pending.iloc[0]


def price_regime(settings, index, start=None):
    daily = regime_series(settings, True, start)
    price = catalog_table(settings["catalog"], "market_indices", columns=("date", "index_name", "close"),
                          numeric=("close",), date_filter="date", start=start, end=settings["data_cutoff"])
    price = price[price["index_name"].eq(index) & price["close"].gt(0)]
    if price["date"].duplicated().any():
        raise DataError("저장 가격지수 거래일 중복")
    return daily.merge(price[["date", "close"]], on="date", how="inner", validate="one_to_one")


def duration(probability):
    return math.inf if probability == 1 else 1 / (1 - probability)


def model_parameters(spec):
    arrays = load_npz(ARRAYS, keys=("state_order", "feature_names", "transmat", "means", "covars",
                                   "last_native_posterior", "train_end", "last_observation_date"))
    order = arrays["state_order"]
    features = tuple(arrays["feature_names"])
    if (sorted(order.tolist()) != [0, 1, 2] or tuple(spec["regime_names"]) != REGIMES
            or features != tuple(spec["features"]) or spec["n_states"] != len(order)
            or spec["n_features"] != len(features) or arrays["train_end"].item() != spec["latest_train_end"]
            or arrays["last_observation_date"].item() != spec["latest_observation_date"]):
        raise DataError("저장 HMM 상태 순서 또는 모델 스키마 불일치")
    matrix = arrays["transmat"][np.ix_(order, order)]
    means = arrays["means"][order]
    cov = arrays["covars"][order]
    variance = np.diagonal(cov, axis1=1, axis2=2)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any()
            or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-10, rtol=0)
            or means.shape != (3, 8) or not np.isfinite(means).all()
            or cov.shape != (3, 8, 8) or not np.isfinite(cov).all() or (variance <= 0).any()
            or not np.array_equal(cov, variance[:, None, :] * np.eye(8))):
        raise DataError("저장 HMM 전이확률 또는 대각 공분산 불일치")
    saved = load_table(TRANSITION_HISTORY, dates=("refit_date",))
    latest = saved[saved["refit_date"].eq(saved["refit_date"].max())]
    published = latest.pivot(index="from_regime", columns="to_regime", values="probability").loc[list(REGIMES), list(REGIMES)]
    if not np.allclose(published, matrix, atol=1e-12, rtol=0):
        raise DataError("최신 전이확률 이력과 저장 HMM 배열 불일치")
    return {"transition": matrix, "means": means, "variance": variance, "covariance": cov, "order": order,
            "latest_posterior": arrays["last_native_posterior"][order], "refit_date": latest["refit_date"].iloc[0]}


def emission_counts():
    observations = load_table(CHARACTERISTICS, columns=("refit_date", "regime", "effective_observations"),
                              dates=("refit_date",), numeric=("effective_observations",))
    current = observations[observations["refit_date"].eq(observations["refit_date"].max())]
    if len(current) != 3 or set(current["regime"]) != set(REGIMES):
        raise DataError("최신 적합 모형의 국면별 유효 표본 기록 불일치")
    return current.set_index("regime").loc[list(REGIMES), "effective_observations"]


def macro_panels(settings, spec):
    keys = tuple(spec["features"])
    meta = load_json(MACRO_META)["specifications"]
    sources = load_json(MACRO_SOURCE)
    if set(keys) != set(MACRO_LABELS) or set(keys) != set(meta):
        raise DataError("최종 HMM 입력과 거시경제 메타데이터 불일치")
    cols = ("date", *keys)
    cutoff = settings["data_cutoff"]
    feature = load_table(MACRO_INPUT, columns=cols, date_filter="date", end=cutoff, numeric=keys).sort_values("date")
    raw = load_table(RAW_MACRO, columns=cols, date_filter="date", end=cutoff, numeric=keys).sort_values("date")
    require_cutoff(feature, "date", cutoff)
    if not feature["date"].is_unique or not raw["date"].is_unique:
        raise DataError("거시경제 패널 관측월 중복")
    return raw, feature, meta, sources


def macro_snapshot(key, frame, lag=0):
    rows = frame.loc[frame[key].notna(), ["date", key]].tail(2)
    if rows.empty:
        return {"date": pd.NaT, "observation": pd.NaT, "value": np.nan, "delta": np.nan}
    date = rows["date"].iloc[-1]
    observation = (date.to_period("M") - lag).to_timestamp("M")
    return {"date": date, "observation": observation, "value": float(rows[key].iloc[-1]),
            "delta": float(rows[key].diff().iloc[-1])}


def macro_source(key, sources):
    if key == "term_spread":
        return f'{sources["bond_yield_10y"]["source"]} · 국고채 10년–3년'
    source = sources[key]
    return f'{source["source"]} · {source.get("stat_code", source.get("series_id"))}'


def factor_allocation(settings, active, start=None):
    spec = load_json(WEIGHT_SPEC)
    prior = np.asarray(spec["weight_matrix"], dtype=float)
    if (spec["regime_order"] != list(REGIMES) or [g.replace("_", " ") for g in spec["factor_group_order"]]
            != [g.replace(" & ", " ") for g in GROUPS] or prior.shape != (3, 8)
            or not np.isfinite(prior).all() or (prior < 0).any() or not np.allclose(prior.sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise DataError("국면별 기준 팩터 가중치 불일치")
    relative = tuple("relative_" + key for key in WEIGHTS)
    frame = catalog_table(settings["catalog"], "factor_weights", columns=("date", *PROBS, *WEIGHTS, *relative),
                          date_filter="date", start=start, end=settings["data_cutoff"]).sort_values("date")
    require_cutoff(frame, "date", settings["data_cutoff"])
    values = frame[list(WEIGHTS)].to_numpy(dtype=float)
    multiples = frame[list(relative)].to_numpy(dtype=float)
    if (not frame["date"].is_unique or not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)
            or not np.allclose(values, frame[list(PROBS)].to_numpy(dtype=float) @ prior, atol=1e-7, rtol=0)
            or not np.allclose(multiples, values * len(GROUPS), atol=1e-7, rtol=1e-6)
            or not np.allclose(values[-1], active[list(WEIGHTS)].to_numpy(dtype=float), atol=1e-7, rtol=0)):
        raise DataError("저장 동적 가중치·상대 배율·기준 행렬 불일치")
    return frame, prior
