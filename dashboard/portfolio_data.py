"""Frozen portfolio artifacts and read-only display calculations."""
from math import isfinite
import re

import numpy as np
import pandas as pd

from . import stock_selection_data as sd
from .data_loader import DataError, catalog_table, load_json, load_npz, load_table

PORT = "results/portfolio_optimization"
RISK = "results/risk_estimation"
RISK_ARRAYS = f"{RISK}/portfolio_risk_arrays.npz"
WEIGHTS = {"Equal Weight": "equal_weight", "Alpha Weighted": "alpha_weight",
           "Minimum Variance": "minimum_variance_weight", "Mean Variance": "optimal_weight"}
LIVE = {"AI Equal Weight": "Equal Weight", "AI MVO": "Mean Variance"}
OOS = ("AI_Equal_Weight_Net", "AI_MVO_Net")
UNITS = {"Daily": "daily", "20D": "20d", "Annual": "annual"}
MU = "calibrated_expected_return_20d"
IDENTITY = ("date", "ai_rank", "ticker", "name", "market", "sector", sd.FORECAST, "alpha_score")
CAPITAL = 100_000_000


def portfolio_table(stem, **kwargs):
    return load_table(f"{PORT}/{stem}.csv", **kwargs)


def portfolio_json(stem):
    return load_json(f"{PORT}/{stem}.json")


def snapshot(settings):
    day = settings["data_cutoff"]
    args = {"date_filter": "date", "start": day, "end": day}
    top = load_table(f"{sd.RANK}/latest_top20_stocks.parquet", columns=IDENTITY, **args).sort_values("ai_rank").reset_index(drop=True)
    data = catalog_table(settings["catalog"], "portfolio_snapshot",
                         columns=(*IDENTITY, MU, *WEIGHTS.values(), "is_active_position"), **args)
    data = data.sort_values("ai_rank").reset_index(drop=True)
    cfg = portfolio_json("portfolio_optimization_config")
    if (len(data) != cfg["top_k"] or not data["ticker"].is_unique
            or not np.array_equal(data["ai_rank"], np.arange(1, len(data) + 1))
            or not data[list(IDENTITY)].equals(top)
            or not np.isfinite(data[[MU, *WEIGHTS.values()]]).all().all()):
        raise DataError("저장 Top20과 목표 비중 스냅샷을 대조하지 못했습니다.")
    return data, cfg


def strategy_stats():
    return portfolio_table("portfolio_comparison", required=("portfolio", "expected_return_20d", "volatility_20d",
                           "annualized_volatility", "active_positions", "maximum_weight", "effective_number_of_stocks")
                           ).set_index("portfolio").loc[list(WEIGHTS)]


def sector_data(positions, tolerance):
    saved = portfolio_table("sector_allocation", required=("sector", "candidate_count", "active_count", *WEIGHTS.values()))
    saved = saved.set_index("sector")
    grouped = positions.groupby("sector")
    check = grouped[list(WEIGHTS.values())].sum().reindex(saved.index)
    active = positions["optimal_weight"].gt(tolerance).groupby(positions["sector"]).sum()
    if (not np.allclose(check, saved[list(WEIGHTS.values())], atol=1e-12, rtol=0)
            or not grouped.size().reindex(saved.index).eq(saved["candidate_count"]).all()
            or not active.reindex(saved.index).eq(saved["active_count"]).all()):
        raise DataError("저장 섹터 배분과 종목별 비중이 일치하지 않습니다.")
    return saved.assign(candidate_share=saved["candidate_count"] / len(positions),
                        mvo_minus_equal=saved["optimal_weight"] - saved["equal_weight"])


def concentration(positions, sectors, tolerance):
    rows = []
    for key, col in WEIGHTS.items():
        w = positions[col].to_numpy()
        hhi = float(w @ w)
        rows.append({"portfolio": key, "active_holdings": int((w > tolerance).sum()), "max_stock_weight": w.max(),
                     "max_sector_weight": sectors[col].max(), "hhi": hhi, "effective_holdings": 1 / hhi})
    return pd.DataFrame(rows).set_index("portfolio")


def capital_amounts(positions, strategy, amount):
    if not isinstance(amount, (float, int, np.number)) or isinstance(amount, (bool, np.bool_)) \
            or not isfinite(amount) or amount <= 0:
        raise DataError("투자 원금은 0보다 큰 유한한 원화 금액이어야 합니다.")
    weights = positions[WEIGHTS[strategy]].astype(float)
    return (float(amount) * weights).rename("target_krw")


def parse_capital(text):
    text = text.strip()
    if "," in text and not re.fullmatch(r"[0-9]{1,3}(,[0-9]{3})+(\.[0-9]+)?", text):
        raise ValueError("잘못된 천 단위 구분입니다.")
    return float(text.replace(",", ""))


def allocation_export(positions, strategy, amount):
    result = positions[[*IDENTITY, MU, *WEIGHTS.values()]].copy()
    result["portfolio"] = strategy
    result["capital_krw"] = amount
    result["target_weight"] = positions[WEIGHTS[strategy]]
    result["target_krw"] = capital_amounts(positions, strategy, amount)
    return result


def risk_context():
    return (load_json(f"{RISK}/risk_estimation_config.json"), load_json(f"{RISK}/risk_estimation_summary.json"))


def risk_matrices(positions, cutoff, unit):
    suffix = UNITS[unit]
    keys = ("tickers", "signal_date", "shrinkage", f"sample_cov_{suffix}", f"lw_cov_{suffix}",
            "sample_correlation", "lw_correlation")
    result = load_npz(RISK_ARRAYS, keys=keys)
    n = len(positions)
    if (list(result["tickers"]) != positions["ticker"].tolist() or str(result["signal_date"]) != cutoff
            or any(result[k].shape != (n, n) or not np.isfinite(result[k]).all() for k in keys[3:])):
        raise DataError("저장 위험 행렬의 신호일·종목 순서·스키마를 검증하지 못했습니다.")
    return result


def covariance_stats(matrix):
    eigen = np.linalg.eigvalsh(matrix)
    bound = np.finfo(matrix.dtype).eps * len(matrix) * np.max(np.abs(eigen))
    return {"minimum_eigenvalue": float(eigen.min()), "maximum_eigenvalue": float(eigen.max()),
            "condition_number": float(np.linalg.cond(matrix)),
            "symmetric": bool(np.allclose(matrix, matrix.T, atol=1e-13, rtol=0)),
            "positive_semidefinite": bool(eigen.min() >= -bound)}


def stock_risk(positions, cutoff):
    keys = ("date", "ticker", "ai_rank", "name", "valid_return_count", "missing_return_count",
            "sample_daily_volatility", "lw_daily_volatility", "sample_20d_volatility", "lw_20d_volatility",
            "sample_annual_volatility", "lw_annual_volatility", "risk_contribution_ratio")
    result = load_table(f"{RISK}/stock_risk_summary.parquet", columns=keys, date_filter="date",
                        start=cutoff, end=cutoff).sort_values("ai_rank").reset_index(drop=True)
    if result["ticker"].tolist() != positions["ticker"].tolist():
        raise DataError("종목 위험 요약에서 종목 순서를 대조하지 못했습니다.")
    return result


def contributions(positions, covariance):
    output = []
    for name, strategy in LIVE.items():
        w = positions[WEIGHTS[strategy]].to_numpy(dtype=float)
        product = covariance @ w
        vol = float(np.sqrt(w @ product))
        if not np.isfinite(vol) or vol <= 0:
            raise DataError("저장 자료에서 포트폴리오 변동성을 확인하지 못했습니다.")
        marginal = product / vol
        component = w * marginal
        output.append(positions[["ai_rank", "ticker", "name"]].assign(portfolio=name, weight=w, volatility=vol,
                      mrc=marginal, crc=component, risk_share=component / vol))
    return pd.concat(output, ignore_index=True)


def calibration():
    return portfolio_json("expected_return_calibration")


def legacy_alpha():
    return load_json("results/local_verification/cell80c/alpha_score_audit.json")


def oos_comparison(settings):
    fields = ("strategy", "start_date", "end_date", "comparison_period", "initial_nav", "total_return", "cagr",
              "annualized_volatility", "sharpe_ratio", "maximum_drawdown")
    # Documented strategy identifiers are unique in this compact saved summary.
    data = catalog_table(settings["catalog"], "performance_full", columns=fields, dates=("start_date", "end_date"))
    data = data.set_index("strategy", verify_integrity=True).loc[list(OOS)]
    start, end = map(pd.Timestamp, settings["oos_period"])
    if (not data["comparison_period"].eq("Full_OOS").all() or not data["start_date"].eq(start).all()
            or not data["end_date"].eq(end).all()):
        raise DataError("저장 OOS 성과 기간이 일치하지 않습니다.")
    return data
