"""Read-only, version-pinned views over approved research artifacts."""
from pathlib import PurePosixPath

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

from .data_loader import DataError, load_json, project_path

SOURCES = {
    "integrated": ("results/integrated_strategy/cell90_v3", "checkpoints/cell90_checkpoint_v3.json"),
    "history": ("results/historical_portfolio/cell88a_v2", "checkpoints/cell88a_checkpoint_v2.json"),
    "ranking": ("results/live_inference/20261130_q4/integration_v3", "checkpoints/cell84c_checkpoint_v3.json"),
    "coverage": ("results/live_inference/20261214/integration_v2", "checkpoints/cell84b_checkpoint_v2.json"),
    "benchmarks": ("results/benchmark_comparison/cell85d_v2", "checkpoints/cell85d_checkpoint_v2.json"),
    "hysteresis": ("results/hysteresis/cell86_v2", "checkpoints/cell86_checkpoint_v2.json"),
    "loyalty": ("results/loyalty/cell87", "checkpoints/cell87_checkpoint.json"),
    "hrp": ("results/hrp/cell88", "checkpoints/cell88_checkpoint.json"),
}
TABLES = {
    "registry": ("integrated", "02_strategy_registry.csv"),
    "performance": ("integrated", "14_performance_summary.csv"),
    "matrix": ("integrated", "15_strategy_matrix.csv"),
    "effects": ("integrated", "18_interaction_difference.csv"),
    "nav": ("integrated", "10_daily_nav.parquet"),
    "monthly": ("integrated", "24_monthly_performance.csv"),
    "yearly": ("integrated", "25_yearly_performance.csv"),
    "turnover": ("integrated", "20_turnover_comparison.csv"),
    "costs": ("integrated", "21_transaction_cost_comparison.csv"),
    "stability": ("integrated", "22_holding_stability_summary.csv"),
    "risk": ("integrated", "23_risk_diversification_summary.csv"),
    "pareto": ("integrated", "26_pareto_comparison.csv"),
    "latest": ("integrated", "27_latest_portfolio_cases.parquet"),
    "benchmark_comparison": ("integrated", "19_benchmark_comparison.csv"),
    "benchmark_metrics": ("benchmarks", "11_benchmark_performance_summary.csv"),
    "ranking": ("ranking", "08_four_way_inference_panel.parquet"),
    "overlap": ("ranking", "09_top20_overlap_matrix.csv"),
    "correlation": ("ranking", "10_rank_correlation_matrix.csv"),
    "common": ("ranking", "11_common_universe_comparison.csv"),
    "distribution": ("ranking", "13_prediction_distribution_summary.csv"),
    "coverage": ("coverage", "11_universe_coverage.csv"),
    "hysteresis": ("hysteresis", "13_threshold_sensitivity.csv"),
    "loyalty": ("loyalty", "13_bonus_sensitivity.csv"),
    "hrp_metrics": ("hrp", "12_performance_summary.csv"),
    "hrp_weights": ("hrp", "03_monthly_portfolio_weights.parquet"),
    "hrp_risk": ("hrp", "15_risk_diversification_summary.csv"),
    "hrp_latest": ("hrp", "19_latest_portfolio_comparison.csv"),
    "projection": ("hrp", "07_constraint_projection_audit.csv"),
    "clusters": ("hrp", "05_hierarchical_cluster_audit.parquet"),
}
HISTORY = {
    "target": "05_monthly_target_weights.parquet",
    "snapshots": "06_actual_holding_snapshots.parquet",
    "transitions": "08_monthly_portfolio_transitions.parquet",
    "ledger": "09_trade_ledger_normalized.parquet",
    "episodes": "10_holding_episode_summary.parquet",
    "period": "11_stock_holding_period_returns.parquet",
    "daily_attribution": "12_daily_stock_attribution.parquet",
    "month_attribution": "13_monthly_stock_attribution.parquet",
    "total_attribution": "14_total_stock_attribution.csv",
    "reconciliation": "15_attribution_reconciliation.csv",
    "sector": "16_monthly_sector_allocation.parquet",
    "heatmap": "19_holding_heatmap_data.parquet",
    "month_summary": "21_monthly_portfolio_summary.csv",
    "monthly_cost": "24_monthly_trade_cost_summary.csv",
}


def approved_path(source, filename):
    base, checkpoint = SOURCES[source]
    doc = load_json(checkpoint)
    if doc.get("output") != base or filename not in doc.get("files", {}):
        raise DataError("승인된 자료 목록에서 요청한 항목을 찾을 수 없습니다.")
    return project_path(str(PurePosixPath(base, filename)))


def feature_summary():
    return load_json(SOURCES["integrated"][1])


@st.cache_data(show_spinner=False, max_entries=96)
def _read(source, filename, stamp, columns, filters):
    path = approved_path(source, filename)
    if path.suffix == ".parquet":
        schema = pq.read_schema(path)
        predicates = [(key, "=", pd.Timestamp(value) if pa.types.is_timestamp(schema.field(key).type) else value)
                      for key, value in filters]
        frame = pq.read_table(path, columns=list(columns) or None, filters=predicates or None).to_pandas()
    else:
        selected = list(dict.fromkeys([*columns, *(key for key, _ in filters)])) if columns else None
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"ticker": "string"},
                            float_precision="round_trip", usecols=selected)

    if "ticker" in frame:
        frame["ticker"] = frame["ticker"].astype("string")
        valid = frame.ticker.isna() | frame.ticker.str.fullmatch("[A-Z0-9]{6}") | frame.ticker.isin(["CASH", "PENDING_ENTITLEMENT"])
        if not valid.all():
            raise DataError("승인 자료에 유효하지 않은 종목코드가 있습니다.")
    for key in ("date", "signal_date", "execution_date", "trade_date", "snapshot_date", "start_date", "end_date"):
        if key in frame:
            frame[key] = pd.to_datetime(frame[key], format="ISO8601", errors="raise").dt.strftime("%Y-%m-%d")
    if path.suffix == ".csv":
        for key, value in filters:
            frame = frame.loc[frame[key].eq(value)]
        if columns:
            frame = frame[list(columns)]
    return frame.reset_index(drop=True)


def artifact(source, filename, *, columns=(), **filters):
    path = approved_path(source, filename)
    stat = path.stat()
    try:
        return _read(source, filename, (stat.st_size, stat.st_mtime_ns), tuple(columns), tuple(sorted(filters.items())))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise DataError("승인 자료의 스키마 또는 조회 조건을 확인해 주세요.") from error


def table(key, *, columns=(), **filters):
    return artifact(*TABLES[key], columns=columns, **filters)


def history(key, strategy, cost, *, columns=(), **filters):
    primary = strategy in set(table("registry").strategy_id)
    filename = ("historical_portfolio/" if primary else "") + HISTORY[key]
    return artifact("integrated" if primary else "history", filename, columns=columns,
                    strategy_id=strategy, cost_basis=cost, **filters)


def filter_stocks(frame, query="", market=(), sector=(), name="stock_name"):
    found = pd.Series(True, index=frame.index)
    if query and query.strip():
        find = query.strip()
        found &= (frame[name].astype("string").str.contains(find, case=False, regex=False, na=False)
                  | frame.ticker.str.contains(find, case=False, regex=False, na=False))
    if market:
        found &= frame.market.isin(market)
    if sector:
        found &= frame.sector.isin(sector)
    return frame.loc[found]


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")
