"""Service settings derived from the frozen Windows handoff."""
from pathlib import Path

from .data_loader import DataError, load_json

ROOT = Path(__file__).resolve().parents[1]
SERVICE_NAME = "REGIME AI"
SUBTITLE = "Regime-Adaptive Quant Investment Platform"
HANDOFF = "results/local_verification/cell80f/streamlit_handoff_config.json"
MASTER = "checkpoints/local_master_checkpoint.json"

FORWARD_PLAN = {
    "status": "시장 데이터 업데이트 대기",
    "signal_date": "2026-11-30",
    "model": "T01",
    "entry": "2026-12-01 시가",
    "end": "2026-12-10 종가",
    "planned_trading_days": 8,
    "initial_capital_krw": 100_000_000,
    "equal_weight": 0.05,
    "mvo_source": "results/portfolio_optimization/portfolio_weights.parquet",
    "interim_rebalances": 0,
    "comparisons": ("AI Equal Weight Net", "AI MVO Net", "KOSPI200", "KOSDAQ150", "KOSPI200·KOSDAQ150 50:50"),
}


def service_settings():
    handoff = load_json(HANDOFF)
    master = load_json(MASTER)
    model = load_json(handoff["model_config_path"])
    catalog = load_json(handoff["catalog_path"])
    cutoff = handoff["data_cutoff"]
    snapshot = handoff["historic_snapshot"]
    walk = handoff["oos_walk_forward"]
    period = master["performance"]["period"]
    if (cutoff != catalog["historical_cutoff"] or cutoff != snapshot["signal_date"]
            or cutoff != period[-1] or snapshot["trial"] != model["selected_trial"]
            or walk["last_signal_date"] >= cutoff or walk["performance_end_date"] != cutoff):
        raise DataError("모델, 서비스 기준일 또는 OOS 기간의 인계 설정이 일치하지 않습니다.")
    return {
        **handoff,
        "pages": [*handoff["pages"], {"name": "Forward Performance", "table_ids": []}],
        "catalog": catalog["tables"],
        "model": model,
        "oos_period": period,
        "portfolio_rules": master["strategy"]["frozen_cell74_configuration"],
        "risk_estimator": master["strategy"]["covariance_estimator"],
        "forward_plan": FORWARD_PLAN,
    }
