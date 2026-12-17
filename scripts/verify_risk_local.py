"""Reproduce Cell 71 risk estimates for the frozen T01 Top20."""

import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RISK = ROOT / "results/risk_estimation"
LOCAL = ROOT / "results/local_verification"
OUTPUT = LOCAL / "cell80b"
DATE = pd.Timestamp("2026-11-30")
ATOL = 1e-10
RATIO_ATOL = 1e-8
RTOL = 1e-6
FILES = (
    "local_return_panel.parquet", "local_risk_arrays.npz", "covariance_comparison.csv",
    "risk_metric_comparison.csv", "validation_summary.json", "environment_summary.json",
    "cell80a_acceptance_note.json",
)

sys.path.insert(0, str(ROOT))
from src.risk_estimation import build_return_panel, estimate_ledoit_wolf


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(checks, name, condition, required=False):
    checks[name] = "PASS" if condition else "FAIL"
    print(f"[{checks[name]}] {name}", flush=True)
    if required and not condition:
        raise ValueError(name)


def integrity(checks, name, required=False):
    run = subprocess.run([sys.executable, "-B", str(ROOT / "verify_project.py")],
                         cwd=ROOT, capture_output=True, text=True)
    print(run.stdout, end="", flush=True)
    if run.stderr:
        print(run.stderr, file=sys.stderr, end="")
    check(checks, name, run.returncode == 0 and "Verified files: 804/804" in run.stdout, required)


def compare(checks, name, actual, reference, source, atol=ATOL):
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != reference.shape:
        raise ValueError(f"{name}: shape mismatch {actual.shape} vs {reference.shape}")
    error = np.abs(actual - reference)
    same = np.allclose(actual, reference, atol=atol, rtol=RTOL)
    check(checks, name, same)
    return {
        "item": name, "reference_source": source, "element_count": actual.size,
        "colab": float(reference) if reference.ndim == 0 else None,
        "windows": float(actual) if actual.ndim == 0 else None,
        "max_absolute_error": float(error.max()), "mean_absolute_error": float(error.mean()),
        "atol": atol, "rtol": RTOL, "status": checks[name],
    }


def load_top20(checks, checkpoint, frozen, acceptance):
    a = read_json(LOCAL / "cell80a/validation_summary.json")
    ranking = pd.read_parquet(ROOT / "results/stock_ranking/latest_top20_stocks.parquet")
    ranking = ranking.sort_values("ai_rank")
    comparison = pd.read_csv(LOCAL / "cell80a/top20_comparison.csv",
                             dtype={"ticker_colab": str, "ticker_windows": str}, parse_dates=["date"])
    tickers = ranking["ticker"].tolist()
    check(checks, "frozen_top20_signal_and_codes", ranking["date"].eq(DATE).all()
          and ranking["model_trial"].eq("T01").all()
          and ranking["ai_rank"].tolist() == list(range(1, 21))
          and ranking["ticker"].is_unique
          and ranking["ticker"].str.fullmatch(r"[0-9A-Z]{6}", na=False).all(), True)
    check(checks, "cell80a_preserved_fail_and_exact_top20",
          (a["checks_passed"], a["checks_total"], a["overall"]) == (25, 27, "FAIL")
          and a["checks"]["prediction_reproduction_allclose"] == "FAIL"
          and a["checks"]["all_351_ordinal_ranks"] == "FAIL"
          and a["checks"]["top20_membership"] == a["checks"]["top20_order"] == "PASS"
          and a["top20_membership_matches"] == a["top20_order_matches"] == 20
          and comparison["date"].eq(DATE).all()
          and comparison["rank"].tolist() == list(range(1, 21))
          and comparison["ticker_colab"].tolist() == comparison["ticker_windows"].tolist() == tickers, True)
    stored = frozen["tickers"].tolist()
    check(checks, "cell71_ticker_axes_and_signal",
          stored == checkpoint["tickers"] and len(stored) == len(set(stored)) == 20
          and set(stored) == set(tickers)
          and pd.Timestamp(frozen["signal_date"].item()) == pd.Timestamp(checkpoint["signal_date"]) == DATE
          and checkpoint["selected_trial"] == "T01", True)
    acceptance.update({
        "cell": "80-A", "checks_passed": a["checks_passed"], "checks_total": a["checks_total"],
        "strict_reproduction": a["overall"], "prediction_reproduction": "FAIL",
        "full_ranking_reproduction": "FAIL", "top20_reproduction": "PASS",
        "top20_membership_matches": 20, "top20_order_matches": 20,
        "conditional_approval": True, "approved_scope": "Cell 80-B only",
        "basis": "User approved follow-up after integrity, CPU execution, and exact Top20 verification.",
    })
    return tickers, [stored.index(ticker) for ticker in tickers]


def return_panel(checks, tickers, config, checkpoint):
    lookback = config["lookback_trading_days"]
    calendar = pd.read_parquet(ROOT / "data/processed/trading_calendar.parquet", columns=["date"])
    eligible = calendar.loc[calendar["date"].le(DATE), "date"]
    dates = pd.DatetimeIndex(eligible.tail(lookback + 1))
    market = pd.read_parquet(ROOT / "data/raw/market_index/market_index.parquet",
                             columns=["date", "index_name"],
                             filters=[("index_name", "==", "KOSPI200"), ("date", "<=", DATE)])
    market_dates = pd.DatetimeIndex(market["date"].dropna().unique()).sort_values()
    check(checks, "253_trading_dates_match_cell71_kospi200",
          eligible.is_unique and eligible.is_monotonic_increasing and len(dates) == 253
          and dates[-1] == DATE and dates.equals(market_dates[-253:]), True)
    cols = ["date", "ticker", "open", "close", "adj_close", "volume", "trading_value"]
    raw = pd.read_parquet(ROOT / "data/raw/stock_price/stock_price.parquet", columns=cols,
                          filters=[("date", ">=", dates[0]), ("date", "<=", DATE),
                                   ("ticker", "in", tickers)])
    check(checks, "price_window_no_future_and_unique",
          len(raw) == len(dates) * len(tickers) and raw["date"].isin(dates).all()
          and raw["ticker"].isin(tickers).all() and not raw.duplicated(["date", "ticker"]).any(), True)
    panel, prices, tradable = build_return_panel(raw, dates, tickers, DATE, lookback=lookback)
    expected = prices.where(tradable).div(prices.where(tradable).shift(1)).sub(1).iloc[1:]
    check(checks, "adjusted_close_arithmetic_no_imputation",
          expected.equals(panel) and panel.shape == (252, 20) and prices.shape == (253, 20)
          and panel.index.equals(dates[1:]) and panel.columns.tolist() == tickers
          and all(dtype == np.float64 for dtype in panel.dtypes), True)
    price_values = raw[cols[2:]].to_numpy(dtype=np.float64)
    valid = raw.assign(valid=(np.isfinite(price_values) & (price_values > 0)).all(axis=1))
    valid = valid.pivot(index="date", columns="ticker", values="valid").reindex_like(tradable)
    check(checks, "tradability_and_both_return_endpoints",
          valid.equals(tradable)
          and panel.notna().equals((tradable & tradable.shift(1, fill_value=False)).iloc[1:])
          and (panel.stack() > -1).all(), True)
    elapsed_start = perf_counter()
    risk = estimate_ledoit_wolf(panel, min_observations=config["minimum_complete_observations"],
                                horizon=config["prediction_horizon"], annual_days=config["annual_trading_days"])
    estimate_seconds = perf_counter() - elapsed_start
    check(checks, "complete_case_252_of_252", risk["n_observations"] == checkpoint["complete_observations"] == 252
          and risk["complete_returns"].equals(panel.dropna(how="any")), True)
    return panel, risk, prices, tradable, estimate_seconds


def assess(checks, config, panel, risk, tickers, axes, frozen, saved, checkpoint):
    arrays = {"tickers": np.asarray(tickers, dtype="U6"), "signal_date": np.asarray(DATE.date().isoformat()),
              "shrinkage": np.asarray(risk["shrinkage"]), "equal_weights": np.full(20, 1 / 20, dtype=np.float64)}
    matrices, metrics = [], []
    stock = pd.read_parquet(RISK / "stock_risk_summary.parquet").set_index("ticker", verify_integrity=True).loc[tickers]
    check(checks, "stock_risk_coverage_matches",
          stock["date"].eq(DATE).all()
          and np.array_equal(stock["valid_return_count"], panel.notna().sum())
          and np.array_equal(stock["missing_return_count"], panel.isna().sum())
          and np.array_equal(stock["valid_return_ratio"], panel.notna().mean()), True)
    for name, actual in [("historical_return_panel", panel), ("complete_return_panel", risk["complete_returns"])]:
        ref = pd.read_parquet(RISK / f"{name}.parquet").set_index("date").loc[:, tickers]
        check(checks, f"{name}_dates", actual.index.equals(ref.index), True)
        metrics.append(compare(checks, name, actual, ref, f"{name}.parquet"))
    w = arrays["equal_weights"]
    metrics.append(compare(checks, "equal_weights", w, frozen["equal_weights"][axes], "NPZ"))
    metrics.append(compare(checks, "shrinkage_npz", risk["shrinkage"], frozen["shrinkage"], "NPZ"))
    for src, ref in [("checkpoint_cell71.json", checkpoint), ("risk_estimation_summary.json", saved)]:
        metrics.append(compare(checks, f"shrinkage_{src}", risk["shrinkage"], ref["shrinkage"], src))
    stock_source = "stock_risk_summary.parquet"
    metrics.append(compare(checks, "stock_mean_daily_returns", risk["complete_returns"].mean(),
                           stock["historical_mean_daily_return"], stock_source))
    for est in ("sample", "lw"):
        for period, key in [("daily", "daily"), ("20d", "horizon"), ("annual", "annual")]:
            name = f"{est}_cov_{period}"
            arrays[name] = risk[f"{est}_cov_{key}"]
            metrics.append(compare(checks, f"stock_{est}_{period}_volatility",
                                   np.sqrt(np.diag(arrays[name])), stock[f"{est}_{period}_volatility"], stock_source))
        corr_name = f"{est}_correlation"
        arrays[corr_name] = risk[corr_name]
        cov = arrays[f"{est}_cov_daily"]
        original = frozen[f"{est}_cov_daily"][np.ix_(axes, axes)]
        for name in (f"{est}_cov_daily", f"{est}_cov_20d", f"{est}_cov_annual", corr_name):
            a, b = arrays[name], frozen[name][np.ix_(axes, axes)]
            check(checks, f"{name}_float64_shape_finite",
                  a.shape == b.shape == (20, 20) and a.dtype == b.dtype == np.float64
                  and np.isfinite(a).all() and np.isfinite(b).all(), True)
            matrices.append(compare(checks, name, a, b, "NPZ"))
            check(checks, f"{name}_symmetric", np.allclose(a, a.T, atol=ATOL, rtol=0))
        check(checks, f"{est}_correlation_bounds_and_diagonal",
              np.all(np.abs(arrays[corr_name]) <= 1) and np.all(np.diag(arrays[corr_name]) == 1))
        eig = np.linalg.eigvalsh(cov)
        arrays[f"{est}_eigenvalues_daily"] = eig
        check(checks, f"{est}_positive_definite", eig.min() > 0 and np.linalg.matrix_rank(cov) == 20)
        metrics.append(compare(checks, f"{est}_eigenvalues_daily", eig, np.linalg.eigvalsh(original), "NPZ"))
        daily_vol = np.sqrt(w @ cov @ w)
        annual_vol = daily_vol * np.sqrt(config["annual_trading_days"])
        values = {
            f"{est}_minimum_eigenvalue": (eig.min(), ATOL),
            f"{est}_condition_number": (np.linalg.cond(cov), RATIO_ATOL),
            f"equal_weight_{est}_20d_volatility": (daily_vol * np.sqrt(config["prediction_horizon"]), ATOL),
            f"equal_weight_{est}_annual_volatility": (annual_vol, ATOL),
            f"{est}_diversification_ratio": (w @ np.sqrt(np.diag(arrays[f"{est}_cov_annual"])) / annual_vol,
                                             RATIO_ATOL),
        }
        for name, (value, atol) in values.items():
            metrics.append(compare(checks, name, value, saved[name], "risk_estimation_summary.json", atol))
        ref_w = frozen["equal_weights"][axes]
        metrics.append(compare(checks, f"equal_weight_{est}_daily_volatility", daily_vol,
                               np.sqrt(ref_w @ original @ ref_w), "NPZ"))
    return arrays, matrices, metrics


def main():
    if any((OUTPUT / name).exists() for name in FILES):
        raise FileExistsError(f"Existing Cell 80-B output in {OUTPUT}")
    start = perf_counter()
    checks, acceptance = {}, {}
    prior_hashes = {p: sha256(p) for p in sorted((LOCAL / "cell80a").iterdir()) if p.is_file()}
    integrity(checks, "project_integrity_before", True)
    try:
        config = read_json(RISK / "risk_estimation_config.json")
        saved = read_json(RISK / "risk_estimation_summary.json")
        checkpoint = read_json(ROOT / "checkpoints/checkpoint_cell71.json")
        check(checks, "cell71_configuration", all(config.get(k) == v for k, v in {
            "estimator": "LedoitWolf", "lookback_trading_days": 252, "minimum_complete_observations": 200,
            "prediction_horizon": 20, "annual_trading_days": 252, "return_type": "simple_adjusted_close_return",
            "missing_data_policy": "complete_case_no_forward_fill", "covariance_scaling": "linear_time_scaling",
            "suspended_stock_policy": "exclude_nontradable_return_pairs", "top_k": 20,
            "assume_centered": False,
        }.items()), True)
        relative_paths = {
            "risk_module": ROOT / "src/risk_estimation.py",
            "top20_stocks": ROOT / "results/stock_ranking/latest_top20_stocks.parquet",
            "risk_arrays": RISK / "portfolio_risk_arrays.npz",
            "risk_config": RISK / "risk_estimation_config.json",
            "risk_summary": RISK / "risk_estimation_summary.json",
            "stock_risk_summary": RISK / "stock_risk_summary.parquet",
            "complete_return_panel": RISK / "complete_return_panel.parquet",
        }
        check(checks, "cell71_critical_hashes", all(
            sha256(path) == checkpoint["critical_file_hashes"][key] for key, path in relative_paths.items()), True)
        with np.load(relative_paths["risk_arrays"], allow_pickle=False) as file:
            frozen = {name: file[name] for name in file.files}
        tickers, axes = load_top20(checks, checkpoint, frozen, acceptance)
        panel, risk, prices, tradable, estimate_seconds = return_panel(checks, tickers, config, checkpoint)
        arrays, matrices, metrics = assess(checks, config, panel, risk, tickers, axes, frozen, saved, checkpoint)
    finally:
        integrity(checks, "project_integrity_after")
        check(checks, "cell80a_files_unchanged", prior_hashes == {
            p: sha256(p) for p in sorted((LOCAL / "cell80a").iterdir()) if p.is_file()})

    passed = sum(status == "PASS" for status in checks.values())
    summary = {
        "cell": "80-B", "signal_date": DATE.date().isoformat(), "trial": "T01", "tickers": tickers,
        "cell71_axis_reordered": axes != list(range(20)), "config": config,
        "price_observations": len(prices), "price_start": prices.index[0].date().isoformat(),
        "return_observations": len(panel), "return_start": panel.index[0].date().isoformat(),
        "complete_observations": risk["n_observations"],
        "tradable_price_endpoints_by_ticker": {key: int(val) for key, val in tradable.sum().items()},
        "covariance_shape": [20, 20], "covariance_dtype": "float64", "sample_covariance_ddof": 0,
        "estimation_seconds": estimate_seconds, "verification_seconds_before_output": perf_counter() - start,
        "checks": checks, "checks_passed": passed, "checks_total": len(checks),
        "overall": "PASS" if passed == len(checks) else "FAIL",
    }
    environment = {
        "platform": platform.platform(), "python": platform.python_version(), "python_executable": sys.executable,
        "project_root": str(ROOT), "device": "CPU", "covariance_dtype": "float64",
        "packages": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn")},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / FILES[0]).open("xb") as stream:
        panel.to_parquet(stream)
    with (OUTPUT / FILES[1]).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    for name, records in [(FILES[2], matrices), (FILES[3], metrics)]:
        pd.DataFrame(records).to_csv(OUTPUT / name, index=False, mode="x")
    for name, document in zip(FILES[4:], (summary, environment, acceptance), strict=True):
        with (OUTPUT / name).open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"{summary['overall']}: {passed}/{len(checks)} checks")
    return 0 if summary["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
