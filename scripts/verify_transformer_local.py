"""Reproduce the frozen 2026-11-30 T01 ranking on Windows CPU."""

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "data/processed/sequences"
RANKINGS = ROOT / "results/stock_ranking"
MODEL = ROOT / "models/transformer/final_model"
OUTPUT = ROOT / "results/local_verification/cell80a"
OUTPUT_NAMES = (
    "local_predictions.parquet", "prediction_comparison.csv",
    "top20_comparison.csv", "validation_summary.json", "environment_summary.json",
)
DATE = pd.Timestamp("2026-11-30")
ATOL = 1e-6
RTOL = 1e-4
SEED = 42
BATCH_SIZE = 256
KEYS = ["date", "ticker"]
SIGNAL_COUNT = 351
TOP_K = 20
CHECKS = {}

sys.path.insert(0, str(ROOT))
from src.transformer_dataset import TransformerInferenceDataset, create_dataloader_63
from src.transformer_model import RegimeAdaptiveTransformer


def check(name, condition, required=True):
    CHECKS[name] = "PASS" if condition else "FAIL"
    print(f"[{CHECKS[name]}] {name}", flush=True)
    if required and not condition:
        raise ValueError(f"Validation failed: {name}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_integrity(name, required=True):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "verify_project.py")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    check(name, result.returncode == 0 and "Verified files: 804/804" in result.stdout, required)


def read_inputs():
    model_config = read_json(MODEL / "final_model_config.json")
    sequence_config = read_json(SEQUENCES / "sequence_config.json")
    schema = read_json(ROOT / "data_schema.json")
    manifest = read_json(ROOT / "project_manifest.json")
    model_path = MODEL / "transformer_final_model.pt"
    with model_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest_record, = [
        row for row in manifest["files"]
        if row["relative_path"] == model_path.relative_to(ROOT).as_posix()
    ]
    check("model_sha256", digest == model_config["final_model_sha256"] == manifest_record["sha256"])
    kwargs = model_config["model_kwargs"]
    check("frozen_t01_config", kwargs == {
        "input_dim": 52, "d_model": 64, "nhead": 4, "num_layers": 2,
        "dim_feedforward": 128, "dropout": 0.1, "max_seq_len": 60,
        "head_hidden_dim": 32, "output_dim": 1,
    } and model_config["selected_trial"] == "T01"
        and model_config["lookback_days"] == sequence_config["lookback_days"] == 60
        and model_config["prediction_horizon"] == sequence_config["prediction_horizon"] == 20
        and model_config["precision"] == "FP32" and model_config["random_seed"] == SEED
        and model_config["top_k"] == TOP_K)

    feature_path = SEQUENCES / "transformer_features.npy"
    feature_schema = schema["files"][feature_path.relative_to(ROOT).as_posix()]
    factors, masks = schema["factor_columns"], schema["mask_columns"]
    check("factor_and_mask_order",
          len(factors) == sequence_config["factor_count"] == model_config["factor_count"] == 26
          and len(masks) == sequence_config["mask_count"] == model_config["missing_mask_count"] == 26
          and masks == [f"mask_{factor}" for factor in factors]
          and factors + masks == schema["model_input_columns"]
          == model_config["model_input_columns"] == sequence_config["model_input_columns"]
          == feature_schema["feature_order"])
    check("hmm_weighting_upstream", model_config["hmm_weighting"] == "applied_upstream"
          and model_config["hmm_weighting_reapplied"] is False)
    features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    check("readonly_fp32_feature_matrix", isinstance(features, np.memmap)
          and not features.flags.writeable
          and features.shape == tuple(sequence_config["feature_shape"]) == tuple(feature_schema["shape"])
          and features.shape[1] == sequence_config["input_dimension"] == kwargs["input_dim"]
          and features.dtype.name == feature_schema["dtype"] == sequence_config["feature_dtype"] == "float32")

    full_path = SEQUENCES / "transformer_inference_index.parquet"
    latest_path = SEQUENCES / "transformer_latest_inference.parquet"
    full_file = pq.ParquetFile(full_path)
    latest_file = pq.ParquetFile(latest_path)
    check("inference_index_schema", full_file.schema_arrow.equals(latest_file.schema_arrow)
          and full_file.metadata.num_rows == sequence_config["inference_count"])
    latest = latest_file.read().to_pandas().sort_values("ticker").reset_index(drop=True)
    filtered = pd.read_parquet(full_path, filters=[("date", "==", DATE)])
    filtered = filtered.sort_values("ticker").reset_index(drop=True)
    check("signal_snapshot_and_count", latest.equals(filtered)
          and latest["date"].eq(DATE).all()
          and DATE == pd.Timestamp(sequence_config["latest_inference_date"])
          and len(latest) == sequence_config["latest_inference_count"] == SIGNAL_COUNT)
    # Cell 70 kept tickers as strings, including six-character alphanumeric codes.
    check("six_character_tickers_and_inference_ids",
          latest["ticker"].str.fullmatch(r"[0-9A-Z]{6}", na=False).all()
          and latest["ticker"].is_unique and latest["inference_id"].is_unique
          and latest["inference_id"].notna().all() and latest["inference_id"].ge(0).all())

    rows = pd.read_parquet(SEQUENCES / "transformer_row_index.parquet", columns=[
        "date", "ticker", "row_id", "observed_factor_count",
    ])
    calendar = pd.read_parquet(ROOT / "data/processed/trading_calendar.parquet", columns=["date"])
    expected_dates = calendar.loc[calendar["date"].le(DATE), "date"].sort_values().tail(60).to_numpy()
    starts = latest["sequence_start_row"].to_numpy()
    ends = latest["sequence_end_row"].to_numpy()
    check("sequence_bounds_and_length", len(rows) == len(features)
          and (starts >= 0).all() and (ends < len(features)).all()
          and (ends - starts + 1 == 60).all())
    positions = starts[:, None] + np.arange(60)
    flat_positions = positions.ravel()
    window_rows = rows.iloc[flat_positions]
    check("sequence_ticker_and_trading_day_alignment",
          np.array_equal(window_rows["row_id"].to_numpy(), flat_positions)
          and np.array_equal(window_rows["ticker"].to_numpy(), np.repeat(latest["ticker"].to_numpy(), 60))
          and len(expected_dates) == 60 and len(np.unique(expected_dates)) == 60
          and (window_rows["date"].to_numpy().reshape(-1, 60) == expected_dates).all()
          and latest["sequence_start_date"].eq(expected_dates[0]).all()
          and latest["sequence_end_date"].eq(DATE).all())
    windows = features[positions]
    check("finite_60x52_fp32_inputs", windows.shape == (SIGNAL_COUNT, 60, 52)
          and windows.dtype == np.float32 and np.isfinite(windows).all())
    mask_values = windows[:, :, len(factors):]
    observed = mask_values.sum(axis=2)
    check("binary_masks_and_observed_counts",
          ((mask_values == 0) | (mask_values == 1)).all()
          and np.array_equal(observed.ravel(), window_rows["observed_factor_count"].to_numpy())
          and np.array_equal(observed[:, -1], latest["observed_factor_count"].to_numpy())
          and np.allclose(observed[:, -1] / len(factors), latest["observed_factor_ratio"],
                          rtol=0, atol=np.finfo(np.float32).eps))
    return model_config, model_path, digest, features, latest


def rank_predictions(table):
    return table.sort_values(["predicted_return_20d", "ticker"], ascending=[False, True]).reset_index(drop=True)


def reproduce():
    config, model_path, digest, features, latest = read_inputs()
    reference = pd.read_parquet(RANKINGS / "latest_stock_ranking.parquet")
    top_reference = pd.read_parquet(RANKINGS / "latest_top20_stocks.parquet")
    reference_sorted = rank_predictions(reference)
    reference_keys = reference.sort_values("ticker")[list(latest.columns)].reset_index(drop=True)
    top_columns = KEYS + ["ai_rank", "predicted_return_20d", "inference_id"]
    check("reference_one_to_one", latest.equals(reference_keys)
          and reference["model_trial"].eq("T01").all()
          and not reference.duplicated(KEYS).any()
          and np.isfinite(reference["predicted_return_20d"]).all())
    check("reference_ranking_rule_and_top20",
          np.array_equal(reference_sorted["ai_rank"], np.arange(1, SIGNAL_COUNT + 1))
          and np.array_equal(reference_sorted["ai_average_rank"],
                             reference_sorted["predicted_return_20d"].rank(ascending=False, method="average"))
          and np.array_equal(reference_sorted["selected_top20"], reference_sorted["ai_rank"].le(TOP_K))
          and top_reference[top_columns].reset_index(drop=True).equals(reference_sorted[top_columns].head(TOP_K)))

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = RegimeAdaptiveTransformer(**config["model_kwargs"]).to(device="cpu", dtype=torch.float32)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    check("strict_cpu_checkpoint_load", all(t.device.type == "cpu" for t in state.values()))
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    check("trainable_parameters_72577", parameters == config["trainable_parameters"] == 72577)
    model.eval()
    check("cpu_fp32_eval", not model.training and all(
        p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()))
    dataset = TransformerInferenceDataset(features, latest, lookback=60, input_dim=52)
    loader = create_dataloader_63(dataset, batch_size=BATCH_SIZE, shuffle=False, seed=SEED,
                                 num_workers=0, pin_memory=False)
    scores, ids = [], []
    start = perf_counter()
    with torch.inference_mode():
        for x, inference_ids in loader:
            prediction = model(x)
            check(f"fp32_output_batch_{len(scores) + 1}",
                  x.dtype == prediction.dtype == torch.float32
                  and x.device.type == prediction.device.type == "cpu"
                  and prediction.shape == (len(x), 1))
            scores.append(prediction.reshape(-1).numpy())
            ids.append(inference_ids.numpy())
    elapsed = perf_counter() - start
    values = np.concatenate(scores)
    check("inference_coverage_and_order",
          len(values) == SIGNAL_COUNT and np.isfinite(values).all()
          and np.array_equal(np.concatenate(ids), latest["inference_id"]))

    local = rank_predictions(latest.assign(predicted_return_20d=values))
    local["ai_rank"] = np.arange(1, SIGNAL_COUNT + 1)
    local["ai_average_rank"] = local["predicted_return_20d"].rank(ascending=False, method="average")
    local["selected_top20"] = local["ai_rank"].le(TOP_K)
    comparison = reference_sorted[top_columns].merge(
        local[top_columns], on=KEYS, how="outer", validate="one_to_one",
        suffixes=("_colab", "_windows"), indicator=True,
    ).sort_values("ai_rank_colab")
    check("prediction_join_keys", len(comparison) == SIGNAL_COUNT and comparison["_merge"].eq("both").all()
          and comparison["inference_id_colab"].eq(comparison["inference_id_windows"]).all())
    comparison = comparison.drop(columns="_merge")
    saved = comparison["predicted_return_20d_colab"].to_numpy(dtype=np.float64)
    actual = comparison["predicted_return_20d_windows"].to_numpy(dtype=np.float64)
    errors = np.abs(actual - saved)
    comparison["absolute_error"] = errors
    comparison["prediction_within_tolerance"] = np.isclose(actual, saved, atol=ATOL, rtol=RTOL)
    comparison["rank_matches"] = comparison["ai_rank_colab"].eq(comparison["ai_rank_windows"])
    rank_matches = int(comparison["rank_matches"].sum())
    saved_top = top_reference["ticker"].to_numpy()
    local_top = local.head(TOP_K)["ticker"].to_numpy()
    same_members = len(set(saved_top) & set(local_top))
    same_order = int((saved_top == local_top).sum())
    top_comparison = pd.DataFrame({
        "date": DATE,
        "rank": np.arange(1, TOP_K + 1),
        "ticker_colab": saved_top,
        "ticker_windows": local_top,
        "predicted_return_20d_colab": saved[:TOP_K],
        "predicted_return_20d_windows": local["predicted_return_20d"].to_numpy()[:TOP_K],
        "reference_ticker_in_windows_top20": np.isin(saved_top, local_top),
        "same_position": saved_top == local_top,
    })
    check("prediction_reproduction_allclose", np.allclose(actual, saved, atol=ATOL, rtol=RTOL), False)
    check("all_351_ordinal_ranks", rank_matches == SIGNAL_COUNT, False)
    check("top20_membership", same_members == TOP_K, False)
    check("top20_order", same_order == TOP_K, False)
    local_sorted_scores = local["predicted_return_20d"].to_numpy(dtype=np.float64)
    summary = {
        "cell": "80-A", "signal_date": DATE.date().isoformat(), "trial": config["selected_trial"],
        "model_kwargs": config["model_kwargs"], "model_sha256": digest, "parameters": parameters,
        "input_memmap_shape": list(features.shape), "sample_shape": [60, 52],
        "prediction_horizon": config["prediction_horizon"],
        "economic_factors": config["factor_count"], "missingness_masks": config["missing_mask_count"],
        "inference_seconds": elapsed, "ticker_count": len(local), "atol": ATOL, "rtol": RTOL,
        "alphanumeric_tickers": sorted(local.loc[~local["ticker"].str.isdecimal(), "ticker"]),
        "max_absolute_error": float(errors.max()), "mean_absolute_error": float(errors.mean()),
        "predictions_within_tolerance": int(comparison["prediction_within_tolerance"].sum()),
        "pearson_correlation": float(pearsonr(saved, actual).statistic),
        "spearman_rank_correlation": float(spearmanr(saved, actual).statistic),
        "ordinal_rank_matches": rank_matches, "ordinal_rank_match_rate": rank_matches / SIGNAL_COUNT,
        "top20_membership_matches": same_members, "top20_order_matches": same_order,
        "rank_20_21_gap_colab": float(saved[TOP_K - 1] - saved[TOP_K]),
        "rank_20_21_gap_windows": float(local_sorted_scores[TOP_K - 1] - local_sorted_scores[TOP_K]),
        "exact_tied_scores_colab": len(saved) - len(np.unique(saved)),
        "exact_tied_scores_windows": len(actual) - len(np.unique(actual)),
        "ordinal_rank_rule": "prediction descending, ticker ascending for exact ties",
        "average_rank_rule": "average rank for exact ties",
    }
    return summary, local, comparison, top_comparison


def environment():
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "python_executable": sys.executable, "project_root": str(ROOT),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "pyarrow": version("pyarrow"), "torch": str(torch.__version__),
        "device": "cpu", "precision": "FP32", "seed": SEED, "batch_size": BATCH_SIZE,
        "num_workers": 0, "pin_memory": False, "torch_num_threads": torch.get_num_threads(),
    }


def main():
    existing = [name for name in OUTPUT_NAMES if (OUTPUT / name).exists()]
    if existing:
        raise FileExistsError(f"Existing output files: {', '.join(existing)}")
    verify_integrity("project_integrity_before")
    try:
        summary, local, comparison, top_comparison = reproduce()
    finally:
        verify_integrity("project_integrity_after", required=False)
    summary["checks"] = CHECKS
    summary["checks_passed"] = sum(value == "PASS" for value in CHECKS.values())
    summary["checks_total"] = len(CHECKS)
    summary["overall"] = "PASS" if summary["checks_passed"] == len(CHECKS) else "FAIL"

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / OUTPUT_NAMES[0]).open("xb") as stream:
        local.to_parquet(stream, index=False)
    comparison.to_csv(OUTPUT / OUTPUT_NAMES[1], mode="x", index=False, encoding="utf-8-sig")
    top_comparison.to_csv(OUTPUT / OUTPUT_NAMES[2], mode="x", index=False, encoding="utf-8-sig")
    for name, data in [(OUTPUT_NAMES[3], summary), (OUTPUT_NAMES[4], environment())]:
        with (OUTPUT / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
