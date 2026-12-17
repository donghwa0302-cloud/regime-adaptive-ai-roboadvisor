"""Reproduce Cell 74's frozen quarterly-model inference without running the backtest."""

import hashlib
import json
import platform
import random
import sys
from importlib.metadata import version
from time import perf_counter

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from verify_risk_local import ROOT, LOCAL, check, integrity, read_json, sha256
from src.transformer_dataset import TransformerInferenceDataset, create_dataloader_63
from src.transformer_model import RegimeAdaptiveTransformer

OOS = ROOT / "results/oos_backtest"
SEQ = ROOT / "data/processed/sequences"
WF = ROOT / "models/transformer/walk_forward"
OUT = LOCAL / "cell80d"
PRED_TOL = {"atol": 1e-6, "rtol": 1e-4}
ALPHA_TOL = {"atol": 1e-10, "rtol": 1e-6}
KEY = ["date", "ticker"]
FILES = (
    "local_oos_predictions.parquet", "oos_prediction_comparison.parquet",
    "quarterly_model_verification.csv", "monthly_reproduction_summary.csv",
    "quarterly_reproduction_summary.csv", "monthly_top20_comparison.csv",
    "top20_boundary_audit.csv", "rank_difference_audit.csv", "alpha_score_comparison.csv",
    "validation_summary.json", "environment_summary.json",
)


def prior_snapshot():
    paths = [ROOT / "scripts" / name for name in (
        "verify_transformer_local.py", "verify_risk_local.py", "verify_portfolio_local.py")]
    for cell in ("cell80a", "cell80b", "cell80c"):
        paths.extend(p for p in sorted((LOCAL / cell).iterdir()) if p.is_file())
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def load_inputs(checks):
    checkpoint = read_json(ROOT / "checkpoints/checkpoint_cell74.json")
    cfg_path = OOS / "frozen_oos_config.json"
    cfg = read_json(cfg_path)
    final = read_json(ROOT / "models/transformer/final_model/final_model_config.json")
    seq = read_json(SEQ / "sequence_config.json")
    schema = read_json(ROOT / "data_schema.json")
    feature_path = SEQ / "transformer_features.npy"
    facts = schema["files"][feature_path.relative_to(ROOT).as_posix()]
    check(checks, "cell74_frozen_settings",
          cfg == checkpoint["configuration"] and cfg["model_kwargs"] == final["model_kwargs"]
          and (cfg["inference_batch_size"], cfg["seed"], cfg["precision"], cfg["selected_trial"]) == (512, 42, "FP32", "T01")
          and (cfg["epochs"], cfg["lookback_days"], cfg["prediction_horizon"], cfg["top_k"]) == (2, 60, 20, 20)
          and cfg["input_dim"] == 52 and not cfg["hyperparameter_retuning"], True)
    features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    check(checks, "readonly_input_schema_and_upstream_hmm",
          isinstance(features, np.memmap) and not features.flags.writeable
          and features.shape == tuple(seq["feature_shape"]) == tuple(facts["shape"])
          and features.dtype.name == seq["feature_dtype"] == facts["dtype"] == "float32"
          and schema["factor_columns"] + schema["mask_columns"] == schema["model_input_columns"]
          == seq["model_input_columns"] == final["model_input_columns"] == facts["feature_order"]
          and len(schema["factor_columns"]) == len(schema["mask_columns"]) == 26
          and final["hmm_weighting"] == "applied_upstream" and not final["hmm_weighting_reapplied"], True)
    frozen_hashes = checkpoint["critical_file_hashes"]
    for key, path in {
        "frozen_config": cfg_path, "quarterly_training_summary": OOS / "quarterly_training_summary.csv",
        "quarterly_schedule": OOS / "quarterly_schedule.csv", "monthly_schedule": OOS / "monthly_schedule.csv",
        "oos_monthly_rankings": OOS / "oos_monthly_rankings.parquet", "oos_daily_nav": OOS / "oos_daily_nav.parquet",
    }.items():
        check(checks, f"cell74_hash:{key}", sha256(path) == frozen_hashes[key], True)
    reference = pd.read_parquet(OOS / "oos_monthly_rankings.parquet")
    monthly = pd.read_csv(OOS / "monthly_schedule.csv", parse_dates=["signal_date", "execution_date"])
    quarterly = pd.read_csv(OOS / "quarterly_schedule.csv",
                            parse_dates=["training_cutoff", "deployment_start", "deployment_end"]).set_index("quarter")
    expected_quarters = pd.period_range("2025Q1", "2026Q4", freq="Q").astype(str).tolist()
    nav = pd.read_parquet(OOS / "oos_daily_nav.parquet", columns=["date"])
    dates = reference["date"].drop_duplicates().sort_values()
    check(checks, "stored_signal_schedule_and_nav_end",
          len(reference) == 7497 and len(monthly) == len(dates) == 22
          and np.array_equal(monthly["signal_date"], dates)
          and monthly["execution_date"].gt(monthly["signal_date"]).all()
          and dates.max() == pd.Timestamp("2026-10-30")
          and nav["date"].max() == pd.Timestamp(cfg["end_date"]) == pd.Timestamp("2026-11-30")
          and quarterly.index.tolist() == expected_quarters
          and monthly["model_quarter"].eq(monthly["signal_date"].dt.to_period("Q").astype(str)).all()
          and reference["model_quarter"].eq(reference["date"].dt.to_period("Q").astype(str)).all(), True)
    inference = pd.read_parquet(SEQ / "transformer_inference_index.parquet", filters=[("date", "in", dates.tolist())])
    cols = inference.columns.tolist()
    check(checks, "inference_keys_and_reference_alignment",
          len(inference) == len(reference) and not inference.duplicated(KEY).any()
          and not reference.duplicated(KEY).any() and inference["inference_id"].is_unique
          and inference["ticker"].str.fullmatch(r"[0-9A-Z]{6}", na=False).all()
          and inference.sort_values(KEY).reset_index(drop=True).equals(reference[cols].sort_values(KEY).reset_index(drop=True))
          and reference["is_member"].eq(True).all() and reference["has_hmm"].eq(True).all()
          and reference["hmm_effective_trading_date"].le(reference["date"]).all(), True)
    rows = pd.read_parquet(SEQ / "transformer_row_index.parquet", columns=["row_id", "date", "ticker", "calendar_id"])
    check(checks, "inference_sequence_bounds", len(rows) == len(features)
          and inference["sequence_start_row"].ge(0).all()
          and inference["sequence_end_row"].lt(len(rows)).all()
          and inference["sequence_end_row"].sub(inference["sequence_start_row"]).eq(59).all(), True)
    positions = inference["sequence_start_row"].to_numpy()[:, None] + np.arange(60)
    selected = rows.iloc[positions.ravel()]
    days = selected["calendar_id"].to_numpy().reshape(-1, 60)
    window_dates = selected["date"].to_numpy().reshape(-1, 60)
    windows = features[positions]
    check(checks, "60_trading_rows_per_security_and_finite_fp32_masks",
          np.array_equal(selected["row_id"], positions.ravel())
          and np.array_equal(selected["ticker"], np.repeat(inference["ticker"].to_numpy(), 60))
          and (np.diff(days, axis=1) == 1).all() and np.array_equal(days[:, -1], inference["calendar_id"])
          and (np.diff(window_dates, axis=1) > np.timedelta64(0, "ns")).all()
          and np.array_equal(window_dates[:, 0], inference["sequence_start_date"])
          and np.array_equal(window_dates[:, -1], inference["sequence_end_date"])
          and np.array_equal(window_dates[:, -1], inference["date"])
          and windows.shape == (7497, 60, 52) and np.isfinite(windows).all()
          and ((windows[:, :, 26:] == 0) | (windows[:, :, 26:] == 1)).all()
          and np.array_equal(windows[:, -1, 26:].sum(axis=1), inference["observed_factor_count"]), True)
    check(checks, "frozen_predictions_and_ranks_valid",
          np.isfinite(reference[["predicted_return_20d", "alpha_score"]]).all().all()
          and reference["alpha_score"].between(0, 1).all(), True)
    source_hashes = {"feature_hash": sha256(feature_path), "config_hash": sha256(cfg_path),
                     "model_module_hash": sha256(ROOT / "src/transformer_model.py")}
    manifest = {row["relative_path"]: row["sha256"] for row in read_json(ROOT / "project_manifest.json")["files"]}
    return cfg, final, frozen_hashes, manifest, features, inference, reference, quarterly, source_hashes


def reproduce_quarters(checks, cfg, final, frozen, manifest, features, inference, reference, schedule, source_hashes):
    columns = ["sample_id", "date", "ticker", "label_available_date", "label_entry_date", "label_exit_date",
               "label_valid", "sequence_eligible", "forward_return_20d"]
    samples = pd.read_parquet(SEQ / "transformer_sequence_index.parquet", columns=columns)
    admissible = samples["date"].ge(cfg["training_start_date"]) & samples["label_valid"].eq(True)
    admissible &= samples["sequence_eligible"].eq(True) & np.isfinite(samples["forward_return_20d"])
    training = pd.read_csv(OOS / "quarterly_training_summary.csv", float_precision="round_trip").set_index("quarter")
    check(checks, "eight_expanding_quarterly_training_records",
          training.index.tolist() == schedule.index.tolist()
          and training["training_samples"].diff().dropna().gt(0).all(), True)
    outputs, records = [], []
    for quarter, period in schedule.iterrows():
        model_path = WF / quarter / "model.pt"
        summary_path = model_path.with_name("training_summary.json")
        history_path = model_path.with_name("training_history.csv")
        saved = read_json(summary_path)
        digest = sha256(model_path)
        history_hash = sha256(history_path)
        history = pd.read_csv(history_path, float_precision="round_trip")
        check(checks, f"{quarter}:model_summary_history_hashes",
              digest == saved["model_sha256"] == manifest[model_path.relative_to(ROOT).as_posix()] == frozen[f"{quarter}_model_pt"]
              and history_hash == saved["history_sha256"] == frozen[f"{quarter}_training_history_csv"]
              and sha256(summary_path) == frozen[f"{quarter}_training_summary_json"]
              and all(saved[k] == v for k, v in training.loc[quarter].items()), True)
        cutoff = period["training_cutoff"]
        eligible = samples.loc[admissible & samples["date"].le(cutoff)
                               & samples["label_available_date"].le(cutoff) & samples["label_exit_date"].le(cutoff)]
        eligible = eligible.sort_values(KEY)
        hashed = pd.util.hash_pandas_object(eligible[["sample_id", "date", "label_available_date",
                                                      "forward_return_20d"]], index=False).to_numpy()
        sample_hash = hashlib.sha256(hashed.tobytes()).hexdigest()
        check(checks, f"{quarter}:training_sample_signature", saved["signature"] == {
            **source_hashes, "quarter": quarter, "training_cutoff": cutoff.date().isoformat(),
            "deployment_start": period["deployment_start"].date().isoformat(), "training_samples": len(eligible),
            "sample_hash": sample_hash, "epochs": cfg["epochs"], "seed": cfg["seed"],
        }, True)
        check(checks, f"{quarter}:matured_labels_and_epochs",
              pd.Timestamp(saved["training_cutoff"]) == cutoff < period["deployment_start"] == pd.Timestamp(saved["deployment_start"])
              and eligible["label_available_date"].max() == pd.Timestamp(saved["last_label_available_date"]) <= cutoff
              and eligible["date"].min() == pd.Timestamp(saved["first_signal_date"])
              and eligible["date"].max() == pd.Timestamp(saved["last_signal_date"])
              and eligible["date"].nunique() == saved["training_dates"]
              and eligible["label_entry_date"].gt(eligible["date"]).all()
              and eligible["label_exit_date"].gt(eligible["label_entry_date"]).all()
              and eligible["label_available_date"].ge(eligible["label_exit_date"]).all()
              and len(history) == saved["completed_epochs"] == 2 and history["epoch"].tolist() == [1, 2]
              and history["quarter"].eq(quarter).all() and history["training_samples"].eq(len(eligible)).all()
              and history["optimizer_steps"].sum() == saved["optimizer_steps"]
              and history["train_loss"].iloc[-1] == saved["final_training_loss"]
              and saved["fresh_initialization"] and saved["completed"] and saved["future_label_count"] == 0
              and not saved["early_stopping_used"] and not saved["hyperparameter_retuned"], True)
        qref = reference[reference["model_quarter"].eq(quarter)]
        check(checks, f"{quarter}:signals_use_correct_model",
              not qref.empty and qref["date"].between(period["deployment_start"], period["deployment_end"]).all()
              and qref["date"].gt(cutoff).all() and qref["training_cutoff"].eq(cutoff).all()
              and qref["model_sha256"].eq(digest).all(), True)

        model = RegimeAdaptiveTransformer(**cfg["model_kwargs"]).to(device="cpu", dtype=torch.float32)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        check(checks, f"{quarter}:strict_cpu_fp32_model", parameters == final["trainable_parameters"] == 72577
              and not model.training and all(p.device.type == "cpu" and p.dtype == torch.float32
                                             for p in model.parameters()), True)
        elapsed = 0.0
        qinput = inference[inference["date"].isin(qref["date"].unique())]
        with torch.inference_mode():
            for date, group in qinput.groupby("date", sort=True):
                dataset = TransformerInferenceDataset(features, group, lookback=60, input_dim=52)
                loader = create_dataloader_63(dataset, batch_size=cfg["inference_batch_size"], shuffle=False,
                                             seed=cfg["seed"], num_workers=0, pin_memory=False)
                predictions, ids = [], []
                start = perf_counter()
                for batch, batch_ids in loader:
                    pred = model(batch)
                    if pred.dtype != torch.float32 or pred.device.type != "cpu" or pred.shape != (len(batch), 1):
                        raise ValueError(f"Invalid output tensor for {date}")
                    predictions.append(pred.reshape(-1).numpy())
                    ids.append(batch_ids.numpy())
                elapsed += perf_counter() - start
                values = np.concatenate(predictions)
                check(checks, f"{date.date()}:cpu_inference", len(values) == len(group)
                      and np.isfinite(values).all() and np.array_equal(np.concatenate(ids), group["inference_id"]), True)
                local = group.assign(predicted_return_20d=values, model_quarter=quarter,
                                     model_sha256=digest, training_cutoff=cutoff)
                local = local.sort_values(["predicted_return_20d", "ticker"], ascending=[False, True]).copy()
                local["alpha_score"] = percentile(local["predicted_return_20d"])
                local["ai_rank"] = np.arange(1, len(local) + 1)
                outputs.append(local)
        records.append({**{k: v for k, v in saved.items() if k != "signature"},
                        "training_seconds_colab": saved["elapsed_seconds"],
                        "deployment_end": period["deployment_end"].date().isoformat(), "parameters": parameters,
                        "sample_hash": sample_hash, "model_path": model_path.relative_to(ROOT).as_posix(),
                        "inference_seconds": elapsed, "signal_count": qref["date"].nunique(),
                        "prediction_count": len(qref), "status": "PASS",
                        "actual_training_execution_and_full_pipeline_pit_independently_verified": False})
    return pd.concat(outputs, ignore_index=True), pd.DataFrame(records)


def percentile(scores):
    return (scores.rank(method="average", ascending=True) - 1) / (len(scores) - 1)


def statistics(frame):
    saved = frame["score_colab"].to_numpy(dtype=np.float64)
    local = frame["score_windows"].to_numpy(dtype=np.float64)
    return {
        "prediction_count": len(frame), "predictions_within_tolerance": int(frame["prediction_close"].sum()),
        "max_absolute_error": float(frame["absolute_error"].max()),
        "mean_absolute_error": float(frame["absolute_error"].mean()),
        "pearson": float(pearsonr(saved, local).statistic), "spearman": float(spearmanr(saved, local).statistic),
        "rank_match_count": int(frame["rank_match"].sum()), "rank_match_rate": float(frame["rank_match"].mean()),
        "alpha_formula_matches": int(frame["alpha_formula_close"].sum()),
        "local_alpha_matches": int(frame["local_alpha_close"].sum()),
    }


def comparisons(checks, reference, local, models):
    def compact(frame, suffix):
        return frame[KEY + ["predicted_return_20d", "ai_rank", "alpha_score", "inference_id"]].rename(columns={
            "predicted_return_20d": f"score_{suffix}", "ai_rank": f"rank_{suffix}", "alpha_score": f"alpha_{suffix}",
            "inference_id": f"id_{suffix}",
        })

    comparison = compact(reference, "colab").merge(compact(local, "windows"), how="outer", on=KEY,
                                                   validate="one_to_one", indicator=True)
    check(checks, "one_to_one_predictions", len(comparison) == 7497 and comparison["_merge"].eq("both").all()
          and comparison["id_colab"].eq(comparison["id_windows"]).all(), True)
    comparison = comparison.drop(columns="_merge").sort_values(["date", "rank_colab"]).reset_index(drop=True)
    comparison["model_quarter"] = comparison["date"].dt.to_period("Q").astype(str)
    saved = comparison["score_colab"].to_numpy(dtype=np.float64)
    actual = comparison["score_windows"].to_numpy(dtype=np.float64)
    comparison["score_difference"] = actual - saved
    comparison["absolute_error"] = np.abs(actual - saved)
    comparison["prediction_close"] = np.isclose(actual, saved, **PRED_TOL)
    comparison["rank_match"] = comparison["rank_colab"].eq(comparison["rank_windows"])
    comparison["rank_difference"] = comparison["rank_windows"] - comparison["rank_colab"]
    comparison["alpha_from_colab_score"] = comparison.groupby("date")["score_colab"].transform(percentile)
    comparison["alpha_formula_close"] = np.isclose(comparison["alpha_from_colab_score"], comparison["alpha_colab"], **ALPHA_TOL)
    comparison["local_alpha_close"] = np.isclose(comparison["alpha_windows"], comparison["alpha_colab"], **ALPHA_TOL)
    comparison["local_alpha_difference"] = comparison["alpha_windows"] - comparison["alpha_colab"]
    comparison["top20_colab"] = comparison["rank_colab"].le(20)
    comparison["top20_windows"] = comparison["rank_windows"].le(20)
    comparison["top20_membership_changed"] = comparison["top20_colab"].ne(comparison["top20_windows"])

    monthly, boundary, top = [], [], []
    for date, group in comparison.groupby("date", sort=True):
        month = date.date().isoformat()
        by_saved = group.sort_values(["score_colab", "ticker"], ascending=[False, True])
        check(checks, f"{month}:stored_rank_rule", np.array_equal(by_saved["rank_colab"], np.arange(1, len(group) + 1)), True)
        saved_top = group[group["top20_colab"]]
        local_top = group[group["top20_windows"]].sort_values("rank_windows")
        matches = len(set(saved_top["ticker"]) & set(local_top["ticker"]))
        order = int((saved_top["ticker"].to_numpy() == local_top["ticker"].to_numpy()).sum())
        checks_by_month = {
            "predictions": np.allclose(group["score_windows"].to_numpy(dtype=np.float64),
                                      group["score_colab"].to_numpy(dtype=np.float64), **PRED_TOL),
            "full_ranking": group["rank_match"].all(), "top20_membership": matches == 20, "top20_order": order == 20,
            "alpha_formula": group["alpha_formula_close"].all(), "local_alpha": group["local_alpha_close"].all(),
        }
        for name, good in checks_by_month.items():
            check(checks, f"{month}:{name}", good)
        saved_idx = group.set_index("rank_colab")
        local_idx = group.set_index("rank_windows")
        change = "membership_change" if matches < 20 else "order_only" if order < 20 else "exact"
        audit = {"date": date, "model_quarter": group["model_quarter"].iloc[0], "top20_membership_matches": matches,
                 "top20_order_matches": order, "entries": 20 - matches, "exits": 20 - matches,
                 "jaccard": matches / (40 - matches), "change_type": change}
        for label, idx, score in [("colab", saved_idx, "score_colab"), ("windows", local_idx, "score_windows")]:
            for rank in (20, 21):
                audit[f"ticker_{label}_{rank}"] = idx.loc[rank, "ticker"]
                audit[f"score_{label}_{rank}"] = float(idx.loc[rank, score])
            audit[f"gap_{label}"] = audit[f"score_{label}_20"] - audit[f"score_{label}_21"]
        audit["gap_difference"] = audit["gap_windows"] - audit["gap_colab"]
        boundary.append(audit)
        monthly.append({"date": date, "model_quarter": audit["model_quarter"], **statistics(group),
                        **{k: audit[k] for k in ("top20_membership_matches", "top20_order_matches",
                                                  "entries", "exits", "jaccard", "change_type")},
                        **{f"{k}_status": "PASS" if v else "FAIL" for k, v in checks_by_month.items()}})
        top.append(group[group["top20_colab"] | group["top20_windows"]].assign(change_type=change, jaccard=audit["jaccard"]))

    months = pd.DataFrame(monthly)
    quarter_rows = []
    for quarter, group in comparison.groupby("model_quarter"):
        m = months[months["model_quarter"].eq(quarter)]
        quarter_rows.append({"model_quarter": quarter, **statistics(group), "signal_count": len(m),
                             "inference_seconds": float(models.set_index("quarter").loc[quarter, "inference_seconds"]),
                             "prediction_pass_months": int(m["predictions_status"].eq("PASS").sum()),
                             "rank_pass_months": int(m["full_ranking_status"].eq("PASS").sum()),
                             "exact_top20_months": int(m["change_type"].eq("exact").sum()),
                             "top20_membership_change_months": int(m["change_type"].eq("membership_change").sum()),
                             "local_alpha_pass_months": int(m["local_alpha_status"].eq("PASS").sum())})
    alpha = comparison[KEY + ["model_quarter", "alpha_colab", "alpha_from_colab_score", "alpha_windows",
                              "alpha_formula_close", "local_alpha_close", "local_alpha_difference", "rank_difference"]]
    return comparison, months, pd.DataFrame(quarter_rows), pd.concat(top), pd.DataFrame(boundary), comparison[~comparison["rank_match"]], alpha


def main():
    if any((OUT / name).exists() for name in FILES):
        raise FileExistsError(f"Existing Cell 80-D output in {OUT}")
    start = perf_counter()
    checks, before = {}, prior_snapshot()
    integrity(checks, "project_integrity_before", True)
    try:
        for cell, expected in [("cell80a", (25, 27, "FAIL")), ("cell80b", (71, 71, "PASS")), ("cell80c", (177, 177, "PASS"))]:
            data = read_json(LOCAL / cell / "validation_summary.json")
            check(checks, f"{cell}:prior_status", (data["checks_passed"], data["checks_total"], data["overall"]) == expected
                  and (cell != "cell80a" or data["top20_membership_matches"] == data["top20_order_matches"] == 20), True)
        cfg, final, frozen, manifest, features, inference, reference, schedule, source_hashes = load_inputs(checks)
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        local, models = reproduce_quarters(checks, cfg, final, frozen, manifest, features, inference, reference, schedule, source_hashes)
        comp, months, quarters, top, boundary, differences, alpha = comparisons(checks, reference, local, models)
    finally:
        integrity(checks, "project_integrity_after")
        check(checks, "previous_verification_outputs_and_scripts_unchanged", before == prior_snapshot())
    overall = statistics(comp)
    strict = all(months[column].eq("PASS").all() for column in ("predictions_status", "full_ranking_status", "local_alpha_status"))
    passed = sum(v == "PASS" for v in checks.values())
    summary = {
        "cell": "80-D", "configuration": cfg, "checks_passed": passed, "checks_total": len(checks),
        "overall": "PASS" if passed == len(checks) else "FAIL", "checks": checks,
        "strict_numerical_reproduction": "PASS" if strict else "FAIL", "model_execution": "PASS",
        "top20_membership_reproduction": "PASS" if months["entries"].eq(0).all() else "FAIL",
        "top20_order_reproduction": "PASS" if months["top20_order_matches"].eq(20).all() else "FAIL",
        "signal_count": len(months), "model_count": len(models), "last_signal_date": months["date"].max().date().isoformat(),
        "performance_end_date": cfg["end_date"], **overall,
        "exact_top20_months": int(months["change_type"].eq("exact").sum()),
        "top20_membership_change_months": int(months["change_type"].eq("membership_change").sum()),
        "inference_seconds": float(models["inference_seconds"].sum()), "verification_seconds_before_output": perf_counter() - start,
        "prediction_tolerance": PRED_TOL, "alpha_tolerance": ALPHA_TOL, "previous_sha256": before,
        "training_audit_limit": "Stored sample signatures and cutoff metadata verified. Actual historical training operations and full-pipeline PIT were not independently verified.",
    }
    env = {"platform": platform.platform(), "python": platform.python_version(), "python_executable": sys.executable,
           "project_root": str(ROOT), "device": "CPU", "precision": "FP32", "seed": cfg["seed"],
           "batch_size": cfg["inference_batch_size"], "num_workers": 0, "pin_memory": False,
           "torch_num_threads": torch.get_num_threads(),
           "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "pyarrow", "torch")}}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in zip(FILES, (local, comp, models, months, quarters, top, boundary, differences, alpha, summary, env), strict=True):
        path = OUT / name
        if path.suffix == ".parquet":
            with path.open("xb") as stream:
                data.to_parquet(stream, index=False)
        elif path.suffix == ".csv":
            data.to_csv(path, mode="x", index=False, encoding="utf-8-sig")
        else:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.write("\n")
    print(f"{summary['overall']}: {passed}/{len(checks)} checks")
    return 0 if summary["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
