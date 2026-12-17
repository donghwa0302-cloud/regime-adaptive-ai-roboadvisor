import numpy as np
import pandas as pd

from scipy.optimize import minimize, linprog


def fit_rank_calibration(
    predictions,
    minimum_stocks=30,
    slope_shrinkage=0.5
):
    """
    Fit daily cross-sectional rank regressions.

    Each trading date receives equal weight.
    No future OOS returns are required.
    """

    required = {
        "date",
        "predicted_return_20d",
        "actual_return_20d"
    }

    if not required.issubset(predictions.columns):
        raise ValueError("Missing calibration columns.")

    records = []

    for date, group in predictions.groupby("date", sort=True):

        g = group.dropna(
            subset=[
                "predicted_return_20d",
                "actual_return_20d"
            ]
        ).copy()

        n = len(g)

        if n < minimum_stocks:
            continue

        if g["predicted_return_20d"].std(ddof=0) <= 1e-12:
            continue

        rank = g["predicted_return_20d"].rank(
            method="average"
        ).to_numpy(dtype=float)

        percentile = (rank - 1.0) / (n - 1.0)

        x = percentile - 0.5

        y = g["actual_return_20d"].to_numpy(dtype=float)

        x_centered = x - x.mean()
        y_centered = y - y.mean()

        denominator = np.dot(x_centered, x_centered)

        if denominator <= 1e-12:
            continue

        slope = np.dot(
            x_centered,
            y_centered
        ) / denominator

        intercept = y.mean() - slope * x.mean()

        records.append({
            "date": pd.Timestamp(date),
            "n_stocks": n,
            "intercept": float(intercept),
            "slope": float(slope),
            "actual_mean": float(y.mean())
        })

    daily = pd.DataFrame(records)

    if daily.empty:
        raise ValueError("No valid calibration dates.")

    raw_slope = float(daily["slope"].mean())

    # Conservative ex-ante shrinkage.
    # Negative calibration slopes are not inverted.
    calibrated_slope = max(
        0.0,
        raw_slope
    ) * slope_shrinkage

    intercept = float(daily["intercept"].mean())

    config = {
        "intercept": intercept,
        "raw_slope": raw_slope,
        "calibrated_slope": calibrated_slope,
        "slope_shrinkage": float(slope_shrinkage),
        "calibration_dates": int(len(daily)),
        "calibration_samples": int(daily["n_stocks"].sum()),
        "positive_slope_ratio": float(
            (daily["slope"] > 0).mean()
        )
    }

    return config, daily


def apply_rank_calibration(alpha_scores, calibration):

    scores = np.asarray(alpha_scores, dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite alpha scores.")

    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("Alpha scores must be in [0, 1].")

    mu = (
        calibration["intercept"]
        + calibration["calibrated_slope"]
        * (scores - 0.5)
    )

    return mu


def build_sector_matrix(sectors):

    sectors = np.asarray(sectors, dtype=str)

    unique_sectors = sorted(set(sectors.tolist()))

    matrix = np.vstack([
        (sectors == sector).astype(float)
        for sector in unique_sectors
    ])

    return matrix, unique_sectors


def validate_weights(
    weights,
    sectors,
    maximum_stock_weight=0.10,
    maximum_sector_weight=0.30,
    tolerance=1e-7
):

    w = np.asarray(weights, dtype=float)

    sector_matrix, sector_names = build_sector_matrix(sectors)

    sector_weights = sector_matrix @ w

    checks = {
        "finite": bool(np.isfinite(w).all()),
        "fully_invested": bool(abs(w.sum() - 1.0) <= tolerance),
        "long_only": bool(w.min() >= -tolerance),
        "stock_cap": bool(
            w.max() <= maximum_stock_weight + tolerance
        ),
        "sector_cap": bool(
            sector_weights.max()
            <= maximum_sector_weight + tolerance
        )
    }

    return checks, dict(zip(
        sector_names,
        sector_weights.tolist()
    ))


def optimize_portfolio(
    expected_returns,
    covariance,
    sectors,
    risk_aversion=3.0,
    maximum_stock_weight=0.10,
    maximum_sector_weight=0.30,
    mode="mean_variance",
    alpha_scores=None,
    tolerance=1e-7,
    maxiter=2000,
    ftol=1e-12
):

    mu = np.asarray(expected_returns, dtype=float)
    sigma = np.asarray(covariance, dtype=float)

    n = len(mu)

    if sigma.shape != (n, n):
        raise ValueError("Covariance dimension mismatch.")

    if len(sectors) != n:
        raise ValueError("Sector dimension mismatch.")

    if not np.isfinite(mu).all():
        raise ValueError("Invalid expected returns.")

    if not np.isfinite(sigma).all():
        raise ValueError("Invalid covariance.")

    if not np.allclose(sigma, sigma.T, atol=1e-12):
        raise ValueError("Non-symmetric covariance.")

    if np.linalg.eigvalsh(sigma).min() <= 0:
        raise ValueError("Covariance is not positive definite.")

    if risk_aversion <= 0:
        raise ValueError("Risk aversion must be positive.")

    A, sector_names = build_sector_matrix(sectors)

    bounds = [(0.0, maximum_stock_weight)] * n

    feasibility = linprog(
        c=np.zeros(n),
        A_ub=A,
        b_ub=np.full(len(A), maximum_sector_weight),
        A_eq=np.ones((1, n)),
        b_eq=np.array([1.0]),
        bounds=bounds,
        method="highs"
    )

    if not feasibility.success:
        raise ValueError(
            "Portfolio constraints infeasible: "
            + feasibility.message
        )

    equal = np.full(n, 1.0 / n)

    equal_checks, _ = validate_weights(
        equal,
        sectors,
        maximum_stock_weight,
        maximum_sector_weight,
        tolerance
    )

    x0 = equal if all(equal_checks.values()) else feasibility.x

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones(n)
        },
        {
            "type": "ineq",
            "fun": lambda w: maximum_sector_weight - A @ w,
            "jac": lambda w: -A
        }
    ]

    if mode == "mean_variance":

        def objective(w):
            return (
                0.5 * risk_aversion * (w @ sigma @ w)
                - w @ mu
            )

        def gradient(w):
            return risk_aversion * sigma @ w - mu

    elif mode == "minimum_variance":

        def objective(w):
            return w @ sigma @ w

        def gradient(w):
            return 2.0 * sigma @ w

    elif mode == "alpha_weighted":

        if alpha_scores is None:
            raise ValueError("Alpha scores required.")

        scores = np.asarray(alpha_scores, dtype=float)

        if len(scores) != n or np.any(scores < 0):
            raise ValueError("Invalid alpha scores.")

        if scores.sum() <= 0:
            raise ValueError("Alpha scores sum to zero.")

        target = scores / scores.sum()

        def objective(w):
            return np.sum((w - target) ** 2)

        def gradient(w):
            return 2.0 * (w - target)

    else:
        raise ValueError(f"Unknown optimization mode: {mode}")

    result = minimize(
        objective,
        x0=x0,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": maxiter,
            "ftol": ftol,
            "disp": False
        }
    )

    if not result.success:
        raise RuntimeError(
            f"{mode} optimization failed: {result.message}"
        )

    w = np.asarray(result.x, dtype=float)

    checks, sector_weights = validate_weights(
        w,
        sectors,
        maximum_stock_weight,
        maximum_sector_weight,
        tolerance
    )

    if not all(checks.values()):
        raise RuntimeError(
            f"Constraint violation: {checks}"
        )

    diagnostics = {
        "mode": mode,
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "objective": float(result.fun),
        "constraint_checks": checks,
        "sector_weights": sector_weights
    }

    return w, diagnostics


def portfolio_statistics(
    weights,
    expected_returns,
    covariance,
    risk_aversion=3.0,
    horizon=20,
    annual_days=252
):

    w = np.asarray(weights, dtype=float)
    mu = np.asarray(expected_returns, dtype=float)
    sigma = np.asarray(covariance, dtype=float)

    expected_return = float(w @ mu)
    variance = float(w @ sigma @ w)

    if variance <= 0:
        raise ValueError("Non-positive portfolio variance.")

    volatility = float(np.sqrt(variance))

    component_variance = w * (sigma @ w)

    risk_contribution = component_variance / variance

    return {
        "expected_return_20d": expected_return,
        "variance_20d": variance,
        "volatility_20d": volatility,
        "annualized_volatility": float(
            volatility * np.sqrt(annual_days / horizon)
        ),
        "expected_return_to_risk": float(
            expected_return / volatility
        ),
        "mean_variance_utility": float(
            expected_return - 0.5 * risk_aversion * variance
        ),
        "maximum_weight": float(w.max()),
        "minimum_weight": float(w.min()),
        "active_positions": int((w > 1e-6).sum()),
        "effective_number_of_stocks": float(
            1.0 / np.sum(w ** 2)
        ),
        "risk_contribution": risk_contribution
    }
