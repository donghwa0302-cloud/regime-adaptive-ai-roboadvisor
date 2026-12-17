import numpy as np
import pandas as pd

from sklearn.covariance import LedoitWolf


def build_return_panel(
    stock_prices,
    trading_calendar,
    tickers,
    signal_date,
    lookback=252
):
    """
    Construct a historical adjusted-close return panel.

    Uses only observations on or before signal_date.
    Requires valid trading on both endpoints.
    Does not forward-fill missing prices.
    """

    signal_date = pd.Timestamp(
        signal_date
    ).normalize()

    tickers = [str(t).zfill(6) for t in tickers]

    if len(set(tickers)) != len(tickers):
        raise ValueError("Duplicate tickers.")

    calendar = pd.DatetimeIndex(
        pd.to_datetime(trading_calendar)
    ).normalize().unique().sort_values()

    calendar = calendar[
        calendar <= signal_date
    ]

    if len(calendar) < lookback + 1:
        raise ValueError(
            "Insufficient trading calendar."
        )

    if calendar[-1] != signal_date:
        raise ValueError(
            "Signal date is not a trading day."
        )

    dates = calendar[-(lookback + 1):]

    prices = stock_prices.copy()

    prices["date"] = pd.to_datetime(
        prices["date"]
    ).dt.normalize()

    prices["ticker"] = (
        prices["ticker"].astype(str)
        .str.strip()
        .str.replace(
            r"\.0$", "", regex=True
        )
        .str.zfill(6)
    )

    prices = prices.loc[
        prices["ticker"].isin(tickers)
        & prices["date"].isin(dates)
    ].copy()

    if prices.duplicated(
        ["date", "ticker"]
    ).any():
        raise ValueError(
            "Duplicate date-ticker prices."
        )

    numeric_cols = [
        "open",
        "close",
        "adj_close",
        "volume",
        "trading_value"
    ]

    for col in numeric_cols:
        prices[col] = pd.to_numeric(
            prices[col],
            errors="coerce"
        )

    tradable = np.ones(
        len(prices),
        dtype=bool
    )

    for col in numeric_cols:

        values = prices[col].to_numpy(
            dtype=np.float64
        )

        tradable &= (
            np.isfinite(values)
            & (values > 0)
        )

    prices["valid_price"] = tradable

    price_matrix = (
        prices.pivot(
            index="date",
            columns="ticker",
            values="adj_close"
        )
        .reindex(
            index=dates,
            columns=tickers
        )
        .astype(np.float64)
    )

    valid_matrix = (
        prices.pivot(
            index="date",
            columns="ticker",
            values="valid_price"
        )
        .reindex(
            index=dates,
            columns=tickers
        )
        .eq(True)
    )

    valid_prices = price_matrix.where(
        valid_matrix
    )

    returns = (
        valid_prices.pct_change(
            fill_method=None
        )
        .iloc[1:]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    return returns, price_matrix, valid_matrix


def covariance_to_correlation(covariance):

    covariance = np.asarray(
        covariance,
        dtype=np.float64
    )

    variance = np.diag(covariance)

    if np.any(variance <= 0):
        raise ValueError(
            "Nonpositive variance."
        )

    std = np.sqrt(variance)

    correlation = (
        covariance / np.outer(std, std)
    )

    correlation = (
        correlation + correlation.T
    ) / 2

    correlation = np.clip(
        correlation, -1, 1
    )

    np.fill_diagonal(
        correlation, 1.0
    )

    return correlation


def estimate_ledoit_wolf(
    return_panel,
    min_observations=200,
    horizon=20,
    annual_days=252
):
    """
    Estimate covariance using common valid dates.

    The same observations are used for the
    empirical covariance and Ledoit-Wolf.
    """

    complete_returns = (
        return_panel
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna(how="any")
    )

    n_obs, n_assets = (
        complete_returns.shape
    )

    if n_assets < 2:
        raise ValueError(
            "At least two assets required."
        )

    if n_obs < min_observations:
        raise ValueError(
            f"Insufficient complete observations: "
            f"{n_obs} < {min_observations}"
        )

    X = complete_returns.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Nonfinite returns."
        )

    if np.any(
        X.std(axis=0, ddof=0) <= 1e-12
    ):
        raise ValueError(
            "Zero-variance asset."
        )

    # MLE empirical covariance, ddof=0,
    # matching LedoitWolf's convention.

    sample_cov = np.cov(
        X,
        rowvar=False,
        ddof=0
    )

    estimator = LedoitWolf(
        assume_centered=False
    ).fit(X)

    lw_cov = estimator.covariance_

    shrinkage = float(
        estimator.shrinkage_
    )

    average_variance = float(
        np.trace(sample_cov) / n_assets
    )

    target = (
        average_variance
        * np.eye(n_assets)
    )

    reconstructed_cov = (
        (1 - shrinkage) * sample_cov
        + shrinkage * target
    )

    if not np.allclose(
        lw_cov,
        reconstructed_cov,
        atol=1e-12,
        rtol=1e-8
    ):
        raise ValueError(
            "Shrinkage reconstruction mismatch."
        )

    if np.linalg.eigvalsh(lw_cov).min() <= 0:
        raise ValueError(
            "Ledoit-Wolf covariance is not "
            "positive definite."
        )

    return {
        "complete_returns": complete_returns,
        "sample_cov_daily": sample_cov,
        "lw_cov_daily": lw_cov,
        "shrinkage_target": target,
        "shrinkage": shrinkage,
        "average_variance": average_variance,
        "sample_cov_horizon": sample_cov * horizon,
        "lw_cov_horizon": lw_cov * horizon,
        "sample_cov_annual": sample_cov * annual_days,
        "lw_cov_annual": lw_cov * annual_days,
        "sample_correlation":
            covariance_to_correlation(sample_cov),
        "lw_correlation":
            covariance_to_correlation(lw_cov),
        "n_observations": n_obs,
        "n_assets": n_assets
    }
