"""
Macroeconomic Data Collection Module
====================================

Project:
    Regime-Conditioned Transformer Robo-Advisor

Functions:
    1. ECOS API data collection
    2. FRED API data collection
    3. Monthly aggregation
    4. Macroeconomic feature engineering
    5. Publication lag adjustment
    6. Data quality validation
    7. Parquet storage
"""

import time
import json
import logging

import numpy as np
import pandas as pd
import requests

from fredapi import Fred
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config


# ==================================================
# 1. GLOBAL SETTINGS
# ==================================================

MACRO_DIR = config.RAW_DIR / "macro"
PROCESSED_DIR = config.PROCESSED_DIR

MACRO_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_FEATURES = [
    "industrial_production",
    "exchange_rate",
    "bond_yield_10y"
]

EXTENDED_FEATURES = BASELINE_FEATURES + [
    "leading_index",
    "exports",
    "cpi",
    "term_spread",
    "vix"
]

logger = logging.getLogger(__name__)


# ==================================================
# 2. FEATURE SPECIFICATIONS
# ==================================================

FEATURE_SPECS = {

    "industrial_production": {
        "aggregation": "last",
        "transform": "yoy",
        "lag": 2,
        "unit": "percent"
    },

    "exchange_rate": {
        "aggregation": "mean",
        "transform": "growth_3m",
        "lag": 0,
        "unit": "percent"
    },

    "bond_yield_10y": {
        "aggregation": "mean",
        "transform": "change_3m",
        "lag": 0,
        "unit": "percentage_point"
    },

    "leading_index": {
        "aggregation": "last",
        "transform": "growth_3m",
        "lag": 2,
        "unit": "percent"
    },

    "exports": {
        "aggregation": "last",
        "transform": "yoy",
        "lag": 1,
        "unit": "percent"
    },

    "cpi": {
        "aggregation": "last",
        "transform": "yoy",
        "lag": 1,
        "unit": "percent"
    },

    "term_spread": {
        "aggregation": "mean",
        "transform": "level",
        "lag": 0,
        "unit": "percentage_point"
    },

    "vix": {
        "aggregation": "mean",
        "transform": "log",
        "lag": 1,
        "unit": "log_index"
    }
}


# ==================================================
# 3. MACRO DATA COLLECTOR
# ==================================================

class MacroDataCollector:

    def __init__(self, ecos_api_key, fred_api_key):

        if not ecos_api_key or not fred_api_key:
            raise ValueError("API keys are required.")

        self.ecos_api_key = ecos_api_key
        self.fred = Fred(api_key=fred_api_key)

        # Additional history for YoY calculation
        self.start_date = (
            pd.Timestamp(config.MACRO_START)
            - pd.DateOffset(years=1)
        )

        today = (
            pd.Timestamp.now(tz="Asia/Seoul")
            .tz_localize(None)
            .normalize()
        )

        self.end_date = min(
            today,
            pd.Timestamp(config.OOS_END)
        )

        self.cutoff = (
            self.end_date
            - pd.offsets.MonthEnd(1)
        )

        if self.end_date < today and self.end_date.is_month_end:
            self.cutoff = self.end_date

        self.session = requests.Session()

        retry = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[
                429, 500, 502, 503, 504
            ],
            allowed_methods=["GET"]
        )

        self.session.mount(
            "https://",
            HTTPAdapter(max_retries=retry)
        )

        self.metadata = {}

        print("MacroDataCollector initialized")
        print("Start:", self.start_date.date())
        print("End:", self.end_date.date())
        print("Monthly cutoff:", self.cutoff.date())


    # ==============================================
    # 4. ECOS REQUEST
    # ==============================================

    def _ecos_request(self, service, path):

        url = (
            "https://ecos.bok.or.kr/api/"
            f"{service}/{self.ecos_api_key}/"
            f"json/kr/{path}"
        )

        try:

            response = self.session.get(
                url,
                timeout=60
            )

            response.raise_for_status()

            result = response.json()

        except requests.RequestException:

            raise RuntimeError(
                "ECOS HTTP connection failed."
            ) from None

        except ValueError:

            raise RuntimeError(
                "Invalid ECOS JSON response."
            ) from None

        if service not in result:

            error = result.get("RESULT", {})

            raise RuntimeError(
                f"ECOS error: "
                f"{error.get('CODE', '')} "
                f"{error.get('MESSAGE', '')}"
            )

        return result[service]


    # ==============================================
    # 5. ECOS PAGINATION
    # ==============================================

    def _ecos_rows(self, service, suffix=""):

        rows = []
        page_size = 1000
        first = 1

        while True:

            last = first + page_size - 1

            path = f"{first}/{last}/{suffix}"

            result = self._ecos_request(
                service,
                path
            )

            page = result.get("row", [])
            rows.extend(page)

            total = int(
                result.get(
                    "list_total_count",
                    len(rows)
                )
            )

            if last >= total:
                break

            if not page:
                raise RuntimeError(
                    "Unexpected empty ECOS page."
                )

            first += page_size
            time.sleep(0.2)

        return pd.DataFrame(rows)


    # ==============================================
    # 6. ECOS METADATA SEARCH
    # ==============================================

    def get_ecos_tables(self):

        return self._ecos_rows(
            "StatisticTableList"
        )


    def get_ecos_items(self, stat_code):

        return self._ecos_rows(
            "StatisticItemList",
            f"{stat_code}/"
        )


    def search_ecos_tables(self, keyword):

        tables = self.get_ecos_tables()

        result = tables[
            tables["STAT_NAME"].str.contains(
                keyword,
                regex=True,
                na=False
            )
        ]

        return result.reset_index(drop=True)


    # ==============================================
    # 7. ECOS TIME SERIES
    # ==============================================

    def get_ecos_series(
        self,
        stat_code,
        item_codes,
        name,
        frequency="M"
    ):

        formats = {
            "M": "%Y%m",
            "D": "%Y%m%d"
        }

        if frequency not in formats:
            raise ValueError(
                "Frequency must be M or D."
            )

        if isinstance(item_codes, str):
            item_codes = [item_codes]

        date_format = formats[frequency]

        start = self.start_date.strftime(
            date_format
        )

        end = self.end_date.strftime(
            date_format
        )

        item_path = "/".join(item_codes)

        suffix = (
            f"{stat_code}/{frequency}/"
            f"{start}/{end}/{item_path}/"
        )

        df = self._ecos_rows(
            "StatisticSearch",
            suffix
        )

        if df.empty:
            raise ValueError(
                f"No ECOS data: {name}"
            )

        dates = pd.to_datetime(
            df["TIME"],
            format=date_format
        )

        values = pd.to_numeric(
            df["DATA_VALUE"],
            errors="coerce"
        )

        series = pd.Series(
            values.to_numpy(),
            index=dates,
            name=name
        ).sort_index()

        if series.index.duplicated().any():
            raise ValueError(
                f"Duplicate observations: {name}"
            )

        if series.dropna().empty:
            raise ValueError(
                f"No valid observations: {name}"
            )

        metadata_columns = [

            col for col in [
                "STAT_NAME",
                "ITEM_NAME1",
                "ITEM_NAME2",
                "ITEM_NAME3",
                "ITEM_NAME4",
                "UNIT_NAME"
            ]

            if col in df.columns
        ]

        metadata = (
            df[metadata_columns]
            .drop_duplicates()
            .fillna("")
            .to_dict("records")
        )

        self.metadata[name] = {
            "source": "ECOS",
            "stat_code": stat_code,
            "item_codes": item_codes,
            "frequency": frequency,
            "details": metadata
        }

        print(f"\n[ECOS] {name}")
        print("Metadata:", metadata)
        print("Observations:", series.notna().sum())
        print("First:", series.first_valid_index())
        print("Last:", series.last_valid_index())

        return series


    # ==============================================
    # 8. FRED TIME SERIES
    # ==============================================

    def get_fred_series(self, series_id, name):

        try:

            series = self.fred.get_series(
                series_id,
                observation_start=self.start_date,
                observation_end=self.end_date
            )

        except Exception:

            raise RuntimeError(
                f"FRED request failed: {series_id}"
            ) from None

        series.index = pd.to_datetime(
            series.index
        )

        series = (
            series.astype(float)
            .sort_index()
            .rename(name)
        )

        if series.dropna().empty:
            raise ValueError(
                f"No FRED observations: {name}"
            )

        self.metadata[name] = {
            "source": "FRED",
            "series_id": series_id
        }

        print(f"\n[FRED] {name}")
        print("Observations:", series.notna().sum())

        return series


    # ==============================================
    # 9. SAVE INDIVIDUAL RAW SERIES
    # ==============================================

    def save_raw_series(self, raw_series):

        for name, series in raw_series.items():

            path = MACRO_DIR / f"{name}.parquet"

            series.rename(name).to_frame().to_parquet(
                path,
                compression="zstd"
            )

        with open(
            MACRO_DIR / "source_metadata.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.metadata,
                f,
                ensure_ascii=False,
                indent=2
            )

        print("\nIndividual raw series saved.")


# ==================================================
# 10. MONTHLY AGGREGATION
# ==================================================

def to_monthly(series, method="last"):

    series = series.copy()

    series.index = pd.to_datetime(
        series.index
    )

    series = series.sort_index()

    monthly = series.resample("ME")

    if method == "last":
        result = monthly.last()

    elif method == "mean":
        result = monthly.mean()

    elif method == "sum":
        result = monthly.sum(min_count=1)

    else:
        raise ValueError(
            f"Unknown aggregation: {method}"
        )

    return result


# ==================================================
# 11. FEATURE TRANSFORMATION
# ==================================================

def transform_macro(series, method):

    series = series.astype(float)

    if method == "level":

        result = series.copy()

    elif method == "yoy":

        result = series.pct_change(
            12,
            fill_method=None
        ) * 100

    elif method == "growth_3m":

        result = series.pct_change(
            3,
            fill_method=None
        ) * 100

    elif method == "change_3m":

        result = series.diff(3)

    elif method == "log":

        result = np.log(
            series.where(series > 0)
        )

    else:

        raise ValueError(
            f"Unknown transformation: {method}"
        )

    return result.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ==================================================
# 12. PUBLICATION LAG
# ==================================================

def apply_publication_lag(series, lag_months):

    if lag_months < 0:
        raise ValueError("Negative publication lag.")

    result = series.copy()

    result.index = (

        result.index.to_period("M")
        + lag_months

    ).to_timestamp("M")

    return result


# ==================================================
# 13. TERM SPREAD
# ==================================================

def calculate_term_spread(yield_10y, yield_3y):

    monthly_10y = to_monthly(
        yield_10y,
        method="mean"
    )

    monthly_3y = to_monthly(
        yield_3y,
        method="mean"
    )

    return (
        monthly_10y - monthly_3y
    ).rename("term_spread")


# ==================================================
# 14. BUILD MACRO FEATURE PANEL
# ==================================================

def build_macro_panel(
    raw_series,
    cutoff,
    feature_names=None
):

    if feature_names is None:
        feature_names = EXTENDED_FEATURES

    raw_series = raw_series.copy()

    if "term_spread" in feature_names:

        raw_series["term_spread"] = (
            calculate_term_spread(
                raw_series["bond_yield_10y"],
                raw_series["bond_yield_3y"]
            )
        )

    missing = [
        name for name in feature_names
        if name not in raw_series
    ]

    if missing:
        raise ValueError(
            f"Missing raw series: {missing}"
        )

    monthly_raw = {}
    features = {}

    for name in feature_names:

        spec = FEATURE_SPECS[name]

        monthly = to_monthly(
            raw_series[name],
            spec["aggregation"]
        )

        monthly_raw[name] = monthly

        transformed = transform_macro(
            monthly,
            spec["transform"]
        )

        adjusted = apply_publication_lag(
            transformed,
            spec["lag"]
        )

        features[name] = adjusted

    raw_df = pd.DataFrame(
        monthly_raw
    ).sort_index()

    feature_df = pd.DataFrame(
        features
    ).sort_index()

    monthly_index = pd.date_range(
        start=config.MACRO_START,
        end=cutoff,
        freq="ME"
    )

    raw_df = raw_df.loc[:cutoff]

    feature_df = feature_df.reindex(
        monthly_index
    )

    raw_df.index.name = "date"
    feature_df.index.name = "date"

    return raw_df, feature_df


# ==================================================
# 15. DATA QUALITY REPORT
# ==================================================

def quality_report(df):

    report = pd.DataFrame({

        "observations": df.notna().sum(),

        "missing": df.isna().sum(),

        "missing_pct": (
            df.isna().mean() * 100
        ).round(2),

        "first_valid": [
            df[c].first_valid_index()
            for c in df.columns
        ],

        "last_valid": [
            df[c].last_valid_index()
            for c in df.columns
        ],

        "mean": df.mean(),

        "std": df.std(),

        "min": df.min(),

        "max": df.max()

    })

    return report


# ==================================================
# 16. SAVE PROCESSED DATA
# ==================================================

def save_macro_panel(
    raw_df,
    feature_df,
    model_name="extended"
):

    raw_path = (
        MACRO_DIR
        / f"macro_raw_{model_name}.parquet"
    )

    feature_path = (
        PROCESSED_DIR
        / f"macro_features_{model_name}.parquet"
    )

    raw_df.to_parquet(
        raw_path,
        compression="zstd"
    )

    feature_df.to_parquet(
        feature_path,
        compression="zstd"
    )

    metadata = {

        "collected_at": (
            pd.Timestamp.now(tz="Asia/Seoul")
            .isoformat()
        ),

        "features": feature_df.columns.tolist(),

        "specifications": {

            name: FEATURE_SPECS[name]

            for name in feature_df.columns
        },

        "vintage_policy": (
            "Latest available revised observations"
        ),

        "publication_policy": (
            "Fixed conservative monthly lags"
        )
    }

    with open(
        PROCESSED_DIR
        / f"macro_metadata_{model_name}.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\nMacro panel saved.")
    print("Raw:", raw_path)
    print("Features:", feature_path)
    print("Shape:", feature_df.shape)
