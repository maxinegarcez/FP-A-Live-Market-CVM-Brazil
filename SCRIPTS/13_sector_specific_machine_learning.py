# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 15:08:02 2026

@author: maxin
"""

"""
====================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 13 - SECTOR-SPECIFIC MACHINE LEARNING
====================================================================

PREDICTIVE MARKET INTELLIGENCE

Regression:
    - Future cumulative asset returns

Classification:
    - Probability of positive future returns

Prediction horizons:
    - Short Term: 21 trading sessions
    - Medium Term: 63 trading sessions
    - Long Term: 252 trading sessions

Models:
    - Baseline
    - Ridge Regression / Logistic Regression
    - Decision Tree
    - Random Forest
    - Gradient Boosting
    - XGBoost

Methodology:
    - Global and sector-specific models
    - Asset-specific fallback for singleton sectors
    - Lagged market features
    - Purged chronological train/validation/test split
    - Training-only preprocessing
    - Validation-based model selection
    - Out-of-sample evaluation
    - Feature importance
    - Predictive stock ranking
    - Model governance

No new API requests.
No dependency installation.
No synthetic historical market observations.

====================================================================
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.dummy import (
    DummyRegressor,
    DummyClassifier
)

from sklearn.linear_model import (
    Ridge,
    LogisticRegression
)

from sklearn.tree import (
    DecisionTreeRegressor,
    DecisionTreeClassifier
)

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    brier_score_loss
)

from xgboost import (
    XGBRegressor,
    XGBClassifier
)

from IPython import get_ipython


# ==================================================================
# 01. CONFIGURATION
# ==================================================================

START_TIME_13 = time.perf_counter()

SAVE_OUTPUTS_13 = True
SAVE_MODELS_13 = True

PROJECT_ROOT_13 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_13 = PROJECT_ROOT_13 / "OUTPUT" / "REPORTS"
PLOTS_DIR_13 = PROJECT_ROOT_13 / "OUTPUT" / "PLOTS"
MODELS_DIR_13 = PROJECT_ROOT_13 / "OUTPUT" / "MODELS"

HORIZONS_13 = {
    "SHORT_TERM": 21,
    "MEDIUM_TERM": 63,
    "LONG_TERM": 252
}

TRADING_DAYS_13 = 252

TRAIN_RATIO_13 = 0.60
VALIDATION_RATIO_13 = 0.20

MIN_TRAIN_DATES_13 = 252
MIN_VALIDATION_DATES_13 = 60
MIN_TEST_DATES_13 = 60

MIN_TRAIN_ROWS_13 = 252
MIN_VALIDATION_ROWS_13 = 60
MIN_TEST_ROWS_13 = 60

MIN_CLASS_OBSERVATIONS_13 = 10

MIN_FEATURE_COVERAGE_13 = 0.80
MIN_ROW_FEATURE_COVERAGE_13 = 0.80

MIN_SECTOR_ASSETS_13 = 2

ENABLE_GLOBAL_MODELS_13 = True
ENABLE_SECTOR_MODELS_13 = True
ENABLE_SINGLE_ASSET_MODELS_13 = True

ENABLE_XGBOOST_13 = True

RANDOM_STATE_13 = 42

# Conservative resource usage for the existing notebook.
N_JOBS_13 = 2

N_ESTIMATORS_13 = 80
MAX_TREE_DEPTH_13 = 4

CLASSIFICATION_THRESHOLD_13 = 0.50

MAX_PREDICTION_STALENESS_SESSIONS_13 = 0

DPI_13 = 300

VALIDATIONS_13 = []
ERRORS_13 = []
WARNINGS_13 = []
REPORTS_13 = []
PLOTS_13 = []
SKIPPED_PLOTS_13 = []

MODEL_FILES_13 = []

SOURCE_DIMENSIONS_13 = {}

if SAVE_OUTPUTS_13:

    REPORTS_DIR_13.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOTS_DIR_13.mkdir(
        parents=True,
        exist_ok=True
    )

if SAVE_MODELS_13:

    MODELS_DIR_13.mkdir(
        parents=True,
        exist_ok=True
    )


# ==================================================================
# 02. UTILITY FUNCTIONS
# ==================================================================

def section_13(title):

    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def get_memory_13(name):

    namespaces = [globals()]

    ip = get_ipython()

    if ip is not None:

        namespaces.append(ip.user_ns)

        if hasattr(ip, "user_global_ns"):

            namespaces.append(ip.user_global_ns)

    for namespace in namespaces:

        if name in namespace:

            obj = namespace[name]

            if isinstance(obj, pd.DataFrame):

                SOURCE_DIMENSIONS_13[name] = obj.shape

                return obj.copy(deep=True)

            if isinstance(obj, pd.Series):

                SOURCE_DIMENSIONS_13[name] = obj.shape

                return obj.copy(deep=True)

            return obj

    raise NameError(
        f"Required memory source unavailable: {name}"
    )


def require_columns_13(df, columns, name):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise KeyError(
            f"{name}: missing columns {missing}"
        )


def normalize_dates_13(series):

    return pd.to_datetime(

        series,

        errors="coerce",

        utc=True

    ).dt.tz_convert(None).dt.normalize()


def safe_name_13(value):

    return "".join(

        char if char.isalnum() else "_"

        for char in str(value)
    )


def validate_13(name, conditions):

    series = pd.Series(

        conditions,

        dtype="boolean"

    ).fillna(False)

    tested = len(series)
    passed = int(series.sum())
    failed = tested - passed

    VALIDATIONS_13.append({

        "VALIDATION": name,
        "TESTED": tested,
        "PASSED": passed,
        "FAILED": failed,

        "STATUS": (

            "NOT_TESTED"
            if tested == 0

            else "PASSED"
            if failed == 0

            else "FAILED"
        )
    })


def finish_plot_13(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_13:

        fig.savefig(

            PLOTS_DIR_13
            / f"{number:03d}_{name}.png",

            dpi=DPI_13,

            bbox_inches="tight"
        )

    PLOTS_13.append(number)

    plt.show()
    plt.close(fig)


def save_report_13(df, filename):

    if SAVE_OUTPUTS_13:

        df.to_csv(

            REPORTS_DIR_13 / filename,

            index=False,

            encoding="utf-8-sig"
        )

        REPORTS_13.append(filename)


# ==================================================================
# 03. EXECUTION HEADER
# ==================================================================

section_13(
    "SCRIPT 13 - SECTOR-SPECIFIC MACHINE LEARNING"
)

print("Execution timestamp:", pd.Timestamp.now())
print("Project root:", PROJECT_ROOT_13)
print("Save outputs:", SAVE_OUTPUTS_13)
print("Save models:", SAVE_MODELS_13)

print("Prediction horizons:", HORIZONS_13)
print("Parallel jobs:", N_JOBS_13)

print("Additional API requests: DISABLED")
print("Dependency installation: DISABLED")


# ==================================================================
# 04. MEMORY SOURCES
# ==================================================================

section_13(
    "IN-MEMORY SOURCE VALIDATION"
)

source_technical_13 = get_memory_13(
    "df_10_technical"
)

source_features_13 = get_memory_13(
    "df_10_features"
)

source_risk_13 = get_memory_13(
    "df_11_rolling_risk"
)

source_assets_13 = get_memory_13(
    "df_11_asset_master"
)

require_columns_13(

    source_technical_13,

    [
        "DATE",
        "TICKER",
        "ADJ_CLOSE",
        "DAILY_RETURN",
        "BENCHMARK_RETURN"
    ],

    "df_10_technical"
)

require_columns_13(

    source_features_13,

    [
        "DATE",
        "TICKER",
        "FEATURE_SOURCE_DATE",
        "FEATURE_TIMING_VALID"
    ],

    "df_10_features"
)

require_columns_13(

    source_risk_13,

    [
        "DATE",
        "TICKER",
        "ESTIMATION_END_DATE",
        "FORECAST_TIMING_VALID"
    ],

    "df_11_rolling_risk"
)

require_columns_13(

    source_assets_13,

    [
        "TICKER",
        "COMPANY",
        "SECTOR"
    ],

    "df_11_asset_master"
)

for name, dimensions in SOURCE_DIMENSIONS_13.items():

    print(

        f"{name:<35}",

        dimensions,

        "OK"
    )


# ==================================================================
# 05. MARKET PANEL PREPARATION
# ==================================================================

section_13(
    "MARKET PANEL PREPARATION"
)

df_13_asset_master = (

    source_assets_13[

        ["TICKER", "COMPANY", "SECTOR"]

    ].drop_duplicates()
)

if df_13_asset_master["TICKER"].duplicated().any():

    raise ValueError(
        "Conflicting asset metadata"
    )

df_13_asset_master = (

    df_13_asset_master.dropna(

        subset=["TICKER", "COMPANY", "SECTOR"]
    )
)

eligible_tickers_13 = (

    df_13_asset_master["TICKER"].tolist()
)

df_13_market = source_technical_13[

    [

        "DATE",

        "TICKER",

        "ADJ_CLOSE",

        "DAILY_RETURN",

        "BENCHMARK_RETURN"
    ]

].copy()

df_13_market["DATE"] = normalize_dates_13(

    df_13_market["DATE"]
)

df_13_market = df_13_market.loc[

    df_13_market["TICKER"].isin(

        eligible_tickers_13
    )
]

df_13_market = df_13_market.dropna(

    subset=["DATE", "TICKER"]
)

for col in [

    "ADJ_CLOSE",

    "DAILY_RETURN",

    "BENCHMARK_RETURN"
]:

    df_13_market[col] = pd.to_numeric(

        df_13_market[col],

        errors="coerce"
    )

df_13_market = df_13_market.replace(

    [np.inf, -np.inf],

    np.nan
)

df_13_market["ADJ_CLOSE"] = (

    df_13_market["ADJ_CLOSE"].where(

        df_13_market["ADJ_CLOSE"].gt(0)
    )
)

df_13_market["DAILY_RETURN"] = (

    df_13_market["DAILY_RETURN"].where(

        df_13_market["DAILY_RETURN"].gt(-1)
    )
)

if df_13_market.duplicated(

    ["DATE", "TICKER"]

).any():

    raise ValueError(
        "Duplicated market observations"
    )

df_13_market = (

    df_13_market.sort_values(

        ["TICKER", "DATE"]
    )
)

market_calendar_13 = pd.DatetimeIndex(

    sorted(df_13_market["DATE"].unique())
)

latest_market_date_13 = market_calendar_13.max()

print("Eligible assets:", len(eligible_tickers_13))
print("Market observations:", len(df_13_market))
print("Market calendar:", len(market_calendar_13))
print("Latest market date:", latest_market_date_13)


# ==================================================================
# 06. TECHNICAL FEATURE PREPARATION
# ==================================================================

section_13(
    "TECHNICAL FEATURE PREPARATION"
)

source_features_13["DATE"] = normalize_dates_13(

    source_features_13["DATE"]
)

source_features_13["FEATURE_SOURCE_DATE"] = (

    normalize_dates_13(

        source_features_13["FEATURE_SOURCE_DATE"]
    )
)

technical_timing_valid_13 = (

    source_features_13["FEATURE_TIMING_VALID"]

    .eq(True)

    &

    source_features_13["FEATURE_SOURCE_DATE"]

    .lt(source_features_13["DATE"])
)

source_features_13 = source_features_13.loc[

    technical_timing_valid_13

].copy()

# Only explicitly lagged numeric technical features.
# Metadata, labels and readiness flags are excluded.

technical_feature_names_13 = [

    col

    for col in source_features_13.columns

    if (

        "LAG1" in col.upper()

        or "LAG_1" in col.upper()
    )

    and pd.api.types.is_numeric_dtype(

        source_features_13[col]
    )

    and not pd.api.types.is_bool_dtype(

        source_features_13[col]
    )

    and not any(

        forbidden in col.upper()

        for forbidden in [

            "TARGET",

            "FUTURE",

            "FORWARD",

            "LABEL",

            "PREDICTED",

            "FORECAST",

            "READY",

            "VALID"
        ]
    )
]

# Explicitly constructed lagged market features provide
# a controlled fallback if technical column names differ.

technical_feature_names_13 = list(

    dict.fromkeys(technical_feature_names_13)
)

df_13_technical_features = (

    source_features_13[

        [

            "DATE",

            "TICKER",

            "FEATURE_SOURCE_DATE"
        ]

        + technical_feature_names_13

    ].copy()
)

if df_13_technical_features.duplicated(

    ["DATE", "TICKER"]

).any():

    raise ValueError(
        "Duplicated technical features"
    )

technical_rename_13 = {

    col: f"TECH_{col}"

    for col in technical_feature_names_13
}

df_13_technical_features = (

    df_13_technical_features.rename(

        columns=technical_rename_13
    )
)

technical_feature_names_13 = list(

    technical_rename_13.values()
)

print(

    "Existing lagged technical features:",

    len(technical_feature_names_13)
)


# ==================================================================
# 07. CONTROLLED MARKET FEATURE ENGINEERING
# ==================================================================

section_13(
    "CONTROLLED MARKET FEATURE ENGINEERING"
)

market_feature_records_13 = []

market_feature_names_13 = [

    "RETURN_LAG1",

    "RETURN_LAG2",

    "RETURN_LAG5",

    "MOMENTUM_5_LAG1",

    "MOMENTUM_21_LAG1",

    "MOMENTUM_63_LAG1",

    "MOMENTUM_126_LAG1",

    "VOLATILITY_21_LAG1",

    "VOLATILITY_63_LAG1",

    "VOLATILITY_126_LAG1",

    "PRICE_SMA20_RATIO_LAG1",

    "PRICE_SMA50_RATIO_LAG1",

    "PRICE_SMA200_RATIO_LAG1",

    "DRAWDOWN_252_LAG1",

    "BENCHMARK_RETURN_LAG1",

    "ACTIVE_RETURN_LAG1",

    "ROLLING_BETA_63_LAG1",

    "ROLLING_CORRELATION_63_LAG1"
]

for ticker, group in df_13_market.groupby("TICKER"):

    group = (

        group.set_index("DATE")

        .reindex(market_calendar_13)
    )

    price = group["ADJ_CLOSE"]

    returns = group["DAILY_RETURN"]

    benchmark = group["BENCHMARK_RETURN"]

    features = pd.DataFrame(

        index=market_calendar_13
    )

    features["RETURN_LAG1"] = returns.shift(1)
    features["RETURN_LAG2"] = returns.shift(2)
    features["RETURN_LAG5"] = returns.shift(5)

    for window in [5, 21, 63, 126]:

        complete_window = (

            price.notna()

            .rolling(

                window + 1,

                min_periods=window + 1
            )

            .sum()

            .eq(window + 1)
        )

        momentum = (

            price / price.shift(window) - 1
        ).where(complete_window)

        features[

            f"MOMENTUM_{window}_LAG1"

        ] = momentum.shift(1)

    for window in [21, 63, 126]:

        features[

            f"VOLATILITY_{window}_LAG1"

        ] = (

            returns.rolling(

                window,

                min_periods=window

            ).std(ddof=1)

            * np.sqrt(TRADING_DAYS_13)

        ).shift(1)

    for window in [20, 50, 200]:

        moving_average = price.rolling(

            window,

            min_periods=window

        ).mean()

        features[

            f"PRICE_SMA{window}_RATIO_LAG1"

        ] = (

            price / moving_average

        ).shift(1)

    rolling_peak = price.rolling(

        252,

        min_periods=252

    ).max()

    features["DRAWDOWN_252_LAG1"] = (

        price / rolling_peak - 1

    ).shift(1)

    features["BENCHMARK_RETURN_LAG1"] = (

        benchmark.shift(1)
    )

    features["ACTIVE_RETURN_LAG1"] = (

        returns - benchmark

    ).shift(1)

    rolling_covariance = returns.rolling(

        63,

        min_periods=63

    ).cov(benchmark)

    rolling_market_variance = benchmark.rolling(

        63,

        min_periods=63

    ).var()

    features["ROLLING_BETA_63_LAG1"] = (

        rolling_covariance

        / rolling_market_variance.where(

            rolling_market_variance.gt(1e-12)
        )

    ).shift(1)

    features["ROLLING_CORRELATION_63_LAG1"] = (

        returns.rolling(

            63,

            min_periods=63

        ).corr(benchmark)

    ).shift(1)

    features["DATE"] = features.index
    features["TICKER"] = ticker

    features["MARKET_FEATURE_SOURCE_DATE"] = (

        pd.Series(

            market_calendar_13,

            index=market_calendar_13

        ).shift(1)
    )

    market_feature_records_13.append(

        features.reset_index(drop=True)
    )

df_13_market_features = pd.concat(

    market_feature_records_13,

    ignore_index=True
)

print(

    "Controlled market features:",

    len(market_feature_names_13)
)


# ==================================================================
# 08. HISTORICAL RISK FEATURES
# ==================================================================

section_13(
    "HISTORICAL RISK FEATURE PREPARATION"
)

source_risk_13["DATE"] = normalize_dates_13(

    source_risk_13["DATE"]
)

source_risk_13["ESTIMATION_END_DATE"] = (

    normalize_dates_13(

        source_risk_13["ESTIMATION_END_DATE"]
    )
)

risk_timing_valid_13 = (

    source_risk_13["FORECAST_TIMING_VALID"]

    .eq(True)

    &

    source_risk_13["ESTIMATION_END_DATE"]

    .lt(source_risk_13["DATE"])
)

risk_feature_candidates_13 = [

    "VOLATILITY_63_ANN_PCT",

    "HIST_VAR_95",

    "HIST_ES_95",

    "HIST_VAR_99",

    "HIST_ES_99",

    "PARAM_VAR_95",

    "PARAM_ES_95",

    "PARAM_VAR_99",

    "PARAM_ES_99"
]

available_risk_features_13 = [

    col

    for col in risk_feature_candidates_13

    if col in source_risk_13.columns
]

df_13_risk_features = source_risk_13.loc[

    risk_timing_valid_13,

    [

        "DATE",

        "TICKER",

        "ESTIMATION_END_DATE"
    ]

    + available_risk_features_13

].copy()

if df_13_risk_features.duplicated(

    ["DATE", "TICKER"]

).any():

    raise ValueError(
        "Duplicated rolling risk observations"
    )

risk_rename_13 = {

    col: f"RISK_{col}"

    for col in available_risk_features_13
}

df_13_risk_features = (

    df_13_risk_features.rename(

        columns=risk_rename_13
    )
)

risk_feature_names_13 = list(

    risk_rename_13.values()
)

print(

    "Historical risk features:",

    len(risk_feature_names_13)
)


# ==================================================================
# 09. FEATURE INTEGRATION
# ==================================================================

section_13(
    "INTEGRATED MACHINE LEARNING FEATURE PANEL"
)

df_13_feature_panel = (

    df_13_market.merge(

        df_13_market_features,

        on=["DATE", "TICKER"],

        how="left",

        validate="one_to_one"
    )
)

df_13_feature_panel = (

    df_13_feature_panel.merge(

        df_13_technical_features,

        on=["DATE", "TICKER"],

        how="left",

        validate="one_to_one"
    )
)

df_13_feature_panel = (

    df_13_feature_panel.merge(

        df_13_risk_features,

        on=["DATE", "TICKER"],

        how="left",

        validate="one_to_one"
    )
)

df_13_feature_panel = (

    df_13_feature_panel.merge(

        df_13_asset_master,

        on="TICKER",

        how="left",

        validate="many_to_one"
    )
)

FEATURE_COLUMNS_13 = list(

    dict.fromkeys(

        market_feature_names_13

        + technical_feature_names_13

        + risk_feature_names_13
    )
)

for col in FEATURE_COLUMNS_13:

    df_13_feature_panel[col] = pd.to_numeric(

        df_13_feature_panel[col],

        errors="coerce"
    )

df_13_feature_panel[FEATURE_COLUMNS_13] = (

    df_13_feature_panel[FEATURE_COLUMNS_13]

    .replace([np.inf, -np.inf], np.nan)
)

df_13_feature_panel["FEATURE_TIMING_VALID_13"] = (

    df_13_feature_panel["MARKET_FEATURE_SOURCE_DATE"]

    .lt(df_13_feature_panel["DATE"])

    &

    (

        df_13_feature_panel["FEATURE_SOURCE_DATE"]

        .isna()

        |

        df_13_feature_panel["FEATURE_SOURCE_DATE"]

        .lt(df_13_feature_panel["DATE"])
    )

    &

    (

        df_13_feature_panel["ESTIMATION_END_DATE"]

        .isna()

        |

        df_13_feature_panel["ESTIMATION_END_DATE"]

        .lt(df_13_feature_panel["DATE"])
    )
)

df_13_feature_panel["FEATURE_COVERAGE_PCT"] = (

    df_13_feature_panel[FEATURE_COLUMNS_13]

    .notna()

    .mean(axis=1)

    * 100
)

df_13_feature_panel["POINT_IN_TIME_READY"] = False

df_13_feature_panel["PRODUCTION_READY"] = False

df_13_feature_coverage = pd.DataFrame({

    "FEATURE": FEATURE_COLUMNS_13,

    "AVAILABLE_OBSERVATIONS": [

        df_13_feature_panel[col].count()

        for col in FEATURE_COLUMNS_13
    ],

    "COVERAGE_PCT": [

        df_13_feature_panel[col].notna().mean() * 100

        for col in FEATURE_COLUMNS_13
    ]
})

print("Integrated panel:", df_13_feature_panel.shape)

print("Candidate features:", len(FEATURE_COLUMNS_13))

print("Macroeconomic publication-sensitive features: EXCLUDED")
print("Fundamental valuation features: EXCLUDED")
print("Historical data vintage audit: PENDING")


# ==================================================================
# 10. TARGET ENGINEERING
# ==================================================================

section_13(
    "MULTI-HORIZON TARGET ENGINEERING"
)

target_records_13 = []

calendar_series_13 = pd.Series(

    market_calendar_13,

    index=market_calendar_13
)

for ticker, group in df_13_market.groupby("TICKER"):

    group = (

        group.set_index("DATE")

        .reindex(market_calendar_13)
    )

    price = group["ADJ_CLOSE"]

    for horizon_name, horizon in HORIZONS_13.items():

        # Features at date t use information through t-1.
        #
        # Target starts at the adjusted close of date t
        # and ends at the adjusted close of t+h.
        #
        # This is a conservative close-to-close forecast.

        target_end_date = calendar_series_13.shift(

            -horizon
        )

        future_price = price.shift(-horizon)

        future_return = (

            future_price / price - 1
        )

        target = pd.DataFrame({

            "DATE": market_calendar_13,

            "TICKER": ticker,

            "HORIZON": horizon_name,

            "HORIZON_SESSIONS": horizon,

            "TARGET_START_PRICE": price.to_numpy(),

            "TARGET_END_PRICE": future_price.to_numpy(),

            "TARGET_END_DATE": target_end_date.to_numpy(),

            "TARGET_RETURN": future_return.to_numpy()
        })

        target["TARGET_CLASS"] = np.where(

            target["TARGET_RETURN"].notna(),

            (

                target["TARGET_RETURN"] > 0

            ).astype(int),

            np.nan
        )

        target_records_13.append(target)

df_13_targets = pd.concat(

    target_records_13,

    ignore_index=True
)

df_13_targets = df_13_targets.replace(

    [np.inf, -np.inf],

    np.nan
)

df_13_targets["TARGET_AVAILABLE"] = (

    df_13_targets["TARGET_RETURN"].notna()

    &

    df_13_targets["TARGET_END_DATE"].notna()

    &

    df_13_targets["TARGET_END_DATE"]

    .gt(df_13_targets["DATE"])

    &

    df_13_targets["TARGET_RETURN"].gt(-1)
)

df_13_ml_panel = (

    df_13_feature_panel.merge(

        df_13_targets,

        on=["DATE", "TICKER"],

        how="inner",

        validate="one_to_many"
    )
)

df_13_target_summary = (

    df_13_ml_panel.loc[

        df_13_ml_panel["TARGET_AVAILABLE"]

    ].groupby(

        ["HORIZON", "HORIZON_SESSIONS"],

        as_index=False

    ).agg(

        OBSERVATIONS=("TARGET_RETURN", "count"),

        ASSETS=("TICKER", "nunique"),

        MEAN_RETURN=("TARGET_RETURN", "mean"),

        POSITIVE_RETURN_RATE=("TARGET_CLASS", "mean")
    )
)

df_13_target_summary["MEAN_RETURN_PCT"] = (

    df_13_target_summary["MEAN_RETURN"] * 100
)

df_13_target_summary["POSITIVE_RETURN_RATE_PCT"] = (

    df_13_target_summary["POSITIVE_RETURN_RATE"] * 100
)

print(

    df_13_target_summary.to_string(index=False)
)


# ==================================================================
# 11. MODELING UNIVERSE
# ==================================================================

section_13(
    "GLOBAL AND SECTOR MODELING UNIVERSE"
)

model_groups_13 = []

if ENABLE_GLOBAL_MODELS_13:

    model_groups_13.append({

        "GROUP_ID": "GLOBAL",

        "GROUP_TYPE": "GLOBAL",

        "SECTOR": "ALL_SECTORS",

        "TICKERS": eligible_tickers_13
    })

for sector, group in df_13_asset_master.groupby("SECTOR"):

    tickers = group["TICKER"].tolist()

    if (

        len(tickers) >= MIN_SECTOR_ASSETS_13

        and ENABLE_SECTOR_MODELS_13
    ):

        model_groups_13.append({

            "GROUP_ID": f"SECTOR::{sector}",

            "GROUP_TYPE": "SECTOR",

            "SECTOR": sector,

            "TICKERS": tickers
        })

    elif ENABLE_SINGLE_ASSET_MODELS_13:

        for ticker in tickers:

            model_groups_13.append({

                "GROUP_ID": f"ASSET::{ticker}",

                "GROUP_TYPE": "ASSET_SPECIFIC",

                "SECTOR": sector,

                "TICKERS": [ticker]
            })

df_13_model_groups = pd.DataFrame([

    {

        "GROUP_ID": group["GROUP_ID"],

        "GROUP_TYPE": group["GROUP_TYPE"],

        "SECTOR": group["SECTOR"],

        "ASSETS": len(group["TICKERS"]),

        "TICKERS": ", ".join(group["TICKERS"]),

        "SECTOR_REPRESENTATION": (

            "PILOT_MULTI_ASSET"

            if group["GROUP_TYPE"] == "SECTOR"

            else "SINGLE_ASSET_NOT_SECTOR"

            if group["GROUP_TYPE"] == "ASSET_SPECIFIC"

            else "GLOBAL_PILOT"
        )
    }

    for group in model_groups_13
])

print(

    df_13_model_groups.to_string(index=False)
)


# ==================================================================
# 12. MODEL FACTORIES
# ==================================================================

def regression_models_13():

    models = {

        "BASELINE": DummyRegressor(

            strategy="mean"
        ),

        "RIDGE": Ridge(

            alpha=10.0
        ),

        "DECISION_TREE": DecisionTreeRegressor(

            max_depth=MAX_TREE_DEPTH_13,

            min_samples_leaf=30,

            random_state=RANDOM_STATE_13
        ),

        "RANDOM_FOREST": RandomForestRegressor(

            n_estimators=N_ESTIMATORS_13,

            max_depth=MAX_TREE_DEPTH_13 + 2,

            min_samples_leaf=20,

            max_features=0.70,

            n_jobs=N_JOBS_13,

            random_state=RANDOM_STATE_13
        ),

        "GRADIENT_BOOSTING": GradientBoostingRegressor(

            n_estimators=N_ESTIMATORS_13,

            learning_rate=0.05,

            max_depth=3,

            min_samples_leaf=20,

            random_state=RANDOM_STATE_13
        )
    }

    if ENABLE_XGBOOST_13:

        models["XGBOOST"] = XGBRegressor(

            objective="reg:squarederror",

            n_estimators=N_ESTIMATORS_13,

            max_depth=3,

            learning_rate=0.05,

            subsample=0.80,

            colsample_bytree=0.80,

            reg_lambda=5.0,

            tree_method="hist",

            n_jobs=N_JOBS_13,

            random_state=RANDOM_STATE_13,

            verbosity=0
        )

    return models


def classification_models_13():

    models = {

        "BASELINE": DummyClassifier(

            strategy="prior"
        ),

        "LOGISTIC_REGRESSION": LogisticRegression(

            C=0.10,

            max_iter=1000,

            random_state=RANDOM_STATE_13
        ),

        "DECISION_TREE": DecisionTreeClassifier(

            max_depth=MAX_TREE_DEPTH_13,

            min_samples_leaf=30,

            random_state=RANDOM_STATE_13
        ),

        "RANDOM_FOREST": RandomForestClassifier(

            n_estimators=N_ESTIMATORS_13,

            max_depth=MAX_TREE_DEPTH_13 + 2,

            min_samples_leaf=20,

            max_features=0.70,

            n_jobs=N_JOBS_13,

            random_state=RANDOM_STATE_13
        ),

        "GRADIENT_BOOSTING": GradientBoostingClassifier(

            n_estimators=N_ESTIMATORS_13,

            learning_rate=0.05,

            max_depth=3,

            min_samples_leaf=20,

            random_state=RANDOM_STATE_13
        )
    }

    if ENABLE_XGBOOST_13:

        models["XGBOOST"] = XGBClassifier(

            objective="binary:logistic",

            eval_metric="logloss",

            n_estimators=N_ESTIMATORS_13,

            max_depth=3,

            learning_rate=0.05,

            subsample=0.80,

            colsample_bytree=0.80,

            reg_lambda=5.0,

            tree_method="hist",

            n_jobs=N_JOBS_13,

            random_state=RANDOM_STATE_13,

            verbosity=0
        )

    return models


def build_pipeline_13(model):

    return Pipeline([

        (

            "imputer",

            SimpleImputer(

                strategy="median"
            )
        ),

        (

            "scaler",

            StandardScaler()
        ),

        (

            "model",

            clone(model)
        )
    ])


# ==================================================================
# 13. EVALUATION FUNCTIONS
# ==================================================================

def regression_metrics_13(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)

    y_pred = np.asarray(y_pred, dtype=float)

    if (

        np.std(y_true) > 1e-12

        and np.std(y_pred) > 1e-12
    ):

        spearman = spearmanr(

            y_true,

            y_pred

        ).statistic

    else:

        spearman = np.nan

    return {

        "MAE": mean_absolute_error(

            y_true,

            y_pred
        ),

        "RMSE": np.sqrt(

            mean_squared_error(

                y_true,

                y_pred
            )
        ),

        "R2": r2_score(

            y_true,

            y_pred
        ),

        "MEDIAN_ABSOLUTE_ERROR":

            median_absolute_error(

                y_true,

                y_pred
            ),

        "DIRECTIONAL_ACCURACY": np.mean(

            (y_true > 0) == (y_pred > 0)
        ),

        "SPEARMAN_CORRELATION": spearman,

        "MEAN_FORECAST_BIAS": np.mean(

            y_pred - y_true
        )
    }


def classification_metrics_13(y_true, probabilities):

    y_true = np.asarray(

        y_true,

        dtype=int
    )

    probabilities = np.asarray(

        probabilities,

        dtype=float
    )

    predictions = (

        probabilities >= CLASSIFICATION_THRESHOLD_13

    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        predictions,

        labels=[0, 1]

    ).ravel()

    both_classes = len(np.unique(y_true)) == 2

    return {

        "ACCURACY": accuracy_score(

            y_true,

            predictions
        ),

        "BALANCED_ACCURACY":

            balanced_accuracy_score(

                y_true,

                predictions
            )

            if both_classes else np.nan,

        "PRECISION": precision_score(

            y_true,

            predictions,

            zero_division=0
        ),

        "RECALL": recall_score(

            y_true,

            predictions,

            zero_division=0
        ),

        "F1_SCORE": f1_score(

            y_true,

            predictions,

            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(

            y_true,

            probabilities
        )

        if both_classes else np.nan,

        "PR_AUC": average_precision_score(

            y_true,

            probabilities
        )

        if both_classes else np.nan,

        "BRIER_SCORE": brier_score_loss(

            y_true,

            probabilities
        ),

        "TRUE_NEGATIVES": tn,

        "FALSE_POSITIVES": fp,

        "FALSE_NEGATIVES": fn,

        "TRUE_POSITIVES": tp,

        "POSITIVE_CLASS_RATE": y_true.mean()
    }


def predict_probability_13(model, X):

    classes = list(

        model.named_steps["model"].classes_
    )

    if 1 not in classes:

        raise ValueError(
            "Positive class unavailable"
        )

    positive_position = classes.index(1)

    return model.predict_proba(X)[

        :, positive_position
    ]


def extract_importance_13(model, features):

    estimator = model.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):

        values = np.asarray(

            estimator.feature_importances_

        ).ravel()

        method = "TREE_NATIVE_IMPORTANCE"

    elif hasattr(estimator, "coef_"):

        values = np.abs(

            np.asarray(estimator.coef_)

        ).ravel()

        method = "STANDARDIZED_ABSOLUTE_COEFFICIENT"

    else:

        return []

    if len(values) != len(features):

        return []

    total = values.sum()

    if total <= 1e-12:

        return []

    normalized = values / total

    return [

        {

            "FEATURE": feature,

            "IMPORTANCE": importance,

            "IMPORTANCE_METHOD": method
        }

        for feature, importance in zip(

            features,

            normalized
        )
    ]


# ==================================================================
# 14. PURGED CHRONOLOGICAL SPLIT
# ==================================================================

section_13(
    "PURGED CHRONOLOGICAL SAMPLE DESIGN"
)

split_definitions_13 = {}

split_records_13 = []

for horizon_name, horizon in HORIZONS_13.items():

    horizon_data = df_13_ml_panel.loc[

        df_13_ml_panel["HORIZON"].eq(horizon_name)

        &

        df_13_ml_panel["TARGET_AVAILABLE"]

        &

        df_13_ml_panel["FEATURE_TIMING_VALID_13"]

        &

        df_13_ml_panel["ADJ_CLOSE"].notna()
    ]

    dates = pd.DatetimeIndex(

        sorted(horizon_data["DATE"].unique())
    )

    if len(dates) < 3:

        continue

    train_boundary = int(

        len(dates) * TRAIN_RATIO_13
    )

    validation_boundary = int(

        len(dates)

        * (TRAIN_RATIO_13 + VALIDATION_RATIO_13)
    )

    validation_start = dates[train_boundary]

    test_start = dates[validation_boundary]

    split_definitions_13[horizon_name] = {

        "VALIDATION_START": validation_start,

        "TEST_START": test_start
    }

    split_records_13.append({

        "HORIZON": horizon_name,

        "HORIZON_SESSIONS": horizon,

        "VALIDATION_START": validation_start,

        "TEST_START": test_start,

        "LABELED_DATES": len(dates),

        "PURGE_METHOD":

            "TARGET_END_BEFORE_NEXT_SAMPLE_START"
    })

df_13_split_design = pd.DataFrame(

    split_records_13
)

print(

    df_13_split_design.to_string(index=False)
)


# ==================================================================
# 15. TRAINING AND EVALUATION ENGINE
# ==================================================================

section_13(
    "MACHINE LEARNING TRAINING ENGINE"
)

metric_records_13 = []
prediction_records_13 = []
importance_records_13 = []
selection_records_13 = []
sample_records_13 = []
eligibility_records_13 = []
feature_selection_records_13 = []

models_13 = {}
model_metadata_13 = {}

total_groups_13 = len(model_groups_13)

total_experiments_13 = (

    total_groups_13 * len(HORIZONS_13)
)

experiment_number_13 = 0

for group in model_groups_13:

    group_id = group["GROUP_ID"]

    group_type = group["GROUP_TYPE"]

    sector = group["SECTOR"]

    tickers = group["TICKERS"]

    for horizon_name, horizon in HORIZONS_13.items():

        experiment_number_13 += 1

        experiment_id = (

            f"{group_id}::{horizon_name}"
        )

        print(

            "\n",

            f"[{experiment_number_13}/{total_experiments_13}]",

            experiment_id
        )

        if horizon_name not in split_definitions_13:

            eligibility_records_13.append({

                "EXPERIMENT_ID": experiment_id,

                "STATUS": "SKIPPED",

                "REASON": "Split unavailable"
            })

            continue

        data = df_13_ml_panel.loc[

            df_13_ml_panel["TICKER"].isin(tickers)

            &

            df_13_ml_panel["HORIZON"].eq(horizon_name)

            &

            df_13_ml_panel["TARGET_AVAILABLE"]

            &

            df_13_ml_panel["FEATURE_TIMING_VALID_13"]

            &

            df_13_ml_panel["ADJ_CLOSE"].notna()

        ].copy()

        data = data.sort_values(

            ["DATE", "TICKER"]
        )

        validation_start = split_definitions_13[

            horizon_name

        ]["VALIDATION_START"]

        test_start = split_definitions_13[

            horizon_name

        ]["TEST_START"]

        # Purge observations whose future target
        # crosses the next sample boundary.

        train = data.loc[

            data["DATE"].lt(validation_start)

            &

            data["TARGET_END_DATE"].lt(validation_start)

        ].copy()

        validation = data.loc[

            data["DATE"].ge(validation_start)

            &

            data["DATE"].lt(test_start)

            &

            data["TARGET_END_DATE"].lt(test_start)

        ].copy()

        test = data.loc[

            data["DATE"].ge(test_start)

        ].copy()

        # Feature selection is based exclusively
        # on training availability and variance.

        selected_features = [

            col

            for col in FEATURE_COLUMNS_13

            if (

                len(train) > 0

                and train[col].notna().mean()

                >= MIN_FEATURE_COVERAGE_13

                and train[col].nunique(dropna=True) > 1
            )
        ]

        if selected_features:

            train = train.loc[

                train[selected_features]

                .notna()

                .mean(axis=1)

                .ge(MIN_ROW_FEATURE_COVERAGE_13)
            ]

            validation = validation.loc[

                validation[selected_features]

                .notna()

                .mean(axis=1)

                .ge(MIN_ROW_FEATURE_COVERAGE_13)
            ]

            test = test.loc[

                test[selected_features]

                .notna()

                .mean(axis=1)

                .ge(MIN_ROW_FEATURE_COVERAGE_13)
            ]

        train_dates = train["DATE"].nunique()

        validation_dates = validation["DATE"].nunique()

        test_dates = test["DATE"].nunique()

        eligible = bool(

            len(selected_features) >= 5

            and len(train) >= MIN_TRAIN_ROWS_13

            and len(validation) >= MIN_VALIDATION_ROWS_13

            and len(test) >= MIN_TEST_ROWS_13

            and train_dates >= MIN_TRAIN_DATES_13

            and validation_dates >= MIN_VALIDATION_DATES_13

            and test_dates >= MIN_TEST_DATES_13
        )

        eligibility_records_13.append({

            "EXPERIMENT_ID": experiment_id,

            "GROUP_ID": group_id,

            "GROUP_TYPE": group_type,

            "SECTOR": sector,

            "HORIZON": horizon_name,

            "HORIZON_SESSIONS": horizon,

            "TRAIN_ROWS": len(train),

            "VALIDATION_ROWS": len(validation),

            "TEST_ROWS": len(test),

            "TRAIN_DATES": train_dates,

            "VALIDATION_DATES": validation_dates,

            "TEST_DATES": test_dates,

            "SELECTED_FEATURES": len(selected_features),

            "STATUS": "ELIGIBLE" if eligible else "SKIPPED",

            "REASON": (

                "Sample requirements satisfied"

                if eligible

                else "Insufficient purged sample or features"
            )
        })

        if not eligible:

            print("SKIPPED: insufficient purged sample")

            continue

        for sample_name, sample in [

            ("TRAIN", train),

            ("VALIDATION", validation),

            ("TEST", test)
        ]:

            sample_records_13.append({

                "EXPERIMENT_ID": experiment_id,

                "SAMPLE": sample_name,

                "ROWS": len(sample),

                "UNIQUE_DATES": sample["DATE"].nunique(),

                "START_DATE": sample["DATE"].min(),

                "END_DATE": sample["DATE"].max(),

                "MAX_TARGET_END_DATE":

                    sample["TARGET_END_DATE"].max(),

                "ASSETS": sample["TICKER"].nunique()
            })

        for feature in selected_features:

            feature_selection_records_13.append({

                "EXPERIMENT_ID": experiment_id,

                "FEATURE": feature,

                "TRAIN_COVERAGE_PCT":

                    train[feature].notna().mean() * 100,

                "SELECTION_SAMPLE": "TRAIN_ONLY"
            })

        X_train = train[selected_features]

        X_validation = validation[selected_features]

        X_test = test[selected_features]

        for problem in [

            "REGRESSION",

            "CLASSIFICATION"
        ]:

            if problem == "REGRESSION":

                y_train = train["TARGET_RETURN"]

                y_validation = validation["TARGET_RETURN"]

                y_test = test["TARGET_RETURN"]

                candidates = regression_models_13()

                selection_metric = "MAE"

            else:

                y_train = train["TARGET_CLASS"].astype(int)

                y_validation = validation["TARGET_CLASS"].astype(int)

                y_test = test["TARGET_CLASS"].astype(int)

                class_counts = y_train.value_counts()

                validation_counts = y_validation.value_counts()

                if (

                    len(class_counts) < 2

                    or class_counts.min()

                    < MIN_CLASS_OBSERVATIONS_13

                    or len(validation_counts) < 2
                ):

                    WARNINGS_13.append({

                        "EXPERIMENT_ID": experiment_id,

                        "COMPONENT": problem,

                        "WARNING":

                            "Insufficient class representation"
                    })

                    continue

                candidates = classification_models_13()

                selection_metric = "BRIER_SCORE"

            validation_candidates = []

            for model_name, estimator in candidates.items():

                model_start = time.perf_counter()

                try:

                    pipeline = build_pipeline_13(

                        estimator
                    )

                    pipeline.fit(

                        X_train,

                        y_train
                    )

                    if problem == "REGRESSION":

                        prediction = pipeline.predict(

                            X_validation
                        )

                        metrics = regression_metrics_13(

                            y_validation,

                            prediction
                        )

                    else:

                        prediction = predict_probability_13(

                            pipeline,

                            X_validation
                        )

                        metrics = classification_metrics_13(

                            y_validation,

                            prediction
                        )

                    score = metrics[selection_metric]

                    if not np.isfinite(score):

                        raise ValueError(

                            "Nonfinite selection metric"
                        )

                    metric_records_13.append({

                        "EXPERIMENT_ID": experiment_id,

                        "GROUP_ID": group_id,

                        "GROUP_TYPE": group_type,

                        "SECTOR": sector,

                        "HORIZON": horizon_name,

                        "HORIZON_SESSIONS": horizon,

                        "PROBLEM": problem,

                        "MODEL": model_name,

                        "SAMPLE": "VALIDATION",

                        "OBSERVATIONS": len(validation),

                        "UNIQUE_DATES": validation_dates,

                        "FEATURES": len(selected_features),

                        "TRAINING_SECONDS":

                            time.perf_counter() - model_start,

                        **metrics
                    })

                    validation_candidates.append({

                        "MODEL": model_name,

                        "ESTIMATOR": estimator,

                        "SCORE": score
                    })

                    print(

                        f"  {problem:<15}",

                        f"{model_name:<22}",

                        f"{selection_metric}={score:.6f}"
                    )

                except Exception as exc:

                    ERRORS_13.append({

                        "EXPERIMENT_ID": experiment_id,

                        "PROBLEM": problem,

                        "MODEL": model_name,

                        "STAGE": "VALIDATION",

                        "ERROR": str(exc)
                    })

                    print(

                        f"  {model_name}: ERROR - {exc}"
                    )

            if not validation_candidates:

                continue

            # Select models exclusively from validation.
            # The baseline may legitimately win.

            winner = min(

                validation_candidates,

                key=lambda item: item["SCORE"]
            )

            baseline_candidate = next(

                (

                    item

                    for item in validation_candidates

                    if item["MODEL"] == "BASELINE"
                ),

                None
            )

            if baseline_candidate is None:

                WARNINGS_13.append({

                    "EXPERIMENT_ID": experiment_id,

                    "COMPONENT": problem,

                    "WARNING": "Baseline unavailable"
                })

                continue

            selection_records_13.append({

                "EXPERIMENT_ID": experiment_id,

                "GROUP_ID": group_id,

                "GROUP_TYPE": group_type,

                "SECTOR": sector,

                "HORIZON": horizon_name,

                "HORIZON_SESSIONS": horizon,

                "PROBLEM": problem,

                "SELECTED_MODEL": winner["MODEL"],

                "SELECTION_METRIC": selection_metric,

                "VALIDATION_SCORE": winner["SCORE"],

                "BASELINE_VALIDATION_SCORE":

                    baseline_candidate["SCORE"],

                "VALIDATION_IMPROVEMENT":

                    baseline_candidate["SCORE"]

                    - winner["SCORE"],

                "SELECTION_SAMPLE": "VALIDATION_ONLY"
            })

            # Refit selected model and baseline using
            # all eligible pre-test observations.
            #
            # No target may cross into the test period.

            development = data.loc[

                data["DATE"].lt(test_start)

                &

                data["TARGET_END_DATE"].lt(test_start)

            ].copy()

            development = development.loc[

                development[selected_features]

                .notna()

                .mean(axis=1)

                .ge(MIN_ROW_FEATURE_COVERAGE_13)
            ]

            X_development = development[selected_features]

            if problem == "REGRESSION":

                y_development = development["TARGET_RETURN"]

            else:

                y_development = (

                    development["TARGET_CLASS"].astype(int)
                )

            test_candidates = {

                winner["MODEL"]: winner,

                "BASELINE": baseline_candidate
            }

            for model_name, candidate in test_candidates.items():

                try:

                    final_pipeline = build_pipeline_13(

                        candidate["ESTIMATOR"]
                    )

                    final_pipeline.fit(

                        X_development,

                        y_development
                    )

                    if problem == "REGRESSION":

                        prediction = final_pipeline.predict(

                            X_test
                        )

                        metrics = regression_metrics_13(

                            y_test,

                            prediction
                        )

                    else:

                        prediction = predict_probability_13(

                            final_pipeline,

                            X_test
                        )

                        metrics = classification_metrics_13(

                            y_test,

                            prediction
                        )

                    model_id = (

                        f"{experiment_id}::{problem}::{model_name}"
                    )

                    is_selected = (

                        model_name == winner["MODEL"]
                    )

                    metric_records_13.append({

                        "EXPERIMENT_ID": experiment_id,

                        "GROUP_ID": group_id,

                        "GROUP_TYPE": group_type,

                        "SECTOR": sector,

                        "HORIZON": horizon_name,

                        "HORIZON_SESSIONS": horizon,

                        "PROBLEM": problem,

                        "MODEL": model_name,

                        "SAMPLE": "TEST",

                        "IS_SELECTED_MODEL": is_selected,

                        "OBSERVATIONS": len(test),

                        "UNIQUE_DATES": test_dates,

                        "FEATURES": len(selected_features),

                        **metrics
                    })

                    prediction_frame = test[

                        [

                            "DATE",

                            "TICKER",

                            "COMPANY",

                            "SECTOR",

                            "TARGET_END_DATE",

                            "TARGET_RETURN",

                            "TARGET_CLASS"
                        ]

                    ].copy()

                    prediction_frame["EXPERIMENT_ID"] = (

                        experiment_id
                    )

                    prediction_frame["GROUP_ID"] = group_id

                    prediction_frame["GROUP_TYPE"] = group_type

                    prediction_frame["HORIZON"] = horizon_name

                    prediction_frame["HORIZON_SESSIONS"] = horizon

                    prediction_frame["PROBLEM"] = problem

                    prediction_frame["MODEL"] = model_name

                    prediction_frame["IS_SELECTED_MODEL"] = (

                        is_selected
                    )

                    prediction_frame["PREDICTION"] = prediction

                    prediction_frame["TRAINING_MAX_TARGET_DATE"] = (

                        development["TARGET_END_DATE"].max()
                    )

                    prediction_frame["SAMPLE"] = "TEST"

                    prediction_records_13.append(

                        prediction_frame
                    )

                    if is_selected:

                        models_13[model_id] = final_pipeline

                        model_metadata_13[model_id] = {

                            "EXPERIMENT_ID": experiment_id,

                            "GROUP_ID": group_id,

                            "GROUP_TYPE": group_type,

                            "SECTOR": sector,

                            "TICKERS": tickers,

                            "HORIZON": horizon_name,

                            "HORIZON_SESSIONS": horizon,

                            "PROBLEM": problem,

                            "MODEL": model_name,

                            "FEATURES": selected_features.copy(),

                            "ESTIMATOR": candidate["ESTIMATOR"],

                            "TRAINING_MAX_TARGET_DATE":

                                development["TARGET_END_DATE"].max(),

                            "TEST_START_DATE": test_start
                        }

                        importance = extract_importance_13(

                            final_pipeline,

                            selected_features
                        )

                        for item in importance:

                            importance_records_13.append({

                                "MODEL_ID": model_id,

                                "GROUP_ID": group_id,

                                "GROUP_TYPE": group_type,

                                "HORIZON": horizon_name,

                                "PROBLEM": problem,

                                "MODEL": model_name,

                                **item
                            })

                    print(

                        f"  TEST {problem:<15}",

                        f"{model_name:<22}",

                        f"{selection_metric}="

                        f"{metrics[selection_metric]:.6f}"
                    )

                except Exception as exc:

                    ERRORS_13.append({

                        "EXPERIMENT_ID": experiment_id,

                        "PROBLEM": problem,

                        "MODEL": model_name,

                        "STAGE": "TEST",

                        "ERROR": str(exc)
                    })


# ==================================================================
# 16. RESULT CONSOLIDATION
# ==================================================================

section_13(
    "MACHINE LEARNING RESULT CONSOLIDATION"
)

df_13_model_eligibility = pd.DataFrame(

    eligibility_records_13
)

df_13_sample_audit = pd.DataFrame(

    sample_records_13
)

df_13_selected_features = pd.DataFrame(

    feature_selection_records_13
)

df_13_model_metrics = pd.DataFrame(

    metric_records_13
)

df_13_model_selection = pd.DataFrame(

    selection_records_13
)

df_13_feature_importance = pd.DataFrame(

    importance_records_13
)

if prediction_records_13:

    df_13_test_predictions = pd.concat(

        prediction_records_13,

        ignore_index=True
    )

else:

    raise RuntimeError(

        "No eligible out-of-sample model predictions. "

        "Review model eligibility and purged sample sizes."
    )

df_13_test_metrics = df_13_model_metrics.loc[

    df_13_model_metrics["SAMPLE"].eq("TEST")

].copy()

df_13_selected_test_metrics = (

    df_13_test_metrics.loc[

        df_13_test_metrics["IS_SELECTED_MODEL"].eq(True)

    ].copy()
)

print("Total model evaluations:", len(df_13_model_metrics))

print("Selected models:", len(models_13))

print("Test prediction records:", len(df_13_test_predictions))

print(

    "Eligible experiments:",

    df_13_model_eligibility["STATUS"].eq("ELIGIBLE").sum()
)

print(

    "Skipped experiments:",

    df_13_model_eligibility["STATUS"].eq("SKIPPED").sum()
)


# ==================================================================
# 17. OUT-OF-SAMPLE BASELINE COMPARISON
# ==================================================================

section_13(
    "OUT-OF-SAMPLE BASELINE COMPARISON"
)

comparison_records_13 = []

for _, selected in df_13_selected_test_metrics.iterrows():

    baseline = df_13_test_metrics.loc[

        df_13_test_metrics["EXPERIMENT_ID"]

        .eq(selected["EXPERIMENT_ID"])

        &

        df_13_test_metrics["PROBLEM"]

        .eq(selected["PROBLEM"])

        &

        df_13_test_metrics["MODEL"].eq("BASELINE")
    ]

    if baseline.empty:

        continue

    baseline = baseline.iloc[0]

    if selected["PROBLEM"] == "REGRESSION":

        metric = "MAE"

    else:

        metric = "BRIER_SCORE"

    baseline_value = baseline[metric]

    selected_value = selected[metric]

    improvement = (

        baseline_value - selected_value
    )

    relative_improvement = (

        improvement / baseline_value * 100

        if baseline_value > 1e-12

        else np.nan
    )

    comparison_records_13.append({

        "EXPERIMENT_ID": selected["EXPERIMENT_ID"],

        "GROUP_ID": selected["GROUP_ID"],

        "GROUP_TYPE": selected["GROUP_TYPE"],

        "SECTOR": selected["SECTOR"],

        "HORIZON": selected["HORIZON"],

        "HORIZON_SESSIONS": selected["HORIZON_SESSIONS"],

        "PROBLEM": selected["PROBLEM"],

        "SELECTED_MODEL": selected["MODEL"],

        "METRIC": metric,

        "MODEL_TEST_SCORE": selected_value,

        "BASELINE_TEST_SCORE": baseline_value,

        "ABSOLUTE_IMPROVEMENT": improvement,

        "RELATIVE_IMPROVEMENT_PCT": relative_improvement,

        "BEATS_BASELINE": improvement > 1e-12,

        "TEST_OBSERVATIONS": selected["OBSERVATIONS"],

        "TEST_UNIQUE_DATES": selected["UNIQUE_DATES"],

        "PRODUCTION_READY": False
    })

df_13_baseline_comparison = pd.DataFrame(

    comparison_records_13
)

print(

    df_13_baseline_comparison[

        [

            "GROUP_ID",

            "HORIZON",

            "PROBLEM",

            "SELECTED_MODEL",

            "RELATIVE_IMPROVEMENT_PCT",

            "BEATS_BASELINE"
        ]

    ].round(3).to_string(index=False)
)


# ==================================================================
# 18. FINAL REFIT FOR FORWARD PREDICTIONS
# ==================================================================

section_13(
    "FORWARD PREDICTION MODEL REFIT"
)

# The holdout results above remain unchanged.
#
# For forward forecasts, selected architectures
# are refitted using all currently matured labels.
#
# These refitted models are not used to recalculate
# historical holdout performance.

forecast_records_13 = []

forecast_models_13 = {}

forecast_metadata_13 = {}

for model_id, metadata in model_metadata_13.items():

    horizon_name = metadata["HORIZON"]

    problem = metadata["PROBLEM"]

    selected_features = metadata["FEATURES"]

    tickers = metadata["TICKERS"]

    mature_data = df_13_ml_panel.loc[

        df_13_ml_panel["HORIZON"].eq(horizon_name)

        &

        df_13_ml_panel["TICKER"].isin(tickers)

        &

        df_13_ml_panel["TARGET_AVAILABLE"]

        &

        df_13_ml_panel["FEATURE_TIMING_VALID_13"]

        &

        df_13_ml_panel["TARGET_END_DATE"]

        .lt(latest_market_date_13)

    ].copy()

    mature_data = mature_data.loc[

        mature_data[selected_features]

        .notna()

        .mean(axis=1)

        .ge(MIN_ROW_FEATURE_COVERAGE_13)
    ]

    latest_features = df_13_feature_panel.loc[

        df_13_feature_panel["TICKER"].isin(tickers)

        &

        df_13_feature_panel["DATE"].eq(

            latest_market_date_13
        )

        &

        df_13_feature_panel["FEATURE_TIMING_VALID_13"]

        &

        df_13_feature_panel["ADJ_CLOSE"].notna()

    ].copy()

    latest_features = latest_features.loc[

        latest_features[selected_features]

        .notna()

        .mean(axis=1)

        .ge(MIN_ROW_FEATURE_COVERAGE_13)
    ]

    if mature_data.empty or latest_features.empty:

        continue

    try:

        X = mature_data[selected_features]

        if problem == "REGRESSION":

            y = mature_data["TARGET_RETURN"]

        else:

            y = mature_data["TARGET_CLASS"].astype(int)

            if y.nunique() < 2:

                continue

        final_model = build_pipeline_13(

            metadata["ESTIMATOR"]
        )

        final_model.fit(X, y)

        X_latest = latest_features[selected_features]

        if problem == "REGRESSION":

            predictions = final_model.predict(

                X_latest
            )

        else:

            predictions = predict_probability_13(

                final_model,

                X_latest
            )

        forecast_models_13[model_id] = final_model

        forecast_metadata_13[model_id] = {

            "FEATURES": selected_features.copy(),

            "TRAINING_MAX_TARGET_DATE":

                mature_data["TARGET_END_DATE"].max(),

            "FORECAST_ORIGIN_DATE":

                latest_market_date_13
        }

        comparison = df_13_baseline_comparison.loc[

            df_13_baseline_comparison["EXPERIMENT_ID"]

            .eq(metadata["EXPERIMENT_ID"])

            &

            df_13_baseline_comparison["PROBLEM"]

            .eq(problem)
        ]

        beats_baseline = (

            bool(comparison.iloc[0]["BEATS_BASELINE"])

            if not comparison.empty

            else False
        )

        for (_, row), prediction in zip(

            latest_features.iterrows(),

            predictions
        ):

            forecast_records_13.append({

                "MODEL_ID": model_id,

                "GROUP_ID": metadata["GROUP_ID"],

                "GROUP_TYPE": metadata["GROUP_TYPE"],

                "TICKER": row["TICKER"],

                "COMPANY": row["COMPANY"],

                "SECTOR": row["SECTOR"],

                "HORIZON": horizon_name,

                "HORIZON_SESSIONS":

                    metadata["HORIZON_SESSIONS"],

                "PROBLEM": problem,

                "MODEL": metadata["MODEL"],

                "FORECAST_ORIGIN_DATE": row["DATE"],

                "CURRENT_ADJUSTED_PRICE": row["ADJ_CLOSE"],

                "PREDICTED_RETURN_PCT": (

                    prediction * 100

                    if problem == "REGRESSION"

                    else np.nan
                ),

                "PROBABILITY_POSITIVE_RETURN_PCT": (

                    prediction * 100

                    if problem == "CLASSIFICATION"

                    else np.nan
                ),

                "TRAINING_MAX_TARGET_DATE":

                    mature_data["TARGET_END_DATE"].max(),

                "TRAINING_OBSERVATIONS": len(mature_data),

                "FEATURES": len(selected_features),

                "BEATS_BASELINE_ON_HOLDOUT":

                    beats_baseline,

                "FORECAST_STATUS":

                    "EXPLORATORY_NOT_VALIDATED_FOR_INVESTMENT",

                "FUNDAMENTAL_VALUATION_INCLUDED": False,

                "PRODUCTION_READY": False
            })

    except Exception as exc:

        ERRORS_13.append({

            "EXPERIMENT_ID": metadata["EXPERIMENT_ID"],

            "PROBLEM": problem,

            "MODEL": metadata["MODEL"],

            "STAGE": "FORWARD_REFIT",

            "ERROR": str(exc)
        })

df_13_forward_predictions = pd.DataFrame(

    forecast_records_13
)

print(

    "Forward forecast records:",

    len(df_13_forward_predictions)
)


# ==================================================================
# 19. CONSOLIDATED STOCK PREDICTION RANKING
# ==================================================================

section_13(
    "CONSOLIDATED STOCK PREDICTION RANKING"
)

# The primary ranking uses the global model so that
# assets are compared under a common methodology.
#
# Sector and asset-specific forecasts are preserved
# separately for comparative validation in Script 14.

ranking_columns_13 = [

    "TICKER",

    "COMPANY",

    "SECTOR",

    "HORIZON",

    "HORIZON_SESSIONS",

    "FORECAST_ORIGIN_DATE"
]

if not df_13_forward_predictions.empty:

    global_forecasts = df_13_forward_predictions.loc[

        df_13_forward_predictions["GROUP_TYPE"].eq("GLOBAL")

    ].copy()

    regression_forecasts = global_forecasts.loc[

        global_forecasts["PROBLEM"].eq("REGRESSION"),

        ranking_columns_13

        + [

            "PREDICTED_RETURN_PCT",

            "MODEL",

            "BEATS_BASELINE_ON_HOLDOUT"
        ]

    ].rename(columns={

        "MODEL": "REGRESSION_MODEL",

        "BEATS_BASELINE_ON_HOLDOUT":

            "REGRESSION_BEATS_BASELINE"
    })

    classification_forecasts = global_forecasts.loc[

        global_forecasts["PROBLEM"].eq("CLASSIFICATION"),

        ranking_columns_13

        + [

            "PROBABILITY_POSITIVE_RETURN_PCT",

            "MODEL",

            "BEATS_BASELINE_ON_HOLDOUT"
        ]

    ].rename(columns={

        "MODEL": "CLASSIFICATION_MODEL",

        "BEATS_BASELINE_ON_HOLDOUT":

            "CLASSIFICATION_BEATS_BASELINE"
    })

    df_13_stock_ranking = regression_forecasts.merge(

        classification_forecasts,

        on=ranking_columns_13,

        how="outer",

        validate="one_to_one"
    )

    df_13_stock_ranking["RETURN_RANK"] = (

        df_13_stock_ranking.groupby("HORIZON")

        ["PREDICTED_RETURN_PCT"]

        .rank(

            ascending=False,

            method="min"
        )
    )

    df_13_stock_ranking["PROBABILITY_RANK"] = (

        df_13_stock_ranking.groupby("HORIZON")

        ["PROBABILITY_POSITIVE_RETURN_PCT"]

        .rank(

            ascending=False,

            method="min"
        )
    )

    df_13_stock_ranking["RANKING_STATUS"] = (

        "EXPLORATORY_MODEL_FORECAST"
    )

    df_13_stock_ranking["INVESTMENT_RECOMMENDATION"] = False

    df_13_stock_ranking = (

        df_13_stock_ranking.sort_values(

            ["HORIZON_SESSIONS", "RETURN_RANK"]
        )
    )

else:

    df_13_stock_ranking = pd.DataFrame(

        columns=ranking_columns_13

        + [

            "PREDICTED_RETURN_PCT",

            "PROBABILITY_POSITIVE_RETURN_PCT",

            "RETURN_RANK",

            "PROBABILITY_RANK",

            "INVESTMENT_RECOMMENDATION"
        ]
    )

print(

    df_13_stock_ranking[

        [

            "TICKER",

            "HORIZON",

            "PREDICTED_RETURN_PCT",

            "PROBABILITY_POSITIVE_RETURN_PCT",

            "RETURN_RANK"
        ]

    ].round(3).to_string(index=False)
)


# ==================================================================
# 20. SECTOR PERFORMANCE SUMMARY
# ==================================================================

section_13(
    "SECTOR PREDICTIVE PERFORMANCE"
)

df_13_sector_performance = (

    df_13_baseline_comparison.loc[

        df_13_baseline_comparison["GROUP_TYPE"].eq("SECTOR")

    ].copy()
)

df_13_asset_specific_performance = (

    df_13_baseline_comparison.loc[

        df_13_baseline_comparison["GROUP_TYPE"]

        .eq("ASSET_SPECIFIC")

    ].copy()
)

df_13_global_performance = (

    df_13_baseline_comparison.loc[

        df_13_baseline_comparison["GROUP_TYPE"].eq("GLOBAL")

    ].copy()
)

df_13_horizon_coverage = (

    df_13_model_eligibility.groupby(

        ["HORIZON", "HORIZON_SESSIONS"],

        as_index=False

    ).agg(

        EXPERIMENTS=("EXPERIMENT_ID", "count"),

        ELIGIBLE_EXPERIMENTS=(

            "STATUS",

            lambda s: s.eq("ELIGIBLE").sum()
        )
    )
)

df_13_horizon_coverage["ELIGIBILITY_PCT"] = (

    df_13_horizon_coverage["ELIGIBLE_EXPERIMENTS"]

    /

    df_13_horizon_coverage["EXPERIMENTS"]

    * 100
)

print(

    df_13_horizon_coverage.to_string(index=False)
)


# ==================================================================
# 21. CLASSIFICATION CONFUSION MATRICES
# ==================================================================

section_13(
    "CLASSIFICATION CONFUSION MATRICES"
)

df_13_confusion_matrices = (

    df_13_selected_test_metrics.loc[

        df_13_selected_test_metrics["PROBLEM"]

        .eq("CLASSIFICATION"),

        [

            "EXPERIMENT_ID",

            "GROUP_ID",

            "GROUP_TYPE",

            "HORIZON",

            "MODEL",

            "OBSERVATIONS",

            "TRUE_NEGATIVES",

            "FALSE_POSITIVES",

            "FALSE_NEGATIVES",

            "TRUE_POSITIVES",

            "ACCURACY",

            "PRECISION",

            "RECALL",

            "F1_SCORE",

            "ROC_AUC",

            "PR_AUC",

            "BRIER_SCORE"
        ]

    ].copy()
)

print(

    df_13_confusion_matrices.round(4).to_string(index=False)
)


# ==================================================================
# 22. TEMPORAL AND MODEL VALIDATION
# ==================================================================

section_13(
    "MACHINE LEARNING VALIDATION ENGINE"
)

validate_13(

    "Unique market observations",

    [

        not df_13_market.duplicated(

            ["DATE", "TICKER"]

        ).any()
    ]
)

validate_13(

    "Unique integrated feature observations",

    [

        not df_13_feature_panel.duplicated(

            ["DATE", "TICKER"]

        ).any()
    ]
)

validate_13(

    "Unique horizon target observations",

    [

        not df_13_targets.duplicated(

            ["DATE", "TICKER", "HORIZON"]

        ).any()
    ]
)

validate_13(

    "Available targets end after forecast origin",

    df_13_targets.loc[

        df_13_targets["TARGET_AVAILABLE"],

        "TARGET_END_DATE"

    ].gt(

        df_13_targets.loc[

            df_13_targets["TARGET_AVAILABLE"],

            "DATE"
        ]
    )
)

validate_13(

    "Available targets end within observed market history",

    df_13_targets.loc[

        df_13_targets["TARGET_AVAILABLE"],

        "TARGET_END_DATE"

    ].le(latest_market_date_13)
)

validate_13(

    "Target classification matches return direction",

    (

        df_13_targets.loc[

            df_13_targets["TARGET_AVAILABLE"],

            "TARGET_CLASS"

        ].to_numpy()

        ==

        (

            df_13_targets.loc[

                df_13_targets["TARGET_AVAILABLE"],

                "TARGET_RETURN"

            ].to_numpy() > 0

        ).astype(int)
    )
)

validate_13(

    "Feature selection uses training only",

    df_13_selected_features["SELECTION_SAMPLE"]

    .eq("TRAIN_ONLY")
)

validate_13(

    "Model selection uses validation only",

    df_13_model_selection["SELECTION_SAMPLE"]

    .eq("VALIDATION_ONLY")
)

purge_checks_13 = []

for experiment_id, group in df_13_sample_audit.groupby(

    "EXPERIMENT_ID"
):

    sample_map = group.set_index("SAMPLE")

    if {

        "TRAIN",

        "VALIDATION",

        "TEST"

    }.issubset(sample_map.index):

        purge_checks_13.append(

            sample_map.loc[

                "TRAIN",

                "MAX_TARGET_END_DATE"

            ]

            <

            sample_map.loc[

                "VALIDATION",

                "START_DATE"
            ]
        )

        purge_checks_13.append(

            sample_map.loc[

                "VALIDATION",

                "MAX_TARGET_END_DATE"

            ]

            <

            sample_map.loc[

                "TEST",

                "START_DATE"
            ]
        )

validate_13(

    "Purged sample boundaries",

    purge_checks_13
)

validate_13(

    "Test predictions follow training target availability",

    df_13_test_predictions["TRAINING_MAX_TARGET_DATE"]

    .lt(df_13_test_predictions["DATE"])
)

classification_predictions_13 = (

    df_13_test_predictions.loc[

        df_13_test_predictions["PROBLEM"]

        .eq("CLASSIFICATION")
    ]
)

validate_13(

    "Classification probabilities within zero and one",

    classification_predictions_13["PREDICTION"]

    .between(0, 1)
)

regression_predictions_13 = (

    df_13_test_predictions.loc[

        df_13_test_predictions["PROBLEM"]

        .eq("REGRESSION")
    ]
)

validate_13(

    "Regression predictions finite",

    np.isfinite(

        regression_predictions_13["PREDICTION"]
    )
)

validate_13(

    "Regression predictions above total loss boundary",

    regression_predictions_13["PREDICTION"].ge(-1)
)

validate_13(

    "Confusion matrix reconciles observations",

    np.isclose(

        df_13_confusion_matrices[

            [

                "TRUE_NEGATIVES",

                "FALSE_POSITIVES",

                "FALSE_NEGATIVES",

                "TRUE_POSITIVES"
            ]

        ].sum(axis=1),

        df_13_confusion_matrices["OBSERVATIONS"]
    )
)

validate_13(

    "Classification ROC AUC within zero and one",

    df_13_confusion_matrices["ROC_AUC"]

    .dropna()

    .between(0, 1)
)

validate_13(

    "Classification PR AUC within zero and one",

    df_13_confusion_matrices["PR_AUC"]

    .dropna()

    .between(0, 1)
)

validate_13(

    "Regression MAE nonnegative",

    df_13_model_metrics["MAE"].dropna().ge(0)

    if "MAE" in df_13_model_metrics.columns

    else []
)

validate_13(

    "Regression RMSE nonnegative",

    df_13_model_metrics["RMSE"].dropna().ge(0)

    if "RMSE" in df_13_model_metrics.columns

    else []
)

if not df_13_forward_predictions.empty:

    validate_13(

        "Forward models use matured labels only",

        df_13_forward_predictions["TRAINING_MAX_TARGET_DATE"]

        .lt(

            df_13_forward_predictions["FORECAST_ORIGIN_DATE"]
        )
    )

    validate_13(

        "Forward predictions use latest market date",

        df_13_forward_predictions["FORECAST_ORIGIN_DATE"]

        .eq(latest_market_date_13)
    )

    validate_13(

        "Forward production readiness blocked",

        df_13_forward_predictions["PRODUCTION_READY"]

        .eq(False)
    )

    forward_regression = df_13_forward_predictions.loc[

        df_13_forward_predictions["PROBLEM"].eq("REGRESSION")
    ]

    validate_13(

        "Forward predicted return above total loss boundary",

        forward_regression["PREDICTED_RETURN_PCT"].ge(-100)
    )

else:

    validate_13(

        "Forward model availability",

        []
    )

validate_13(

    "Investment recommendation blocked",

    df_13_stock_ranking["INVESTMENT_RECOMMENDATION"]

    .eq(False)
)

df_13_validation = pd.DataFrame(

    VALIDATIONS_13
)

print(

    df_13_validation.to_string(index=False)
)


# ==================================================================
# 23. MODEL GOVERNANCE
# ==================================================================

df_13_readiness = pd.DataFrame([

    {

        "COMPONENT": "Market feature engineering",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Regression models",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Classification models",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Multi-horizon targets",

        "STATUS": "IMPLEMENTED_SUBJECT_TO_SAMPLE_ELIGIBILITY"
    },

    {

        "COMPONENT": "Purged chronological holdout",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Training-only preprocessing",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Validation-only model selection",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Out-of-sample baseline comparison",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Sector representation",

        "STATUS": "PILOT_SAMPLE_ONLY"
    },

    {

        "COMPONENT": "Singleton sectors",

        "STATUS": "ASSET_SPECIFIC_NOT_SECTOR_GENERALIZATION"
    },

    {

        "COMPONENT": "Macroeconomic publication audit",

        "STATUS": "PENDING_FEATURES_EXCLUDED"
    },

    {

        "COMPONENT": "Fundamental valuation features",

        "STATUS": "PENDING_FEATURES_EXCLUDED"
    },

    {

        "COMPONENT": "Overlapping target dependence",

        "STATUS": "PENDING_ROBUST_INFERENCE"
    },

    {

        "COMPONENT": "Walk-forward validation",

        "STATUS": "PENDING_SCRIPT_14"
    },

    {

        "COMPONENT": "Probability calibration",

        "STATUS": "PENDING_SCRIPT_14"
    },

    {

        "COMPONENT": "Hyperparameter robustness",

        "STATUS": "PENDING_SCRIPT_14"
    },

    {

        "COMPONENT": "Economic strategy backtesting",

        "STATUS": "PENDING_SCRIPT_14"
    },

    {

        "COMPONENT": "Survivorship bias control",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Historical adjusted-price vintage audit",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "2031 fundamental price targets",

        "STATUS": "PENDING_SCRIPT_15"
    },

    {

        "COMPONENT": "Production investment recommendation",

        "STATUS": "BLOCKED"
    }
])


# ==================================================================
# 24. VISUALIZATION UTILITIES
# ==================================================================

section_13(
    "MACHINE LEARNING VISUAL ANALYTICS"
)

horizon_order_13 = [

    "SHORT_TERM",

    "MEDIUM_TERM",

    "LONG_TERM"
]

horizon_labels_13 = {

    "SHORT_TERM": "Short Term - 21 sessions",

    "MEDIUM_TERM": "Medium Term - 63 sessions",

    "LONG_TERM": "Long Term - 252 sessions"
}


def heatmap_13(

    matrix,

    title,

    number,

    filename,

    cmap="RdYlGn",

    decimals=2
):

    if matrix.empty:

        SKIPPED_PLOTS_13.append({

            "PLOT": number,

            "REASON": "No eligible data"
        })

        return

    matrix = matrix.astype(float)

    fig, ax = plt.subplots(

        figsize=(

            max(10, len(matrix.columns) * 2.0),

            max(6, len(matrix.index) * 0.50)
        )
    )

    image = ax.imshow(

        np.ma.masked_invalid(

            matrix.to_numpy()
        ),

        aspect="auto",

        cmap=cmap
    )

    ax.set_xticks(

        range(len(matrix.columns))
    )

    ax.set_xticklabels(

        matrix.columns,

        rotation=35,

        ha="right"
    )

    ax.set_yticks(

        range(len(matrix.index))
    )

    ax.set_yticklabels(matrix.index)

    for row in range(len(matrix.index)):

        for col in range(len(matrix.columns)):

            value = matrix.iloc[row, col]

            if pd.notna(value):

                ax.text(

                    col,

                    row,

                    f"{value:.{decimals}f}",

                    ha="center",

                    va="center",

                    fontsize=8
                )

    ax.set_title(title, fontsize=14)

    fig.colorbar(image, ax=ax, shrink=0.8)

    finish_plot_13(

        fig,

        number,

        filename
    )


# ==================================================================
# 25. PLOT 308 - GLOBAL MODEL PERFORMANCE
# ==================================================================

global_validation_13 = df_13_model_metrics.loc[

    df_13_model_metrics["GROUP_TYPE"].eq("GLOBAL")

    &

    df_13_model_metrics["SAMPLE"].eq("VALIDATION")
]

if not global_validation_13.empty:

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(17, 7)
    )

    for ax, problem, metric in [

        (

            axes[0],

            "REGRESSION",

            "MAE"
        ),

        (

            axes[1],

            "CLASSIFICATION",

            "BRIER_SCORE"
        )
    ]:

        subset = global_validation_13.loc[

            global_validation_13["PROBLEM"].eq(problem)
        ]

        if subset.empty or metric not in subset.columns:

            ax.set_title(f"{problem}: unavailable")

            continue

        matrix = subset.pivot(

            index="MODEL",

            columns="HORIZON",

            values=metric
        )

        matrix = matrix.reindex(

            columns=[

                horizon

                for horizon in horizon_order_13

                if horizon in matrix.columns
            ]
        )

        matrix.plot.bar(ax=ax)

        ax.set_title(

            f"{problem.title()} - {metric}"
        )

        ax.set_ylabel(metric)

        ax.set_xlabel("")

        ax.tick_params(

            axis="x",

            rotation=35
        )

        ax.grid(

            axis="y",

            alpha=0.2
        )

    fig.suptitle(

        "Global Machine Learning Model Validation Performance",

        fontsize=15
    )

    finish_plot_13(

        fig,

        308,

        "machine_learning_model_performance"
    )

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 308,

        "REASON": "Global validation unavailable"
    })


# ==================================================================
# 26. PLOT 309 - SECTOR PREDICTIVE PERFORMANCE
# ==================================================================

sector_plot_13 = df_13_baseline_comparison.loc[

    df_13_baseline_comparison["GROUP_TYPE"].eq("SECTOR")

].copy()

if not sector_plot_13.empty:

    sector_plot_13["MODEL_HORIZON"] = (

        sector_plot_13["PROBLEM"]

        + " | "

        + sector_plot_13["HORIZON"]
    )

    sector_matrix_plot_13 = sector_plot_13.pivot(

        index="SECTOR",

        columns="MODEL_HORIZON",

        values="RELATIVE_IMPROVEMENT_PCT"
    )

    heatmap_13(

        sector_matrix_plot_13,

        "Sector Out-of-Sample Improvement versus Baseline (%)",

        309,

        "sector_predictive_performance"
    )

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 309,

        "REASON": "Sector models unavailable"
    })


# ==================================================================
# 27. PLOT 310 - ACTUAL VS PREDICTED RETURNS
# ==================================================================

global_regression_predictions_13 = (

    df_13_test_predictions.loc[

        df_13_test_predictions["GROUP_TYPE"].eq("GLOBAL")

        &

        df_13_test_predictions["PROBLEM"].eq("REGRESSION")

        &

        df_13_test_predictions["IS_SELECTED_MODEL"].eq(True)
    ]
)

available_regression_horizons_13 = [

    horizon

    for horizon in horizon_order_13

    if horizon in

    global_regression_predictions_13["HORIZON"].unique()
]

if available_regression_horizons_13:

    fig, axes = plt.subplots(

        1,

        len(available_regression_horizons_13),

        figsize=(

            6 * len(available_regression_horizons_13),

            6
        ),

        squeeze=False
    )

    for ax, horizon in zip(

        axes.ravel(),

        available_regression_horizons_13
    ):

        subset = global_regression_predictions_13.loc[

            global_regression_predictions_13["HORIZON"]

            .eq(horizon)
        ]

        actual = subset["TARGET_RETURN"] * 100

        predicted = subset["PREDICTION"] * 100

        ax.scatter(

            actual,

            predicted,

            alpha=0.25,

            s=12
        )

        lower = min(actual.min(), predicted.min())

        upper = max(actual.max(), predicted.max())

        ax.plot(

            [lower, upper],

            [lower, upper],

            linestyle="--",

            color="black",

            linewidth=1
        )

        ax.set_title(horizon_labels_13[horizon])

        ax.set_xlabel("Actual Return (%)")

        ax.set_ylabel("Predicted Return (%)")

        ax.grid(alpha=0.2)

    fig.suptitle(

        "Out-of-Sample Actual versus Predicted Returns",

        fontsize=15
    )

    finish_plot_13(

        fig,

        310,

        "actual_vs_predicted_returns"
    )

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 310,

        "REASON": "Global regression unavailable"
    })


# ==================================================================
# 28. PLOT 311 - FEATURE IMPORTANCE
# ==================================================================

if not df_13_feature_importance.empty:

    global_importance_13 = (

        df_13_feature_importance.loc[

            df_13_feature_importance["GROUP_TYPE"].eq("GLOBAL")
        ]
    )

    if not global_importance_13.empty:

        fig, axes = plt.subplots(

            1,

            2,

            figsize=(17, 8)
        )

        for ax, problem in zip(

            axes,

            ["REGRESSION", "CLASSIFICATION"]
        ):

            subset = global_importance_13.loc[

                global_importance_13["PROBLEM"].eq(problem)
            ]

            if subset.empty:

                ax.set_title(

                    f"{problem}: no non-baseline importance"
                )

                continue

            importance = (

                subset.groupby("FEATURE")["IMPORTANCE"]

                .mean()

                .nlargest(15)

                .sort_values()
            )

            ax.barh(

                importance.index,

                importance.values * 100
            )

            ax.set_title(problem.title())

            ax.set_xlabel(

                "Mean Normalized Model Importance (%)"
            )

            ax.grid(

                axis="x",

                alpha=0.2
            )

        fig.suptitle(

            "Exploratory Global Model Feature Importance",

            fontsize=15
        )

        finish_plot_13(

            fig,

            311,

            "consolidated_feature_importance"
        )

    else:

        SKIPPED_PLOTS_13.append({

            "PLOT": 311,

            "REASON": "Global feature importance unavailable"
        })

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 311,

        "REASON": "Feature importance unavailable"
    })


# ==================================================================
# 29. PLOT 312 - ROC CURVES
# ==================================================================

global_classification_predictions_13 = (

    df_13_test_predictions.loc[

        df_13_test_predictions["GROUP_TYPE"].eq("GLOBAL")

        &

        df_13_test_predictions["PROBLEM"]

        .eq("CLASSIFICATION")

        &

        df_13_test_predictions["IS_SELECTED_MODEL"].eq(True)
    ]
)

roc_groups_13 = [

    (horizon, group)

    for horizon, group in

    global_classification_predictions_13.groupby("HORIZON")

    if group["TARGET_CLASS"].nunique() == 2
]

if roc_groups_13:

    fig, ax = plt.subplots(

        figsize=(11, 8)
    )

    for horizon, group in roc_groups_13:

        actual = group["TARGET_CLASS"].astype(int)

        probability = group["PREDICTION"]

        fpr, tpr, _ = roc_curve(

            actual,

            probability
        )

        auc = roc_auc_score(

            actual,

            probability
        )

        ax.plot(

            fpr,

            tpr,

            linewidth=2,

            label=(

                f"{horizon} | AUC={auc:.3f}"
            )
        )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        color="gray",

        label="Random Classifier"
    )

    ax.set_title(

        "Out-of-Sample ROC Curve Comparison",

        fontsize=15
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.grid(alpha=0.2)

    ax.legend()

    finish_plot_13(

        fig,

        312,

        "roc_curve_comparison"
    )

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 312,

        "REASON": "Eligible ROC curves unavailable"
    })


# ==================================================================
# 30. PLOT 313 - PRECISION RECALL CURVES
# ==================================================================

if roc_groups_13:

    fig, ax = plt.subplots(

        figsize=(11, 8)
    )

    for horizon, group in roc_groups_13:

        actual = group["TARGET_CLASS"].astype(int)

        probability = group["PREDICTION"]

        precision, recall, _ = precision_recall_curve(

            actual,

            probability
        )

        average_precision = average_precision_score(

            actual,

            probability
        )

        line, = ax.plot(

            recall,

            precision,

            linewidth=2,

            label=(

                f"{horizon} | AP={average_precision:.3f}"
            )
        )

        ax.axhline(

            actual.mean(),

            color=line.get_color(),

            linestyle=":",

            alpha=0.7
        )

    ax.set_title(

        "Out-of-Sample Precision-Recall Comparison",

        fontsize=15
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.grid(alpha=0.2)

    ax.legend()

    finish_plot_13(

        fig,

        313,

        "precision_recall_curve_comparison"
    )

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 313,

        "REASON": "Eligible precision-recall curves unavailable"
    })


# ==================================================================
# 31. PLOT 314 - CONFUSION MATRICES
# ==================================================================

classification_horizons_13 = [

    horizon

    for horizon in horizon_order_13

    if horizon in

    global_classification_predictions_13["HORIZON"].unique()
]

if classification_horizons_13:

    fig, axes = plt.subplots(

        1,

        len(classification_horizons_13),

        figsize=(

            5.5 * len(classification_horizons_13),

            6
        ),

        squeeze=False
    )

    for ax, horizon in zip(

        axes.ravel(),

        classification_horizons_13
    ):

        subset = global_classification_predictions_13.loc[

            global_classification_predictions_13["HORIZON"]

            .eq(horizon)
        ]

        actual = subset["TARGET_CLASS"].astype(int)

        predicted = (

            subset["PREDICTION"]

            >= CLASSIFICATION_THRESHOLD_13

        ).astype(int)

        matrix = confusion_matrix(

            actual,

            predicted,

            labels=[0, 1]
        )

        image = ax.imshow(

            matrix,

            cmap="Blues"
        )

        for row in range(2):

            for col in range(2):

                ax.text(

                    col,

                    row,

                    f"{matrix[row, col]:,}",

                    ha="center",

                    va="center",

                    fontsize=14
                )

        ax.set_xticks([0, 1])

        ax.set_yticks([0, 1])

        ax.set_xticklabels(

            ["Nonpositive", "Positive"]
        )

        ax.set_yticklabels(

            ["Nonpositive", "Positive"]
        )

        ax.set_xlabel("Predicted Class")

        ax.set_ylabel("Actual Class")

        ax.set_title(horizon_labels_13[horizon])

        fig.colorbar(

            image,

            ax=ax,

            shrink=0.75
        )

    fig.suptitle(

        "Out-of-Sample Classification Confusion Matrices",

        fontsize=15
    )

    finish_plot_13(

        fig,

        314,

        "classification_confusion_matrices"
    )

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 314,

        "REASON": "Classification predictions unavailable"
    })


# ==================================================================
# 32. PLOT 315 - STOCK RETURN PREDICTION RANKING
# ==================================================================

ranking_plot_13 = df_13_stock_ranking.dropna(

    subset=["PREDICTED_RETURN_PCT"]
)

available_forecast_horizons_13 = [

    horizon

    for horizon in horizon_order_13

    if horizon in ranking_plot_13["HORIZON"].unique()
]

if available_forecast_horizons_13:

    fig, axes = plt.subplots(

        1,

        len(available_forecast_horizons_13),

        figsize=(

            6.5 * len(available_forecast_horizons_13),

            10
        ),

        squeeze=False
    )

    for ax, horizon in zip(

        axes.ravel(),

        available_forecast_horizons_13
    ):

        subset = ranking_plot_13.loc[

            ranking_plot_13["HORIZON"].eq(horizon)

        ].sort_values(

            "PREDICTED_RETURN_PCT"
        )

        values = subset["PREDICTED_RETURN_PCT"]

        colors = [

            "seagreen" if value >= 0 else "firebrick"

            for value in values
        ]

        ax.barh(

            subset["TICKER"].str.replace(

                ".SA",

                "",

                regex=False
            ),

            values,

            color=colors,

            alpha=0.85
        )

        ax.axvline(

            0,

            color="black",

            linewidth=0.8
        )

        ax.set_title(horizon_labels_13[horizon])

        ax.set_xlabel("Predicted Cumulative Return (%)")

        ax.grid(

            axis="x",

            alpha=0.2
        )

        model_names = ", ".join(

            subset["REGRESSION_MODEL"]

            .dropna()

            .unique()
        )

        ax.text(

            0.02,

            -0.10,

            f"Model: {model_names}",

            transform=ax.transAxes,

            fontsize=9
        )

    fig.suptitle(

        "Exploratory Brazilian Equity Return Forecasts"

        "\nNot Fundamental Price Targets or Investment Recommendations",

        fontsize=15
    )

    finish_plot_13(

        fig,

        315,

        "stock_return_prediction_ranking"
    )

else:

    SKIPPED_PLOTS_13.append({

        "PLOT": 315,

        "REASON": "Eligible forward regression forecasts unavailable"
    })


# ==================================================================
# 33. MODEL SERIALIZATION
# ==================================================================

section_13(
    "MODEL SERIALIZATION"
)

if SAVE_MODELS_13:

    import joblib

    # Store separate artifacts for holdout models
    # and models refitted for current forecasts.

    holdout_bundle_13 = {

        "MODELS": models_13,

        "METADATA": {

            model_id: {

                key: value

                for key, value in metadata.items()

                if key != "ESTIMATOR"
            }

            for model_id, metadata

            in model_metadata_13.items()
        },

        "MODEL_TYPE": "PRE_TEST_HOLDOUT",

        "PRODUCTION_READY": False
    }

    forward_bundle_13 = {

        "MODELS": forecast_models_13,

        "METADATA": forecast_metadata_13,

        "MODEL_TYPE": "CURRENT_FORWARD_REFIT",

        "FORECAST_ORIGIN_DATE": latest_market_date_13,

        "PRODUCTION_READY": False
    }

    holdout_path_13 = (

        MODELS_DIR_13

        / "13_holdout_machine_learning_models.joblib"
    )

    forward_path_13 = (

        MODELS_DIR_13

        / "13_forward_machine_learning_models.joblib"
    )

    joblib.dump(

        holdout_bundle_13,

        holdout_path_13,

        compress=3
    )

    MODEL_FILES_13.append(

        str(holdout_path_13)
    )

    joblib.dump(

        forward_bundle_13,

        forward_path_13,

        compress=3
    )

    MODEL_FILES_13.append(

        str(forward_path_13)
    )

    print("Holdout models saved:", holdout_path_13)

    print("Forward models saved:", forward_path_13)


# ==================================================================
# 34. REPORT GENERATION
# ==================================================================

section_13(
    "REPORT GENERATION"
)

df_13_errors = pd.DataFrame(

    ERRORS_13,

    columns=[

        "EXPERIMENT_ID",

        "PROBLEM",

        "MODEL",

        "STAGE",

        "ERROR"
    ]
)

df_13_warnings = pd.DataFrame(

    WARNINGS_13,

    columns=[

        "EXPERIMENT_ID",

        "COMPONENT",

        "WARNING"
    ]
)

df_13_skipped_plots = pd.DataFrame(

    SKIPPED_PLOTS_13,

    columns=[

        "PLOT",

        "REASON"
    ]
)

REPORT_DATAFRAMES_13 = {

    "13_asset_master.csv":

        df_13_asset_master,

    "13_feature_coverage.csv":

        df_13_feature_coverage,

    "13_target_summary.csv":

        df_13_target_summary,

    "13_model_groups.csv":

        df_13_model_groups,

    "13_split_design.csv":

        df_13_split_design,

    "13_model_eligibility.csv":

        df_13_model_eligibility,

    "13_sample_audit.csv":

        df_13_sample_audit,

    "13_selected_features.csv":

        df_13_selected_features,

    "13_model_metrics.csv":

        df_13_model_metrics,

    "13_model_selection.csv":

        df_13_model_selection,

    "13_test_metrics.csv":

        df_13_test_metrics,

    "13_selected_test_metrics.csv":

        df_13_selected_test_metrics,

    "13_test_predictions.csv":

        df_13_test_predictions,

    "13_feature_importance.csv":

        df_13_feature_importance,

    "13_baseline_comparison.csv":

        df_13_baseline_comparison,

    "13_forward_predictions.csv":

        df_13_forward_predictions,

    "13_stock_ranking.csv":

        df_13_stock_ranking,

    "13_sector_performance.csv":

        df_13_sector_performance,

    "13_asset_specific_performance.csv":

        df_13_asset_specific_performance,

    "13_global_performance.csv":

        df_13_global_performance,

    "13_horizon_coverage.csv":

        df_13_horizon_coverage,

    "13_confusion_matrices.csv":

        df_13_confusion_matrices,

    "13_validation.csv":

        df_13_validation,

    "13_readiness.csv":

        df_13_readiness,

    "13_errors.csv":

        df_13_errors,

    "13_warnings.csv":

        df_13_warnings,

    "13_skipped_plots.csv":

        df_13_skipped_plots
}

for filename, dataframe in REPORT_DATAFRAMES_13.items():

    save_report_13(

        dataframe,

        filename
    )


# ==================================================================
# 35. EXPORT TO SPYDER
# ==================================================================

ip_13 = get_ipython()

if ip_13 is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_13_")

            and isinstance(value, pd.DataFrame)
        ):

            ip_13.user_ns[name] = value

    ip_13.user_ns["models_13"] = models_13

    ip_13.user_ns["model_metadata_13"] = model_metadata_13

    ip_13.user_ns["forecast_models_13"] = forecast_models_13

    ip_13.user_ns["forecast_metadata_13"] = forecast_metadata_13

    ip_13.user_ns["FEATURE_COLUMNS_13"] = FEATURE_COLUMNS_13


# ==================================================================
# 36. FINAL EXECUTION STATUS
# ==================================================================

section_13(
    "FINAL EXECUTION STATUS - SCRIPT 13"
)

print(

    "Eligible market assets:",

    len(eligible_tickers_13)
)

print(

    "Model groups:",

    len(model_groups_13)
)

print(

    "Candidate features:",

    len(FEATURE_COLUMNS_13)
)

print(

    "Prediction horizons requested:",

    len(HORIZONS_13)
)

print(

    "Modeling experiments requested:",

    total_experiments_13
)

print(

    "Eligible experiments:",

    df_13_model_eligibility["STATUS"]

    .eq("ELIGIBLE")

    .sum()
)

print(

    "Skipped experiments:",

    df_13_model_eligibility["STATUS"]

    .eq("SKIPPED")

    .sum()
)

print(

    "Validation model evaluations:",

    df_13_model_metrics["SAMPLE"]

    .eq("VALIDATION")

    .sum()
)

print(

    "Test model evaluations:",

    len(df_13_test_metrics)
)

print(

    "Selected holdout models:",

    len(models_13)
)

print(

    "Refitted forward models:",

    len(forecast_models_13)
)

print(

    "Test prediction records:",

    len(df_13_test_predictions)
)

print(

    "Selected models beating baseline:",

    df_13_baseline_comparison["BEATS_BASELINE"].sum()
)

print(

    "Selected models compared against baseline:",

    len(df_13_baseline_comparison)
)

print(

    "Forward forecast records:",

    len(df_13_forward_predictions)
)

print(

    "Consolidated stock ranking records:",

    len(df_13_stock_ranking)
)

print(

    "Validation checks:",

    len(df_13_validation)
)

print(

    "Validation failures:",

    int(df_13_validation["FAILED"].sum())
)

print(

    "Validation checks not tested:",

    df_13_validation["STATUS"]

    .eq("NOT_TESTED")

    .sum()
)

print("Model errors:", len(df_13_errors))
print("Warnings:", len(df_13_warnings))

print("Generated plots:", len(PLOTS_13))
print("Skipped plots:", len(SKIPPED_PLOTS_13))

print("Reports saved:", len(REPORTS_13))
print("Model files saved:", len(MODEL_FILES_13))

print("Save outputs:", SAVE_OUTPUTS_13)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_13:.2f}s"
)

print("\nHORIZON COVERAGE")

print(

    df_13_horizon_coverage.to_string(index=False)
)

print("\nGLOBAL OUT-OF-SAMPLE PERFORMANCE")

print(

    df_13_global_performance[

        [

            "HORIZON",

            "PROBLEM",

            "SELECTED_MODEL",

            "MODEL_TEST_SCORE",

            "BASELINE_TEST_SCORE",

            "RELATIVE_IMPROVEMENT_PCT",

            "BEATS_BASELINE"
        ]

    ].round(5).to_string(index=False)
)

print("\nGLOBAL STOCK FORECAST RANKING")

print(

    df_13_stock_ranking[

        [

            "TICKER",

            "HORIZON",

            "PREDICTED_RETURN_PCT",

            "PROBABILITY_POSITIVE_RETURN_PCT",

            "RETURN_RANK"
        ]

    ].round(3).to_string(index=False)
)

print("\nAdditional API requests: NO")
print("Dependency installation: NO")
print("Synthetic historical data: NO")
print("Machine learning training: YES")
print("Chronological validation: YES")
print("Purged sample boundaries: YES")
print("Out-of-sample evaluation: YES")
print("Baseline comparison: YES")
print("Walk-forward validation: PENDING SCRIPT 14")
print("Economic backtesting: PENDING SCRIPT 14")
print("2031 valuation targets: PENDING SCRIPT 15")
print("Production investment recommendation: NO")

print("=" * 95)

if (

    df_13_validation["FAILED"].sum() == 0

    and not df_13_test_predictions.empty

    and not df_13_errors.shape[0]
):

    print(

        "STATUS: MACHINE LEARNING INITIAL EVALUATION COMPLETED"
    )

else:

    print(

        "STATUS: MACHINE LEARNING REVIEW REQUIRED"
    )

print("=" * 95)