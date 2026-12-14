# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 15:50:28 2026

@author: maxin
"""
"""
================================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 15 - B3 INVESTMENT OUTLOOK & FUNDAMENTAL VALUATION 2031
================================================================================

Objectives
----------
1. Preserve previous project outputs.
2. Prioritize ordinary shares.
3. Reconcile corporate share capital.
4. Refresh required market information.
5. Calculate individual market risk.
6. Estimate company-specific CAPM and WACC.
7. Perform corporate DCF scenario valuation.
8. Perform banking residual income scenario valuation.
9. Calculate annual fundamental price targets.
10. Generate consolidated investment outlook.
11. Validate calculations and disclose limitations.
12. Save executive reports and plots.

No dependency installation.
No synthetic historical data.
No machine learning contribution to price targets.
No modification of previous scripts.

================================================================================
"""

import os
import sys
import time
import warnings
import importlib.util

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm


# =============================================================================
# 01. CONFIGURATION
# =============================================================================

START_TIME_15 = time.time()

SAVE_OUTPUTS_15 = True
SHOW_PLOTS_15 = True

PREFER_ORDINARY_SHARES_15 = True

REFRESH_MARKET_DATA_15 = True
ENABLE_MARKET_METADATA_15 = True

ENABLE_PRELIMINARY_VALUATION_15 = True

ENABLE_MACHINE_LEARNING_WEIGHT_15 = False
ALLOW_DEPENDENCY_INSTALLATION_15 = False
ALLOW_SYNTHETIC_DATA_15 = False

TRADING_DAYS_15 = 252
MIN_MARKET_OBSERVATIONS_15 = 252

MAX_PRICE_AGE_DAYS_15 = 7
MAX_SHARE_AGE_DAYS_15 = 120
MAX_RISK_FREE_AGE_DAYS_15 = 10

SHARE_RECONCILIATION_TOLERANCE_15 = 0.02

HISTORICAL_YEAR_15 = 2025
TRANSITION_YEAR_15 = 2026

FORECAST_YEARS_15 = list(range(2027, 2032))
TERMINAL_YEAR_15 = 2032

VALUATION_DATE_15 = pd.Timestamp("2026-12-31")

TODAY_15 = pd.Timestamp.today().normalize()

AS_OF_DATE_15 = (
    TODAY_15 - pd.offsets.BDay(1)
).normalize()

START_DATE_15 = pd.Timestamp("2021-01-01")

YAHOO_END_DATE_15 = (
    AS_OF_DATE_15 + pd.Timedelta(days=1)
)

TAX_RATE_15 = 0.34

MIN_WACC_GROWTH_SPREAD_15 = 0.01

SCENARIOS_15 = ["BEAR", "BASE", "BULL"]

PROJECT_ROOT_15 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

CONFIG_DIR_15 = PROJECT_ROOT_15 / "CONFIG"
INPUT_DIR_15 = PROJECT_ROOT_15 / "INPUT"
OUTPUT_DIR_15 = PROJECT_ROOT_15 / "OUTPUT"

PLOTS_DIR_15 = OUTPUT_DIR_15 / "PLOTS"
REPORTS_DIR_15 = OUTPUT_DIR_15 / "REPORTS"

DEPENDENCIES_DIR_15 = CONFIG_DIR_15 / "DEPENDENCIES"

for directory_15 in [
    OUTPUT_DIR_15,
    PLOTS_DIR_15,
    REPORTS_DIR_15
]:
    directory_15.mkdir(
        parents=True,
        exist_ok=True
    )

if DEPENDENCIES_DIR_15.exists():

    dependency_path_15 = str(
        DEPENDENCIES_DIR_15
    )

    if dependency_path_15 not in sys.path:

        sys.path.append(
            dependency_path_15
        )


print("=" * 100)
print("SCRIPT 15 - B3 INVESTMENT OUTLOOK 2031")
print("=" * 100)

print(
    "Execution timestamp:",
    datetime.now()
)

print(
    "Market reference date:",
    AS_OF_DATE_15.date()
)

print(
    "Valuation date:",
    VALUATION_DATE_15.date()
)

print(
    "Save outputs:",
    SAVE_OUTPUTS_15
)

print(
    "Ordinary share preference:",
    PREFER_ORDINARY_SHARES_15
)

print(
    "Machine learning contribution:",
    ENABLE_MACHINE_LEARNING_WEIGHT_15
)


# =============================================================================
# 02. NAMESPACE AND ENVIRONMENT VALIDATION
# =============================================================================

def get_namespace_15():

    namespace = dict(globals())

    try:

        from IPython import get_ipython

        shell = get_ipython()

        if shell is not None:

            namespace.update(
                getattr(
                    shell,
                    "user_global_ns",
                    {}
                )
            )

            namespace.update(
                getattr(
                    shell,
                    "user_ns",
                    {}
                )
            )

    except Exception:

        pass

    return namespace


namespace_15 = get_namespace_15()

REQUIRED_OBJECTS_15 = [

    "df_08d1_v5_integrated_master",
    "df_08c_enriched",
    "df_08c_eligibility",
    "df_08e_valuation",
    "df_08e_forecast",
    "df_kpi_banking",
    "df_macro_long",
    "df_market_data",
    "df_adjusted_prices",
    "df_11_risk_snapshot"

]

missing_objects_15 = [

    name

    for name in REQUIRED_OBJECTS_15

    if name not in namespace_15

]

if missing_objects_15:

    raise RuntimeError(

        "Required objects unavailable in memory: "

        + ", ".join(
            missing_objects_15
        )

        + ". No previous files were modified."

    )


if importlib.util.find_spec("yfinance") is None:

    raise RuntimeError(

        "Existing yfinance installation not found. "

        "No dependency installation attempted."

    )


import yfinance as yf


errors_15 = []
warnings_15 = []
validation_records_15 = []
generated_plots_15 = []
saved_reports_15 = []


def log_error_15(
    stage,
    ticker,
    message
):

    errors_15.append({

        "STAGE": stage,
        "TICKER": ticker,
        "ERROR": str(message)

    })

    print(
        f"[ERROR] {stage} | {ticker} | {message}"
    )


def log_warning_15(
    stage,
    ticker,
    message
):

    warnings_15.append({

        "STAGE": stage,
        "TICKER": ticker,
        "WARNING": str(message)

    })

    print(
        f"[REVIEW] {stage} | {ticker} | {message}"
    )


def numeric_15(value):

    try:

        result = float(value)

        if np.isfinite(result):

            return result

    except Exception:

        pass

    return np.nan


def valid_positive_15(value):

    value = numeric_15(value)

    return (
        np.isfinite(value)
        and value > 0
    )


def safe_divide_15(
    numerator,
    denominator
):

    numerator = numeric_15(
        numerator
    )

    denominator = numeric_15(
        denominator
    )

    if (
        np.isfinite(numerator)
        and np.isfinite(denominator)
        and denominator != 0
    ):

        return numerator / denominator

    return np.nan


def first_available_15(
    row,
    columns
):

    for column in columns:

        if column in row.index:

            value = numeric_15(
                row[column]
            )

            if np.isfinite(value):

                return value

    return np.nan


def normalized_cvm_15(value):

    value = numeric_15(value)

    if np.isfinite(value):

        return str(int(value))

    return None


def normalized_cnpj_15(value):

    if pd.isna(value):

        return None

    text = str(value).strip()

    if text.endswith(".0"):

        text = text[:-2]

    digits = "".join(

        character

        for character in text

        if character.isdigit()

    )

    if not digits:

        return None

    return digits.zfill(14)


def add_validation_15(
    name,
    condition,
    details=""
):

    validation_records_15.append({

        "VALIDATION": name,

        "STATUS": (
            "PASSED"
            if bool(condition)
            else "FAILED"
        ),

        "DETAILS": details

    })


def save_report_15(
    dataframe,
    filename,
    index=False
):

    if SAVE_OUTPUTS_15:

        path = REPORTS_DIR_15 / filename

        dataframe.to_csv(

            path,

            index=index,

            encoding="utf-8-sig"

        )

        saved_reports_15.append(
            str(path)
        )


def finish_plot_15(
    fig,
    filename
):

    fig.tight_layout()

    if SAVE_OUTPUTS_15:

        path = PLOTS_DIR_15 / filename

        fig.savefig(

            path,

            dpi=300,

            bbox_inches="tight",

            facecolor="white"

        )

        generated_plots_15.append(
            str(path)
        )

    if SHOW_PLOTS_15:

        plt.show()

    plt.close(fig)


print("\nENVIRONMENT VALIDATION COMPLETED")


# =============================================================================
# 03. ORDINARY SHARE INVESTMENT UNIVERSE
# =============================================================================

ORDINARY_TICKERS_15 = {

    "PETR4.SA": "PETR3.SA",
    "PRIO3.SA": "PRIO3.SA",
    "VALE3.SA": "VALE3.SA",
    "GGBR4.SA": "GGBR3.SA",
    "ITUB4.SA": "ITUB3.SA",
    "BBAS3.SA": "BBAS3.SA",
    "BBDC4.SA": "BBDC3.SA",
    "VIVT3.SA": "VIVT3.SA",
    "TIMS3.SA": "TIMS3.SA",
    "WEGE3.SA": "WEGE3.SA",
    "TOTS3.SA": "TOTS3.SA",
    "LWSA3.SA": "LWSA3.SA",
    "POSI3.SA": "POSI3.SA",
    "INTB3.SA": "INTB3.SA",
    "TUPY3.SA": "TUPY3.SA",
    "RAPT4.SA": "RAPT3.SA",
    "MYPK3.SA": "MYPK3.SA",
    "B3SA3.SA": "B3SA3.SA",
    "RENT3.SA": "RENT3.SA",
    "POMO4.SA": "POMO3.SA"

}


BANK_TICKERS_15 = {

    "ITUB3.SA",
    "BBAS3.SA",
    "BBDC3.SA"

}


df_15_universe = namespace_15[
    "df_08d1_v5_integrated_master"
].copy()


df_15_universe = df_15_universe[

    df_15_universe["TICKER"].isin(
        ORDINARY_TICKERS_15
    )

].copy()


df_15_universe = df_15_universe.rename(

    columns={

        "TICKER": "ORIGINAL_TICKER",

        "MARKET_PRICE": "ORIGINAL_MARKET_PRICE",

        "MARKET_PRICE_DATE":
            "ORIGINAL_MARKET_PRICE_DATE"

    }

)


df_15_universe["TICKER"] = (

    df_15_universe["ORIGINAL_TICKER"]

    .map(
        ORDINARY_TICKERS_15
    )

)


df_15_universe["TICKER_CHANGED"] = (

    df_15_universe["TICKER"]

    !=

    df_15_universe["ORIGINAL_TICKER"]

)


df_15_universe["CVM_KEY"] = (

    df_15_universe["CVM_CODE"]

    .apply(
        normalized_cvm_15
    )

)


df_15_universe["CNPJ_KEY"] = (

    df_15_universe["CNPJ_NORMALIZED"]

    .apply(
        normalized_cnpj_15
    )

)


df_15_universe["VALUATION_METHOD"] = np.where(

    df_15_universe["TICKER"].isin(
        BANK_TICKERS_15
    ),

    "RESIDUAL_INCOME",

    "FCFF_DCF"

)


print("\n" + "=" * 100)
print("ORDINARY SHARE INVESTMENT UNIVERSE")
print("=" * 100)

print(

    df_15_universe[

        [

            "ORIGINAL_TICKER",
            "TICKER",
            "COMPANY",
            "SECTOR",
            "TICKER_CHANGED",
            "VALUATION_METHOD"

        ]

    ].to_string(index=False)

)


# =============================================================================
# 04. MARKET DATA REFRESH
# =============================================================================

market_history_15 = {}
market_metadata_15 = {}

market_records_15 = []

existing_market_15 = namespace_15[
    "df_market_data"
].copy()

existing_market_15["DATE"] = pd.to_datetime(

    existing_market_15["DATE"],

    errors="coerce"

).dt.normalize()


def normalize_market_history_15(
    history
):

    if history is None or history.empty:

        return pd.DataFrame()

    history = history.copy()

    if isinstance(
        history.columns,
        pd.MultiIndex
    ):

        history.columns = (
            history.columns.get_level_values(0)
        )

    history = history.reset_index()

    history.columns = [

        str(column)

        .strip()

        .upper()

        .replace(" ", "_")

        for column in history.columns

    ]

    if "DATE" not in history.columns:

        if "DATETIME" in history.columns:

            history = history.rename(

                columns={
                    "DATETIME": "DATE"
                }

            )

    if "DATE" not in history.columns:

        return pd.DataFrame()

    history["DATE"] = pd.to_datetime(

        history["DATE"],

        errors="coerce",

        utc=True

    ).dt.tz_convert(None).dt.normalize()

    if "ADJ_CLOSE" not in history.columns:

        return pd.DataFrame()

    if "CLOSE" not in history.columns:

        return pd.DataFrame()

    for column in [

        "CLOSE",
        "ADJ_CLOSE",
        "DIVIDENDS",
        "STOCK_SPLITS",
        "VOLUME"

    ]:

        if column in history.columns:

            history[column] = pd.to_numeric(

                history[column],

                errors="coerce"

            )

    history = history[

        history["DATE"].notna()

        &

        history["DATE"].between(

            START_DATE_15,

            AS_OF_DATE_15

        )

        &

        history["CLOSE"].gt(0)

        &

        history["ADJ_CLOSE"].gt(0)

    ].copy()

    history = history.sort_values(
        "DATE"
    )

    duplicated_dates = history[
        "DATE"
    ].duplicated(
        keep=False
    )

    if duplicated_dates.any():

        history = history.loc[
            ~duplicated_dates
        ].copy()

    return history.set_index(
        "DATE"
    )


def fetch_market_history_15(
    ticker
):

    existing = existing_market_15[

        existing_market_15["TICKER"]
        == ticker

    ].copy()

    existing = normalize_market_history_15(
        existing
    )

    existing_is_recent = False

    if not existing.empty:

        age = (

            AS_OF_DATE_15

            - existing.index.max()

        ).days

        existing_is_recent = (

            age <= MAX_PRICE_AGE_DAYS_15

            and

            len(existing)
            >= MIN_MARKET_OBSERVATIONS_15

        )

    if existing_is_recent:

        return existing, "MEMORY_REUSED"

    if not REFRESH_MARKET_DATA_15:

        return existing, "MEMORY_ONLY"

    ticker_object = yf.Ticker(
        ticker
    )

    history = ticker_object.history(

        start=START_DATE_15.strftime(
            "%Y-%m-%d"
        ),

        end=YAHOO_END_DATE_15.strftime(
            "%Y-%m-%d"
        ),

        auto_adjust=False,

        actions=True,

        timeout=20

    )

    history = normalize_market_history_15(
        history
    )

    if history.empty:

        return existing, "REFRESH_UNAVAILABLE"

    return history, "YAHOO_REFRESH"


print("\n" + "=" * 100)
print("MARKET DATA VALIDATION AND REFRESH")
print("=" * 100)


for _, row_15 in df_15_universe.iterrows():

    ticker_15 = row_15["TICKER"]

    print(
        f"Processing {ticker_15}..."
    )

    try:

        history_15, source_15 = (

            fetch_market_history_15(
                ticker_15
            )

        )

        market_history_15[
            ticker_15
        ] = history_15

        if history_15.empty:

            raise ValueError(
                "No valid market history."
            )

        latest_date_15 = (
            history_15.index.max()
        )

        latest_price_15 = numeric_15(

            history_15["CLOSE"].iloc[-1]

        )

        price_age_15 = (

            AS_OF_DATE_15

            - latest_date_15

        ).days

        market_records_15.append({

            "TICKER": ticker_15,

            "CURRENT_PRICE":
                latest_price_15,

            "MARKET_PRICE_DATE":
                latest_date_15,

            "PRICE_AGE_DAYS":
                price_age_15,

            "MARKET_OBSERVATIONS":
                len(history_15),

            "MARKET_SOURCE":
                source_15,

            "MARKET_READY": (

                price_age_15
                <= MAX_PRICE_AGE_DAYS_15

                and

                len(history_15)
                >= MIN_MARKET_OBSERVATIONS_15

            )

        })

        print(

            f"  Price: {latest_price_15:.2f} | "

            f"Observations: {len(history_15)} | "

            f"Source: {source_15}"

        )

    except Exception as exc_15:

        log_error_15(

            "MARKET_HISTORY",

            ticker_15,

            exc_15

        )


    if ENABLE_MARKET_METADATA_15:

        try:

            metadata_15 = yf.Ticker(
                ticker_15
            ).get_info()

            market_metadata_15[
                ticker_15
            ] = metadata_15

        except Exception as exc_15:

            market_metadata_15[
                ticker_15
            ] = {}

            log_warning_15(

                "MARKET_METADATA",

                ticker_15,

                exc_15

            )


df_15_market = pd.DataFrame(

    market_records_15,

    columns=[

        "TICKER",
        "CURRENT_PRICE",
        "MARKET_PRICE_DATE",
        "PRICE_AGE_DAYS",
        "MARKET_OBSERVATIONS",
        "MARKET_SOURCE",
        "MARKET_READY"

    ]

)


df_15_universe = df_15_universe.merge(

    df_15_market,

    on="TICKER",

    how="left",

    validate="one_to_one"

)


# =============================================================================
# 05. SHARE CAPITAL SCALE RECONCILIATION
# =============================================================================

share_records_15 = []

scale_candidates_15 = [

    1,

    1000,

    1000000

]


for _, row_15 in df_15_universe.iterrows():

    ticker_15 = row_15["TICKER"]

    metadata_15 = market_metadata_15.get(

        ticker_15,

        {}

    )

    raw_on_15 = numeric_15(

        row_15.get(
            "OUTSTANDING_ON"
        )

    )

    raw_pn_15 = numeric_15(

        row_15.get(
            "OUTSTANDING_PN"
        )

    )

    raw_total_15 = numeric_15(

        row_15.get(
            "OUTSTANDING_TOTAL"
        )

    )

    metadata_shares_15 = numeric_15(

        metadata_15.get(
            "sharesOutstanding"
        )

    )

    metadata_market_cap_15 = numeric_15(

        metadata_15.get(
            "marketCap"
        )

    )

    metadata_price_15 = numeric_15(

        metadata_15.get(
            "regularMarketPrice"
        )

    )

    implied_shares_15 = safe_divide_15(

        metadata_market_cap_15,

        metadata_price_15

    )

    quantity_matches_15 = []

    for scale_15 in scale_candidates_15:

        scaled_total_15 = (

            raw_total_15

            * scale_15

        )

        error_15 = np.nan

        if (

            valid_positive_15(
                scaled_total_15
            )

            and

            valid_positive_15(
                metadata_shares_15
            )

        ):

            error_15 = abs(

                scaled_total_15

                / metadata_shares_15

                - 1

            )

        quantity_matches_15.append({

            "SCALE": scale_15,

            "SCALED_TOTAL":
                scaled_total_15,

            "RELATIVE_ERROR":
                error_15

        })


    valid_matches_15 = [

        item

        for item in quantity_matches_15

        if (

            np.isfinite(
                item["RELATIVE_ERROR"]
            )

            and

            item["RELATIVE_ERROR"]

            <= SHARE_RECONCILIATION_TOLERANCE_15

        )

    ]


    scale_15 = np.nan

    scale_status_15 = (
        "UNRESOLVED"
    )

    official_unit_verified_15 = (

        str(

            row_15.get(

                "SHARE_QUANTITY_UNIT_VERIFIED",

                False

            )

        ).lower() == "true"

    )


    if official_unit_verified_15:

        scale_15 = 1

        scale_status_15 = (
            "PREVIOUSLY_VERIFIED_UNIT"
        )


    elif len(valid_matches_15) == 1:

        scale_15 = valid_matches_15[0][
            "SCALE"
        ]

        scale_status_15 = (
            "VENDOR_SUPPORTED_SCALE_CANDIDATE"
        )


    elif (

        str(

            row_15.get(
                "FRE_QUANTITIES_MATCH",
                False
            )

        ).lower() == "true"

        and

        valid_positive_15(
            raw_total_15
        )

    ):

        scale_15 = 1

        scale_status_15 = (
            "CVM_CROSS_SOURCE_UNVERIFIED_UNIT"
        )


    scaled_on_15 = (

        raw_on_15 * scale_15

    )

    scaled_pn_15 = (

        raw_pn_15 * scale_15

    )

    scaled_total_15 = (

        raw_total_15 * scale_15

    )


    arithmetic_valid_15 = (

        valid_positive_15(
            scaled_total_15
        )

        and

        np.isfinite(
            scaled_on_15
        )

        and

        np.isfinite(
            scaled_pn_15
        )

        and

        scaled_on_15 >= 0

        and

        scaled_pn_15 >= 0

        and

        np.isclose(

            scaled_on_15
            + scaled_pn_15,

            scaled_total_15,

            rtol=1e-10,

            atol=1

        )

    )


    single_class_15 = (

        arithmetic_valid_15

        and

        scaled_on_15 > 0

        and

        scaled_pn_15 == 0

    )


    share_age_15 = numeric_15(

        row_15.get(
            "SHARE_AGE_DAYS"
        )

    )

    share_recent_15 = (

        np.isfinite(
            share_age_15
        )

        and

        0 <= share_age_15

        <= MAX_SHARE_AGE_DAYS_15

    )


    market_price_15 = numeric_15(

        row_15.get(
            "CURRENT_PRICE"
        )

    )


    # All share classes must be included in issuer market cap.

    preferred_price_15 = np.nan

    if arithmetic_valid_15:

        if scaled_pn_15 > 0:

            original_ticker_15 = row_15[
                "ORIGINAL_TICKER"
            ]

            if original_ticker_15.endswith(
                "4.SA"
            ):

                original_date_15 = pd.to_datetime(

                    row_15.get(
                        "ORIGINAL_MARKET_PRICE_DATE"
                    ),

                    errors="coerce"

                )

                if pd.notna(
                    original_date_15
                ):

                    original_age_15 = (

                        AS_OF_DATE_15

                        - original_date_15

                    ).days

                    if (

                        0 <= original_age_15

                        <= MAX_PRICE_AGE_DAYS_15

                    ):

                        preferred_price_15 = (

                            numeric_15(

                                row_15.get(
                                    "ORIGINAL_MARKET_PRICE"
                                )

                            )

                        )


    market_cap_scenario_15 = np.nan

    if (

        arithmetic_valid_15

        and

        share_recent_15

        and

        valid_positive_15(
            market_price_15
        )

    ):

        if single_class_15:

            market_cap_scenario_15 = (

                scaled_on_15

                * market_price_15

            )

        elif valid_positive_15(
            preferred_price_15
        ):

            market_cap_scenario_15 = (

                scaled_on_15

                * market_price_15

                +

                scaled_pn_15

                * preferred_price_15

            )


    share_records_15.append({

        "TICKER": ticker_15,

        "RAW_OUTSTANDING_ON":
            raw_on_15,

        "RAW_OUTSTANDING_PN":
            raw_pn_15,

        "RAW_OUTSTANDING_TOTAL":
            raw_total_15,

        "VENDOR_SHARES_OUTSTANDING":
            metadata_shares_15,

        "VENDOR_MARKET_CAP":
            metadata_market_cap_15,

        "VENDOR_IMPLIED_SHARES":
            implied_shares_15,

        "SHARE_SCALE_MULTIPLIER":
            scale_15,

        "SHARE_SCALE_STATUS":
            scale_status_15,

        "OUTSTANDING_ON_NORMALIZED":
            scaled_on_15,

        "OUTSTANDING_PN_NORMALIZED":
            scaled_pn_15,

        "OUTSTANDING_TOTAL_NORMALIZED":
            scaled_total_15,

        "SHARE_ARITHMETIC_VALID":
            arithmetic_valid_15,

        "SHARE_STRUCTURE_RECENT":
            share_recent_15,

        "SINGLE_ORDINARY_CLASS":
            single_class_15,

        "PREFERRED_SHARE_PRICE":
            preferred_price_15,

        "MARKET_CAP_SCENARIO":
            market_cap_scenario_15,

        "OFFICIAL_SHARE_UNIT_VERIFIED":
            official_unit_verified_15,

        "ECONOMIC_RIGHTS_VERIFIED":
            False,

        "MARKET_CAP_PRODUCTION_READY":
            False

    })


df_15_share_reconciliation = pd.DataFrame(
    share_records_15
)


df_15_universe = df_15_universe.merge(

    df_15_share_reconciliation,

    on="TICKER",

    how="left",

    validate="one_to_one"

)


print("\n" + "=" * 100)
print("SHARE CAPITAL RECONCILIATION")
print("=" * 100)

print(

    df_15_share_reconciliation[

        [

            "TICKER",
            "RAW_OUTSTANDING_TOTAL",
            "VENDOR_SHARES_OUTSTANDING",
            "SHARE_SCALE_MULTIPLIER",
            "OUTSTANDING_TOTAL_NORMALIZED",
            "SHARE_SCALE_STATUS"

        ]

    ].to_string(index=False)

)


# =============================================================================
# 06. RISK-FREE RATE
# =============================================================================

df_15_macro = namespace_15[
    "df_macro_long"
].copy()


df_15_macro["REFERENCE_DATE"] = pd.to_datetime(

    df_15_macro["REFERENCE_DATE"],

    errors="coerce"

).dt.normalize()


df_15_macro["VALUE"] = pd.to_numeric(

    df_15_macro["VALUE"],

    errors="coerce"

)


df_15_risk_free = df_15_macro[

    (

        df_15_macro["INDICATOR"]

        == "SELIC_ANNUALIZED"

    )

    &

    (

        df_15_macro["QUALITY_STATUS"]

        == "PASSED_BASIC_CHECKS"

    )

    &

    (

        df_15_macro["REFERENCE_DATE"]

        <= AS_OF_DATE_15

    )

    &

    df_15_macro["VALUE"].notna()

].sort_values(
    "REFERENCE_DATE"
)


if df_15_risk_free.empty:

    raise RuntimeError(

        "Validated risk-free rate unavailable."

    )


RISK_FREE_RATE_15 = (

    df_15_risk_free["VALUE"].iloc[-1]

    / 100

)


RISK_FREE_DATE_15 = (

    df_15_risk_free[
        "REFERENCE_DATE"
    ].iloc[-1]

)


risk_free_age_15 = (

    AS_OF_DATE_15

    - RISK_FREE_DATE_15

).days


if (

    risk_free_age_15

    > MAX_RISK_FREE_AGE_DAYS_15

):

    raise RuntimeError(

        "Risk-free rate is stale."

    )


if not (

    0 <= RISK_FREE_RATE_15 < 1

):

    raise RuntimeError(

        "Risk-free rate outside valid range."

    )


print(

    "\nRisk-free rate proxy:",

    round(

        RISK_FREE_RATE_15 * 100,

        4

    ),

    "%"

)


# =============================================================================
# 07. INDIVIDUAL MARKET RISK
# =============================================================================

benchmark_15, benchmark_source_15 = (

    fetch_market_history_15(
        "^BVSP"
    )

)


if benchmark_15.empty:

    raise RuntimeError(

        "Ibovespa benchmark unavailable."

    )


benchmark_prices_15 = benchmark_15[
    "ADJ_CLOSE"
].sort_index()


benchmark_returns_15 = (

    benchmark_prices_15

    .pct_change(
        fill_method=None
    )

)


risk_records_15 = []


for ticker_15, history_15 in (

    market_history_15.items()

):

    if history_15.empty:

        continue

    prices_15 = history_15[
        "ADJ_CLOSE"
    ].reindex(

        benchmark_prices_15.index

    )

    returns_15 = prices_15.pct_change(

        fill_method=None

    )

    aligned_15 = pd.concat(

        [

            returns_15.rename("ASSET"),

            benchmark_returns_15.rename(
                "MARKET"
            )

        ],

        axis=1

    ).dropna()


    aligned_15 = aligned_15[

        aligned_15["ASSET"].gt(-1)

        &

        aligned_15["MARKET"].gt(-1)

    ]


    if len(aligned_15) < (

        MIN_MARKET_OBSERVATIONS_15

    ):

        log_warning_15(

            "MARKET_RISK",

            ticker_15,

            "Insufficient matched observations."

        )

        continue


    asset_returns_15 = aligned_15[
        "ASSET"
    ]

    market_returns_15 = aligned_15[
        "MARKET"
    ]

    market_variance_15 = (

        market_returns_15.var(
            ddof=1
        )

    )

    beta_15 = safe_divide_15(

        asset_returns_15.cov(
            market_returns_15
        ),

        market_variance_15

    )

    volatility_15 = (

        asset_returns_15.std(
            ddof=1
        )

        * np.sqrt(
            TRADING_DAYS_15
        )

    )

    annual_return_15 = (

        asset_returns_15.mean()

        * TRADING_DAYS_15

    )

    losses_15 = -asset_returns_15

    var_95_15 = losses_15.quantile(
        0.95
    )

    var_99_15 = losses_15.quantile(
        0.99
    )

    sorted_losses_15 = np.sort(

        losses_15.to_numpy()

    )[::-1]

    tail_mass_15 = (

        len(sorted_losses_15)

        * 0.01

    )

    whole_tail_15 = int(
        np.floor(tail_mass_15)
    )

    fractional_tail_15 = (

        tail_mass_15

        - whole_tail_15

    )

    tail_sum_15 = sorted_losses_15[

        :whole_tail_15

    ].sum()

    if (

        fractional_tail_15 > 0

        and

        whole_tail_15
        < len(sorted_losses_15)

    ):

        tail_sum_15 += (

            fractional_tail_15

            * sorted_losses_15[
                whole_tail_15
            ]

        )

    es_99_15 = safe_divide_15(

        tail_sum_15,

        tail_mass_15

    )

    observed_prices_15 = prices_15.dropna()

    drawdown_15 = (

        observed_prices_15

        / observed_prices_15.cummax()

        - 1

    )

    risk_records_15.append({

        "TICKER": ticker_15,

        "BETA": beta_15,

        "ANNUAL_VOLATILITY_PCT":
            volatility_15 * 100,

        "HISTORICAL_ANNUAL_RETURN_PCT":
            annual_return_15 * 100,

        "HISTORICAL_VAR_95_PCT":
            var_95_15 * 100,

        "HISTORICAL_VAR_99_PCT":
            var_99_15 * 100,

        "HISTORICAL_CVAR_99_PCT":
            es_99_15 * 100,

        "MAX_DRAWDOWN_PCT":
            drawdown_15.min() * 100,

        "RISK_OBSERVATIONS":
            len(aligned_15),

        "RISK_START_DATE":
            aligned_15.index.min(),

        "RISK_END_DATE":
            aligned_15.index.max(),

        "RISK_FREE_PROXY_PCT":
            RISK_FREE_RATE_15 * 100,

        "SHARPE_CURRENT_RF_PROXY":

            safe_divide_15(

                annual_return_15

                - RISK_FREE_RATE_15,

                volatility_15

            ),

        "RISK_METHOD":
            "INDIVIDUAL_ORDINARY_SHARE_HISTORY"

    })


df_15_individual_risk = pd.DataFrame(

    risk_records_15,

    columns=[

        "TICKER",
        "BETA",
        "ANNUAL_VOLATILITY_PCT",
        "HISTORICAL_ANNUAL_RETURN_PCT",
        "HISTORICAL_VAR_95_PCT",
        "HISTORICAL_VAR_99_PCT",
        "HISTORICAL_CVAR_99_PCT",
        "MAX_DRAWDOWN_PCT",
        "RISK_OBSERVATIONS",
        "RISK_START_DATE",
        "RISK_END_DATE",
        "RISK_FREE_PROXY_PCT",
        "SHARPE_CURRENT_RF_PROXY",
        "RISK_METHOD"

    ]

)


df_15_universe = df_15_universe.merge(

    df_15_individual_risk,

    on="TICKER",

    how="left",

    validate="one_to_one"

)


# =============================================================================
# 08. CORPORATE FUNDAMENTAL INTEGRATION
# =============================================================================

df_15_corporate = namespace_15[
    "df_08c_enriched"
].copy()


df_15_banking = namespace_15[
    "df_kpi_banking"
].copy()


for frame_15 in [

    df_15_corporate,

    df_15_banking

]:

    frame_15["CVM_KEY"] = (

        frame_15["CVM_CODE"]

        .apply(
            normalized_cvm_15
        )

    )

    frame_15["CNPJ_KEY"] = (

        frame_15["CNPJ_NORMALIZED"]

        .apply(
            normalized_cnpj_15
        )

    )


def find_fundamentals_15(
    universe_row,
    source
):

    matched = source[

        (

            source["CVM_KEY"]

            == universe_row["CVM_KEY"]

        )

        &

        (

            source["CNPJ_KEY"]

            == universe_row["CNPJ_KEY"]

        )

    ].copy()

    if len(matched) != 1:

        return None

    return matched.iloc[0]


fundamental_records_15 = []


for _, row_15 in df_15_universe.iterrows():

    ticker_15 = row_15["TICKER"]

    is_bank_15 = ticker_15 in (
        BANK_TICKERS_15
    )

    source_15 = (

        df_15_banking

        if is_bank_15

        else df_15_corporate

    )

    fundamental_15 = find_fundamentals_15(

        row_15,

        source_15

    )

    if fundamental_15 is None:

        log_warning_15(

            "FUNDAMENTALS",

            ticker_15,

            "Unique historical fundamentals unavailable."

        )

        continue


    fundamental_records_15.append({

        "TICKER": ticker_15,

        "FUNDAMENTAL_YEAR":
            HISTORICAL_YEAR_15,

        "FUNDAMENTAL_SOURCE":
            "CVM_DFP_2025_MEMORY",

        "REVENUE": first_available_15(

            fundamental_15,

            ["REVENUE"]

        ),

        "EBIT": first_available_15(

            fundamental_15,

            ["EBIT"]

        ),

        "DA": first_available_15(

            fundamental_15,

            [

                "DA_EXPANDED_08C",

                "DA_PRELIMINARY"

            ]

        ),

        "CAPEX": first_available_15(

            fundamental_15,

            [

                "CAPEX_EXPANDED_08C",

                "CAPEX_PRELIMINARY"

            ]

        ),

        "OPERATING_NWC": first_available_15(

            fundamental_15,

            [

                "OPERATING_WORKING_CAPITAL_PROXY",

                "CLOSING_OPERATING_WC_PROXY"

            ]

        ),

        "NET_DEBT": first_available_15(

            fundamental_15,

            ["NET_DEBT"]

        ),

        "GROSS_DEBT": first_available_15(

            fundamental_15,

            ["GROSS_DEBT"]

        ),

        "TOTAL_EQUITY": first_available_15(

            fundamental_15,

            ["TOTAL_EQUITY"]

        ),

        "NET_INCOME": first_available_15(

            fundamental_15,

            ["NET_INCOME"]

        ),

        "REVENUE_GROWTH_PCT":

            first_available_15(

                fundamental_15,

                [

                    "HISTORICAL_REVENUE_GROWTH",

                    "REVENUE_GROWTH_PCT"

                ]

            ),

        "ROIC_PCT": first_available_15(

            fundamental_15,

            ["ROIC_SCENARIO_PCT"]

        ),

        "FUNDAMENTALS_UPDATED_2026":
            False

    })


df_15_fundamentals = pd.DataFrame(

    fundamental_records_15,

    columns=[

        "TICKER",
        "FUNDAMENTAL_YEAR",
        "FUNDAMENTAL_SOURCE",
        "REVENUE",
        "EBIT",
        "DA",
        "CAPEX",
        "OPERATING_NWC",
        "NET_DEBT",
        "GROSS_DEBT",
        "TOTAL_EQUITY",
        "NET_INCOME",
        "REVENUE_GROWTH_PCT",
        "ROIC_PCT",
        "FUNDAMENTALS_UPDATED_2026"

    ]

)


df_15_universe = df_15_universe.merge(

    df_15_fundamentals,

    on="TICKER",

    how="left",

    validate="one_to_one"

)


# =============================================================================
# 09. ECONOMIC SCENARIO PARAMETERS
# =============================================================================

SCENARIO_PARAMETERS_15 = {

    "BEAR": {

        "ERP": 0.08,

        "CREDIT_SPREAD": 0.06,

        "GROWTH_ADJUSTMENT": -0.03,

        "MARGIN_ADJUSTMENT": -0.02,

        "TERMINAL_GROWTH": 0.025,

        "BANK_ROE_ADJUSTMENT": -0.03,

        "BANK_PAYOUT": 0.35

    },

    "BASE": {

        "ERP": 0.06,

        "CREDIT_SPREAD": 0.04,

        "GROWTH_ADJUSTMENT": 0.00,

        "MARGIN_ADJUSTMENT": 0.00,

        "TERMINAL_GROWTH": 0.04,

        "BANK_ROE_ADJUSTMENT": 0.00,

        "BANK_PAYOUT": 0.45

    },

    "BULL": {

        "ERP": 0.04,

        "CREDIT_SPREAD": 0.02,

        "GROWTH_ADJUSTMENT": 0.03,

        "MARGIN_ADJUSTMENT": 0.02,

        "TERMINAL_GROWTH": 0.05,

        "BANK_ROE_ADJUSTMENT": 0.03,

        "BANK_PAYOUT": 0.55

    }

}


df_15_scenario_parameters = (

    pd.DataFrame(
        SCENARIO_PARAMETERS_15
    )

    .T

    .rename_axis("SCENARIO")

    .reset_index()

)


# =============================================================================
# 10. INDIVIDUAL CAPM AND WACC
# =============================================================================

wacc_records_15 = []


for _, row_15 in df_15_universe.iterrows():

    ticker_15 = row_15["TICKER"]

    beta_15 = numeric_15(

        row_15.get("BETA")

    )

    gross_debt_15 = numeric_15(

        row_15.get("GROSS_DEBT")

    )

    market_cap_15 = numeric_15(

        row_15.get(
            "MARKET_CAP_SCENARIO"
        )

    )

    for scenario_15, params_15 in (

        SCENARIO_PARAMETERS_15.items()

    ):

        cost_equity_15 = (

            RISK_FREE_RATE_15

            +

            beta_15

            * params_15["ERP"]

        )

        cost_debt_15 = (

            RISK_FREE_RATE_15

            +

            params_15["CREDIT_SPREAD"]

        )

        debt_weight_15 = np.nan

        equity_weight_15 = np.nan

        wacc_15 = np.nan

        status_15 = "UNAVAILABLE"

        if ticker_15 in BANK_TICKERS_15:

            status_15 = (

                "BANK_COST_OF_EQUITY_ONLY"

            )

        elif (

            valid_positive_15(
                market_cap_15
            )

            and

            np.isfinite(
                gross_debt_15
            )

            and

            gross_debt_15 >= 0

            and

            valid_positive_15(
                cost_equity_15
            )

        ):

            debt_weight_15 = (

                gross_debt_15

                /

                (

                    gross_debt_15

                    + market_cap_15

                )

            )

            equity_weight_15 = (

                1 - debt_weight_15

            )

            wacc_15 = (

                equity_weight_15

                * cost_equity_15

                +

                debt_weight_15

                * cost_debt_15

                * (1 - TAX_RATE_15)

            )

            status_15 = (

                "INDIVIDUAL_SCENARIO_WACC"

            )


        wacc_records_15.append({

            "TICKER": ticker_15,

            "SCENARIO": scenario_15,

            "BETA": beta_15,

            "RISK_FREE_RATE_PCT":
                RISK_FREE_RATE_15 * 100,

            "ERP_PCT":
                params_15["ERP"] * 100,

            "COST_OF_EQUITY_PCT":
                cost_equity_15 * 100,

            "COST_OF_DEBT_PROXY_PCT":
                cost_debt_15 * 100,

            "DEBT_WEIGHT_PCT":
                debt_weight_15 * 100,

            "EQUITY_WEIGHT_PCT":
                equity_weight_15 * 100,

            "WACC_PCT":
                wacc_15 * 100,

            "WACC_STATUS":
                status_15,

            "WACC_PRODUCTION_READY":
                False

        })


df_15_wacc = pd.DataFrame(
    wacc_records_15
)


# =============================================================================
# 11. VALUATION FUNCTIONS
# =============================================================================

def corporate_dcf_15(
    row,
    scenario,
    parameters,
    discount_rate
):

    revenue = numeric_15(
        row["REVENUE"]
    )

    ebit = numeric_15(
        row["EBIT"]
    )

    da = numeric_15(
        row["DA"]
    )

    capex = numeric_15(
        row["CAPEX"]
    )

    nwc = numeric_15(
        row["OPERATING_NWC"]
    )

    net_debt = numeric_15(
        row["NET_DEBT"]
    )

    growth_pct = numeric_15(
        row["REVENUE_GROWTH_PCT"]
    )

    required = [

        revenue,
        ebit,
        da,
        capex,
        nwc,
        net_debt,
        growth_pct,
        discount_rate

    ]

    if not np.all(
        np.isfinite(required)
    ):

        raise ValueError(
            "Incomplete corporate fundamentals."
        )

    if (

        revenue <= 0

        or da < 0

        or capex < 0

    ):

        raise ValueError(
            "Invalid operating fundamentals."
        )

    terminal_growth = parameters[
        "TERMINAL_GROWTH"
    ]

    if (

        discount_rate - terminal_growth

        < MIN_WACC_GROWTH_SPREAD_15

    ):

        raise ValueError(
            "Insufficient WACC-growth spread."
        )

    initial_growth = np.clip(

        growth_pct / 100

        + parameters["GROWTH_ADJUSTMENT"],

        -0.15,

        0.25

    )

    ebit_margin = (

        ebit / revenue

        + parameters["MARGIN_ADJUSTMENT"]

    )

    da_ratio = da / revenue

    capex_ratio = capex / revenue

    nwc_ratio = nwc / revenue

    projection = []

    prior_revenue = revenue

    prior_nwc = nwc

    for year in range(

        TRANSITION_YEAR_15,

        TERMINAL_YEAR_15 + 1

    ):

        convergence = np.clip(

            (year - TRANSITION_YEAR_15)

            /

            (

                FORECAST_YEARS_15[-1]

                - TRANSITION_YEAR_15

            ),

            0,

            1

        )

        growth = (

            initial_growth

            * (1 - convergence)

            +

            terminal_growth

            * convergence

        )

        projected_revenue = (

            prior_revenue

            * (1 + growth)

        )

        projected_ebit = (

            projected_revenue

            * ebit_margin

        )

        projected_tax = (

            max(
                projected_ebit,
                0
            )

            * TAX_RATE_15

        )

        nopat = (

            projected_ebit

            - projected_tax

        )

        projected_da = (

            projected_revenue

            * da_ratio

        )

        projected_capex = (

            projected_revenue

            * capex_ratio

        )

        projected_nwc = (

            projected_revenue

            * nwc_ratio

        )

        delta_nwc = (

            projected_nwc

            - prior_nwc

        )

        fcff = (

            nopat

            + projected_da

            - projected_capex

            - delta_nwc

        )

        projection.append({

            "TICKER": row["TICKER"],

            "SCENARIO": scenario,

            "YEAR": year,

            "REVENUE":
                projected_revenue,

            "REVENUE_GROWTH_PCT":
                growth * 100,

            "EBIT":
                projected_ebit,

            "EBITDA":

                projected_ebit
                + projected_da,

            "NOPAT":
                nopat,

            "DA":
                projected_da,

            "CAPEX":
                projected_capex,

            "OPERATING_NWC":
                projected_nwc,

            "DELTA_NWC":
                delta_nwc,

            "FCFF":
                fcff,

            "DISCOUNT_RATE_PCT":
                discount_rate * 100

        })

        prior_revenue = projected_revenue

        prior_nwc = projected_nwc


    forecast = pd.DataFrame(
        projection
    )

    terminal_fcff = forecast.loc[

        forecast["YEAR"]
        == TERMINAL_YEAR_15,

        "FCFF"

    ].iloc[0]

    if terminal_fcff <= 0:

        raise ValueError(

            "Non-positive terminal FCFF."

        )

    terminal_value = (

        terminal_fcff

        /

        (

            discount_rate

            - terminal_growth

        )

    )

    valuations = []

    for valuation_year in range(

        TRANSITION_YEAR_15,

        FORECAST_YEARS_15[-1] + 1

    ):

        remaining = forecast[

            forecast["YEAR"].gt(
                valuation_year
            )

            &

            forecast["YEAR"].le(
                FORECAST_YEARS_15[-1]
            )

        ].copy()

        remaining["PERIOD"] = (

            remaining["YEAR"]

            - valuation_year

        )

        pv_explicit = (

            remaining["FCFF"]

            /

            (

                (1 + discount_rate)

                ** remaining["PERIOD"]

            )

        ).sum()

        terminal_period = (

            FORECAST_YEARS_15[-1]

            - valuation_year

        )

        pv_terminal = (

            terminal_value

            /

            (

                (1 + discount_rate)

                ** terminal_period

            )

        )

        enterprise_value = (

            pv_explicit

            + pv_terminal

        )

        equity_value = (

            enterprise_value

            - net_debt

        )

        valuations.append({

            "TICKER": row["TICKER"],

            "SCENARIO": scenario,

            "VALUATION_YEAR":
                valuation_year,

            "METHOD":
                "FCFF_DCF",

            "ENTERPRISE_VALUE":
                enterprise_value,

            "EQUITY_VALUE":
                equity_value,

            "PV_EXPLICIT":
                pv_explicit,

            "PV_TERMINAL":
                pv_terminal,

            "TERMINAL_VALUE":
                terminal_value,

            "TERMINAL_CASH_FLOW":
                terminal_fcff,

            "NET_DEBT_ASSUMPTION":
                net_debt,

            "DISCOUNT_RATE_PCT":
                discount_rate * 100,

            "TERMINAL_GROWTH_PCT":
                terminal_growth * 100,

            "DIVIDENDS_PROJECTED":
                np.nan,

            "NET_DEBT_PROJECTION_STATUS":
                "CONSTANT_2025_NET_DEBT_SCENARIO"

        })

    return forecast, pd.DataFrame(
        valuations
    )


def banking_residual_income_15(
    row,
    scenario,
    parameters,
    cost_equity
):

    book_equity = numeric_15(

        row["TOTAL_EQUITY"]

    )

    net_income = numeric_15(

        row["NET_INCOME"]

    )

    if not (

        valid_positive_15(
            book_equity
        )

        and

        np.isfinite(
            net_income
        )

        and

        valid_positive_15(
            cost_equity
        )

    ):

        raise ValueError(

            "Incomplete banking fundamentals."

        )

    historical_roe = (

        net_income

        / book_equity

    )

    scenario_roe = np.clip(

        historical_roe

        + parameters["BANK_ROE_ADJUSTMENT"],

        -0.10,

        0.35

    )

    payout = parameters[
        "BANK_PAYOUT"
    ]

    terminal_growth = parameters[
        "TERMINAL_GROWTH"
    ]

    if (

        cost_equity - terminal_growth

        < MIN_WACC_GROWTH_SPREAD_15

    ):

        raise ValueError(

            "Insufficient cost-of-equity spread."

        )

    terminal_roe = scenario_roe

    if terminal_roe <= terminal_growth:

        raise ValueError(

            "Terminal ROE cannot support growth."

        )

    terminal_payout = (

        1

        - terminal_growth

        / terminal_roe

    )

    if not (

        0 <= terminal_payout <= 1

    ):

        raise ValueError(

            "Invalid sustainable terminal payout."

        )

    projections = []

    opening_book = book_equity

    for year in range(

        TRANSITION_YEAR_15,

        TERMINAL_YEAR_15 + 1

    ):

        earnings = (

            opening_book

            * scenario_roe

        )

        current_payout = (

            terminal_payout

            if year == TERMINAL_YEAR_15

            else payout

        )

        dividends = (

            max(earnings, 0)

            * current_payout

        )

        closing_book = (

            opening_book

            + earnings

            - dividends

        )

        residual_income = (

            earnings

            -

            opening_book

            * cost_equity

        )

        if closing_book <= 0:

            raise ValueError(

                "Non-positive projected book equity."

            )

        projections.append({

            "TICKER": row["TICKER"],

            "SCENARIO": scenario,

            "YEAR": year,

            "OPENING_BOOK_EQUITY":
                opening_book,

            "NET_INCOME":
                earnings,

            "DIVIDENDS":
                dividends,

            "CLOSING_BOOK_EQUITY":
                closing_book,

            "RESIDUAL_INCOME":
                residual_income,

            "ROE_PCT":
                scenario_roe * 100,

            "PAYOUT_PCT":
                current_payout * 100,

            "DISCOUNT_RATE_PCT":
                cost_equity * 100

        })

        opening_book = closing_book

    forecast = pd.DataFrame(
        projections
    )

    terminal_residual_income = forecast.loc[

        forecast["YEAR"]
        == TERMINAL_YEAR_15,

        "RESIDUAL_INCOME"

    ].iloc[0]

    terminal_value = (

        terminal_residual_income

        /

        (

            cost_equity

            - terminal_growth

        )

    )

    valuations = []

    for valuation_year in range(

        TRANSITION_YEAR_15,

        FORECAST_YEARS_15[-1] + 1

    ):

        current_book = forecast.loc[

            forecast["YEAR"]
            == valuation_year,

            "CLOSING_BOOK_EQUITY"

        ].iloc[0]

        remaining = forecast[

            forecast["YEAR"].gt(
                valuation_year
            )

            &

            forecast["YEAR"].le(
                FORECAST_YEARS_15[-1]
            )

        ].copy()

        periods = (

            remaining["YEAR"]

            - valuation_year

        )

        pv_explicit = (

            remaining["RESIDUAL_INCOME"]

            /

            (

                (1 + cost_equity)

                ** periods

            )

        ).sum()

        pv_terminal = (

            terminal_value

            /

            (

                (1 + cost_equity)

                ** (

                    FORECAST_YEARS_15[-1]

                    - valuation_year

                )

            )

        )

        equity_value = (

            current_book

            + pv_explicit

            + pv_terminal

        )

        annual_dividends = forecast.loc[

            forecast["YEAR"]
            == valuation_year,

            "DIVIDENDS"

        ].iloc[0]

        valuations.append({

            "TICKER": row["TICKER"],

            "SCENARIO": scenario,

            "VALUATION_YEAR":
                valuation_year,

            "METHOD":
                "RESIDUAL_INCOME",

            "ENTERPRISE_VALUE":
                np.nan,

            "EQUITY_VALUE":
                equity_value,

            "PV_EXPLICIT":
                pv_explicit,

            "PV_TERMINAL":
                pv_terminal,

            "TERMINAL_VALUE":
                terminal_value,

            "TERMINAL_CASH_FLOW":
                terminal_residual_income,

            "NET_DEBT_ASSUMPTION":
                np.nan,

            "BOOK_EQUITY":
                current_book,

            "DISCOUNT_RATE_PCT":
                cost_equity * 100,

            "TERMINAL_GROWTH_PCT":
                terminal_growth * 100,

            "DIVIDENDS_PROJECTED":
                annual_dividends,

            "NET_DEBT_PROJECTION_STATUS":
                "NOT_APPLICABLE_BANK"

        })

    return forecast, pd.DataFrame(
        valuations
    )


# =============================================================================
# 12. EXECUTE FUNDAMENTAL VALUATION
# =============================================================================

forecast_frames_15 = []
valuation_frames_15 = []
valuation_exclusions_15 = []


print("\n" + "=" * 100)
print("FUNDAMENTAL VALUATION EXECUTION")
print("=" * 100)


for _, row_15 in df_15_universe.iterrows():

    ticker_15 = row_15["TICKER"]

    for scenario_15 in SCENARIOS_15:

        try:

            rates_15 = df_15_wacc[

                (

                    df_15_wacc["TICKER"]

                    == ticker_15

                )

                &

                (

                    df_15_wacc["SCENARIO"]

                    == scenario_15

                )

            ]

            if len(rates_15) != 1:

                raise ValueError(

                    "Unique discount rate unavailable."

                )

            rate_row_15 = rates_15.iloc[0]

            params_15 = (

                SCENARIO_PARAMETERS_15[
                    scenario_15
                ]

            )

            if ticker_15 in BANK_TICKERS_15:

                discount_rate_15 = (

                    numeric_15(

                        rate_row_15[
                            "COST_OF_EQUITY_PCT"
                        ]

                    )

                    / 100

                )

                forecast_15, valuation_15 = (

                    banking_residual_income_15(

                        row_15,

                        scenario_15,

                        params_15,

                        discount_rate_15

                    )

                )

            else:

                discount_rate_15 = (

                    numeric_15(

                        rate_row_15[
                            "WACC_PCT"
                        ]

                    )

                    / 100

                )

                forecast_15, valuation_15 = (

                    corporate_dcf_15(

                        row_15,

                        scenario_15,

                        params_15,

                        discount_rate_15

                    )

                )

            forecast_frames_15.append(
                forecast_15
            )

            valuation_frames_15.append(
                valuation_15
            )

            print(

                f"{ticker_15:12s} | "

                f"{scenario_15:5s} | "

                "VALUATION COMPLETED"

            )

        except Exception as exc_15:

            valuation_exclusions_15.append({

                "TICKER": ticker_15,

                "SCENARIO": scenario_15,

                "REASON": str(exc_15)

            })

            log_warning_15(

                "VALUATION",

                ticker_15,

                f"{scenario_15}: {exc_15}"

            )


df_15_forecast = (

    pd.concat(

        forecast_frames_15,

        ignore_index=True,

        sort=False

    )

    if forecast_frames_15

    else pd.DataFrame()

)


df_15_valuation = (

    pd.concat(

        valuation_frames_15,

        ignore_index=True,

        sort=False

    )

    if valuation_frames_15

    else pd.DataFrame(

        columns=[

            "TICKER",
            "SCENARIO",
            "VALUATION_YEAR",
            "METHOD",
            "ENTERPRISE_VALUE",
            "EQUITY_VALUE",
            "PV_EXPLICIT",
            "PV_TERMINAL",
            "TERMINAL_VALUE",
            "TERMINAL_CASH_FLOW",
            "DISCOUNT_RATE_PCT",
            "TERMINAL_GROWTH_PCT",
            "DIVIDENDS_PROJECTED"

        ]

    )

)


df_15_valuation_exclusions = pd.DataFrame(

    valuation_exclusions_15,

    columns=[

        "TICKER",

        "SCENARIO",

        "REASON"

    ]

)


# =============================================================================
# 13. ANNUAL SHARE PRICE TARGETS
# =============================================================================

target_columns_15 = [

    "TICKER",
    "COMPANY",
    "SECTOR",
    "CURRENT_PRICE",
    "OUTSTANDING_ON_NORMALIZED",
    "OUTSTANDING_PN_NORMALIZED",
    "OUTSTANDING_TOTAL_NORMALIZED",
    "SHARE_SCALE_STATUS",
    "SHARE_ARITHMETIC_VALID",
    "SHARE_STRUCTURE_RECENT",
    "SINGLE_ORDINARY_CLASS",
    "OFFICIAL_SHARE_UNIT_VERIFIED",
    "ECONOMIC_RIGHTS_VERIFIED"

]


df_15_price_targets = df_15_valuation.merge(

    df_15_universe[
        target_columns_15
    ],

    on="TICKER",

    how="left",

    validate="many_to_one"

)


df_15_price_targets[
    "PRICE_TARGET_SCENARIO"
] = np.nan


df_15_price_targets[
    "PRICE_TARGET_VALIDATED"
] = np.nan


df_15_price_targets[
    "DIVIDENDS_PER_SHARE_SCENARIO"
] = np.nan


df_15_price_targets[
    "PRICE_TARGET_STATUS"
] = "UNAVAILABLE"


for index_15, row_15 in (

    df_15_price_targets.iterrows()

):

    equity_15 = numeric_15(

        row_15["EQUITY_VALUE"]

    )

    shares_15 = numeric_15(

        row_15[
            "OUTSTANDING_TOTAL_NORMALIZED"
        ]

    )

    if not (

        valid_positive_15(
            equity_15
        )

        and

        valid_positive_15(
            shares_15
        )

        and

        bool(

            row_15[
                "SHARE_ARITHMETIC_VALID"
            ]

        )

        and

        bool(

            row_15[
                "SHARE_STRUCTURE_RECENT"
            ]

        )

    ):

        continue

    if not ENABLE_PRELIMINARY_VALUATION_15:

        continue

    # Single-class companies:
    # Equity divided by total outstanding shares.
    #
    # Multi-class companies:
    # Explicit equal-economic-rights scenario only.
    # This is not a verified class-specific fair value.

    price_target_15 = (

        equity_15

        / shares_15

    )

    df_15_price_targets.loc[

        index_15,

        "PRICE_TARGET_SCENARIO"

    ] = price_target_15


    if bool(

        row_15[
            "SINGLE_ORDINARY_CLASS"
        ]

    ):

        status_15 = (

            "PRELIMINARY_SINGLE_CLASS"

        )

    else:

        status_15 = (

            "EQUAL_ECONOMIC_RIGHTS_ASSUMPTION"

        )

    df_15_price_targets.loc[

        index_15,

        "PRICE_TARGET_STATUS"

    ] = status_15


    dividends_15 = numeric_15(

        row_15.get(
            "DIVIDENDS_PROJECTED"
        )

    )

    if np.isfinite(
        dividends_15
    ):

        df_15_price_targets.loc[

            index_15,

            "DIVIDENDS_PER_SHARE_SCENARIO"

        ] = (

            dividends_15

            / shares_15

        )


df_15_price_targets[
    "UPSIDE_SCENARIO_PCT"
] = (

    (

        df_15_price_targets[
            "PRICE_TARGET_SCENARIO"
        ]

        /

        df_15_price_targets[
            "CURRENT_PRICE"
        ].where(

            df_15_price_targets[
                "CURRENT_PRICE"
            ].gt(0)

        )

    )

    - 1

) * 100


df_15_price_targets[
    "MARGIN_OF_SAFETY_SCENARIO_PCT"
] = (

    1

    -

    df_15_price_targets[
        "CURRENT_PRICE"
    ]

    /

    df_15_price_targets[
        "PRICE_TARGET_SCENARIO"
    ].where(

        df_15_price_targets[
            "PRICE_TARGET_SCENARIO"
        ].gt(0)

    )

) * 100


df_15_price_targets[
    "PRODUCTION_READY"
] = False


df_15_price_targets[
    "INVESTMENT_RECOMMENDATION"
] = False


# =============================================================================
# 14. RELATIVE VALUATION
# =============================================================================

df_15_relative_valuation = df_15_universe[

    [

        "TICKER",
        "COMPANY",
        "SECTOR",
        "CURRENT_PRICE",
        "MARKET_CAP_SCENARIO",
        "NET_DEBT",
        "NET_INCOME",
        "TOTAL_EQUITY",
        "REVENUE",
        "EBIT",
        "DA",
        "ROIC_PCT"

    ]

].copy()


df_15_relative_valuation[
    "EBITDA"
] = (

    df_15_relative_valuation["EBIT"]

    +

    df_15_relative_valuation["DA"]

)


df_15_relative_valuation[
    "ENTERPRISE_VALUE_SCENARIO"
] = (

    df_15_relative_valuation[
        "MARKET_CAP_SCENARIO"
    ]

    +

    df_15_relative_valuation[
        "NET_DEBT"
    ]

)


df_15_relative_valuation[
    "PE_SCENARIO"
] = (

    df_15_relative_valuation[
        "MARKET_CAP_SCENARIO"
    ]

    /

    df_15_relative_valuation[
        "NET_INCOME"
    ].where(

        df_15_relative_valuation[
            "NET_INCOME"
        ].gt(0)

    )

)


df_15_relative_valuation[
    "PB_SCENARIO"
] = (

    df_15_relative_valuation[
        "MARKET_CAP_SCENARIO"
    ]

    /

    df_15_relative_valuation[
        "TOTAL_EQUITY"
    ].where(

        df_15_relative_valuation[
            "TOTAL_EQUITY"
        ].gt(0)

    )

)


df_15_relative_valuation[
    "EV_EBITDA_SCENARIO"
] = (

    df_15_relative_valuation[
        "ENTERPRISE_VALUE_SCENARIO"
    ]

    /

    df_15_relative_valuation[
        "EBITDA"
    ].where(

        df_15_relative_valuation[
            "EBITDA"
        ].gt(0)

    )

)


bank_mask_15 = (

    df_15_relative_valuation[
        "TICKER"
    ].isin(

        BANK_TICKERS_15

    )

)


df_15_relative_valuation.loc[

    bank_mask_15,

    [

        "ENTERPRISE_VALUE_SCENARIO",

        "EV_EBITDA_SCENARIO"

    ]

] = np.nan


df_15_relative_valuation[
    "MULTIPLE_STATUS"
] = "PRELIMINARY_HISTORICAL_MULTIPLES"


# =============================================================================
# 15. CONSOLIDATED INVESTMENT OUTLOOK 2031
# =============================================================================

df_15_investment_outlook = df_15_universe[

    [

        "TICKER",
        "ORIGINAL_TICKER",
        "COMPANY",
        "SECTOR",
        "VALUATION_METHOD",
        "CURRENT_PRICE",
        "MARKET_PRICE_DATE",
        "MARKET_CAP_SCENARIO",
        "SHARE_SCALE_STATUS",
        "BETA",
        "ANNUAL_VOLATILITY_PCT",
        "HISTORICAL_VAR_99_PCT",
        "HISTORICAL_CVAR_99_PCT",
        "MAX_DRAWDOWN_PCT",
        "ROIC_PCT"

    ]

].copy()


base_targets_15 = df_15_price_targets[

    df_15_price_targets[
        "SCENARIO"
    ].eq("BASE")

].copy()


for year_15 in range(

    TRANSITION_YEAR_15,

    FORECAST_YEARS_15[-1] + 1

):

    year_targets_15 = base_targets_15[

        base_targets_15[
            "VALUATION_YEAR"
        ].eq(year_15)

    ][

        [

            "TICKER",

            "PRICE_TARGET_SCENARIO"

        ]

    ].rename(

        columns={

            "PRICE_TARGET_SCENARIO":

                f"TARGET_{year_15}_BASE"

        }

    )

    df_15_investment_outlook = (

        df_15_investment_outlook.merge(

            year_targets_15,

            on="TICKER",

            how="left",

            validate="one_to_one"

        )

    )


for scenario_15 in ["BEAR", "BULL"]:

    scenario_targets_15 = (

        df_15_price_targets[

            (

                df_15_price_targets[
                    "SCENARIO"
                ].eq(scenario_15)

            )

            &

            (

                df_15_price_targets[
                    "VALUATION_YEAR"
                ].eq(2031)

            )

        ][

            [

                "TICKER",

                "PRICE_TARGET_SCENARIO"

            ]

        ].rename(

            columns={

                "PRICE_TARGET_SCENARIO":

                    f"TARGET_2031_{scenario_15}"

            }

        )

    )

    df_15_investment_outlook = (

        df_15_investment_outlook.merge(

            scenario_targets_15,

            on="TICKER",

            how="left",

            validate="one_to_one"

        )

    )


base_wacc_15 = df_15_wacc[

    df_15_wacc["SCENARIO"].eq(
        "BASE"
    )

][

    [

        "TICKER",

        "COST_OF_EQUITY_PCT",

        "WACC_PCT"

    ]

]


df_15_investment_outlook = (

    df_15_investment_outlook.merge(

        base_wacc_15,

        on="TICKER",

        how="left",

        validate="one_to_one"

    )

)


df_15_investment_outlook[
    "ROIC_WACC_SPREAD_PP"
] = (

    df_15_investment_outlook[
        "ROIC_PCT"
    ]

    -

    df_15_investment_outlook[
        "WACC_PCT"
    ]

)


df_15_investment_outlook[
    "UPSIDE_2031_BASE_PCT"
] = (

    (

        df_15_investment_outlook[
            "TARGET_2031_BASE"
        ]

        /

        df_15_investment_outlook[
            "CURRENT_PRICE"
        ].where(

            df_15_investment_outlook[
                "CURRENT_PRICE"
            ].gt(0)

        )

    )

    - 1

) * 100


df_15_investment_outlook[
    "EXPECTED_PRICE_CAGR_PCT"
] = (

    (

        df_15_investment_outlook[
            "TARGET_2031_BASE"
        ].where(

            df_15_investment_outlook[
                "TARGET_2031_BASE"
            ].gt(0)

        )

        /

        df_15_investment_outlook[
            "CURRENT_PRICE"
        ].where(

            df_15_investment_outlook[
                "CURRENT_PRICE"
            ].gt(0)

        )

    )

    ** (1 / 5)

    - 1

) * 100


df_15_investment_outlook[
    "CURRENT_INTRINSIC_VALUE_SCENARIO"
] = (

    df_15_investment_outlook[
        "TARGET_2026_BASE"
    ]

)


df_15_investment_outlook[
    "CURRENT_MARGIN_OF_SAFETY_PCT"
] = (

    1

    -

    df_15_investment_outlook[
        "CURRENT_PRICE"
    ]

    /

    df_15_investment_outlook[
        "TARGET_2026_BASE"
    ].where(

        df_15_investment_outlook[
            "TARGET_2026_BASE"
        ].gt(0)

    )

) * 100


dividend_rows_15 = base_targets_15[

    base_targets_15[
        "VALUATION_YEAR"
    ].isin(

        FORECAST_YEARS_15

    )

]


dividend_summary_15 = (

    dividend_rows_15.groupby(
        "TICKER"
    )[

        "DIVIDENDS_PER_SHARE_SCENARIO"

    ]

    .agg(

        DIVIDEND_OBSERVATIONS="count",

        PROJECTED_DIVIDENDS_2027_2031="sum"

    )

    .reset_index()

)


dividend_summary_15.loc[

    dividend_summary_15[
        "DIVIDEND_OBSERVATIONS"
    ].ne(5),

    "PROJECTED_DIVIDENDS_2027_2031"

] = np.nan


df_15_investment_outlook = (

    df_15_investment_outlook.merge(

        dividend_summary_15,

        on="TICKER",

        how="left",

        validate="one_to_one"

    )

)


df_15_investment_outlook[
    "TOTAL_RETURN_SCENARIO_PCT"
] = (

    (

        df_15_investment_outlook[
            "TARGET_2031_BASE"
        ]

        +

        df_15_investment_outlook[
            "PROJECTED_DIVIDENDS_2027_2031"
        ]

    )

    /

    df_15_investment_outlook[
        "CURRENT_PRICE"
    ].where(

        df_15_investment_outlook[
            "CURRENT_PRICE"
        ].gt(0)

    )

    - 1

) * 100


df_15_investment_outlook[
    "VALUATION_CONFIDENCE"
] = np.where(

    df_15_investment_outlook[
        "TARGET_2031_BASE"
    ].notna(),

    "PRELIMINARY_SCENARIO",

    "INSUFFICIENT_DATA"

)


df_15_investment_outlook[
    "OUTLOOK_RANK"
] = (

    df_15_investment_outlook[
        "UPSIDE_2031_BASE_PCT"
    ]

    .rank(

        ascending=False,

        method="min"

    )

    .astype("Int64")

)


df_15_investment_outlook[
    "ML_INCLUDED"
] = False


df_15_investment_outlook[
    "PRODUCTION_READY"
] = False


df_15_investment_outlook = (

    df_15_investment_outlook.sort_values(

        "OUTLOOK_RANK",

        na_position="last"

    )

    .reset_index(drop=True)

)


# =============================================================================
# 16. VALUATION VALIDATION
# =============================================================================

add_validation_15(

    "Universe contains 20 companies",

    len(df_15_universe) == 20

)


add_validation_15(

    "Unique investment tickers",

    df_15_universe[
        "TICKER"
    ].is_unique

)


add_validation_15(

    "Ordinary share ticker candidates",

    df_15_universe[
        "TICKER"
    ].str.endswith("3.SA").all(),

    "Ticker suffix is not independent class verification."

)


add_validation_15(

    "Unique issuer identifiers",

    not df_15_universe.duplicated(

        [

            "CNPJ_KEY",

            "CVM_KEY"

        ]

    ).any()

)


add_validation_15(

    "No duplicate valuation scenarios",

    not df_15_valuation.duplicated(

        [

            "TICKER",

            "SCENARIO",

            "VALUATION_YEAR"

        ]

    ).any()

)


if not df_15_valuation.empty:

    discount_spread_15 = (

        df_15_valuation[
            "DISCOUNT_RATE_PCT"
        ]

        -

        df_15_valuation[
            "TERMINAL_GROWTH_PCT"
        ]

    )

    add_validation_15(

        "Discount rate exceeds terminal growth",

        discount_spread_15.ge(

            MIN_WACC_GROWTH_SPREAD_15 * 100

            - 1e-8

        ).all()

    )


    corporate_values_15 = df_15_valuation[

        df_15_valuation[
            "METHOD"
        ].eq("FCFF_DCF")

    ]

    if not corporate_values_15.empty:

        add_validation_15(

            "DCF enterprise value identity",

            np.allclose(

                corporate_values_15[
                    "ENTERPRISE_VALUE"
                ],

                corporate_values_15[
                    "PV_EXPLICIT"
                ]

                +

                corporate_values_15[
                    "PV_TERMINAL"
                ],

                rtol=1e-9,

                atol=1

            )

        )

        add_validation_15(

            "DCF equity bridge identity",

            np.allclose(

                corporate_values_15[
                    "EQUITY_VALUE"
                ],

                corporate_values_15[
                    "ENTERPRISE_VALUE"
                ]

                -

                corporate_values_15[
                    "NET_DEBT_ASSUMPTION"
                ],

                rtol=1e-9,

                atol=1

            )

        )


    bank_values_15 = df_15_valuation[

        df_15_valuation[
            "METHOD"
        ].eq("RESIDUAL_INCOME")

    ]

    if not bank_values_15.empty:

        add_validation_15(

            "Bank residual income identity",

            np.allclose(

                bank_values_15[
                    "EQUITY_VALUE"
                ],

                bank_values_15[
                    "BOOK_EQUITY"
                ]

                +

                bank_values_15[
                    "PV_EXPLICIT"
                ]

                +

                bank_values_15[
                    "PV_TERMINAL"
                ],

                rtol=1e-9,

                atol=1

            )

        )


valid_targets_15 = df_15_price_targets[

    df_15_price_targets[
        "PRICE_TARGET_SCENARIO"
    ].notna()

]


if not valid_targets_15.empty:

    add_validation_15(

        "Positive scenario share prices",

        valid_targets_15[
            "PRICE_TARGET_SCENARIO"
        ].gt(0).all()

    )

    add_validation_15(

        "Per-share equity allocation identity",

        np.allclose(

            valid_targets_15[
                "PRICE_TARGET_SCENARIO"
            ]

            *

            valid_targets_15[
                "OUTSTANDING_TOTAL_NORMALIZED"
            ],

            valid_targets_15[
                "EQUITY_VALUE"
            ],

            rtol=1e-9,

            atol=1

        )

    )


add_validation_15(

    "Machine learning excluded",

    not df_15_investment_outlook[
        "ML_INCLUDED"
    ].any()

)


add_validation_15(

    "Production readiness blocked",

    not df_15_investment_outlook[
        "PRODUCTION_READY"
    ].any()

)


add_validation_15(

    "Unverified targets not presented as validated",

    df_15_price_targets[
        "PRICE_TARGET_VALIDATED"
    ].isna().all()

)


df_15_validation = pd.DataFrame(
    validation_records_15
)


# =============================================================================
# 17. SCENARIO ORDERING AND COVERAGE
# =============================================================================

df_15_scenario_review = (

    df_15_investment_outlook[

        [

            "TICKER",

            "COMPANY",

            "TARGET_2031_BEAR",

            "TARGET_2031_BASE",

            "TARGET_2031_BULL"

        ]

    ].copy()

)


df_15_scenario_review[
    "COMPLETE_SCENARIOS"
] = (

    df_15_scenario_review[

        [

            "TARGET_2031_BEAR",

            "TARGET_2031_BASE",

            "TARGET_2031_BULL"

        ]

    ].notna().all(axis=1)

)


df_15_scenario_review[
    "SCENARIO_ORDER_VALID"
] = (

    (

        df_15_scenario_review[
            "TARGET_2031_BEAR"
        ]

        <=

        df_15_scenario_review[
            "TARGET_2031_BASE"
        ]

    )

    &

    (

        df_15_scenario_review[
            "TARGET_2031_BASE"
        ]

        <=

        df_15_scenario_review[
            "TARGET_2031_BULL"
        ]

    )

    &

    df_15_scenario_review[
        "COMPLETE_SCENARIOS"
    ]

)


df_15_scenario_review[
    "SCENARIO_STATUS"
] = np.select(

    [

        ~df_15_scenario_review[
            "COMPLETE_SCENARIOS"
        ],

        df_15_scenario_review[
            "SCENARIO_ORDER_VALID"
        ]

    ],

    [

        "INCOMPLETE",

        "ORDER_VALID"

    ],

    default="REVIEW_REQUIRED"

)


coverage_records_15 = [

    {

        "METRIC": "Investment universe",

        "AVAILABLE": len(
            df_15_universe
        )

    },

    {

        "METRIC": "Market price",

        "AVAILABLE":

            df_15_universe[
                "CURRENT_PRICE"
            ].notna().sum()

    },

    {

        "METRIC": "Individual beta",

        "AVAILABLE":

            df_15_universe[
                "BETA"
            ].notna().sum()

    },

    {

        "METRIC": "Share scale candidate",

        "AVAILABLE":

            df_15_universe[
                "SHARE_SCALE_MULTIPLIER"
            ].notna().sum()

    },

    {

        "METRIC": "Scenario market cap",

        "AVAILABLE":

            df_15_universe[
                "MARKET_CAP_SCENARIO"
            ].notna().sum()

    },

    {

        "METRIC": "Official share unit verified",

        "AVAILABLE":

            df_15_universe[
                "OFFICIAL_SHARE_UNIT_VERIFIED"
            ].sum()

    },

    {

        "METRIC": "2031 base price scenario",

        "AVAILABLE":

            df_15_investment_outlook[
                "TARGET_2031_BASE"
            ].notna().sum()

    },

    {

        "METRIC": "Validated investment target",

        "AVAILABLE": 0

    }

]


df_15_coverage = pd.DataFrame(
    coverage_records_15
)


df_15_coverage[
    "TOTAL"
] = len(
    df_15_universe
)


df_15_coverage[
    "COVERAGE_PCT"
] = (

    df_15_coverage["AVAILABLE"]

    /

    df_15_coverage["TOTAL"]

    * 100

)


# =============================================================================
# 18. EXECUTIVE VISUAL ANALYTICS
# =============================================================================

plt.rcParams.update({

    "figure.figsize": (14, 8),

    "axes.titlesize": 15,

    "axes.labelsize": 11,

    "xtick.labelsize": 9,

    "ytick.labelsize": 9

})


plot_data_15 = (

    df_15_investment_outlook.dropna(

        subset=[
            "TARGET_2031_BASE"
        ]

    ).copy()

)


# -----------------------------------------------------------------------------
# PLOT 325 - INVESTMENT OUTLOOK RANKING
# -----------------------------------------------------------------------------

if not plot_data_15.empty:

    chart_15 = plot_data_15.sort_values(

        "UPSIDE_2031_BASE_PCT"

    )

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(

        chart_15["TICKER"],

        chart_15[
            "UPSIDE_2031_BASE_PCT"
        ],

        color=np.where(

            chart_15[
                "UPSIDE_2031_BASE_PCT"
            ].ge(0),

            "#16876B",

            "#B83D46"

        )

    )

    ax.axvline(

        0,

        color="black",

        linewidth=0.8

    )

    ax.set_title(

        "B3 Stocks - Fundamental Upside Scenarios 2031\n"

        "Preliminary Valuation - Not Validated Price Targets"

    )

    ax.set_xlabel(

        "Potential Price Appreciation (%)"

    )

    ax.grid(

        axis="x",

        alpha=0.25

    )

    finish_plot_15(

        fig,

        "325_b3_fundamental_upside_ranking_2031.png"

    )


# -----------------------------------------------------------------------------
# PLOT 326 - ANNUAL PRICE TARGET PATHS
# -----------------------------------------------------------------------------

if not plot_data_15.empty:

    fig, ax = plt.subplots(
        figsize=(16, 10)
    )

    years_15 = list(

        range(2026, 2032)

    )

    for _, row_15 in (

        plot_data_15.iterrows()

    ):

        values_15 = [

            row_15[
                f"TARGET_{year}_BASE"
            ]

            for year in years_15

        ]

        ax.plot(

            years_15,

            values_15,

            marker="o",

            linewidth=1.6,

            label=row_15["TICKER"]

        )

    ax.set_title(

        "Annual Fundamental Price Scenarios 2026-2031"

    )

    ax.set_xlabel("Year")

    ax.set_ylabel("BRL per Share")

    ax.legend(

        bbox_to_anchor=(1.02, 1),

        loc="upper left"

    )

    ax.grid(alpha=0.25)

    finish_plot_15(

        fig,

        "326_annual_fundamental_price_paths.png"

    )


# -----------------------------------------------------------------------------
# PLOT 327 - BEAR BASE BULL
# -----------------------------------------------------------------------------

scenario_plot_15 = (

    df_15_scenario_review.dropna(

        subset=[

            "TARGET_2031_BEAR",

            "TARGET_2031_BASE",

            "TARGET_2031_BULL"

        ]

    )

)


if not scenario_plot_15.empty:

    scenario_plot_15 = (

        scenario_plot_15.sort_values(

            "TARGET_2031_BASE"

        )

    )

    positions_15 = np.arange(

        len(scenario_plot_15)

    )

    fig, ax = plt.subplots(
        figsize=(16, 9)
    )

    width_15 = 0.25

    ax.bar(

        positions_15 - width_15,

        scenario_plot_15[
            "TARGET_2031_BEAR"
        ],

        width=width_15,

        label="Bear",

        color="#B83D46"

    )

    ax.bar(

        positions_15,

        scenario_plot_15[
            "TARGET_2031_BASE"
        ],

        width=width_15,

        label="Base",

        color="#3268A8"

    )

    ax.bar(

        positions_15 + width_15,

        scenario_plot_15[
            "TARGET_2031_BULL"
        ],

        width=width_15,

        label="Bull",

        color="#16876B"

    )

    ax.set_xticks(
        positions_15
    )

    ax.set_xticklabels(

        scenario_plot_15[
            "TICKER"
        ],

        rotation=45,

        ha="right"

    )

    ax.set_ylabel(
        "BRL per Share"
    )

    ax.set_title(

        "2031 Bear, Base and Bull Valuation Scenarios"

    )

    ax.legend()

    ax.grid(

        axis="y",

        alpha=0.25

    )

    finish_plot_15(

        fig,

        "327_bear_base_bull_price_scenarios.png"

    )


# -----------------------------------------------------------------------------
# PLOT 328 - EXPECTED ANNUALIZED PRICE RETURN
# -----------------------------------------------------------------------------

if not plot_data_15.empty:

    chart_15 = plot_data_15.sort_values(

        "EXPECTED_PRICE_CAGR_PCT"

    )

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(

        chart_15["TICKER"],

        chart_15[
            "EXPECTED_PRICE_CAGR_PCT"
        ],

        color="#3268A8"

    )

    ax.axvline(

        RISK_FREE_RATE_15 * 100,

        color="#B83D46",

        linestyle="--",

        label="Current Selic Proxy"

    )

    ax.set_title(

        "Fundamental Price CAGR Scenarios - 2031"

    )

    ax.set_xlabel(

        "Annualized Price Appreciation (%)"

    )

    ax.legend()

    ax.grid(

        axis="x",

        alpha=0.25

    )

    finish_plot_15(

        fig,

        "328_expected_annualized_price_return.png"

    )


# -----------------------------------------------------------------------------
# PLOT 329 - CURRENT PRICE VS INTRINSIC VALUE
# -----------------------------------------------------------------------------

intrinsic_plot_15 = (

    df_15_investment_outlook.dropna(

        subset=[

            "CURRENT_PRICE",

            "TARGET_2026_BASE"

        ]

    )

)


if not intrinsic_plot_15.empty:

    fig, ax = plt.subplots(
        figsize=(16, 9)
    )

    positions_15 = np.arange(

        len(intrinsic_plot_15)

    )

    ax.bar(

        positions_15 - 0.2,

        intrinsic_plot_15[
            "CURRENT_PRICE"
        ],

        width=0.4,

        label="Observed Market Price",

        color="#8796A8"

    )

    ax.bar(

        positions_15 + 0.2,

        intrinsic_plot_15[
            "TARGET_2026_BASE"
        ],

        width=0.4,

        label="Intrinsic Value Scenario",

        color="#3268A8"

    )

    ax.set_xticks(
        positions_15
    )

    ax.set_xticklabels(

        intrinsic_plot_15[
            "TICKER"
        ],

        rotation=45,

        ha="right"

    )

    ax.set_title(

        "Observed Price vs. Preliminary Intrinsic Value"

    )

    ax.set_ylabel(
        "BRL per Share"
    )

    ax.legend()

    ax.grid(

        axis="y",

        alpha=0.25

    )

    finish_plot_15(

        fig,

        "329_market_price_vs_intrinsic_value.png"

    )


# -----------------------------------------------------------------------------
# PLOT 330 - RISK VS FUNDAMENTAL RETURN
# -----------------------------------------------------------------------------

risk_return_plot_15 = (

    plot_data_15.dropna(

        subset=[

            "ANNUAL_VOLATILITY_PCT",

            "EXPECTED_PRICE_CAGR_PCT"

        ]

    )

)


if not risk_return_plot_15.empty:

    fig, ax = plt.subplots(
        figsize=(15, 9)
    )

    ax.scatter(

        risk_return_plot_15[
            "ANNUAL_VOLATILITY_PCT"
        ],

        risk_return_plot_15[
            "EXPECTED_PRICE_CAGR_PCT"
        ],

        s=100,

        alpha=0.8,

        color="#3268A8"

    )

    for _, row_15 in (

        risk_return_plot_15.iterrows()

    ):

        ax.annotate(

            row_15["TICKER"],

            (

                row_15[
                    "ANNUAL_VOLATILITY_PCT"
                ],

                row_15[
                    "EXPECTED_PRICE_CAGR_PCT"
                ]

            ),

            xytext=(5, 5),

            textcoords="offset points"

        )

    ax.set_xlabel(

        "Historical Annualized Volatility (%)"

    )

    ax.set_ylabel(

        "Fundamental Price CAGR Scenario (%)"

    )

    ax.set_title(

        "B3 - Historical Risk vs. Fundamental Return"

    )

    ax.grid(alpha=0.25)

    finish_plot_15(

        fig,

        "330_fundamental_risk_return_map.png"

    )


# -----------------------------------------------------------------------------
# PLOT 331 - SECTOR INVESTMENT OUTLOOK
# -----------------------------------------------------------------------------

df_15_sector_outlook = (

    plot_data_15.groupby(

        "SECTOR",

        dropna=False

    ).agg(

        AVAILABLE_COMPANIES=(

            "TICKER",

            "count"

        ),

        MEDIAN_UPSIDE_2031_PCT=(

            "UPSIDE_2031_BASE_PCT",

            "median"

        ),

        MEDIAN_PRICE_CAGR_PCT=(

            "EXPECTED_PRICE_CAGR_PCT",

            "median"

        ),

        MEDIAN_VOLATILITY_PCT=(

            "ANNUAL_VOLATILITY_PCT",

            "median"

        )

    ).reset_index()

)


if not df_15_sector_outlook.empty:

    chart_15 = df_15_sector_outlook.sort_values(

        "MEDIAN_UPSIDE_2031_PCT"

    )

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(

        chart_15["SECTOR"],

        chart_15[
            "MEDIAN_UPSIDE_2031_PCT"
        ],

        color="#16876B"

    )

    ax.set_title(

        "Sector Fundamental Outlook 2031\n"

        "Available Pilot Companies Only"

    )

    ax.set_xlabel(

        "Median Scenario Upside (%)"

    )

    ax.grid(

        axis="x",

        alpha=0.25

    )

    finish_plot_15(

        fig,

        "331_sector_investment_outlook.png"

    )


# -----------------------------------------------------------------------------
# PLOT 332 - ROIC VS WACC
# -----------------------------------------------------------------------------

value_creation_plot_15 = (

    df_15_investment_outlook.dropna(

        subset=[

            "ROIC_PCT",

            "WACC_PCT"

        ]

    )

)


if not value_creation_plot_15.empty:

    chart_15 = (

        value_creation_plot_15.sort_values(

            "ROIC_WACC_SPREAD_PP"

        )

    )

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(

        chart_15["TICKER"],

        chart_15[
            "ROIC_WACC_SPREAD_PP"
        ],

        color=np.where(

            chart_15[
                "ROIC_WACC_SPREAD_PP"
            ].ge(0),

            "#16876B",

            "#B83D46"

        )

    )

    ax.axvline(

        0,

        color="black",

        linewidth=0.8

    )

    ax.set_title(

        "ROIC vs. Scenario WACC - Value Creation"

    )

    ax.set_xlabel(

        "ROIC - WACC (Percentage Points)"

    )

    ax.grid(

        axis="x",

        alpha=0.25

    )

    finish_plot_15(

        fig,

        "332_roic_wacc_value_creation.png"

    )


# -----------------------------------------------------------------------------
# PLOT 333 - DATA COVERAGE AND GOVERNANCE
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(14, 8)
)

coverage_plot_15 = df_15_coverage.sort_values(

    "COVERAGE_PCT"

)

ax.barh(

    coverage_plot_15["METRIC"],

    coverage_plot_15[
        "COVERAGE_PCT"
    ],

    color="#3268A8"

)

ax.set_xlim(
    0,
    110
)

for position_15, value_15 in enumerate(

    coverage_plot_15[
        "COVERAGE_PCT"
    ]

):

    ax.text(

        value_15 + 1,

        position_15,

        f"{value_15:.1f}%",

        va="center"

    )

ax.set_title(

    "Fundamental Investment Outlook - Data Coverage"

)

ax.set_xlabel(

    "Coverage of 20 Pilot Companies (%)"

)

ax.grid(

    axis="x",

    alpha=0.25

)

finish_plot_15(

    fig,

    "333_valuation_data_coverage.png"

)


# =============================================================================
# 19. GOVERNANCE AND READINESS
# =============================================================================

df_15_readiness = pd.DataFrame([

    {

        "COMPONENT": "Original scripts preserved",

        "STATUS": "YES"

    },

    {

        "COMPONENT": "Ordinary share preference",

        "STATUS": "IMPLEMENTED"

    },

    {

        "COMPONENT": "Individual ordinary share risk",

        "STATUS": "CALCULATED_WHERE_AVAILABLE"

    },

    {

        "COMPONENT": "Official share scale documentation",

        "STATUS": "PENDING_INDEPENDENT_VERIFICATION"

    },

    {

        "COMPONENT": "Share scale vendor reconciliation",

        "STATUS": "PRELIMINARY"

    },

    {

        "COMPONENT": "Economic rights across share classes",

        "STATUS": "NOT_VERIFIED"

    },

    {

        "COMPONENT": "Corporate fundamentals",

        "STATUS": "2025_HISTORICAL"

    },

    {

        "COMPONENT": "2026 fundamental statement refresh",

        "STATUS": "NOT_IMPLEMENTED"

    },

    {

        "COMPONENT": "Individual cost of debt",

        "STATUS": "SCENARIO_PROXY"

    },

    {

        "COMPONENT": "Corporate net debt forecast",

        "STATUS": "CONSTANT_HISTORICAL_SCENARIO"

    },

    {

        "COMPONENT": "Corporate dividend forecast",

        "STATUS": "NOT_IMPLEMENTED"

    },

    {

        "COMPONENT": "Bank dividend forecast",

        "STATUS": "PAYOUT_SCENARIO"

    },

    {

        "COMPONENT": "Machine learning contribution",

        "STATUS": "EXCLUDED"

    },

    {

        "COMPONENT": "Valuation arithmetic validation",

        "STATUS": "IMPLEMENTED"

    },

    {

        "COMPONENT": "Independent external valuation audit",

        "STATUS": "PENDING"

    },

    {

        "COMPONENT": "Production investment recommendation",

        "STATUS": "NOT_APPROVED"

    }

])


df_15_errors = pd.DataFrame(

    errors_15,

    columns=[

        "STAGE",

        "TICKER",

        "ERROR"

    ]

)


df_15_warnings = pd.DataFrame(

    warnings_15,

    columns=[

        "STAGE",

        "TICKER",

        "WARNING"

    ]

)


# =============================================================================
# 20. REPORT GENERATION
# =============================================================================

reports_15 = {

    "15_investment_universe.csv":
        df_15_universe,

    "15_market_data_summary.csv":
        df_15_market,

    "15_share_capital_reconciliation.csv":
        df_15_share_reconciliation,

    "15_individual_market_risk.csv":
        df_15_individual_risk,

    "15_corporate_fundamentals.csv":
        df_15_fundamentals,

    "15_scenario_parameters.csv":
        df_15_scenario_parameters,

    "15_individual_wacc_capm.csv":
        df_15_wacc,

    "15_financial_forecasts_2026_2032.csv":
        df_15_forecast,

    "15_fundamental_valuation.csv":
        df_15_valuation,

    "15_annual_price_targets_2026_2031.csv":
        df_15_price_targets,

    "15_relative_valuation.csv":
        df_15_relative_valuation,

    "15_b3_investment_outlook_2031.csv":
        df_15_investment_outlook,

    "15_sector_investment_outlook.csv":
        df_15_sector_outlook,

    "15_scenario_order_review.csv":
        df_15_scenario_review,

    "15_valuation_exclusions.csv":
        df_15_valuation_exclusions,

    "15_data_coverage.csv":
        df_15_coverage,

    "15_valuation_validation.csv":
        df_15_validation,

    "15_governance_readiness.csv":
        df_15_readiness,

    "15_execution_errors.csv":
        df_15_errors,

    "15_execution_warnings.csv":
        df_15_warnings

}


for filename_15, dataframe_15 in (

    reports_15.items()

):

    save_report_15(

        dataframe_15,

        filename_15

    )


# =============================================================================
# 21. EXPORT RESULTS TO SPYDER NAMESPACE
# =============================================================================

try:

    from IPython import get_ipython

    shell_15 = get_ipython()

    if shell_15 is not None:

        export_objects_15 = {

            name: value

            for name, value in list(
                globals().items()
            )

            if name.startswith("df_15_")

        }

        shell_15.user_ns.update(

            export_objects_15

        )

        shell_15.user_ns[

            "market_history_15"

        ] = market_history_15

except Exception as exc_15:

    print(

        "Namespace export review:",

        exc_15

    )


# =============================================================================
# 22. FINAL EXECUTIVE RESULTS
# =============================================================================

print("\n" + "=" * 100)
print("B3 INVESTMENT OUTLOOK 2031 - BASE SCENARIO")
print("=" * 100)


display_columns_15 = [

    "OUTLOOK_RANK",

    "TICKER",

    "COMPANY",

    "CURRENT_PRICE",

    "TARGET_2026_BASE",

    "TARGET_2027_BASE",

    "TARGET_2028_BASE",

    "TARGET_2029_BASE",

    "TARGET_2030_BASE",

    "TARGET_2031_BASE",

    "UPSIDE_2031_BASE_PCT",

    "EXPECTED_PRICE_CAGR_PCT",

    "VALUATION_CONFIDENCE"

]


print(

    df_15_investment_outlook[

        display_columns_15

    ].round(2).to_string(

        index=False

    )

)


print("\n" + "=" * 100)
print("DATA COVERAGE")
print("=" * 100)

print(

    df_15_coverage.round(2)

    .to_string(index=False)

)


print("\n" + "=" * 100)
print("VALIDATION RESULTS")
print("=" * 100)

print(

    df_15_validation.to_string(

        index=False

    )

)


print("\n" + "=" * 100)
print("VALUATION EXCLUSIONS")
print("=" * 100)

print(

    df_15_valuation_exclusions

    .to_string(index=False)

)


print("\n" + "=" * 100)
print("FINAL EXECUTION STATUS - SCRIPT 15")
print("=" * 100)


validation_failures_15 = (

    df_15_validation[
        "STATUS"
    ].eq("FAILED").sum()

)


print(

    "Investment companies:",

    len(df_15_universe)

)

print(

    "Ordinary share substitutions:",

    df_15_universe[
        "TICKER_CHANGED"
    ].sum()

)

print(

    "Market histories available:",

    len([

        ticker

        for ticker, history

        in market_history_15.items()

        if not history.empty

    ])

)

print(

    "Individual risk models:",

    len(df_15_individual_risk)

)

print(

    "Share scale candidates:",

    df_15_share_reconciliation[
        "SHARE_SCALE_MULTIPLIER"
    ].notna().sum()

)

print(

    "Official share units verified:",

    df_15_share_reconciliation[
        "OFFICIAL_SHARE_UNIT_VERIFIED"
    ].sum()

)

print(

    "Scenario market capitalizations:",

    df_15_share_reconciliation[
        "MARKET_CAP_SCENARIO"
    ].notna().sum()

)

print(

    "Fundamental company records:",

    len(df_15_fundamentals)

)

print(

    "Valuation records:",

    len(df_15_valuation)

)

print(

    "Annual financial forecast records:",

    len(df_15_forecast)

)

print(

    "2031 base scenario targets:",

    df_15_investment_outlook[
        "TARGET_2031_BASE"
    ].notna().sum()

)

print(

    "Validated investment price targets:",

    0

)

print(

    "Valuation exclusions:",

    len(df_15_valuation_exclusions)

)

print(

    "Validation checks:",

    len(df_15_validation)

)

print(

    "Validation failures:",

    validation_failures_15

)

print(

    "Execution errors:",

    len(df_15_errors)

)

print(

    "Execution warnings:",

    len(df_15_warnings)

)

print(

    "Generated plots:",

    len(generated_plots_15)

)

print(

    "Reports saved:",

    len(saved_reports_15)

)

print(

    "Save outputs:",

    SAVE_OUTPUTS_15

)

print(

    "Dependency installation: NO"

)

print(

    "Previous scripts modified: NO"

)

print(

    "Machine learning contribution: NO"

)

print(

    "2026 financial statement refresh: NO"

)

print(

    "Official share scale verification completed: NO"

)

print(

    "Production investment recommendation: NO"

)

print(

    "Execution time:",

    round(

        time.time() - START_TIME_15,

        2

    ),

    "seconds"

)


print("=" * 100)

if validation_failures_15 == 0:

    print(

        "STATUS: PRELIMINARY FUNDAMENTAL OUTLOOK COMPLETED"

    )

else:

    print(

        "STATUS: VALUATION REVIEW REQUIRED"

    )

print("=" * 100)
