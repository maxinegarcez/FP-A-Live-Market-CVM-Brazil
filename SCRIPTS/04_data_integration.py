# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 09:59:03 2026

@author: maxin
"""

# =============================================================================
# FP&A LIVE MARKET - CVM BRAZIL
# SCRIPT 04 - DATA INTEGRATION ENGINE
# =============================================================================
# Corporate Fundamentals
# Market Intelligence
# Macroeconomic Intelligence
# Financial Data Quality
# Point-in-Time Integration Preparation
# =============================================================================

import sys
import time
import runpy
import unicodedata

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 01. PROJECT CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

CONFIG_DIR = PROJECT_ROOT / "CONFIG"
SCRIPTS_DIR = PROJECT_ROOT / "SCRIPTS"
INPUT_DIR = PROJECT_ROOT / "INPUT"
OUTPUT_DIR = PROJECT_ROOT / "OUTPUT"
PLOTS_DIR = OUTPUT_DIR / "PLOTS"
REPORTS_DIR = OUTPUT_DIR / "REPORTS"
MODELS_DIR = OUTPUT_DIR / "MODELS"

DEPENDENCIES_DIR = CONFIG_DIR / "DEPENDENCIES"

if DEPENDENCIES_DIR.exists():

    if str(DEPENDENCIES_DIR) not in sys.path:

        sys.path.append(str(DEPENDENCIES_DIR))

# =============================================================================
# 02. EXECUTION PARAMETERS
# =============================================================================

EXECUTION_START = time.perf_counter()

COLLECTION_TIMESTAMP = datetime.now()

START_DATE = pd.Timestamp("2021-01-01")

TODAY = pd.Timestamp.today().normalize()

END_DATE = TODAY - pd.offsets.BDay(1)

BENCHMARK = "^BVSP"

TRADING_DAYS = 252

DPI = 300

SAVE_OUTPUTS = True

# Reuse datasets from the current Spyder session when available.
# Otherwise, execute the corresponding extraction scripts.

REUSE_MEMORY = True

ALLOW_SOURCE_EXECUTION = False

plt.style.use("seaborn-v0_8-whitegrid")

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 04 - DATA INTEGRATION ENGINE")
print("=" * 90)

print("Execution date :", COLLECTION_TIMESTAMP)
print("Start date     :", START_DATE.date())
print("Reference date :", END_DATE.date())
print("Save outputs   :", SAVE_OUTPUTS)
print("Reuse memory   :", REUSE_MEMORY)

# =============================================================================
# 03. VALIDATE PROJECT STRUCTURE
# =============================================================================

required_directories = [

    PROJECT_ROOT,
    CONFIG_DIR,
    SCRIPTS_DIR,
    INPUT_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    MODELS_DIR

]

for directory in required_directories:

    if not directory.is_dir():

        raise FileNotFoundError(
            f"Required directory missing: {directory}"
        )

print("\nProject structure validated.")

# =============================================================================
# 04. SOURCE SCRIPT CONFIGURATION
# =============================================================================

SOURCE_SCRIPTS = {

    "CVM": {
        "filename": "01_cvm_data_extraction.py",
        "required_objects": [
            "df_cvm_registry",
            "cvm_financial_data"
        ]
    },

    "MARKET": {
        "filename": "02_market_data_extraction.py",
        "required_objects": [
            "df_asset_universe",
            "df_market_data",
            "df_adjusted_prices",
            "df_daily_returns"
        ]
    },

    "MACRO": {
        "filename": "03_macroeconomic_data_extraction.py",
        "required_objects": [
            "macro_data",
            "macro_metadata",
            "df_macro_long",
            "df_macro_daily",
            "df_macro_monthly",
            "df_macro_quarterly",
            "df_macro_rolling_quarter"
        ]
    }

}

integration_errors = []

source_execution_log = []

generated_plots = []

# =============================================================================
# 05. LOAD SOURCE DATA
# =============================================================================

def load_source(source_name, configuration):

    from IPython import get_ipython

    console_namespace = get_ipython().user_ns

    required_objects = configuration["required_objects"]

    available = all(
        name in console_namespace
        and console_namespace[name] is not None
        for name in required_objects
    )

    if REUSE_MEMORY and available:

        print(
            f"[MEMORY] Reusing {source_name} datasets."
        )

        source_execution_log.append({

            "SOURCE": source_name,
            "LOAD_METHOD": "MEMORY",
            "STATUS": "LOADED"

        })

        return {

            name: console_namespace[name]
    for name in required_objects
    

        }

    if not ALLOW_SOURCE_EXECUTION:

        raise RuntimeError(
            f"{source_name} datasets not available in memory"
        )

    script_path = (
        SCRIPTS_DIR / configuration["filename"]
    )

    if not script_path.is_file():

        raise FileNotFoundError(script_path)

    print(
        f"[EXECUTION] Running {script_path.name}"
    )

    # Execute source script in a separate namespace.
    # This avoids overwriting Script 04 variables.

    namespace = runpy.run_path(
    str(script_path),
    run_name="__main__"
)

    missing_objects = [

        name

        for name in required_objects

        if name not in namespace

    ]

    if missing_objects:

        raise RuntimeError(
            f"Missing source objects: {missing_objects}"
        )

    source_execution_log.append({

        "SOURCE": source_name,
        "LOAD_METHOD": "SCRIPT_EXECUTION",
        "STATUS": "LOADED"

    })

    return {

        name: namespace[name]

        for name in required_objects

    }


print("\n" + "=" * 90)
print("SOURCE DATA LOADING")
print("=" * 90)

source_data = {}

for source_name, configuration in SOURCE_SCRIPTS.items():

    try:

        source_data[source_name] = load_source(
            source_name,
            configuration
        )

    except Exception as error:

        integration_errors.append({

            "STAGE": "SOURCE_LOADING",
            "SOURCE": source_name,
            "ERROR": str(error)

        })

        print(
            f"[ERROR] {source_name}: {error}"
        )

missing_sources = [

    source

    for source in SOURCE_SCRIPTS

    if source not in source_data

]

if missing_sources:

    raise RuntimeError(
        f"Required sources unavailable: {missing_sources}"
    )

# =============================================================================
# 06. SOURCE DATA ASSIGNMENT
# =============================================================================

df_cvm_registry = (
    source_data["CVM"]["df_cvm_registry"].copy()
)

cvm_financial_data = (
    source_data["CVM"]["cvm_financial_data"]
)

df_asset_universe = (
    source_data["MARKET"]["df_asset_universe"].copy()
)

df_market_data = (
    source_data["MARKET"]["df_market_data"].copy()
)

df_adjusted_prices = (
    source_data["MARKET"]["df_adjusted_prices"].copy()
)

df_daily_returns = (
    source_data["MARKET"]["df_daily_returns"].copy()
)

macro_data = (
    source_data["MACRO"]["macro_data"]
)

macro_metadata = (
    source_data["MACRO"]["macro_metadata"]
)

df_macro_long = (
    source_data["MACRO"]["df_macro_long"].copy()
)

df_macro_daily = (
    source_data["MACRO"]["df_macro_daily"].copy()
)

df_macro_monthly = (
    source_data["MACRO"]["df_macro_monthly"].copy()
)

df_macro_quarterly = (
    source_data["MACRO"]["df_macro_quarterly"].copy()
)

df_macro_rolling_quarter = (
    source_data["MACRO"]["df_macro_rolling_quarter"].copy()
)

print("\nSource datasets loaded.")

print("CVM registry       :", df_cvm_registry.shape)
print("Asset universe     :", df_asset_universe.shape)
print("Market data        :", df_market_data.shape)
print("Adjusted prices    :", df_adjusted_prices.shape)
print("Daily returns      :", df_daily_returns.shape)
print("Daily macro        :", df_macro_daily.shape)
print("Monthly macro      :", df_macro_monthly.shape)
print("Quarterly macro    :", df_macro_quarterly.shape)

# =============================================================================
# 07. STANDARDIZATION UTILITIES
# =============================================================================

def normalize_text(value):

    if pd.isna(value):

        return ""

    text = unicodedata.normalize(
        "NFKD",
        str(value)
    )

    text = "".join(

        character

        for character in text

        if not unicodedata.combining(character)

    )

    return " ".join(
        text.upper().strip().split()
    )


def normalize_cnpj(value):

    if pd.isna(value):

        return pd.NA

    digits = "".join(

        character

        for character in str(value)

        if character.isdigit()

    )

    if len(digits) != 14:

        return pd.NA

    return digits


def standardize_datetime_index(dataframe):

    dataframe = dataframe.copy()

    dataframe.index = pd.to_datetime(
        dataframe.index,
        errors="raise"
    )

    if dataframe.index.tz is not None:

        dataframe.index = (
            dataframe.index.tz_localize(None)
        )

    dataframe.index = dataframe.index.normalize()

    dataframe = dataframe.sort_index()

    if dataframe.index.duplicated().any():

        raise ValueError(
            "Duplicate dates in source dataset"
        )

    dataframe = dataframe.loc[

        (dataframe.index >= START_DATE)

        & (dataframe.index <= END_DATE)

    ]

    dataframe.index.name = "DATE"

    return dataframe


def find_column(dataframe, candidates):

    normalized_columns = {

        normalize_text(column): column

        for column in dataframe.columns

    }

    for candidate in candidates:

        key = normalize_text(candidate)

        if key in normalized_columns:

            return normalized_columns[key]

    return None

# =============================================================================
# 08. CVM CORPORATE REGISTRY
# =============================================================================

print("\n" + "=" * 90)
print("CVM CORPORATE REGISTRY STANDARDIZATION")
print("=" * 90)

df_corporate_registry = df_cvm_registry.copy()

registry_cnpj_column = find_column(

    df_corporate_registry,

    ["CNPJ_CIA", "CNPJ"]

)

registry_code_column = find_column(

    df_corporate_registry,

    ["CD_CVM", "COD_CVM", "CVM_CODE"]

)

registry_name_column = find_column(

    df_corporate_registry,

    ["DENOM_SOCIAL", "DENOM_CIA", "COMPANY_NAME"]

)

if registry_cnpj_column:

    df_corporate_registry["CNPJ_NORMALIZED"] = (

        df_corporate_registry[registry_cnpj_column]

        .map(normalize_cnpj)

    )

if registry_name_column:

    df_corporate_registry["COMPANY_NAME_NORMALIZED"] = (

        df_corporate_registry[registry_name_column]

        .map(normalize_text)

    )

if registry_code_column:

    df_corporate_registry["CVM_CODE"] = pd.to_numeric(

        df_corporate_registry[registry_code_column],

        errors="coerce"

    ).astype("Int64")

print(
    "Corporate registry records:",
    len(df_corporate_registry)
)

print(
    "Registry columns:",
    df_corporate_registry.columns.tolist()
)

# =============================================================================
# 09. ASSET UNIVERSE STANDARDIZATION
# =============================================================================

print("\n" + "=" * 90)
print("MARKET ASSET UNIVERSE")
print("=" * 90)

df_asset_master = df_asset_universe.copy()

ticker_column = find_column(

    df_asset_master,

    ["TICKER", "SYMBOL", "ASSET"]

)

company_column = find_column(

    df_asset_master,

    ["COMPANY", "COMPANY_NAME", "NAME"]

)

sector_column = find_column(

    df_asset_master,

    ["SECTOR", "INDUSTRY"]

)

if ticker_column is None:

    raise ValueError(
        "Ticker column not identified in asset universe"
    )

df_asset_master["TICKER"] = (

    df_asset_master[ticker_column]

    .astype(str)

    .str.strip()

    .str.upper()

)

if company_column:

    df_asset_master["COMPANY_NAME"] = (

        df_asset_master[company_column]

    )

else:

    df_asset_master["COMPANY_NAME"] = pd.NA

if sector_column:

    df_asset_master["SECTOR"] = (

        df_asset_master[sector_column]

    )

else:

    df_asset_master["SECTOR"] = "UNCLASSIFIED"

df_asset_master["IS_BENCHMARK"] = (

    df_asset_master["TICKER"].eq(BENCHMARK)

)

if df_asset_master["TICKER"].duplicated().any():

    raise ValueError(
        "Duplicate tickers in asset universe"
    )

print(
    df_asset_master[
        [
            "TICKER",
            "COMPANY_NAME",
            "SECTOR",
            "IS_BENCHMARK"
        ]
    ].to_string(index=False)
)

# =============================================================================
# 10. CORPORATE ENTITY MAPPING PREPARATION
# =============================================================================
# Ticker-to-company relationships must be verified.
# Similar names are not sufficient for an automatic join.
# =============================================================================

df_entity_mapping = df_asset_master.loc[

    ~df_asset_master["IS_BENCHMARK"],

    [
        "TICKER",
        "COMPANY_NAME",
        "SECTOR"
    ]

].copy()

df_entity_mapping["CNPJ_NORMALIZED"] = pd.NA

df_entity_mapping["CVM_CODE"] = pd.NA

df_entity_mapping["MAPPING_STATUS"] = (

    "PENDING_VERIFIED_IDENTIFIER"

)

mapping_path = (
    INPUT_DIR / "04_asset_cvm_mapping.csv"
)

if mapping_path.is_file():

    print("\nVerified mapping file detected.")

    df_verified_mapping = pd.read_csv(

        mapping_path,

        dtype=str

    )

    required_mapping_columns = {

        "TICKER",
        "CNPJ_NORMALIZED",
        "CVM_CODE",
        "MAPPING_STATUS"

    }

    if not required_mapping_columns.issubset(

        df_verified_mapping.columns

    ):

        raise ValueError(
            "Invalid asset mapping file structure"
        )

    df_verified_mapping["TICKER"] = (

        df_verified_mapping["TICKER"]

        .str.strip()

        .str.upper()

    )

    df_verified_mapping["CNPJ_NORMALIZED"] = (

        df_verified_mapping["CNPJ_NORMALIZED"]

        .map(normalize_cnpj)

    )

    df_verified_mapping["CVM_CODE"] = pd.to_numeric(

        df_verified_mapping["CVM_CODE"],

        errors="coerce"

    ).astype("Int64")

    df_verified_mapping = df_verified_mapping.loc[

        df_verified_mapping["MAPPING_STATUS"].eq("VERIFIED")

    ].copy()

    if df_verified_mapping["TICKER"].duplicated().any():

        raise ValueError(
            "Duplicate verified ticker mappings"
        )

    if not {

        "CNPJ_NORMALIZED",
        "CVM_CODE"

    }.issubset(df_corporate_registry.columns):

        raise ValueError(
            "Registry identifiers unavailable for validation"
        )

    registry_pairs = (

        df_corporate_registry[
            ["CNPJ_NORMALIZED", "CVM_CODE"]
        ]

        .dropna()

        .drop_duplicates()

    )

    df_verified_mapping = df_verified_mapping.merge(

        registry_pairs,

        on=["CNPJ_NORMALIZED", "CVM_CODE"],

        how="inner",

        validate="many_to_one"

    )

    df_entity_mapping = df_entity_mapping.drop(

        columns=[
            "CNPJ_NORMALIZED",
            "CVM_CODE",
            "MAPPING_STATUS"
        ]

    ).merge(

        df_verified_mapping[
            [
                "TICKER",
                "CNPJ_NORMALIZED",
                "CVM_CODE",
                "MAPPING_STATUS"
            ]
        ],

        on="TICKER",

        how="left",

        validate="one_to_one"

    )

    df_entity_mapping["MAPPING_STATUS"] = (

        df_entity_mapping["MAPPING_STATUS"]

        .fillna("PENDING_VERIFIED_IDENTIFIER")

    )

else:

    print(
        "\nVerified ticker-to-CVM mapping not available."
    )

    print(
        "Corporate and market datasets remain separate."
    )

print(
    df_entity_mapping.to_string(index=False)
)

# =============================================================================
# 11. MARKET PRICE STANDARDIZATION
# =============================================================================

print("\n" + "=" * 90)
print("MARKET DATA STANDARDIZATION")
print("=" * 90)

df_prices = standardize_datetime_index(

    df_adjusted_prices

)

df_prices.columns = (

    df_prices.columns.astype(str)

    .str.strip()

    .str.upper()

)

if df_prices.columns.duplicated().any():

    raise ValueError(
        "Duplicate ticker columns"
    )

df_prices = df_prices.apply(

    pd.to_numeric,

    errors="coerce"

)

invalid_prices = (

    (df_prices <= 0)

    & df_prices.notna()

)

if invalid_prices.any().any():

    raise ValueError(
        "Non-positive adjusted prices detected"
    )

if BENCHMARK not in df_prices.columns:

    raise ValueError(
        "Ibovespa benchmark unavailable"
    )

# Use observed Ibovespa trading dates.
# No fabricated weekend or holiday market observations.

market_calendar = (

    df_prices[BENCHMARK]

    .dropna()

    .index

)

if market_calendar.empty:

    raise ValueError(
        "Empty benchmark trading calendar"
    )

df_prices = df_prices.reindex(

    market_calendar

)

df_returns = df_prices.pct_change(

    fill_method=None

)

df_log_returns = np.log(

    df_prices / df_prices.shift(1)

)

print(
    "Observed trading sessions:",
    len(market_calendar)
)

print(
    "First trading date:",
    market_calendar.min().date()
)

print(
    "Last trading date:",
    market_calendar.max().date()
)

print(
    "Market price matrix:",
    df_prices.shape
)

# =============================================================================
# 12. MACROECONOMIC DATA QUALITY GATE
# =============================================================================

print("\n" + "=" * 90)
print("MACROECONOMIC QUALITY GATE")
print("=" * 90)

validated_macro = []

provisional_macro = []

for indicator, metadata in macro_metadata.items():

    quality = metadata.get(

        "QUALITY_STATUS",

        "UNKNOWN"

    )

    if quality == "PASSED_BASIC_CHECKS":

        validated_macro.append(indicator)

    else:

        provisional_macro.append(indicator)

print(
    "Validated macro series:",
    len(validated_macro)
)

print(
    "Provisional macro series:",
    len(provisional_macro)
)

for indicator in provisional_macro:

    print(
        "[EXCLUDED FROM VALIDATED INTEGRATION]",
        indicator
    )

# =============================================================================
# 13. DAILY MACROECONOMIC DATA
# =============================================================================

df_macro_daily_standardized = (

    standardize_datetime_index(

        df_macro_daily

    )

)

validated_daily_columns = [

    column

    for column in df_macro_daily_standardized.columns

    if column in validated_macro

]

df_macro_daily_standardized = (

    df_macro_daily_standardized[
        validated_daily_columns
    ]

)

df_macro_daily_standardized = (

    df_macro_daily_standardized.apply(

        pd.to_numeric,

        errors="coerce"

    )

)

# Align to actual Brazilian market sessions.
# This is a descriptive reference-date dataset,
# not a point-in-time machine learning dataset.

df_macro_daily_aligned = (

    df_macro_daily_standardized.reindex(

        market_calendar

    )

)

print(
    "Aligned daily macro dataset:",
    df_macro_daily_aligned.shape
)

# =============================================================================
# 14. MONTHLY AND QUARTERLY MACRO DATA
# =============================================================================

df_macro_monthly_standardized = (

    standardize_datetime_index(

        df_macro_monthly

    )

)

df_macro_quarterly_standardized = (

    standardize_datetime_index(

        df_macro_quarterly

    )

)

df_macro_rolling_standardized = (

    standardize_datetime_index(

        df_macro_rolling_quarter

    )

)

# Do not forward-fill monthly or quarterly observations
# onto historical trading dates before validating their
# actual publication dates and revision vintages.

df_macro_release_registry = (

    df_macro_long.copy()

)

if "PUBLICATION_DATE" not in (

    df_macro_release_registry.columns

):

    df_macro_release_registry["PUBLICATION_DATE"] = (

        pd.NaT

    )

df_macro_release_registry["PUBLICATION_DATE"] = (

    pd.to_datetime(

        df_macro_release_registry["PUBLICATION_DATE"],

        errors="coerce"

    )

)

df_macro_release_registry["PUBLICATION_STATUS"] = (

    np.where(

        df_macro_release_registry[
            "PUBLICATION_DATE"
        ].notna(),

        "DATE_AVAILABLE",

        "PENDING_VERIFICATION"

    )

)

# =============================================================================
# 15. CORPORATE FINANCIAL DATA INVENTORY
# =============================================================================

print("\n" + "=" * 90)
print("CORPORATE FINANCIAL DATA INVENTORY")
print("=" * 90)

financial_inventory = []

financial_frames = []


def inspect_financial_container(container, path=()):

    if isinstance(container, pd.DataFrame):

        financial_frames.append(

            (path, container)

        )

    elif isinstance(container, dict):

        for key, value in container.items():

            inspect_financial_container(

                value,

                path + (str(key),)

            )


inspect_financial_container(

    cvm_financial_data

)

for path, dataframe in financial_frames:

    dataset_name = " / ".join(path)

    reference_column = find_column(

        dataframe,

        ["DT_REFER", "DT_FIM_EXERC"]

    )

    publication_column = find_column(

        dataframe,

        [
            "DT_RECEB",
            "DT_ENTREGA",
            "DATA_PUBLICACAO",
            "PUBLICATION_DATE"
        ]

    )

    first_date = pd.NaT

    last_date = pd.NaT

    if reference_column:

        dates = pd.to_datetime(

            dataframe[reference_column],

            errors="coerce"

        )

        first_date = dates.min()

        last_date = dates.max()

    financial_inventory.append({

        "DATASET": dataset_name,

        "ROWS": len(dataframe),

        "COLUMNS": len(dataframe.columns),

        "REFERENCE_COLUMN": reference_column,

        "FIRST_REFERENCE_DATE": first_date,

        "LAST_REFERENCE_DATE": last_date,

        "PUBLICATION_COLUMN": publication_column,

        "PUBLICATION_STATUS": (

            "COLUMN_REQUIRES_VERIFICATION"

            if publication_column

            else "PENDING_VERIFICATION"

        )

    })

df_financial_inventory = pd.DataFrame(

    financial_inventory

)

if not df_financial_inventory.empty:

    print(

        df_financial_inventory.to_string(

            index=False

        )

    )

else:

    print(
        "No financial DataFrames identified."
    )

# =============================================================================
# 16. MARKET DATA IN LONG FORMAT
# =============================================================================

print("\n" + "=" * 90)
print("MARKET PANEL CONSTRUCTION")
print("=" * 90)

df_prices_long = (

    df_prices

    .rename_axis("DATE")

    .reset_index()

    .melt(

        id_vars="DATE",

        var_name="TICKER",

        value_name="ADJUSTED_CLOSE"

    )

)

df_returns_long = (

    df_returns

    .rename_axis("DATE")

    .reset_index()

    .melt(

        id_vars="DATE",

        var_name="TICKER",

        value_name="DAILY_RETURN"

    )

)

df_log_returns_long = (

    df_log_returns

    .rename_axis("DATE")

    .reset_index()

    .melt(

        id_vars="DATE",

        var_name="TICKER",

        value_name="LOG_RETURN"

    )

)

df_market_panel = df_prices_long.merge(

    df_returns_long,

    on=["DATE", "TICKER"],

    how="left",

    validate="one_to_one"

)

df_market_panel = df_market_panel.merge(

    df_log_returns_long,

    on=["DATE", "TICKER"],

    how="left",

    validate="one_to_one"

)

df_market_panel = df_market_panel.merge(

    df_asset_master[
        [
            "TICKER",
            "COMPANY_NAME",
            "SECTOR",
            "IS_BENCHMARK"
        ]
    ],

    on="TICKER",

    how="left",

    validate="many_to_one"

)

df_market_panel = df_market_panel.loc[

    df_market_panel["ADJUSTED_CLOSE"].notna()

].copy()

df_market_panel = df_market_panel.sort_values(

    ["TICKER", "DATE"]

).reset_index(drop=True)

print(
    "Market panel:",
    df_market_panel.shape
)

# =============================================================================
# 17. BENCHMARK INTEGRATION
# =============================================================================

df_benchmark = pd.DataFrame({

    "BENCHMARK_CLOSE": df_prices[BENCHMARK],

    "BENCHMARK_RETURN": df_returns[BENCHMARK]

})

df_benchmark.index.name = "DATE"

df_benchmark = df_benchmark.reset_index()

df_market_panel = df_market_panel.merge(

    df_benchmark,

    on="DATE",

    how="left",

    validate="many_to_one"

)

df_market_panel["ACTIVE_RETURN"] = (

    df_market_panel["DAILY_RETURN"]

    - df_market_panel["BENCHMARK_RETURN"]

)

# =============================================================================
# 18. MARKET AND DAILY MACRO INTEGRATION
# =============================================================================

print("\n" + "=" * 90)
print("MARKET AND MACROECONOMIC INTEGRATION")
print("=" * 90)

df_macro_join = (

    df_macro_daily_aligned

    .rename_axis("DATE")

    .reset_index()

)

df_integrated_daily = df_market_panel.merge(

    df_macro_join,

    on="DATE",

    how="left",

    validate="many_to_one"

)

df_integrated_daily = df_integrated_daily.loc[

    ~df_integrated_daily["TICKER"].eq(BENCHMARK)

].copy()

df_integrated_daily["DATASET_PURPOSE"] = (

    "DESCRIPTIVE_REFERENCE_DATE_ANALYSIS"

)

df_integrated_daily["ML_READY"] = False

df_integrated_daily = (

    df_integrated_daily.sort_values(

        ["TICKER", "DATE"]

    ).reset_index(drop=True)

)

print(
    "Integrated daily dataset:",
    df_integrated_daily.shape
)

# =============================================================================
# 19. CORPORATE IDENTIFIER INTEGRATION
# =============================================================================

df_integrated_daily = df_integrated_daily.merge(

    df_entity_mapping[
        [
            "TICKER",
            "CNPJ_NORMALIZED",
            "CVM_CODE",
            "MAPPING_STATUS"
        ]
    ],

    on="TICKER",

    how="left",

    validate="many_to_one"

)

# Financial statement values are not joined until
# verified entity identifiers and publication dates exist.

# =============================================================================
# 20. PRELIMINARY MARKET FEATURE ENGINEERING
# =============================================================================

print("\n" + "=" * 90)
print("PRELIMINARY MARKET FEATURE ENGINEERING")
print("=" * 90)

df_market_features = (

    df_integrated_daily.copy()

)

grouped_prices = df_market_features.groupby(

    "TICKER"

)["ADJUSTED_CLOSE"]

grouped_returns = df_market_features.groupby(

    "TICKER"

)["DAILY_RETURN"]

df_market_features["RETURN_LAG_1"] = (

    grouped_returns.shift(1)

)

df_market_features["RETURN_LAG_5"] = (

    grouped_returns.shift(5)

)

df_market_features["MOMENTUM_21D"] = (

    grouped_prices.pct_change(

        periods=21,

        fill_method=None

    )

)

df_market_features["MOMENTUM_63D"] = (

    grouped_prices.pct_change(

        periods=63,

        fill_method=None

    )

)

df_market_features["VOLATILITY_21D"] = (

    grouped_returns.transform(

        lambda series:

        series.rolling(

            21,

            min_periods=21

        ).std() * np.sqrt(TRADING_DAYS)

    )

)

df_market_features["VOLATILITY_63D"] = (

    grouped_returns.transform(

        lambda series:

        series.rolling(

            63,

            min_periods=63

        ).std() * np.sqrt(TRADING_DAYS)

    )

)

df_market_features["MOVING_AVERAGE_21D"] = (

    grouped_prices.transform(

        lambda series:

        series.rolling(

            21,

            min_periods=21

        ).mean()

    )

)

df_market_features["MOVING_AVERAGE_63D"] = (

    grouped_prices.transform(

        lambda series:

        series.rolling(

            63,

            min_periods=63

        ).mean()

    )

)

df_market_features["PRICE_TO_MA_21D"] = (

    df_market_features["ADJUSTED_CLOSE"]

    / df_market_features["MOVING_AVERAGE_21D"]

    - 1

)

print(
    "Preliminary feature dataset:",
    df_market_features.shape
)

# =============================================================================
# 21. SECTOR RETURN AGGREGATION
# =============================================================================
# Equal-weighted descriptive sector returns.
# This is not a historical investable sector index.
# =============================================================================

df_sector_returns = (

    df_market_features

    .dropna(

        subset=["SECTOR", "DAILY_RETURN"]

    )

    .groupby(

        ["DATE", "SECTOR"]

    )["DAILY_RETURN"]

    .mean()

    .unstack("SECTOR")

    .sort_index()

)

df_sector_asset_counts = (

    df_market_features

    .dropna(

        subset=["SECTOR", "DAILY_RETURN"]

    )

    .groupby(

        ["DATE", "SECTOR"]

    )["TICKER"]

    .nunique()

    .unstack("SECTOR")

    .sort_index()

)

print(
    "Sector return matrix:",
    df_sector_returns.shape
)

# =============================================================================
# 22. MACROECONOMIC TRANSFORMATIONS
# =============================================================================
# Avoid correlations between unrelated trending price levels.
# FX and commodity prices are transformed into daily returns.
# Interest rates are transformed into percentage-point changes.
# =============================================================================

df_macro_changes = pd.DataFrame(

    index=market_calendar

)

for indicator in df_macro_daily_aligned.columns:

    series = df_macro_daily_aligned[indicator]

    if (

        indicator.endswith("_PTAX")

        or indicator.endswith("_MARKET")

        or indicator in [

            "BRENT",
            "WTI",
            "GOLD",
            "COPPER"

        ]

    ):

        df_macro_changes[

            indicator + "_RETURN"

        ] = series.pct_change(

            fill_method=None

        )

    elif indicator in [

        "SELIC_ANNUALIZED",

        "SELIC_TARGET",

        "CDI_ANNUALIZED"

    ]:

        df_macro_changes[

            indicator + "_CHANGE_PP"

        ] = series.diff()

# =============================================================================
# 23. ASSET AND MACRO CORRELATIONS
# =============================================================================

asset_return_columns = [

    column

    for column in df_returns.columns

    if column != BENCHMARK

]

df_asset_macro_correlation = pd.DataFrame(

    index=asset_return_columns,

    columns=df_macro_changes.columns,

    dtype=float

)

df_asset_macro_pair_counts = pd.DataFrame(

    index=asset_return_columns,

    columns=df_macro_changes.columns,

    dtype=float

)

MINIMUM_CORRELATION_OBSERVATIONS = 252

for ticker in asset_return_columns:

    for indicator in df_macro_changes.columns:

        paired = pd.concat(

            [

                df_returns[ticker].rename("ASSET"),

                df_macro_changes[indicator].rename("MACRO")

            ],

            axis=1

        ).dropna()

        df_asset_macro_pair_counts.loc[

            ticker,

            indicator

        ] = len(paired)

        if (

            len(paired)

            >= MINIMUM_CORRELATION_OBSERVATIONS

            and paired["ASSET"].std() > 0

            and paired["MACRO"].std() > 0

        ):

            df_asset_macro_correlation.loc[

                ticker,

                indicator

            ] = paired["ASSET"].corr(

                paired["MACRO"]

            )

# =============================================================================
# 24. DATA QUALITY VALIDATION
# =============================================================================

print("\n" + "=" * 90)
print("INTEGRATED DATA QUALITY")
print("=" * 90)

quality_records = []

for column in df_integrated_daily.columns:

    total = len(df_integrated_daily)

    missing = int(

        df_integrated_daily[column].isna().sum()

    )

    quality_records.append({

        "COLUMN": column,

        "TOTAL_ROWS": total,

        "MISSING_VALUES": missing,

        "AVAILABLE_VALUES": total - missing,

        "COVERAGE": (

            (total - missing) / total

            if total else 0

        ),

        "DATA_TYPE": str(

            df_integrated_daily[column].dtype

        )

    })

df_integration_quality = pd.DataFrame(

    quality_records

)

duplicate_keys = int(

    df_integrated_daily.duplicated(

        subset=["DATE", "TICKER"]

    ).sum()

)

if duplicate_keys:

    raise ValueError(

        f"Duplicate integrated keys: {duplicate_keys}"

    )

print(
    df_integration_quality.to_string(index=False)
)

# =============================================================================
# 25. ASSET COVERAGE SUMMARY
# =============================================================================

df_asset_coverage = (

    df_integrated_daily.groupby("TICKER")

    .agg(

        COMPANY_NAME=("COMPANY_NAME", "first"),

        SECTOR=("SECTOR", "first"),

        OBSERVATIONS=("DATE", "size"),

        FIRST_DATE=("DATE", "min"),

        LAST_DATE=("DATE", "max"),

        VALID_RETURNS=("DAILY_RETURN", "count")

    )

    .reset_index()

)

df_asset_coverage["MARKET_COVERAGE"] = (

    df_asset_coverage["OBSERVATIONS"]

    / len(market_calendar)

)

print("\nAsset coverage:")

print(

    df_asset_coverage.to_string(index=False)

)

# =============================================================================
# 26. SECTOR COVERAGE SUMMARY
# =============================================================================

df_sector_coverage = (

    df_asset_coverage.groupby("SECTOR")

    .agg(

        ASSETS=("TICKER", "nunique"),

        OBSERVATIONS=("OBSERVATIONS", "sum"),

        AVERAGE_COVERAGE=("MARKET_COVERAGE", "mean")

    )

    .reset_index()

    .sort_values(

        "ASSETS",

        ascending=False

    )

)

# =============================================================================
# 27. INTEGRATION READINESS
# =============================================================================

verified_mappings = int(

    df_entity_mapping["MAPPING_STATUS"]

    .eq("VERIFIED")

    .sum()

)

publication_dates_available = int(

    df_macro_release_registry[

        "PUBLICATION_DATE"

    ].notna().sum()

)

df_integration_readiness = pd.DataFrame([

    {

        "COMPONENT": "Market data",

        "STATUS": "AVAILABLE",

        "DETAIL": "Adjusted prices and returns"

    },

    {

        "COMPONENT": "Market calendar",

        "STATUS": "AVAILABLE",

        "DETAIL": "Observed Ibovespa trading sessions"

    },

    {

        "COMPONENT": "Daily macro integration",

        "STATUS": "DESCRIPTIVE_ONLY",

        "DETAIL": "Reference-date alignment"

    },

    {

        "COMPONENT": "Monthly macro integration",

        "STATUS": "PENDING",

        "DETAIL": "Publication dates required"

    },

    {

        "COMPONENT": "Quarterly macro integration",

        "STATUS": "PENDING",

        "DETAIL": "Publication dates required"

    },

    {

        "COMPONENT": "Corporate entity mapping",

        "STATUS": (

            "VERIFIED"

            if verified_mappings == len(df_entity_mapping)

            else "PENDING"

        ),

        "DETAIL": (

            f"{verified_mappings}/"

            f"{len(df_entity_mapping)} verified mappings"

        )

    },

    {

        "COMPONENT": "Financial statement integration",

        "STATUS": "PENDING",

        "DETAIL": "Entity mapping and filing dates required"

    },

    {

        "COMPONENT": "Macro revision vintages",

        "STATUS": "PENDING",

        "DETAIL": "Historical information availability"

    },

    {

        "COMPONENT": "Machine learning readiness",

        "STATUS": "NOT_READY",

        "DETAIL": "Point-in-time validation required"

    }

])

print("\n" + "=" * 90)
print("INTEGRATION READINESS")
print("=" * 90)

print(

    df_integration_readiness.to_string(index=False)

)

# =============================================================================
# 28. PLOT UTILITIES
# =============================================================================

def finish_plot(fig, filename):

    fig.tight_layout()

    if SAVE_OUTPUTS:

        fig.savefig(

            PLOTS_DIR / filename,

            dpi=DPI,

            bbox_inches="tight",

            facecolor="white"

        )

        print("Plot saved:", filename)

    else:

        print("Plot preview:", filename)

    generated_plots.append(filename)

    plt.show()

# =============================================================================
# 29. PLOT 22 - INTEGRATED DATA COVERAGE
# =============================================================================

fig, ax = plt.subplots(

    figsize=(15, 10)

)

coverage_plot = (

    df_integration_quality

    .sort_values("COVERAGE")

)

ax.barh(

    coverage_plot["COLUMN"],

    coverage_plot["COVERAGE"] * 100,

    color="steelblue"

)

ax.set_xlim(0, 105)

ax.set_xlabel("Available Observations (%)")

ax.set_title(

    "Integrated Dataset - Column Coverage",

    fontsize=16,

    fontweight="bold"

)

finish_plot(

    fig,

    "22_integrated_data_coverage.png"

)

# =============================================================================
# 30. PLOT 23 - ASSET HISTORICAL COVERAGE
# =============================================================================

fig, ax = plt.subplots(

    figsize=(15, 9)

)

asset_plot = df_asset_coverage.sort_values(

    "MARKET_COVERAGE"

)

ax.barh(

    asset_plot["TICKER"],

    asset_plot["MARKET_COVERAGE"] * 100,

    color="seagreen"

)

ax.set_xlim(0, 105)

ax.set_xlabel("Trading Session Coverage (%)")

ax.set_title(

    "Historical Market Data Coverage by Asset",

    fontsize=16,

    fontweight="bold"

)

finish_plot(

    fig,

    "23_asset_historical_coverage.png"

)

# =============================================================================
# 31. PLOT 24 - SECTOR REPRESENTATION
# =============================================================================

fig, ax = plt.subplots(

    figsize=(14, 8)

)

sector_plot = df_sector_coverage.sort_values(

    "ASSETS"

)

ax.barh(

    sector_plot["SECTOR"],

    sector_plot["ASSETS"],

    color="darkcyan"

)

ax.set_xlabel("Number of Assets")

ax.set_title(

    "Sector Representation - Pilot Asset Universe",

    fontsize=16,

    fontweight="bold"

)

finish_plot(

    fig,

    "24_sector_representation.png"

)

# =============================================================================
# 32. PLOT 25 - ASSET RETURN CORRELATION
# =============================================================================

df_asset_correlation = (

    df_returns[asset_return_columns]

    .corr(

        min_periods=252

    )

)

if not df_asset_correlation.empty:

    fig, ax = plt.subplots(

        figsize=(15, 13)

    )

    image = ax.imshow(

        df_asset_correlation,

        cmap="RdBu_r",

        vmin=-1,

        vmax=1,

        aspect="auto"

    )

    ax.set_xticks(

        range(len(df_asset_correlation.columns))

    )

    ax.set_xticklabels(

        df_asset_correlation.columns,

        rotation=90

    )

    ax.set_yticks(

        range(len(df_asset_correlation.index))

    )

    ax.set_yticklabels(

        df_asset_correlation.index

    )

    fig.colorbar(

        image,

        ax=ax,

        label="Pearson Correlation"

    )

    ax.set_title(

        "Asset Daily Return Correlation Matrix",

        fontsize=16,

        fontweight="bold"

    )

    finish_plot(

        fig,

        "25_asset_return_correlation.png"

    )

# =============================================================================
# 33. PLOT 26 - SECTOR RETURN CORRELATION
# =============================================================================

df_sector_correlation = (

    df_sector_returns.corr(

        min_periods=252

    )

)

if not df_sector_correlation.empty:

    fig, ax = plt.subplots(

        figsize=(15, 12)

    )

    image = ax.imshow(

        df_sector_correlation,

        cmap="RdBu_r",

        vmin=-1,

        vmax=1,

        aspect="auto"

    )

    ax.set_xticks(

        range(len(df_sector_correlation.columns))

    )

    ax.set_xticklabels(

        df_sector_correlation.columns,

        rotation=90

    )

    ax.set_yticks(

        range(len(df_sector_correlation.index))

    )

    ax.set_yticklabels(

        df_sector_correlation.index

    )

    fig.colorbar(

        image,

        ax=ax,

        label="Pearson Correlation"

    )

    ax.set_title(

        "Sector Return Correlation Matrix",

        fontsize=16,

        fontweight="bold"

    )

    finish_plot(

        fig,

        "26_sector_return_correlation.png"

    )

# =============================================================================
# 34. PLOT 27 - MACROECONOMIC SENSITIVITY PREVIEW
# =============================================================================

if not df_asset_macro_correlation.empty:

    fig, ax = plt.subplots(

        figsize=(17, 12)

    )

    image = ax.imshow(

        df_asset_macro_correlation,

        cmap="RdBu_r",

        vmin=-1,

        vmax=1,

        aspect="auto"

    )

    ax.set_xticks(

        range(len(df_asset_macro_correlation.columns))

    )

    ax.set_xticklabels(

        df_asset_macro_correlation.columns,

        rotation=90

    )

    ax.set_yticks(

        range(len(df_asset_macro_correlation.index))

    )

    ax.set_yticklabels(

        df_asset_macro_correlation.index

    )

    fig.colorbar(

        image,

        ax=ax,

        label="Contemporaneous Pearson Correlation"

    )

    ax.set_title(

        "Asset Returns vs Macroeconomic Changes",

        fontsize=16,

        fontweight="bold"

    )

    finish_plot(

        fig,

        "27_asset_macro_correlation.png"

    )

# =============================================================================
# 35. PLOT 28 - INTEGRATION READINESS
# =============================================================================

fig, ax = plt.subplots(

    figsize=(15, 8)

)

status_colors = {

    "AVAILABLE": "seagreen",

    "VERIFIED": "seagreen",

    "DESCRIPTIVE_ONLY": "steelblue",

    "PENDING": "darkorange",

    "NOT_READY": "indianred"

}

colors = [

    status_colors.get(status, "gray")

    for status in df_integration_readiness["STATUS"]

]

ax.barh(

    df_integration_readiness["COMPONENT"],

    np.ones(len(df_integration_readiness)),

    color=colors

)

for position, status in enumerate(

    df_integration_readiness["STATUS"]

):

    ax.text(

        0.5,

        position,

        status,

        ha="center",

        va="center",

        color="white",

        fontweight="bold"

    )

ax.set_xlim(0, 1)

ax.set_xticks([])

ax.invert_yaxis()

ax.set_title(

    "Data Integration and Model Readiness",

    fontsize=16,

    fontweight="bold"

)

finish_plot(

    fig,

    "28_integration_readiness.png"

)

# =============================================================================
# 36. SOURCE EXECUTION REPORT
# =============================================================================

df_source_execution_log = pd.DataFrame(

    source_execution_log

)

df_integration_errors = pd.DataFrame(

    integration_errors

)

# =============================================================================
# 37. TECHNICAL BACKLOG
# =============================================================================

BACKLOG_ITEMS = [

    "Expand CVM financial statement history beyond 2025 pilot.",

    "Verify ticker-to-CNPJ and ticker-to-CVM identifier mappings.",

    "Validate historical ticker changes and corporate actions.",

    "Validate Embraer ticker and historical continuity.",

    "Implement financial statement filing publication dates.",

    "Implement macroeconomic publication dates and revision vintages.",

    "Validate daily market and macro information availability times.",

    "Prevent look-ahead bias in all predictive datasets.",

    "Evaluate survivorship bias in historical asset universe.",

    "Validate CDI rate basis and CNY market quotation conventions.",

    "Implement official market-specific holiday calendars.",

    "Build sector-specific models after point-in-time integration."

]

if SAVE_OUTPUTS:

    backlog_path = (

        CONFIG_DIR / "TECHNICAL_BACKLOG.txt"

    )

    existing = (

        backlog_path.read_text(encoding="utf-8")

        if backlog_path.exists()

        else ""

    )

    with backlog_path.open(

        "a",

        encoding="utf-8"

    ) as file:

        for item in BACKLOG_ITEMS:

            if item not in existing:

                file.write("\n" + item + "\n")

# =============================================================================
# 38. REPORT EXPORT
# =============================================================================
# Export diagnostic reports only.
# Do not persist raw historical financial or market data.
# =============================================================================

if SAVE_OUTPUTS:

    reports = {

        "04_integration_quality.csv":
            df_integration_quality,

        "04_asset_coverage.csv":
            df_asset_coverage,

        "04_sector_coverage.csv":
            df_sector_coverage,

        "04_financial_inventory.csv":
            df_financial_inventory,

        "04_entity_mapping_status.csv":
            df_entity_mapping,

        "04_integration_readiness.csv":
            df_integration_readiness,

        "04_source_execution_log.csv":
            df_source_execution_log,

        "04_integration_errors.csv":
            df_integration_errors,

        "04_asset_macro_correlation.csv":
            df_asset_macro_correlation.reset_index(),

        "04_asset_macro_pair_counts.csv":
            df_asset_macro_pair_counts.reset_index()

    }

    for filename, dataframe in reports.items():

        dataframe.to_csv(

            REPORTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"

        )

        print("Report saved:", filename)

# =============================================================================
# 39. FINAL EXECUTION STATUS
# =============================================================================

elapsed = time.perf_counter() - EXECUTION_START

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 04")
print("=" * 90)

print(
    "Sources loaded             :",
    len(source_data)
)

print(
    "Corporate registry records :",
    len(df_corporate_registry)
)

print(
    "Financial datasets found   :",
    len(financial_frames)
)

print(
    "Financial records in memory :",
    sum(

        len(dataframe)

        for _, dataframe in financial_frames

    )
)

print(
    "Market assets integrated   :",
    df_integrated_daily["TICKER"].nunique()
)

print(
    "Trading sessions           :",
    len(market_calendar)
)

print(
    "Sectors represented        :",
    df_integrated_daily["SECTOR"].nunique()
)

print(
    "Validated macro series     :",
    len(validated_macro)
)

print(
    "Provisional macro series   :",
    len(provisional_macro)
)

print(
    "Daily macro columns        :",
    df_macro_daily_aligned.shape[1]
)

print(
    "Integrated daily dataset   :",
    df_integrated_daily.shape
)

print(
    "Market feature dataset     :",
    df_market_features.shape
)

print(
    "Sector return dataset      :",
    df_sector_returns.shape
)

print(
    "Verified entity mappings   :",
    verified_mappings
)

print(
    "Macro publication dates    :",
    publication_dates_available
)

print(
    "Duplicate integrated keys  :",
    duplicate_keys
)

print(
    "Generated plots            :",
    len(generated_plots)
)

print(
    "Execution time             :",
    f"{elapsed:.2f} seconds"
)

print(
    "Output files saved         :",
    SAVE_OUTPUTS
)

print(
    "Raw historical files stored locally: NO"
)

print(
    "Machine learning ready: NO"
)

print("\n" + "=" * 90)

if (

    not df_integrated_daily.empty

    and duplicate_keys == 0

):

    print(
        "STATUS: DESCRIPTIVE INTEGRATION COMPLETED"
    )

    print(
        "POINT-IN-TIME INTEGRATION: PENDING"
    )

else:

    print(
        "STATUS: INTEGRATION REQUIRES REVIEW"
    )

print("=" * 90)

# =============================================================================
# END OF SCRIPT 04
# =============================================================================