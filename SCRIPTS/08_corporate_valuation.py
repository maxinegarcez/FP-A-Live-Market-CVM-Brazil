# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:41:48 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL

SCRIPT 08
CORPORATE VALUATION AND DISCOUNTED CASH FLOW

Historical financial statements:
    CVM - Annual DFP 2025

Estimated transition year:
    2026

Explicit forecast:
    2027-2031

Terminal value:
    2032 onwards

Methodologies:
    Revenue forecast
    EBIT and EBITDA forecast
    NOPAT
    Depreciation and amortization
    Capital expenditures
    Operating working capital
    Free cash flow to the firm
    Discounted cash flow
    Gordon growth model
    Enterprise value
    Preliminary equity value
    Scenario analysis
    WACC and terminal growth sensitivity

Restrictions:
    No additional API requests
    No source data modification
    No invented historical accounting data
    No automatic ticker-to-company matching
    No production investment recommendation
    No machine learning forecasts
"""


# ============================================================
# 01. IMPORTS
# ============================================================

import time

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from IPython import get_ipython

execution_start_08 = time.perf_counter()


# ============================================================
# 02. EXECUTION PARAMETERS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

CONFIG_DIR = PROJECT_ROOT / "CONFIG"
INPUT_DIR = PROJECT_ROOT / "INPUT"
OUTPUT_DIR = PROJECT_ROOT / "OUTPUT"

PLOTS_DIR = OUTPUT_DIR / "PLOTS"
REPORTS_DIR = OUTPUT_DIR / "REPORTS"

SAVE_OUTPUTS = False

DPI = 300

HISTORICAL_YEAR = 2025

TRANSITION_YEAR = 2026

FORECAST_START_YEAR = 2027

FORECAST_END_YEAR = 2031

VALUATION_DATE = pd.Timestamp("2026-12-31")

FORECAST_YEARS = list(
    range(
        TRANSITION_YEAR,
        FORECAST_END_YEAR + 1
    )
)

TAX_RATE_SCENARIO = 0.34

BASE_DEBT_WEIGHT = 0.30

MAX_HISTORICAL_GROWTH = 0.30

MIN_HISTORICAL_GROWTH = -0.20

MIN_WACC_TERMINAL_SPREAD = 0.02

TOP_COMPANIES = 15

SCENARIOS_08 = {

    "BEAR": {

        "TARGET_REVENUE_GROWTH": 0.03,

        "EBIT_MARGIN_ADJUSTMENT": -0.02,

        "CAPEX_MULTIPLIER": 1.10,

        "NWC_MULTIPLIER": 1.10,

        "TERMINAL_GROWTH": 0.02,

        "ERP": 0.08,

        "CREDIT_SPREAD": 0.06
    },

    "BASE": {

        "TARGET_REVENUE_GROWTH": 0.06,

        "EBIT_MARGIN_ADJUSTMENT": 0.00,

        "CAPEX_MULTIPLIER": 1.00,

        "NWC_MULTIPLIER": 1.00,

        "TERMINAL_GROWTH": 0.03,

        "ERP": 0.06,

        "CREDIT_SPREAD": 0.04
    },

    "BULL": {

        "TARGET_REVENUE_GROWTH": 0.09,

        "EBIT_MARGIN_ADJUSTMENT": 0.02,

        "CAPEX_MULTIPLIER": 0.95,

        "NWC_MULTIPLIER": 0.95,

        "TERMINAL_GROWTH": 0.04,

        "ERP": 0.04,

        "CREDIT_SPREAD": 0.02
    }
}

WACC_SENSITIVITY_OFFSETS = [

    -0.04,

    -0.03,

    -0.02,

    -0.01,

    0.00,

    0.01,

    0.02,

    0.03,

    0.04
]

TERMINAL_GROWTH_GRID = [

    0.00,

    0.01,

    0.02,

    0.03,

    0.04,

    0.05,

    0.06
]

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 08 - CORPORATE VALUATION AND DCF")
print("=" * 90)

print(f"Execution date : {datetime.now()}")
print(f"Save outputs   : {SAVE_OUTPUTS}")
print(f"Valuation date : {VALUATION_DATE.date()}")
print("Currency       : BRL")
print("API requests   : DISABLED")
print("Source changes : DISABLED")
print("Forecast type  : DETERMINISTIC SCENARIOS")


# ============================================================
# 03. DIRECTORY VALIDATION
# ============================================================

for directory in [

    CONFIG_DIR,

    INPUT_DIR,

    PLOTS_DIR,

    REPORTS_DIR
]:

    if not directory.exists():

        raise RuntimeError(

            f"Missing project directory: {directory}"
        )


# ============================================================
# 04. SOURCE NAMESPACE RESOLUTION
# ============================================================

def resolve_source_08(name):

    namespaces = [globals()]

    shell = get_ipython()

    if shell is not None:

        for attribute in [

            "user_ns",

            "user_global_ns"
        ]:

            namespace = getattr(

                shell,

                attribute,

                None
            )

            if isinstance(namespace, dict):

                namespaces.append(namespace)

    for namespace in namespaces:

        value = namespace.get(name)

        if value is not None:

            return value

    return None


# ============================================================
# 05. REQUIRED SOURCE OBJECTS
# ============================================================

required_sources_08 = [

    "df_kpi_corporate",

    "df_kpi_enriched",

    "df_07_capm",

    "df_07_wacc_base",

    "df_07_sector_beta",

    "df_07_wacc_scenarios"
]

sources_08 = {

    name: resolve_source_08(name)

    for name in required_sources_08
}

# Search compatible enrichment panel if the
# original variable name differs.

if not isinstance(

    sources_08["df_kpi_enriched"],

    pd.DataFrame
):

    shell = get_ipython()

    namespaces = [globals()]

    if shell is not None:

        for attribute in [

            "user_ns",

            "user_global_ns"
        ]:

            namespace = getattr(

                shell,

                attribute,

                None
            )

            if isinstance(namespace, dict):

                namespaces.append(namespace)

    enrichment_candidates_08 = {}

    required_enrichment_signature_08 = {

        "CNPJ_NORMALIZED",

        "EBITDA_PRELIMINARY",

        "DA_PRELIMINARY",

        "CAPEX_PRELIMINARY",

        "FCFF_SCENARIO"
    }

    for namespace in namespaces:

        for name, value in list(namespace.items()):

            if isinstance(value, pd.DataFrame):

                if required_enrichment_signature_08.issubset(

                    value.columns
                ):

                    enrichment_candidates_08[id(value)] = (

                        name,

                        value
                    )

    if len(enrichment_candidates_08) == 1:

        detected_name, detected_panel = next(

            iter(enrichment_candidates_08.values())
        )

        sources_08["df_kpi_enriched"] = detected_panel

        print(

            f"[OK] Compatible enrichment panel: "
            f"{detected_name}"
        )

    elif len(enrichment_candidates_08) > 1:

        raise RuntimeError(

            "Multiple compatible enrichment panels found. "
            "Explicit source selection is required."
        )

missing_sources_08 = [

    name

    for name, value in sources_08.items()

    if not isinstance(value, pd.DataFrame)
]

if missing_sources_08:

    raise RuntimeError(

        f"Required sources unavailable: "
        f"{missing_sources_08}. "

        "Use the existing IPython console. "
        "No extraction was performed."
    )

source_shapes_08 = {

    name: value.shape

    for name, value in sources_08.items()
}

print("\nSOURCE DATA VALIDATION")

for name, value in sources_08.items():

    print(f"[OK] {name}: {value.shape}")


# ============================================================
# 06. SOURCE REFERENCES
# ============================================================

source_financial_08 = sources_08[
    "df_kpi_enriched"
]

source_capm_08 = sources_08[
    "df_07_capm"
]

source_wacc_08 = sources_08[
    "df_07_wacc_base"
]

source_sector_beta_08 = sources_08[
    "df_07_sector_beta"
]

source_wacc_scenarios_08 = sources_08[
    "df_07_wacc_scenarios"
]

source_registry_08 = resolve_source_08(
    "df_financial_company_master"
)

source_market_prices_08 = resolve_source_08(
    "df_adjusted_prices"
)


# ============================================================
# 07. SCHEMA VALIDATION
# ============================================================

required_financial_columns_08 = {

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "REFERENCE_DATE",

    "PERIOD_END",

    "REPORT_VERSION",

    "REVENUE",

    "EBIT",

    "NET_INCOME",

    "TOTAL_EQUITY",

    "NET_DEBT",

    "DA_PRELIMINARY",

    "EBITDA_PRELIMINARY",

    "CAPEX_PRELIMINARY",

    "OPERATING_WORKING_CAPITAL_PROXY",

    "CHANGE_OPERATING_WC_PROXY",

    "FCFF_SCENARIO",

    "REVENUE_GROWTH_PCT"
}

required_capm_columns_08 = {

    "TICKER",

    "BETA_SELECTED",

    "RISK_FREE_RATE_PCT",

    "FINANCIAL_SECTOR_FLAG"
}

required_wacc_columns_08 = {

    "TICKER",

    "WACC_SCENARIO_PCT"
}

schema_requirements_08 = [

    (

        "Financial enrichment",

        source_financial_08,

        required_financial_columns_08
    ),

    (

        "CAPM",

        source_capm_08,

        required_capm_columns_08
    ),

    (

        "WACC",

        source_wacc_08,

        required_wacc_columns_08
    )
]

for name, dataframe, required_columns in (

    schema_requirements_08
):

    missing_columns = (

        required_columns

        - set(dataframe.columns)
    )

    if missing_columns:

        raise RuntimeError(

            f"{name}: missing columns "
            f"{sorted(missing_columns)}"
        )

print("\n[OK] Source schemas validated.")


# ============================================================
# 08. IDENTIFIER STANDARDIZATION
# ============================================================

def normalize_cnpj_08(series):

    normalized = (

        series.astype("string")

        .str.replace(

            r"\.0$",

            "",

            regex=True
        )

        .str.replace(

            r"\D",

            "",

            regex=True
        )

        .str.zfill(14)
    )

    return normalized.where(

        normalized.str.len().eq(14)

        & normalized.ne("00000000000000")
    )


def normalize_cvm_08(series):

    return pd.to_numeric(

        series,

        errors="coerce"

    ).astype("Int64")


# ============================================================
# 09. FINANCIAL PANEL PREPARATION
# ============================================================

df_08_financial = source_financial_08.copy()

df_08_financial["CNPJ_NORMALIZED"] = (

    normalize_cnpj_08(

        df_08_financial["CNPJ_NORMALIZED"]
    )
)

df_08_financial["CVM_CODE"] = (

    normalize_cvm_08(

        df_08_financial["CVM_CODE"]
    )
)

for column in [

    "REFERENCE_DATE",

    "PERIOD_END"
]:

    df_08_financial[column] = pd.to_datetime(

        df_08_financial[column],

        errors="coerce"
    )

df_08_financial = (

    df_08_financial.loc[

        df_08_financial[
            "PERIOD_END"
        ].dt.year.eq(HISTORICAL_YEAR)

    ].copy()
)

if "DOCUMENT_TYPE" in df_08_financial.columns:

    df_08_financial = (

        df_08_financial.loc[

            df_08_financial[
                "DOCUMENT_TYPE"
            ].eq("DFP")

        ].copy()
    )

if "COMPANY_NAME" not in df_08_financial.columns:

    df_08_financial["COMPANY_NAME"] = (

        df_08_financial[
            "CNPJ_NORMALIZED"
        ].astype(str)
    )

if "CVM_SECTOR" not in df_08_financial.columns:

    df_08_financial["CVM_SECTOR"] = "UNCLASSIFIED"

if isinstance(source_registry_08, pd.DataFrame):

    registry_columns = {

        "CNPJ_NORMALIZED",

        "CVM_CODE"
    }

    if registry_columns.issubset(

        source_registry_08.columns
    ):

        available_metadata = [

            column

            for column in [

                "COMPANY_NAME",

                "CVM_SECTOR"
            ]

            if column in source_registry_08.columns
        ]

        if available_metadata:

            registry_metadata = (

                source_registry_08[

                    [

                        "CNPJ_NORMALIZED",

                        "CVM_CODE"

                    ] + available_metadata

                ].copy()
            )

            registry_metadata["CNPJ_NORMALIZED"] = (

                normalize_cnpj_08(

                    registry_metadata["CNPJ_NORMALIZED"]
                )
            )

            registry_metadata["CVM_CODE"] = (

                normalize_cvm_08(

                    registry_metadata["CVM_CODE"]
                )
            )

            registry_metadata = (

                registry_metadata.drop_duplicates()
            )

            registry_metadata = (

                registry_metadata.loc[

                    ~registry_metadata.duplicated(

                        [

                            "CNPJ_NORMALIZED",

                            "CVM_CODE"
                        ],

                        keep=False
                    )
                ]
            )

            df_08_financial = (

                df_08_financial.merge(

                    registry_metadata,

                    on=[

                        "CNPJ_NORMALIZED",

                        "CVM_CODE"
                    ],

                    how="left",

                    suffixes=("", "_REGISTRY"),

                    validate="many_to_one"
                )
            )

            for column in available_metadata:

                registry_column = (

                    f"{column}_REGISTRY"
                )

                if registry_column in (

                    df_08_financial.columns
                ):

                    df_08_financial[column] = (

                        df_08_financial[
                            registry_column
                        ].combine_first(

                            df_08_financial[column]
                        )
                    )

                    df_08_financial = (

                        df_08_financial.drop(

                            columns=[registry_column]
                        )
                    )

df_08_financial["COMPANY_NAME"] = (

    df_08_financial["COMPANY_NAME"]

    .fillna(

        df_08_financial["CNPJ_NORMALIZED"]
    )
)

df_08_financial["CVM_SECTOR"] = (

    df_08_financial["CVM_SECTOR"]

    .fillna("UNCLASSIFIED")
)

df_08_financial["COMPANY_LABEL"] = (

    df_08_financial["COMPANY_NAME"]

    .astype(str)

    .str.slice(0, 38)

    + " ["

    + df_08_financial["CVM_CODE"].astype(str)

    + "]"
)

numeric_financial_columns_08 = [

    "REVENUE",

    "EBIT",

    "NET_INCOME",

    "TOTAL_EQUITY",

    "NET_DEBT",

    "DA_PRELIMINARY",

    "EBITDA_PRELIMINARY",

    "CAPEX_PRELIMINARY",

    "OPERATING_WORKING_CAPITAL_PROXY",

    "CHANGE_OPERATING_WC_PROXY",

    "FCFF_SCENARIO",

    "REVENUE_GROWTH_PCT"
]

for column in numeric_financial_columns_08:

    df_08_financial[column] = (

        pd.to_numeric(

            df_08_financial[column],

            errors="coerce"

        ).replace(

            [np.inf, -np.inf],

            np.nan
        )
    )


# ============================================================
# 10. FINANCIAL FILING UNIQUENESS
# ============================================================

company_keys_08 = [

    "CNPJ_NORMALIZED",

    "CVM_CODE"
]

df_08_financial = (

    df_08_financial.sort_values(

        [

            "PERIOD_END",

            "REFERENCE_DATE",

            "REPORT_VERSION"
        ]
    )
)

latest_filing_mask_08 = (

    df_08_financial.groupby(

        company_keys_08,

        dropna=False

    )["PERIOD_END"].transform("max")

    .eq(df_08_financial["PERIOD_END"])
)

df_08_financial = (

    df_08_financial.loc[

        latest_filing_mask_08

    ].copy()
)

latest_reference_mask_08 = (

    df_08_financial.groupby(

        company_keys_08,

        dropna=False

    )["REFERENCE_DATE"].transform("max")

    .eq(df_08_financial["REFERENCE_DATE"])
)

df_08_financial = (

    df_08_financial.loc[

        latest_reference_mask_08

    ].copy()
)

latest_version_mask_08 = (

    df_08_financial.groupby(

        company_keys_08,

        dropna=False

    )["REPORT_VERSION"].transform("max")

    .eq(df_08_financial["REPORT_VERSION"])
)

df_08_financial = (

    df_08_financial.loc[

        latest_version_mask_08

    ].copy()
)

duplicate_mask_08 = (

    df_08_financial.duplicated(

        company_keys_08,

        keep=False
    )
)

df_08_filing_conflicts = (

    df_08_financial.loc[

        duplicate_mask_08

    ].copy()
)

df_08_financial = (

    df_08_financial.loc[

        ~duplicate_mask_08

    ].copy()
)


# ============================================================
# 11. VERIFIED TICKER-TO-CVM MAPPING
# ============================================================

mapping_path_08 = (

    INPUT_DIR / "04_asset_cvm_mapping.csv"
)

mapping_columns_08 = [

    "TICKER",

    "CNPJ_NORMALIZED",

    "CVM_CODE"
]

df_08_verified_mapping = pd.DataFrame(

    columns=mapping_columns_08
)

mapping_status_08 = "MAPPING_FILE_UNAVAILABLE"

if mapping_path_08.exists():

    mapping_raw_08 = pd.read_csv(

        mapping_path_08,

        dtype=str,

        encoding="utf-8-sig"
    )

    mapping_raw_08.columns = (

        mapping_raw_08.columns

        .str.strip()

        .str.upper()
    )

    if (

        "CNPJ" in mapping_raw_08.columns

        and "CNPJ_NORMALIZED"

        not in mapping_raw_08.columns
    ):

        mapping_raw_08 = (

            mapping_raw_08.rename(

                columns={

                    "CNPJ": "CNPJ_NORMALIZED"
                }
            )
        )

    required_mapping_columns_08 = {

        "TICKER",

        "CNPJ_NORMALIZED",

        "CVM_CODE",

        "MAPPING_STATUS"
    }

    if required_mapping_columns_08.issubset(

        mapping_raw_08.columns
    ):

        mapping_raw_08["CNPJ_NORMALIZED"] = (

            normalize_cnpj_08(

                mapping_raw_08["CNPJ_NORMALIZED"]
            )
        )

        mapping_raw_08["CVM_CODE"] = (

            normalize_cvm_08(

                mapping_raw_08["CVM_CODE"]
            )
        )

        mapping_raw_08["TICKER"] = (

            mapping_raw_08["TICKER"]

            .astype(str)

            .str.strip()
        )

        verified_status = (

            mapping_raw_08["MAPPING_STATUS"]

            .astype(str)

            .str.strip()

            .str.upper()

            .eq("VERIFIED")
        )

        df_08_verified_mapping = (

            mapping_raw_08.loc[

                verified_status,

                mapping_columns_08

            ].drop_duplicates()
        )

        df_08_verified_mapping = (

            df_08_verified_mapping.loc[

                ~df_08_verified_mapping.duplicated(

                    "TICKER",

                    keep=False
                )
            ]
        )

        if isinstance(

            source_registry_08,

            pd.DataFrame
        ) and set(company_keys_08).issubset(

            source_registry_08.columns
        ):

            verified_registry_pairs = (

                source_registry_08[

                    company_keys_08

                ].copy()
            )

            verified_registry_pairs[

                "CNPJ_NORMALIZED"

            ] = normalize_cnpj_08(

                verified_registry_pairs[

                    "CNPJ_NORMALIZED"
                ]
            )

            verified_registry_pairs["CVM_CODE"] = (

                normalize_cvm_08(

                    verified_registry_pairs["CVM_CODE"]
                )
            )

            verified_registry_pairs = (

                verified_registry_pairs

                .dropna()

                .drop_duplicates()
            )

            df_08_verified_mapping = (

                df_08_verified_mapping.merge(

                    verified_registry_pairs,

                    on=company_keys_08,

                    how="inner",

                    validate="many_to_one"
                )
            )

            mapping_status_08 = (

                "VERIFIED_REGISTRY_MATCH"
            )

        else:

            df_08_verified_mapping = pd.DataFrame(

                columns=mapping_columns_08
            )

            mapping_status_08 = (

                "REGISTRY_VALIDATION_UNAVAILABLE"
            )

    else:

        mapping_status_08 = (

            "MAPPING_SCHEMA_REVIEW_REQUIRED"
        )

print("\nTICKER-TO-CVM MAPPING")

print(f"Mapping status: {mapping_status_08}")

print(

    f"Verified ticker mappings: "
    f"{len(df_08_verified_mapping):,}"
)


# ============================================================
# 12. MARKET BETA INTEGRATION
# ============================================================

capm_columns_08 = [

    "TICKER",

    "BETA_SELECTED",

    "RISK_FREE_RATE_PCT",

    "FINANCIAL_SECTOR_FLAG"
]

df_08_market_beta = (

    source_capm_08[

        capm_columns_08

    ].copy()
)

df_08_market_beta = (

    df_08_market_beta.loc[

        ~df_08_market_beta[

            "FINANCIAL_SECTOR_FLAG"
        ].fillna(True)

    ].copy()
)

df_08_market_beta["BETA_SELECTED"] = (

    pd.to_numeric(

        df_08_market_beta["BETA_SELECTED"],

        errors="coerce"
    )
)

df_08_market_beta = (

    df_08_market_beta.loc[

        np.isfinite(

            df_08_market_beta["BETA_SELECTED"]
        )

    ].copy()
)

risk_free_values_08 = (

    pd.to_numeric(

        df_08_market_beta["RISK_FREE_RATE_PCT"],

        errors="coerce"

    ).dropna().unique()
)

if len(risk_free_values_08) != 1:

    raise RuntimeError(

        "Risk-free rate is unavailable or inconsistent."
    )

RISK_FREE_RATE_08 = (

    float(risk_free_values_08[0]) / 100
)

if not 0 <= RISK_FREE_RATE_08 < 1:

    raise RuntimeError(

        "Invalid risk-free rate."
    )

# Generic pilot-market beta:
# This is NOT a company-specific beta.
# It is used only for illustrative DCF scenarios.

GENERIC_BETA_08 = float(

    df_08_market_beta[

        "BETA_SELECTED"

    ].median()
)

if not np.isfinite(GENERIC_BETA_08):

    raise RuntimeError(

        "Generic market beta unavailable."
    )

if not df_08_verified_mapping.empty:

    df_08_company_beta = (

        df_08_verified_mapping.merge(

            df_08_market_beta[

                [

                    "TICKER",

                    "BETA_SELECTED"
                ]
            ],

            on="TICKER",

            how="inner",

            validate="one_to_one"
        )
    )

    df_08_company_beta = (

        df_08_company_beta.groupby(

            company_keys_08,

            as_index=False

        ).agg(

            COMPANY_MARKET_BETA=(

                "BETA_SELECTED",

                "median"
            ),

            MAPPED_SHARE_CLASSES=(

                "TICKER",

                "nunique"
            )
        )
    )

    df_08_financial = (

        df_08_financial.merge(

            df_08_company_beta,

            on=company_keys_08,

            how="left",

            validate="one_to_one"
        )
    )

else:

    df_08_financial["COMPANY_MARKET_BETA"] = np.nan

    df_08_financial["MAPPED_SHARE_CLASSES"] = 0

df_08_financial["VALUATION_BETA"] = (

    df_08_financial[

        "COMPANY_MARKET_BETA"

    ].fillna(GENERIC_BETA_08)
)

df_08_financial["BETA_SOURCE"] = np.where(

    df_08_financial[

        "COMPANY_MARKET_BETA"

    ].notna(),

    "VERIFIED_TICKER_BETA",

    "GENERIC_PILOT_MARKET_MEDIAN"
)

print("\nCOST OF CAPITAL INPUTS")

print(

    f"Risk-free rate proxy: "
    f"{RISK_FREE_RATE_08:.4%}"
)

print(

    f"Generic pilot beta: "
    f"{GENERIC_BETA_08:.4f}"
)

print(

    "Generic beta valuations are illustrative "
    "and not company-specific market valuations."
)


# ============================================================
# 13. HISTORICAL FINANCIAL RATIOS
# ============================================================

def safe_divide_08(numerator, denominator):

    numerator = pd.to_numeric(

        numerator,

        errors="coerce"
    )

    denominator = pd.to_numeric(

        denominator,

        errors="coerce"
    )

    return (

        numerator.div(

            denominator.where(

                denominator.ne(0)
            )
        )

        .replace(

            [np.inf, -np.inf],

            np.nan
        )
    )


df_08_financial["HISTORICAL_EBIT_MARGIN"] = (

    safe_divide_08(

        df_08_financial["EBIT"],

        df_08_financial["REVENUE"]
    )
)

df_08_financial["HISTORICAL_EBITDA_MARGIN"] = (

    safe_divide_08(

        df_08_financial["EBITDA_PRELIMINARY"],

        df_08_financial["REVENUE"]
    )
)

df_08_financial["HISTORICAL_DA_RATIO"] = (

    safe_divide_08(

        df_08_financial["DA_PRELIMINARY"],

        df_08_financial["REVENUE"]
    )
)

df_08_financial["HISTORICAL_CAPEX_RATIO"] = (

    safe_divide_08(

        df_08_financial["CAPEX_PRELIMINARY"],

        df_08_financial["REVENUE"]
    )
)

df_08_financial["HISTORICAL_NWC_RATIO"] = (

    safe_divide_08(

        df_08_financial[

            "OPERATING_WORKING_CAPITAL_PROXY"
        ],

        df_08_financial["REVENUE"]
    )
)

df_08_financial["HISTORICAL_REVENUE_GROWTH"] = (

    df_08_financial["REVENUE_GROWTH_PCT"]

    / 100
)

df_08_financial["INITIAL_FORECAST_GROWTH"] = (

    df_08_financial[

        "HISTORICAL_REVENUE_GROWTH"

    ].clip(

        lower=MIN_HISTORICAL_GROWTH,

        upper=MAX_HISTORICAL_GROWTH
    )
)

df_08_financial["GROWTH_CAPPED_FLAG"] = (

    df_08_financial[

        "HISTORICAL_REVENUE_GROWTH"

    ].notna()

    & df_08_financial[

        "HISTORICAL_REVENUE_GROWTH"

    ].ne(

        df_08_financial[

            "INITIAL_FORECAST_GROWTH"
        ]
    )
)


# ============================================================
# 14. VALUATION DATA COVERAGE
# ============================================================

valuation_input_columns_08 = [

    "REVENUE",

    "EBIT",

    "NET_INCOME",

    "TOTAL_EQUITY",

    "NET_DEBT",

    "DA_PRELIMINARY",

    "EBITDA_PRELIMINARY",

    "CAPEX_PRELIMINARY",

    "OPERATING_WORKING_CAPITAL_PROXY",

    "CHANGE_OPERATING_WC_PROXY",

    "FCFF_SCENARIO",

    "HISTORICAL_REVENUE_GROWTH",

    "COMPANY_MARKET_BETA"
]

coverage_records_08 = []

for column in valuation_input_columns_08:

    available = int(

        df_08_financial[column].notna().sum()
    )

    total = len(df_08_financial)

    coverage_records_08.append({

        "INPUT": column,

        "AVAILABLE": available,

        "MISSING": total - available,

        "COVERAGE_PCT":

            available / total * 100

            if total else np.nan
    })

df_08_data_coverage = pd.DataFrame(

    coverage_records_08
)

print("\nVALUATION DATA COVERAGE")

print(

    df_08_data_coverage.to_string(

        index=False
    )
)


# ============================================================
# 15. DCF ELIGIBILITY GATES
# ============================================================

eligibility_conditions_08 = {

    "VALID_COMPANY_IDENTIFIER":

        df_08_financial[

            "CNPJ_NORMALIZED"

        ].notna()

        & df_08_financial[

            "CVM_CODE"

        ].notna(),

    "DECEMBER_FISCAL_YEAR_END":

        df_08_financial[

            "PERIOD_END"

        ].dt.month.eq(12)

        & df_08_financial[

            "PERIOD_END"

        ].dt.day.eq(31),

    "POSITIVE_REVENUE":

        df_08_financial["REVENUE"].gt(0),

    "EBIT_AVAILABLE":

        df_08_financial["EBIT"].notna(),

    "DA_AVAILABLE":

        df_08_financial[

            "DA_PRELIMINARY"

        ].ge(0),

    "CAPEX_AVAILABLE":

        df_08_financial[

            "CAPEX_PRELIMINARY"

        ].ge(0),

    "WORKING_CAPITAL_AVAILABLE":

        df_08_financial[

            "OPERATING_WORKING_CAPITAL_PROXY"

        ].notna(),

    "HISTORICAL_FCFF_AVAILABLE":

        df_08_financial[

            "FCFF_SCENARIO"

        ].notna(),

    "HISTORICAL_GROWTH_AVAILABLE":

        df_08_financial[

            "HISTORICAL_REVENUE_GROWTH"

        ].notna(),

    "BETA_AVAILABLE":

        df_08_financial[

            "VALUATION_BETA"

        ].notna()
}

for gate, condition in (

    eligibility_conditions_08.items()
):

    df_08_financial[gate] = (

        condition.fillna(False)
    )

gate_columns_08 = list(

    eligibility_conditions_08.keys()
)

df_08_financial["DCF_ELIGIBLE"] = (

    df_08_financial[

        gate_columns_08

    ].all(axis=1)
)

df_08_financial["FAILED_GATES"] = (

    df_08_financial[

        gate_columns_08

    ].apply(

        lambda row: "; ".join(

            row.index[~row].tolist()
        ),

        axis=1
    )
)

df_08_eligibility = (

    df_08_financial[

        company_keys_08

        + [

            "COMPANY_NAME",

            "COMPANY_LABEL",

            "CVM_SECTOR",

            "DCF_ELIGIBLE",

            "FAILED_GATES",

            "BETA_SOURCE"
        ]

        + gate_columns_08

    ].copy()
)

df_08_eligible = (

    df_08_financial.loc[

        df_08_financial["DCF_ELIGIBLE"]

    ].copy()
)

df_08_ineligible = (

    df_08_financial.loc[

        ~df_08_financial["DCF_ELIGIBLE"]

    ].copy()
)

df_08_gate_summary = pd.DataFrame([

    {

        "GATE": gate,

        "PASSED":

            int(df_08_financial[gate].sum()),

        "FAILED":

            int((~df_08_financial[gate]).sum())
    }

    for gate in gate_columns_08
])

print("\nDCF ELIGIBILITY")

print(

    f"Financial companies: "
    f"{len(df_08_financial):,}"
)

print(

    f"Eligible companies: "
    f"{len(df_08_eligible):,}"
)

print(

    f"Ineligible companies: "
    f"{len(df_08_ineligible):,}"
)

print(

    df_08_gate_summary.to_string(

        index=False
    )
)


# ============================================================
# 16. SCENARIO PARAMETER INVENTORY
# ============================================================

df_08_scenario_parameters = (

    pd.DataFrame(

        SCENARIOS_08

    ).T.reset_index()

    .rename(

        columns={"index": "SCENARIO"}
    )
)

df_08_scenario_parameters["TAX_RATE"] = (

    TAX_RATE_SCENARIO
)

df_08_scenario_parameters["DEBT_WEIGHT"] = (

    BASE_DEBT_WEIGHT
)

df_08_scenario_parameters["EQUITY_WEIGHT"] = (

    1 - BASE_DEBT_WEIGHT
)

df_08_scenario_parameters["RISK_FREE_RATE"] = (

    RISK_FREE_RATE_08
)

df_08_scenario_parameters["STATUS"] = (

    "DETERMINISTIC_ASSUMPTIONS"
)


# ============================================================
# 17. SCENARIO WACC FUNCTION
# ============================================================

def calculate_wacc_08(beta, scenario):

    parameters = SCENARIOS_08[scenario]

    cost_of_equity = (

        RISK_FREE_RATE_08

        + beta * parameters["ERP"]
    )

    cost_of_debt = (

        RISK_FREE_RATE_08

        + parameters["CREDIT_SPREAD"]
    )

    after_tax_debt = (

        cost_of_debt

        * (1 - TAX_RATE_SCENARIO)
    )

    wacc = (

        cost_of_equity

        * (1 - BASE_DEBT_WEIGHT)

        + after_tax_debt

        * BASE_DEBT_WEIGHT
    )

    return {

        "COST_OF_EQUITY": cost_of_equity,

        "COST_OF_DEBT": cost_of_debt,

        "AFTER_TAX_COST_OF_DEBT": after_tax_debt,

        "WACC": wacc
    }


# ============================================================
# 18. HISTORICAL FINANCIAL BASE
# ============================================================

historical_records_08 = []

for _, company in df_08_eligible.iterrows():

    historical_growth = company[

        "HISTORICAL_REVENUE_GROWTH"
    ]

    prior_revenue = np.nan

    if historical_growth > -1:

        prior_revenue = (

            company["REVENUE"]

            / (1 + historical_growth)
        )

    common_metadata = {

        "CNPJ_NORMALIZED":

            company["CNPJ_NORMALIZED"],

        "CVM_CODE":

            company["CVM_CODE"],

        "COMPANY_NAME":

            company["COMPANY_NAME"],

        "COMPANY_LABEL":

            company["COMPANY_LABEL"],

        "CVM_SECTOR":

            company["CVM_SECTOR"]
    }

    historical_records_08.append({

        **common_metadata,

        "YEAR": 2024,

        "PERIOD_STATUS":

            "HISTORICAL_RECONSTRUCTED_REVENUE",

        "REVENUE": prior_revenue,

        "EBIT": np.nan,

        "EBITDA": np.nan,

        "DA": np.nan,

        "CAPEX": np.nan,

        "OPERATING_NWC": np.nan,

        "FCFF": np.nan
    })

    historical_records_08.append({

        **common_metadata,

        "YEAR": 2025,

        "PERIOD_STATUS":

            "HISTORICAL_PRELIMINARY",

        "REVENUE":

            company["REVENUE"],

        "EBIT":

            company["EBIT"],

        "EBITDA":

            company["EBITDA_PRELIMINARY"],

        "DA":

            company["DA_PRELIMINARY"],

        "CAPEX":

            company["CAPEX_PRELIMINARY"],

        "OPERATING_NWC":

            company[

                "OPERATING_WORKING_CAPITAL_PROXY"
            ],

        "FCFF":

            company["FCFF_SCENARIO"]
    })

historical_columns_08 = (

    company_keys_08

    + [

        "COMPANY_NAME",

        "COMPANY_LABEL",

        "CVM_SECTOR",

        "YEAR",

        "PERIOD_STATUS",

        "REVENUE",

        "EBIT",

        "EBITDA",

        "DA",

        "CAPEX",

        "OPERATING_NWC",

        "FCFF"
    ]
)

df_08_historical = pd.DataFrame(

    historical_records_08,

    columns=historical_columns_08
)


# ============================================================
# 19. FINANCIAL FORECAST ENGINE
# ============================================================

forecast_records_08 = []

forecast_errors_08 = []

for _, company in df_08_eligible.iterrows():

    for scenario, parameters in (

        SCENARIOS_08.items()
    ):

        try:

            company_forecast = []

            previous_revenue = float(

                company["REVENUE"]
            )

            previous_nwc = float(

                company[

                    "OPERATING_WORKING_CAPITAL_PROXY"
                ]
            )

            historical_ebit_margin = float(

                company["HISTORICAL_EBIT_MARGIN"]
            )

            historical_da_ratio = float(

                company["HISTORICAL_DA_RATIO"]
            )

            historical_capex_ratio = float(

                company["HISTORICAL_CAPEX_RATIO"]
            )

            historical_nwc_ratio = float(

                company["HISTORICAL_NWC_RATIO"]
            )

            initial_growth = float(

                company["INITIAL_FORECAST_GROWTH"]
            )

            beta = float(

                company["VALUATION_BETA"]
            )

            cost_of_capital = (

                calculate_wacc_08(

                    beta,

                    scenario
                )
            )

            wacc = cost_of_capital["WACC"]

            terminal_growth = parameters[

                "TERMINAL_GROWTH"
            ]

            if (

                wacc <= 0

                or wacc - terminal_growth

                < MIN_WACC_TERMINAL_SPREAD
            ):

                raise ValueError(

                    "Invalid WACC and terminal "
                    "growth relationship."
                )

            for year in FORECAST_YEARS:

                # Convergence from historical growth
                # towards long-term scenario growth.

                convergence_weight = (

                    year - TRANSITION_YEAR + 1

                ) / len(FORECAST_YEARS)

                revenue_growth = (

                    initial_growth

                    * (1 - convergence_weight)

                    + parameters[

                        "TARGET_REVENUE_GROWTH"

                    ] * convergence_weight
                )

                revenue = (

                    previous_revenue

                    * (1 + revenue_growth)
                )

                ebit_margin = (

                    historical_ebit_margin

                    + parameters[

                        "EBIT_MARGIN_ADJUSTMENT"

                    ] * convergence_weight
                )

                ebit = revenue * ebit_margin

                da = (

                    revenue

                    * historical_da_ratio
                )

                ebitda = ebit + da

                capex_ratio = (

                    historical_capex_ratio

                    * parameters["CAPEX_MULTIPLIER"]
                )

                capex = revenue * capex_ratio

                # Preserve the sign of negative
                # operating working capital.

                nwc_ratio = (

                    historical_nwc_ratio

                    + abs(historical_nwc_ratio)

                    * (

                        parameters["NWC_MULTIPLIER"]

                        - 1
                    )
                )

                operating_nwc = (

                    revenue * nwc_ratio
                )

                delta_nwc = (

                    operating_nwc

                    - previous_nwc
                )

                # No immediate tax benefit is assumed
                # when operating profit is negative.

                operating_tax = (

                    max(ebit, 0)

                    * TAX_RATE_SCENARIO
                )

                nopat = (

                    ebit - operating_tax
                )

                fcff = (

                    nopat

                    + da

                    - capex

                    - delta_nwc
                )

                discount_period = (

                    year - TRANSITION_YEAR
                )

                if year == TRANSITION_YEAR:

                    discount_factor = np.nan

                    discounted_fcff = np.nan

                    period_status = (

                        "ESTIMATED_TRANSITION_YEAR"
                    )

                else:

                    discount_factor = (

                        1 / (

                            (1 + wacc)

                            ** discount_period
                        )
                    )

                    discounted_fcff = (

                        fcff * discount_factor
                    )

                    period_status = (

                        "FORECAST"
                    )

                company_forecast.append({

                    "CNPJ_NORMALIZED":

                        company["CNPJ_NORMALIZED"],

                    "CVM_CODE":

                        company["CVM_CODE"],

                    "COMPANY_NAME":

                        company["COMPANY_NAME"],

                    "COMPANY_LABEL":

                        company["COMPANY_LABEL"],

                    "CVM_SECTOR":

                        company["CVM_SECTOR"],

                    "SCENARIO": scenario,

                    "YEAR": year,

                    "PERIOD_STATUS":

                        period_status,

                    "REVENUE": revenue,

                    "REVENUE_GROWTH_PCT":

                        revenue_growth * 100,

                    "EBIT_MARGIN_PCT":

                        ebit_margin * 100,

                    "EBIT": ebit,

                    "DA": da,

                    "EBITDA": ebitda,

                    "EBITDA_MARGIN_PCT":

                        ebitda / revenue * 100,

                    "CAPEX": capex,

                    "CAPEX_TO_REVENUE_PCT":

                        capex_ratio * 100,

                    "OPERATING_NWC":

                        operating_nwc,

                    "CHANGE_OPERATING_NWC":

                        delta_nwc,

                    "OPERATING_TAX":

                        operating_tax,

                    "NOPAT": nopat,

                    "FCFF": fcff,

                    "FCFF_MARGIN_PCT":

                        fcff / revenue * 100,

                    "BETA": beta,

                    "BETA_SOURCE":

                        company["BETA_SOURCE"],

                    "COST_OF_EQUITY_PCT":

                        cost_of_capital[

                            "COST_OF_EQUITY"

                        ] * 100,

                    "COST_OF_DEBT_PCT":

                        cost_of_capital[

                            "COST_OF_DEBT"

                        ] * 100,

                    "WACC_PCT":

                        wacc * 100,

                    "TERMINAL_GROWTH_PCT":

                        terminal_growth * 100,

                    "DISCOUNT_PERIOD":

                        discount_period,

                    "DISCOUNT_FACTOR":

                        discount_factor,

                    "DISCOUNTED_FCFF":

                        discounted_fcff,

                    "VALUATION_DATE":

                        VALUATION_DATE,

                    "FORECAST_METHOD":

                        "DETERMINISTIC_SCENARIO",

                    "ML_FORECAST": False
                })

                previous_revenue = revenue

                previous_nwc = operating_nwc

            forecast_records_08.extend(

                company_forecast
            )

        except Exception as error:

            forecast_errors_08.append({

                "CNPJ_NORMALIZED":

                    company["CNPJ_NORMALIZED"],

                "CVM_CODE":

                    company["CVM_CODE"],

                "SCENARIO": scenario,

                "ERROR": str(error)
            })

forecast_columns_08 = (

    company_keys_08

    + [

        "COMPANY_NAME",

        "COMPANY_LABEL",

        "CVM_SECTOR",

        "SCENARIO",

        "YEAR",

        "PERIOD_STATUS",

        "REVENUE",

        "REVENUE_GROWTH_PCT",

        "EBIT_MARGIN_PCT",

        "EBIT",

        "DA",

        "EBITDA",

        "EBITDA_MARGIN_PCT",

        "CAPEX",

        "CAPEX_TO_REVENUE_PCT",

        "OPERATING_NWC",

        "CHANGE_OPERATING_NWC",

        "OPERATING_TAX",

        "NOPAT",

        "FCFF",

        "FCFF_MARGIN_PCT",

        "BETA",

        "BETA_SOURCE",

        "COST_OF_EQUITY_PCT",

        "COST_OF_DEBT_PCT",

        "WACC_PCT",

        "TERMINAL_GROWTH_PCT",

        "DISCOUNT_PERIOD",

        "DISCOUNT_FACTOR",

        "DISCOUNTED_FCFF",

        "VALUATION_DATE",

        "FORECAST_METHOD",

        "ML_FORECAST"
    ]
)

df_08_forecast = pd.DataFrame(

    forecast_records_08,

    columns=forecast_columns_08
)

df_08_forecast_errors = pd.DataFrame(

    forecast_errors_08,

    columns=[

        "CNPJ_NORMALIZED",

        "CVM_CODE",

        "SCENARIO",

        "ERROR"
    ]
)

print("\nFORECAST ENGINE")

print(

    f"Forecast observations: "
    f"{len(df_08_forecast):,}"
)

print(

    f"Forecast errors: "
    f"{len(df_08_forecast_errors):,}"
)


# ============================================================
# 20. TERMINAL CASH FLOW NORMALIZATION
# ============================================================

def terminal_fcff_08(final_row, terminal_growth):

    final_revenue = float(

        final_row["REVENUE"]
    )

    terminal_revenue = (

        final_revenue

        * (1 + terminal_growth)
    )

    ebit_margin = (

        final_row["EBIT_MARGIN_PCT"]

        / 100
    )

    terminal_ebit = (

        terminal_revenue

        * ebit_margin
    )

    terminal_tax = (

        max(terminal_ebit, 0)

        * TAX_RATE_SCENARIO
    )

    terminal_nopat = (

        terminal_ebit

        - terminal_tax
    )

    da_ratio = (

        final_row["DA"]

        / final_revenue
    )

    capex_ratio = (

        final_row["CAPEX"]

        / final_revenue
    )

    nwc_ratio = (

        final_row["OPERATING_NWC"]

        / final_revenue
    )

    terminal_da = (

        terminal_revenue

        * da_ratio
    )

    terminal_capex = (

        terminal_revenue

        * capex_ratio
    )

    terminal_nwc = (

        terminal_revenue

        * nwc_ratio
    )

    terminal_delta_nwc = (

        terminal_nwc

        - final_row["OPERATING_NWC"]
    )

    terminal_fcff = (

        terminal_nopat

        + terminal_da

        - terminal_capex

        - terminal_delta_nwc
    )

    return {

        "TERMINAL_REVENUE":

            terminal_revenue,

        "TERMINAL_NOPAT":

            terminal_nopat,

        "TERMINAL_DA":

            terminal_da,

        "TERMINAL_CAPEX":

            terminal_capex,

        "TERMINAL_DELTA_NWC":

            terminal_delta_nwc,

        "TERMINAL_FCFF":

            terminal_fcff
    }


# ============================================================
# 21. DISCOUNTED CASH FLOW ENGINE
# ============================================================

valuation_records_08 = []

valuation_errors_08 = []

forecast_group_keys_08 = (

    company_keys_08

    + ["SCENARIO"]
)

financial_lookup_08 = (

    df_08_eligible.set_index(

        company_keys_08
    )
)

for group_key, group in (

    df_08_forecast.groupby(

        forecast_group_keys_08
    )
):

    cnpj, cvm_code, scenario = group_key

    try:

        group = group.sort_values("YEAR")

        discounted_periods = (

            group.loc[

                group["YEAR"].between(

                    FORECAST_START_YEAR,

                    FORECAST_END_YEAR
                )
            ]
        )

        if len(discounted_periods) != 5:

            raise ValueError(

                "Incomplete five-year forecast."
            )

        final_row = discounted_periods.iloc[-1]

        wacc = (

            final_row["WACC_PCT"]

            / 100
        )

        terminal_growth = (

            final_row["TERMINAL_GROWTH_PCT"]

            / 100
        )

        terminal_components = (

            terminal_fcff_08(

                final_row,

                terminal_growth
            )
        )

        terminal_fcff = terminal_components[

            "TERMINAL_FCFF"
        ]

        if terminal_fcff <= 0:

            raise ValueError(

                "Non-positive terminal FCFF. "
                "Positive perpetuity valuation "
                "is not supported."
            )

        if (

            wacc - terminal_growth

            < MIN_WACC_TERMINAL_SPREAD
        ):

            raise ValueError(

                "Insufficient WACC-growth spread."
            )

        terminal_value = (

            terminal_fcff

            / (wacc - terminal_growth)
        )

        terminal_discount_factor = (

            1 / (1 + wacc) ** 5
        )

        pv_terminal_value = (

            terminal_value

            * terminal_discount_factor
        )

        pv_explicit_fcff = (

            discounted_periods[

                "DISCOUNTED_FCFF"

            ].sum(min_count=5)
        )

        enterprise_value = (

            pv_explicit_fcff

            + pv_terminal_value
        )

        company = financial_lookup_08.loc[

            (cnpj, cvm_code)
        ]

        net_debt = company["NET_DEBT"]

        # 2025 debt is not a verified 2026
        # valuation-date debt balance.

        equity_value_proxy = (

            enterprise_value - net_debt

            if pd.notna(net_debt)

            else np.nan
        )

        terminal_value_share = (

            pv_terminal_value

            / enterprise_value * 100

            if enterprise_value > 0

            else np.nan
        )

        if not np.isfinite(enterprise_value):

            raise ValueError(

                "Non-finite enterprise value."
            )

        valuation_records_08.append({

            "CNPJ_NORMALIZED": cnpj,

            "CVM_CODE": cvm_code,

            "COMPANY_NAME":

                company["COMPANY_NAME"],

            "COMPANY_LABEL":

                company["COMPANY_LABEL"],

            "CVM_SECTOR":

                company["CVM_SECTOR"],

            "SCENARIO": scenario,

            "VALUATION_DATE":

                VALUATION_DATE,

            "BETA":

                company["VALUATION_BETA"],

            "BETA_SOURCE":

                company["BETA_SOURCE"],

            "WACC_PCT":

                wacc * 100,

            "TERMINAL_GROWTH_PCT":

                terminal_growth * 100,

            "WACC_GROWTH_SPREAD_PP":

                (wacc - terminal_growth) * 100,

            "PV_EXPLICIT_FCFF":

                pv_explicit_fcff,

            **terminal_components,

            "TERMINAL_VALUE":

                terminal_value,

            "PV_TERMINAL_VALUE":

                pv_terminal_value,

            "ENTERPRISE_VALUE":

                enterprise_value,

            "HISTORICAL_NET_DEBT":

                net_debt,

            "NET_DEBT_REFERENCE_DATE":

                company["PERIOD_END"],

            "EQUITY_VALUE_PROXY":

                equity_value_proxy,

            "TERMINAL_VALUE_SHARE_PCT":

                terminal_value_share,

            "TERMINAL_VALUE_DEPENDENCE_FLAG":

                bool(

                    pd.notna(terminal_value_share)

                    and terminal_value_share > 80
                ),

            "NEGATIVE_EQUITY_VALUE_FLAG":

                bool(

                    pd.notna(equity_value_proxy)

                    and equity_value_proxy < 0
                ),

            "ENTERPRISE_VALUE_POSITIVE":

                enterprise_value > 0,

            "VALUATION_STATUS":

                "ILLUSTRATIVE_DCF_SCENARIO",

            "PRODUCTION_READY": False,

            "POINT_IN_TIME_READY": False,

            "ML_READY": False
        })

    except Exception as error:

        valuation_errors_08.append({

            "CNPJ_NORMALIZED": cnpj,

            "CVM_CODE": cvm_code,

            "SCENARIO": scenario,

            "ERROR": str(error)
        })

valuation_columns_08 = (

    company_keys_08

    + [

        "COMPANY_NAME",

        "COMPANY_LABEL",

        "CVM_SECTOR",

        "SCENARIO",

        "VALUATION_DATE",

        "BETA",

        "BETA_SOURCE",

        "WACC_PCT",

        "TERMINAL_GROWTH_PCT",

        "WACC_GROWTH_SPREAD_PP",

        "PV_EXPLICIT_FCFF",

        "TERMINAL_REVENUE",

        "TERMINAL_NOPAT",

        "TERMINAL_DA",

        "TERMINAL_CAPEX",

        "TERMINAL_DELTA_NWC",

        "TERMINAL_FCFF",

        "TERMINAL_VALUE",

        "PV_TERMINAL_VALUE",

        "ENTERPRISE_VALUE",

        "HISTORICAL_NET_DEBT",

        "NET_DEBT_REFERENCE_DATE",

        "EQUITY_VALUE_PROXY",

        "TERMINAL_VALUE_SHARE_PCT",

        "TERMINAL_VALUE_DEPENDENCE_FLAG",

        "NEGATIVE_EQUITY_VALUE_FLAG",

        "ENTERPRISE_VALUE_POSITIVE",

        "VALUATION_STATUS",

        "PRODUCTION_READY",

        "POINT_IN_TIME_READY",

        "ML_READY"
    ]
)

df_08_valuation = pd.DataFrame(

    valuation_records_08,

    columns=valuation_columns_08
)

df_08_valuation_errors = pd.DataFrame(

    valuation_errors_08,

    columns=[

        "CNPJ_NORMALIZED",

        "CVM_CODE",

        "SCENARIO",

        "ERROR"
    ]
)

df_08_valuation_base = (

    df_08_valuation.loc[

        df_08_valuation["SCENARIO"].eq("BASE")

    ].copy()
)

print("\nDCF VALUATION RESULTS")

print(

    f"Valuation scenarios completed: "
    f"{len(df_08_valuation):,}"
)

print(

    f"Base valuations completed: "
    f"{len(df_08_valuation_base):,}"
)

print(

    f"Valuation exclusions: "
    f"{len(df_08_valuation_errors):,}"
)


# ============================================================
# 22. MARKET VALUATION READINESS
# ============================================================

# Market capitalization requires:
#   Verified company mapping
#   All relevant share classes
#   Shares outstanding by class
#   Unadjusted closing market prices
#   Consistent valuation dates
#
# These inputs are not assumed or fabricated.

df_08_market_valuation = (

    df_08_valuation_base[

        company_keys_08

        + [

            "COMPANY_NAME",

            "COMPANY_LABEL",

            "ENTERPRISE_VALUE",

            "EQUITY_VALUE_PROXY"
        ]

    ].copy()
)

unavailable_market_metrics_08 = [

    "MARKET_CAPITALIZATION",

    "SHARES_OUTSTANDING",

    "MARKET_PRICE",

    "FAIR_VALUE_PER_SHARE",

    "UPSIDE_DOWNSIDE_PCT",

    "MARKET_EV_TO_EBITDA",

    "MARKET_PE_RATIO",

    "MARKET_PB_RATIO",

    "REVERSE_DCF_IMPLIED_GROWTH"
]

for column in unavailable_market_metrics_08:

    df_08_market_valuation[column] = np.nan

df_08_market_valuation["STATUS"] = (

    "VERIFIED_MARKET_CAPITAL_STRUCTURE_REQUIRED"
)


# ============================================================
# 23. SCENARIO COMPARISON
# ============================================================

if not df_08_valuation.empty:

    df_08_scenario_comparison = (

        df_08_valuation.pivot(

            index=company_keys_08,

            columns="SCENARIO",

            values="ENTERPRISE_VALUE"
        )

        .reset_index()
    )

    for scenario in SCENARIOS_08:

        if scenario not in (

            df_08_scenario_comparison.columns
        ):

            df_08_scenario_comparison[scenario] = (

                np.nan
            )

    df_08_scenario_comparison = (

        df_08_scenario_comparison.merge(

            df_08_eligible[

                company_keys_08

                + [

                    "COMPANY_NAME",

                    "COMPANY_LABEL",

                    "CVM_SECTOR"
                ]
            ],

            on=company_keys_08,

            how="left",

            validate="one_to_one"
        )
    )

    df_08_scenario_comparison[

        "COMPLETE_SCENARIO_SET"

    ] = (

        df_08_scenario_comparison[

            ["BEAR", "BASE", "BULL"]

        ].notna().all(axis=1)
    )

    df_08_scenario_comparison[

        "SCENARIO_RANGE"

    ] = (

        df_08_scenario_comparison[

            ["BEAR", "BASE", "BULL"]

        ].max(axis=1, skipna=False)

        - df_08_scenario_comparison[

            ["BEAR", "BASE", "BULL"]

        ].min(axis=1, skipna=False)
    )

    df_08_scenario_comparison[

        "EXPECTED_SCENARIO_ORDER"

    ] = (

        df_08_scenario_comparison["BEAR"]

        .le(df_08_scenario_comparison["BASE"])

        & df_08_scenario_comparison["BASE"]

        .le(df_08_scenario_comparison["BULL"])
    )

else:

    df_08_scenario_comparison = pd.DataFrame(

        columns=company_keys_08

        + [

            "COMPANY_NAME",

            "COMPANY_LABEL",

            "CVM_SECTOR",

            "BEAR",

            "BASE",

            "BULL",

            "COMPLETE_SCENARIO_SET",

            "SCENARIO_RANGE",

            "EXPECTED_SCENARIO_ORDER"
        ]
    )


# ============================================================
# 24. WACC AND TERMINAL GROWTH SENSITIVITY
# ============================================================

sensitivity_records_08 = []

base_forecast_08 = (

    df_08_forecast.loc[

        df_08_forecast["SCENARIO"].eq("BASE")

        & df_08_forecast["YEAR"].between(

            FORECAST_START_YEAR,

            FORECAST_END_YEAR
        )
    ]
)

base_valuation_lookup_08 = (

    df_08_valuation_base.set_index(

        company_keys_08
    )
)

for group_key, group in (

    base_forecast_08.groupby(

        company_keys_08
    )
):

    if group_key not in (

        base_valuation_lookup_08.index
    ):

        continue

    group = group.sort_values("YEAR")

    if len(group) != 5:

        continue

    final_row = group.iloc[-1]

    base_wacc = (

        final_row["WACC_PCT"] / 100
    )

    base_ev = (

        base_valuation_lookup_08.loc[

            group_key,

            "ENTERPRISE_VALUE"
        ]
    )

    fcff_values = (

        group["FCFF"].to_numpy(

            dtype=float
        )
    )

    periods = np.arange(1, 6)

    for offset in WACC_SENSITIVITY_OFFSETS:

        sensitivity_wacc = (

            base_wacc + offset
        )

        for terminal_growth in (

            TERMINAL_GROWTH_GRID
        ):

            if (

                sensitivity_wacc <= 0

                or sensitivity_wacc

                - terminal_growth

                < MIN_WACC_TERMINAL_SPREAD
            ):

                continue

            terminal_components = (

                terminal_fcff_08(

                    final_row,

                    terminal_growth
                )
            )

            terminal_fcff = terminal_components[

                "TERMINAL_FCFF"
            ]

            if terminal_fcff <= 0:

                continue

            pv_fcff = np.sum(

                fcff_values

                / (

                    (1 + sensitivity_wacc)

                    ** periods
                )
            )

            terminal_value = (

                terminal_fcff

                / (

                    sensitivity_wacc

                    - terminal_growth
                )
            )

            pv_terminal = (

                terminal_value

                / (1 + sensitivity_wacc) ** 5
            )

            sensitivity_ev = (

                pv_fcff + pv_terminal
            )

            ev_change_pct = (

                (

                    sensitivity_ev

                    / base_ev - 1

                ) * 100

                if base_ev > 0

                else np.nan
            )

            sensitivity_records_08.append({

                "CNPJ_NORMALIZED":

                    group_key[0],

                "CVM_CODE":

                    group_key[1],

                "COMPANY_LABEL":

                    final_row["COMPANY_LABEL"],

                "BASE_WACC_PCT":

                    base_wacc * 100,

                "WACC_OFFSET_PP":

                    round(offset * 100, 4),

                "WACC_PCT":

                    sensitivity_wacc * 100,

                "TERMINAL_GROWTH_PCT":

                    terminal_growth * 100,

                "ENTERPRISE_VALUE":

                    sensitivity_ev,

                "BASE_ENTERPRISE_VALUE":

                    base_ev,

                "EV_CHANGE_PCT":

                    ev_change_pct
            })

df_08_sensitivity = pd.DataFrame(

    sensitivity_records_08,

    columns=company_keys_08

    + [

        "COMPANY_LABEL",

        "BASE_WACC_PCT",

        "WACC_OFFSET_PP",

        "WACC_PCT",

        "TERMINAL_GROWTH_PCT",

        "ENTERPRISE_VALUE",

        "BASE_ENTERPRISE_VALUE",

        "EV_CHANGE_PCT"
    ]
)

if not df_08_sensitivity.empty:

    df_08_sensitivity_matrix = (

        df_08_sensitivity.groupby(

            [

                "WACC_OFFSET_PP",

                "TERMINAL_GROWTH_PCT"
            ]

        )["EV_CHANGE_PCT"]

        .median()

        .unstack(

            "TERMINAL_GROWTH_PCT"
        )
    )

    df_08_sensitivity_counts = (

        df_08_sensitivity.groupby(

            [

                "WACC_OFFSET_PP",

                "TERMINAL_GROWTH_PCT"
            ]

        )["EV_CHANGE_PCT"]

        .count()

        .unstack(

            "TERMINAL_GROWTH_PCT"
        )
    )

else:

    df_08_sensitivity_matrix = pd.DataFrame()

    df_08_sensitivity_counts = pd.DataFrame()


# ============================================================
# 25. IMPLIED DCF VALUATION MULTIPLES
# ============================================================

# These multiples use modeled DCF enterprise value.
# They are NOT observed market trading multiples.

df_08_implied_multiples = (

    df_08_valuation_base.merge(

        df_08_eligible[

            company_keys_08

            + [

                "REVENUE",

                "EBITDA_PRELIMINARY",

                "EBIT",

                "NET_INCOME",

                "TOTAL_EQUITY"
            ]
        ],

        on=company_keys_08,

        how="left",

        validate="one_to_one"
    )
)

df_08_implied_multiples[

    "DCF_EV_TO_HISTORICAL_EBITDA"

] = safe_divide_08(

    df_08_implied_multiples["ENTERPRISE_VALUE"],

    df_08_implied_multiples[

        "EBITDA_PRELIMINARY"

    ].where(

        df_08_implied_multiples[

            "EBITDA_PRELIMINARY"

        ].gt(0)
    )
)

df_08_implied_multiples[

    "DCF_EV_TO_HISTORICAL_REVENUE"

] = safe_divide_08(

    df_08_implied_multiples["ENTERPRISE_VALUE"],

    df_08_implied_multiples[

        "REVENUE"

    ].where(

        df_08_implied_multiples["REVENUE"].gt(0)
    )
)

df_08_implied_multiples[

    "DCF_EQUITY_TO_HISTORICAL_EARNINGS"

] = safe_divide_08(

    df_08_implied_multiples["EQUITY_VALUE_PROXY"],

    df_08_implied_multiples[

        "NET_INCOME"

    ].where(

        df_08_implied_multiples["NET_INCOME"].gt(0)
    )
)

df_08_implied_multiples[

    "DCF_EQUITY_TO_HISTORICAL_BOOK"

] = safe_divide_08(

    df_08_implied_multiples["EQUITY_VALUE_PROXY"],

    df_08_implied_multiples[

        "TOTAL_EQUITY"

    ].where(

        df_08_implied_multiples["TOTAL_EQUITY"].gt(0)
    )
)

df_08_implied_multiples["MULTIPLE_STATUS"] = (

    "DCF_IMPLIED_NOT_MARKET_TRADING_MULTIPLE"
)


# ============================================================
# 26. SECTOR VALUATION ANALYTICS
# ============================================================

df_08_sector_valuation = (

    df_08_implied_multiples.groupby(

        "CVM_SECTOR",

        dropna=False

    ).agg(

        COMPANIES=(

            "CNPJ_NORMALIZED",

            "nunique"
        ),

        MEDIAN_ENTERPRISE_VALUE=(

            "ENTERPRISE_VALUE",

            "median"
        ),

        MEDIAN_EQUITY_VALUE_PROXY=(

            "EQUITY_VALUE_PROXY",

            "median"
        ),

        MEDIAN_WACC_PCT=(

            "WACC_PCT",

            "median"
        ),

        MEDIAN_DCF_EV_EBITDA=(

            "DCF_EV_TO_HISTORICAL_EBITDA",

            "median"
        ),

        MEDIAN_TERMINAL_VALUE_SHARE_PCT=(

            "TERMINAL_VALUE_SHARE_PCT",

            "median"
        )

    ).reset_index()
)

df_08_sector_valuation["SECTOR_STATUS"] = (

    np.where(

        df_08_sector_valuation["COMPANIES"].ge(3),

        "PILOT_MULTIPLE_COMPANIES",

        "INSUFFICIENT_SECTOR_REPRESENTATIVENESS"
    )
)


# ============================================================
# 27. FORECAST AGGREGATION
# ============================================================

forecast_metrics_08 = [

    "REVENUE",

    "EBITDA",

    "EBIT",

    "NOPAT",

    "DA",

    "CAPEX",

    "OPERATING_NWC",

    "CHANGE_OPERATING_NWC",

    "FCFF",

    "DISCOUNTED_FCFF"
]

# Use a common company cohort across all scenarios
# to prevent changing sample composition.

if not df_08_forecast.empty:

    complete_forecast_counts_08 = (

        df_08_forecast.groupby(

            company_keys_08

        ).size()
    )

    complete_forecast_companies_08 = (

        complete_forecast_counts_08.loc[

            complete_forecast_counts_08.eq(

                len(FORECAST_YEARS)

                * len(SCENARIOS_08)
            )
        ]

        .reset_index()[company_keys_08]
    )

    df_08_forecast_comparable = (

        df_08_forecast.merge(

            complete_forecast_companies_08,

            on=company_keys_08,

            how="inner",

            validate="many_to_one"
        )
    )

else:

    df_08_forecast_comparable = (

        df_08_forecast.copy()
    )

df_08_forecast_summary = (

    df_08_forecast_comparable.groupby(

        [

            "SCENARIO",

            "YEAR"
        ]

    )[forecast_metrics_08]

    .sum(min_count=1)

    .reset_index()
)

df_08_forecast_summary["EBIT_MARGIN_PCT"] = (

    safe_divide_08(

        df_08_forecast_summary["EBIT"],

        df_08_forecast_summary["REVENUE"]

    ) * 100
)

df_08_forecast_summary["EBITDA_MARGIN_PCT"] = (

    safe_divide_08(

        df_08_forecast_summary["EBITDA"],

        df_08_forecast_summary["REVENUE"]

    ) * 100
)

df_08_forecast_summary["FCFF_MARGIN_PCT"] = (

    safe_divide_08(

        df_08_forecast_summary["FCFF"],

        df_08_forecast_summary["REVENUE"]

    ) * 100
)


# ============================================================
# 28. MATHEMATICAL VALIDATION
# ============================================================

validation_records_08 = []


def register_validation_08(name, condition):

    condition = pd.Series(

        condition,

        dtype="boolean"

    ).dropna()

    observations = len(condition)

    passed = int(condition.sum())

    validation_records_08.append({

        "CHECK": name,

        "OBSERVATIONS": observations,

        "PASSED": passed,

        "FAILED": observations - passed,

        "PASS_RATE_PCT":

            passed / observations * 100

            if observations else np.nan,

        "STATUS":

            "NOT_TESTED"

            if observations == 0

            else (

                "PASSED"

                if passed == observations

                else "REVIEW"
            )
    })


register_validation_08(

    "Forecast revenue positive",

    df_08_forecast["REVENUE"].gt(0)
)

register_validation_08(

    "EBITDA equals EBIT plus D&A",

    np.isclose(

        df_08_forecast["EBITDA"],

        df_08_forecast["EBIT"]

        + df_08_forecast["DA"],

        rtol=1e-8,

        atol=0.01
    )
)

register_validation_08(

    "NOPAT equals EBIT minus operating tax",

    np.isclose(

        df_08_forecast["NOPAT"],

        df_08_forecast["EBIT"]

        - df_08_forecast["OPERATING_TAX"],

        rtol=1e-8,

        atol=0.01
    )
)

register_validation_08(

    "FCFF mathematical identity",

    np.isclose(

        df_08_forecast["FCFF"],

        df_08_forecast["NOPAT"]

        + df_08_forecast["DA"]

        - df_08_forecast["CAPEX"]

        - df_08_forecast["CHANGE_OPERATING_NWC"],

        rtol=1e-8,

        atol=0.01
    )
)

register_validation_08(

    "CAPEX non-negative",

    df_08_forecast["CAPEX"].ge(0)
)

register_validation_08(

    "D&A non-negative",

    df_08_forecast["DA"].ge(0)
)

register_validation_08(

    "Transition year not discounted",

    df_08_forecast.loc[

        df_08_forecast["YEAR"].eq(

            TRANSITION_YEAR
        ),

        "DISCOUNTED_FCFF"

    ].isna()
)

discounted_rows_08 = (

    df_08_forecast.loc[

        df_08_forecast["YEAR"].ge(

            FORECAST_START_YEAR
        )
    ]
)

register_validation_08(

    "Discount factor between zero and one",

    discounted_rows_08[

        "DISCOUNT_FACTOR"

    ].between(

        0,

        1,

        inclusive="neither"
    )
)

register_validation_08(

    "Discounted FCFF mathematical identity",

    np.isclose(

        discounted_rows_08["DISCOUNTED_FCFF"],

        discounted_rows_08["FCFF"]

        * discounted_rows_08["DISCOUNT_FACTOR"],

        rtol=1e-8,

        atol=0.01
    )
)

register_validation_08(

    "WACC exceeds terminal growth",

    df_08_valuation["WACC_PCT"].gt(

        df_08_valuation["TERMINAL_GROWTH_PCT"]
    )
)

register_validation_08(

    "Terminal FCFF positive",

    df_08_valuation["TERMINAL_FCFF"].gt(0)
)

register_validation_08(

    "Terminal value mathematical identity",

    np.isclose(

        df_08_valuation["TERMINAL_VALUE"],

        df_08_valuation["TERMINAL_FCFF"]

        / (

            (

                df_08_valuation["WACC_PCT"]

                - df_08_valuation[

                    "TERMINAL_GROWTH_PCT"
                ]

            ) / 100
        ),

        rtol=1e-8,

        atol=0.01
    )
)

register_validation_08(

    "Enterprise value mathematical identity",

    np.isclose(

        df_08_valuation["ENTERPRISE_VALUE"],

        df_08_valuation["PV_EXPLICIT_FCFF"]

        + df_08_valuation["PV_TERMINAL_VALUE"],

        rtol=1e-8,

        atol=0.01
    )
)

equity_validation_08 = (

    df_08_valuation.dropna(

        subset=[

            "HISTORICAL_NET_DEBT",

            "EQUITY_VALUE_PROXY"
        ]
    )
)

register_validation_08(

    "Equity value proxy mathematical identity",

    np.isclose(

        equity_validation_08["EQUITY_VALUE_PROXY"],

        equity_validation_08["ENTERPRISE_VALUE"]

        - equity_validation_08[

            "HISTORICAL_NET_DEBT"
        ],

        rtol=1e-8,

        atol=0.01
    )
)

register_validation_08(

    "Unique forecast company scenario year",

    ~df_08_forecast.duplicated(

        forecast_group_keys_08 + ["YEAR"],

        keep=False
    )
)

register_validation_08(

    "Unique company valuation scenario",

    ~df_08_valuation.duplicated(

        forecast_group_keys_08,

        keep=False
    )
)

register_validation_08(

    "Original source shapes preserved",

    [

        dataframe.shape

        == source_shapes_08[name]

        for name, dataframe in sources_08.items()
    ]
)

df_08_validation = pd.DataFrame(

    validation_records_08
)

print("\n" + "=" * 90)
print("VALUATION MODEL VALIDATION")
print("=" * 90)

print(

    df_08_validation.to_string(

        index=False
    )
)


# ============================================================
# 29. ECONOMIC REVIEW FLAGS
# ============================================================

df_08_economic_review = (

    df_08_valuation[

        company_keys_08

        + [

            "COMPANY_NAME",

            "SCENARIO",

            "BETA_SOURCE",

            "ENTERPRISE_VALUE",

            "EQUITY_VALUE_PROXY",

            "TERMINAL_VALUE_SHARE_PCT",

            "TERMINAL_VALUE_DEPENDENCE_FLAG",

            "NEGATIVE_EQUITY_VALUE_FLAG",

            "ENTERPRISE_VALUE_POSITIVE"
        ]

    ].copy()
)

df_08_economic_review[

    "GENERIC_BETA_FLAG"

] = (

    df_08_economic_review[

        "BETA_SOURCE"

    ].eq(

        "GENERIC_PILOT_MARKET_MEDIAN"
    )
)

df_08_economic_review[

    "STALE_NET_DEBT_FLAG"

] = True

df_08_economic_review[

    "ACCOUNTING_COMPLETENESS_REVIEW"

] = True


# ============================================================
# 30. VALUATION PRODUCTION READINESS
# ============================================================

df_08_readiness = pd.DataFrame([

    (

        "Historical financial statements",

        "AVAILABLE_PRELIMINARY"
    ),

    (

        "Revenue forecast",

        "DETERMINISTIC_SCENARIO"
    ),

    (

        "EBIT forecast",

        "DETERMINISTIC_SCENARIO"
    ),

    (

        "EBITDA forecast",

        "DETERMINISTIC_SCENARIO"
    ),

    (

        "CAPEX forecast",

        "PRELIMINARY_ACCOUNTING_BASE"
    ),

    (

        "Working capital forecast",

        "OPERATING_NWC_PROXY"
    ),

    (

        "FCFF forecast",

        "PRELIMINARY_SCENARIO"
    ),

    (

        "WACC",

        "HYPOTHETICAL_CAPITAL_STRUCTURE"
    ),

    (

        "Terminal growth",

        "SCENARIO_ASSUMPTION"
    ),

    (

        "Enterprise value",

        "ILLUSTRATIVE_DCF"
    ),

    (

        "Equity value",

        "HISTORICAL_NET_DEBT_PROXY"
    ),

    (

        "Company-specific market capitalization",

        "PENDING"
    ),

    (

        "Verified shares outstanding",

        "PENDING"
    ),

    (

        "Fair value per share",

        "NOT_READY"
    ),

    (

        "Market upside downside",

        "NOT_READY"
    ),

    (

        "Observed market valuation multiples",

        "NOT_READY"
    ),

    (

        "Reverse DCF",

        "NOT_READY"
    ),

    (

        "Terminal reinvestment sustainability",

        "REVIEW_REQUIRED"
    ),

    (

        "Production investment valuation",

        "NOT_READY"
    ),

    (

        "Point-in-time data availability",

        "NOT_READY"
    ),

    (

        "Machine learning forecast",

        "NOT_IMPLEMENTED"
    )

], columns=[

    "COMPONENT",

    "STATUS"
])


# ============================================================
# 31. PLOT CONFIGURATION
# ============================================================

sns.set_theme(

    style="whitegrid",

    context="notebook",

    palette="deep"
)

plt.rcParams.update({

    "figure.figsize": (14, 8),

    "figure.dpi": 110,

    "axes.titlesize": 15,

    "axes.labelsize": 11,

    "font.size": 10
})

SCENARIO_COLORS_08 = {

    "BEAR": "#C0392B",

    "BASE": "#376996",

    "BULL": "#2A9D8F"
}

generated_08_plots = []

skipped_08_plots = []


def finalize_plot_08(figure, filename):

    figure.tight_layout()

    if SAVE_OUTPUTS:

        figure.savefig(

            PLOTS_DIR / filename,

            dpi=DPI,

            bbox_inches="tight"
        )

        print(f"Plot saved: {filename}")

    else:

        print(f"Plot preview: {filename}")

    generated_08_plots.append(filename)

    plt.show()

    plt.close(figure)


def skip_plot_08(filename, reason):

    skipped_08_plots.append({

        "PLOT": filename,

        "REASON": reason
    })

    print(

        f"Plot skipped: {filename} | {reason}"
    )


# ============================================================
# 32. PLOT FUNCTIONS
# ============================================================

def forecast_plot_08(

    metric,

    title,

    ylabel,

    filename,

    scale=1e9
):

    data = (

        df_08_forecast_summary.dropna(

            subset=[metric]
        )
    )

    if data.empty:

        skip_plot_08(

            filename,

            "No eligible forecast observations"
        )

        return

    fig, ax = plt.subplots(

        figsize=(14, 8)
    )

    for scenario in SCENARIOS_08:

        scenario_data = (

            data.loc[

                data["SCENARIO"].eq(scenario)

            ].sort_values("YEAR")
        )

        if scenario_data.empty:

            continue

        ax.plot(

            scenario_data["YEAR"],

            scenario_data[metric] / scale,

            marker="o",

            linewidth=2.2,

            color=SCENARIO_COLORS_08[scenario],

            label=scenario
        )

    ax.axvline(

        TRANSITION_YEAR,

        linestyle="--",

        color="gray",

        linewidth=1
    )

    ax.set_xticks(FORECAST_YEARS)

    ax.set_xlim(

        TRANSITION_YEAR,

        FORECAST_END_YEAR
    )

    ax.set_title(title)

    ax.set_xlabel(

        "Estimated 2026 / Forecast 2027-2031"
    )

    ax.set_ylabel(ylabel)

    ax.legend()

    finalize_plot_08(fig, filename)


def ranking_plot_08(

    dataframe,

    metric,

    title,

    xlabel,

    filename,

    scale=1e9
):

    data = (

        dataframe[

            [

                "COMPANY_LABEL",

                metric
            ]
        ]

        .dropna()

        .nlargest(

            TOP_COMPANIES,

            metric
        )

        .sort_values(metric)
    )

    if data.empty:

        skip_plot_08(

            filename,

            "No eligible observations"
        )

        return

    fig, ax = plt.subplots(

        figsize=(15, 9)
    )

    values = data[metric] / scale

    colors = np.where(

        values.ge(0),

        "#376996",

        "#C0392B"
    )

    ax.barh(

        data["COMPANY_LABEL"],

        values,

        color=colors
    )

    ax.axvline(

        0,

        color="black",

        linewidth=0.8
    )

    ax.set_title(title)

    ax.set_xlabel(xlabel)

    ax.set_ylabel("Company")

    finalize_plot_08(fig, filename)


# ============================================================
# 33. PLOT 98 - VALUATION DATA COVERAGE
# ============================================================

plot_data = (

    df_08_data_coverage.sort_values(

        "COVERAGE_PCT"
    )
)

fig, ax = plt.subplots(

    figsize=(15, 9)
)

ax.barh(

    plot_data["INPUT"],

    plot_data["COVERAGE_PCT"],

    color="#376996"
)

ax.set_xlim(0, 105)

ax.set_title(

    "Corporate Valuation Input Coverage"
)

ax.set_xlabel("Available Observations (%)")

finalize_plot_08(

    fig,

    "98_valuation_data_coverage.png"
)


# ============================================================
# 34. PLOT 99 - VALUATION ELIGIBILITY
# ============================================================

fig, ax = plt.subplots()

ax.bar(

    [

        "Eligible",

        "Ineligible"
    ],

    [

        len(df_08_eligible),

        len(df_08_ineligible)
    ],

    color=[

        "#2A9D8F",

        "#C0392B"
    ]
)

ax.set_title(

    "Corporate DCF Eligibility"
)

ax.set_ylabel("Companies")

finalize_plot_08(

    fig,

    "99_valuation_eligibility.png"
)


# ============================================================
# 35. PLOT 100 - HISTORICAL REVENUE
# ============================================================

if not df_08_historical.empty:

    historical_revenue_plot = (

        df_08_historical.groupby(

            "YEAR"

        )["REVENUE"]

        .sum(min_count=1)
    )

    fig, ax = plt.subplots()

    ax.bar(

        historical_revenue_plot.index.astype(str),

        historical_revenue_plot / 1e9,

        color="#376996"
    )

    ax.set_title(

        "Historical Revenue - Eligible DCF Cohort"
    )

    ax.set_xlabel(

        "2024 Reconstructed / 2025 Reported"
    )

    ax.set_ylabel("Revenue (BRL Billion)")

    finalize_plot_08(

        fig,

        "100_historical_revenue.png"
    )

else:

    skip_plot_08(

        "100_historical_revenue.png",

        "No eligible historical financial cohort"
    )


# ============================================================
# 36. PLOT 101 - REVENUE FORECAST
# ============================================================

forecast_plot_08(

    "REVENUE",

    "Revenue Forecast - Bear, Base and Bull",

    "Revenue (BRL Billion)",

    "101_revenue_forecast.png"
)


# ============================================================
# 37. PLOT 102 - EBITDA FORECAST
# ============================================================

forecast_plot_08(

    "EBITDA",

    "EBITDA Forecast - Scenario Analysis",

    "EBITDA (BRL Billion)",

    "102_ebitda_forecast.png"
)


# ============================================================
# 38. PLOT 103 - EBIT FORECAST
# ============================================================

forecast_plot_08(

    "EBIT",

    "Operating Profit Forecast",

    "EBIT (BRL Billion)",

    "103_ebit_forecast.png"
)


# ============================================================
# 39. PLOT 104 - OPERATING MARGIN
# ============================================================

forecast_plot_08(

    "EBIT_MARGIN_PCT",

    "Operating Margin Forecast",

    "EBIT Margin (%)",

    "104_operating_margin_forecast.png",

    scale=1
)


# ============================================================
# 40. PLOT 105 - NOPAT FORECAST
# ============================================================

forecast_plot_08(

    "NOPAT",

    "Net Operating Profit After Tax Forecast",

    "NOPAT (BRL Billion)",

    "105_nopat_forecast.png"
)


# ============================================================
# 41. PLOT 106 - CAPEX FORECAST
# ============================================================

forecast_plot_08(

    "CAPEX",

    "Capital Expenditure Forecast",

    "CAPEX (BRL Billion)",

    "106_capex_forecast.png"
)


# ============================================================
# 42. PLOT 107 - D&A FORECAST
# ============================================================

forecast_plot_08(

    "DA",

    "Depreciation and Amortization Forecast",

    "D&A (BRL Billion)",

    "107_depreciation_forecast.png"
)


# ============================================================
# 43. PLOT 108 - WORKING CAPITAL
# ============================================================

forecast_plot_08(

    "OPERATING_NWC",

    "Operating Working Capital Forecast",

    "Operating NWC Proxy (BRL Billion)",

    "108_working_capital_forecast.png"
)


# ============================================================
# 44. PLOT 109 - FCFF FORECAST
# ============================================================

forecast_plot_08(

    "FCFF",

    "Free Cash Flow to the Firm Forecast",

    "FCFF (BRL Billion)",

    "109_fcff_forecast.png"
)


# ============================================================
# 45. PLOT 110 - DISCOUNTED CASH FLOW
# ============================================================

forecast_plot_08(

    "DISCOUNTED_FCFF",

    "Present Value of Explicit Forecast Cash Flows",

    "Discounted FCFF (BRL Billion)",

    "110_discounted_cash_flow.png"
)


# ============================================================
# 46. PLOT 111 - TERMINAL VALUE
# ============================================================

ranking_plot_08(

    df_08_valuation_base,

    "PV_TERMINAL_VALUE",

    "Present Value of Terminal Value - Base Case",

    "Present Value (BRL Billion)",

    "111_terminal_value.png"
)


# ============================================================
# 47. PLOT 112 - ENTERPRISE VALUE
# ============================================================

ranking_plot_08(

    df_08_valuation_base,

    "ENTERPRISE_VALUE",

    "Illustrative DCF Enterprise Value - Base Case",

    "Enterprise Value (BRL Billion)",

    "112_enterprise_value.png"
)


# ============================================================
# 48. PLOT 113 - EQUITY VALUE
# ============================================================

ranking_plot_08(

    df_08_valuation_base,

    "EQUITY_VALUE_PROXY",

    "Equity Value Proxy Using Historical Net Debt",

    "Equity Value Proxy (BRL Billion)",

    "113_equity_value.png"
)


# ============================================================
# 49. PLOT 114 - FAIR VALUE PER SHARE
# ============================================================

skip_plot_08(

    "114_fair_value_per_share.png",

    "Verified share capital structure unavailable"
)


# ============================================================
# 50. PLOT 115 - MARKET PRICE VS FAIR VALUE
# ============================================================

skip_plot_08(

    "115_market_price_vs_fair_value.png",

    "Verified market capitalization and share data required"
)


# ============================================================
# 51. PLOT 116 - UPSIDE / DOWNSIDE
# ============================================================

skip_plot_08(

    "116_upside_downside.png",

    "Verified market valuation comparison unavailable"
)


# ============================================================
# 52. PLOT 117 - SCENARIO VALUATION
# ============================================================

scenario_plot_data = (

    df_08_scenario_comparison.loc[

        df_08_scenario_comparison[

            "COMPLETE_SCENARIO_SET"

        ].eq(True)

    ].nlargest(

        TOP_COMPANIES,

        "BASE"
    )
)

if not scenario_plot_data.empty:

    scenario_plot_data = (

        scenario_plot_data.set_index(

            "COMPANY_LABEL"

        )[

            ["BEAR", "BASE", "BULL"]
        ]

        / 1e9
    )

    fig, ax = plt.subplots(

        figsize=(17, 10)
    )

    scenario_plot_data.plot(

        kind="bar",

        color=[

            SCENARIO_COLORS_08["BEAR"],

            SCENARIO_COLORS_08["BASE"],

            SCENARIO_COLORS_08["BULL"]
        ],

        ax=ax
    )

    ax.set_title(

        "DCF Enterprise Value - Scenario Comparison"
    )

    ax.set_ylabel(

        "Enterprise Value (BRL Billion)"
    )

    ax.set_xlabel("Company")

    ax.tick_params(

        axis="x",

        rotation=70
    )

    finalize_plot_08(

        fig,

        "117_valuation_scenarios.png"
    )

else:

    skip_plot_08(

        "117_valuation_scenarios.png",

        "No complete three-scenario valuations"
    )


# ============================================================
# 53. PLOT 118 - WACC / TERMINAL GROWTH
# ============================================================

if (

    not df_08_sensitivity_matrix.empty

    and df_08_sensitivity_matrix.notna().any().any()
):

    fig, ax = plt.subplots(

        figsize=(15, 10)
    )

    sns.heatmap(

        df_08_sensitivity_matrix,

        annot=True,

        fmt=".1f",

        cmap="RdYlGn",

        center=0,

        linewidths=0.5,

        ax=ax
    )

    ax.set_title(

        "DCF Sensitivity - Median Enterprise Value Change (%)"
    )

    ax.set_xlabel(

        "Terminal Growth Rate (%)"
    )

    ax.set_ylabel(

        "WACC Change from Base Case (pp)"
    )

    finalize_plot_08(

        fig,

        "118_wacc_terminal_growth_sensitivity.png"
    )

else:

    skip_plot_08(

        "118_wacc_terminal_growth_sensitivity.png",

        "No valid sensitivity combinations"
    )


# ============================================================
# 54. PLOT 119 - ENTERPRISE VALUE COMPOSITION
# ============================================================

composition_data = (

    df_08_valuation_base.loc[

        df_08_valuation_base[

            "ENTERPRISE_VALUE"

        ].gt(0)

    ].nlargest(

        TOP_COMPANIES,

        "ENTERPRISE_VALUE"
    )
)

if not composition_data.empty:

    composition_data = (

        composition_data.set_index(

            "COMPANY_LABEL"

        )[

            [

                "PV_EXPLICIT_FCFF",

                "PV_TERMINAL_VALUE"
            ]
        ]

        / 1e9
    )

    composition_data.columns = [

        "Explicit Forecast Cash Flows",

        "Terminal Value"
    ]

    fig, ax = plt.subplots(

        figsize=(16, 10)
    )

    composition_data.plot(

        kind="bar",

        stacked=True,

        color=[

            "#376996",

            "#2A9D8F"
        ],

        ax=ax
    )

    ax.set_title(

        "Enterprise Value Composition - DCF"
    )

    ax.set_ylabel(

        "Present Value (BRL Billion)"
    )

    ax.set_xlabel("Company")

    ax.tick_params(

        axis="x",

        rotation=70
    )

    finalize_plot_08(

        fig,

        "119_enterprise_value_composition.png"
    )

else:

    skip_plot_08(

        "119_enterprise_value_composition.png",

        "No positive enterprise valuations"
    )


# ============================================================
# 55. PLOT 120 - DCF IMPLIED EV / EBITDA
# ============================================================

ranking_plot_08(

    df_08_implied_multiples,

    "DCF_EV_TO_HISTORICAL_EBITDA",

    "DCF-Implied EV / Historical EBITDA",

    "Implied Multiple (x)",

    "120_dcf_implied_ev_ebitda.png",

    scale=1
)


# ============================================================
# 56. PLOT 121 - DCF IMPLIED EQUITY / EARNINGS
# ============================================================

ranking_plot_08(

    df_08_implied_multiples,

    "DCF_EQUITY_TO_HISTORICAL_EARNINGS",

    "DCF-Implied Equity Value / Historical Earnings",

    "Implied Multiple (x)",

    "121_dcf_implied_equity_earnings.png",

    scale=1
)


# ============================================================
# 57. PLOT 122 - DCF IMPLIED EQUITY / BOOK
# ============================================================

ranking_plot_08(

    df_08_implied_multiples,

    "DCF_EQUITY_TO_HISTORICAL_BOOK",

    "DCF-Implied Equity Value / Historical Book Value",

    "Implied Multiple (x)",

    "122_dcf_implied_equity_book.png",

    scale=1
)


# ============================================================
# 58. PLOT 123 - REVERSE DCF
# ============================================================

skip_plot_08(

    "123_reverse_dcf.png",

    "Verified observed market enterprise value required"
)


# ============================================================
# 59. PLOT 124 - SECTOR VALUATION
# ============================================================

sector_plot_data = (

    df_08_sector_valuation.loc[

        df_08_sector_valuation["COMPANIES"].ge(3)

    ].dropna(

        subset=["MEDIAN_DCF_EV_EBITDA"]

    ).sort_values(

        "MEDIAN_DCF_EV_EBITDA"
    )
)

if not sector_plot_data.empty:

    fig, ax = plt.subplots(

        figsize=(15, 9)
    )

    sector_labels = (

        sector_plot_data["CVM_SECTOR"].astype(str)

        + " (n="

        + sector_plot_data["COMPANIES"].astype(str)

        + ")"
    )

    ax.barh(

        sector_labels,

        sector_plot_data[

            "MEDIAN_DCF_EV_EBITDA"
        ],

        color="#376996"
    )

    ax.set_title(

        "Pilot Sector DCF-Implied EV / EBITDA"
    )

    ax.set_xlabel("Median Implied Multiple (x)")

    finalize_plot_08(

        fig,

        "124_sector_valuation_comparison.png"
    )

else:

    skip_plot_08(

        "124_sector_valuation_comparison.png",

        "Insufficient eligible sector observations"
    )


# ============================================================
# 60. PLOT 125 - MODEL VALIDATION
# ============================================================

validation_plot_data = (

    df_08_validation.dropna(

        subset=["PASS_RATE_PCT"]
    )
)

fig, ax = plt.subplots(

    figsize=(16, 11)
)

ax.barh(

    validation_plot_data["CHECK"],

    validation_plot_data["PASS_RATE_PCT"],

    color=np.where(

        validation_plot_data["FAILED"].eq(0),

        "#2A9D8F",

        "#C0392B"
    )
)

ax.set_xlim(0, 105)

ax.set_title(

    "DCF Mathematical Validation"
)

ax.set_xlabel("Validation Pass Rate (%)")

finalize_plot_08(

    fig,

    "125_valuation_model_validation.png"
)


# ============================================================
# 61. PLOT 126 - PRODUCTION READINESS
# ============================================================

readiness_counts_08 = (

    df_08_readiness["STATUS"]

    .value_counts()

    .sort_values()
)

fig, ax = plt.subplots(

    figsize=(15, 9)
)

readiness_counts_08.plot(

    kind="barh",

    color="#376996",

    ax=ax
)

ax.set_title(

    "Corporate Valuation Production Readiness"
)

ax.set_xlabel("Components")

ax.set_ylabel("Readiness Status")

finalize_plot_08(

    fig,

    "126_valuation_production_readiness.png"
)


# ============================================================
# 62. ADDITIONAL PLOT 127 - TERMINAL VALUE DEPENDENCE
# ============================================================

ranking_plot_08(

    df_08_valuation_base,

    "TERMINAL_VALUE_SHARE_PCT",

    "Terminal Value Dependence - Base Case",

    "Terminal Value / Enterprise Value (%)",

    "127_terminal_value_dependence.png",

    scale=1
)


# ============================================================
# 63. ADDITIONAL PLOT 128 - FCFF MARGIN
# ============================================================

forecast_plot_08(

    "FCFF_MARGIN_PCT",

    "Free Cash Flow Margin Forecast",

    "FCFF / Revenue (%)",

    "128_fcff_margin_forecast.png",

    scale=1
)


# ============================================================
# 64. ADDITIONAL PLOT 129 - ELIGIBILITY GATES
# ============================================================

gate_plot_data = (

    df_08_gate_summary.set_index("GATE")[

        ["PASSED", "FAILED"]
    ]
)

fig, ax = plt.subplots(

    figsize=(15, 9)
)

gate_plot_data.plot(

    kind="barh",

    stacked=True,

    color=[

        "#2A9D8F",

        "#C0392B"
    ],

    ax=ax
)

ax.set_title(

    "DCF Eligibility - Accounting and Market Gates"
)

ax.set_xlabel("Companies")

finalize_plot_08(

    fig,

    "129_valuation_eligibility_gates.png"
)


# ============================================================
# 65. TECHNICAL BACKLOG
# ============================================================

backlog_entries_08 = [

    "SCRIPT 08: Expand CVM annual DFP history "
    "beyond the 2025 pilot.",

    "SCRIPT 08: Integrate available 2026 ITR "
    "financial statements into the transition-year estimate.",

    "SCRIPT 08: Validate company-specific "
    "depreciation and CAPEX completeness.",

    "SCRIPT 08: Replace generic pilot-market beta "
    "with verified company or peer-group beta.",

    "SCRIPT 08: Validate company-specific "
    "market capital structure and marginal debt cost.",

    "SCRIPT 08: Replace hypothetical tax assumptions "
    "with company-specific operating tax methodology.",

    "SCRIPT 08: Validate operating working capital "
    "definitions and forecast drivers.",

    "SCRIPT 08: Obtain valuation-date net debt "
    "and non-operating asset balances.",

    "SCRIPT 08: Include minority interests, "
    "preferred equity and other EV-equity adjustments.",

    "SCRIPT 08: Verify shares outstanding "
    "for all relevant share classes.",

    "SCRIPT 08: Obtain unadjusted closing market "
    "prices for valuation-date comparisons.",

    "SCRIPT 08: Implement fair value per share "
    "only after share-class rights validation.",

    "SCRIPT 08: Implement observed market "
    "EV/EBITDA, P/E and P/B multiples.",

    "SCRIPT 08: Implement reverse DCF after "
    "observed enterprise value validation.",

    "SCRIPT 08: Validate sustainable terminal "
    "reinvestment and terminal ROIC assumptions.",

    "SCRIPT 08: Review terminal CAPEX relative "
    "to depreciation and long-term growth.",

    "SCRIPT 08: Review high terminal-value "
    "dependence and negative equity scenarios.",

    "SCRIPT 08: Review scenario ordering "
    "without forcing economic outcomes.",

    "SCRIPT 08: Validate historical financial "
    "publication dates and revision availability.",

    "SCRIPT 08: Develop independent financial "
    "institution valuation methodology.",

    "SCRIPT 08: Do not treat illustrative DCF "
    "outputs as production investment recommendations."
]

backlog_path_08 = (

    CONFIG_DIR / "TECHNICAL_BACKLOG.txt"
)

if SAVE_OUTPUTS:

    existing_text = (

        backlog_path_08.read_text(

            encoding="utf-8-sig"
        )

        if backlog_path_08.exists()

        else ""
    )

    existing_entries = set(

        line.strip()

        for line in existing_text.splitlines()
    )

    new_entries = [

        entry

        for entry in backlog_entries_08

        if entry not in existing_entries
    ]

    if new_entries:

        with backlog_path_08.open(

            "a",

            encoding="utf-8"
        ) as file:

            file.write("\n")

            for entry in new_entries:

                file.write(entry + "\n")

    print("\nTechnical backlog updated.")

else:

    print("\nTechnical backlog preview only.")


# ============================================================
# 66. REPORT EXPORTS
# ============================================================

df_08_skipped_plots = pd.DataFrame(

    skipped_08_plots,

    columns=[

        "PLOT",

        "REASON"
    ]
)

reports_08 = {

    "08_valuation_data_coverage.csv":

        df_08_data_coverage,

    "08_valuation_eligibility.csv":

        df_08_eligibility,

    "08_eligibility_gate_summary.csv":

        df_08_gate_summary,

    "08_financial_filing_conflicts.csv":

        df_08_filing_conflicts,

    "08_verified_ticker_mapping.csv":

        df_08_verified_mapping,

    "08_scenario_parameters.csv":

        df_08_scenario_parameters,

    "08_historical_financial_base.csv":

        df_08_historical,

    "08_financial_forecast.csv":

        df_08_forecast,

    "08_forecast_summary.csv":

        df_08_forecast_summary,

    "08_forecast_errors.csv":

        df_08_forecast_errors,

    "08_dcf_valuation.csv":

        df_08_valuation,

    "08_dcf_base_valuation.csv":

        df_08_valuation_base,

    "08_valuation_errors.csv":

        df_08_valuation_errors,

    "08_market_valuation_readiness.csv":

        df_08_market_valuation,

    "08_scenario_comparison.csv":

        df_08_scenario_comparison,

    "08_valuation_sensitivity.csv":

        df_08_sensitivity,

    "08_sensitivity_matrix.csv":

        df_08_sensitivity_matrix.reset_index(),

    "08_sensitivity_observation_counts.csv":

        df_08_sensitivity_counts.reset_index(),

    "08_dcf_implied_multiples.csv":

        df_08_implied_multiples,

    "08_sector_valuation.csv":

        df_08_sector_valuation,

    "08_valuation_validation.csv":

        df_08_validation,

    "08_economic_review_flags.csv":

        df_08_economic_review,

    "08_valuation_production_readiness.csv":

        df_08_readiness,

    "08_skipped_plots.csv":

        df_08_skipped_plots
}

saved_08_reports = []

if SAVE_OUTPUTS:

    for filename, dataframe in reports_08.items():

        dataframe.to_csv(

            REPORTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"
        )

        saved_08_reports.append(filename)

        print(f"Report saved: {filename}")


# ============================================================
# 67. FINAL EXECUTION STATUS
# ============================================================

execution_time_08 = (

    time.perf_counter()

    - execution_start_08
)

validation_failures_08 = int(

    df_08_validation["FAILED"].sum()
)

not_tested_checks_08 = int(

    df_08_validation["STATUS"]

    .eq("NOT_TESTED")

    .sum()
)

generic_beta_companies_08 = int(

    df_08_eligible["BETA_SOURCE"]

    .eq("GENERIC_PILOT_MARKET_MEDIAN")

    .sum()
)

verified_beta_companies_08 = int(

    df_08_eligible["BETA_SOURCE"]

    .eq("VERIFIED_TICKER_BETA")

    .sum()
)

complete_scenarios_08 = (

    df_08_scenario_comparison.loc[

        df_08_scenario_comparison[

            "COMPLETE_SCENARIO_SET"

        ].eq(True)
    ]
)

scenario_order_reviews_08 = int(

    complete_scenarios_08[

        "EXPECTED_SCENARIO_ORDER"

    ].eq(False).sum()
)

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 08")
print("=" * 90)

print(

    f"Historical financial year      : "
    f"{HISTORICAL_YEAR}"
)

print(

    f"Estimated transition year      : "
    f"{TRANSITION_YEAR}"
)

print(

    f"Explicit forecast period       : "
    f"{FORECAST_START_YEAR}-{FORECAST_END_YEAR}"
)

print(

    f"Valuation date                 : "
    f"{VALUATION_DATE.date()}"
)

print(

    f"Corporate financial companies  : "
    f"{len(df_08_financial):,}"
)

print(

    f"Financial filing conflicts     : "
    f"{len(df_08_filing_conflicts):,}"
)

print(

    f"DCF eligible companies         : "
    f"{len(df_08_eligible):,}"
)

print(

    f"DCF ineligible companies       : "
    f"{len(df_08_ineligible):,}"
)

print(

    f"Verified ticker mappings       : "
    f"{len(df_08_verified_mapping):,}"
)

print(

    f"Verified company beta inputs   : "
    f"{verified_beta_companies_08:,}"
)

print(

    f"Generic beta scenario inputs   : "
    f"{generic_beta_companies_08:,}"
)

print(

    f"Risk-free rate proxy           : "
    f"{RISK_FREE_RATE_08:.4%}"
)

print(

    f"Generic pilot beta             : "
    f"{GENERIC_BETA_08:.4f}"
)

print(

    f"Financial scenarios            : "
    f"{len(SCENARIOS_08)}"
)

print(

    f"Forecast observations          : "
    f"{len(df_08_forecast):,}"
)

print(

    f"Forecast errors                : "
    f"{len(df_08_forecast_errors):,}"
)

print(

    f"DCF valuation scenarios        : "
    f"{len(df_08_valuation):,}"
)

print(

    f"Base enterprise valuations     : "
    f"{len(df_08_valuation_base):,}"
)

print(

    f"Complete three-scenario sets   : "
    f"{len(complete_scenarios_08):,}"
)

print(

    f"Scenario ordering reviews      : "
    f"{scenario_order_reviews_08:,}"
)

print(

    f"Valuation exclusions           : "
    f"{len(df_08_valuation_errors):,}"
)

print(

    f"Equity value proxies           : "
    f"{df_08_valuation_base['EQUITY_VALUE_PROXY'].notna().sum():,}"
)

print(

    f"Fair value per share available : "
    f"{df_08_market_valuation['FAIR_VALUE_PER_SHARE'].notna().sum():,}"
)

print(

    f"Sensitivity observations       : "
    f"{len(df_08_sensitivity):,}"
)

print(

    f"Sector valuation groups        : "
    f"{len(df_08_sector_valuation):,}"
)

print(

    f"High terminal dependence flags : "
    f"{df_08_valuation_base['TERMINAL_VALUE_DEPENDENCE_FLAG'].eq(True).sum():,}"
)

print(

    f"Negative equity value flags    : "
    f"{df_08_valuation_base['NEGATIVE_EQUITY_VALUE_FLAG'].eq(True).sum():,}"
)

print(

    f"Validation failures            : "
    f"{validation_failures_08}"
)

print(

    f"Validation checks not tested   : "
    f"{not_tested_checks_08}"
)

print(

    f"Generated plots                : "
    f"{len(generated_08_plots)}"
)

print(

    f"Skipped plots                  : "
    f"{len(skipped_08_plots)}"
)

print(

    f"Reports saved                  : "
    f"{len(saved_08_reports)}"
)

print(

    f"Execution time                 : "
    f"{execution_time_08:.2f} seconds"
)

print(

    f"Output files saved             : "
    f"{SAVE_OUTPUTS}"
)

print("Additional API requests        : NO")
print("Original source modified       : NO")
print("Raw historical files saved     : NO")
print("Production valuation ready     : NO")
print("Point-in-time ready            : NO")
print("Machine learning forecast      : NO")

print("=" * 90)

if df_08_valuation.empty:

    print(

        "STATUS: NO ELIGIBLE DCF VALUATIONS "
        "ACCOUNTING REVIEW REQUIRED"
    )

elif validation_failures_08 > 0:

    print(

        "STATUS: DCF MATHEMATICAL "
        "VALIDATION REVIEW REQUIRED"
    )

else:

    print(

        "STATUS: PRELIMINARY CORPORATE "
        "VALUATION SCENARIOS COMPLETED"
    )

print(

    "ACCOUNTING COMPLETENESS, MARKET CAPITAL "
    "STRUCTURE AND TERMINAL ASSUMPTIONS "
    "REQUIRE VALIDATION"
)

print("=" * 90)
