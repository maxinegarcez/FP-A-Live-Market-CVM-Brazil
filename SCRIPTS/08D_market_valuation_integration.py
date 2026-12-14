# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 12:26:33 2026

@author: maxin
"""


"""
===============================================================================
PROJECT: FP&A LIVE MARKET INTELLIGENCE - BRAZIL
SCRIPT: 08D - MARKET VALUATION INTEGRATION
===============================================================================

OBJECTIVES
----------
1. Integrate CVM financial identifiers with B3 tickers.
2. Establish auditable company-to-security relationships.
3. Integrate historical market prices.
4. Integrate individual market beta.
5. Calculate company-specific CAPM scenarios.
6. Prepare market-based capital structure.
7. Calculate preliminary market multiples.
8. Prepare company-specific WACC scenarios.
9. Establish fair-value-per-share eligibility.
10. Preserve accounting and market data governance.

GOVERNANCE
----------
- No automatic fuzzy matching approval.
- No synthetic accounting or market values.
- No modification of original DataFrames.
- No package installation.
- No mandatory additional API requests.
- No automatic investment recommendation.
- No reuse of generic-beta DCF as individualized valuation.
- No division of corporate equity value by an unverified share count.

===============================================================================
"""

# =============================================================================
# 01. IMPORTS
# =============================================================================

import sys
import re
import time
import unicodedata

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython import get_ipython


# =============================================================================
# 02. CONFIGURATION
# =============================================================================

START_TIME_08D = time.perf_counter()

SAVE_OUTPUTS_08D = True

ENABLE_MARKET_METADATA_API_08D = False

DPI_08D = 300

TRADING_DAYS_08D = 252

MIN_BETA_OBSERVATIONS_08D = 252

TAX_RATE_08D = 0.34

ERP_SCENARIOS_08D = {
    "BEAR": 0.08,
    "BASE": 0.06,
    "BULL": 0.04
}

DEBT_SPREAD_SCENARIOS_08D = {
    "BEAR": 0.06,
    "BASE": 0.04,
    "BULL": 0.02
}

MAX_RF_STALENESS_DAYS_08D = 10

MAX_PRICE_STALENESS_DAYS_08D = 7

TOP_COMPANIES_08D = 15

BENCHMARK_08D = "^BVSP"

ROOT_08D = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

INPUT_08D = ROOT_08D / "INPUT"

PLOTS_08D = ROOT_08D / "OUTPUT" / "PLOTS"

REPORTS_08D = ROOT_08D / "OUTPUT" / "REPORTS"

DEPENDENCIES_08D = (
    ROOT_08D / "CONFIG" / "DEPENDENCIES"
)

MAPPING_FILE_08D = (
    INPUT_08D / "04_asset_cvm_mapping.csv"
)

SHARE_STRUCTURE_FILE_08D = (
    INPUT_08D / "08D_verified_share_structure.csv"
)

TODAY_08D = pd.Timestamp.today().normalize()

AS_OF_DATE_08D = (
    TODAY_08D - pd.offsets.BDay(1)
)

COLLECTION_TIMESTAMP_08D = pd.Timestamp.now()

COMPANY_KEYS_08D = [
    "CNPJ_NORMALIZED",
    "CVM_CODE"
]

PLOT_COUNTER_08D = 0

SKIPPED_PLOTS_08D = 0

REPORT_COUNTER_08D = 0

API_REQUEST_COUNTER_08D = 0


# =============================================================================
# 03. EXECUTION HEADER
# =============================================================================

print("\n" + "=" * 90)

print("SCRIPT 08D - MARKET VALUATION INTEGRATION")

print("=" * 90)

print("Execution timestamp:", COLLECTION_TIMESTAMP_08D)

print("Market reference date:", AS_OF_DATE_08D.date())

print("Project root:", ROOT_08D)

print("Save outputs:", SAVE_OUTPUTS_08D)

print(
    "Complementary metadata API:",
    ENABLE_MARKET_METADATA_API_08D
)

print("Original source modification: DISABLED")


# =============================================================================
# 04. DIRECTORY VALIDATION
# =============================================================================

if not ROOT_08D.exists():

    raise FileNotFoundError(
        f"Project directory not found: {ROOT_08D}"
    )

if SAVE_OUTPUTS_08D:

    for directory in [
        INPUT_08D,
        PLOTS_08D,
        REPORTS_08D
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# =============================================================================
# 05. NAMESPACE RESOLUTION
# =============================================================================

def resolve_object_08d(
    name,
    required=True
):

    namespaces = [globals()]

    shell = get_ipython()

    if shell is not None:

        namespaces.extend([
            getattr(shell, "user_ns", {}),
            getattr(shell, "user_global_ns", {})
        ])

    for namespace in namespaces:

        if name in namespace:

            return namespace[name]

    if required:

        raise NameError(
            f"Required in-memory object not found: {name}"
        )

    return None


REQUIRED_OBJECTS_08D = [
    "df_08c_enriched",
    "df_08c_eligibility",
    "df_08_valuation",
    "df_financial_company_master",
    "df_asset_universe",
    "df_market_data",
    "df_adjusted_prices",
    "df_daily_returns",
    "df_macro_long"
]

OPTIONAL_OBJECTS_08D = [
    "df_07_beta",
    "df_07_capm",
    "df_07_wacc_base",
    "df_08b_ranking"
]

SOURCE_OBJECTS_08D = {}

SOURCE_SHAPES_08D = {}

print("\n" + "=" * 90)

print("IN-MEMORY SOURCE VALIDATION")

print("=" * 90)

for object_name in REQUIRED_OBJECTS_08D:

    source = resolve_object_08d(
        object_name
    )

    if not isinstance(source, pd.DataFrame):

        raise TypeError(
            f"{object_name} is not a DataFrame."
        )

    SOURCE_OBJECTS_08D[object_name] = source

    SOURCE_SHAPES_08D[object_name] = source.shape

    print(
        f"{object_name:<40} "
        f"{str(source.shape):<20} OK"
    )

for object_name in OPTIONAL_OBJECTS_08D:

    source = resolve_object_08d(
        object_name,
        required=False
    )

    if isinstance(source, pd.DataFrame):

        SOURCE_OBJECTS_08D[object_name] = source

        SOURCE_SHAPES_08D[object_name] = source.shape

        print(
            f"{object_name:<40} "
            f"{str(source.shape):<20} AVAILABLE"
        )

    else:

        print(
            f"{object_name:<40} NOT AVAILABLE"
        )


# =============================================================================
# 06. HELPER FUNCTIONS
# =============================================================================

def normalize_text_08d(value):

    if pd.isna(value):

        return ""

    value = unicodedata.normalize(
        "NFKD",
        str(value).upper()
    )

    value = "".join(
        char
        for char in value
        if not unicodedata.combining(char)
    )

    value = re.sub(
        r"[^A-Z0-9]+",
        " ",
        value
    )

    return re.sub(
        r"\s+",
        " ",
        value
    ).strip()


def normalize_cnpj_08d(value):

    if pd.isna(value):

        return pd.NA

    text = str(value).strip()

    if re.fullmatch(r"\d+\.0", text):

        text = text[:-2]

    digits = re.sub(
        r"\D",
        "",
        text
    )

    if not digits or len(digits) > 14:

        return pd.NA

    return digits.zfill(14)


def normalize_ticker_08d(value):

    if pd.isna(value):

        return ""

    ticker = str(value).strip().upper()

    if ticker == BENCHMARK_08D:

        return ticker

    if ticker.endswith(".SA"):

        return ticker

    return ticker + ".SA"


def validate_columns_08d(
    dataframe,
    required_columns,
    dataframe_name
):

    missing = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:

        raise KeyError(
            f"{dataframe_name} missing columns: "
            f"{missing}"
        )


def numeric_08d(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


def safe_divide_08d(
    numerator,
    denominator,
    positive_denominator=True
):

    numerator = numeric_08d(numerator)

    denominator = numeric_08d(denominator)

    if positive_denominator:

        denominator = denominator.where(
            denominator > 0
        )

    else:

        denominator = denominator.where(
            denominator != 0
        )

    return (
        numerator / denominator
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


def find_column_08d(
    dataframe,
    candidates
):

    lookup = {
        str(column).strip().upper():
        column
        for column in dataframe.columns
    }

    for candidate in candidates:

        if candidate.upper() in lookup:

            return lookup[candidate.upper()]

    return None


def save_plot_08d(
    fig,
    filename
):

    global PLOT_COUNTER_08D

    fig.tight_layout()

    if SAVE_OUTPUTS_08D:

        fig.savefig(
            PLOTS_08D / filename,
            dpi=DPI_08D,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.show()

    plt.close(fig)

    PLOT_COUNTER_08D += 1


def skip_plot_08d(
    number,
    reason
):

    global SKIPPED_PLOTS_08D

    SKIPPED_PLOTS_08D += 1

    print(
        f"SKIPPED PLOT {number}: {reason}"
    )


def save_report_08d(
    dataframe,
    filename
):

    global REPORT_COUNTER_08D

    if SAVE_OUTPUTS_08D:

        dataframe.to_csv(
            REPORTS_08D / filename,
            index=False,
            encoding="utf-8-sig"
        )

        REPORT_COUNTER_08D += 1


# =============================================================================
# 07. CORPORATE FINANCIAL POPULATION
# =============================================================================

df_08d_financial = SOURCE_OBJECTS_08D[
    "df_08c_enriched"
].copy()

validate_columns_08d(
    df_08d_financial,
    COMPANY_KEYS_08D + [
        "COMPANY_NAME",
        "CVM_SECTOR",
        "REVENUE",
        "EBIT",
        "NET_INCOME",
        "TOTAL_EQUITY",
        "GROSS_DEBT",
        "NET_DEBT",
        "EBITDA_EXPANDED_08C",
        "CAPEX_EXPANDED_08C",
        "FCFF_EXPANDED_08C",
        "FCF_EXPANDED_08C"
    ],
    "df_08c_enriched"
)

df_08d_financial[
    "CNPJ_NORMALIZED"
] = df_08d_financial[
    "CNPJ_NORMALIZED"
].map(
    normalize_cnpj_08d
)

df_08d_financial[
    "CVM_CODE"
] = pd.to_numeric(
    df_08d_financial["CVM_CODE"],
    errors="coerce"
).astype("Int64")

if df_08d_financial.duplicated(
    COMPANY_KEYS_08D
).any():

    raise ValueError(
        "Duplicate company identifiers in "
        "expanded financial population."
    )

df_08d_eligibility = SOURCE_OBJECTS_08D[
    "df_08c_eligibility"
].copy()

validate_columns_08d(
    df_08d_eligibility,
    COMPANY_KEYS_08D + [
        "DCF_ELIGIBLE_EXPANDED"
    ],
    "df_08c_eligibility"
)

df_08d_eligibility[
    "CNPJ_NORMALIZED"
] = df_08d_eligibility[
    "CNPJ_NORMALIZED"
].map(
    normalize_cnpj_08d
)

df_08d_eligibility[
    "CVM_CODE"
] = pd.to_numeric(
    df_08d_eligibility["CVM_CODE"],
    errors="coerce"
).astype("Int64")

if "DCF_ELIGIBLE_EXPANDED" not in (
    df_08d_financial.columns
):

    df_08d_financial = (
        df_08d_financial.merge(
            df_08d_eligibility[
                COMPANY_KEYS_08D + [
                    "DCF_ELIGIBLE_EXPANDED"
                ]
            ],
            on=COMPANY_KEYS_08D,
            how="left",
            validate="one_to_one"
        )
    )

print("\nCorporate population:")

print(len(df_08d_financial))

print(
    "Expanded DCF input eligibility:",
    df_08d_financial[
        "DCF_ELIGIBLE_EXPANDED"
    ].eq(True).sum()
)


# =============================================================================
# 08. CVM COMPANY REGISTRY
# =============================================================================

registry_08d = SOURCE_OBJECTS_08D[
    "df_financial_company_master"
].rename(
    columns={
        "DENOM_SOCIAL": "COMPANY_NAME"
    }
).copy()

validate_columns_08d(
    registry_08d,
    COMPANY_KEYS_08D + [
        "COMPANY_NAME"
    ],
    "df_financial_company_master"
)

df_08d_registry = registry_08d[
    COMPANY_KEYS_08D + [
        "COMPANY_NAME"
    ]
].copy()

df_08d_registry[
    "CNPJ_NORMALIZED"
] = df_08d_registry[
    "CNPJ_NORMALIZED"
].map(
    normalize_cnpj_08d
)

df_08d_registry[
    "CVM_CODE"
] = pd.to_numeric(
    df_08d_registry["CVM_CODE"],
    errors="coerce"
).astype("Int64")

df_08d_registry = (
    df_08d_registry.dropna(
        subset=COMPANY_KEYS_08D
    ).drop_duplicates()
)

df_08d_registry[
    "NORMALIZED_COMPANY_NAME"
] = df_08d_registry[
    "COMPANY_NAME"
].map(
    normalize_text_08d
)

registry_pair_counts_08d = (
    df_08d_registry.groupby(
        "CVM_CODE"
    )["CNPJ_NORMALIZED"]
    .transform("nunique")
)

df_08d_registry_conflicts = (
    df_08d_registry.loc[
        registry_pair_counts_08d.gt(1)
    ].copy()
)

df_08d_registry = (
    df_08d_registry.loc[
        registry_pair_counts_08d.eq(1)
    ].drop_duplicates(
        COMPANY_KEYS_08D
    ).copy()
)


# =============================================================================
# 09. B3 SECURITY UNIVERSE
# =============================================================================

asset_source_08d = SOURCE_OBJECTS_08D[
    "df_asset_universe"
].rename(
    columns={
        "COMPANY": "COMPANY_NAME"
    }
).copy()

validate_columns_08d(
    asset_source_08d,
    [
        "TICKER",
        "COMPANY_NAME",
        "SECTOR"
    ],
    "df_asset_universe"
)

df_08d_asset_universe = (
    asset_source_08d.copy()
)

df_08d_asset_universe[
    "TICKER"
] = df_08d_asset_universe[
    "TICKER"
].map(
    normalize_ticker_08d
)

df_08d_asset_universe = (
    df_08d_asset_universe.loc[
        df_08d_asset_universe[
            "TICKER"
        ].ne(BENCHMARK_08D)
    ].copy()
)

if "IS_BENCHMARK" in (
    df_08d_asset_universe.columns
):

    df_08d_asset_universe = (
        df_08d_asset_universe.loc[
            ~df_08d_asset_universe[
                "IS_BENCHMARK"
            ].eq(True)
        ].copy()
    )

if df_08d_asset_universe.duplicated(
    "TICKER"
).any():

    raise ValueError(
        "Duplicate ticker identifiers in asset universe."
    )


# =============================================================================
# 10. CANDIDATE COMPANY-TO-TICKER MAPPING
# =============================================================================

# These identifiers are candidate references.
# They are NOT automatically approved as verified mappings.
# The CVM registry is used to retrieve the associated CNPJ.
# External documentary verification remains necessary.

CANDIDATE_CVM_CODES_08D = {
    "PETR4.SA": 9512,
    "VALE3.SA": 4170,
    "GGBR4.SA": 3980,
    "ITUB4.SA": 19348,
    "BBAS3.SA": 1023,
    "BBDC4.SA": 906,
    "VIVT3.SA": 17671,
    "TIMS3.SA": 24929,
    "WEGE3.SA": 5410,
    "TOTS3.SA": 19992,
    "PRIO3.SA": 22187,
    "LWSA3.SA": 24910,
    "POSI3.SA": 20259,
    "INTB3.SA": 25224,
    "TUPY3.SA": 6343,
    "RAPT4.SA": 14109,
    "MYPK3.SA": 11991,
    "EMBR3.SA": 20087,
    "B3SA3.SA": 21610,
    "RENT3.SA": 19739,
    "POMO4.SA": 8451
}

candidate_records_08d = []

for _, asset in df_08d_asset_universe.iterrows():

    ticker = asset["TICKER"]

    candidate_code = CANDIDATE_CVM_CODES_08D.get(
        ticker
    )

    registry_match = df_08d_registry.loc[
        df_08d_registry[
            "CVM_CODE"
        ].eq(candidate_code)
    ]

    record = {
        "TICKER": ticker,
        "MARKET_COMPANY_NAME": asset["COMPANY_NAME"],
        "MARKET_SECTOR": asset["SECTOR"],
        "CVM_CODE": candidate_code,
        "CNPJ_NORMALIZED": pd.NA,
        "CVM_COMPANY_NAME": pd.NA,
        "MAPPING_STATUS": "UNRESOLVED",
        "MAPPING_SOURCE": "CANDIDATE_REFERENCE"
    }

    if len(registry_match) == 1:

        matched = registry_match.iloc[0]

        record.update({
            "CNPJ_NORMALIZED":
                matched["CNPJ_NORMALIZED"],
            "CVM_COMPANY_NAME":
                matched["COMPANY_NAME"],
            "MAPPING_STATUS":
                "CANDIDATE_REQUIRES_VERIFICATION"
        })

    elif len(registry_match) > 1:

        record[
            "MAPPING_STATUS"
        ] = "REVIEW_MULTIPLE_REGISTRY_MATCHES"

    candidate_records_08d.append(
        record
    )

df_08d_mapping_candidates = pd.DataFrame(
    candidate_records_08d
)

df_08d_mapping_candidates[
    "CVM_CODE"
] = pd.to_numeric(
    df_08d_mapping_candidates[
        "CVM_CODE"
    ],
    errors="coerce"
).astype("Int64")


# =============================================================================
# 11. VERIFIED MAPPING FILE
# =============================================================================

VERIFIED_MAPPING_COLUMNS_08D = [
    "TICKER",
    "CNPJ_NORMALIZED",
    "CVM_CODE",
    "MAPPING_STATUS",
    "MAPPING_SOURCE"
]

df_08d_verified_mapping = pd.DataFrame(
    columns=VERIFIED_MAPPING_COLUMNS_08D
)

df_08d_mapping_file_rejected = pd.DataFrame()

if MAPPING_FILE_08D.exists():

    mapping_file = pd.read_csv(
        MAPPING_FILE_08D,
        dtype=str,
        encoding="utf-8-sig"
    )

    mapping_file.columns = (
        mapping_file.columns
        .str.strip()
        .str.upper()
    )

    if (
        "CNPJ" in mapping_file.columns
        and "CNPJ_NORMALIZED"
        not in mapping_file.columns
    ):

        mapping_file = mapping_file.rename(
            columns={
                "CNPJ": "CNPJ_NORMALIZED"
            }
        )

    validate_columns_08d(
        mapping_file,
        [
            "TICKER",
            "CNPJ_NORMALIZED",
            "CVM_CODE",
            "MAPPING_STATUS"
        ],
        MAPPING_FILE_08D.name
    )

    mapping_file["TICKER"] = (
        mapping_file["TICKER"]
        .map(normalize_ticker_08d)
    )

    mapping_file["CNPJ_NORMALIZED"] = (
        mapping_file["CNPJ_NORMALIZED"]
        .map(normalize_cnpj_08d)
    )

    mapping_file["CVM_CODE"] = pd.to_numeric(
        mapping_file["CVM_CODE"],
        errors="coerce"
    ).astype("Int64")

    mapping_file["MAPPING_STATUS"] = (
        mapping_file["MAPPING_STATUS"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    if "MAPPING_SOURCE" not in (
        mapping_file.columns
    ):

        mapping_file[
            "MAPPING_SOURCE"
        ] = pd.NA

    mapping_file = mapping_file.drop_duplicates()

    valid_pairs = df_08d_registry[
        COMPANY_KEYS_08D
    ].drop_duplicates().assign(
        REGISTRY_PAIR_VALID=True
    )

    mapping_file = mapping_file.merge(
        valid_pairs,
        on=COMPANY_KEYS_08D,
        how="left",
        validate="many_to_one"
    )

    ticker_conflicts = mapping_file.duplicated(
        "TICKER",
        keep=False
    )

    verified_mask = (
        mapping_file[
            "MAPPING_STATUS"
        ].eq("VERIFIED")
        &
        mapping_file[
            "REGISTRY_PAIR_VALID"
        ].eq(True)
        &
        mapping_file[
            "MAPPING_SOURCE"
        ].fillna("").str.strip().ne("")
        &
        ~ticker_conflicts
        &
        mapping_file[
            "TICKER"
        ].isin(
            df_08d_asset_universe["TICKER"]
        )
    )

    df_08d_verified_mapping = (
        mapping_file.loc[
            verified_mask,
            VERIFIED_MAPPING_COLUMNS_08D
        ].copy()
    )

    df_08d_mapping_file_rejected = (
        mapping_file.loc[
            ~verified_mask
        ].copy()
    )

else:

    print(
        "\nVerified mapping file not found."
    )

    print(
        "Candidate mappings will remain unverified."
    )

df_08d_mapping_review = (
    df_08d_mapping_candidates.merge(
        df_08d_verified_mapping[
            ["TICKER"]
        ].assign(
            VERIFIED_MAPPING_AVAILABLE=True
        ),
        on="TICKER",
        how="left",
        validate="one_to_one"
    )
)

df_08d_mapping_review[
    "VERIFIED_MAPPING_AVAILABLE"
] = df_08d_mapping_review[
    "VERIFIED_MAPPING_AVAILABLE"
].eq(True)

print("\n" + "=" * 90)

print("CVM / B3 MAPPING STATUS")

print("=" * 90)

print(
    df_08d_mapping_review[
        [
            "TICKER",
            "CVM_CODE",
            "CVM_COMPANY_NAME",
            "MAPPING_STATUS",
            "VERIFIED_MAPPING_AVAILABLE"
        ]
    ].to_string(index=False)
)


# =============================================================================
# 12. HISTORICAL MARKET PRICE EXTRACTION
# =============================================================================

market_source_08d = SOURCE_OBJECTS_08D[
    "df_market_data"
].copy()

ticker_column_08d = find_column_08d(
    market_source_08d,
    [
        "TICKER",
        "SYMBOL"
    ]
)

date_column_08d = find_column_08d(
    market_source_08d,
    [
        "DATE",
        "TRADE_DATE",
        "REFERENCE_DATE",
        "DATETIME"
    ]
)

close_column_08d = find_column_08d(
    market_source_08d,
    [
        "CLOSE",
        "CLOSE_PRICE",
        "PRICE_CLOSE"
    ]
)

adjusted_column_08d = find_column_08d(
    market_source_08d,
    [
        "ADJ_CLOSE",
        "ADJ CLOSE",
        "ADJUSTED_CLOSE",
        "ADJUSTED_PRICE"
    ]
)

if date_column_08d is None:

    if isinstance(
        market_source_08d.index,
        pd.DatetimeIndex
    ):

        market_source_08d[
            "MARKET_DATE_08D"
        ] = market_source_08d.index

        date_column_08d = "MARKET_DATE_08D"

if any(
    column is None
    for column in [
        ticker_column_08d,
        date_column_08d,
        close_column_08d
    ]
):

    raise KeyError(
        "Market price schema could not be resolved. "
        f"Available columns: "
        f"{market_source_08d.columns.tolist()}"
    )

df_08d_market_prices = pd.DataFrame({
    "TICKER":
        market_source_08d[
            ticker_column_08d
        ].map(normalize_ticker_08d),

    "MARKET_DATE":
        pd.to_datetime(
            market_source_08d[
                date_column_08d
            ],
            errors="coerce",
            utc=True
        ).dt.tz_convert(None).dt.normalize(),

    "MARKET_PRICE":
        numeric_08d(
            market_source_08d[
                close_column_08d
            ]
        )
})

if adjusted_column_08d is not None:

    df_08d_market_prices[
        "ADJUSTED_CLOSE"
    ] = numeric_08d(
        market_source_08d[
            adjusted_column_08d
        ]
    )

else:

    df_08d_market_prices[
        "ADJUSTED_CLOSE"
    ] = np.nan

df_08d_market_prices = (
    df_08d_market_prices.loc[
        df_08d_market_prices[
            "MARKET_DATE"
        ].le(AS_OF_DATE_08D)
        &
        df_08d_market_prices[
            "MARKET_PRICE"
        ].gt(0)
    ].drop_duplicates().copy()
)

market_duplicate_mask_08d = (
    df_08d_market_prices.duplicated(
        [
            "TICKER",
            "MARKET_DATE"
        ],
        keep=False
    )
)

df_08d_price_conflicts = (
    df_08d_market_prices.loc[
        market_duplicate_mask_08d
    ].copy()
)

df_08d_market_prices = (
    df_08d_market_prices.loc[
        ~market_duplicate_mask_08d
    ].copy()
)

df_08d_latest_prices = (
    df_08d_market_prices.sort_values(
        "MARKET_DATE"
    ).groupby(
        "TICKER",
        as_index=False
    ).tail(1).copy()
)

df_08d_latest_prices[
    "PRICE_STALENESS_DAYS"
] = (
    AS_OF_DATE_08D
    -
    df_08d_latest_prices["MARKET_DATE"]
).dt.days

df_08d_latest_prices[
    "PRICE_STATUS"
] = np.where(
    df_08d_latest_prices[
        "PRICE_STALENESS_DAYS"
    ].le(MAX_PRICE_STALENESS_DAYS_08D),
    "RECENT_OBSERVED_CLOSE",
    "REVIEW_STALE_PRICE"
)


# =============================================================================
# 13. INDIVIDUAL MARKET BETA
# =============================================================================

# Recalculate beta from existing adjusted-price returns.
# No additional market-data extraction is required.

returns_08d = SOURCE_OBJECTS_08D[
    "df_daily_returns"
].copy()

if not isinstance(
    returns_08d.index,
    pd.DatetimeIndex
):

    returns_08d.index = pd.to_datetime(
        returns_08d.index,
        errors="coerce"
    )

if returns_08d.index.tz is not None:

    returns_08d.index = (
        returns_08d.index.tz_convert(None)
    )

returns_08d = returns_08d.loc[
    returns_08d.index.notna()
].sort_index()

if returns_08d.index.duplicated().any():

    raise ValueError(
        "Duplicate return dates detected."
    )

returns_08d.columns = [
    normalize_ticker_08d(column)
    for column in returns_08d.columns
]

if returns_08d.columns.duplicated().any():

    raise ValueError(
        "Duplicate normalized ticker columns."
    )

returns_08d = returns_08d.loc[
    returns_08d.index.normalize()
    <= AS_OF_DATE_08D
]

if BENCHMARK_08D not in returns_08d.columns:

    raise KeyError(
        "Ibovespa benchmark not found in "
        "df_daily_returns."
    )

beta_records_08d = []

for ticker in df_08d_asset_universe["TICKER"]:

    record = {
        "TICKER": ticker,
        "BETA": np.nan,
        "BETA_252D": np.nan,
        "OBSERVATIONS": 0,
        "ANNUALIZED_VOLATILITY_PCT": np.nan,
        "CORRELATION_IBOVESPA": np.nan,
        "R_SQUARED": np.nan,
        "BETA_START_DATE": pd.NaT,
        "BETA_END_DATE": pd.NaT,
        "BETA_STATUS": "UNAVAILABLE"
    }

    if ticker not in returns_08d.columns:

        beta_records_08d.append(record)

        continue

    pair = returns_08d[
        [
            ticker,
            BENCHMARK_08D
        ]
    ].apply(
        pd.to_numeric,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    record[
        "OBSERVATIONS"
    ] = len(pair)

    if len(pair) < MIN_BETA_OBSERVATIONS_08D:

        record[
            "BETA_STATUS"
        ] = "INSUFFICIENT_OBSERVATIONS"

        beta_records_08d.append(record)

        continue

    benchmark_variance = pair[
        BENCHMARK_08D
    ].var(ddof=1)

    if (
        not np.isfinite(benchmark_variance)
        or benchmark_variance <= 0
    ):

        record[
            "BETA_STATUS"
        ] = "INVALID_BENCHMARK_VARIANCE"

        beta_records_08d.append(record)

        continue

    beta = (
        pair[ticker].cov(
            pair[BENCHMARK_08D]
        )
        /
        benchmark_variance
    )

    recent_pair = pair.tail(
        TRADING_DAYS_08D
    )

    recent_variance = recent_pair[
        BENCHMARK_08D
    ].var(ddof=1)

    beta_recent = (
        recent_pair[ticker].cov(
            recent_pair[BENCHMARK_08D]
        )
        /
        recent_variance
        if recent_variance > 0
        else np.nan
    )

    correlation = pair[
        ticker
    ].corr(
        pair[BENCHMARK_08D]
    )

    volatility = (
        pair[ticker].std(ddof=1)
        *
        np.sqrt(TRADING_DAYS_08D)
        *
        100
    )

    record.update({
        "BETA": beta,
        "BETA_252D": beta_recent,
        "ANNUALIZED_VOLATILITY_PCT":
            volatility,
        "CORRELATION_IBOVESPA":
            correlation,
        "R_SQUARED":
            correlation ** 2,
        "BETA_START_DATE":
            pair.index.min(),
        "BETA_END_DATE":
            pair.index.max(),
        "BETA_STATUS":
            "ESTIMATED_FROM_MARKET_RETURNS"
    })

    beta_records_08d.append(
        record
    )

df_08d_beta = pd.DataFrame(
    beta_records_08d
)

print("\n" + "=" * 90)

print("INDIVIDUAL SECURITY BETA")

print("=" * 90)

print(
    df_08d_beta[
        [
            "TICKER",
            "BETA",
            "BETA_252D",
            "OBSERVATIONS",
            "BETA_STATUS"
        ]
    ].round(4).to_string(index=False)
)


# =============================================================================
# 14. RISK-FREE RATE
# =============================================================================

macro_source_08d = SOURCE_OBJECTS_08D[
    "df_macro_long"
].copy()

validate_columns_08d(
    macro_source_08d,
    [
        "INDICATOR",
        "REFERENCE_DATE",
        "VALUE",
        "QUALITY_STATUS"
    ],
    "df_macro_long"
)

rf_source_08d = macro_source_08d.loc[
    macro_source_08d[
        "INDICATOR"
    ].eq("SELIC_ANNUALIZED")
    &
    macro_source_08d[
        "QUALITY_STATUS"
    ].eq("PASSED_BASIC_CHECKS")
].copy()

rf_source_08d[
    "REFERENCE_DATE"
] = pd.to_datetime(
    rf_source_08d[
        "REFERENCE_DATE"
    ],
    errors="coerce"
)

rf_source_08d[
    "VALUE"
] = numeric_08d(
    rf_source_08d["VALUE"]
)

rf_source_08d = rf_source_08d.loc[
    rf_source_08d[
        "REFERENCE_DATE"
    ].le(AS_OF_DATE_08D)
    &
    rf_source_08d[
        "VALUE"
    ].between(0, 100)
].sort_values(
    "REFERENCE_DATE"
)

RISK_FREE_RATE_08D = np.nan

RISK_FREE_DATE_08D = pd.NaT

RISK_FREE_STATUS_08D = "UNAVAILABLE"

if not rf_source_08d.empty:

    latest_rf = rf_source_08d.iloc[-1]

    RISK_FREE_DATE_08D = (
        latest_rf["REFERENCE_DATE"]
    )

    rf_staleness = (
        AS_OF_DATE_08D
        -
        RISK_FREE_DATE_08D
    ).days

    if (
        rf_staleness
        <= MAX_RF_STALENESS_DAYS_08D
    ):

        RISK_FREE_RATE_08D = (
            float(latest_rf["VALUE"]) / 100
        )

        RISK_FREE_STATUS_08D = (
            "SELIC_ANNUALIZED_PROXY"
        )

    else:

        RISK_FREE_STATUS_08D = (
            "REVIEW_STALE_RISK_FREE_RATE"
        )

print("\nRisk-free rate status:")

print(RISK_FREE_STATUS_08D)

print(
    "Risk-free rate (%):",
    RISK_FREE_RATE_08D * 100
)


# =============================================================================
# 15. INDIVIDUAL SECURITY CAPM
# =============================================================================

capm_records_08d = []

for _, security in df_08d_beta.iterrows():

    for scenario, erp in (
        ERP_SCENARIOS_08D.items()
    ):

        beta = security["BETA"]

        cost_of_equity = (
            RISK_FREE_RATE_08D
            +
            beta * erp
            if (
                np.isfinite(beta)
                and np.isfinite(
                    RISK_FREE_RATE_08D
                )
            )
            else np.nan
        )

        capm_records_08d.append({
            "TICKER":
                security["TICKER"],
            "SCENARIO":
                scenario,
            "BETA":
                beta,
            "RISK_FREE_RATE_PCT":
                RISK_FREE_RATE_08D * 100,
            "EQUITY_RISK_PREMIUM_PCT":
                erp * 100,
            "COST_OF_EQUITY_PCT":
                cost_of_equity * 100,
            "RISK_FREE_DATE":
                RISK_FREE_DATE_08D,
            "CAPM_STATUS":
                "SCENARIO_ESTIMATE"
                if np.isfinite(cost_of_equity)
                else "UNAVAILABLE"
        })

df_08d_capm = pd.DataFrame(
    capm_records_08d
)


# =============================================================================
# 16. OPTIONAL YAHOO FINANCE METADATA
# =============================================================================

metadata_records_08d = []

metadata_errors_08d = []

if ENABLE_MARKET_METADATA_API_08D:

    if not DEPENDENCIES_08D.exists():

        raise FileNotFoundError(
            "Project-local dependencies directory "
            "not found."
        )

    if str(DEPENDENCIES_08D) not in sys.path:

        sys.path.append(
            str(DEPENDENCIES_08D)
        )

    import yfinance as yf

    for ticker in (
        df_08d_asset_universe["TICKER"]
    ):

        try:

            API_REQUEST_COUNTER_08D += 1

            security = yf.Ticker(ticker)

            info = security.get_info()

            metadata_records_08d.append({
                "TICKER":
                    ticker,
                "YAHOO_COMPANY_NAME":
                    info.get("longName"),
                "MARKET_CAP_REPORTED":
                    info.get("marketCap"),
                "SHARES_OUTSTANDING_REPORTED":
                    info.get("sharesOutstanding"),
                "FLOAT_SHARES_REPORTED":
                    info.get("floatShares"),
                "REPORTED_CURRENCY":
                    info.get("currency"),
                "REPORTED_EXCHANGE":
                    info.get("exchange"),
                "COLLECTION_TIMESTAMP":
                    pd.Timestamp.now(),
                "METADATA_STATUS":
                    "REPORTED_UNVERIFIED"
            })

        except Exception as error:

            metadata_errors_08d.append({
                "TICKER": ticker,
                "ERROR": str(error)
            })

        time.sleep(0.5)

METADATA_COLUMNS_08D = [
    "TICKER",
    "YAHOO_COMPANY_NAME",
    "MARKET_CAP_REPORTED",
    "SHARES_OUTSTANDING_REPORTED",
    "FLOAT_SHARES_REPORTED",
    "REPORTED_CURRENCY",
    "REPORTED_EXCHANGE",
    "COLLECTION_TIMESTAMP",
    "METADATA_STATUS"
]

df_08d_market_metadata = pd.DataFrame(
    metadata_records_08d,
    columns=METADATA_COLUMNS_08D
)

df_08d_metadata_errors = pd.DataFrame(
    metadata_errors_08d,
    columns=[
        "TICKER",
        "ERROR"
    ]
)

# Reported Yahoo Finance market capitalization and
# shares outstanding are not automatically treated as
# verified issuer-level share structure.


# =============================================================================
# 17. VERIFIED SHARE STRUCTURE
# =============================================================================

SHARE_STRUCTURE_COLUMNS_08D = [
    "TICKER",
    "CNPJ_NORMALIZED",
    "CVM_CODE",
    "SHARE_CLASS",
    "TOTAL_ISSUER_SHARES",
    "CLASS_OUTSTANDING_SHARES",
    "SHARE_REFERENCE_DATE",
    "ECONOMIC_RIGHTS_STATUS",
    "SHARE_STRUCTURE_STATUS",
    "SHARE_STRUCTURE_SOURCE"
]

df_08d_share_structure = pd.DataFrame(
    columns=SHARE_STRUCTURE_COLUMNS_08D
)

df_08d_share_structure_rejected = pd.DataFrame()

if SHARE_STRUCTURE_FILE_08D.exists():

    share_file = pd.read_csv(
        SHARE_STRUCTURE_FILE_08D,
        dtype=str,
        encoding="utf-8-sig"
    )

    validate_columns_08d(
        share_file,
        SHARE_STRUCTURE_COLUMNS_08D,
        SHARE_STRUCTURE_FILE_08D.name
    )

    share_file["TICKER"] = (
        share_file["TICKER"]
        .map(normalize_ticker_08d)
    )

    share_file["CNPJ_NORMALIZED"] = (
        share_file["CNPJ_NORMALIZED"]
        .map(normalize_cnpj_08d)
    )

    share_file["CVM_CODE"] = pd.to_numeric(
        share_file["CVM_CODE"],
        errors="coerce"
    ).astype("Int64")

    for column in [
        "TOTAL_ISSUER_SHARES",
        "CLASS_OUTSTANDING_SHARES"
    ]:

        share_file[column] = numeric_08d(
            share_file[column]
        )

    share_file[
        "SHARE_REFERENCE_DATE"
    ] = pd.to_datetime(
        share_file["SHARE_REFERENCE_DATE"],
        errors="coerce"
    )

    share_file = share_file.drop_duplicates()

    verified_share_mask = (
        share_file[
            "SHARE_STRUCTURE_STATUS"
        ].eq("VERIFIED")
        &
        share_file[
            "TOTAL_ISSUER_SHARES"
        ].gt(0)
        &
        share_file[
            "CLASS_OUTSTANDING_SHARES"
        ].gt(0)
        &
        share_file[
            "CLASS_OUTSTANDING_SHARES"
        ].le(
            share_file[
                "TOTAL_ISSUER_SHARES"
            ]
        )
        &
        share_file[
            "SHARE_REFERENCE_DATE"
        ].le(AS_OF_DATE_08D)
        &
        share_file[
            "SHARE_STRUCTURE_SOURCE"
        ].fillna("").str.strip().ne("")
        &
        ~share_file.duplicated(
            "TICKER",
            keep=False
        )
    )

    df_08d_share_structure = (
        share_file.loc[
            verified_share_mask,
            SHARE_STRUCTURE_COLUMNS_08D
        ].copy()
    )

    df_08d_share_structure_rejected = (
        share_file.loc[
            ~verified_share_mask
        ].copy()
    )


# =============================================================================
# 18. SECURITY MARKET INTELLIGENCE PANEL
# =============================================================================

df_08d_security_panel = (
    df_08d_asset_universe[
        [
            "TICKER",
            "COMPANY_NAME",
            "SECTOR"
        ]
    ].rename(
        columns={
            "COMPANY_NAME":
                "MARKET_COMPANY_NAME",
            "SECTOR":
                "MARKET_SECTOR"
        }
    )
)

df_08d_security_panel = (
    df_08d_security_panel.merge(
        df_08d_latest_prices,
        on="TICKER",
        how="left",
        validate="one_to_one"
    ).merge(
        df_08d_beta,
        on="TICKER",
        how="left",
        validate="one_to_one"
    )
)

base_capm_08d = df_08d_capm.loc[
    df_08d_capm[
        "SCENARIO"
    ].eq("BASE"),
    [
        "TICKER",
        "RISK_FREE_RATE_PCT",
        "EQUITY_RISK_PREMIUM_PCT",
        "COST_OF_EQUITY_PCT",
        "CAPM_STATUS"
    ]
].copy()

df_08d_security_panel = (
    df_08d_security_panel.merge(
        base_capm_08d,
        on="TICKER",
        how="left",
        validate="one_to_one"
    )
)

df_08d_security_panel = (
    df_08d_security_panel.merge(
        df_08d_market_metadata,
        on="TICKER",
        how="left",
        validate="one_to_one"
    )
)

df_08d_security_panel[
    "MARKET_DATA_READY"
] = (
    df_08d_security_panel[
        "PRICE_STATUS"
    ].eq("RECENT_OBSERVED_CLOSE")
    &
    df_08d_security_panel[
        "BETA_STATUS"
    ].eq(
        "ESTIMATED_FROM_MARKET_RETURNS"
    )
)


# =============================================================================
# 19. VERIFIED CORPORATE MARKET INTEGRATION
# =============================================================================

df_08d_verified_mapping[
    "CVM_CODE"
] = pd.to_numeric(
    df_08d_verified_mapping[
        "CVM_CODE"
    ],
    errors="coerce"
).astype("Int64")

df_08d_verified_mapping[
    "CNPJ_NORMALIZED"
] = df_08d_verified_mapping[
    "CNPJ_NORMALIZED"
].astype("object")

df_08d_company_market = (
    df_08d_verified_mapping.merge(
        df_08d_security_panel,
        on="TICKER",
        how="inner",
        validate="one_to_one"
    ).merge(
        df_08d_financial,
        on=COMPANY_KEYS_08D,
        how="left",
        validate="many_to_one"
    )
)

df_08d_share_structure[
    "CVM_CODE"
] = pd.to_numeric(
    df_08d_share_structure[
        "CVM_CODE"
    ],
    errors="coerce"
).astype("Int64")

df_08d_share_structure[
    "CNPJ_NORMALIZED"
] = df_08d_share_structure[
    "CNPJ_NORMALIZED"
].astype("object")

df_08d_company_market = (
    df_08d_company_market.merge(
        df_08d_share_structure,
        on=[
            "TICKER"
        ] + COMPANY_KEYS_08D,
        how="left",
        validate="one_to_one"
    )
)

for column in [
    "TOTAL_ISSUER_SHARES",
    "CLASS_OUTSTANDING_SHARES"
]:

    df_08d_company_market[column] = numeric_08d(
        df_08d_company_market[column]
    )

df_08d_company_market[
    "SHARE_REFERENCE_DATE"
] = pd.to_datetime(
    df_08d_company_market[
        "SHARE_REFERENCE_DATE"
    ],
    errors="coerce"
)

df_08d_company_market[
    "SHARE_STRUCTURE_AGE_DAYS"
] = (
    AS_OF_DATE_08D
    -
    df_08d_company_market[
        "SHARE_REFERENCE_DATE"
    ]
).dt.days


# =============================================================================
# 20. CORPORATE MARKET CAPITALIZATION
# =============================================================================

# Single-class issuers can be valued using:
# Market Price x Total Issuer Shares.
#
# Multiple-class issuers require the sum of
# class-specific market capitalizations.
#
# Units must be decomposed into their underlying shares.
#
# This initial implementation does not automatically
# aggregate multiple share classes or units.

df_08d_company_market[
    "SINGLE_CLASS_VERIFIED"
] = (
    df_08d_company_market[
        "SHARE_STRUCTURE_STATUS"
    ].eq("VERIFIED")
    &
    df_08d_company_market[
        "ECONOMIC_RIGHTS_STATUS"
    ].eq("SINGLE_CLASS_VERIFIED")
    &
    df_08d_company_market[
        "TOTAL_ISSUER_SHARES"
    ].eq(
        df_08d_company_market[
            "CLASS_OUTSTANDING_SHARES"
        ]
    )
    &
    df_08d_company_market[
        "SHARE_CLASS"
    ].isin([
        "ON",
        "PN"
    ])
    &
    df_08d_company_market[
        "SHARE_STRUCTURE_AGE_DAYS"
    ].between(0, 90)
)

df_08d_company_market[
    "MARKET_CAP_CALCULATED"
] = (
    df_08d_company_market[
        "MARKET_PRICE"
    ]
    *
    df_08d_company_market[
        "TOTAL_ISSUER_SHARES"
    ]
).where(
    df_08d_company_market[
        "SINGLE_CLASS_VERIFIED"
    ]
    &
    df_08d_company_market[
        "PRICE_STATUS"
    ].eq("RECENT_OBSERVED_CLOSE")
)

df_08d_company_market[
    "MARKET_CAP_STATUS"
] = np.where(
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ].notna(),
    "VERIFIED_INPUT_CALCULATION",
    "PENDING_SHARE_STRUCTURE"
)


# =============================================================================
# 21. MARKET ENTERPRISE VALUE AND MULTIPLES
# =============================================================================

df_08d_company_market[
    "MARKET_ENTERPRISE_VALUE_PROXY"
] = (
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ]
    +
    df_08d_company_market[
        "NET_DEBT"
    ]
)

df_08d_company_market[
    "PE_RATIO"
] = safe_divide_08d(
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ],
    df_08d_company_market[
        "NET_INCOME"
    ]
)

df_08d_company_market[
    "PB_RATIO"
] = safe_divide_08d(
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ],
    df_08d_company_market[
        "TOTAL_EQUITY"
    ]
)

df_08d_company_market[
    "EV_EBITDA_PROXY"
] = safe_divide_08d(
    df_08d_company_market[
        "MARKET_ENTERPRISE_VALUE_PROXY"
    ],
    df_08d_company_market[
        "EBITDA_EXPANDED_08C"
    ]
).where(
    df_08d_company_market[
        "MARKET_ENTERPRISE_VALUE_PROXY"
    ].gt(0)
)

df_08d_company_market[
    "EV_REVENUE_PROXY"
] = safe_divide_08d(
    df_08d_company_market[
        "MARKET_ENTERPRISE_VALUE_PROXY"
    ],
    df_08d_company_market[
        "REVENUE"
    ]
).where(
    df_08d_company_market[
        "MARKET_ENTERPRISE_VALUE_PROXY"
    ].gt(0)
)

df_08d_company_market[
    "EV_EBIT_PROXY"
] = safe_divide_08d(
    df_08d_company_market[
        "MARKET_ENTERPRISE_VALUE_PROXY"
    ],
    df_08d_company_market[
        "EBIT"
    ]
).where(
    df_08d_company_market[
        "MARKET_ENTERPRISE_VALUE_PROXY"
    ].gt(0)
)

df_08d_company_market[
    "FCF_YIELD_PROXY_PCT"
] = (
    safe_divide_08d(
        df_08d_company_market[
            "FCF_EXPANDED_08C"
        ],
        df_08d_company_market[
            "MARKET_CAP_CALCULATED"
        ]
    ) * 100
)

df_08d_company_market[
    "EARNINGS_YIELD_PCT"
] = (
    safe_divide_08d(
        df_08d_company_market[
            "NET_INCOME"
        ],
        df_08d_company_market[
            "MARKET_CAP_CALCULATED"
        ]
    ) * 100
)

df_08d_company_market[
    "MULTIPLES_STATUS"
] = np.where(
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ].notna(),
    "HISTORICAL_FINANCIALS_MARKET_PRICE_PROXY",
    "UNAVAILABLE"
)


# =============================================================================
# 22. MARKET-BASED CAPITAL STRUCTURE
# =============================================================================

df_08d_company_market[
    "CAPITAL_STRUCTURE_TOTAL_PROXY"
] = (
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ]
    +
    df_08d_company_market[
        "GROSS_DEBT"
    ]
)

df_08d_company_market[
    "EQUITY_WEIGHT"
] = safe_divide_08d(
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ],
    df_08d_company_market[
        "CAPITAL_STRUCTURE_TOTAL_PROXY"
    ]
).where(
    df_08d_company_market[
        "GROSS_DEBT"
    ].ge(0)
)

df_08d_company_market[
    "DEBT_WEIGHT"
] = safe_divide_08d(
    df_08d_company_market[
        "GROSS_DEBT"
    ],
    df_08d_company_market[
        "CAPITAL_STRUCTURE_TOTAL_PROXY"
    ]
).where(
    df_08d_company_market[
        "GROSS_DEBT"
    ].ge(0)
)


# =============================================================================
# 23. COMPANY-SPECIFIC WACC SCENARIOS
# =============================================================================

wacc_records_08d = []

for _, company in (
    df_08d_company_market.iterrows()
):

    ticker = company["TICKER"]

    for scenario in [
        "BEAR",
        "BASE",
        "BULL"
    ]:

        beta = company["BETA"]

        equity_weight = company[
            "EQUITY_WEIGHT"
        ]

        debt_weight = company[
            "DEBT_WEIGHT"
        ]

        erp = ERP_SCENARIOS_08D[
            scenario
        ]

        debt_spread = (
            DEBT_SPREAD_SCENARIOS_08D[
                scenario
            ]
        )

        cost_of_equity = (
            RISK_FREE_RATE_08D
            +
            beta * erp
        )

        cost_of_debt = (
            RISK_FREE_RATE_08D
            +
            debt_spread
        )

        wacc = np.nan

        valid_inputs = all(
            pd.notna(value)
            and np.isfinite(value)
            for value in [
                cost_of_equity,
                cost_of_debt,
                equity_weight,
                debt_weight
            ]
        )

        if valid_inputs:

            if (
                0 <= equity_weight <= 1
                and 0 <= debt_weight <= 1
                and np.isclose(
                    equity_weight + debt_weight,
                    1
                )
            ):

                wacc = (
                    equity_weight
                    *
                    cost_of_equity
                    +
                    debt_weight
                    *
                    cost_of_debt
                    *
                    (1 - TAX_RATE_08D)
                )

        wacc_records_08d.append({
            "TICKER":
                ticker,
            "CNPJ_NORMALIZED":
                company["CNPJ_NORMALIZED"],
            "CVM_CODE":
                company["CVM_CODE"],
            "SCENARIO":
                scenario,
            "BETA":
                beta,
            "EQUITY_WEIGHT_PCT":
                equity_weight * 100,
            "DEBT_WEIGHT_PCT":
                debt_weight * 100,
            "COST_OF_EQUITY_PCT":
                cost_of_equity * 100,
            "COST_OF_DEBT_PROXY_PCT":
                cost_of_debt * 100,
            "TAX_RATE_SCENARIO_PCT":
                TAX_RATE_08D * 100,
            "WACC_INDIVIDUAL_SCENARIO_PCT":
                wacc * 100,
            "WACC_STATUS":
                "INDIVIDUAL_BETA_SCENARIO_WACC"
                if np.isfinite(wacc)
                else "UNAVAILABLE"
        })

WACC_COLUMNS_08D = [
    "TICKER",
    "CNPJ_NORMALIZED",
    "CVM_CODE",
    "SCENARIO",
    "BETA",
    "EQUITY_WEIGHT_PCT",
    "DEBT_WEIGHT_PCT",
    "COST_OF_EQUITY_PCT",
    "COST_OF_DEBT_PROXY_PCT",
    "TAX_RATE_SCENARIO_PCT",
    "WACC_INDIVIDUAL_SCENARIO_PCT",
    "WACC_STATUS"
]

df_08d_wacc = pd.DataFrame(
    wacc_records_08d,
    columns=WACC_COLUMNS_08D
)


# =============================================================================
# 24. ORIGINAL DCF REFERENCE
# =============================================================================

valuation_source_08d = SOURCE_OBJECTS_08D[
    "df_08_valuation"
].copy()

validate_columns_08d(
    valuation_source_08d,
    COMPANY_KEYS_08D + [
        "SCENARIO",
        "ENTERPRISE_VALUE",
        "EQUITY_VALUE_PROXY",
        "BETA_SOURCE",
        "WACC_PCT"
    ],
    "df_08_valuation"
)

valuation_source_08d[
    "CNPJ_NORMALIZED"
] = valuation_source_08d[
    "CNPJ_NORMALIZED"
].map(
    normalize_cnpj_08d
)

valuation_source_08d[
    "CVM_CODE"
] = pd.to_numeric(
    valuation_source_08d[
        "CVM_CODE"
    ],
    errors="coerce"
).astype("Int64")

df_08d_original_dcf = (
    valuation_source_08d.loc[
        valuation_source_08d[
            "SCENARIO"
        ].eq("BASE"),
        COMPANY_KEYS_08D + [
            "ENTERPRISE_VALUE",
            "EQUITY_VALUE_PROXY",
            "BETA_SOURCE",
            "WACC_PCT"
        ]
    ].rename(
        columns={
            "ENTERPRISE_VALUE":
                "ORIGINAL_DCF_EV",
            "EQUITY_VALUE_PROXY":
                "ORIGINAL_DCF_EQUITY",
            "BETA_SOURCE":
                "ORIGINAL_DCF_BETA_SOURCE",
            "WACC_PCT":
                "ORIGINAL_DCF_WACC_PCT"
        }
    )
)

if df_08d_original_dcf.duplicated(
    COMPANY_KEYS_08D
).any():

    raise ValueError(
        "Duplicate Base Case valuation identifiers."
    )

df_08d_company_market = (
    df_08d_company_market.merge(
        df_08d_original_dcf,
        on=COMPANY_KEYS_08D,
        how="left",
        validate="many_to_one"
    )
)


# =============================================================================
# 25. FAIR VALUE AND INVESTMENT READINESS
# =============================================================================

# Do not present an old generic-beta valuation as
# a newly individualized company valuation.
#
# The expanded DCF must first be recalculated
# using the new accounting inputs and individual WACC.

df_08d_company_market[
    "INDIVIDUALIZED_DCF_EV"
] = np.nan

df_08d_company_market[
    "INDIVIDUALIZED_DCF_EQUITY"
] = np.nan

df_08d_company_market[
    "FAIR_VALUE_PER_SHARE"
] = np.nan

df_08d_company_market[
    "UPSIDE_DOWNSIDE_PCT"
] = np.nan

df_08d_company_market[
    "MARGIN_OF_SAFETY_PCT"
] = np.nan

df_08d_company_market[
    "FAIR_VALUE_STATUS"
] = (
    "PENDING_INDIVIDUALIZED_DCF_RECALCULATION"
)

df_08d_company_market[
    "INVESTMENT_RECOMMENDATION_READY"
] = False

df_08d_company_market[
    "POINT_IN_TIME_READY"
] = False

df_08d_company_market[
    "ML_READY"
] = False


# =============================================================================
# 26. TICKER LOOKUP MASTER
# =============================================================================

df_08d_ticker_lookup = (
    df_08d_mapping_review.merge(
        df_08d_security_panel[
            [
                "TICKER",
                "MARKET_PRICE",
                "MARKET_DATE",
                "BETA",
                "BETA_252D",
                "COST_OF_EQUITY_PCT"
            ]
        ],
        on="TICKER",
        how="left",
        validate="one_to_one"
    )
)

verified_lookup_08d = (
    df_08d_verified_mapping.rename(
        columns={
            "CVM_CODE":
                "VERIFIED_CVM_CODE",
            "CNPJ_NORMALIZED":
                "VERIFIED_CNPJ"
        }
    )[
        [
            "TICKER",
            "VERIFIED_CVM_CODE",
            "VERIFIED_CNPJ"
        ]
    ]
)

df_08d_ticker_lookup = (
    df_08d_ticker_lookup.merge(
        verified_lookup_08d,
        on="TICKER",
        how="left",
        validate="one_to_one"
    )
)

df_08d_ticker_lookup[
    "B3_TICKER"
] = df_08d_ticker_lookup[
    "TICKER"
].str.replace(
    r"\.SA$",
    "",
    regex=True
)


# =============================================================================
# 27. COVERAGE AND READINESS
# =============================================================================

security_population_08d = len(
    df_08d_security_panel
)

financial_population_08d = len(
    df_08d_financial
)

coverage_records_08d = []

security_metrics_08d = {
    "Market Price":
        df_08d_security_panel[
            "MARKET_PRICE"
        ].notna(),

    "Individual Beta":
        df_08d_security_panel[
            "BETA"
        ].notna(),

    "252-Day Beta":
        df_08d_security_panel[
            "BETA_252D"
        ].notna(),

    "CAPM":
        df_08d_security_panel[
            "COST_OF_EQUITY_PCT"
        ].notna(),

    "Verified CVM Mapping":
        df_08d_security_panel[
            "TICKER"
        ].isin(
            df_08d_verified_mapping[
                "TICKER"
            ]
        )
}

for metric, mask in (
    security_metrics_08d.items()
):

    available = int(mask.sum())

    coverage_records_08d.append({
        "METRIC": metric,
        "POPULATION_TYPE": "SECURITY",
        "POPULATION": security_population_08d,
        "AVAILABLE": available,
        "MISSING":
            security_population_08d - available,
        "COVERAGE_PCT":
            available / security_population_08d * 100
            if security_population_08d
            else np.nan
    })

corporate_metrics_08d = {
    "Verified Market Capitalization":
        "MARKET_CAP_CALCULATED",

    "Market Enterprise Value Proxy":
        "MARKET_ENTERPRISE_VALUE_PROXY",

    "P/E":
        "PE_RATIO",

    "P/B":
        "PB_RATIO",

    "EV/EBITDA":
        "EV_EBITDA_PROXY",

    "FCF Yield":
        "FCF_YIELD_PROXY_PCT",

    "Fair Value per Share":
        "FAIR_VALUE_PER_SHARE",

    "Upside / Downside":
        "UPSIDE_DOWNSIDE_PCT",

    "Margin of Safety":
        "MARGIN_OF_SAFETY_PCT"
}

for metric, column in (
    corporate_metrics_08d.items()
):

    available = len(
        df_08d_company_market.loc[
            df_08d_company_market[
                column
            ].notna(),
            COMPANY_KEYS_08D
        ].drop_duplicates()
    )

    coverage_records_08d.append({
        "METRIC": metric,
        "POPULATION_TYPE": "CORPORATE",
        "POPULATION": financial_population_08d,
        "AVAILABLE": available,
        "MISSING":
            financial_population_08d - available,
        "COVERAGE_PCT":
            available / financial_population_08d * 100
            if financial_population_08d
            else np.nan
    })

df_08d_coverage = pd.DataFrame(
    coverage_records_08d
)

df_08d_readiness = pd.DataFrame([
    {
        "COMPONENT": "Market price integration",
        "STATUS": "AVAILABLE_WHERE_OBSERVED"
    },
    {
        "COMPONENT": "Individual security beta",
        "STATUS": "PRELIMINARY_ESTIMATE"
    },
    {
        "COMPONENT": "CVM / CNPJ / ticker mapping",
        "STATUS": "DOCUMENTARY_VERIFICATION_REQUIRED"
    },
    {
        "COMPONENT": "Company share structure",
        "STATUS": "VERIFIED_INPUT_REQUIRED"
    },
    {
        "COMPONENT": "Multiple share classes and units",
        "STATUS": "PENDING_CLASS_LEVEL_AGGREGATION"
    },
    {
        "COMPONENT": "Cost of debt",
        "STATUS": "SCENARIO_PROXY"
    },
    {
        "COMPONENT": "Individualized WACC",
        "STATUS": "CONDITIONAL_SCENARIO"
    },
    {
        "COMPONENT": "Expanded DCF",
        "STATUS": "PENDING_SCRIPT_08_RECALCULATION"
    },
    {
        "COMPONENT": "Fair value per share",
        "STATUS": "PENDING"
    },
    {
        "COMPONENT": "Investment recommendation",
        "STATUS": "NOT_READY"
    }
])

print("\n" + "=" * 90)

print("MARKET VALUATION COVERAGE")

print("=" * 90)

print(
    df_08d_coverage.round(2)
    .to_string(index=False)
)


# =============================================================================
# 28. VALIDATION
# =============================================================================

validation_records_08d = []


def add_validation_08d(
    name,
    checks
):

    checks = pd.Series(
        checks,
        dtype="boolean"
    ).dropna()

    tested = len(checks)

    passed = int(checks.sum())

    failed = tested - passed

    status = (
        "NOT_TESTED"
        if tested == 0
        else "PASSED"
        if failed == 0
        else "FAILED"
    )

    validation_records_08d.append({
        "VALIDATION": name,
        "TESTED": tested,
        "PASSED": passed,
        "FAILED": failed,
        "STATUS": status
    })


add_validation_08d(
    "Unique security identifiers",
    [
        not df_08d_security_panel.duplicated(
            "TICKER"
        ).any()
    ]
)

add_validation_08d(
    "Corporate population preserved",
    [
        len(df_08d_financial)
        ==
        SOURCE_SHAPES_08D[
            "df_08c_enriched"
        ][0]
    ]
)

valid_prices_08d = (
    df_08d_security_panel[
        "MARKET_PRICE"
    ].notna()
)

add_validation_08d(
    "Positive observed market prices",
    df_08d_security_panel.loc[
        valid_prices_08d,
        "MARKET_PRICE"
    ].gt(0)
)

add_validation_08d(
    "Market observations not after reference date",
    df_08d_latest_prices[
        "MARKET_DATE"
    ].le(AS_OF_DATE_08D)
)

valid_beta_08d = (
    df_08d_beta["BETA"].notna()
)

add_validation_08d(
    "Minimum beta observations",
    df_08d_beta.loc[
        valid_beta_08d,
        "OBSERVATIONS"
    ].ge(
        MIN_BETA_OBSERVATIONS_08D
    )
)

valid_r2_08d = (
    df_08d_beta["R_SQUARED"].notna()
)

add_validation_08d(
    "R-squared between zero and one",
    df_08d_beta.loc[
        valid_r2_08d,
        "R_SQUARED"
    ].between(
        0,
        1 + 1e-10
    )
)

valid_capm_08d = (
    df_08d_capm[
        "COST_OF_EQUITY_PCT"
    ].notna()
)

expected_capm_08d = (
    df_08d_capm[
        "RISK_FREE_RATE_PCT"
    ]
    +
    df_08d_capm["BETA"]
    *
    df_08d_capm[
        "EQUITY_RISK_PREMIUM_PCT"
    ]
)

add_validation_08d(
    "CAPM accounting identity",
    np.isclose(
        df_08d_capm.loc[
            valid_capm_08d,
            "COST_OF_EQUITY_PCT"
        ],
        expected_capm_08d.loc[
            valid_capm_08d
        ]
    )
)

add_validation_08d(
    "No unverified corporate mapping accepted",
    df_08d_verified_mapping[
        "MAPPING_STATUS"
    ].eq("VERIFIED")
)

valid_weights_08d = (
    df_08d_company_market[
        "EQUITY_WEIGHT"
    ].notna()
    &
    df_08d_company_market[
        "DEBT_WEIGHT"
    ].notna()
)

add_validation_08d(
    "Capital structure weights sum to one",
    np.isclose(
        df_08d_company_market.loc[
            valid_weights_08d,
            "EQUITY_WEIGHT"
        ]
        +
        df_08d_company_market.loc[
            valid_weights_08d,
            "DEBT_WEIGHT"
        ],
        1
    )
)

valid_market_cap_08d = (
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ].notna()
)

add_validation_08d(
    "Market capitalization requires verified structure",
    df_08d_company_market.loc[
        valid_market_cap_08d,
        "SINGLE_CLASS_VERIFIED"
    ]
)

add_validation_08d(
    "Fair value remains blocked pending DCF",
    [
        df_08d_company_market[
            "FAIR_VALUE_PER_SHARE"
        ].isna().all()
    ]
)

add_validation_08d(
    "Original source dimensions preserved",
    [
        SOURCE_OBJECTS_08D[name].shape
        ==
        SOURCE_SHAPES_08D[name]
        for name in SOURCE_SHAPES_08D
    ]
)

for frame_name, frame in [
    (
        "Security panel",
        df_08d_security_panel
    ),
    (
        "Corporate market panel",
        df_08d_company_market
    ),
    (
        "WACC scenarios",
        df_08d_wacc
    )
]:

    numeric_frame = frame.select_dtypes(
        include=np.number
    )

    values = numeric_frame.to_numpy(
        dtype=float,
        na_value=np.nan
    )

    add_validation_08d(
        f"No infinite values - {frame_name}",
        [
            not np.isinf(values).any()
        ]
    )

df_08d_validation = pd.DataFrame(
    validation_records_08d
)

validation_failures_08d = int(
    df_08d_validation["FAILED"].sum()
)

validation_not_tested_08d = int(
    df_08d_validation[
        "STATUS"
    ].eq("NOT_TESTED").sum()
)

print("\n" + "=" * 90)

print("VALIDATION RESULTS")

print("=" * 90)

print(
    df_08d_validation.to_string(
        index=False
    )
)

if validation_failures_08d > 0:

    raise RuntimeError(
        "08D validation failures detected."
    )


# =============================================================================
# 29. ANALYTICAL PLOTS
# =============================================================================

plt.rcParams.update({
    "figure.figsize": (13, 7),
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "font.size": 10
})

COLOR_BLUE_08D = "#1565C0"

COLOR_GREEN_08D = "#00796B"

COLOR_RED_08D = "#C62828"

COLOR_ORANGE_08D = "#EF6C00"

COLOR_GREY_08D = "#607D8B"


# =============================================================================
# PLOT 187 - MARKET INTEGRATION COVERAGE
# =============================================================================

fig, ax = plt.subplots(
    figsize=(14, 9)
)

plot_data = df_08d_coverage.sort_values(
    "COVERAGE_PCT"
)

colors = np.where(
    plot_data[
        "POPULATION_TYPE"
    ].eq("SECURITY"),
    COLOR_BLUE_08D,
    COLOR_GREEN_08D
)

ax.barh(
    plot_data["METRIC"],
    plot_data["COVERAGE_PCT"],
    color=colors
)

ax.set_xlim(0, 105)

ax.set_xlabel(
    "Coverage within respective population (%)"
)

ax.set_title(
    "Market Valuation Integration | Data Coverage"
)

save_plot_08d(
    fig,
    "187_market_integration_coverage.png"
)


# =============================================================================
# PLOT 188 - CVM MAPPING STATUS
# =============================================================================

plot_data = (
    df_08d_mapping_review[
        "MAPPING_STATUS"
    ].value_counts()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    ax.barh(
        plot_data.index,
        plot_data.values,
        color=COLOR_GREY_08D
    )

    ax.set_xlabel(
        "Securities"
    )

    ax.set_title(
        "CVM / B3 Mapping Candidate Status"
    )

    save_plot_08d(
        fig,
        "188_cvm_b3_mapping_status.png"
    )

else:

    skip_plot_08d(
        188,
        "No mapping candidates"
    )


# =============================================================================
# PLOT 189 - MARKET PRICE SNAPSHOT
# =============================================================================

plot_data = (
    df_08d_security_panel.dropna(
        subset=["MARKET_PRICE"]
    ).sort_values(
        "MARKET_PRICE"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        plot_data["TICKER"],
        plot_data["MARKET_PRICE"],
        color=COLOR_BLUE_08D
    )

    ax.set_xlabel(
        "Observed closing price (BRL)"
    )

    ax.set_title(
        "B3 Securities | Market Price Snapshot"
    )

    save_plot_08d(
        fig,
        "189_market_price_snapshot.png"
    )

else:

    skip_plot_08d(
        189,
        "No observed market prices"
    )


# =============================================================================
# PLOT 190 - INDIVIDUAL MARKET BETA
# =============================================================================

plot_data = (
    df_08d_beta.dropna(
        subset=["BETA"]
    ).sort_values(
        "BETA"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        plot_data["TICKER"],
        plot_data["BETA"],
        color=np.where(
            plot_data["BETA"].gt(1),
            COLOR_ORANGE_08D,
            COLOR_BLUE_08D
        )
    )

    ax.axvline(
        1,
        linestyle="--",
        color="black",
        label="Market beta = 1"
    )

    ax.set_xlabel(
        "Historical market beta"
    )

    ax.set_title(
        "Individual Systematic Risk | B3 Securities"
    )

    ax.legend()

    save_plot_08d(
        fig,
        "190_individual_market_beta.png"
    )

else:

    skip_plot_08d(
        190,
        "No eligible beta estimates"
    )


# =============================================================================
# PLOT 191 - LONG-TERM VS RECENT BETA
# =============================================================================

plot_data = (
    df_08d_beta.dropna(
        subset=[
            "BETA",
            "BETA_252D"
        ]
    ).sort_values(
        "BETA"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(14, 10)
    )

    positions = np.arange(
        len(plot_data)
    )

    ax.barh(
        positions - 0.18,
        plot_data["BETA"],
        height=0.35,
        label="Full historical window",
        color=COLOR_BLUE_08D
    )

    ax.barh(
        positions + 0.18,
        plot_data["BETA_252D"],
        height=0.35,
        label="Last 252 observations",
        color=COLOR_GREEN_08D
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        plot_data["TICKER"]
    )

    ax.axvline(
        1,
        color="black",
        linestyle="--"
    )

    ax.set_xlabel("Beta")

    ax.set_title(
        "Systematic Risk Stability | Long-Term vs Recent"
    )

    ax.legend()

    save_plot_08d(
        fig,
        "191_long_term_vs_recent_beta.png"
    )

else:

    skip_plot_08d(
        191,
        "Insufficient paired beta estimates"
    )


# =============================================================================
# PLOT 192 - ANNUALIZED VOLATILITY
# =============================================================================

plot_data = (
    df_08d_beta.dropna(
        subset=[
            "ANNUALIZED_VOLATILITY_PCT"
        ]
    ).sort_values(
        "ANNUALIZED_VOLATILITY_PCT"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        plot_data["TICKER"],
        plot_data[
            "ANNUALIZED_VOLATILITY_PCT"
        ],
        color=COLOR_ORANGE_08D
    )

    ax.set_xlabel(
        "Annualized historical volatility (%)"
    )

    ax.set_title(
        "Total Market Risk | B3 Securities"
    )

    save_plot_08d(
        fig,
        "192_annualized_volatility.png"
    )

else:

    skip_plot_08d(
        192,
        "No volatility estimates"
    )


# =============================================================================
# PLOT 193 - BETA VS TOTAL VOLATILITY
# =============================================================================

plot_data = df_08d_beta.dropna(
    subset=[
        "BETA",
        "ANNUALIZED_VOLATILITY_PCT"
    ]
)

if len(plot_data) >= 3:

    fig, ax = plt.subplots()

    ax.scatter(
        plot_data["BETA"],
        plot_data[
            "ANNUALIZED_VOLATILITY_PCT"
        ],
        color=COLOR_BLUE_08D,
        alpha=0.75
    )

    for _, row in plot_data.iterrows():

        ax.annotate(
            row["TICKER"].replace(".SA", ""),
            (
                row["BETA"],
                row[
                    "ANNUALIZED_VOLATILITY_PCT"
                ]
            ),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points"
        )

    ax.axvline(
        1,
        linestyle="--",
        color="black"
    )

    ax.set_xlabel(
        "Systematic risk (beta)"
    )

    ax.set_ylabel(
        "Total volatility (%)"
    )

    ax.set_title(
        "Systematic Risk vs Total Market Risk"
    )

    save_plot_08d(
        fig,
        "193_beta_vs_total_volatility.png"
    )

else:

    skip_plot_08d(
        193,
        "Insufficient risk observations"
    )


# =============================================================================
# PLOT 194 - CORRELATION WITH IBOVESPA
# =============================================================================

plot_data = (
    df_08d_beta.dropna(
        subset=[
            "CORRELATION_IBOVESPA"
        ]
    ).sort_values(
        "CORRELATION_IBOVESPA"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        plot_data["TICKER"],
        plot_data[
            "CORRELATION_IBOVESPA"
        ],
        color=COLOR_GREEN_08D
    )

    ax.set_xlim(-1, 1)

    ax.set_xlabel(
        "Pearson correlation"
    )

    ax.set_title(
        "Security Correlation with Ibovespa"
    )

    save_plot_08d(
        fig,
        "194_correlation_ibovespa.png"
    )

else:

    skip_plot_08d(
        194,
        "No correlation estimates"
    )


# =============================================================================
# PLOT 195 - MARKET MODEL R-SQUARED
# =============================================================================

plot_data = (
    df_08d_beta.dropna(
        subset=["R_SQUARED"]
    ).sort_values(
        "R_SQUARED"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        plot_data["TICKER"],
        plot_data["R_SQUARED"] * 100,
        color=COLOR_GREY_08D
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel(
        "Explained return variance (%)"
    )

    ax.set_title(
        "Market Model | Coefficient of Determination"
    )

    save_plot_08d(
        fig,
        "195_market_model_r_squared.png"
    )

else:

    skip_plot_08d(
        195,
        "No R-squared estimates"
    )


# =============================================================================
# PLOT 196 - BASE CASE CAPM
# =============================================================================

plot_data = (
    df_08d_capm.loc[
        df_08d_capm[
            "SCENARIO"
        ].eq("BASE")
    ].dropna(
        subset=[
            "COST_OF_EQUITY_PCT"
        ]
    ).sort_values(
        "COST_OF_EQUITY_PCT"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        plot_data["TICKER"],
        plot_data[
            "COST_OF_EQUITY_PCT"
        ],
        color=COLOR_BLUE_08D
    )

    ax.axvline(
        RISK_FREE_RATE_08D * 100,
        color="black",
        linestyle="--",
        label="Selic proxy"
    )

    ax.set_xlabel(
        "Cost of equity scenario (%)"
    )

    ax.set_title(
        "Individual CAPM | Base Case"
    )

    ax.legend()

    save_plot_08d(
        fig,
        "196_individual_capm_base_case.png"
    )

else:

    skip_plot_08d(
        196,
        "CAPM inputs unavailable"
    )


# =============================================================================
# PLOT 197 - CAPM SCENARIO COMPARISON
# =============================================================================

plot_data = df_08d_capm.pivot(
    index="TICKER",
    columns="SCENARIO",
    values="COST_OF_EQUITY_PCT"
).dropna(
    how="all"
)

if not plot_data.empty:

    plot_data = plot_data.reindex(
        columns=[
            "BEAR",
            "BASE",
            "BULL"
        ]
    ).sort_values(
        "BASE"
    )

    fig, ax = plt.subplots(
        figsize=(15, 10)
    )

    plot_data.plot(
        kind="barh",
        ax=ax,
        color=[
            COLOR_RED_08D,
            COLOR_BLUE_08D,
            COLOR_GREEN_08D
        ]
    )

    ax.set_xlabel(
        "Cost of equity scenario (%)"
    )

    ax.set_title(
        "Individual CAPM | Bear, Base and Bull"
    )

    save_plot_08d(
        fig,
        "197_capm_scenario_comparison.png"
    )

else:

    skip_plot_08d(
        197,
        "No CAPM scenario estimates"
    )


# =============================================================================
# PLOT 198 - SECTOR BETA
# =============================================================================

plot_data = (
    df_08d_security_panel.dropna(
        subset=["BETA"]
    ).groupby(
        "MARKET_SECTOR"
    ).agg(
        MEDIAN_BETA=("BETA", "median"),
        SECURITIES=("TICKER", "size")
    ).sort_values(
        "MEDIAN_BETA"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    labels = [
        f"{sector} (n={int(row['SECURITIES'])})"
        for sector, row in plot_data.iterrows()
    ]

    ax.barh(
        labels,
        plot_data["MEDIAN_BETA"],
        color=COLOR_GREEN_08D
    )

    ax.axvline(
        1,
        color="black",
        linestyle="--"
    )

    ax.set_xlabel(
        "Median beta in pilot universe"
    )

    ax.set_title(
        "Sector Systematic Risk | Pilot Securities"
    )

    save_plot_08d(
        fig,
        "198_sector_market_beta.png"
    )

else:

    skip_plot_08d(
        198,
        "No sector beta observations"
    )


# =============================================================================
# PLOTS 199 TO 206 - CONDITIONAL CORPORATE MARKET METRICS
# =============================================================================

CONDITIONAL_PLOTS_08D = [
    (
        199,
        "MARKET_CAP_CALCULATED",
        "Verified Market Capitalization",
        "Market capitalization (BRL million)",
        "199_market_capitalization.png",
        1e6
    ),
    (
        200,
        "MARKET_ENTERPRISE_VALUE_PROXY",
        "Market Enterprise Value Proxy",
        "Enterprise value proxy (BRL million)",
        "200_market_enterprise_value.png",
        1e6
    ),
    (
        201,
        "PE_RATIO",
        "Price to Earnings",
        "P/E (x)",
        "201_price_earnings_ratio.png",
        1
    ),
    (
        202,
        "PB_RATIO",
        "Price to Book",
        "P/B (x)",
        "202_price_book_ratio.png",
        1
    ),
    (
        203,
        "EV_EBITDA_PROXY",
        "Enterprise Value to EBITDA",
        "EV/EBITDA proxy (x)",
        "203_ev_ebitda_ratio.png",
        1
    ),
    (
        204,
        "EV_REVENUE_PROXY",
        "Enterprise Value to Revenue",
        "EV/Revenue proxy (x)",
        "204_ev_revenue_ratio.png",
        1
    ),
    (
        205,
        "FCF_YIELD_PROXY_PCT",
        "Historical Free Cash Flow Yield Proxy",
        "FCF yield proxy (%)",
        "205_fcf_yield.png",
        1
    ),
    (
        206,
        "EARNINGS_YIELD_PCT",
        "Historical Earnings Yield",
        "Earnings yield (%)",
        "206_earnings_yield.png",
        1
    )
]

for (
    number,
    metric,
    title,
    xlabel,
    filename,
    divisor
) in CONDITIONAL_PLOTS_08D:

    plot_data = (
        df_08d_company_market.dropna(
            subset=[metric]
        ).nlargest(
            TOP_COMPANIES_08D,
            metric
        ).sort_values(
            metric
        )
    )

    if plot_data.empty:

        skip_plot_08d(
            number,
            "Verified corporate market inputs unavailable"
        )

        continue

    fig, ax = plt.subplots()

    ax.barh(
        plot_data["TICKER"],
        plot_data[metric] / divisor,
        color=COLOR_GREEN_08D
    )

    ax.set_xlabel(xlabel)

    ax.set_title(title)

    save_plot_08d(
        fig,
        filename
    )


# =============================================================================
# PLOT 207 - CAPITAL STRUCTURE
# =============================================================================

plot_data = (
    df_08d_company_market.dropna(
        subset=[
            "EQUITY_WEIGHT",
            "DEBT_WEIGHT"
        ]
    ).sort_values(
        "DEBT_WEIGHT"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    ax.barh(
        plot_data["TICKER"],
        plot_data["EQUITY_WEIGHT"] * 100,
        label="Market equity",
        color=COLOR_BLUE_08D
    )

    ax.barh(
        plot_data["TICKER"],
        plot_data["DEBT_WEIGHT"] * 100,
        left=plot_data["EQUITY_WEIGHT"] * 100,
        label="Historical gross debt",
        color=COLOR_ORANGE_08D
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel(
        "Capital structure proxy (%)"
    )

    ax.set_title(
        "Market-Based Corporate Capital Structure"
    )

    ax.legend()

    save_plot_08d(
        fig,
        "207_market_capital_structure.png"
    )

else:

    skip_plot_08d(
        207,
        "Verified capital structure unavailable"
    )


# =============================================================================
# PLOT 208 - INDIVIDUAL WACC
# =============================================================================

plot_data = (
    df_08d_wacc.loc[
        df_08d_wacc[
            "SCENARIO"
        ].eq("BASE")
    ].dropna(
        subset=[
            "WACC_INDIVIDUAL_SCENARIO_PCT"
        ]
    ).sort_values(
        "WACC_INDIVIDUAL_SCENARIO_PCT"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    ax.barh(
        plot_data["TICKER"],
        plot_data[
            "WACC_INDIVIDUAL_SCENARIO_PCT"
        ],
        color=COLOR_BLUE_08D
    )

    ax.set_xlabel(
        "Individualized WACC scenario (%)"
    )

    ax.set_title(
        "Corporate WACC | Individual Beta and Market Weights"
    )

    save_plot_08d(
        fig,
        "208_individual_company_wacc.png"
    )

else:

    skip_plot_08d(
        208,
        "Individual WACC inputs unavailable"
    )


# =============================================================================
# PLOT 209 - WACC SCENARIO COMPARISON
# =============================================================================

plot_data = df_08d_wacc.pivot(
    index="TICKER",
    columns="SCENARIO",
    values="WACC_INDIVIDUAL_SCENARIO_PCT"
).dropna(
    how="all"
)

if not plot_data.empty:

    plot_data = plot_data.reindex(
        columns=[
            "BEAR",
            "BASE",
            "BULL"
        ]
    )

    fig, ax = plt.subplots()

    plot_data.plot(
        kind="barh",
        ax=ax,
        color=[
            COLOR_RED_08D,
            COLOR_BLUE_08D,
            COLOR_GREEN_08D
        ]
    )

    ax.set_xlabel(
        "WACC scenario (%)"
    )

    ax.set_title(
        "Individual Corporate WACC | Scenario Analysis"
    )

    save_plot_08d(
        fig,
        "209_wacc_scenario_comparison.png"
    )

else:

    skip_plot_08d(
        209,
        "No complete WACC scenarios"
    )


# =============================================================================
# PLOT 210 - EXECUTIVE MARKET READINESS SCORECARD
# =============================================================================

fig, ax = plt.subplots(
    figsize=(15, 10)
)

ax.axis("off")

scorecard_08d = df_08d_coverage[
    [
        "METRIC",
        "POPULATION_TYPE",
        "AVAILABLE",
        "MISSING",
        "COVERAGE_PCT"
    ]
].copy()

scorecard_08d[
    "COVERAGE_PCT"
] = scorecard_08d[
    "COVERAGE_PCT"
].map(
    lambda value:
    f"{value:.2f}%"
)

table = ax.table(
    cellText=scorecard_08d.values,
    colLabels=[
        "Metric",
        "Population",
        "Available",
        "Missing",
        "Coverage"
    ],
    cellLoc="center",
    loc="center",
    colWidths=[
        0.36,
        0.20,
        0.13,
        0.13,
        0.18
    ]
)

table.auto_set_font_size(False)

table.set_fontsize(10)

table.scale(
    1,
    1.8
)

for (
    row,
    column
), cell in table.get_celld().items():

    if row == 0:

        cell.set_facecolor(
            "#16324F"
        )

        cell.set_text_props(
            color="white",
            weight="bold"
        )

    elif row % 2 == 0:

        cell.set_facecolor(
            "#E8F0F5"
        )

    else:

        cell.set_facecolor(
            "#F8FAFC"
        )

ax.set_title(
    "Market Valuation Integration | Executive Scorecard",
    fontsize=18,
    fontweight="bold",
    pad=25
)

save_plot_08d(
    fig,
    "210_market_valuation_executive_scorecard.png"
)


# =============================================================================
# 30. REPORT EXPORT
# =============================================================================

REPORTS_MAPPING_08D = {
    "08D_mapping_candidates.csv":
        df_08d_mapping_candidates,

    "08D_mapping_review.csv":
        df_08d_mapping_review,

    "08D_verified_mapping.csv":
        df_08d_verified_mapping,

    "08D_mapping_rejections.csv":
        df_08d_mapping_file_rejected,

    "08D_latest_market_prices.csv":
        df_08d_latest_prices,

    "08D_individual_beta.csv":
        df_08d_beta,

    "08D_capm_scenarios.csv":
        df_08d_capm,

    "08D_market_metadata.csv":
        df_08d_market_metadata,

    "08D_metadata_errors.csv":
        df_08d_metadata_errors,

    "08D_share_structure.csv":
        df_08d_share_structure,

    "08D_share_structure_rejections.csv":
        df_08d_share_structure_rejected,

    "08D_security_market_panel.csv":
        df_08d_security_panel,

    "08D_corporate_market_panel.csv":
        df_08d_company_market,

    "08D_wacc_scenarios.csv":
        df_08d_wacc,

    "08D_ticker_lookup.csv":
        df_08d_ticker_lookup,

    "08D_market_coverage.csv":
        df_08d_coverage,

    "08D_validation.csv":
        df_08d_validation,

    "08D_readiness.csv":
        df_08d_readiness
}

for filename, dataframe in (
    REPORTS_MAPPING_08D.items()
):

    save_report_08d(
        dataframe,
        filename
    )


# =============================================================================
# 31. CREATE REVIEW TEMPLATES
# =============================================================================

# These are parameter / verification templates.
# They are not raw historical data exports.
# Existing files are never overwritten.

if SAVE_OUTPUTS_08D:

    mapping_template_path = (
        INPUT_08D
        /
        "08D_mapping_review_template.csv"
    )

    if not mapping_template_path.exists():

        mapping_template = (
            df_08d_mapping_candidates[
                [
                    "TICKER",
                    "CNPJ_NORMALIZED",
                    "CVM_CODE",
                    "MARKET_COMPANY_NAME",
                    "CVM_COMPANY_NAME",
                    "MAPPING_STATUS",
                    "MAPPING_SOURCE"
                ]
            ].copy()
        )

        mapping_template.to_csv(
            mapping_template_path,
            index=False,
            encoding="utf-8-sig"
        )

    share_template_path = (
        INPUT_08D
        /
        "08D_share_structure_review_template.csv"
    )

    if not share_template_path.exists():

        pd.DataFrame(
            columns=SHARE_STRUCTURE_COLUMNS_08D
        ).to_csv(
            share_template_path,
            index=False,
            encoding="utf-8-sig"
        )


# =============================================================================
# 32. PUBLISH OUTPUTS TO SPYDER
# =============================================================================

shell_08d = get_ipython()

if shell_08d is not None:

    output_objects_08d = {
        name: value
        for name, value in list(
            globals().items()
        )
        if (
            name.startswith("df_08d_")
            and isinstance(
                value,
                pd.DataFrame
            )
        )
    }

    shell_08d.user_ns.update(
        output_objects_08d
    )


# =============================================================================
# 33. EXECUTIVE TICKER LOOKUP
# =============================================================================

print("\n" + "=" * 90)

print("B3 TICKER LOOKUP")

print("=" * 90)

print(
    df_08d_ticker_lookup[
        [
            "B3_TICKER",
            "CVM_CODE",
            "CVM_COMPANY_NAME",
            "MARKET_PRICE",
            "BETA",
            "COST_OF_EQUITY_PCT",
            "VERIFIED_MAPPING_AVAILABLE"
        ]
    ].round(4).to_string(
        index=False
    )
)


# =============================================================================
# 34. FINAL EXECUTION STATUS
# =============================================================================

execution_time_08d = (
    time.perf_counter()
    -
    START_TIME_08D
)

individual_wacc_count_08d = len(
    df_08d_wacc.loc[
        df_08d_wacc[
            "SCENARIO"
        ].eq("BASE")
        &
        df_08d_wacc[
            "WACC_INDIVIDUAL_SCENARIO_PCT"
        ].notna()
    ]
)

print("\n" + "=" * 90)

print("FINAL EXECUTION STATUS - SCRIPT 08D")

print("=" * 90)

print(
    "Corporate financial population:",
    financial_population_08d
)

print(
    "Expanded DCF eligible companies:",
    df_08d_financial[
        "DCF_ELIGIBLE_EXPANDED"
    ].eq(True).sum()
)

print(
    "Pilot securities:",
    security_population_08d
)

print(
    "Candidate CVM mappings:",
    df_08d_mapping_candidates[
        "MAPPING_STATUS"
    ].eq(
        "CANDIDATE_REQUIRES_VERIFICATION"
    ).sum()
)

print(
    "Verified CVM mappings:",
    len(df_08d_verified_mapping)
)

print(
    "Market prices available:",
    df_08d_security_panel[
        "MARKET_PRICE"
    ].notna().sum()
)

print(
    "Individual security beta estimates:",
    df_08d_beta[
        "BETA"
    ].notna().sum()
)

print(
    "Individual CAPM Base Case estimates:",
    base_capm_08d[
        "COST_OF_EQUITY_PCT"
    ].notna().sum()
)

print(
    "Verified corporate market integrations:",
    len(
        df_08d_company_market.loc[
            df_08d_company_market[
                "REVENUE"
            ].notna(),
            COMPANY_KEYS_08D
        ].drop_duplicates()
    )
)

print(
    "Verified market capitalization:",
    df_08d_company_market[
        "MARKET_CAP_CALCULATED"
    ].notna().sum()
)

print(
    "Individual WACC Base Case scenarios:",
    individual_wacc_count_08d
)

print(
    "Fair value per share available:",
    df_08d_company_market[
        "FAIR_VALUE_PER_SHARE"
    ].notna().sum()
)

print(
    "Upside / Downside available:",
    df_08d_company_market[
        "UPSIDE_DOWNSIDE_PCT"
    ].notna().sum()
)

print(
    "Metadata API ticker requests:",
    API_REQUEST_COUNTER_08D
)

print(
    "Metadata extraction errors:",
    len(df_08d_metadata_errors)
)

print(
    "Generated plots:",
    PLOT_COUNTER_08D
)

print(
    "Skipped plots:",
    SKIPPED_PLOTS_08D
)

print(
    "Reports saved:",
    REPORT_COUNTER_08D
)

print(
    "Validation failures:",
    validation_failures_08d
)

print(
    "Validation checks not tested:",
    validation_not_tested_08d
)

print(
    "Output files saved:",
    SAVE_OUTPUTS_08D
)

print(
    f"Execution time: "
    f"{execution_time_08d:.2f}s"
)

print("Original source modified: NO")

print("Synthetic market data: NO")

print("Individualized DCF recalculated: NO")

print("Production valuation ready: NO")

print("Point-in-time ready: NO")

print("Machine learning ready: NO")

print("Investment recommendation ready: NO")

print("=" * 90)

print(
    "STATUS: PRELIMINARY MARKET "
    "VALUATION INTEGRATION COMPLETED"
)

print("=" * 90)

# =============================================================================
# END OF SCRIPT 08D
# =============================================================================