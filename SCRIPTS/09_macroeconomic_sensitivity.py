# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 14:31:13 2026

@author: maxin
"""

"""
==============================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 09 - MACROECONOMIC SENSITIVITY ANALYSIS
==============================================================

Individual asset sensitivity
Sector sensitivity
Daily, monthly and quarterly analysis
Pearson and Spearman correlation
Lagged correlation
Rolling beta and rolling correlation
Multifactor OLS regression
HAC / Newey-West robust standard errors
Variance Inflation Factor
Residual diagnostics
Macroeconomic stress testing

No additional API requests.
No synthetic observations.
No source DataFrame modification.
No dependency installation.

Exploratory econometric analysis.
Not a point-in-time predictive model.
==============================================================
"""

import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

from statsmodels.stats.stattools import (
    durbin_watson,
    jarque_bera
)

from statsmodels.stats.diagnostic import (
    het_breuschpagan
)

from statsmodels.stats.multitest import (
    multipletests
)

from IPython import get_ipython


# ============================================================
# 01. CONFIGURATION
# ============================================================

START_TIME_09 = time.perf_counter()

SAVE_OUTPUTS_09 = True

PROJECT_ROOT_09 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_09 = PROJECT_ROOT_09 / "OUTPUT" / "REPORTS"

PLOTS_DIR_09 = PROJECT_ROOT_09 / "OUTPUT" / "PLOTS"

START_DATE_09 = pd.Timestamp("2021-01-01")

END_DATE_09 = (
    pd.Timestamp.today().normalize()
    - pd.offsets.BDay(1)
)

BENCHMARK_09 = "^BVSP"

MIN_DAILY_OBSERVATIONS_09 = 252

MIN_MONTHLY_OBSERVATIONS_09 = 36

MIN_QUARTERLY_OBSERVATIONS_09 = 16

MIN_REGRESSION_OBSERVATIONS_09 = 252

MIN_OBSERVATIONS_PER_PARAMETER_09 = 20

ROLLING_WINDOWS_09 = [63, 126, 252]

DAILY_LAGS_09 = [0, 1, 5, 10, 21]

MONTHLY_LAGS_09 = [0, 1, 2, 3, 6]

QUARTERLY_LAGS_09 = [0, 1, 2]

HAC_LAGS_09 = 5

SIGNIFICANCE_LEVEL_09 = 0.05

VIF_WARNING_THRESHOLD_09 = 5.0

VIF_CRITICAL_THRESHOLD_09 = 10.0

DPI_09 = 300

MAX_PLOTS_ASSETS_09 = 20

ERRORS_09 = []

WARNINGS_09 = []

VALIDATIONS_09 = []

PLOTS_09 = []

SKIPPED_PLOTS_09 = []

REPORTS_09 = []

SOURCE_DIMENSIONS_09 = {}


# ============================================================
# 02. FACTOR DEFINITIONS
# ============================================================

DAILY_FACTOR_MAP_09 = {

    "USD_BRL_PTAX": (
        "USD_BRL_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "EUR_BRL_PTAX": (
        "EUR_BRL_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "GBP_BRL_PTAX": (
        "GBP_BRL_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "CHF_BRL_PTAX": (
        "CHF_BRL_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "JPY_BRL_PTAX": (
        "JPY_BRL_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "BRENT": (
        "BRENT_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "WTI": (
        "WTI_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "GOLD": (
        "GOLD_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "COPPER": (
        "COPPER_RETURN_PCT",
        "PCT_CHANGE"
    ),

    "SELIC_TARGET": (
        "SELIC_TARGET_CHANGE_PP",
        "DIFFERENCE"
    ),

    "SELIC_ANNUALIZED": (
        "SELIC_EFFECTIVE_CHANGE_PP",
        "DIFFERENCE"
    )
}

MONTHLY_FACTOR_MAP_09 = {

    "IPCA": (
        "IPCA_MONTHLY_PCT",
        "LEVEL"
    ),

    "IGPM": (
        "IGPM_MONTHLY_PCT",
        "LEVEL"
    ),

    "IBC_BR": (
        "IBC_BR_CHANGE_PCT",
        "PCT_CHANGE"
    ),

    "IBC_BR_SEASONALLY_ADJUSTED": (
        "IBC_BR_SA_CHANGE_PCT",
        "PCT_CHANGE"
    ),

    "INDUSTRIAL_PRODUCTION": (
        "INDUSTRIAL_PRODUCTION_CHANGE_PCT",
        "PCT_CHANGE"
    )
}

QUARTERLY_FACTOR_MAP_09 = {

    "GDP_QUARTERLY": (
        "GDP_REPORTED_GROWTH_PCT",
        "LEVEL"
    )
}

# Parsimonious specification:
# Avoid including several highly related currencies
# and oil benchmarks simultaneously.

CORE_REGRESSION_FACTORS_09 = [

    "MARKET_RETURN_PCT",

    "USD_BRL_RETURN_PCT",

    "BRENT_RETURN_PCT",

    "GOLD_RETURN_PCT",

    "COPPER_RETURN_PCT",

    "SELIC_TARGET_CHANGE_PP"
]

PROVISIONAL_EXCLUSIONS_09 = [

    "CDI_DAILY",

    "CDI_ANNUALIZED",

    "CNY_BRL_MARKET"
]


# ============================================================
# 03. UTILITY FUNCTIONS
# ============================================================

def section_09(title):

    print("\n" + "=" * 95)

    print(title)

    print("=" * 95)


def get_memory_09(name):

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

                SOURCE_DIMENSIONS_09[name] = obj.shape

                return obj.copy(deep=True)

            return obj

    raise NameError(
        f"Required memory source unavailable: {name}"
    )


def require_columns_09(df, columns, name):

    missing = [

        col for col in columns

        if col not in df.columns
    ]

    if missing:

        raise KeyError(
            f"{name}: missing columns {missing}"
        )


def normalize_dates_09(values):

    dates = pd.to_datetime(
        values,
        errors="coerce",
        utc=True
    )

    if isinstance(dates, pd.Series):

        return (
            dates.dt.tz_convert(None)
            .dt.normalize()
        )

    return dates.tz_convert(None).normalize()


def numeric_09(values):

    return pd.to_numeric(

        values,

        errors="coerce"

    ).replace(

        [np.inf, -np.inf],

        np.nan
    )


def normalize_panel_09(df, name):

    result = df.copy()

    if "DATE" in result.columns:

        result = result.set_index("DATE")

    if isinstance(result.index, pd.RangeIndex):

        raise ValueError(
            f"{name}: date index unavailable"
        )

    result.index = normalize_dates_09(
        result.index
    )

    result = result.loc[
        result.index.notna()
    ].sort_index()

    if result.index.duplicated().any():

        raise ValueError(
            f"{name}: duplicated dates"
        )

    if result.columns.duplicated().any():

        raise ValueError(
            f"{name}: duplicated columns"
        )

    result = result.loc[

        (result.index >= START_DATE_09)

        &

        (result.index <= END_DATE_09)
    ]

    for col in result.columns:

        result[col] = numeric_09(
            result[col]
        )

    result.index.name = "DATE"

    return result


def validation_09(name, conditions):

    series = pd.Series(
        conditions,
        dtype="boolean"
    ).fillna(False)

    tested = len(series)

    passed = int(series.sum())

    failed = tested - passed

    VALIDATIONS_09.append({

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


def finish_plot_09(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_09:

        PLOTS_DIR_09.mkdir(

            parents=True,

            exist_ok=True
        )

        fig.savefig(

            PLOTS_DIR_09

            / f"{number:03d}_{name}.png",

            dpi=DPI_09,

            bbox_inches="tight"
        )

    PLOTS_09.append(number)

    plt.show()

    plt.close(fig)


def skip_plot_09(number, reason):

    SKIPPED_PLOTS_09.append({

        "PLOT": number,

        "REASON": reason
    })


def save_report_09(df, filename, index=False):

    if not SAVE_OUTPUTS_09:

        return

    REPORTS_DIR_09.mkdir(

        parents=True,

        exist_ok=True
    )

    df.to_csv(

        REPORTS_DIR_09 / filename,

        index=index,

        encoding="utf-8-sig"
    )

    REPORTS_09.append(filename)


def transform_factor_09(series, method):

    series = numeric_09(series)

    if method == "PCT_CHANGE":

        positive = series.where(series.gt(0))

        return positive.pct_change(

            fill_method=None

        ) * 100

    if method == "DIFFERENCE":

        return series.diff()

    if method == "LEVEL":

        return series.copy()

    raise ValueError(
        f"Unknown transformation: {method}"
    )


def heatmap_09(

    matrix,

    title,

    number,

    filename,

    vmin=None,

    vmax=None,

    cmap="RdBu_r"
):

    if matrix.empty or not matrix.notna().any().any():

        skip_plot_09(
            number,
            "No eligible observations"
        )

        return

    matrix = matrix.astype(float)

    height = max(
        5,
        len(matrix.index) * 0.43
    )

    width = max(
        10,
        len(matrix.columns) * 1.3
    )

    fig, ax = plt.subplots(

        figsize=(width, height)
    )

    values = np.ma.masked_invalid(
        matrix.to_numpy()
    )

    image = ax.imshow(

        values,

        aspect="auto",

        cmap=cmap,

        vmin=vmin,

        vmax=vmax
    )

    ax.set_xticks(
        range(len(matrix.columns))
    )

    ax.set_xticklabels(

        matrix.columns,

        rotation=40,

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

                    f"{value:.2f}",

                    ha="center",

                    va="center",

                    fontsize=7
                )

    ax.set_title(title)

    fig.colorbar(
        image,
        ax=ax,
        shrink=0.8
    )

    finish_plot_09(

        fig,

        number,

        filename
    )


# ============================================================
# 04. EXECUTION HEADER
# ============================================================

section_09(
    "SCRIPT 09 - MACROECONOMIC SENSITIVITY ANALYSIS"
)

print("Execution timestamp:", pd.Timestamp.now())

print("Start date:", START_DATE_09.date())

print("Requested end date:", END_DATE_09.date())

print("Save outputs:", SAVE_OUTPUTS_09)

print("Additional API requests: DISABLED")

print("Source modification: DISABLED")

print("Synthetic data: DISABLED")

print("Analysis mode: EXPLORATORY ECONOMETRICS")

print("Point-in-time predictive modeling: BLOCKED")


# ============================================================
# 05. MEMORY SOURCE VALIDATION
# ============================================================

section_09(
    "IN-MEMORY SOURCE VALIDATION"
)

source_prices_09 = get_memory_09(
    "df_adjusted_prices"
)

source_universe_09 = get_memory_09(
    "df_asset_universe"
)

source_macro_09 = get_memory_09(
    "df_macro_long"
)

require_columns_09(

    source_universe_09,

    ["TICKER", "COMPANY", "SECTOR"],

    "df_asset_universe"
)

require_columns_09(

    source_macro_09,

    [

        "REFERENCE_DATE",

        "INDICATOR",

        "VALUE",

        "QUALITY_STATUS"
    ],

    "df_macro_long"
)

for name, dimensions in SOURCE_DIMENSIONS_09.items():

    print(

        f"{name:<30}",

        dimensions,

        "OK"
    )


# ============================================================
# 06. MARKET DATA PREPARATION
# ============================================================

section_09(
    "MARKET DATA PREPARATION"
)

df_09_prices = normalize_panel_09(

    source_prices_09,

    "df_adjusted_prices"
)

if BENCHMARK_09 not in df_09_prices.columns:

    raise KeyError(
        f"Benchmark unavailable: {BENCHMARK_09}"
    )

benchmark_dates_09 = df_09_prices.index[

    df_09_prices[BENCHMARK_09].gt(0)
]

df_09_prices = df_09_prices.reindex(

    benchmark_dates_09
)

df_09_prices = df_09_prices.where(

    df_09_prices.gt(0)
)

df_09_daily_returns = (

    df_09_prices.pct_change(

        fill_method=None

    ) * 100
)

asset_columns_09 = [

    col for col in df_09_daily_returns.columns

    if col != BENCHMARK_09

    and

    df_09_daily_returns[col].count()

    >= MIN_DAILY_OBSERVATIONS_09
]

if not asset_columns_09:

    raise RuntimeError(
        "No eligible market assets"
    )

df_09_asset_master = source_universe_09[

    ["TICKER", "COMPANY", "SECTOR"]

].drop_duplicates().copy()

if df_09_asset_master["TICKER"].duplicated().any():

    raise ValueError(
        "Conflicting ticker metadata"
    )

df_09_asset_master = df_09_asset_master.loc[

    df_09_asset_master["TICKER"].isin(

        asset_columns_09
    )

].copy()

df_09_asset_master["SECTOR"] = (

    df_09_asset_master["SECTOR"]

    .fillna("UNCLASSIFIED")
)

sector_map_09 = (

    df_09_asset_master

    .set_index("TICKER")["SECTOR"]

    .to_dict()
)

company_map_09 = (

    df_09_asset_master

    .set_index("TICKER")["COMPANY"]

    .to_dict()
)

market_end_09 = df_09_prices.index.max()

print("Eligible assets:", len(asset_columns_09))

print("Benchmark:", BENCHMARK_09)

print("Trading sessions:", len(df_09_prices))

print("Actual market end date:", market_end_09.date())

print(

    "Sectors:",

    df_09_asset_master["SECTOR"].nunique()
)


# ============================================================
# 07. MACROECONOMIC DATA GOVERNANCE
# ============================================================

section_09(
    "MACROECONOMIC DATA GOVERNANCE"
)

df_09_macro_source = source_macro_09.copy()

df_09_macro_source["REFERENCE_DATE"] = (

    normalize_dates_09(

        df_09_macro_source["REFERENCE_DATE"]
    )
)

df_09_macro_source["VALUE"] = numeric_09(

    df_09_macro_source["VALUE"]
)

df_09_macro_source["INDICATOR"] = (

    df_09_macro_source["INDICATOR"]

    .astype("string")

    .str.strip()
)

df_09_macro_source = df_09_macro_source.loc[

    df_09_macro_source["REFERENCE_DATE"].between(

        START_DATE_09,

        market_end_09
    )

].copy()

df_09_macro_valid = df_09_macro_source.loc[

    df_09_macro_source["QUALITY_STATUS"]

    .eq("PASSED_BASIC_CHECKS")

    &

    df_09_macro_source["VALUE"].notna()

    &

    ~df_09_macro_source["INDICATOR"].isin(

        PROVISIONAL_EXCLUSIONS_09
    )

].copy()

df_09_macro_excluded = df_09_macro_source.loc[

    ~df_09_macro_source.index.isin(

        df_09_macro_valid.index
    )

].copy()

if "PUBLICATION_DATE" in df_09_macro_valid.columns:

    publication_dates_09 = pd.to_datetime(

        df_09_macro_valid["PUBLICATION_DATE"],

        errors="coerce"
    )

    verified_publication_count_09 = int(

        publication_dates_09.notna().sum()
    )

else:

    verified_publication_count_09 = 0

print("Macro source records:", len(df_09_macro_source))

print("Validated records:", len(df_09_macro_valid))

print("Excluded records:", len(df_09_macro_excluded))

print(

    "Validated indicators:",

    df_09_macro_valid["INDICATOR"].nunique()
)

print(

    "Available publication dates:",

    verified_publication_count_09
)

print(

    "Provisional indicators excluded:",

    PROVISIONAL_EXCLUSIONS_09
)


# ============================================================
# 08. MACRO SERIES RESOLUTION
# ============================================================

section_09(
    "MACRO SERIES RESOLUTION"
)

macro_series_09 = {}

macro_inventory_09 = []

macro_conflicts_09 = []

for indicator, group in df_09_macro_valid.groupby(

    "INDICATOR"
):

    values = group[

        ["REFERENCE_DATE", "VALUE"]

    ].drop_duplicates()

    conflicts = values.duplicated(

        subset=["REFERENCE_DATE"],

        keep=False
    )

    if conflicts.any():

        rejected = values.loc[conflicts].copy()

        rejected["INDICATOR"] = indicator

        macro_conflicts_09.append(rejected)

    values = values.loc[~conflicts]

    series = (

        values.set_index("REFERENCE_DATE")["VALUE"]

        .sort_index()
    )

    macro_series_09[indicator] = series

    unit = ""

    frequency = ""

    if "UNIT" in group.columns:

        unit = " | ".join(

            group["UNIT"]

            .dropna()

            .astype(str)

            .unique()
        )

    if "FREQUENCY" in group.columns:

        frequency = " | ".join(

            group["FREQUENCY"]

            .dropna()

            .astype(str)

            .unique()
        )

    macro_inventory_09.append({

        "INDICATOR": indicator,

        "OBSERVATIONS": len(series),

        "CONFLICTING_RECORDS": int(conflicts.sum()),

        "START_DATE": series.index.min(),

        "END_DATE": series.index.max(),

        "UNIT": unit,

        "FREQUENCY": frequency
    })

df_09_macro_inventory = pd.DataFrame(

    macro_inventory_09
)

df_09_macro_conflicts = (

    pd.concat(

        macro_conflicts_09,

        ignore_index=True
    )

    if macro_conflicts_09

    else pd.DataFrame(

        columns=[

            "REFERENCE_DATE",

            "VALUE",

            "INDICATOR"
        ]
    )
)

print(df_09_macro_inventory.to_string(index=False))


# ============================================================
# 09. DAILY FACTOR ENGINEERING
# ============================================================

section_09(
    "DAILY MACROECONOMIC FACTORS"
)

df_09_daily_factors = pd.DataFrame(

    index=df_09_prices.index
)

df_09_daily_factors["MARKET_RETURN_PCT"] = (

    df_09_daily_returns[BENCHMARK_09]
)

factor_metadata_09 = []

for indicator, specification in (

    DAILY_FACTOR_MAP_09.items()
):

    factor_name, method = specification

    if indicator not in macro_series_09:

        WARNINGS_09.append({

            "STAGE": "DAILY_FACTORS",

            "ITEM": indicator,

            "WARNING": "Indicator unavailable"
        })

        continue

    source = macro_series_09[indicator]

    # Align levels first, then calculate changes.
    # No forward fill or backward fill.

    aligned = source.reindex(

        df_09_prices.index
    )

    transformed = transform_factor_09(

        aligned,

        method
    )

    df_09_daily_factors[factor_name] = transformed

    factor_metadata_09.append({

        "FACTOR": factor_name,

        "SOURCE_INDICATOR": indicator,

        "FREQUENCY": "DAILY",

        "TRANSFORMATION": method,

        "OBSERVATIONS": transformed.count(),

        "POINT_IN_TIME_READY": False
    })

print(

    df_09_daily_factors.count()

    .rename("OBSERVATIONS")

    .to_string()
)


# ============================================================
# 10. PERIOD-END RETURN ENGINEERING
# ============================================================

section_09(
    "MONTHLY AND QUARTERLY MARKET RETURNS"
)

def period_returns_09(prices, frequency):

    # Keep only completed calendar periods.
    # Exclude the current incomplete month or quarter.

    periods = prices.index.to_period(frequency)

    current_period = market_end_09.to_period(

        frequency
    )

    eligible = prices.loc[

        periods < current_period
    ].copy()

    eligible_periods = eligible.index.to_period(

        frequency
    )

    if eligible.empty:

        return pd.DataFrame(

            columns=prices.columns
        )

    # Require prices on the actual last observed
    # benchmark trading session of each period.

    end_dates = (

        pd.Series(

            eligible.index,

            index=eligible_periods
        )

        .groupby(level=0)

        .max()
    )

    closing_prices = eligible.reindex(

        end_dates.to_numpy()
    )

    closing_prices.index = end_dates.index

    full_period_index = pd.period_range(

        closing_prices.index.min(),

        closing_prices.index.max(),

        freq=frequency
    )

    closing_prices = closing_prices.reindex(

        full_period_index
    )

    returns = closing_prices.pct_change(

        fill_method=None

    ) * 100

    returns.index.name = "PERIOD"

    return returns


df_09_monthly_returns = period_returns_09(

    df_09_prices,

    "M"
)

df_09_quarterly_returns = period_returns_09(

    df_09_prices,

    "Q"
)

print(

    "Monthly return panel:",

    df_09_monthly_returns.shape
)

print(

    "Quarterly return panel:",

    df_09_quarterly_returns.shape
)


# ============================================================
# 11. MONTHLY AND QUARTERLY FACTORS
# ============================================================

section_09(
    "LOW-FREQUENCY MACROECONOMIC FACTORS"
)

def build_period_factors_09(

    factor_map,

    period_index,

    frequency
):

    output = pd.DataFrame(

        index=period_index
    )

    for indicator, specification in factor_map.items():

        factor_name, method = specification

        if indicator not in macro_series_09:

            continue

        source = macro_series_09[indicator].copy()

        source.index = source.index.to_period(

            frequency
        )

        # Multiple observations in the same period
        # are not silently averaged.

        grouped = source.groupby(level=0)

        unique_counts = grouped.nunique()

        conflicting_periods = unique_counts[

            unique_counts > 1

        ].index

        source = grouped.first()

        source = source.drop(

            conflicting_periods,

            errors="ignore"
        )

        if len(conflicting_periods):

            WARNINGS_09.append({

                "STAGE": "PERIOD_FACTORS",

                "ITEM": indicator,

                "WARNING": (

                    f"{len(conflicting_periods)} "

                    "conflicting periods excluded"
                )
            })

        if source.empty:

            continue

        complete_index = pd.period_range(

            source.index.min(),

            source.index.max(),

            freq=frequency
        )

        source = source.reindex(complete_index)

        transformed = transform_factor_09(

            source,

            method
        )

        output[factor_name] = transformed.reindex(

            period_index
        )

        factor_metadata_09.append({

            "FACTOR": factor_name,

            "SOURCE_INDICATOR": indicator,

            "FREQUENCY": frequency,

            "TRANSFORMATION": method,

            "OBSERVATIONS": output[factor_name].count(),

            "POINT_IN_TIME_READY": False
        })

    return output


df_09_monthly_factors = build_period_factors_09(

    MONTHLY_FACTOR_MAP_09,

    df_09_monthly_returns.index,

    "M"
)

df_09_quarterly_factors = build_period_factors_09(

    QUARTERLY_FACTOR_MAP_09,

    df_09_quarterly_returns.index,

    "Q"
)

# Unemployment is kept at its reported reference
# frequency, rather than treated as independent
# non-overlapping monthly observations.

df_09_unemployment_reference = (

    macro_series_09["UNEMPLOYMENT"]

    .rename("UNEMPLOYMENT_REPORTED")

    .to_frame()

    if "UNEMPLOYMENT" in macro_series_09

    else pd.DataFrame()
)

df_09_factor_metadata = pd.DataFrame(

    factor_metadata_09
)

print("\nMonthly factors:")

print(df_09_monthly_factors.count().to_string())

print("\nQuarterly factors:")

print(df_09_quarterly_factors.count().to_string())


# ============================================================
# 12. SECTOR RETURN PANELS
# ============================================================

section_09(
    "SECTOR RETURN CONSTRUCTION"
)

sector_members_09 = {}

for ticker in asset_columns_09:

    sector = sector_map_09.get(

        ticker,

        "UNCLASSIFIED"
    )

    sector_members_09.setdefault(

        sector,

        []
    ).append(ticker)


def sector_returns_09(asset_returns):

    sector_panel = pd.DataFrame(

        index=asset_returns.index
    )

    coverage_panel = pd.DataFrame(

        index=asset_returns.index
    )

    for sector, members in sector_members_09.items():

        members = [

            ticker for ticker in members

            if ticker in asset_returns.columns
        ]

        if not members:

            continue

        subset = asset_returns[members]

        count = subset.notna().sum(axis=1)

        # Require every pilot constituent for the period.
        # Avoid changing the sector basket silently.

        sector_panel[sector] = (

            subset.mean(axis=1)

            .where(count.eq(len(members)))
        )

        coverage_panel[sector] = count

    return sector_panel, coverage_panel


(
    df_09_sector_daily_returns,

    df_09_sector_daily_coverage

) = sector_returns_09(

    df_09_daily_returns
)

(
    df_09_sector_monthly_returns,

    df_09_sector_monthly_coverage

) = sector_returns_09(

    df_09_monthly_returns
)

(
    df_09_sector_quarterly_returns,

    df_09_sector_quarterly_coverage

) = sector_returns_09(

    df_09_quarterly_returns
)

df_09_sector_membership = pd.DataFrame([

    {

        "SECTOR": sector,

        "PILOT_CONSTITUENTS": len(members),

        "TICKERS": " | ".join(members),

        "SECTOR_REPRESENTATION": (

            "SINGLE_ASSET_PROXY"

            if len(members) == 1

            else "PILOT_EQUAL_WEIGHT_BASKET"
        )
    }

    for sector, members in sector_members_09.items()
])

print(df_09_sector_membership.to_string(index=False))


# ============================================================
# 13. PEARSON AND SPEARMAN CORRELATIONS
# ============================================================

section_09(
    "INDIVIDUAL AND SECTOR CORRELATIONS"
)

correlation_records_09 = []


def correlation_engine_09(

    returns,

    factors,

    entity_type,

    frequency,

    minimum_observations
):

    for entity in returns.columns:

        for factor in factors.columns:

            sample = pd.concat(

                [

                    returns[entity].rename("Y"),

                    factors[factor].rename("X")
                ],

                axis=1

            ).replace(

                [np.inf, -np.inf],

                np.nan

            ).dropna()

            n = len(sample)

            if n < minimum_observations:

                continue

            if (

                sample["X"].nunique() < 2

                or

                sample["Y"].nunique() < 2
            ):

                continue

            correlation_records_09.append({

                "ENTITY_TYPE": entity_type,

                "ENTITY": entity,

                "FREQUENCY": frequency,

                "FACTOR": factor,

                "OBSERVATIONS": n,

                "PEARSON_CORRELATION": (

                    sample["Y"].corr(

                        sample["X"],

                        method="pearson"
                    )
                ),

                "SPEARMAN_CORRELATION": (

                    sample["Y"].corr(

                        sample["X"],

                        method="spearman"
                    )
                ),

                "POINT_IN_TIME_READY": False,

                "ANALYSIS_STATUS":

                    "EXPLORATORY_ASSOCIATION"
            })


correlation_engine_09(

    df_09_daily_returns[asset_columns_09],

    df_09_daily_factors,

    "ASSET",

    "DAILY",

    MIN_DAILY_OBSERVATIONS_09
)

correlation_engine_09(

    df_09_sector_daily_returns,

    df_09_daily_factors,

    "SECTOR",

    "DAILY",

    MIN_DAILY_OBSERVATIONS_09
)

correlation_engine_09(

    df_09_monthly_returns[asset_columns_09],

    df_09_monthly_factors,

    "ASSET",

    "MONTHLY",

    MIN_MONTHLY_OBSERVATIONS_09
)

correlation_engine_09(

    df_09_sector_monthly_returns,

    df_09_monthly_factors,

    "SECTOR",

    "MONTHLY",

    MIN_MONTHLY_OBSERVATIONS_09
)

correlation_engine_09(

    df_09_quarterly_returns[asset_columns_09],

    df_09_quarterly_factors,

    "ASSET",

    "QUARTERLY",

    MIN_QUARTERLY_OBSERVATIONS_09
)

correlation_engine_09(

    df_09_sector_quarterly_returns,

    df_09_quarterly_factors,

    "SECTOR",

    "QUARTERLY",

    MIN_QUARTERLY_OBSERVATIONS_09
)

df_09_correlations = pd.DataFrame(

    correlation_records_09,

    columns=[

        "ENTITY_TYPE",

        "ENTITY",

        "FREQUENCY",

        "FACTOR",

        "OBSERVATIONS",

        "PEARSON_CORRELATION",

        "SPEARMAN_CORRELATION",

        "POINT_IN_TIME_READY",

        "ANALYSIS_STATUS"
    ]
)

print(

    "Correlation observations:",

    len(df_09_correlations)
)

if not df_09_correlations.empty:

    print(

        df_09_correlations.groupby(

            ["ENTITY_TYPE", "FREQUENCY"]

        ).size().to_string()
    )


# ============================================================
# 14. LAGGED CORRELATION ANALYSIS
# ============================================================

section_09(
    "LAGGED MACROECONOMIC CORRELATIONS"
)

lag_records_09 = []


def lag_engine_09(

    returns,

    factors,

    entity_type,

    frequency,

    lags,

    minimum_observations
):

    for entity in returns.columns:

        for factor in factors.columns:

            for lag in lags:

                sample = pd.concat(

                    [

                        returns[entity].rename("Y"),

                        factors[factor]

                        .shift(lag)

                        .rename("X")
                    ],

                    axis=1

                ).dropna()

                if len(sample) < minimum_observations:

                    continue

                if (

                    sample["X"].nunique() < 2

                    or

                    sample["Y"].nunique() < 2
                ):

                    continue

                lag_records_09.append({

                    "ENTITY_TYPE": entity_type,

                    "ENTITY": entity,

                    "FREQUENCY": frequency,

                    "FACTOR": factor,

                    "LAG": lag,

                    "OBSERVATIONS": len(sample),

                    "CORRELATION": (

                        sample["Y"].corr(sample["X"])
                    ),

                    "LAG_DIRECTION":

                        "PAST_FACTOR_CURRENT_RETURN",

                    "POINT_IN_TIME_READY": False
                })


for entity_type, daily, monthly, quarterly in [

    (

        "ASSET",

        df_09_daily_returns[asset_columns_09],

        df_09_monthly_returns[asset_columns_09],

        df_09_quarterly_returns[asset_columns_09]
    ),

    (

        "SECTOR",

        df_09_sector_daily_returns,

        df_09_sector_monthly_returns,

        df_09_sector_quarterly_returns
    )
]:

    lag_engine_09(

        daily,

        df_09_daily_factors,

        entity_type,

        "DAILY",

        DAILY_LAGS_09,

        MIN_DAILY_OBSERVATIONS_09
    )

    lag_engine_09(

        monthly,

        df_09_monthly_factors,

        entity_type,

        "MONTHLY",

        MONTHLY_LAGS_09,

        MIN_MONTHLY_OBSERVATIONS_09
    )

    lag_engine_09(

        quarterly,

        df_09_quarterly_factors,

        entity_type,

        "QUARTERLY",

        QUARTERLY_LAGS_09,

        MIN_QUARTERLY_OBSERVATIONS_09
    )

df_09_lagged_correlations = pd.DataFrame(

    lag_records_09,

    columns=[

        "ENTITY_TYPE",

        "ENTITY",

        "FREQUENCY",

        "FACTOR",

        "LAG",

        "OBSERVATIONS",

        "CORRELATION",

        "LAG_DIRECTION",

        "POINT_IN_TIME_READY"
    ]
)

if not df_09_lagged_correlations.empty:

    df_09_lagged_correlations["ABS_CORRELATION"] = (

        df_09_lagged_correlations["CORRELATION"].abs()
    )

    df_09_best_lags = (

        df_09_lagged_correlations

        .sort_values(

            ["ABS_CORRELATION", "LAG"],

            ascending=[False, True]
        )

        .drop_duplicates(

            subset=[

                "ENTITY_TYPE",

                "ENTITY",

                "FREQUENCY",

                "FACTOR"
            ]
        )

        .copy()
    )

    df_09_best_lags["SELECTION_STATUS"] = (

        "IN_SAMPLE_EXPLORATORY_SELECTION"
    )

else:

    df_09_best_lags = pd.DataFrame()

print(

    "Lagged correlation records:",

    len(df_09_lagged_correlations)
)


# ============================================================
# 15. ROLLING CORRELATION AND BETA
# ============================================================

section_09(
    "ROLLING MACROECONOMIC SENSITIVITY"
)

rolling_frames_09 = []

rolling_factors_09 = [

    factor

    for factor in CORE_REGRESSION_FACTORS_09

    if factor in df_09_daily_factors.columns
]


def rolling_engine_09(returns, entity_type):

    for entity in returns.columns:

        for factor in rolling_factors_09:

            x = df_09_daily_factors[factor]

            y = returns[entity]

            sample = pd.concat(

                [

                    y.rename("Y"),

                    x.rename("X")
                ],

                axis=1
            )

            for window in ROLLING_WINDOWS_09:

                rolling_corr = (

                    sample["Y"]

                    .rolling(

                        window,

                        min_periods=window
                    )

                    .corr(sample["X"])
                )

                covariance = (

                    sample["Y"]

                    .rolling(

                        window,

                        min_periods=window
                    )

                    .cov(sample["X"])
                )

                variance = (

                    sample["X"]

                    .rolling(

                        window,

                        min_periods=window
                    )

                    .var()
                )

                beta = covariance.div(

                    variance.where(

                        variance.gt(1e-12)
                    )
                )

                frame = pd.DataFrame({

                    "DATE": sample.index,

                    "ENTITY_TYPE": entity_type,

                    "ENTITY": entity,

                    "FACTOR": factor,

                    "WINDOW": window,

                    "ROLLING_CORRELATION":

                        rolling_corr.to_numpy(),

                    "ROLLING_BETA":

                        beta.to_numpy()
                })

                frame = frame.dropna(

                    subset=[

                        "ROLLING_CORRELATION",

                        "ROLLING_BETA"
                    ]
                )

                if not frame.empty:

                    rolling_frames_09.append(frame)


rolling_engine_09(

    df_09_daily_returns[asset_columns_09],

    "ASSET"
)

rolling_engine_09(

    df_09_sector_daily_returns,

    "SECTOR"
)

df_09_rolling_sensitivity = (

    pd.concat(

        rolling_frames_09,

        ignore_index=True
    )

    if rolling_frames_09

    else pd.DataFrame(

        columns=[

            "DATE",

            "ENTITY_TYPE",

            "ENTITY",

            "FACTOR",

            "WINDOW",

            "ROLLING_CORRELATION",

            "ROLLING_BETA"
        ]
    )
)

df_09_rolling_latest = (

    df_09_rolling_sensitivity

    .sort_values("DATE")

    .drop_duplicates(

        subset=[

            "ENTITY_TYPE",

            "ENTITY",

            "FACTOR",

            "WINDOW"
        ],

        keep="last"
    )

    .copy()
)

print(

    "Rolling sensitivity records:",

    len(df_09_rolling_sensitivity)
)


# ============================================================
# 16. MULTIFACTOR REGRESSION
# ============================================================

section_09(
    "MULTIFACTOR OLS REGRESSION - HAC ROBUST"
)

regression_records_09 = []

coefficient_records_09 = []

vif_records_09 = []

diagnostic_records_09 = []

residual_frames_09 = []

models_09 = {}


def regression_engine_09(returns, entity_type):

    for entity in returns.columns:

        try:

            candidate_factors = [

                factor

                for factor in CORE_REGRESSION_FACTORS_09

                if factor in df_09_daily_factors.columns
            ]

            usable_factors = [

                factor

                for factor in candidate_factors

                if (

                    df_09_daily_factors[factor].count()

                    >= MIN_REGRESSION_OBSERVATIONS_09

                    and

                    df_09_daily_factors[factor].nunique()

                    >= 2
                )
            ]

            if "MARKET_RETURN_PCT" not in usable_factors:

                raise ValueError(
                    "Market control unavailable"
                )

            sample = pd.concat(

                [

                    returns[entity].rename("Y"),

                    df_09_daily_factors[usable_factors]
                ],

                axis=1

            ).replace(

                [np.inf, -np.inf],

                np.nan

            ).dropna()

            usable_factors = [

                factor

                for factor in usable_factors

                if sample[factor].nunique() >= 2
            ]

            if "MARKET_RETURN_PCT" not in usable_factors:

                raise ValueError(
                    "Market control constant in sample"
                )

            if len(usable_factors) < 2:

                raise ValueError(
                    "Insufficient multifactor coverage"
                )

            required_n = max(

                MIN_REGRESSION_OBSERVATIONS_09,

                MIN_OBSERVATIONS_PER_PARAMETER_09

                * (len(usable_factors) + 1)
            )

            if len(sample) < required_n:

                raise ValueError(

                    f"Insufficient sample: {len(sample)}"
                )

            y = sample["Y"].astype(float)

            x = sample[usable_factors].astype(float)

            x_const = sm.add_constant(

                x,

                has_constant="add"
            )

            if np.linalg.matrix_rank(

                x_const.to_numpy()

            ) < x_const.shape[1]:

                raise ValueError(
                    "Rank-deficient regression design"
                )

            model = sm.OLS(

                y,

                x_const
            ).fit(

                cov_type="HAC",

                cov_kwds={

                    "maxlags": HAC_LAGS_09
                },

                use_t=True
            )

            model_key = (

                entity_type,

                entity
            )

            models_09[model_key] = model

            confidence = model.conf_int(

                alpha=SIGNIFICANCE_LEVEL_09
            )

            model_vifs = []

            for factor in usable_factors:

                index = x_const.columns.get_loc(

                    factor
                )

                with warnings.catch_warnings():

                    warnings.simplefilter("ignore")

                    vif = variance_inflation_factor(

                        x_const.to_numpy(),

                        index
                    )

                model_vifs.append(vif)

                vif_records_09.append({

                    "ENTITY_TYPE": entity_type,

                    "ENTITY": entity,

                    "FACTOR": factor,

                    "VIF": vif,

                    "VIF_STATUS": (

                        "CRITICAL"

                        if vif >= VIF_CRITICAL_THRESHOLD_09

                        else "WARNING"

                        if vif >= VIF_WARNING_THRESHOLD_09

                        else "ACCEPTABLE"
                    )
                })

            for factor in model.params.index:

                coefficient_records_09.append({

                    "ENTITY_TYPE": entity_type,

                    "ENTITY": entity,

                    "FACTOR": factor,

                    "COEFFICIENT": model.params[factor],

                    "HAC_STANDARD_ERROR": model.bse[factor],

                    "T_STATISTIC": model.tvalues[factor],

                    "P_VALUE": model.pvalues[factor],

                    "CI_LOWER": confidence.loc[factor, 0],

                    "CI_UPPER": confidence.loc[factor, 1],

                    "OBSERVATIONS": int(model.nobs),

                    "SIGNIFICANT_RAW": (

                        model.pvalues[factor]

                        < SIGNIFICANCE_LEVEL_09
                    )
                })

            residuals = model.resid

            jb_stat, jb_pvalue, skew, kurtosis = (

                jarque_bera(residuals)
            )

            bp_stat, bp_pvalue, _, _ = (

                het_breuschpagan(

                    residuals,

                    x_const
                )
            )

            dw = durbin_watson(residuals)

            max_vif = max(model_vifs)

            regression_records_09.append({

                "ENTITY_TYPE": entity_type,

                "ENTITY": entity,

                "OBSERVATIONS": int(model.nobs),

                "FACTORS": len(usable_factors),

                "FACTOR_SPECIFICATION":

                    " | ".join(usable_factors),

                "START_DATE": sample.index.min(),

                "END_DATE": sample.index.max(),

                "R_SQUARED": model.rsquared,

                "ADJUSTED_R_SQUARED": model.rsquared_adj,

                "F_STATISTIC": float(model.fvalue),

                "F_P_VALUE": float(model.f_pvalue),

                "AIC": model.aic,

                "BIC": model.bic,

                "MAX_VIF": max_vif,

                "COVARIANCE_TYPE": "HAC",

                "HAC_LAGS": HAC_LAGS_09,

                "POINT_IN_TIME_READY": False,

                "MODEL_STATUS":

                    "EXPLORATORY_IN_SAMPLE_OLS"
            })

            diagnostic_records_09.append({

                "ENTITY_TYPE": entity_type,

                "ENTITY": entity,

                "DURBIN_WATSON": dw,

                "JARQUE_BERA_STAT": jb_stat,

                "JARQUE_BERA_P_VALUE": jb_pvalue,

                "RESIDUAL_SKEWNESS": skew,

                "RESIDUAL_KURTOSIS": kurtosis,

                "BREUSCH_PAGAN_STAT": bp_stat,

                "BREUSCH_PAGAN_P_VALUE": bp_pvalue,

                "NON_NORMAL_RESIDUALS_FLAG": (

                    jb_pvalue < SIGNIFICANCE_LEVEL_09
                ),

                "HETEROSKEDASTICITY_FLAG": (

                    bp_pvalue < SIGNIFICANCE_LEVEL_09
                ),

                "AUTOCORRELATION_SCREEN_FLAG": (

                    dw < 1.5 or dw > 2.5
                ),

                "MULTICOLLINEARITY_FLAG": (

                    max_vif >= VIF_WARNING_THRESHOLD_09
                )
            })

            residual_frames_09.append(

                pd.DataFrame({

                    "DATE": sample.index,

                    "ENTITY_TYPE": entity_type,

                    "ENTITY": entity,

                    "ACTUAL_RETURN_PCT": y.to_numpy(),

                    "FITTED_RETURN_PCT":

                        model.fittedvalues.to_numpy(),

                    "RESIDUAL_PCT":

                        residuals.to_numpy()
                })
            )

        except Exception as error:

            ERRORS_09.append({

                "STAGE": "REGRESSION",

                "ENTITY_TYPE": entity_type,

                "ENTITY": entity,

                "ERROR": str(error)
            })


regression_engine_09(

    df_09_daily_returns[asset_columns_09],

    "ASSET"
)

regression_engine_09(

    df_09_sector_daily_returns,

    "SECTOR"
)

df_09_regression_summary = pd.DataFrame(

    regression_records_09,

    columns=[

        "ENTITY_TYPE", "ENTITY", "OBSERVATIONS",

        "FACTORS", "FACTOR_SPECIFICATION",

        "START_DATE", "END_DATE",

        "R_SQUARED", "ADJUSTED_R_SQUARED",

        "F_STATISTIC", "F_P_VALUE",

        "AIC", "BIC", "MAX_VIF",

        "COVARIANCE_TYPE", "HAC_LAGS",

        "POINT_IN_TIME_READY", "MODEL_STATUS"
    ]
)

df_09_regression_coefficients = pd.DataFrame(

    coefficient_records_09,

    columns=[

        "ENTITY_TYPE", "ENTITY", "FACTOR",

        "COEFFICIENT", "HAC_STANDARD_ERROR",

        "T_STATISTIC", "P_VALUE",

        "CI_LOWER", "CI_UPPER",

        "OBSERVATIONS", "SIGNIFICANT_RAW"
    ]
)

df_09_vif = pd.DataFrame(

    vif_records_09,

    columns=[

        "ENTITY_TYPE", "ENTITY",

        "FACTOR", "VIF", "VIF_STATUS"
    ]
)

df_09_regression_diagnostics = pd.DataFrame(

    diagnostic_records_09,

    columns=[

        "ENTITY_TYPE", "ENTITY",

        "DURBIN_WATSON",

        "JARQUE_BERA_STAT",

        "JARQUE_BERA_P_VALUE",

        "RESIDUAL_SKEWNESS",

        "RESIDUAL_KURTOSIS",

        "BREUSCH_PAGAN_STAT",

        "BREUSCH_PAGAN_P_VALUE",

        "NON_NORMAL_RESIDUALS_FLAG",

        "HETEROSKEDASTICITY_FLAG",

        "AUTOCORRELATION_SCREEN_FLAG",

        "MULTICOLLINEARITY_FLAG"
    ]
)

df_09_regression_residuals = (

    pd.concat(

        residual_frames_09,

        ignore_index=True
    )

    if residual_frames_09

    else pd.DataFrame()
)

print(

    "Completed regressions:",

    len(df_09_regression_summary)
)

print(

    "Estimated coefficients:",

    len(df_09_regression_coefficients)
)


# ============================================================
# 17. MULTIPLE TESTING CORRECTION
# ============================================================

section_09(
    "FALSE DISCOVERY RATE CONTROL"
)

df_09_regression_coefficients["P_VALUE_FDR"] = np.nan

df_09_regression_coefficients[

    "SIGNIFICANT_FDR"

] = False

for entity_type in ["ASSET", "SECTOR"]:

    mask = (

        df_09_regression_coefficients["ENTITY_TYPE"]

        .eq(entity_type)

        &

        df_09_regression_coefficients["FACTOR"]

        .ne("const")

        &

        df_09_regression_coefficients["P_VALUE"]

        .between(0, 1)
    )

    if not mask.any():

        continue

    rejected, adjusted, _, _ = multipletests(

        df_09_regression_coefficients.loc[

            mask,

            "P_VALUE"
        ],

        alpha=SIGNIFICANCE_LEVEL_09,

        method="fdr_bh"
    )

    df_09_regression_coefficients.loc[

        mask,

        "P_VALUE_FDR"

    ] = adjusted

    df_09_regression_coefficients.loc[

        mask,

        "SIGNIFICANT_FDR"

    ] = rejected

df_09_significant_exposures = (

    df_09_regression_coefficients.loc[

        df_09_regression_coefficients["SIGNIFICANT_FDR"]

    ].copy()
)

print(

    "Significant exposures after FDR:",

    len(df_09_significant_exposures)
)


# ============================================================
# 18. MACROECONOMIC STRESS SCENARIOS
# ============================================================

section_09(
    "MACROECONOMIC STRESS TESTING"
)

# Hypothetical shocks, not synthetic historical data.
#
# Returns are expressed in percentage points.
# Interest rate changes are expressed in percentage points.
#
# Stress results represent conditional linear responses.
# They are not forecasts or probabilities.

STRESS_SCENARIOS_09 = {

    "BRL_DEPRECIATION": {

        "USD_BRL_RETURN_PCT": 5.0
    },

    "BRL_APPRECIATION": {

        "USD_BRL_RETURN_PCT": -5.0
    },

    "OIL_PRICE_SHOCK": {

        "BRENT_RETURN_PCT": -10.0
    },

    "COMMODITY_DOWNTURN": {

        "BRENT_RETURN_PCT": -10.0,

        "COPPER_RETURN_PCT": -8.0
    },

    "MONETARY_TIGHTENING": {

        "SELIC_TARGET_CHANGE_PP": 1.0
    },

    "MONETARY_EASING": {

        "SELIC_TARGET_CHANGE_PP": -1.0
    },

    "GLOBAL_RISK_OFF": {

        "MARKET_RETURN_PCT": -5.0,

        "USD_BRL_RETURN_PCT": 5.0,

        "BRENT_RETURN_PCT": -8.0,

        "COPPER_RETURN_PCT": -5.0,

        "GOLD_RETURN_PCT": 3.0
    },

    "GLOBAL_RECOVERY": {

        "MARKET_RETURN_PCT": 5.0,

        "USD_BRL_RETURN_PCT": -3.0,

        "BRENT_RETURN_PCT": 5.0,

        "COPPER_RETURN_PCT": 5.0
    }
}

stress_records_09 = []

stress_contributions_09 = []

stress_parameters_09 = []

for scenario, shocks in STRESS_SCENARIOS_09.items():

    for factor, shock in shocks.items():

        stress_parameters_09.append({

            "SCENARIO": scenario,

            "FACTOR": factor,

            "SHOCK": shock
        })

    for model_key, model in models_09.items():

        entity_type, entity = model_key

        missing_factors = [

            factor

            for factor in shocks

            if factor not in model.params.index
        ]

        if missing_factors:

            stress_records_09.append({

                "ENTITY_TYPE": entity_type,

                "ENTITY": entity,

                "SCENARIO": scenario,

                "ESTIMATED_RETURN_IMPACT_PCT": np.nan,

                "OUTSIDE_HISTORICAL_RANGE": pd.NA,

                "STRESS_STATUS":

                    "MISSING_REQUIRED_FACTORS",

                "MISSING_FACTORS":

                    " | ".join(missing_factors)
            })

            continue

        impact = 0.0

        outside_range = False

        for factor, shock in shocks.items():

            beta = float(model.params[factor])

            contribution = beta * shock

            impact += contribution

            historical_factor = (

                df_09_daily_factors[factor].dropna()
            )

            extrapolation = (

                shock < historical_factor.min()

                or

                shock > historical_factor.max()
            )

            outside_range = (

                outside_range or extrapolation
            )

            stress_contributions_09.append({

                "ENTITY_TYPE": entity_type,

                "ENTITY": entity,

                "SCENARIO": scenario,

                "FACTOR": factor,

                "COEFFICIENT": beta,

                "SHOCK": shock,

                "RETURN_CONTRIBUTION_PCT": contribution,

                "OUTSIDE_HISTORICAL_RANGE": extrapolation
            })

        stress_records_09.append({

            "ENTITY_TYPE": entity_type,

            "ENTITY": entity,

            "SCENARIO": scenario,

            "ESTIMATED_RETURN_IMPACT_PCT": impact,

            "OUTSIDE_HISTORICAL_RANGE": outside_range,

            "STRESS_STATUS": (

                "EXTRAPOLATION_REVIEW"

                if outside_range

                else "CONDITIONAL_LINEAR_SCENARIO"
            ),

            "MISSING_FACTORS": ""
        })

df_09_stress_results = pd.DataFrame(

    stress_records_09,

    columns=[

        "ENTITY_TYPE",

        "ENTITY",

        "SCENARIO",

        "ESTIMATED_RETURN_IMPACT_PCT",

        "OUTSIDE_HISTORICAL_RANGE",

        "STRESS_STATUS",

        "MISSING_FACTORS"
    ]
)

df_09_stress_contributions = pd.DataFrame(

    stress_contributions_09,

    columns=[

        "ENTITY_TYPE",

        "ENTITY",

        "SCENARIO",

        "FACTOR",

        "COEFFICIENT",

        "SHOCK",

        "RETURN_CONTRIBUTION_PCT",

        "OUTSIDE_HISTORICAL_RANGE"
    ]
)

df_09_stress_parameters = pd.DataFrame(

    stress_parameters_09
)

print(

    "Stress scenario records:",

    len(df_09_stress_results)
)


# ============================================================
# 19. EXPOSURE SUMMARY
# ============================================================

section_09(
    "ASSET AND SECTOR EXPOSURE SUMMARY"
)

df_09_exposure_summary = (

    df_09_regression_coefficients.loc[

        df_09_regression_coefficients["FACTOR"]

        .ne("const")

    ].copy()
)

df_09_exposure_summary["EXPOSURE_DIRECTION"] = (

    np.select(

        [

            df_09_exposure_summary["COEFFICIENT"]

            .gt(0)

            .fillna(False)

            .to_numpy(dtype=bool, na_value=False),

            df_09_exposure_summary["COEFFICIENT"]

            .lt(0)

            .fillna(False)

            .to_numpy(dtype=bool, na_value=False)
        ],

        [

            "POSITIVE",

            "NEGATIVE"
        ],

        default="NEUTRAL"
    )
)

df_09_exposure_summary["STATISTICAL_STATUS"] = (

    np.where(

        df_09_exposure_summary["SIGNIFICANT_FDR"],

        "SIGNIFICANT_AFTER_FDR",

        "NOT_SIGNIFICANT_AFTER_FDR"
    )
)

df_09_exposure_summary["SECTOR"] = (

    df_09_exposure_summary["ENTITY"]

    .map(sector_map_09)
)

sector_mask_09 = (

    df_09_exposure_summary["ENTITY_TYPE"]

    .eq("SECTOR")
)

df_09_exposure_summary.loc[

    sector_mask_09,

    "SECTOR"

] = df_09_exposure_summary.loc[

    sector_mask_09,

    "ENTITY"
]

df_09_exposure_summary["CAUSAL_INTERPRETATION"] = False

df_09_exposure_summary["PREDICTIVE_VALIDATION"] = False

print(

    "Exposure summary records:",

    len(df_09_exposure_summary)
)


# ============================================================
# 20. VALIDATION AND GOVERNANCE
# ============================================================

section_09(
    "DATA INTEGRITY VALIDATION"
)

validation_09(

    "Unique market dates",

    [not df_09_prices.index.duplicated().any()]
)

validation_09(

    "Unique market asset columns",

    [not df_09_prices.columns.duplicated().any()]
)

validation_09(

    "Benchmark preserved",

    [BENCHMARK_09 in df_09_prices.columns]
)

validation_09(

    "Validated macro quality only",

    df_09_macro_valid["QUALITY_STATUS"]

    .eq("PASSED_BASIC_CHECKS")
)

validation_09(

    "Provisional macro factors excluded",

    [

        not df_09_macro_valid["INDICATOR"]

        .isin(PROVISIONAL_EXCLUSIONS_09).any()
    ]
)

validation_09(

    "Daily factor dates aligned",

    [

        df_09_daily_factors.index.equals(

            df_09_daily_returns.index
        )
    ]
)

validation_09(

    "Pearson correlation bounds",

    df_09_correlations["PEARSON_CORRELATION"]

    .between(-1.000001, 1.000001)
)

validation_09(

    "Spearman correlation bounds",

    df_09_correlations["SPEARMAN_CORRELATION"]

    .between(-1.000001, 1.000001)
)

validation_09(

    "Nonnegative correlation lags",

    df_09_lagged_correlations["LAG"].ge(0)
)

validation_09(

    "Rolling correlation bounds",

    df_09_rolling_sensitivity["ROLLING_CORRELATION"]

    .between(-1.000001, 1.000001)
)

validation_09(

    "Regression minimum sample",

    df_09_regression_summary["OBSERVATIONS"]

    .ge(MIN_REGRESSION_OBSERVATIONS_09)
)

validation_09(

    "Regression R squared bounds",

    df_09_regression_summary["R_SQUARED"]

    .between(-1e-8, 1.000001)
)

validation_09(

    "Regression p-value bounds",

    df_09_regression_coefficients["P_VALUE"]

    .between(0, 1)
)

validation_09(

    "FDR adjusted p-value bounds",

    df_09_regression_coefficients["P_VALUE_FDR"]

    .dropna()

    .between(0, 1)
)

validation_09(

    "HAC covariance specification",

    df_09_regression_summary["COVARIANCE_TYPE"]

    .eq("HAC")
)

validation_09(

    "Unique regression coefficients",

    [

        not df_09_regression_coefficients.duplicated(

            subset=[

                "ENTITY_TYPE",

                "ENTITY",

                "FACTOR"
            ]

        ).any()
    ]
)

validation_09(

    "Point-in-time readiness blocked",

    df_09_regression_summary["POINT_IN_TIME_READY"]

    .eq(False)
)

if not df_09_stress_contributions.empty:

    stress_sum_09 = (

        df_09_stress_contributions

        .groupby(

            ["ENTITY_TYPE", "ENTITY", "SCENARIO"],

            as_index=False
        )

        ["RETURN_CONTRIBUTION_PCT"]

        .sum()
    )

    stress_check_09 = (

        df_09_stress_results.dropna(

            subset=["ESTIMATED_RETURN_IMPACT_PCT"]

        ).merge(

            stress_sum_09,

            on=[

                "ENTITY_TYPE",

                "ENTITY",

                "SCENARIO"
            ],

            how="left",

            validate="one_to_one"
        )
    )

    validation_09(

        "Stress contribution reconciliation",

        np.isclose(

            stress_check_09["ESTIMATED_RETURN_IMPACT_PCT"],

            stress_check_09["RETURN_CONTRIBUTION_PCT"],

            rtol=1e-9,

            atol=1e-9
        )
    )

else:

    validation_09(

        "Stress contribution reconciliation",

        []
    )

df_09_validation = pd.DataFrame(

    VALIDATIONS_09
)

df_09_readiness = pd.DataFrame([

    {

        "COMPONENT": "Exploratory macro sensitivity",

        "STATUS": (

            "AVAILABLE"

            if not df_09_correlations.empty

            else "UNAVAILABLE"
        )
    },

    {

        "COMPONENT": "Multifactor econometric models",

        "STATUS": (

            "AVAILABLE_IN_SAMPLE"

            if models_09

            else "UNAVAILABLE"
        )
    },

    {

        "COMPONENT": "Historical publication alignment",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Causal inference",

        "STATUS": "NOT_ESTABLISHED"
    },

    {

        "COMPONENT": "Out-of-sample validation",

        "STATUS": "NOT_PERFORMED"
    },

    {

        "COMPONENT": "Sector representativeness",

        "STATUS": "PILOT_SAMPLE_ONLY"
    },

    {

        "COMPONENT": "Survivorship bias control",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Machine learning readiness",

        "STATUS": "BLOCKED"
    },

    {

        "COMPONENT": "Production investment signals",

        "STATUS": "BLOCKED"
    }
])

print(df_09_validation.to_string(index=False))

print("\nReadiness:")

print(df_09_readiness.to_string(index=False))


# ============================================================
# 21. PLOT 252 - FACTOR COVERAGE
# ============================================================

section_09(
    "VISUAL ANALYTICS"
)

coverage_plot_09 = (

    df_09_daily_factors.count()

    .sort_values()
)

fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(

    coverage_plot_09.index,

    coverage_plot_09.values
)

ax.set_title(
    "Daily Macroeconomic Factor Coverage"
)

ax.set_xlabel("Available observations")

ax.grid(axis="x", alpha=0.25)

finish_plot_09(

    fig,

    252,

    "daily_macro_factor_coverage"
)


# ============================================================
# 22. PLOTS 253-258 - CORRELATION HEATMAPS
# ============================================================

correlation_plot_specs_09 = [

    (

        253, "ASSET", "DAILY",

        "Daily Asset Macro Correlations",

        "daily_asset_macro_correlations"
    ),

    (

        254, "SECTOR", "DAILY",

        "Daily Sector Macro Correlations",

        "daily_sector_macro_correlations"
    ),

    (

        255, "ASSET", "MONTHLY",

        "Monthly Asset Macro Correlations",

        "monthly_asset_macro_correlations"
    ),

    (

        256, "SECTOR", "MONTHLY",

        "Monthly Sector Macro Correlations",

        "monthly_sector_macro_correlations"
    ),

    (

        257, "ASSET", "QUARTERLY",

        "Quarterly Asset GDP Correlations",

        "quarterly_asset_gdp_correlations"
    ),

    (

        258, "SECTOR", "QUARTERLY",

        "Quarterly Sector GDP Correlations",

        "quarterly_sector_gdp_correlations"
    )
]

for (

    number,

    entity_type,

    frequency,

    title,

    filename

) in correlation_plot_specs_09:

    subset = df_09_correlations.loc[

        df_09_correlations["ENTITY_TYPE"].eq(entity_type)

        &

        df_09_correlations["FREQUENCY"].eq(frequency)
    ]

    matrix = subset.pivot(

        index="ENTITY",

        columns="FACTOR",

        values="PEARSON_CORRELATION"
    )

    heatmap_09(

        matrix,

        title,

        number,

        filename,

        vmin=-1,

        vmax=1
    )


# ============================================================
# 23. PLOT 259 - SPEARMAN CORRELATIONS
# ============================================================

spearman_subset_09 = df_09_correlations.loc[

    df_09_correlations["ENTITY_TYPE"].eq("ASSET")

    &

    df_09_correlations["FREQUENCY"].eq("DAILY")
]

heatmap_09(

    spearman_subset_09.pivot(

        index="ENTITY",

        columns="FACTOR",

        values="SPEARMAN_CORRELATION"
    ),

    "Daily Asset Spearman Correlations",

    259,

    "daily_asset_spearman_correlations",

    vmin=-1,

    vmax=1
)


# ============================================================
# 24. PLOT 260 - LAGGED USD CORRELATION
# ============================================================

lag_plot_09 = df_09_lagged_correlations.loc[

    df_09_lagged_correlations["ENTITY_TYPE"].eq("ASSET")

    &

    df_09_lagged_correlations["FREQUENCY"].eq("DAILY")

    &

    df_09_lagged_correlations["FACTOR"]

    .eq("USD_BRL_RETURN_PCT")
]

heatmap_09(

    lag_plot_09.pivot(

        index="ENTITY",

        columns="LAG",

        values="CORRELATION"
    ),

    "Lagged USD/BRL Asset Correlations",

    260,

    "lagged_usd_brl_correlations",

    vmin=-1,

    vmax=1
)


# ============================================================
# 25. PLOTS 261-265 - ROLLING EXPOSURES
# ============================================================

rolling_plot_specs_09 = [

    (

        261,

        "USD_BRL_RETURN_PCT",

        "Rolling USD/BRL Asset Sensitivity",

        "rolling_usd_brl_sensitivity"
    ),

    (

        262,

        "BRENT_RETURN_PCT",

        "Rolling Brent Asset Sensitivity",

        "rolling_brent_sensitivity"
    ),

    (

        263,

        "COPPER_RETURN_PCT",

        "Rolling Copper Asset Sensitivity",

        "rolling_copper_sensitivity"
    ),

    (

        264,

        "GOLD_RETURN_PCT",

        "Rolling Gold Asset Sensitivity",

        "rolling_gold_sensitivity"
    ),

    (

        265,

        "SELIC_TARGET_CHANGE_PP",

        "Rolling Interest Rate Asset Sensitivity",

        "rolling_selic_sensitivity"
    )
]

for number, factor, title, filename in (

    rolling_plot_specs_09
):

    subset = df_09_rolling_sensitivity.loc[

        df_09_rolling_sensitivity["ENTITY_TYPE"]

        .eq("ASSET")

        &

        df_09_rolling_sensitivity["FACTOR"].eq(factor)

        &

        df_09_rolling_sensitivity["WINDOW"].eq(126)
    ]

    if subset.empty:

        skip_plot_09(

            number,

            "Rolling factor unavailable"
        )

        continue

    fig, ax = plt.subplots(figsize=(15, 8))

    for entity, group in subset.groupby("ENTITY"):

        ax.plot(

            group["DATE"],

            group["ROLLING_BETA"],

            label=entity,

            linewidth=1,

            alpha=0.8
        )

    ax.axhline(

        0,

        color="black",

        linewidth=0.8
    )

    ax.set_title(

        title + " - 126 Trading Sessions"
    )

    ax.set_ylabel("Univariate rolling beta")

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=8
    )

    ax.grid(alpha=0.2)

    finish_plot_09(

        fig,

        number,

        filename
    )


# ============================================================
# 26. PLOTS 266-267 - REGRESSION COEFFICIENTS
# ============================================================

for number, entity_type in [

    (266, "ASSET"),

    (267, "SECTOR")
]:

    subset = df_09_regression_coefficients.loc[

        df_09_regression_coefficients["ENTITY_TYPE"]

        .eq(entity_type)

        &

        df_09_regression_coefficients["FACTOR"]

        .ne("const")
    ]

    matrix = subset.pivot(

        index="ENTITY",

        columns="FACTOR",

        values="COEFFICIENT"
    )

    if not matrix.empty:

        max_abs = np.nanmax(

            np.abs(matrix.to_numpy(dtype=float))
        )

        max_abs = max(max_abs, 0.01)

    else:

        max_abs = 1

    heatmap_09(

        matrix,

        f"{entity_type.title()} Multifactor OLS Exposures",

        number,

        f"{entity_type.lower()}_ols_exposures",

        vmin=-max_abs,

        vmax=max_abs
    )


# ============================================================
# 27. PLOT 268 - ADJUSTED R SQUARED
# ============================================================

r2_plot_09 = df_09_regression_summary.loc[

    df_09_regression_summary["ENTITY_TYPE"].eq("ASSET")

].sort_values("ADJUSTED_R_SQUARED")

if not r2_plot_09.empty:

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(

        r2_plot_09["ENTITY"],

        r2_plot_09["ADJUSTED_R_SQUARED"]
    )

    ax.set_title(
        "Multifactor Regression - Adjusted R Squared"
    )

    ax.set_xlabel("Adjusted R squared")

    ax.grid(axis="x", alpha=0.25)

    finish_plot_09(

        fig,

        268,

        "adjusted_r_squared"
    )

else:

    skip_plot_09(268, "No regression models")


# ============================================================
# 28. PLOT 269 - VIF
# ============================================================

vif_plot_09 = df_09_vif.loc[

    df_09_vif["ENTITY_TYPE"].eq("ASSET")

    &

    np.isfinite(df_09_vif["VIF"])
]

if not vif_plot_09.empty:

    vif_max_09 = (

        vif_plot_09.groupby("FACTOR")["VIF"]

        .max()

        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.barh(

        vif_max_09.index,

        vif_max_09.values
    )

    ax.axvline(

        VIF_WARNING_THRESHOLD_09,

        linestyle="--",

        label="Warning threshold"
    )

    ax.axvline(

        VIF_CRITICAL_THRESHOLD_09,

        linestyle=":",

        label="Critical threshold"
    )

    ax.set_title(
        "Maximum Variance Inflation Factor by Factor"
    )

    ax.set_xlabel("VIF")

    ax.legend()

    finish_plot_09(

        fig,

        269,

        "variance_inflation_factor"
    )

else:

    skip_plot_09(269, "No finite VIF estimates")


# ============================================================
# 29. PLOT 270 - SIGNIFICANT EXPOSURES
# ============================================================

significance_plot_09 = (

    df_09_regression_coefficients.loc[

        df_09_regression_coefficients["ENTITY_TYPE"]

        .eq("ASSET")

        &

        df_09_regression_coefficients["FACTOR"]

        .ne("const")

    ].copy()
)

significance_plot_09["SIGNIFICANCE_NUMERIC"] = (

    significance_plot_09["SIGNIFICANT_FDR"]

    .fillna(False)

    .astype(int)
)

heatmap_09(

    significance_plot_09.pivot(

        index="ENTITY",

        columns="FACTOR",

        values="SIGNIFICANCE_NUMERIC"
    ),

    "Statistically Significant Asset Exposures - FDR",

    270,

    "significant_asset_exposures",

    vmin=0,

    vmax=1,

    cmap="RdYlGn"
)


# ============================================================
# 30. PLOTS 271-272 - STRESS HEATMAPS
# ============================================================

for number, entity_type in [

    (271, "ASSET"),

    (272, "SECTOR")
]:

    subset = df_09_stress_results.loc[

        df_09_stress_results["ENTITY_TYPE"]

        .eq(entity_type)
    ]

    matrix = subset.pivot(

        index="ENTITY",

        columns="SCENARIO",

        values="ESTIMATED_RETURN_IMPACT_PCT"
    )

    finite_values = matrix.to_numpy(dtype=float)

    finite_values = finite_values[

        np.isfinite(finite_values)
    ]

    limit = (

        max(np.abs(finite_values).max(), 0.01)

        if len(finite_values)

        else 1
    )

    heatmap_09(

        matrix,

        f"{entity_type.title()} Macro Stress Impact (%)",

        number,

        f"{entity_type.lower()}_macro_stress",

        vmin=-limit,

        vmax=limit
    )


# ============================================================
# 31. PLOT 273 - GLOBAL RISK OFF
# ============================================================

risk_off_09 = df_09_stress_results.loc[

    df_09_stress_results["ENTITY_TYPE"].eq("ASSET")

    &

    df_09_stress_results["SCENARIO"].eq("GLOBAL_RISK_OFF")

].dropna(

    subset=["ESTIMATED_RETURN_IMPACT_PCT"]

).sort_values("ESTIMATED_RETURN_IMPACT_PCT")

if not risk_off_09.empty:

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(

        risk_off_09["ENTITY"],

        risk_off_09["ESTIMATED_RETURN_IMPACT_PCT"]
    )

    ax.axvline(

        0,

        color="black",

        linewidth=0.8
    )

    ax.set_title(
        "Conditional Asset Response - Global Risk Off"
    )

    ax.set_xlabel("Estimated return impact (%)")

    ax.grid(axis="x", alpha=0.25)

    finish_plot_09(

        fig,

        273,

        "global_risk_off_asset_response"
    )

else:

    skip_plot_09(273, "Stress results unavailable")


# ============================================================
# 32. PLOT 274 - DURBIN WATSON
# ============================================================

dw_plot_09 = df_09_regression_diagnostics.loc[

    df_09_regression_diagnostics["ENTITY_TYPE"]

    .eq("ASSET")

].sort_values("DURBIN_WATSON")

if not dw_plot_09.empty:

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(

        dw_plot_09["ENTITY"],

        dw_plot_09["DURBIN_WATSON"]
    )

    ax.axvline(

        2,

        linestyle="--",

        label="Reference value"
    )

    ax.axvspan(

        1.5,

        2.5,

        alpha=0.12
    )

    ax.set_title(
        "Regression Residual Autocorrelation Screening"
    )

    ax.set_xlabel("Durbin-Watson statistic")

    ax.legend()

    finish_plot_09(

        fig,

        274,

        "durbin_watson_diagnostics"
    )

else:

    skip_plot_09(274, "No residual diagnostics")


# ============================================================
# 33. PLOT 275 - RESIDUAL DIAGNOSTICS
# ============================================================

diagnostic_columns_09 = [

    "NON_NORMAL_RESIDUALS_FLAG",

    "HETEROSKEDASTICITY_FLAG",

    "AUTOCORRELATION_SCREEN_FLAG",

    "MULTICOLLINEARITY_FLAG"
]

diagnostic_plot_09 = (

    df_09_regression_diagnostics.loc[

        df_09_regression_diagnostics["ENTITY_TYPE"]

        .eq("ASSET")

    ].set_index("ENTITY")[diagnostic_columns_09]

    .fillna(False)

    .astype(int)
)

heatmap_09(

    diagnostic_plot_09,

    "Asset Regression Diagnostic Review Flags",

    275,

    "regression_diagnostic_flags",

    vmin=0,

    vmax=1,

    cmap="YlOrRd"
)


# ============================================================
# 34. PLOT 276 - FACTOR CORRELATION MATRIX
# ============================================================

factor_corr_09 = (

    df_09_daily_factors[rolling_factors_09]

    .corr(

        min_periods=MIN_DAILY_OBSERVATIONS_09
    )
)

heatmap_09(

    factor_corr_09,

    "Core Macroeconomic Factor Correlation Matrix",

    276,

    "core_factor_correlation_matrix",

    vmin=-1,

    vmax=1
)


# ============================================================
# 35. PLOT 277 - SECTOR REPRESENTATION
# ============================================================

membership_plot_09 = (

    df_09_sector_membership

    .sort_values("PILOT_CONSTITUENTS")
)

fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(

    membership_plot_09["SECTOR"],

    membership_plot_09["PILOT_CONSTITUENTS"]
)

ax.set_title(
    "Pilot Sector Representation"
)

ax.set_xlabel("Number of pilot securities")

ax.grid(axis="x", alpha=0.25)

finish_plot_09(

    fig,

    277,

    "pilot_sector_representation"
)


# ============================================================
# 36. PLOT 278 - MODEL OBSERVATION COVERAGE
# ============================================================

model_coverage_plot_09 = (

    df_09_regression_summary.loc[

        df_09_regression_summary["ENTITY_TYPE"]

        .eq("ASSET")

    ].sort_values("OBSERVATIONS")
)

if not model_coverage_plot_09.empty:

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(

        model_coverage_plot_09["ENTITY"],

        model_coverage_plot_09["OBSERVATIONS"]
    )

    ax.axvline(

        MIN_REGRESSION_OBSERVATIONS_09,

        linestyle="--",

        label="Minimum sample"
    )

    ax.set_title(
        "Multifactor Regression Observation Coverage"
    )

    ax.set_xlabel("Complete-case observations")

    ax.legend()

    finish_plot_09(

        fig,

        278,

        "regression_observation_coverage"
    )

else:

    skip_plot_09(278, "No completed regressions")


# ============================================================
# 37. PLOT 279 - USD EXPOSURE CONFIDENCE INTERVALS
# ============================================================

usd_plot_09 = (

    df_09_regression_coefficients.loc[

        df_09_regression_coefficients["ENTITY_TYPE"]

        .eq("ASSET")

        &

        df_09_regression_coefficients["FACTOR"]

        .eq("USD_BRL_RETURN_PCT")

    ].dropna(

        subset=[

            "COEFFICIENT",

            "CI_LOWER",

            "CI_UPPER"
        ]

    ).sort_values("COEFFICIENT")
)

if not usd_plot_09.empty:

    fig, ax = plt.subplots(figsize=(11, 8))

    y_positions = np.arange(len(usd_plot_09))

    lower_errors = (

        usd_plot_09["COEFFICIENT"]

        - usd_plot_09["CI_LOWER"]

    ).clip(lower=0)

    upper_errors = (

        usd_plot_09["CI_UPPER"]

        - usd_plot_09["COEFFICIENT"]

    ).clip(lower=0)

    ax.errorbar(

        usd_plot_09["COEFFICIENT"],

        y_positions,

        xerr=np.vstack([

            lower_errors.to_numpy(),

            upper_errors.to_numpy()
        ]),

        fmt="o",

        capsize=3
    )

    ax.set_yticks(y_positions)

    ax.set_yticklabels(usd_plot_09["ENTITY"])

    ax.axvline(

        0,

        color="black",

        linestyle="--"
    )

    ax.set_title(
        "USD/BRL Conditional Exposure - 95% HAC Confidence Intervals"
    )

    ax.set_xlabel("Regression coefficient")

    ax.grid(axis="x", alpha=0.25)

    finish_plot_09(

        fig,

        279,

        "usd_exposure_confidence_intervals"
    )

else:

    skip_plot_09(279, "USD coefficients unavailable")


# ============================================================
# 38. REPORTS
# ============================================================

section_09(
    "REPORT GENERATION"
)

df_09_errors = pd.DataFrame(

    ERRORS_09,

    columns=[

        "STAGE",

        "ENTITY_TYPE",

        "ENTITY",

        "ERROR"
    ]
)

df_09_warnings = pd.DataFrame(

    WARNINGS_09,

    columns=[

        "STAGE",

        "ITEM",

        "WARNING"
    ]
)

df_09_skipped_plots = pd.DataFrame(

    SKIPPED_PLOTS_09,

    columns=["PLOT", "REASON"]
)

REPORT_DATAFRAMES_09 = {

    "09_asset_master.csv":

        df_09_asset_master,

    "09_macro_inventory.csv":

        df_09_macro_inventory,

    "09_macro_conflicts.csv":

        df_09_macro_conflicts,

    "09_factor_metadata.csv":

        df_09_factor_metadata,

    "09_sector_membership.csv":

        df_09_sector_membership,

    "09_correlations.csv":

        df_09_correlations,

    "09_lagged_correlations.csv":

        df_09_lagged_correlations,

    "09_best_lags.csv":

        df_09_best_lags,

    "09_rolling_sensitivity.csv":

        df_09_rolling_sensitivity,

    "09_rolling_latest.csv":

        df_09_rolling_latest,

    "09_regression_summary.csv":

        df_09_regression_summary,

    "09_regression_coefficients.csv":

        df_09_regression_coefficients,

    "09_vif.csv":

        df_09_vif,

    "09_regression_diagnostics.csv":

        df_09_regression_diagnostics,

    "09_regression_residuals.csv":

        df_09_regression_residuals,

    "09_significant_exposures.csv":

        df_09_significant_exposures,

    "09_exposure_summary.csv":

        df_09_exposure_summary,

    "09_stress_parameters.csv":

        df_09_stress_parameters,

    "09_stress_results.csv":

        df_09_stress_results,

    "09_stress_contributions.csv":

        df_09_stress_contributions,

    "09_validation.csv":

        df_09_validation,

    "09_readiness.csv":

        df_09_readiness,

    "09_errors.csv":

        df_09_errors,

    "09_warnings.csv":

        df_09_warnings,

    "09_skipped_plots.csv":

        df_09_skipped_plots
}

for filename, dataframe in REPORT_DATAFRAMES_09.items():

    save_report_09(

        dataframe,

        filename
    )

PANEL_REPORTS_09 = {

    "09_daily_factors.csv":

        df_09_daily_factors,

    "09_monthly_factors.csv":

        df_09_monthly_factors,

    "09_quarterly_factors.csv":

        df_09_quarterly_factors,

    "09_sector_daily_returns.csv":

        df_09_sector_daily_returns,

    "09_sector_monthly_returns.csv":

        df_09_sector_monthly_returns,

    "09_sector_quarterly_returns.csv":

        df_09_sector_quarterly_returns
}

for filename, dataframe in PANEL_REPORTS_09.items():

    save_report_09(

        dataframe,

        filename,

        index=True
    )


# ============================================================
# 39. EXPORT TO SPYDER
# ============================================================

ip_09 = get_ipython()

if ip_09 is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_09_")

            and

            isinstance(value, pd.DataFrame)
        ):

            ip_09.user_ns[name] = value

    ip_09.user_ns["models_09"] = models_09


# ============================================================
# 40. FINAL EXECUTION STATUS
# ============================================================

section_09(
    "FINAL EXECUTION STATUS - SCRIPT 09"
)

print("Eligible market assets:", len(asset_columns_09))

print("Pilot sectors:", len(sector_members_09))

print("Trading sessions:", len(df_09_prices))

print(

    "Validated macro indicators:",

    df_09_macro_valid["INDICATOR"].nunique()
)

print(

    "Daily factor panel:",

    df_09_daily_factors.shape
)

print(

    "Monthly factor panel:",

    df_09_monthly_factors.shape
)

print(

    "Quarterly factor panel:",

    df_09_quarterly_factors.shape
)

print(

    "Correlation observations:",

    len(df_09_correlations)
)

print(

    "Lagged correlation observations:",

    len(df_09_lagged_correlations)
)

print(

    "Rolling sensitivity observations:",

    len(df_09_rolling_sensitivity)
)

print(

    "Completed asset regressions:",

    int(

        df_09_regression_summary["ENTITY_TYPE"]

        .eq("ASSET").sum()
    )
)

print(

    "Completed sector regressions:",

    int(

        df_09_regression_summary["ENTITY_TYPE"]

        .eq("SECTOR").sum()
    )
)

print(

    "Regression coefficients:",

    len(df_09_regression_coefficients)
)

print(

    "Significant exposures after FDR:",

    len(df_09_significant_exposures)
)

print(

    "VIF observations:",

    len(df_09_vif)
)

print(

    "Stress scenarios:",

    len(STRESS_SCENARIOS_09)
)

print(

    "Stress results:",

    len(df_09_stress_results)
)

print(

    "Regression execution errors:",

    len(df_09_errors)
)

print(

    "Warnings:",

    len(df_09_warnings)
)

print(

    "Validation failures:",

    int(df_09_validation["FAILED"].sum())
)

print(

    "Validation checks not tested:",

    int(

        df_09_validation["STATUS"]

        .eq("NOT_TESTED").sum()
    )
)

print("Generated plots:", len(PLOTS_09))

print("Skipped plots:", len(SKIPPED_PLOTS_09))

print("Reports saved:", len(REPORTS_09))

print("Output files saved:", SAVE_OUTPUTS_09)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_09:.2f}s"
)

print("Additional API requests: NO")

print("Original source modification: NO")

print("Synthetic historical data: NO")

print("Causal inference established: NO")

print("Out-of-sample validation: NO")

print("Point-in-time ready: NO")

print("Machine learning ready: NO")

print("Investment recommendation ready: NO")

if not df_09_errors.empty:

    section_09(
        "REGRESSION EXECUTION ERRORS"
    )

    print(df_09_errors.to_string(index=False))

if not df_09_warnings.empty:

    section_09(
        "EXECUTION WARNINGS"
    )

    print(df_09_warnings.to_string(index=False))

if not df_09_skipped_plots.empty:

    section_09(
        "SKIPPED PLOTS"
    )

    print(df_09_skipped_plots.to_string(index=False))

print("=" * 95)

if (

    not df_09_regression_summary.empty

    and

    df_09_validation["FAILED"].sum() == 0
):

    print(

        "STATUS: EXPLORATORY MACROECONOMIC "

        "SENSITIVITY COMPLETED"
    )

else:

    print(
        "STATUS: EXECUTION REVIEW REQUIRED"
    )

print("=" * 95)
