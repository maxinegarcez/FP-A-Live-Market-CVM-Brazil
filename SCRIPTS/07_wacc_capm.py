# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:34:49 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL

SCRIPT 07
WACC, CAPM AND COST OF CAPITAL ANALYTICS

Methodology:
    Historical beta estimation
    OLS regression with HAC standard errors
    Rolling beta
    Risk-free rate proxy
    Equity risk premium scenarios
    Cost of equity
    Cost of debt scenarios
    Capital structure scenarios
    WACC sensitivity analysis

Restrictions:
    No additional API requests
    No source data modification
    No automatic ticker-to-CVM mapping
    No synthetic historical market observations
    No production valuation approval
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
import statsmodels.api as sm

from IPython import get_ipython

execution_start_07 = time.perf_counter()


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

SAVE_OUTPUTS = True

DPI = 300

TRADING_DAYS = 252

MINIMUM_OBSERVATIONS = 252

ROLLING_WINDOWS = [63, 126, 252]

BENCHMARK = "^BVSP"

CONFIDENCE_LEVEL = 0.95

HAC_MAX_LAGS = 5

TAX_RATE_SCENARIO = 0.34

ERP_SCENARIOS = {

    "LOW": 0.04,

    "BASE": 0.06,

    "HIGH": 0.08
}

CREDIT_SPREAD_SCENARIOS = {

    "LOW": 0.02,

    "BASE": 0.04,

    "HIGH": 0.06
}

DEBT_WEIGHT_SCENARIOS = [

    0.00,

    0.10,

    0.20,

    0.30,

    0.40,

    0.50,

    0.60,

    0.70
]

BASE_DEBT_WEIGHT = 0.30

MAX_RISK_FREE_STALENESS_DAYS = 10

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 07 - WACC AND CAPM")
print("=" * 90)

print(f"Execution date : {datetime.now()}")
print(f"Save outputs   : {SAVE_OUTPUTS}")
print("API requests   : DISABLED")
print("Source changes : DISABLED")
print("Currency       : BRL")
print("WACC scope     : SCENARIO ANALYSIS")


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

def resolve_source_07(name):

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


required_sources_07 = [

    "df_asset_universe",

    "df_adjusted_prices",

    "df_macro_long"
]

sources_07 = {

    name: resolve_source_07(name)

    for name in required_sources_07
}

missing_sources_07 = [

    name

    for name, value in sources_07.items()

    if not isinstance(value, pd.DataFrame)
]

if missing_sources_07:

    raise RuntimeError(

        f"Required source objects unavailable: "
        f"{missing_sources_07}. "

        "Use the existing IPython console. "
        "No extraction was performed."
    )

print("\nSOURCE DATA VALIDATION")

for name, value in sources_07.items():

    print(
        f"[OK] {name}: {value.shape}"
    )


# ============================================================
# 05. SOURCE REFERENCES
# ============================================================

source_universe_07 = sources_07[
    "df_asset_universe"
]

source_prices_07 = sources_07[
    "df_adjusted_prices"
]

source_macro_07 = sources_07[
    "df_macro_long"
]

source_enriched_07 = resolve_source_07(
    "df_kpi_enriched"
)

source_shapes_07 = {

    name: dataframe.shape

    for name, dataframe in sources_07.items()
}

if isinstance(
    source_enriched_07,
    pd.DataFrame
):

    print(

        f"[OK] Optional enriched financial panel: "
        f"{source_enriched_07.shape}"
    )

else:

    print(

        "[INFO] Enriched financial panel unavailable. "
        "Independent market CAPM remains enabled."
    )


# ============================================================
# 06. SCHEMA VALIDATION
# ============================================================

required_macro_columns_07 = {

    "REFERENCE_DATE",

    "INDICATOR",

    "VALUE",

    "QUALITY_STATUS"
}

missing_macro_columns_07 = (

    required_macro_columns_07

    - set(source_macro_07.columns)
)

if missing_macro_columns_07:

    raise RuntimeError(

        f"Missing macroeconomic columns: "
        f"{sorted(missing_macro_columns_07)}"
    )

if source_prices_07.empty:

    raise RuntimeError(
        "Adjusted price source is empty."
    )

if BENCHMARK not in source_prices_07.columns:

    raise RuntimeError(

        f"Benchmark unavailable: {BENCHMARK}"
    )


# ============================================================
# 07. MARKET UNIVERSE STANDARDIZATION
# ============================================================

df_07_universe = source_universe_07.copy()

df_07_universe.columns = [

    str(column).strip().upper()

    for column in df_07_universe.columns
]

column_aliases_07 = {

    "SYMBOL": "TICKER",

    "ASSET": "TICKER",

    "COMPANY": "COMPANY_NAME",

    "NAME": "COMPANY_NAME",

    "INDUSTRY": "SECTOR"
}

for old_name, new_name in (
    column_aliases_07.items()
):

    if (

        old_name in df_07_universe.columns

        and new_name not in df_07_universe.columns
    ):

        df_07_universe = (

            df_07_universe.rename(

                columns={
                    old_name: new_name
                }
            )
        )

required_universe_columns_07 = {

    "TICKER",

    "COMPANY_NAME",

    "SECTOR"
}

missing_universe_columns_07 = (

    required_universe_columns_07

    - set(df_07_universe.columns)
)

if missing_universe_columns_07:

    raise RuntimeError(

        f"Missing universe columns: "
        f"{sorted(missing_universe_columns_07)}"
    )

df_07_universe["TICKER"] = (

    df_07_universe["TICKER"]

    .astype(str)

    .str.strip()
)

df_07_universe = (

    df_07_universe[

        [

            "TICKER",

            "COMPANY_NAME",

            "SECTOR"
        ]
    ]

    .drop_duplicates()
)

if df_07_universe.duplicated(
    "TICKER"
).any():

    raise RuntimeError(
        "Conflicting ticker metadata."
    )


# ============================================================
# 08. ADJUSTED MARKET PRICES
# ============================================================

df_07_prices = source_prices_07.copy()

df_07_prices.index = pd.to_datetime(

    df_07_prices.index,

    errors="coerce"
)

if df_07_prices.index.isna().any():

    raise RuntimeError(
        "Invalid market date index."
    )

if df_07_prices.index.tz is not None:

    df_07_prices.index = (

        df_07_prices.index.tz_localize(None)
    )

df_07_prices.index = (

    df_07_prices.index.normalize()
)

df_07_prices = df_07_prices.sort_index()

if df_07_prices.index.duplicated().any():

    raise RuntimeError(
        "Duplicate market dates."
    )

df_07_prices = df_07_prices.apply(

    pd.to_numeric,

    errors="coerce"
)

df_07_prices = df_07_prices.where(

    df_07_prices.gt(0)

    & np.isfinite(df_07_prices)
)

market_calendar_07 = (

    df_07_prices[BENCHMARK]

    .dropna()

    .index
)

df_07_prices = df_07_prices.reindex(
    market_calendar_07
)

market_end_date_07 = (

    df_07_prices.index.max()
)

market_start_date_07 = (

    df_07_prices.index.min()
)

eligible_tickers_07 = [

    ticker

    for ticker in df_07_universe["TICKER"]

    if ticker != BENCHMARK

    and ticker in df_07_prices.columns
]

if not eligible_tickers_07:

    raise RuntimeError(
        "No eligible corporate market assets."
    )

print("\nMARKET DATA SCOPE")

print(f"Start date : {market_start_date_07}")
print(f"End date   : {market_end_date_07}")
print(f"Sessions   : {len(df_07_prices):,}")
print(f"Assets     : {len(eligible_tickers_07):,}")


# ============================================================
# 09. DAILY MARKET RETURNS
# ============================================================

df_07_returns = (

    df_07_prices.pct_change(

        fill_method=None
    )

    .replace(

        [np.inf, -np.inf],

        np.nan
    )
)

market_returns_07 = (

    df_07_returns[BENCHMARK]

    .dropna()
)

if len(market_returns_07) < MINIMUM_OBSERVATIONS:

    raise RuntimeError(
        "Insufficient benchmark observations."
    )


# ============================================================
# 10. RISK-FREE RATE EXTRACTION
# ============================================================

# Selic annualized is used as a short-term
# nominal BRL risk-free rate proxy.
#
# It is not a maturity-matched sovereign yield.

risk_free_mask_07 = (

    source_macro_07[
        "INDICATOR"
    ].eq("SELIC_ANNUALIZED")

    & source_macro_07[
        "QUALITY_STATUS"
    ].eq("PASSED_BASIC_CHECKS")
)

df_07_risk_free = (

    source_macro_07.loc[

        risk_free_mask_07,

        [

            "REFERENCE_DATE",

            "VALUE",

            "QUALITY_STATUS"
        ]

    ].copy()
)

df_07_risk_free[
    "REFERENCE_DATE"
] = pd.to_datetime(

    df_07_risk_free[
        "REFERENCE_DATE"
    ],

    errors="coerce"
)

df_07_risk_free[
    "VALUE"
] = pd.to_numeric(

    df_07_risk_free["VALUE"],

    errors="coerce"
)

df_07_risk_free = (

    df_07_risk_free.dropna(

        subset=[

            "REFERENCE_DATE",

            "VALUE"
        ]
    )
)

df_07_risk_free = (

    df_07_risk_free.loc[

        df_07_risk_free[
            "REFERENCE_DATE"
        ].le(market_end_date_07)

        & df_07_risk_free[
            "VALUE"
        ].between(0, 100)

    ].copy()
)

df_07_risk_free = (

    df_07_risk_free.drop_duplicates(

        subset=[

            "REFERENCE_DATE",

            "VALUE"
        ]
    )
)

if df_07_risk_free.duplicated(
    "REFERENCE_DATE"
).any():

    raise RuntimeError(
        "Conflicting Selic observations."
    )

df_07_risk_free = (

    df_07_risk_free.sort_values(
        "REFERENCE_DATE"
    )
)

if df_07_risk_free.empty:

    raise RuntimeError(

        "Validated annualized Selic unavailable. "
        "No substitute rate was invented."
    )

df_07_risk_free[
    "RISK_FREE_ANNUAL"
] = (

    df_07_risk_free["VALUE"] / 100
)

df_07_risk_free[
    "RISK_FREE_DAILY"
] = (

    (

        1

        + df_07_risk_free[
            "RISK_FREE_ANNUAL"
        ]

    ) ** (1 / TRADING_DAYS)

    - 1
)

latest_risk_free_07 = (

    df_07_risk_free.iloc[-1]
)

RISK_FREE_RATE_07 = float(

    latest_risk_free_07[
        "RISK_FREE_ANNUAL"
    ]
)

RISK_FREE_DATE_07 = (

    latest_risk_free_07[
        "REFERENCE_DATE"
    ]
)

risk_free_staleness_07 = (

    market_end_date_07

    - RISK_FREE_DATE_07

).days

if (

    risk_free_staleness_07

    > MAX_RISK_FREE_STALENESS_DAYS
):

    raise RuntimeError(

        "Risk-free rate exceeds the permitted "
        "staleness threshold."
    )

print("\nRISK-FREE RATE")

print(

    f"Selic annualized proxy : "
    f"{RISK_FREE_RATE_07:.4%}"
)

print(f"Reference date        : {RISK_FREE_DATE_07}")

print(

    f"Calendar-day lag      : "
    f"{risk_free_staleness_07}"
)


# ============================================================
# 11. HISTORICAL MARKET PERFORMANCE
# ============================================================

market_observations_07 = len(
    market_returns_07
)

market_arithmetic_return_07 = (

    market_returns_07.mean()

    * TRADING_DAYS
)

market_geometric_return_07 = (

    np.exp(

        np.log1p(
            market_returns_07
        ).mean()

        * TRADING_DAYS
    )

    - 1
)

market_volatility_07 = (

    market_returns_07.std(ddof=1)

    * np.sqrt(TRADING_DAYS)
)

df_07_market_summary = pd.DataFrame([{

    "BENCHMARK": BENCHMARK,

    "START_DATE": market_start_date_07,

    "END_DATE": market_end_date_07,

    "OBSERVATIONS": market_observations_07,

    "ANNUAL_ARITHMETIC_RETURN_PCT":

        market_arithmetic_return_07 * 100,

    "ANNUAL_GEOMETRIC_RETURN_PCT":

        market_geometric_return_07 * 100,

    "ANNUAL_VOLATILITY_PCT":

        market_volatility_07 * 100,

    "RISK_FREE_PROXY_PCT":

        RISK_FREE_RATE_07 * 100,

    "RISK_FREE_REFERENCE_DATE":

        RISK_FREE_DATE_07
}])

print("\nHISTORICAL MARKET PERFORMANCE")

print(

    df_07_market_summary.to_string(
        index=False
    )
)


# ============================================================
# 12. HISTORICAL EXCESS RETURNS
# ============================================================

# Exact date alignment.
# No backward fill and no forward fill.
#
# Historical publication timing remains unverified.

risk_free_daily_07 = (

    df_07_risk_free.set_index(

        "REFERENCE_DATE"

    )["RISK_FREE_DAILY"]
)

df_07_excess_returns = (

    df_07_returns.sub(

        risk_free_daily_07.reindex(

            df_07_returns.index
        ),

        axis=0
    )
)

historical_market_premium_07 = (

    df_07_excess_returns[BENCHMARK]

    .dropna()

    .mean()

    * TRADING_DAYS
)

print(

    f"\nHistorical annualized market excess return: "
    f"{historical_market_premium_07:.4%}"
)

print(

    "Historical excess return is descriptive "
    "and is not automatically used as forward ERP."
)


# ============================================================
# 13. BETA ESTIMATION
# ============================================================

beta_records_07 = []

beta_errors_07 = []

beta_models_07 = {}

for ticker in eligible_tickers_07:

    try:

        paired_returns = (

            df_07_returns[

                [

                    ticker,

                    BENCHMARK
                ]

            ]

            .dropna()

            .rename(

                columns={

                    ticker: "ASSET_RETURN",

                    BENCHMARK: "MARKET_RETURN"
                }
            )
        )

        observations = len(
            paired_returns
        )

        if observations < MINIMUM_OBSERVATIONS:

            raise ValueError(

                f"Insufficient observations: "
                f"{observations}"
            )

        market_variance = (

            paired_returns[
                "MARKET_RETURN"
            ].var(ddof=1)
        )

        if (

            not np.isfinite(market_variance)

            or market_variance <= 0
        ):

            raise ValueError(
                "Invalid benchmark variance."
            )

        covariance_beta = (

            paired_returns[
                "ASSET_RETURN"
            ].cov(

                paired_returns[
                    "MARKET_RETURN"
                ]
            )

            / market_variance
        )

        X = sm.add_constant(

            paired_returns[
                "MARKET_RETURN"
            ],

            has_constant="add"
        )

        y = paired_returns[
            "ASSET_RETURN"
        ]

        model = sm.OLS(

            y,

            X
        ).fit(

            cov_type="HAC",

            cov_kwds={

                "maxlags": HAC_MAX_LAGS
            }
        )

        regression_beta = float(

            model.params[
                "MARKET_RETURN"
            ]
        )

        confidence_interval = (

            model.conf_int(

                alpha=1-CONFIDENCE_LEVEL
            )
        )

        beta_ci_lower = float(

            confidence_interval.loc[

                "MARKET_RETURN",

                0
            ]
        )

        beta_ci_upper = float(

            confidence_interval.loc[

                "MARKET_RETURN",

                1
            ]
        )

        beta_models_07[ticker] = model

        beta_records_07.append({

            "TICKER": ticker,

            "START_DATE":

                paired_returns.index.min(),

            "END_DATE":

                paired_returns.index.max(),

            "OBSERVATIONS": observations,

            "BETA_COVARIANCE":

                covariance_beta,

            "BETA_OLS":

                regression_beta,

            "BETA_DIFFERENCE":

                regression_beta

                - covariance_beta,

            "BETA_STD_ERROR_HAC":

                float(

                    model.bse[
                        "MARKET_RETURN"
                    ]
                ),

            "BETA_CI_LOWER":

                beta_ci_lower,

            "BETA_CI_UPPER":

                beta_ci_upper,

            "BETA_P_VALUE":

                float(

                    model.pvalues[
                        "MARKET_RETURN"
                    ]
                ),

            "ALPHA_DAILY_PCT":

                float(
                    model.params["const"]
                ) * 100,

            "ALPHA_ANNUAL_ARITHMETIC_PCT":

                float(
                    model.params["const"]
                ) * TRADING_DAYS * 100,

            "R_SQUARED":

                float(model.rsquared),

            "ADJUSTED_R_SQUARED":

                float(model.rsquared_adj),

            "CORRELATION_WITH_MARKET":

                paired_returns[
                    "ASSET_RETURN"
                ].corr(

                    paired_returns[
                        "MARKET_RETURN"
                    ]
                ),

            "ANNUAL_VOLATILITY_PCT":

                paired_returns[
                    "ASSET_RETURN"
                ].std(ddof=1)

                * np.sqrt(TRADING_DAYS)

                * 100,

            "ANNUAL_ARITHMETIC_RETURN_PCT":

                paired_returns[
                    "ASSET_RETURN"
                ].mean()

                * TRADING_DAYS

                * 100
        })

        print(

            f"[OK] {ticker:<12} "

            f"Beta={regression_beta:>8.4f} "

            f"R2={model.rsquared:>7.4f} "

            f"N={observations}"
        )

    except Exception as error:

        beta_errors_07.append({

            "TICKER": ticker,

            "ERROR": str(error)
        })

        print(

            f"[REVIEW] {ticker}: {error}"
        )

df_07_beta = pd.DataFrame(
    beta_records_07
)

df_07_beta_errors = pd.DataFrame(

    beta_errors_07,

    columns=[

        "TICKER",

        "ERROR"
    ]
)

if df_07_beta.empty:

    raise RuntimeError(
        "No beta estimates were generated."
    )

df_07_beta = (

    df_07_beta.merge(

        df_07_universe,

        on="TICKER",

        how="left",

        validate="one_to_one"
    )
)


# ============================================================
# 14. EXCESS RETURN CAPM REGRESSION
# ============================================================

excess_beta_records_07 = []

excess_models_07 = {}

for ticker in df_07_beta["TICKER"]:

    paired_excess = (

        df_07_excess_returns[

            [

                ticker,

                BENCHMARK
            ]

        ]

        .dropna()

        .rename(

            columns={

                ticker: "ASSET_EXCESS",

                BENCHMARK: "MARKET_EXCESS"
            }
        )
    )

    if len(paired_excess) < MINIMUM_OBSERVATIONS:

        continue

    if (

        paired_excess[
            "MARKET_EXCESS"
        ].var(ddof=1) <= 0
    ):

        continue

    X = sm.add_constant(

        paired_excess[
            "MARKET_EXCESS"
        ],

        has_constant="add"
    )

    y = paired_excess[
        "ASSET_EXCESS"
    ]

    model = sm.OLS(

        y,

        X

    ).fit(

        cov_type="HAC",

        cov_kwds={

            "maxlags": HAC_MAX_LAGS
        }
    )

    excess_models_07[ticker] = model

    interval = model.conf_int(

        alpha=1-CONFIDENCE_LEVEL
    )

    excess_beta_records_07.append({

        "TICKER": ticker,

        "CAPM_OBSERVATIONS":

            len(paired_excess),

        "BETA_EXCESS_RETURNS":

            float(

                model.params[
                    "MARKET_EXCESS"
                ]
            ),

        "CAPM_BETA_CI_LOWER":

            float(

                interval.loc[
                    "MARKET_EXCESS", 0
                ]
            ),

        "CAPM_BETA_CI_UPPER":

            float(

                interval.loc[
                    "MARKET_EXCESS", 1
                ]
            ),

        "CAPM_BETA_P_VALUE":

            float(

                model.pvalues[
                    "MARKET_EXCESS"
                ]
            ),

        "JENSEN_ALPHA_DAILY_PCT":

            float(

                model.params["const"]

            ) * 100,

        "JENSEN_ALPHA_ANNUAL_ARITHMETIC_PCT":

            float(

                model.params["const"]

            ) * TRADING_DAYS * 100,

        "CAPM_R_SQUARED":

            float(model.rsquared)
    })

df_07_capm_regression = pd.DataFrame(

    excess_beta_records_07,

    columns=[

        "TICKER",

        "CAPM_OBSERVATIONS",

        "BETA_EXCESS_RETURNS",

        "CAPM_BETA_CI_LOWER",

        "CAPM_BETA_CI_UPPER",

        "CAPM_BETA_P_VALUE",

        "JENSEN_ALPHA_DAILY_PCT",

        "JENSEN_ALPHA_ANNUAL_ARITHMETIC_PCT",

        "CAPM_R_SQUARED"
    ]
)

df_07_beta = (

    df_07_beta.merge(

        df_07_capm_regression,

        on="TICKER",

        how="left",

        validate="one_to_one"
    )
)

df_07_beta["BETA_SELECTED"] = (

    df_07_beta[
        "BETA_EXCESS_RETURNS"
    ].combine_first(

        df_07_beta["BETA_OLS"]
    )
)

df_07_beta["BETA_METHOD"] = np.where(

    df_07_beta[
        "BETA_EXCESS_RETURNS"
    ].notna(),

    "EXCESS_RETURN_OLS",

    "RAW_RETURN_OLS_FALLBACK"
)


# ============================================================
# 15. ROLLING BETA
# ============================================================

rolling_beta_frames_07 = []

for ticker in df_07_beta["TICKER"]:

    paired = (

        df_07_returns[

            [

                ticker,

                BENCHMARK
            ]
        ]
    )

    asset_returns = paired[ticker]

    benchmark_returns = (

        paired[BENCHMARK].where(

            asset_returns.notna()
        )
    )

    for window in ROLLING_WINDOWS:

        rolling_covariance = (

            asset_returns.rolling(

                window=window,

                min_periods=window

            ).cov(
                benchmark_returns
            )
        )

        rolling_variance = (

            benchmark_returns.rolling(

                window=window,

                min_periods=window

            ).var(ddof=1)
        )

        rolling_beta = (

            rolling_covariance

            / rolling_variance.where(

                rolling_variance > 0
            )
        )

        rolling_beta = (

            rolling_beta.replace(

                [np.inf, -np.inf],

                np.nan
            )
        )

        rolling_frame = pd.DataFrame({

            "DATE": rolling_beta.index,

            "TICKER": ticker,

            "WINDOW": window,

            "ROLLING_BETA":

                rolling_beta.to_numpy()
        })

        rolling_beta_frames_07.append(

            rolling_frame.dropna(

                subset=["ROLLING_BETA"]
            )
        )

df_07_rolling_beta = pd.concat(

    rolling_beta_frames_07,

    ignore_index=True
)

df_07_rolling_latest = (

    df_07_rolling_beta.sort_values("DATE")

    .drop_duplicates(

        subset=[

            "TICKER",

            "WINDOW"
        ],

        keep="last"
    )
)

df_07_rolling_summary = (

    df_07_rolling_latest.pivot(

        index="TICKER",

        columns="WINDOW",

        values="ROLLING_BETA"
    )
)

df_07_rolling_summary.columns = [

    f"BETA_ROLLING_{window}"

    for window in df_07_rolling_summary.columns
]

df_07_rolling_summary = (

    df_07_rolling_summary.reset_index()
)

df_07_beta = (

    df_07_beta.merge(

        df_07_rolling_summary,

        on="TICKER",

        how="left",

        validate="one_to_one"
    )
)


# ============================================================
# 16. CAPM COST OF EQUITY
# ============================================================

df_07_capm = df_07_beta.copy()

df_07_capm[
    "RISK_FREE_RATE_PCT"
] = (

    RISK_FREE_RATE_07 * 100
)

for scenario, premium in (
    ERP_SCENARIOS.items()
):

    df_07_capm[
        f"ERP_{scenario}_PCT"
    ] = premium * 100

    df_07_capm[
        f"COST_OF_EQUITY_{scenario}_PCT"
    ] = (

        RISK_FREE_RATE_07

        + df_07_capm[
            "BETA_SELECTED"
        ] * premium

    ) * 100

df_07_capm[
    "CAPM_STATUS"
] = (

    "PRELIMINARY_FORWARD_ERP_SCENARIO"
)

df_07_capm[
    "ERP_SOURCE"
] = (

    "USER_CONFIGURABLE_ASSUMPTION"
)

df_07_capm[
    "RISK_FREE_SOURCE"
] = (

    "SELIC_ANNUALIZED_PROXY"
)

df_07_capm[
    "POINT_IN_TIME_READY"
] = False

df_07_capm[
    "ML_READY"
] = False


# ============================================================
# 17. COST OF DEBT SCENARIOS
# ============================================================

debt_cost_records_07 = []

for scenario, spread in (
    CREDIT_SPREAD_SCENARIOS.items()
):

    cost_of_debt = (

        RISK_FREE_RATE_07 + spread
    )

    after_tax_cost = (

        cost_of_debt

        * (1 - TAX_RATE_SCENARIO)
    )

    debt_cost_records_07.append({

        "SCENARIO": scenario,

        "RISK_FREE_RATE_PCT":

            RISK_FREE_RATE_07 * 100,

        "CREDIT_SPREAD_PCT":

            spread * 100,

        "COST_OF_DEBT_PCT":

            cost_of_debt * 100,

        "TAX_RATE_PCT":

            TAX_RATE_SCENARIO * 100,

        "AFTER_TAX_COST_OF_DEBT_PCT":

            after_tax_cost * 100,

        "STATUS":

            "HYPOTHETICAL_CREDIT_SPREAD"
    })

df_07_cost_of_debt = pd.DataFrame(

    debt_cost_records_07
)


# ============================================================
# 18. FINANCIAL SECTOR EXCLUSION
# ============================================================

# Financial institutions require a different
# valuation and regulatory capital framework.
#
# Sector screening is preliminary.

financial_sector_pattern_07 = (

    r"BANK"

    r"|FINANCIAL"

    r"|INSURANCE"

    r"|FINANCE"

    r"|BANKING"

    r"|BANCO"

    r"|FINANCEIR"

    r"|SEGUR"
)

df_07_capm[
    "FINANCIAL_SECTOR_FLAG"
] = (

    df_07_capm["SECTOR"]

    .fillna("")

    .astype(str)

    .str.upper()

    .str.contains(

        financial_sector_pattern_07,

        regex=True,

        na=False
    )
)

df_07_capm[
    "WACC_SCENARIO_ELIGIBLE"
] = (

    ~df_07_capm[
        "FINANCIAL_SECTOR_FLAG"
    ]

    & df_07_capm[
        "SECTOR"
    ].notna()

    & df_07_capm[
        "SECTOR"
    ].astype(str).str.strip().ne("")

    & df_07_capm[
        "SECTOR"
    ].astype(str).str.upper().ne(
        "UNCLASSIFIED"
    )
)

df_07_wacc_eligible = (

    df_07_capm.loc[

        df_07_capm[
            "WACC_SCENARIO_ELIGIBLE"
        ]

    ].copy()
)

df_07_financial_assets = (

    df_07_capm.loc[

        df_07_capm[
            "FINANCIAL_SECTOR_FLAG"
        ]

    ].copy()
)

print("\nVALUATION SEGMENTATION")

print(

    f"CAPM assets: "
    f"{len(df_07_capm):,}"
)

print(

    f"WACC scenario eligible assets: "
    f"{len(df_07_wacc_eligible):,}"
)

print(

    f"Financial assets excluded from WACC: "
    f"{len(df_07_financial_assets):,}"
)


# ============================================================
# 19. WACC SCENARIO ENGINE
# ============================================================

wacc_records_07 = []

for _, asset in df_07_wacc_eligible.iterrows():

    ticker = asset["TICKER"]

    beta = asset["BETA_SELECTED"]

    for erp_name, erp in ERP_SCENARIOS.items():

        cost_of_equity = (

            RISK_FREE_RATE_07

            + beta * erp
        )

        for spread_name, spread in (

            CREDIT_SPREAD_SCENARIOS.items()
        ):

            cost_of_debt = (

                RISK_FREE_RATE_07

                + spread
            )

            after_tax_debt = (

                cost_of_debt

                * (1-TAX_RATE_SCENARIO)
            )

            for debt_weight in (

                DEBT_WEIGHT_SCENARIOS
            ):

                equity_weight = (

                    1-debt_weight
                )

                wacc = (

                    cost_of_equity

                    * equity_weight

                    + after_tax_debt

                    * debt_weight
                )

                wacc_records_07.append({

                    "TICKER": ticker,

                    "COMPANY_NAME":

                        asset["COMPANY_NAME"],

                    "SECTOR":

                        asset["SECTOR"],

                    "BETA_SELECTED": beta,

                    "ERP_SCENARIO": erp_name,

                    "SPREAD_SCENARIO": spread_name,

                    "RISK_FREE_RATE_PCT":

                        RISK_FREE_RATE_07 * 100,

                    "ERP_PCT":

                        erp * 100,

                    "CREDIT_SPREAD_PCT":

                        spread * 100,

                    "TAX_RATE_PCT":

                        TAX_RATE_SCENARIO * 100,

                    "COST_OF_EQUITY_PCT":

                        cost_of_equity * 100,

                    "COST_OF_DEBT_PCT":

                        cost_of_debt * 100,

                    "AFTER_TAX_COST_OF_DEBT_PCT":

                        after_tax_debt * 100,

                    "DEBT_WEIGHT_PCT":

                        debt_weight * 100,

                    "EQUITY_WEIGHT_PCT":

                        equity_weight * 100,

                    "WACC_SCENARIO_PCT":

                        wacc * 100,

                    "WACC_STATUS":

                        "FIXED_BETA_HYPOTHETICAL_SCENARIO",

                    "VALUATION_READY": False
                })

df_07_wacc_scenarios = pd.DataFrame(

    wacc_records_07
)

if df_07_wacc_scenarios.empty:

    raise RuntimeError(

        "No eligible non-financial WACC scenarios."
    )


# ============================================================
# 20. BASE WACC SCENARIO
# ============================================================

base_wacc_mask_07 = (

    df_07_wacc_scenarios[
        "ERP_SCENARIO"
    ].eq("BASE")

    & df_07_wacc_scenarios[
        "SPREAD_SCENARIO"
    ].eq("BASE")

    & np.isclose(

        df_07_wacc_scenarios[
            "DEBT_WEIGHT_PCT"
        ],

        BASE_DEBT_WEIGHT * 100
    )
)

df_07_wacc_base = (

    df_07_wacc_scenarios.loc[

        base_wacc_mask_07

    ].copy()
)

df_07_wacc_base = (

    df_07_wacc_base.sort_values(

        "WACC_SCENARIO_PCT",

        ascending=False
    )
)


# ============================================================
# 21. WACC SENSITIVITY
# ============================================================

df_07_wacc_sensitivity = (

    df_07_wacc_scenarios.loc[

        df_07_wacc_scenarios[
            "SPREAD_SCENARIO"
        ].eq("BASE")

    ]

    .groupby(

        [

            "ERP_PCT",

            "DEBT_WEIGHT_PCT"
        ]
    )["WACC_SCENARIO_PCT"]

    .median()

    .unstack(
        "DEBT_WEIGHT_PCT"
    )
)

df_07_wacc_range = (

    df_07_wacc_scenarios.groupby(

        "TICKER"

    )["WACC_SCENARIO_PCT"]

    .agg(

        WACC_MIN_PCT="min",

        WACC_MEDIAN_PCT="median",

        WACC_MAX_PCT="max"
    )

    .reset_index()
)

df_07_wacc_range[
    "WACC_RANGE_PP"
] = (

    df_07_wacc_range[
        "WACC_MAX_PCT"
    ]

    - df_07_wacc_range[
        "WACC_MIN_PCT"
    ]
)


# ============================================================
# 22. SECTOR BETA ANALYTICS
# ============================================================

df_07_sector_beta = (

    df_07_capm.groupby(

        "SECTOR",

        dropna=False
    )

    .agg(

        ASSETS=(

            "TICKER",

            "nunique"
        ),

        MEDIAN_BETA=(

            "BETA_SELECTED",

            "median"
        ),

        MEAN_BETA=(

            "BETA_SELECTED",

            "mean"
        ),

        MEDIAN_COST_OF_EQUITY_PCT=(

            "COST_OF_EQUITY_BASE_PCT",

            "median"
        ),

        MEDIAN_R_SQUARED=(

            "R_SQUARED",

            "median"
        )
    )

    .reset_index()
)

df_07_sector_beta[
    "SECTOR_STATUS"
] = np.where(

    df_07_sector_beta[
        "ASSETS"
    ].ge(3),

    "PILOT_MULTIPLE_ASSETS",

    "INSUFFICIENT_SECTOR_REPRESENTATIVENESS"
)


# ============================================================
# 23. SECTOR WACC ANALYTICS
# ============================================================

df_07_sector_wacc = (

    df_07_wacc_base.groupby(

        "SECTOR",

        dropna=False
    )

    .agg(

        ASSETS=(

            "TICKER",

            "nunique"
        ),

        MEDIAN_WACC_SCENARIO_PCT=(

            "WACC_SCENARIO_PCT",

            "median"
        ),

        MEDIAN_COST_OF_EQUITY_PCT=(

            "COST_OF_EQUITY_PCT",

            "median"
        )
    )

    .reset_index()
)

df_07_sector_wacc[
    "STATUS"
] = (

    "PILOT_SCENARIO_NOT_SECTOR_ESTIMATE"
)


# ============================================================
# 24. BETA RISK CLASSIFICATION
# ============================================================

df_07_capm[
    "BETA_RISK_CLASS"
] = np.select(

    [

        df_07_capm[
            "BETA_SELECTED"
        ].lt(0),

        df_07_capm[
            "BETA_SELECTED"
        ].lt(0.75),

        df_07_capm[
            "BETA_SELECTED"
        ].le(1.25)
    ],

    [

        "NEGATIVE_MARKET_SENSITIVITY",

        "LOW_MARKET_SENSITIVITY",

        "MODERATE_MARKET_SENSITIVITY"
    ],

    default="HIGH_MARKET_SENSITIVITY"
)

# Beta measures systematic market sensitivity,
# not total corporate or credit risk.


# ============================================================
# 25. BETA STABILITY ANALYSIS
# ============================================================

df_07_beta_stability = (

    df_07_rolling_beta.groupby(

        [

            "TICKER",

            "WINDOW"
        ]
    )["ROLLING_BETA"]

    .agg(

        OBSERVATIONS="count",

        MEAN_BETA="mean",

        MEDIAN_BETA="median",

        STD_BETA="std",

        MIN_BETA="min",

        MAX_BETA="max"
    )

    .reset_index()
)

df_07_beta_stability[
    "BETA_RANGE"
] = (

    df_07_beta_stability[
        "MAX_BETA"
    ]

    - df_07_beta_stability[
        "MIN_BETA"
    ]
)


# ============================================================
# 26. MATHEMATICAL VALIDATION
# ============================================================

validation_records_07 = []


def register_validation_07(

    name,

    condition
):

    condition = pd.Series(
        condition
    ).dropna()

    observations = len(condition)

    passed = int(condition.sum())

    validation_records_07.append({

        "CHECK": name,

        "OBSERVATIONS": observations,

        "PASSED": passed,

        "FAILED":

            observations-passed,

        "PASS_RATE_PCT":

            passed/observations*100

            if observations > 0

            else np.nan
    })


register_validation_07(

    "OLS beta equals covariance beta",

    np.isclose(

        df_07_beta[
            "BETA_OLS"
        ],

        df_07_beta[
            "BETA_COVARIANCE"
        ],

        rtol=1e-8,

        atol=1e-10
    )
)

register_validation_07(

    "Beta confidence interval contains estimate",

    (

        df_07_beta[
            "BETA_OLS"
        ].ge(

            df_07_beta[
                "BETA_CI_LOWER"
            ]
        )

        & df_07_beta[
            "BETA_OLS"
        ].le(

            df_07_beta[
                "BETA_CI_UPPER"
            ]
        )
    )
)

register_validation_07(

    "R-squared between zero and one",

    df_07_beta[
        "R_SQUARED"
    ].between(0, 1)
)

register_validation_07(

    "Minimum beta observations",

    df_07_beta[
        "OBSERVATIONS"
    ].ge(MINIMUM_OBSERVATIONS)
)

register_validation_07(

    "Capital structure weights equal 100 percent",

    np.isclose(

        df_07_wacc_scenarios[
            "DEBT_WEIGHT_PCT"
        ]

        + df_07_wacc_scenarios[
            "EQUITY_WEIGHT_PCT"
        ],

        100
    )
)

expected_capm_07 = (

    RISK_FREE_RATE_07

    + df_07_capm[
        "BETA_SELECTED"
    ] * ERP_SCENARIOS["BASE"]

) * 100

register_validation_07(

    "CAPM mathematical identity",

    np.isclose(

        df_07_capm[
            "COST_OF_EQUITY_BASE_PCT"
        ],

        expected_capm_07
    )
)

expected_wacc_07 = (

    df_07_wacc_scenarios[
        "COST_OF_EQUITY_PCT"
    ]

    * df_07_wacc_scenarios[
        "EQUITY_WEIGHT_PCT"
    ] / 100

    + df_07_wacc_scenarios[
        "AFTER_TAX_COST_OF_DEBT_PCT"
    ]

    * df_07_wacc_scenarios[
        "DEBT_WEIGHT_PCT"
    ] / 100
)

register_validation_07(

    "WACC mathematical identity",

    np.isclose(

        df_07_wacc_scenarios[
            "WACC_SCENARIO_PCT"
        ],

        expected_wacc_07
    )
)

register_validation_07(

    "Finite WACC scenario values",

    np.isfinite(

        df_07_wacc_scenarios[
            "WACC_SCENARIO_PCT"
        ]
    )
)

register_validation_07(

    "Unique base WACC ticker observations",

    ~df_07_wacc_base.duplicated(

        subset=["TICKER"],

        keep=False
    )
)

register_validation_07(

    "Financial sector excluded from WACC",

    ~df_07_wacc_scenarios[
        "TICKER"
    ].isin(

        df_07_financial_assets[
            "TICKER"
        ]
    )
)

register_validation_07(

    "Original source shapes preserved",

    [

        dataframe.shape

        == source_shapes_07[name]

        for name, dataframe in sources_07.items()
    ]
)

df_07_validation = pd.DataFrame(

    validation_records_07
)

print("\n" + "=" * 90)
print("WACC AND CAPM VALIDATION")
print("=" * 90)

print(

    df_07_validation.to_string(
        index=False
    )
)


# ============================================================
# 27. PRODUCTION READINESS
# ============================================================

df_07_readiness = pd.DataFrame([

    (
        "Historical market prices",
        "AVAILABLE"
    ),

    (
        "Historical beta",
        "AVAILABLE"
    ),

    (
        "OLS regression",
        "AVAILABLE"
    ),

    (
        "Rolling beta",
        "AVAILABLE"
    ),

    (
        "Risk-free rate",
        "SELIC_PROXY"
    ),

    (
        "Forward equity risk premium",
        "SCENARIO_ASSUMPTION"
    ),

    (
        "Cost of equity",
        "PRELIMINARY"
    ),

    (
        "Company-specific credit spread",
        "PENDING"
    ),

    (
        "Company-specific cost of debt",
        "PENDING"
    ),

    (
        "Ticker to CVM mapping",
        "PENDING_VERIFICATION"
    ),

    (
        "Market value of equity",
        "PENDING"
    ),

    (
        "Market value of debt",
        "PENDING"
    ),

    (
        "Company-specific tax methodology",
        "PENDING"
    ),

    (
        "WACC scenarios",
        "AVAILABLE_PRELIMINARY"
    ),

    (
        "Company-specific production WACC",
        "NOT_READY"
    ),

    (
        "Point-in-time predictive model",
        "NOT_READY"
    )

], columns=[

    "COMPONENT",

    "STATUS"
])


# ============================================================
# 28. PLOT CONFIGURATION
# ============================================================

sns.set_theme(

    style="whitegrid",

    context="notebook",

    palette="deep"
)

plt.rcParams.update({

    "figure.figsize": (13, 7),

    "figure.dpi": 110,

    "axes.titlesize": 15,

    "axes.labelsize": 11,

    "font.size": 10
})

generated_07_plots = []

skipped_07_plots = []


def finalize_plot_07(

    figure,

    filename
):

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

    generated_07_plots.append(
        filename
    )

    plt.show()

    plt.close(figure)


def skip_plot_07(

    filename,

    reason
):

    skipped_07_plots.append({

        "PLOT": filename,

        "REASON": reason
    })

    print(

        f"Plot skipped: {filename} | {reason}"
    )


def ranking_plot_07(

    dataframe,

    metric,

    title,

    xlabel,

    filename
):

    data = (

        dataframe[

            [

                "TICKER",

                metric
            ]
        ]

        .dropna()

        .sort_values(metric)
    )

    if data.empty:

        skip_plot_07(

            filename,

            "No eligible observations"
        )

        return

    fig, ax = plt.subplots(

        figsize=(14, 9)
    )

    ax.barh(

        data["TICKER"],

        data[metric],

        color="#376996"
    )

    ax.axvline(

        0,

        color="black",

        linewidth=0.8
    )

    ax.set_title(title)

    ax.set_xlabel(xlabel)

    ax.set_ylabel("Ticker")

    finalize_plot_07(

        fig,

        filename
    )


# ============================================================
# 29. PLOT 74 - RISK-FREE RATE
# ============================================================

fig, ax = plt.subplots()

ax.plot(

    df_07_risk_free["REFERENCE_DATE"],

    df_07_risk_free[
        "RISK_FREE_ANNUAL"
    ] * 100,

    color="#376996"
)

ax.set_title(

    "Brazilian Risk-Free Rate Proxy - Selic"
)

ax.set_ylabel("Annual Rate (%)")

ax.set_xlabel("Date")

finalize_plot_07(

    fig,

    "74_risk_free_rate.png"
)


# ============================================================
# 30. PLOT 75 - MARKET PERFORMANCE
# ============================================================

market_wealth_07 = (

    1+market_returns_07

).cumprod()

fig, ax = plt.subplots()

ax.plot(

    market_wealth_07.index,

    market_wealth_07,

    color="#2A9D8F"
)

ax.set_title(

    "Ibovespa Historical Growth Index"
)

ax.set_xlabel("Date")

ax.set_ylabel("Growth of BRL 1")

finalize_plot_07(

    fig,

    "75_market_performance.png"
)


# ============================================================
# 31. PLOT 76 - HISTORICAL BETA
# ============================================================

ranking_plot_07(

    df_07_capm,

    "BETA_SELECTED",

    "Historical Market Beta by Asset",

    "Beta",

    "76_historical_beta.png"
)


# ============================================================
# 32. PLOT 77 - BETA CONFIDENCE INTERVALS
# ============================================================

plot_data = (

    df_07_beta.sort_values(
        "BETA_OLS"
    )
)

lower_error = (

    plot_data["BETA_OLS"]

    - plot_data["BETA_CI_LOWER"]
).clip(lower=0)

upper_error = (

    plot_data["BETA_CI_UPPER"]

    - plot_data["BETA_OLS"]
).clip(lower=0)

fig, ax = plt.subplots(

    figsize=(14, 9)
)

ax.errorbar(

    plot_data["BETA_OLS"],

    plot_data["TICKER"],

    xerr=np.vstack([

        lower_error,

        upper_error
    ]),

    fmt="o",

    capsize=4,

    color="#376996"
)

ax.axvline(

    1,

    linestyle="--",

    color="black"
)

ax.set_title(

    "OLS Beta - 95% HAC Confidence Intervals"
)

ax.set_xlabel("Beta")

finalize_plot_07(

    fig,

    "77_beta_confidence_intervals.png"
)


# ============================================================
# 33. PLOT 78 - REGRESSION R-SQUARED
# ============================================================

ranking_plot_07(

    df_07_beta,

    "R_SQUARED",

    "Market Regression Explanatory Power",

    "R-Squared",

    "78_regression_r_squared.png"
)


# ============================================================
# 34. PLOT 79 - BETA VS VOLATILITY
# ============================================================

fig, ax = plt.subplots()

sns.scatterplot(

    data=df_07_capm,

    x="BETA_SELECTED",

    y="ANNUAL_VOLATILITY_PCT",

    hue="SECTOR",

    s=100,

    ax=ax
)

ax.set_title(

    "Systematic Market Sensitivity vs Total Volatility"
)

ax.set_xlabel("Beta")

ax.set_ylabel("Annualized Volatility (%)")

ax.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left"
)

finalize_plot_07(

    fig,

    "79_beta_vs_volatility.png"
)


# ============================================================
# 35. PLOT 80 - ROLLING BETA 63 DAYS
# ============================================================

def rolling_beta_plot_07(

    window,

    filename
):

    data = (

        df_07_rolling_beta.loc[

            df_07_rolling_beta[
                "WINDOW"
            ].eq(window)
        ]
    )

    if data.empty:

        skip_plot_07(

            filename,

            "Insufficient rolling observations"
        )

        return

    fig, ax = plt.subplots(

        figsize=(16, 9)
    )

    for ticker, group in data.groupby(

        "TICKER"
    ):

        ax.plot(

            group["DATE"],

            group["ROLLING_BETA"],

            label=ticker,

            alpha=0.8,

            linewidth=1
        )

    ax.axhline(

        1,

        color="black",

        linestyle="--"
    )

    ax.set_title(

        f"Rolling Market Beta - {window} Sessions"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Rolling Beta")

    ax.legend(

        bbox_to_anchor=(1.02, 1),

        loc="upper left",

        fontsize=8
    )

    finalize_plot_07(

        fig,

        filename
    )


rolling_beta_plot_07(

    63,

    "80_rolling_beta_63.png"
)


# ============================================================
# 36. PLOT 81 - ROLLING BETA 126 DAYS
# ============================================================

rolling_beta_plot_07(

    126,

    "81_rolling_beta_126.png"
)


# ============================================================
# 37. PLOT 82 - ROLLING BETA 252 DAYS
# ============================================================

rolling_beta_plot_07(

    252,

    "82_rolling_beta_252.png"
)


# ============================================================
# 38. PLOT 83 - BETA STABILITY
# ============================================================

plot_data = (

    df_07_beta_stability.loc[

        df_07_beta_stability[
            "WINDOW"
        ].eq(252)
    ]
)

ranking_plot_07(

    plot_data,

    "STD_BETA",

    "Rolling Beta Instability - 252 Sessions",

    "Standard Deviation of Rolling Beta",

    "83_beta_stability.png"
)


# ============================================================
# 39. PLOT 84 - SECTOR BETA
# ============================================================

plot_data = (

    df_07_sector_beta.sort_values(

        "MEDIAN_BETA"
    )
)

fig, ax = plt.subplots(

    figsize=(14, 9)
)

sector_labels = (

    plot_data["SECTOR"].astype(str)

    + " (n="

    + plot_data["ASSETS"].astype(str)

    + ")"
)

ax.barh(

    sector_labels,

    plot_data["MEDIAN_BETA"],

    color="#457B9D"
)

ax.axvline(

    1,

    linestyle="--",

    color="black"
)

ax.set_title(

    "Pilot Sector Median Beta"
)

ax.set_xlabel("Median Beta")

finalize_plot_07(

    fig,

    "84_sector_beta.png"
)


# ============================================================
# 40. PLOT 85 - JENSEN ALPHA
# ============================================================

ranking_plot_07(

    df_07_capm,

    "JENSEN_ALPHA_ANNUAL_ARITHMETIC_PCT",

    "Historical Jensen Alpha - Annualized",

    "Arithmetic Annualized Alpha (%)",

    "85_jensen_alpha.png"
)


# ============================================================
# 41. PLOT 86 - SECURITY MARKET LINE
# ============================================================

beta_min = min(

    0,

    df_07_capm[
        "BETA_SELECTED"
    ].min()
)

beta_max = max(

    2,

    df_07_capm[
        "BETA_SELECTED"
    ].max()
)

beta_grid = np.linspace(

    beta_min,

    beta_max,

    100
)

fig, ax = plt.subplots(

    figsize=(14, 8)
)

for scenario, premium in (

    ERP_SCENARIOS.items()
):

    expected_return = (

        RISK_FREE_RATE_07

        + beta_grid * premium

    ) * 100

    ax.plot(

        beta_grid,

        expected_return,

        label=f"{scenario} ERP"
    )

ax.scatter(

    df_07_capm[
        "BETA_SELECTED"
    ],

    df_07_capm[
        "COST_OF_EQUITY_BASE_PCT"
    ],

    color="black",

    s=35
)

ax.set_title(

    "Security Market Line - CAPM Scenarios"
)

ax.set_xlabel("Beta")

ax.set_ylabel("Required Return (%)")

ax.legend()

finalize_plot_07(

    fig,

    "86_security_market_line.png"
)


# ============================================================
# 42. PLOT 87 - COST OF EQUITY
# ============================================================

ranking_plot_07(

    df_07_capm,

    "COST_OF_EQUITY_BASE_PCT",

    "CAPM Cost of Equity - Base ERP Scenario",

    "Cost of Equity (%)",

    "87_cost_of_equity.png"
)


# ============================================================
# 43. PLOT 88 - EQUITY RISK PREMIUM SENSITIVITY
# ============================================================

plot_data = (

    df_07_capm.set_index("TICKER")[

        [

            "COST_OF_EQUITY_LOW_PCT",

            "COST_OF_EQUITY_BASE_PCT",

            "COST_OF_EQUITY_HIGH_PCT"
        ]
    ]
)

plot_data.columns = [

    "Low ERP",

    "Base ERP",

    "High ERP"
]

fig, ax = plt.subplots(

    figsize=(16, 9)
)

plot_data.plot(

    kind="bar",

    ax=ax
)

ax.set_title(

    "Cost of Equity - ERP Sensitivity"
)

ax.set_xlabel("Ticker")

ax.set_ylabel("Cost of Equity (%)")

ax.tick_params(

    axis="x",

    rotation=45
)

finalize_plot_07(

    fig,

    "88_equity_risk_premium_sensitivity.png"
)


# ============================================================
# 44. PLOT 89 - COST OF DEBT
# ============================================================

plot_data = (

    df_07_cost_of_debt.set_index(

        "SCENARIO"

    )[

        [

            "COST_OF_DEBT_PCT",

            "AFTER_TAX_COST_OF_DEBT_PCT"
        ]
    ]
)

plot_data.columns = [

    "Pre-Tax Cost of Debt",

    "After-Tax Cost of Debt"
]

fig, ax = plt.subplots()

plot_data.plot(

    kind="bar",

    ax=ax
)

ax.set_title(

    "Cost of Debt - Credit Spread Scenarios"
)

ax.set_xlabel("Credit Spread Scenario")

ax.set_ylabel("Annual Cost (%)")

ax.tick_params(

    axis="x",

    rotation=0
)

finalize_plot_07(

    fig,

    "89_cost_of_debt_scenarios.png"
)


# ============================================================
# 45. PLOT 90 - BASE WACC
# ============================================================

ranking_plot_07(

    df_07_wacc_base,

    "WACC_SCENARIO_PCT",

    "WACC - Hypothetical Base Capital Structure",

    "WACC Scenario (%)",

    "90_base_wacc_scenario.png"
)


# ============================================================
# 46. PLOT 91 - WACC SENSITIVITY HEATMAP
# ============================================================

fig, ax = plt.subplots(

    figsize=(14, 8)
)

sns.heatmap(

    df_07_wacc_sensitivity,

    annot=True,

    fmt=".2f",

    cmap="YlGnBu",

    linewidths=0.5,

    ax=ax
)

ax.set_title(

    "Median WACC Scenario - ERP and Debt Weight"
)

ax.set_xlabel("Debt Weight (%)")

ax.set_ylabel("Equity Risk Premium (%)")

finalize_plot_07(

    fig,

    "91_wacc_sensitivity_heatmap.png"
)


# ============================================================
# 47. PLOT 92 - CAPITAL STRUCTURE SENSITIVITY
# ============================================================

plot_data = (

    df_07_wacc_scenarios.loc[

        df_07_wacc_scenarios[
            "ERP_SCENARIO"
        ].eq("BASE")

        & df_07_wacc_scenarios[
            "SPREAD_SCENARIO"
        ].eq("BASE")
    ]
)

fig, ax = plt.subplots(

    figsize=(15, 9)
)

for ticker, group in plot_data.groupby(

    "TICKER"
):

    group = group.sort_values(

        "DEBT_WEIGHT_PCT"
    )

    ax.plot(

        group["DEBT_WEIGHT_PCT"],

        group["WACC_SCENARIO_PCT"],

        marker="o",

        label=ticker
    )

ax.set_title(

    "Fixed-Beta WACC Capital Structure Sensitivity"
)

ax.set_xlabel("Hypothetical Debt Weight (%)")

ax.set_ylabel("WACC Scenario (%)")

ax.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left",

    fontsize=8
)

finalize_plot_07(

    fig,

    "92_capital_structure_sensitivity.png"
)


# ============================================================
# 48. PLOT 93 - WACC SCENARIO RANGE
# ============================================================

plot_data = (

    df_07_wacc_range.sort_values(

        "WACC_MEDIAN_PCT"
    )
)

fig, ax = plt.subplots(

    figsize=(14, 9)
)

ax.hlines(

    y=plot_data["TICKER"],

    xmin=plot_data["WACC_MIN_PCT"],

    xmax=plot_data["WACC_MAX_PCT"],

    color="#457B9D",

    linewidth=3
)

ax.scatter(

    plot_data["WACC_MEDIAN_PCT"],

    plot_data["TICKER"],

    color="#E76F51",

    label="Scenario Median"
)

ax.set_title(

    "WACC Range Across Configured Scenarios"
)

ax.set_xlabel("WACC Scenario (%)")

ax.legend()

finalize_plot_07(

    fig,

    "93_wacc_scenario_range.png"
)


# ============================================================
# 49. PLOT 94 - SECTOR WACC
# ============================================================

plot_data = (

    df_07_sector_wacc.sort_values(

        "MEDIAN_WACC_SCENARIO_PCT"
    )
)

fig, ax = plt.subplots(

    figsize=(14, 9)
)

sector_labels = (

    plot_data["SECTOR"].astype(str)

    + " (n="

    + plot_data["ASSETS"].astype(str)

    + ")"
)

ax.barh(

    sector_labels,

    plot_data[
        "MEDIAN_WACC_SCENARIO_PCT"
    ],

    color="#2A9D8F"
)

ax.set_title(

    "Pilot Sector Median WACC Scenarios"
)

ax.set_xlabel("Median WACC Scenario (%)")

finalize_plot_07(

    fig,

    "94_sector_wacc_scenarios.png"
)


# ============================================================
# 50. PLOT 95 - BETA CORRELATION MATRIX
# ============================================================

correlation_columns_07 = [

    "BETA_SELECTED",

    "R_SQUARED",

    "ANNUAL_VOLATILITY_PCT",

    "ANNUAL_ARITHMETIC_RETURN_PCT",

    "JENSEN_ALPHA_ANNUAL_ARITHMETIC_PCT"
]

df_07_metric_correlation = (

    df_07_capm[
        correlation_columns_07
    ]

    .corr(

        method="spearman",

        min_periods=10
    )
)

if df_07_metric_correlation.notna().any().any():

    fig, ax = plt.subplots(

        figsize=(12, 10)
    )

    sns.heatmap(

        df_07_metric_correlation,

        annot=True,

        fmt=".2f",

        cmap="RdBu_r",

        center=0,

        vmin=-1,

        vmax=1,

        square=True,

        ax=ax
    )

    ax.set_title(

        "Market Risk Metrics - Spearman Correlation"
    )

    finalize_plot_07(

        fig,

        "95_market_risk_correlation.png"
    )

else:

    skip_plot_07(

        "95_market_risk_correlation.png",

        "Insufficient correlation observations"
    )


# ============================================================
# 51. PLOT 96 - MODEL VALIDATION
# ============================================================

plot_data = (

    df_07_validation.dropna(

        subset=["PASS_RATE_PCT"]
    )
)

fig, ax = plt.subplots(

    figsize=(15, 9)
)

ax.barh(

    plot_data["CHECK"],

    plot_data["PASS_RATE_PCT"],

    color="#2A9D8F"
)

ax.set_xlim(0, 105)

ax.set_title(

    "WACC and CAPM Mathematical Validation"
)

ax.set_xlabel("Validation Pass Rate (%)")

finalize_plot_07(

    fig,

    "96_wacc_capm_validation.png"
)


# ============================================================
# 52. PLOT 97 - PRODUCTION READINESS
# ============================================================

readiness_counts_07 = (

    df_07_readiness["STATUS"]

    .value_counts()

    .sort_values()
)

fig, ax = plt.subplots(

    figsize=(14, 8)
)

readiness_counts_07.plot(

    kind="barh",

    ax=ax,

    color="#457B9D"
)

ax.set_title(

    "Cost of Capital Production Readiness"
)

ax.set_xlabel("Components")

ax.set_ylabel("Readiness Status")

finalize_plot_07(

    fig,

    "97_cost_of_capital_readiness.png"
)


# ============================================================
# 53. TECHNICAL BACKLOG
# ============================================================

backlog_entries_07 = [

    "SCRIPT 07: Replace Selic proxy with a "
    "maturity-matched nominal BRL sovereign yield.",

    "SCRIPT 07: Validate forward-looking Brazilian "
    "equity risk premium methodology.",

    "SCRIPT 07: Verify ticker-to-CNPJ and CVM "
    "company mappings.",

    "SCRIPT 07: Obtain verified shares outstanding "
    "for all relevant share classes.",

    "SCRIPT 07: Calculate company-level market "
    "capitalization without share-class duplication.",

    "SCRIPT 07: Validate market or book-value "
    "debt proxy methodology.",

    "SCRIPT 07: Estimate company-specific marginal "
    "cost of debt and credit spreads.",

    "SCRIPT 07: Validate tax shield eligibility "
    "and company-specific tax assumptions.",

    "SCRIPT 07: Implement unlevered and relevered "
    "beta after capital structure validation.",

    "SCRIPT 07: Model leverage-dependent credit "
    "spreads before capital structure optimization.",

    "SCRIPT 07: Do not interpret fixed-beta WACC "
    "sensitivity as optimal capital structure.",

    "SCRIPT 07: Review beta stability and "
    "alternative regression specifications.",

    "SCRIPT 07: Validate sector classifications "
    "and expand pilot sector sample coverage.",

    "SCRIPT 07: Confirm historical benchmark "
    "return methodology and dividend treatment.",

    "SCRIPT 07: Validate point-in-time macroeconomic "
    "availability and historical filing dates.",

    "SCRIPT 07: Develop separate financial "
    "institution valuation methodology.",

    "SCRIPT 07: Review Script 06A accounting "
    "completeness before production DCF."
]

backlog_path_07 = (

    CONFIG_DIR / "TECHNICAL_BACKLOG.txt"
)

if SAVE_OUTPUTS:

    existing_text = (

        backlog_path_07.read_text(

            encoding="utf-8-sig"
        )

        if backlog_path_07.exists()

        else ""
    )

    existing_entries = set(

        line.strip()

        for line in existing_text.splitlines()
    )

    new_entries = [

        entry

        for entry in backlog_entries_07

        if entry not in existing_entries
    ]

    if new_entries:

        with backlog_path_07.open(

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
# 54. REPORT EXPORTS
# ============================================================

df_07_skipped_plots = pd.DataFrame(

    skipped_07_plots,

    columns=[

        "PLOT",

        "REASON"
    ]
)

reports_07 = {

    "07_market_summary.csv":

        df_07_market_summary,

    "07_beta_estimates.csv":

        df_07_beta,

    "07_beta_errors.csv":

        df_07_beta_errors,

    "07_capm_regression.csv":

        df_07_capm_regression,

    "07_capm_cost_of_equity.csv":

        df_07_capm,

    "07_rolling_beta_summary.csv":

        df_07_rolling_summary,

    "07_beta_stability.csv":

        df_07_beta_stability,

    "07_cost_of_debt_scenarios.csv":

        df_07_cost_of_debt,

    "07_wacc_scenarios.csv":

        df_07_wacc_scenarios,

    "07_wacc_base_scenario.csv":

        df_07_wacc_base,

    "07_wacc_sensitivity.csv":

        df_07_wacc_sensitivity.reset_index(),

    "07_wacc_scenario_range.csv":

        df_07_wacc_range,

    "07_sector_beta.csv":

        df_07_sector_beta,

    "07_sector_wacc.csv":

        df_07_sector_wacc,

    "07_market_risk_correlation.csv":

        df_07_metric_correlation.reset_index(),

    "07_validation.csv":

        df_07_validation,

    "07_production_readiness.csv":

        df_07_readiness,

    "07_skipped_plots.csv":

        df_07_skipped_plots
}

saved_07_reports = []

if SAVE_OUTPUTS:

    for filename, report_df in (

        reports_07.items()
    ):

        report_df.to_csv(

            REPORTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"
        )

        saved_07_reports.append(filename)

        print(f"Report saved: {filename}")


# ============================================================
# 55. FINAL EXECUTION STATUS
# ============================================================

execution_time_07 = (

    time.perf_counter()

    - execution_start_07
)

validation_failures_07 = int(

    df_07_validation[
        "FAILED"
    ].sum()
)

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 07")
print("=" * 90)

print(

    f"Market assets requested       : "
    f"{len(eligible_tickers_07):,}"
)

print(

    f"Historical beta estimates     : "
    f"{len(df_07_beta):,}"
)

print(

    f"Excess return CAPM models     : "
    f"{len(df_07_capm_regression):,}"
)

print(

    f"Beta estimation errors        : "
    f"{len(df_07_beta_errors):,}"
)

print(

    f"Rolling beta observations     : "
    f"{len(df_07_rolling_beta):,}"
)

print(

    f"Market trading sessions       : "
    f"{len(df_07_prices):,}"
)

print(

    f"Risk-free rate proxy          : "
    f"{RISK_FREE_RATE_07:.4%}"
)

print(

    f"Risk-free reference date      : "
    f"{RISK_FREE_DATE_07.date()}"
)

print(

    f"Risk-free staleness days      : "
    f"{risk_free_staleness_07}"
)

print(

    f"Historical market return      : "
    f"{market_geometric_return_07:.4%}"
)

print(

    f"Historical market volatility  : "
    f"{market_volatility_07:.4%}"
)

print(

    f"Historical market premium     : "
    f"{historical_market_premium_07:.4%}"
)

print(

    f"Forward ERP base assumption   : "
    f"{ERP_SCENARIOS['BASE']:.2%}"
)

print(

    f"Base credit spread assumption : "
    f"{CREDIT_SPREAD_SCENARIOS['BASE']:.2%}"
)

print(

    f"Base debt weight assumption   : "
    f"{BASE_DEBT_WEIGHT:.2%}"
)

print(

    f"Tax rate scenario             : "
    f"{TAX_RATE_SCENARIO:.2%}"
)

print(

    f"Financial assets excluded     : "
    f"{len(df_07_financial_assets):,}"
)

print(

    f"WACC eligible assets          : "
    f"{len(df_07_wacc_eligible):,}"
)

print(

    f"WACC scenarios generated      : "
    f"{len(df_07_wacc_scenarios):,}"
)

print(

    f"Base WACC scenarios           : "
    f"{len(df_07_wacc_base):,}"
)

print(

    f"Sector beta groups            : "
    f"{len(df_07_sector_beta):,}"
)

print(

    f"Validation failures           : "
    f"{validation_failures_07}"
)

print(

    f"Generated plots               : "
    f"{len(generated_07_plots)}"
)

print(

    f"Skipped plots                 : "
    f"{len(skipped_07_plots)}"
)

print(

    f"Reports saved                 : "
    f"{len(saved_07_reports)}"
)

print(

    f"Execution time                : "
    f"{execution_time_07:.2f} seconds"
)

print(

    f"Output files saved            : "
    f"{SAVE_OUTPUTS}"
)

print("Additional API requests       : NO")
print("Original source modified      : NO")
print("Raw historical files saved    : NO")
print("Production WACC ready         : NO")
print("Production valuation ready    : NO")
print("Point-in-time ready           : NO")
print("Machine learning ready        : NO")

print("=" * 90)

if validation_failures_07 == 0:

    print(

        "STATUS: PRELIMINARY WACC AND CAPM "

        "SCENARIO PROCESSING COMPLETED"
    )

else:

    print(

        "STATUS: WACC AND CAPM "

        "VALIDATION REVIEW REQUIRED"
    )

print(

    "COMPANY-SPECIFIC CAPITAL STRUCTURE "

    "VALIDATION REQUIRED"
)

print("=" * 90)