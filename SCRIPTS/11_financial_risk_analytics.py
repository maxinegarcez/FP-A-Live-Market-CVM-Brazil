# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 14:47:34 2026

@author: maxin
"""

"""
================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 11 - FINANCIAL RISK ANALYTICS
================================================================

Historical Value at Risk
Parametric Value at Risk
Monte Carlo Value at Risk
Conditional Value at Risk / Expected Shortfall
Sharpe Ratio
Sortino Ratio
Treynor Ratio
Information Ratio
Tracking Error
Downside Risk
Distribution Analysis
Systematic and Idiosyncratic Risk
Rolling Risk Metrics
Stress Testing
Kupiec Backtesting
Christoffersen Backtesting
Sector Risk Analytics
Portfolio Risk Preparation

Existing in-memory data only.
No additional API requests.
No dependency installation.
No synthetic historical observations.

Monte Carlo simulations are hypothetical risk scenarios,
not replacements for observed market data.

================================================================
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.special import xlogy
from IPython import get_ipython


# ==============================================================
# 01. CONFIGURATION
# ==============================================================

START_TIME_11 = time.perf_counter()

SAVE_OUTPUTS_11 = True

PROJECT_ROOT_11 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_11 = PROJECT_ROOT_11 / "OUTPUT" / "REPORTS"
PLOTS_DIR_11 = PROJECT_ROOT_11 / "OUTPUT" / "PLOTS"

TRADING_DAYS_11 = 252
MIN_OBSERVATIONS_11 = 252

CONFIDENCE_LEVELS_11 = [0.95, 0.99]

ROLLING_WINDOW_11 = 252
VOLATILITY_WINDOW_11 = 63

MONTE_CARLO_SIMULATIONS_11 = 100000
RANDOM_SEED_11 = 42

SIGNIFICANCE_LEVEL_11 = 0.05

SELECTED_ASSET_11 = "PETR4.SA"
BENCHMARK_11 = "^BVSP"

DPI_11 = 300

VALIDATIONS_11 = []
ERRORS_11 = []
WARNINGS_11 = []
PLOTS_11 = []
REPORTS_11 = []
SKIPPED_PLOTS_11 = []

SOURCE_DIMENSIONS_11 = {}

rng_11 = np.random.default_rng(RANDOM_SEED_11)

if SAVE_OUTPUTS_11:
    REPORTS_DIR_11.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR_11.mkdir(parents=True, exist_ok=True)


# ==============================================================
# 02. UTILITY FUNCTIONS
# ==============================================================

def section_11(title):

    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def get_memory_11(name):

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

                SOURCE_DIMENSIONS_11[name] = obj.shape

                return obj.copy(deep=True)

            return obj

    raise NameError(
        f"Required memory source unavailable: {name}"
    )


def require_columns_11(df, columns, name):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise KeyError(
            f"{name}: missing columns {missing}"
        )


def numeric_11(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


def safe_ratio_11(numerator, denominator):

    if (
        pd.notna(numerator)
        and pd.notna(denominator)
        and abs(denominator) > 1e-12
    ):

        return numerator / denominator

    return np.nan


def validate_11(name, conditions):

    series = pd.Series(
        conditions,
        dtype="boolean"
    ).fillna(False)

    tested = len(series)
    passed = int(series.sum())
    failed = tested - passed

    VALIDATIONS_11.append({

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


def finish_plot_11(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_11:

        fig.savefig(
            PLOTS_DIR_11 / f"{number:03d}_{name}.png",
            dpi=DPI_11,
            bbox_inches="tight"
        )

    PLOTS_11.append(number)

    plt.show()
    plt.close(fig)


def skip_plot_11(number, reason):

    SKIPPED_PLOTS_11.append({

        "PLOT": number,
        "REASON": reason
    })


def save_report_11(df, filename, index=False):

    if SAVE_OUTPUTS_11:

        df.to_csv(
            REPORTS_DIR_11 / filename,
            index=index,
            encoding="utf-8-sig"
        )

        REPORTS_11.append(filename)


# ==============================================================
# 03. EXECUTION HEADER
# ==============================================================

section_11(
    "SCRIPT 11 - FINANCIAL RISK ANALYTICS"
)

print("Execution timestamp:", pd.Timestamp.now())
print("Project root:", PROJECT_ROOT_11)
print("Save outputs:", SAVE_OUTPUTS_11)
print("Confidence levels:", CONFIDENCE_LEVELS_11)
print("Rolling estimation window:", ROLLING_WINDOW_11)
print("Monte Carlo simulations:", MONTE_CARLO_SIMULATIONS_11)
print("Additional API requests: DISABLED")
print("Original source modification: DISABLED")


# ==============================================================
# 04. MEMORY SOURCE VALIDATION
# ==============================================================

section_11(
    "IN-MEMORY SOURCE VALIDATION"
)

source_technical_11 = get_memory_11(
    "df_10_technical"
)

source_performance_11 = get_memory_11(
    "df_10_performance"
)

source_macro_11 = get_memory_11(
    "df_macro_long"
)

source_universe_11 = get_memory_11(
    "df_asset_universe"
)

require_columns_11(

    source_technical_11,

    [
        "DATE",
        "TICKER",
        "COMPANY",
        "SECTOR",
        "ADJ_CLOSE",
        "DAILY_RETURN",
        "BENCHMARK_RETURN",
        "DRAWDOWN_PCT"
    ],

    "df_10_technical"
)

require_columns_11(

    source_performance_11,

    [
        "TICKER",
        "CAGR_PCT",
        "MAX_DRAWDOWN_PCT",
        "ANNUALIZED_VOLATILITY_PCT"
    ],

    "df_10_performance"
)

require_columns_11(

    source_macro_11,

    [
        "REFERENCE_DATE",
        "INDICATOR",
        "VALUE",
        "QUALITY_STATUS"
    ],

    "df_macro_long"
)

for name, dimensions in SOURCE_DIMENSIONS_11.items():

    print(
        f"{name:<30}",
        dimensions,
        "OK"
    )


# ==============================================================
# 05. MARKET RETURN PREPARATION
# ==============================================================

section_11(
    "MARKET RETURN PREPARATION"
)

df_11_market = source_technical_11[
    [
        "DATE",
        "TICKER",
        "COMPANY",
        "SECTOR",
        "ADJ_CLOSE",
        "DAILY_RETURN",
        "BENCHMARK_RETURN",
        "DRAWDOWN_PCT"
    ]
].copy()

df_11_market["DATE"] = pd.to_datetime(
    df_11_market["DATE"],
    errors="coerce"
).dt.normalize()

for column in [
    "ADJ_CLOSE",
    "DAILY_RETURN",
    "BENCHMARK_RETURN",
    "DRAWDOWN_PCT"
]:

    df_11_market[column] = numeric_11(
        df_11_market[column]
    )

df_11_market = df_11_market.dropna(
    subset=["DATE", "TICKER"]
)

if df_11_market.duplicated(
    ["TICKER", "DATE"]
).any():

    raise ValueError(
        "Duplicated technical observations detected"
    )

df_11_market = df_11_market.sort_values(
    ["TICKER", "DATE"]
)

invalid_returns_11 = (
    df_11_market["DAILY_RETURN"].notna()
    &
    df_11_market["DAILY_RETURN"].le(-1)
)

df_11_rejected_returns = df_11_market.loc[
    invalid_returns_11
].copy()

df_11_market.loc[
    invalid_returns_11,
    "DAILY_RETURN"
] = np.nan

df_11_returns = df_11_market.pivot(

    index="DATE",
    columns="TICKER",
    values="DAILY_RETURN"

).sort_index()

eligible_assets_11 = [

    ticker

    for ticker in df_11_returns.columns

    if df_11_returns[ticker].count()
    >= MIN_OBSERVATIONS_11
]

if not eligible_assets_11:

    raise RuntimeError(
        "No eligible market return series"
    )

df_11_returns = df_11_returns[
    eligible_assets_11
].copy()

df_11_market = df_11_market.loc[

    df_11_market["TICKER"].isin(
        eligible_assets_11
    )

].copy()

benchmark_conflicts_11 = (

    df_11_market.groupby("DATE")
    ["BENCHMARK_RETURN"]
    .nunique(dropna=True)
    .gt(1)
)

if benchmark_conflicts_11.any():

    raise ValueError(
        "Conflicting benchmark returns"
    )

benchmark_returns_11 = (

    df_11_market.groupby("DATE")
    ["BENCHMARK_RETURN"]
    .first()
    .reindex(df_11_returns.index)
)

market_reference_date_11 = (

    df_11_market.loc[
        df_11_market["ADJ_CLOSE"].notna(),
        "DATE"
    ].max()
)

df_11_asset_master = (

    df_11_market[
        ["TICKER", "COMPANY", "SECTOR"]
    ]
    .drop_duplicates()
)

if df_11_asset_master["TICKER"].duplicated().any():

    raise ValueError(
        "Conflicting asset metadata"
    )

company_map_11 = (

    df_11_asset_master.set_index("TICKER")
    ["COMPANY"].to_dict()
)

sector_map_11 = (

    df_11_asset_master.set_index("TICKER")
    ["SECTOR"].to_dict()
)

print("Eligible assets:", len(eligible_assets_11))
print("Return panel:", df_11_returns.shape)
print("Market reference date:", market_reference_date_11)
print("Rejected returns:", len(df_11_rejected_returns))


# ==============================================================
# 06. HISTORICAL RISK-FREE RATE
# ==============================================================

section_11(
    "HISTORICAL RISK-FREE RATE"
)

df_11_risk_free = source_macro_11.loc[

    source_macro_11["INDICATOR"].eq(
        "SELIC_ANNUALIZED"
    )

    &

    source_macro_11["QUALITY_STATUS"].eq(
        "PASSED_BASIC_CHECKS"
    )

].copy()

df_11_risk_free["REFERENCE_DATE"] = pd.to_datetime(

    df_11_risk_free["REFERENCE_DATE"],
    errors="coerce"

).dt.normalize()

df_11_risk_free["VALUE"] = numeric_11(
    df_11_risk_free["VALUE"]
)

df_11_risk_free = df_11_risk_free.dropna(

    subset=["REFERENCE_DATE", "VALUE"]
)

df_11_risk_free = df_11_risk_free.loc[

    df_11_risk_free["REFERENCE_DATE"].le(
        market_reference_date_11
    )

    &

    df_11_risk_free["VALUE"].gt(-100)

].copy()

risk_free_conflicts_11 = (

    df_11_risk_free.groupby("REFERENCE_DATE")
    ["VALUE"]
    .nunique()
    .gt(1)
)

if risk_free_conflicts_11.any():

    raise ValueError(
        "Conflicting risk-free observations"
    )

df_11_risk_free = (

    df_11_risk_free.sort_values("REFERENCE_DATE")
    .drop_duplicates("REFERENCE_DATE")
)

df_11_risk_free["RISK_FREE_DAILY"] = (

    (
        1 + df_11_risk_free["VALUE"] / 100
    ) ** (1 / TRADING_DAYS_11)

    - 1
)

risk_free_daily_11 = (

    df_11_risk_free.set_index("REFERENCE_DATE")
    ["RISK_FREE_DAILY"]
    .reindex(df_11_returns.index)
)

# No forward filling of missing historical observations.
# Historical Selic is a descriptive risk-free proxy.
# Publication vintages remain unverified.

if not df_11_risk_free.empty:

    latest_risk_free_11 = (
        df_11_risk_free.iloc[-1]["VALUE"]
    )

else:

    latest_risk_free_11 = np.nan

    WARNINGS_11.append({

        "COMPONENT": "RISK_FREE",
        "WARNING": "Historical Selic unavailable"
    })

print("Historical risk-free observations:",
      risk_free_daily_11.count())

print("Latest annualized Selic proxy:",
      latest_risk_free_11)

print("Risk-free source: Historical Selic")
print("Point-in-time publication audit: PENDING")


# ==============================================================
# 07. HISTORICAL VAR AND EXPECTED SHORTFALL
# ==============================================================

def historical_var_es_11(returns, confidence):

    values = np.asarray(
        returns,
        dtype=float
    )

    values = values[np.isfinite(values)]

    if len(values) < MIN_OBSERVATIONS_11:

        return np.nan, np.nan

    losses = -values

    var = np.quantile(
        losses,
        confidence,
        method="linear"
    )

    # Fractional empirical tail averaging.
    # This avoids arbitrary treatment of quantile ties.

    sorted_losses = np.sort(losses)[::-1]

    tail_mass = (
        (1 - confidence) * len(sorted_losses)
    )

    whole = int(np.floor(tail_mass))
    fraction = tail_mass - whole

    tail_sum = sorted_losses[:whole].sum()

    if fraction > 0 and whole < len(sorted_losses):

        tail_sum += (
            fraction * sorted_losses[whole]
        )

    es = tail_sum / tail_mass

    return float(var), float(es)


# ==============================================================
# 08. PARAMETRIC VAR AND EXPECTED SHORTFALL
# ==============================================================

def parametric_var_es_11(returns, confidence):

    values = np.asarray(
        returns,
        dtype=float
    )

    values = values[np.isfinite(values)]

    if len(values) < MIN_OBSERVATIONS_11:

        return np.nan, np.nan

    mu = values.mean()
    sigma = values.std(ddof=1)

    z = stats.norm.ppf(confidence)

    var = -mu + sigma * z

    es = (

        -mu

        + sigma
        * stats.norm.pdf(z)
        / (1 - confidence)
    )

    return float(var), float(es)


# ==============================================================
# 09. MONTE CARLO VAR AND EXPECTED SHORTFALL
# ==============================================================

def monte_carlo_var_es_11(returns, confidence):

    values = np.asarray(
        returns,
        dtype=float
    )

    values = values[np.isfinite(values)]

    if len(values) < MIN_OBSERVATIONS_11:

        return np.nan, np.nan, "INSUFFICIENT_DATA"

    # Fit a Student-t distribution to capture heavy tails.
    # A finite variance is required for the selected model.

    try:

        df_t, location_t, scale_t = stats.t.fit(
            values
        )

        if (
            df_t > 2
            and scale_t > 0
            and np.isfinite(df_t)
            and np.isfinite(location_t)
            and np.isfinite(scale_t)
        ):

            simulations = (

                location_t

                + scale_t
                * rng_11.standard_t(
                    df_t,
                    MONTE_CARLO_SIMULATIONS_11
                )
            )

            model = "STUDENT_T"

        else:

            raise ValueError(
                "Invalid Student-t variance"
            )

    except Exception:

        simulations = rng_11.normal(

            values.mean(),

            values.std(ddof=1),

            MONTE_CARLO_SIMULATIONS_11
        )

        model = "NORMAL_FALLBACK"

    # Simple equity returns cannot fall below -100%.
    # Truncation is explicitly identified as a model assumption.

    simulations = np.maximum(
        simulations,
        -1.0
    )

    var, es = historical_var_es_11(

        simulations,
        confidence
    )

    return var, es, model


# ==============================================================
# 10. ASSET RISK ENGINE
# ==============================================================

section_11(
    "ASSET VALUE AT RISK ENGINE"
)

risk_records_11 = []

for ticker in eligible_assets_11:

    returns = df_11_returns[ticker].dropna()

    for confidence in CONFIDENCE_LEVELS_11:

        historical_var, historical_es = (

            historical_var_es_11(
                returns,
                confidence
            )
        )

        parametric_var, parametric_es = (

            parametric_var_es_11(
                returns,
                confidence
            )
        )

        monte_var, monte_es, monte_model = (

            monte_carlo_var_es_11(
                returns,
                confidence
            )
        )

        risk_records_11.append({

            "TICKER": ticker,
            "COMPANY": company_map_11.get(ticker),
            "SECTOR": sector_map_11.get(ticker),

            "CONFIDENCE_LEVEL": confidence,

            "HORIZON_SESSIONS": 1,

            "OBSERVATIONS": len(returns),

            "START_DATE": returns.index.min(),
            "END_DATE": returns.index.max(),

            "HISTORICAL_VAR_PCT":
                historical_var * 100,

            "HISTORICAL_ES_PCT":
                historical_es * 100,

            "PARAMETRIC_VAR_PCT":
                parametric_var * 100,

            "PARAMETRIC_ES_PCT":
                parametric_es * 100,

            "MONTE_CARLO_VAR_PCT":
                monte_var * 100,

            "MONTE_CARLO_ES_PCT":
                monte_es * 100,

            "MONTE_CARLO_MODEL":
                monte_model,

            "MONTE_CARLO_SIMULATIONS":
                MONTE_CARLO_SIMULATIONS_11,

            "EMPIRICAL_EXPECTED_TAIL_COUNT":
                len(returns) * (1 - confidence),

            "TAIL_SAMPLE_STATUS": (

                "LIMITED_TAIL_SAMPLE"

                if len(returns)
                * (1 - confidence) < 30

                else "ADEQUATE_BASIC_TAIL_SAMPLE"
            ),

            "RISK_STATUS":
                "HISTORICAL_MODEL_ESTIMATE",

            "PRODUCTION_READY": False
        })

    print(ticker, "VaR and ES completed")

df_11_asset_risk = pd.DataFrame(
    risk_records_11
)

print(

    df_11_asset_risk.loc[

        df_11_asset_risk["CONFIDENCE_LEVEL"].eq(0.99),

        [
            "TICKER",
            "HISTORICAL_VAR_PCT",
            "HISTORICAL_ES_PCT",
            "PARAMETRIC_VAR_PCT",
            "MONTE_CARLO_VAR_PCT"
        ]

    ].round(3).to_string(index=False)
)


# ==============================================================
# 11. DISTRIBUTION AND NORMALITY ANALYSIS
# ==============================================================

section_11(
    "RETURN DISTRIBUTION ANALYSIS"
)

distribution_records_11 = []

for ticker in eligible_assets_11:

    returns = df_11_returns[ticker].dropna()

    values = returns.to_numpy(dtype=float)

    jb = stats.jarque_bera(values)

    normality = stats.normaltest(values)

    skewness = stats.skew(
        values,
        bias=False
    )

    excess_kurtosis = stats.kurtosis(
        values,
        fisher=True,
        bias=False
    )

    distribution_records_11.append({

        "TICKER": ticker,
        "COMPANY": company_map_11.get(ticker),
        "SECTOR": sector_map_11.get(ticker),

        "OBSERVATIONS": len(values),

        "MEAN_DAILY_RETURN_PCT":
            values.mean() * 100,

        "MEDIAN_DAILY_RETURN_PCT":
            np.median(values) * 100,

        "DAILY_VOLATILITY_PCT":
            values.std(ddof=1) * 100,

        "ANNUALIZED_VOLATILITY_PCT":
            values.std(ddof=1)
            * np.sqrt(TRADING_DAYS_11)
            * 100,

        "SKEWNESS": skewness,

        "EXCESS_KURTOSIS": excess_kurtosis,

        "MIN_RETURN_PCT":
            values.min() * 100,

        "MAX_RETURN_PCT":
            values.max() * 100,

        "JARQUE_BERA_STATISTIC":
            jb.statistic,

        "JARQUE_BERA_PVALUE":
            jb.pvalue,

        "NORMALITY_TEST_STATISTIC":
            normality.statistic,

        "NORMALITY_TEST_PVALUE":
            normality.pvalue,

        "NORMALITY_STATUS": (

            "NORMALITY_REJECTED"

            if jb.pvalue < SIGNIFICANCE_LEVEL_11

            else "NORMALITY_NOT_REJECTED"
        )
    })

df_11_distribution = pd.DataFrame(
    distribution_records_11
)

print(

    df_11_distribution[
        [
            "TICKER",
            "SKEWNESS",
            "EXCESS_KURTOSIS",
            "NORMALITY_STATUS"
        ]
    ].round(4).to_string(index=False)
)


# ==============================================================
# 12. RISK-ADJUSTED PERFORMANCE
# ==============================================================

section_11(
    "RISK-ADJUSTED PERFORMANCE"
)

performance_records_11 = []

for ticker in eligible_assets_11:

    aligned = pd.concat(

        [
            df_11_returns[ticker].rename("ASSET"),
            benchmark_returns_11.rename("BENCHMARK"),
            risk_free_daily_11.rename("RISK_FREE")
        ],

        axis=1
    )

    asset_returns = aligned["ASSET"].dropna()

    excess_sample = aligned.dropna(

        subset=["ASSET", "RISK_FREE"]
    )

    market_sample = aligned.dropna(

        subset=["ASSET", "BENCHMARK"]
    )

    regression_sample = aligned.dropna(

        subset=[
            "ASSET",
            "BENCHMARK",
            "RISK_FREE"
        ]
    )

    sharpe = np.nan
    sortino = np.nan
    downside_deviation = np.nan

    information_ratio = np.nan
    tracking_error = np.nan

    beta = np.nan
    alpha_annualized = np.nan
    treynor = np.nan
    r_squared = np.nan

    systematic_variance = np.nan
    idiosyncratic_variance = np.nan
    total_regression_variance = np.nan

    # Sharpe and Sortino:
    # Historical daily excess returns versus Selic.

    if len(excess_sample) >= MIN_OBSERVATIONS_11:

        excess = (

            excess_sample["ASSET"]
            - excess_sample["RISK_FREE"]
        )

        excess_std = excess.std(ddof=1)

        sharpe = safe_ratio_11(

            excess.mean()
            * np.sqrt(TRADING_DAYS_11),

            excess_std
        )

        downside_deviation = np.sqrt(

            np.mean(
                np.minimum(
                    excess.to_numpy(),
                    0
                ) ** 2
            )
        )

        sortino = safe_ratio_11(

            excess.mean()
            * np.sqrt(TRADING_DAYS_11),

            downside_deviation
        )

    # Information ratio and tracking error.

    if len(market_sample) >= MIN_OBSERVATIONS_11:

        active_returns = (

            market_sample["ASSET"]
            - market_sample["BENCHMARK"]
        )

        tracking_error = (

            active_returns.std(ddof=1)
            * np.sqrt(TRADING_DAYS_11)
        )

        information_ratio = safe_ratio_11(

            active_returns.mean()
            * TRADING_DAYS_11,

            tracking_error
        )

    # Single-factor market model on excess returns.

    if len(regression_sample) >= MIN_OBSERVATIONS_11:

        y = (

            regression_sample["ASSET"]
            - regression_sample["RISK_FREE"]

        ).to_numpy(dtype=float)

        x = (

            regression_sample["BENCHMARK"]
            - regression_sample["RISK_FREE"]

        ).to_numpy(dtype=float)

        if np.var(x, ddof=1) > 1e-12:

            regression = stats.linregress(
                x,
                y
            )

            beta = regression.slope

            alpha_annualized = (

                regression.intercept
                * TRADING_DAYS_11
            )

            fitted = (

                regression.intercept
                + beta * x
            )

            residuals = y - fitted

            r_squared = regression.rvalue ** 2

            systematic_variance = (

                beta ** 2
                * np.var(x, ddof=1)
                * TRADING_DAYS_11
            )

            idiosyncratic_variance = (

                np.var(residuals, ddof=1)
                * TRADING_DAYS_11
            )

            total_regression_variance = (

                np.var(y, ddof=1)
                * TRADING_DAYS_11
            )

            # Treynor is suppressed for nonpositive beta.

            if beta > 1e-12:

                treynor = (

                    y.mean()
                    * TRADING_DAYS_11
                    / beta
                )

    historical_performance = (

        source_performance_11.loc[

            source_performance_11["TICKER"].eq(
                ticker
            )
        ]
    )

    if not historical_performance.empty:

        cagr = historical_performance.iloc[0][
            "CAGR_PCT"
        ]

        max_drawdown = historical_performance.iloc[0][
            "MAX_DRAWDOWN_PCT"
        ]

    else:

        cagr = np.nan
        max_drawdown = np.nan

    performance_records_11.append({

        "TICKER": ticker,
        "COMPANY": company_map_11.get(ticker),
        "SECTOR": sector_map_11.get(ticker),

        "OBSERVATIONS": len(asset_returns),

        "RISK_FREE_MATCHED_OBSERVATIONS":
            len(excess_sample),

        "BENCHMARK_MATCHED_OBSERVATIONS":
            len(market_sample),

        "REGRESSION_OBSERVATIONS":
            len(regression_sample),

        "CAGR_PCT": cagr,

        "MAX_DRAWDOWN_PCT": max_drawdown,

        "ANNUALIZED_ARITHMETIC_RETURN_PCT":

            asset_returns.mean()
            * TRADING_DAYS_11
            * 100,

        "ANNUALIZED_VOLATILITY_PCT":

            asset_returns.std(ddof=1)
            * np.sqrt(TRADING_DAYS_11)
            * 100,

        "SHARPE_RATIO": sharpe,

        "SORTINO_RATIO": sortino,

        "TREYNOR_RATIO": treynor,

        "INFORMATION_RATIO":
            information_ratio,

        "TRACKING_ERROR_PCT":
            tracking_error * 100,

        "DOWNSIDE_DEVIATION_ANN_PCT":

            downside_deviation
            * np.sqrt(TRADING_DAYS_11)
            * 100,

        "MARKET_BETA": beta,

        "JENSEN_ALPHA_ANN_PCT":
            alpha_annualized * 100,

        "MARKET_MODEL_R_SQUARED":
            r_squared,

        "SYSTEMATIC_VARIANCE_ANN":
            systematic_variance,

        "IDIOSYNCRATIC_VARIANCE_ANN":
            idiosyncratic_variance,

        "TOTAL_EXCESS_VARIANCE_ANN":
            total_regression_variance,

        "SYSTEMATIC_RISK_SHARE_PCT":

            safe_ratio_11(

                systematic_variance,
                total_regression_variance

            ) * 100,

        "IDIOSYNCRATIC_RISK_SHARE_PCT":

            safe_ratio_11(

                idiosyncratic_variance,
                total_regression_variance

            ) * 100,

        "CALMAR_RATIO_PROXY":

            safe_ratio_11(
                cagr,
                abs(max_drawdown)
            ),

        "POINT_IN_TIME_READY": False
    })

df_11_risk_adjusted = pd.DataFrame(
    performance_records_11
)

print(

    df_11_risk_adjusted[
        [
            "TICKER",
            "SHARPE_RATIO",
            "SORTINO_RATIO",
            "INFORMATION_RATIO",
            "MARKET_BETA",
            "JENSEN_ALPHA_ANN_PCT"
        ]
    ].round(3).to_string(index=False)
)


# ==============================================================
# 13. ROLLING RISK ENGINE
# ==============================================================

section_11(
    "ROLLING VALUE AT RISK AND EXPECTED SHORTFALL"
)

rolling_records_11 = []

for ticker in eligible_assets_11:

    returns = df_11_returns[ticker]

    # Shift the estimation sample by one session.
    # Risk forecasts for date t use observations through t-1.

    prior_returns = returns.shift(1)

    frame = pd.DataFrame({

        "DATE": returns.index,

        "TICKER": ticker,

        "COMPANY": company_map_11.get(ticker),

        "SECTOR": sector_map_11.get(ticker),

        "REALIZED_RETURN": returns.to_numpy(),

        "ESTIMATION_END_DATE":

            pd.Series(
                returns.index
            ).shift(1).to_numpy()
    })

    rolling_mean = prior_returns.rolling(

        ROLLING_WINDOW_11,

        min_periods=ROLLING_WINDOW_11

    ).mean()

    rolling_std = prior_returns.rolling(

        ROLLING_WINDOW_11,

        min_periods=ROLLING_WINDOW_11

    ).std(ddof=1)

    frame["VOLATILITY_63_ANN_PCT"] = (

        prior_returns.rolling(

            VOLATILITY_WINDOW_11,

            min_periods=VOLATILITY_WINDOW_11

        ).std(ddof=1)

        * np.sqrt(TRADING_DAYS_11)

        * 100

    ).to_numpy()

    for confidence in CONFIDENCE_LEVELS_11:

        label = int(confidence * 100)

        historical_var = (

            -prior_returns

        ).rolling(

            ROLLING_WINDOW_11,

            min_periods=ROLLING_WINDOW_11

        ).quantile(confidence)

        historical_es = prior_returns.rolling(

            ROLLING_WINDOW_11,

            min_periods=ROLLING_WINDOW_11

        ).apply(

            lambda values:

                historical_var_es_11(
                    values,
                    confidence
                )[1],

            raw=True
        )

        z = stats.norm.ppf(confidence)

        parametric_var = (

            -rolling_mean
            + rolling_std * z
        )

        parametric_es = (

            -rolling_mean

            + rolling_std
            * stats.norm.pdf(z)
            / (1 - confidence)
        )

        frame[f"HIST_VAR_{label}"] = (

            historical_var.to_numpy()
        )

        frame[f"HIST_ES_{label}"] = (

            historical_es.to_numpy()
        )

        frame[f"PARAM_VAR_{label}"] = (

            parametric_var.to_numpy()
        )

        frame[f"PARAM_ES_{label}"] = (

            parametric_es.to_numpy()
        )

    frame["FORECAST_TIMING_VALID"] = (

        frame["ESTIMATION_END_DATE"].lt(
            frame["DATE"]
        )
    )

    frame["POINT_IN_TIME_READY"] = False

    rolling_records_11.append(frame)

    print(ticker, "Rolling risk completed")

df_11_rolling_risk = pd.concat(

    rolling_records_11,

    ignore_index=True
)

print(
    "Rolling risk panel:",
    df_11_rolling_risk.shape
)


# ==============================================================
# 14. KUPIEC UNCONDITIONAL COVERAGE TEST
# ==============================================================

def bernoulli_loglikelihood_11(
    successes,
    failures,
    probability
):

    return float(

        xlogy(successes, probability)

        +

        xlogy(failures, 1 - probability)
    )


def kupiec_test_11(exceptions, confidence):

    exceptions = np.asarray(
        exceptions,
        dtype=int
    )

    n = len(exceptions)

    if n == 0:

        return np.nan, np.nan

    x = int(exceptions.sum())

    expected_probability = 1 - confidence

    observed_probability = x / n

    ll_null = bernoulli_loglikelihood_11(

        x,
        n - x,
        expected_probability
    )

    ll_alternative = bernoulli_loglikelihood_11(

        x,
        n - x,
        observed_probability
    )

    statistic = max(

        0.0,

        -2 * (
            ll_null - ll_alternative
        )
    )

    pvalue = stats.chi2.sf(
        statistic,
        df=1
    )

    return statistic, pvalue


# ==============================================================
# 15. CHRISTOFFERSEN INDEPENDENCE TEST
# ==============================================================

def christoffersen_test_11(exception_series):

    # Missing observations break the transition chain.
    # Nonadjacent forecasts are not treated as consecutive.

    current = exception_series

    previous = exception_series.shift(1)

    valid = (

        current.notna()

        & previous.notna()
    )

    current = current.loc[valid].astype(int)
    previous = previous.loc[valid].astype(int)

    n00 = int(
        ((previous == 0) & (current == 0)).sum()
    )

    n01 = int(
        ((previous == 0) & (current == 1)).sum()
    )

    n10 = int(
        ((previous == 1) & (current == 0)).sum()
    )

    n11 = int(
        ((previous == 1) & (current == 1)).sum()
    )

    total = n00 + n01 + n10 + n11

    if (
        total == 0
        or n00 + n01 == 0
        or n10 + n11 == 0
    ):

        return (
            np.nan,
            np.nan,
            n00,
            n01,
            n10,
            n11
        )

    p01 = n01 / (n00 + n01)

    p11 = n11 / (n10 + n11)

    p = (n01 + n11) / total

    ll_null = bernoulli_loglikelihood_11(

        n01 + n11,

        n00 + n10,

        p
    )

    ll_alternative = (

        bernoulli_loglikelihood_11(

            n01,
            n00,
            p01
        )

        +

        bernoulli_loglikelihood_11(

            n11,
            n10,
            p11
        )
    )

    statistic = max(

        0.0,

        -2 * (
            ll_null - ll_alternative
        )
    )

    pvalue = stats.chi2.sf(

        statistic,

        df=1
    )

    return (

        statistic,

        pvalue,

        n00,

        n01,

        n10,

        n11
    )


# ==============================================================
# 16. VAR BACKTESTING
# ==============================================================

section_11(
    "VALUE AT RISK BACKTESTING"
)

backtest_records_11 = []
exception_frames_11 = []

for ticker, group in df_11_rolling_risk.groupby(
    "TICKER"
):

    group = group.sort_values("DATE").copy()

    for confidence in CONFIDENCE_LEVELS_11:

        label = int(confidence * 100)

        for method in ["HIST", "PARAM"]:

            var_column = f"{method}_VAR_{label}"

            valid = (

                group[var_column].notna()

                & group["REALIZED_RETURN"].notna()

                & group["FORECAST_TIMING_VALID"]
            )

            exceptions = pd.Series(

                np.nan,

                index=group.index,

                dtype=float
            )

            exceptions.loc[valid] = (

                -group.loc[
                    valid,
                    "REALIZED_RETURN"
                ]

                >

                group.loc[
                    valid,
                    var_column
                ]

            ).astype(int)

            observed = exceptions.dropna()

            n = len(observed)

            if n == 0:

                continue

            actual_exceptions = int(
                observed.sum()
            )

            expected_exceptions = (

                n * (1 - confidence)
            )

            kupiec_lr, kupiec_p = kupiec_test_11(

                observed,

                confidence
            )

            (

                independence_lr,

                independence_p,

                n00,

                n01,

                n10,

                n11

            ) = christoffersen_test_11(

                exceptions
            )

            if (
                np.isfinite(kupiec_lr)

                and np.isfinite(independence_lr)
            ):

                conditional_lr = (

                    kupiec_lr

                    + independence_lr
                )

                conditional_p = stats.chi2.sf(

                    conditional_lr,

                    df=2
                )

            else:

                conditional_lr = np.nan
                conditional_p = np.nan

            # Exact binomial coverage test supplements
            # the asymptotic Kupiec test.

            exact_binomial_p = stats.binomtest(

                actual_exceptions,

                n,

                p=1 - confidence

            ).pvalue

            if (
                pd.notna(kupiec_p)
                and kupiec_p < SIGNIFICANCE_LEVEL_11
            ):

                coverage_status = "COVERAGE_REJECTED"

            else:

                coverage_status = (
                    "COVERAGE_NOT_REJECTED"
                )

            if pd.isna(conditional_p):

                conditional_status = "NOT_TESTED"

            elif conditional_p < SIGNIFICANCE_LEVEL_11:

                conditional_status = "REJECTED"

            else:

                conditional_status = "NOT_REJECTED"

            backtest_records_11.append({

                "TICKER": ticker,

                "COMPANY": company_map_11.get(ticker),

                "SECTOR": sector_map_11.get(ticker),

                "METHOD": method,

                "CONFIDENCE_LEVEL": confidence,

                "BACKTEST_OBSERVATIONS": n,

                "EXPECTED_EXCEPTIONS":
                    expected_exceptions,

                "ACTUAL_EXCEPTIONS":
                    actual_exceptions,

                "EXPECTED_EXCEPTION_RATE_PCT":
                    (1 - confidence) * 100,

                "ACTUAL_EXCEPTION_RATE_PCT":
                    actual_exceptions / n * 100,

                "EXCEPTION_RATIO":

                    safe_ratio_11(

                        actual_exceptions,

                        expected_exceptions
                    ),

                "KUPIEC_LR": kupiec_lr,

                "KUPIEC_PVALUE": kupiec_p,

                "EXACT_BINOMIAL_PVALUE":
                    exact_binomial_p,

                "CHRISTOFFERSEN_INDEPENDENCE_LR":
                    independence_lr,

                "CHRISTOFFERSEN_INDEPENDENCE_PVALUE":
                    independence_p,

                "CONDITIONAL_COVERAGE_LR":
                    conditional_lr,

                "CONDITIONAL_COVERAGE_PVALUE":
                    conditional_p,

                "N00": n00,
                "N01": n01,
                "N10": n10,
                "N11": n11,

                "COVERAGE_STATUS":
                    coverage_status,

                "CONDITIONAL_COVERAGE_STATUS":
                    conditional_status,

                "TEST_POWER_STATUS": (

                    "LIMITED_EXPECTED_EXCEPTIONS"

                    if expected_exceptions < 10

                    else "BASIC_SAMPLE_THRESHOLD_MET"
                ),

                "BACKTEST_TYPE":
                    "ROLLING_ONE_STEP_AHEAD",

                "PRODUCTION_READY": False
            })

            exception_frame = group.loc[

                valid,

                [
                    "DATE",
                    "TICKER",
                    "REALIZED_RETURN",
                    "ESTIMATION_END_DATE"
                ]

            ].copy()

            exception_frame["METHOD"] = method

            exception_frame["CONFIDENCE_LEVEL"] = (
                confidence
            )

            exception_frame["FORECAST_VAR"] = (

                group.loc[
                    valid,
                    var_column
                ].to_numpy()
            )

            exception_frame["EXCEPTION"] = (

                exceptions.loc[
                    valid
                ].astype(int).to_numpy()
            )

            exception_frames_11.append(
                exception_frame
            )

df_11_backtest = pd.DataFrame(
    backtest_records_11
)

if exception_frames_11:

    df_11_backtest_exceptions = pd.concat(

        exception_frames_11,

        ignore_index=True
    )

else:

    df_11_backtest_exceptions = pd.DataFrame(

        columns=[
            "DATE",
            "TICKER",
            "REALIZED_RETURN",
            "ESTIMATION_END_DATE",
            "METHOD",
            "CONFIDENCE_LEVEL",
            "FORECAST_VAR",
            "EXCEPTION"
        ]
    )

print("Backtest models:", len(df_11_backtest))

if not df_11_backtest.empty:

    print(

        df_11_backtest.groupby(

            [
                "METHOD",
                "CONFIDENCE_LEVEL",
                "COVERAGE_STATUS"
            ]

        ).size().to_string()
    )


# ==============================================================
# 17. CORRELATION AND COVARIANCE
# ==============================================================

section_11(
    "CORRELATION AND COVARIANCE ANALYSIS"
)

# A common complete-case sample is used for the
# portfolio covariance matrix to preserve consistency.

df_11_common_returns = df_11_returns.dropna(
    how="any"
)

if len(df_11_common_returns) < MIN_OBSERVATIONS_11:

    raise RuntimeError(

        "Insufficient common observations "
        "for portfolio covariance estimation"
    )

df_11_correlation = df_11_common_returns.corr()

df_11_covariance_daily = (
    df_11_common_returns.cov()
)

df_11_covariance_annual = (

    df_11_covariance_daily
    * TRADING_DAYS_11
)

df_11_expected_returns_annual = (

    df_11_common_returns.mean()
    * TRADING_DAYS_11

).rename(

    "HISTORICAL_ARITHMETIC_RETURN_ANN"

).to_frame()

covariance_eigenvalues_11 = np.linalg.eigvalsh(

    df_11_covariance_annual.to_numpy(
        dtype=float
    )
)

df_11_covariance_diagnostics = pd.DataFrame({

    "METRIC": [

        "COMMON_OBSERVATIONS",

        "ASSETS",

        "MINIMUM_EIGENVALUE",

        "MAXIMUM_EIGENVALUE",

        "CONDITION_NUMBER"
    ],

    "VALUE": [

        len(df_11_common_returns),

        len(eligible_assets_11),

        covariance_eigenvalues_11.min(),

        covariance_eigenvalues_11.max(),

        np.linalg.cond(
            df_11_covariance_annual.to_numpy()
        )
    ]
})

print("Common return observations:",
      len(df_11_common_returns))

print("Covariance matrix:",
      df_11_covariance_annual.shape)

print("Minimum covariance eigenvalue:",
      covariance_eigenvalues_11.min())


# ==============================================================
# 18. HISTORICAL STRESS TESTING
# ==============================================================

section_11(
    "HISTORICAL STRESS TESTING"
)

# Historical scenarios are selected directly from
# the observed benchmark return distribution.

benchmark_valid_11 = (
    benchmark_returns_11.dropna()
)

worst_market_days_11 = (

    benchmark_valid_11.nsmallest(10)
)

historical_stress_records_11 = []

for stress_date, benchmark_return in (
    worst_market_days_11.items()
):

    for ticker in eligible_assets_11:

        asset_return = df_11_returns.loc[

            stress_date,

            ticker
        ]

        historical_stress_records_11.append({

            "DATE": stress_date,

            "TICKER": ticker,

            "COMPANY": company_map_11.get(ticker),

            "SECTOR": sector_map_11.get(ticker),

            "BENCHMARK_RETURN_PCT":
                benchmark_return * 100,

            "ASSET_RETURN_PCT":
                asset_return * 100,

            "ACTIVE_RETURN_PCT":

                (
                    asset_return
                    - benchmark_return
                ) * 100,

            "OBSERVATION_AVAILABLE":
                pd.notna(asset_return),

            "SCENARIO_TYPE":
                "OBSERVED_HISTORICAL_MARKET_STRESS"
        })

df_11_historical_stress = pd.DataFrame(

    historical_stress_records_11
)

df_11_historical_stress_summary = (

    df_11_historical_stress.groupby(

        [
            "TICKER",
            "COMPANY",
            "SECTOR"
        ],

        as_index=False,

        dropna=False

    ).agg(

        OBSERVED_STRESS_DAYS=(

            "ASSET_RETURN_PCT",

            "count"
        ),

        MEAN_STRESS_RETURN_PCT=(

            "ASSET_RETURN_PCT",

            "mean"
        ),

        WORST_STRESS_RETURN_PCT=(

            "ASSET_RETURN_PCT",

            "min"
        ),

        MEAN_ACTIVE_STRESS_RETURN_PCT=(

            "ACTIVE_RETURN_PCT",

            "mean"
        )
    )
)

print("Observed historical stress dates:",
      len(worst_market_days_11))


# ==============================================================
# 19. HYPOTHETICAL MARKET STRESS TESTING
# ==============================================================

section_11(
    "HYPOTHETICAL MARKET STRESS TESTING"
)

MARKET_STRESS_SCENARIOS_11 = {

    "MODERATE_MARKET_SHOCK": -0.05,

    "SEVERE_MARKET_SHOCK": -0.10,

    "EXTREME_MARKET_SHOCK": -0.20,

    "POSITIVE_MARKET_SHOCK": 0.10
}

hypothetical_stress_records_11 = []

for _, row in df_11_risk_adjusted.iterrows():

    beta = row["MARKET_BETA"]

    for scenario, market_shock in (
        MARKET_STRESS_SCENARIOS_11.items()
    ):

        modeled_return = (

            beta * market_shock

            if pd.notna(beta)

            else np.nan
        )

        hypothetical_stress_records_11.append({

            "TICKER": row["TICKER"],

            "COMPANY": row["COMPANY"],

            "SECTOR": row["SECTOR"],

            "SCENARIO": scenario,

            "MARKET_SHOCK_PCT":
                market_shock * 100,

            "HISTORICAL_MARKET_BETA":
                beta,

            "MODELED_ASSET_RETURN_PCT":
                modeled_return * 100,

            "LINEAR_MODEL_RANGE_REVIEW":

                bool(modeled_return < -1)

                if pd.notna(modeled_return)

                else False,

            "SCENARIO_TYPE":
                "HYPOTHETICAL_LINEAR_BETA_SHOCK",

            "FORECAST_STATUS":
                "NOT_A_PREDICTION",

            "PRODUCTION_READY": False
        })

df_11_hypothetical_stress = pd.DataFrame(

    hypothetical_stress_records_11
)


# ==============================================================
# 20. SECTOR RISK ANALYTICS
# ==============================================================

section_11(
    "SECTOR RISK ANALYTICS"
)

sector_records_11 = []
sector_return_series_11 = {}

for sector, group in df_11_asset_master.groupby(

    "SECTOR",

    dropna=False
):

    tickers = group["TICKER"].tolist()

    # Fixed equal-weight pilot sector basket.
    # All constituent returns must be observed.
    # No implicit daily reweighting around missing assets.

    sector_returns = (

        df_11_returns[tickers]

        .mean(

            axis=1,

            skipna=False
        )
    )

    sector_return_series_11[str(sector)] = (
        sector_returns
    )

    valid_returns = sector_returns.dropna()

    if len(valid_returns) < MIN_OBSERVATIONS_11:

        continue

    var95, es95 = historical_var_es_11(

        valid_returns,

        0.95
    )

    var99, es99 = historical_var_es_11(

        valid_returns,

        0.99
    )

    sector_records_11.append({

        "SECTOR": sector,

        "PILOT_ASSETS": len(tickers),

        "OBSERVATIONS": len(valid_returns),

        "HISTORICAL_VAR_95_PCT":
            var95 * 100,

        "HISTORICAL_ES_95_PCT":
            es95 * 100,

        "HISTORICAL_VAR_99_PCT":
            var99 * 100,

        "HISTORICAL_ES_99_PCT":
            es99 * 100,

        "ANNUALIZED_VOLATILITY_PCT":

            valid_returns.std(ddof=1)

            * np.sqrt(TRADING_DAYS_11)

            * 100,

        "ANNUALIZED_ARITHMETIC_RETURN_PCT":

            valid_returns.mean()

            * TRADING_DAYS_11

            * 100,

        "WEIGHTING_METHOD":
            "FIXED_EQUAL_WEIGHT_DAILY_REBALANCING",

        "REPRESENTATION_STATUS": (

            "SINGLE_ASSET_PROXY"

            if len(tickers) == 1

            else "PILOT_SECTOR_BASKET"
        )
    })

df_11_sector_returns = pd.DataFrame(

    sector_return_series_11
)

df_11_sector_risk = pd.DataFrame(

    sector_records_11
)

print(

    df_11_sector_risk.round(3)

    .to_string(index=False)
)


# ==============================================================
# 21. EQUAL-WEIGHT PORTFOLIO RISK BASELINE
# ==============================================================

section_11(
    "EQUAL-WEIGHT PORTFOLIO RISK BASELINE"
)

n_assets_11 = len(eligible_assets_11)

weights_11 = np.repeat(

    1 / n_assets_11,

    n_assets_11
)

portfolio_returns_11 = pd.Series(

    df_11_common_returns.to_numpy()
    @ weights_11,

    index=df_11_common_returns.index,

    name="EQUAL_WEIGHT_PORTFOLIO"
)

covariance_matrix_11 = (

    df_11_covariance_annual.to_numpy()
)

portfolio_variance_11 = float(

    weights_11

    @ covariance_matrix_11

    @ weights_11
)

portfolio_volatility_11 = np.sqrt(

    max(portfolio_variance_11, 0)
)

marginal_variance_11 = (

    covariance_matrix_11 @ weights_11
)

if portfolio_volatility_11 > 1e-12:

    component_volatility_11 = (

        weights_11

        * marginal_variance_11

        / portfolio_volatility_11
    )

    risk_contribution_pct_11 = (

        component_volatility_11

        / portfolio_volatility_11

        * 100
    )

else:

    component_volatility_11 = np.full(

        n_assets_11,

        np.nan
    )

    risk_contribution_pct_11 = np.full(

        n_assets_11,

        np.nan
    )

df_11_portfolio_risk_contribution = pd.DataFrame({

    "TICKER": eligible_assets_11,

    "WEIGHT": weights_11,

    "WEIGHT_PCT": weights_11 * 100,

    "COMPONENT_VOLATILITY_ANN_PCT":

        component_volatility_11 * 100,

    "RISK_CONTRIBUTION_PCT":

        risk_contribution_pct_11
})

df_11_portfolio_risk_contribution["SECTOR"] = (

    df_11_portfolio_risk_contribution["TICKER"]

    .map(sector_map_11)
)

portfolio_records_11 = []

for confidence in CONFIDENCE_LEVELS_11:

    historical_var, historical_es = (

        historical_var_es_11(

            portfolio_returns_11,

            confidence
        )
    )

    parametric_var, parametric_es = (

        parametric_var_es_11(

            portfolio_returns_11,

            confidence
        )
    )

    weighted_asset_volatility = float(

        weights_11

        @ np.sqrt(

            np.diag(covariance_matrix_11)
        )
    )

    portfolio_records_11.append({

        "PORTFOLIO":
            "EQUAL_WEIGHT_BASELINE",

        "ASSETS": n_assets_11,

        "OBSERVATIONS":
            len(portfolio_returns_11),

        "CONFIDENCE_LEVEL":
            confidence,

        "ANNUALIZED_ARITHMETIC_RETURN_PCT":

            portfolio_returns_11.mean()

            * TRADING_DAYS_11

            * 100,

        "ANNUALIZED_VOLATILITY_PCT":

            portfolio_volatility_11 * 100,

        "HISTORICAL_VAR_PCT":

            historical_var * 100,

        "HISTORICAL_ES_PCT":

            historical_es * 100,

        "PARAMETRIC_VAR_PCT":

            parametric_var * 100,

        "PARAMETRIC_ES_PCT":

            parametric_es * 100,

        "DIVERSIFICATION_RATIO":

            safe_ratio_11(

                weighted_asset_volatility,

                portfolio_volatility_11
            ),

        "WEIGHTING_METHOD":

            "FIXED_EQUAL_WEIGHT_DAILY_REBALANCING",

        "TRANSACTION_COSTS_INCLUDED": False,

        "OPTIMIZED_PORTFOLIO": False,

        "PRODUCTION_READY": False
    })

df_11_portfolio_baseline = pd.DataFrame(

    portfolio_records_11
)

df_11_portfolio_returns = (

    portfolio_returns_11.to_frame()
)

print(

    df_11_portfolio_baseline.round(4)

    .to_string(index=False)
)


# ==============================================================
# 22. CONSOLIDATED RISK SNAPSHOT
# ==============================================================

section_11(
    "CONSOLIDATED RISK SNAPSHOT"
)

risk95_11 = df_11_asset_risk.loc[

    df_11_asset_risk["CONFIDENCE_LEVEL"].eq(
        0.95
    ),

    [
        "TICKER",
        "HISTORICAL_VAR_PCT",
        "HISTORICAL_ES_PCT",
        "PARAMETRIC_VAR_PCT",
        "MONTE_CARLO_VAR_PCT"
    ]

].copy()

risk95_11 = risk95_11.rename(

    columns={

        col: f"{col}_95"

        for col in risk95_11.columns

        if col != "TICKER"
    }
)

risk99_11 = df_11_asset_risk.loc[

    df_11_asset_risk["CONFIDENCE_LEVEL"].eq(
        0.99
    ),

    [
        "TICKER",
        "HISTORICAL_VAR_PCT",
        "HISTORICAL_ES_PCT",
        "PARAMETRIC_VAR_PCT",
        "MONTE_CARLO_VAR_PCT"
    ]

].copy()

risk99_11 = risk99_11.rename(

    columns={

        col: f"{col}_99"

        for col in risk99_11.columns

        if col != "TICKER"
    }
)

df_11_risk_snapshot = (

    df_11_risk_adjusted

    .merge(

        risk95_11,

        on="TICKER",

        how="left",

        validate="one_to_one"
    )

    .merge(

        risk99_11,

        on="TICKER",

        how="left",

        validate="one_to_one"
    )

    .merge(

        df_11_distribution[
            [
                "TICKER",
                "SKEWNESS",
                "EXCESS_KURTOSIS",
                "NORMALITY_STATUS"
            ]
        ],

        on="TICKER",

        how="left",

        validate="one_to_one"
    )
)


# ==============================================================
# 23. DATA VALIDATION
# ==============================================================

section_11(
    "FINANCIAL RISK VALIDATION"
)

validate_11(

    "Unique market observations",

    [

        not df_11_market.duplicated(

            ["TICKER", "DATE"]

        ).any()
    ]
)

validate_11(

    "Unique asset risk estimates",

    [

        not df_11_asset_risk.duplicated(

            ["TICKER", "CONFIDENCE_LEVEL"]

        ).any()
    ]
)

validate_11(

    "Minimum return sample size",

    df_11_asset_risk["OBSERVATIONS"].ge(
        MIN_OBSERVATIONS_11
    )
)

validate_11(

    "Historical ES greater than or equal to VaR",

    df_11_asset_risk["HISTORICAL_ES_PCT"].ge(

        df_11_asset_risk["HISTORICAL_VAR_PCT"]

        - 1e-10
    )
)

validate_11(

    "Parametric ES greater than or equal to VaR",

    df_11_asset_risk["PARAMETRIC_ES_PCT"].ge(

        df_11_asset_risk["PARAMETRIC_VAR_PCT"]

        - 1e-10
    )
)

validate_11(

    "Monte Carlo ES greater than or equal to VaR",

    df_11_asset_risk["MONTE_CARLO_ES_PCT"].ge(

        df_11_asset_risk["MONTE_CARLO_VAR_PCT"]

        - 1e-10
    )
)

for method in [

    "HISTORICAL",

    "PARAMETRIC"
]:

    for metric in ["VAR", "ES"]:

        comparison = df_11_asset_risk.pivot(

            index="TICKER",

            columns="CONFIDENCE_LEVEL",

            values=f"{method}_{metric}_PCT"
        )

        validate_11(

            f"{method} {metric} confidence monotonicity",

            comparison[0.99].ge(

                comparison[0.95] - 1e-10
            )
        )

validate_11(

    "Nonnegative historical volatility",

    df_11_risk_adjusted[

        "ANNUALIZED_VOLATILITY_PCT"

    ].dropna().ge(0)
)

validate_11(

    "Nonnegative downside deviation",

    df_11_risk_adjusted[

        "DOWNSIDE_DEVIATION_ANN_PCT"

    ].dropna().ge(0)
)

validate_11(

    "Market model R-squared bounds",

    df_11_risk_adjusted[

        "MARKET_MODEL_R_SQUARED"

    ].dropna().between(

        -1e-8,

        1 + 1e-8
    )
)

variance_valid_11 = (

    df_11_risk_adjusted.dropna(

        subset=[

            "SYSTEMATIC_VARIANCE_ANN",

            "IDIOSYNCRATIC_VARIANCE_ANN",

            "TOTAL_EXCESS_VARIANCE_ANN"
        ]
    )
)

validate_11(

    "Systematic and idiosyncratic variance identity",

    np.isclose(

        variance_valid_11[
            "SYSTEMATIC_VARIANCE_ANN"
        ]

        +

        variance_valid_11[
            "IDIOSYNCRATIC_VARIANCE_ANN"
        ],

        variance_valid_11[
            "TOTAL_EXCESS_VARIANCE_ANN"
        ],

        rtol=1e-7,

        atol=1e-10
    )
)

validate_11(

    "Risk forecast estimation precedes realization",

    df_11_backtest_exceptions[

        "ESTIMATION_END_DATE"

    ].lt(

        df_11_backtest_exceptions["DATE"]
    )
)

validate_11(

    "Backtest exceptions binary",

    df_11_backtest_exceptions[

        "EXCEPTION"

    ].isin([0, 1])
)

if not df_11_backtest.empty:

    validate_11(

        "Backtest exception counts valid",

        df_11_backtest["ACTUAL_EXCEPTIONS"].between(

            0,

            df_11_backtest["BACKTEST_OBSERVATIONS"]
        )
    )

    validate_11(

        "Kupiec probability bounds",

        df_11_backtest["KUPIEC_PVALUE"]

        .dropna().between(0, 1)
    )

    validate_11(

        "Christoffersen probability bounds",

        df_11_backtest[

            "CHRISTOFFERSEN_INDEPENDENCE_PVALUE"

        ].dropna().between(0, 1)
    )

validate_11(

    "Covariance matrix symmetry",

    [

        np.allclose(

            covariance_matrix_11,

            covariance_matrix_11.T,

            atol=1e-10
        )
    ]
)

validate_11(

    "Covariance positive semidefinite",

    [

        covariance_eigenvalues_11.min()

        >= -1e-10
    ]
)

validate_11(

    "Correlation bounds",

    (

        df_11_correlation.to_numpy()

        >= -1.00000001

    ).ravel()

    &

    (

        df_11_correlation.to_numpy()

        <= 1.00000001

    ).ravel()
)

validate_11(

    "Portfolio weights sum to one",

    [

        np.isclose(

            weights_11.sum(),

            1.0
        )
    ]
)

validate_11(

    "Portfolio covariance variance identity",

    [

        np.isclose(

            portfolio_variance_11,

            portfolio_returns_11.var(ddof=1)

            * TRADING_DAYS_11,

            rtol=1e-8,

            atol=1e-10
        )
    ]
)

validate_11(

    "Portfolio risk contributions sum to one hundred",

    [

        np.isclose(

            np.nansum(
                risk_contribution_pct_11
            ),

            100.0,

            atol=1e-7
        )
    ]

    if portfolio_volatility_11 > 1e-12

    else []
)

validate_11(

    "No infinite consolidated risk metrics",

    [

        not np.isinf(

            df_11_risk_snapshot.select_dtypes(

                include=[np.number]

            ).to_numpy(

                dtype=float,

                na_value=np.nan
            )

        ).any()
    ]
)

validate_11(

    "Production readiness blocked",

    df_11_asset_risk["PRODUCTION_READY"].eq(
        False
    )
)

df_11_validation = pd.DataFrame(

    VALIDATIONS_11
)

print(

    df_11_validation.to_string(index=False)
)


# ==============================================================
# 24. GOVERNANCE AND READINESS
# ==============================================================

df_11_readiness = pd.DataFrame([

    {

        "COMPONENT": "Historical VaR and Expected Shortfall",

        "STATUS": "AVAILABLE"
    },

    {

        "COMPONENT": "Gaussian parametric risk",

        "STATUS": "MODEL_ASSUMPTION_DEPENDENT"
    },

    {

        "COMPONENT": "Monte Carlo risk",

        "STATUS": "HYPOTHETICAL_SIMULATION"
    },

    {

        "COMPONENT": "Historical Selic risk-free proxy",

        "STATUS": "AVAILABLE_PUBLICATION_AUDIT_PENDING"
    },

    {

        "COMPONENT": "Rolling one-step-ahead VaR backtesting",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Expected Shortfall backtesting",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Monte Carlo rolling backtesting",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "99 percent empirical tail sample",

        "STATUS": "LIMITED_SAMPLE_REVIEW"
    },

    {

        "COMPONENT": "Historical covariance matrix",

        "STATUS": "AVAILABLE"
    },

    {

        "COMPONENT": "Portfolio optimization",

        "STATUS": "PENDING_SCRIPT_12"
    },

    {

        "COMPONENT": "Sector representation",

        "STATUS": "PILOT_SAMPLE_ONLY"
    },

    {

        "COMPONENT": "Survivorship bias control",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Historical adjusted price vintages",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Production risk model",

        "STATUS": "BLOCKED"
    },

    {

        "COMPONENT": "Investment recommendations",

        "STATUS": "BLOCKED"
    }
])


# ==============================================================
# 25. VISUALIZATION UTILITIES
# ==============================================================

section_11(
    "FINANCIAL RISK VISUAL ANALYTICS"
)

if SELECTED_ASSET_11 not in eligible_assets_11:

    SELECTED_ASSET_11 = eligible_assets_11[0]


def heatmap_11(

    matrix,

    title,

    number,

    filename,

    cmap="RdBu_r",

    vmin=None,

    vmax=None,

    decimals=2
):

    if matrix.empty or not matrix.notna().any().any():

        skip_plot_11(

            number,

            "No eligible observations"
        )

        return

    matrix = matrix.astype(float)

    fig, ax = plt.subplots(

        figsize=(

            max(11, len(matrix.columns) * 0.65),

            max(7, len(matrix.index) * 0.48)
        )
    )

    image = ax.imshow(

        np.ma.masked_invalid(

            matrix.to_numpy()
        ),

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

        rotation=45,

        ha="right"
    )

    ax.set_yticks(
        range(len(matrix.index))
    )

    ax.set_yticklabels(matrix.index)

    for row in range(len(matrix.index)):

        for column in range(len(matrix.columns)):

            value = matrix.iloc[row, column]

            if pd.notna(value):

                ax.text(

                    column,

                    row,

                    f"{value:.{decimals}f}",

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

    finish_plot_11(

        fig,

        number,

        filename
    )


# ==============================================================
# 26. PLOT 292 - VAR AND EXPECTED SHORTFALL
# ==============================================================

risk_plot_11 = df_11_asset_risk.loc[

    df_11_asset_risk["CONFIDENCE_LEVEL"].eq(
        0.99
    )

].sort_values(

    "HISTORICAL_ES_PCT"
)

fig, axes = plt.subplots(

    1,

    2,

    figsize=(17, 9),

    sharey=True
)

y = np.arange(len(risk_plot_11))

axes[0].barh(

    y - 0.22,

    risk_plot_11["HISTORICAL_VAR_PCT"],

    height=0.22,

    label="Historical"
)

axes[0].barh(

    y,

    risk_plot_11["PARAMETRIC_VAR_PCT"],

    height=0.22,

    label="Parametric"
)

axes[0].barh(

    y + 0.22,

    risk_plot_11["MONTE_CARLO_VAR_PCT"],

    height=0.22,

    label="Monte Carlo"
)

axes[0].set_yticks(y)

axes[0].set_yticklabels(

    risk_plot_11["TICKER"]
)

axes[0].set_title("Value at Risk - 99%")

axes[0].set_xlabel("One-session loss (%)")

axes[0].legend()

axes[1].barh(

    y - 0.22,

    risk_plot_11["HISTORICAL_ES_PCT"],

    height=0.22,

    label="Historical"
)

axes[1].barh(

    y,

    risk_plot_11["PARAMETRIC_ES_PCT"],

    height=0.22,

    label="Parametric"
)

axes[1].barh(

    y + 0.22,

    risk_plot_11["MONTE_CARLO_ES_PCT"],

    height=0.22,

    label="Monte Carlo"
)

axes[1].set_title("Expected Shortfall - 99%")

axes[1].set_xlabel("Average tail loss (%)")

axes[1].legend()

for ax in axes:

    ax.grid(

        axis="x",

        alpha=0.2
    )

fig.suptitle(

    "Cross-Asset Tail Risk Comparison",

    fontsize=15
)

finish_plot_11(

    fig,

    292,

    "var_expected_shortfall_comparison"
)


# ==============================================================
# 27. PLOT 293 - RISK-ADJUSTED PERFORMANCE
# ==============================================================

ratio_matrix_11 = (

    df_11_risk_adjusted.set_index("TICKER")[

        [
            "SHARPE_RATIO",
            "SORTINO_RATIO",
            "INFORMATION_RATIO",
            "CALMAR_RATIO_PROXY"
        ]
    ]
)

ratio_matrix_11.columns = [

    "Sharpe",

    "Sortino",

    "Information",

    "Calmar"
]

heatmap_11(

    ratio_matrix_11,

    "Risk-Adjusted Performance Ratios",

    293,

    "risk_adjusted_performance_heatmap"
)


# ==============================================================
# 28. PLOT 294 - RETURN DISTRIBUTION
# ==============================================================

selected_returns_11 = (

    df_11_returns[SELECTED_ASSET_11]

    .dropna()
)

selected_values_11 = (

    selected_returns_11.to_numpy()

    * 100
)

selected_risk_11 = df_11_asset_risk.loc[

    df_11_asset_risk["TICKER"].eq(
        SELECTED_ASSET_11
    )

    &

    df_11_asset_risk["CONFIDENCE_LEVEL"].eq(
        0.99
    )

].iloc[0]

fig, axes = plt.subplots(

    1,

    2,

    figsize=(15, 6)
)

axes[0].hist(

    selected_values_11,

    bins=70,

    density=True,

    alpha=0.65,

    label="Observed returns"
)

x = np.linspace(

    selected_values_11.min(),

    selected_values_11.max(),

    500
)

sigma = selected_values_11.std(ddof=1)

if sigma > 0:

    axes[0].plot(

        x,

        stats.norm.pdf(

            x,

            selected_values_11.mean(),

            sigma
        ),

        linewidth=2,

        label="Normal reference"
    )

axes[0].axvline(

    -selected_risk_11["HISTORICAL_VAR_PCT"],

    color="orange",

    linestyle="--",

    label="Historical VaR 99%"
)

axes[0].axvline(

    -selected_risk_11["HISTORICAL_ES_PCT"],

    color="red",

    linestyle="--",

    label="Historical ES 99%"
)

axes[0].set_title("Observed Return Distribution")

axes[0].set_xlabel("Daily return (%)")

axes[0].set_ylabel("Density")

axes[0].legend()

stats.probplot(

    selected_values_11,

    dist="norm",

    plot=axes[1]
)

axes[1].set_title("Normal Q-Q Plot")

fig.suptitle(

    f"{SELECTED_ASSET_11} - Distribution and Tail Risk",

    fontsize=15
)

finish_plot_11(

    fig,

    294,

    "return_distribution_tail_risk"
)


# ==============================================================
# 29. PLOT 295 - ROLLING VAR AND BACKTEST
# ==============================================================

selected_rolling_11 = (

    df_11_rolling_risk.loc[

        df_11_rolling_risk["TICKER"].eq(

            SELECTED_ASSET_11
        )

    ].sort_values("DATE")
)

selected_exceptions_11 = (

    df_11_backtest_exceptions.loc[

        df_11_backtest_exceptions["TICKER"].eq(

            SELECTED_ASSET_11
        )

        &

        df_11_backtest_exceptions["METHOD"].eq(
            "HIST"
        )

        &

        df_11_backtest_exceptions[

            "CONFIDENCE_LEVEL"

        ].eq(0.99)

        &

        df_11_backtest_exceptions[

            "EXCEPTION"

        ].eq(1)
    ]
)

fig, axes = plt.subplots(

    2,

    1,

    figsize=(16, 10),

    sharex=True
)

axes[0].plot(

    selected_rolling_11["DATE"],

    selected_rolling_11["REALIZED_RETURN"] * 100,

    color="gray",

    alpha=0.55,

    linewidth=0.7,

    label="Realized daily return"
)

axes[0].plot(

    selected_rolling_11["DATE"],

    -selected_rolling_11["HIST_VAR_99"] * 100,

    color="orange",

    label="Historical VaR 99%"
)

axes[0].plot(

    selected_rolling_11["DATE"],

    -selected_rolling_11["HIST_ES_99"] * 100,

    color="red",

    label="Historical ES 99%"
)

axes[0].scatter(

    selected_exceptions_11["DATE"],

    selected_exceptions_11["REALIZED_RETURN"] * 100,

    color="darkred",

    s=25,

    label="VaR exceptions"
)

axes[0].set_title(

    "One-Step-Ahead Tail Risk Backtesting"
)

axes[0].set_ylabel("Daily return (%)")

axes[0].legend()

axes[1].plot(

    selected_rolling_11["DATE"],

    selected_rolling_11["VOLATILITY_63_ANN_PCT"],

    label="Rolling annualized volatility"
)

axes[1].set_ylabel("Volatility (%)")

axes[1].set_title("Rolling Volatility - 63 Sessions")

axes[1].legend()

for ax in axes:

    ax.grid(alpha=0.2)

fig.suptitle(

    f"{SELECTED_ASSET_11} - Dynamic Risk Monitoring",

    fontsize=15
)

finish_plot_11(

    fig,

    295,

    "rolling_var_es_backtesting"
)


# ==============================================================
# 30. PLOT 296 - CORRELATION MATRIX
# ==============================================================

heatmap_11(

    df_11_correlation,

    "Asset Return Correlation - Common Historical Sample",

    296,

    "asset_return_correlation_matrix",

    vmin=-1,

    vmax=1,

    decimals=2
)


# ==============================================================
# 31. PLOT 297 - SYSTEMATIC AND IDIOSYNCRATIC RISK
# ==============================================================

decomposition_plot_11 = (

    df_11_risk_adjusted.dropna(

        subset=[

            "SYSTEMATIC_RISK_SHARE_PCT",

            "IDIOSYNCRATIC_RISK_SHARE_PCT"
        ]

    ).sort_values(

        "SYSTEMATIC_RISK_SHARE_PCT"
    )
)

if not decomposition_plot_11.empty:

    fig, ax = plt.subplots(

        figsize=(12, 9)
    )

    ax.barh(

        decomposition_plot_11["TICKER"],

        decomposition_plot_11[

            "SYSTEMATIC_RISK_SHARE_PCT"
        ],

        label="Systematic risk"
    )

    ax.barh(

        decomposition_plot_11["TICKER"],

        decomposition_plot_11[

            "IDIOSYNCRATIC_RISK_SHARE_PCT"
        ],

        left=decomposition_plot_11[

            "SYSTEMATIC_RISK_SHARE_PCT"
        ],

        label="Idiosyncratic risk"
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel(

        "Share of excess return variance (%)"
    )

    ax.set_title(

        "Market Model Risk Decomposition"
    )

    ax.legend()

    finish_plot_11(

        fig,

        297,

        "systematic_idiosyncratic_risk"
    )

else:

    skip_plot_11(

        297,

        "Risk decomposition unavailable"
    )


# ==============================================================
# 32. PLOT 298 - MARKET STRESS TESTING
# ==============================================================

stress_matrix_11 = (

    df_11_hypothetical_stress.pivot(

        index="TICKER",

        columns="SCENARIO",

        values="MODELED_ASSET_RETURN_PCT"
    )
)

stress_matrix_11 = stress_matrix_11.reindex(

    columns=list(
        MARKET_STRESS_SCENARIOS_11.keys()
    )
)

stress_matrix_11.columns = [

    "Market -5%",

    "Market -10%",

    "Market -20%",

    "Market +10%"
]

heatmap_11(

    stress_matrix_11,

    "Hypothetical Market Stress - Modeled Asset Return (%)",

    298,

    "market_stress_scenario_heatmap",

    cmap="RdYlGn",

    decimals=1
)


# ==============================================================
# 33. PLOT 299 - PORTFOLIO RISK CONTRIBUTION
# ==============================================================

contribution_plot_11 = (

    df_11_portfolio_risk_contribution.sort_values(

        "RISK_CONTRIBUTION_PCT"
    )
)

fig, axes = plt.subplots(

    1,

    2,

    figsize=(16, 9),

    sharey=True
)

y = np.arange(len(contribution_plot_11))

axes[0].barh(

    y,

    contribution_plot_11["WEIGHT_PCT"],

    label="Capital allocation"
)

axes[0].set_yticks(y)

axes[0].set_yticklabels(

    contribution_plot_11["TICKER"]
)

axes[0].set_title("Portfolio Capital Allocation")

axes[0].set_xlabel("Portfolio weight (%)")

axes[1].barh(

    y,

    contribution_plot_11["RISK_CONTRIBUTION_PCT"],

    label="Risk contribution"
)

axes[1].axvline(

    100 / n_assets_11,

    color="black",

    linestyle="--",

    label="Equal risk reference"
)

axes[1].set_title("Portfolio Volatility Contribution")

axes[1].set_xlabel("Contribution to total risk (%)")

axes[1].legend()

for ax in axes:

    ax.grid(

        axis="x",

        alpha=0.2
    )

fig.suptitle(

    "Equal-Weight Portfolio - Capital versus Risk Allocation",

    fontsize=15
)

finish_plot_11(

    fig,

    299,

    "portfolio_capital_risk_contribution"
)


# ==============================================================
# 34. REPORT GENERATION
# ==============================================================

section_11(
    "REPORT GENERATION"
)

df_11_errors = pd.DataFrame(

    ERRORS_11,

    columns=[

        "COMPONENT",

        "ERROR"
    ]
)

df_11_warnings = pd.DataFrame(

    WARNINGS_11,

    columns=[

        "COMPONENT",

        "WARNING"
    ]
)

df_11_skipped_plots = pd.DataFrame(

    SKIPPED_PLOTS_11,

    columns=[

        "PLOT",

        "REASON"
    ]
)

REPORT_DATAFRAMES_11 = {

    "11_asset_risk_var_es.csv":

        df_11_asset_risk,

    "11_return_distribution.csv":

        df_11_distribution,

    "11_risk_adjusted_performance.csv":

        df_11_risk_adjusted,

    "11_rolling_risk.csv":

        df_11_rolling_risk,

    "11_var_backtesting.csv":

        df_11_backtest,

    "11_var_backtesting_exceptions.csv":

        df_11_backtest_exceptions,

    "11_historical_stress.csv":

        df_11_historical_stress,

    "11_historical_stress_summary.csv":

        df_11_historical_stress_summary,

    "11_hypothetical_stress.csv":

        df_11_hypothetical_stress,

    "11_sector_risk.csv":

        df_11_sector_risk,

    "11_portfolio_baseline.csv":

        df_11_portfolio_baseline,

    "11_portfolio_risk_contribution.csv":

        df_11_portfolio_risk_contribution,

    "11_consolidated_risk_snapshot.csv":

        df_11_risk_snapshot,

    "11_covariance_diagnostics.csv":

        df_11_covariance_diagnostics,

    "11_validation.csv":

        df_11_validation,

    "11_readiness.csv":

        df_11_readiness,

    "11_rejected_returns.csv":

        df_11_rejected_returns,

    "11_errors.csv":

        df_11_errors,

    "11_warnings.csv":

        df_11_warnings,

    "11_skipped_plots.csv":

        df_11_skipped_plots
}

for filename, dataframe in (
    REPORT_DATAFRAMES_11.items()
):

    save_report_11(

        dataframe,

        filename
    )

INDEXED_REPORTS_11 = {

    "11_correlation_matrix.csv":

        df_11_correlation,

    "11_covariance_daily.csv":

        df_11_covariance_daily,

    "11_covariance_annual.csv":

        df_11_covariance_annual,

    "11_expected_returns_annual.csv":

        df_11_expected_returns_annual,

    "11_sector_returns.csv":

        df_11_sector_returns,

    "11_portfolio_returns.csv":

        df_11_portfolio_returns
}

for filename, dataframe in (
    INDEXED_REPORTS_11.items()
):

    save_report_11(

        dataframe,

        filename,

        index=True
    )


# ==============================================================
# 35. EXPORT TO SPYDER
# ==============================================================

ip_11 = get_ipython()

if ip_11 is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_11_")

            and isinstance(value, pd.DataFrame)
        ):

            ip_11.user_ns[name] = value

    ip_11.user_ns["eligible_assets_11"] = (

        eligible_assets_11.copy()
    )


# ==============================================================
# 36. FINAL EXECUTION STATUS
# ==============================================================

section_11(
    "FINAL EXECUTION STATUS - SCRIPT 11"
)

print(

    "Eligible assets:",

    len(eligible_assets_11)
)

print(

    "Pilot sectors:",

    df_11_asset_master["SECTOR"].nunique()
)

print(

    "Market reference date:",

    market_reference_date_11.date()
)

print(

    "Asset risk estimates:",

    len(df_11_asset_risk)
)

print(

    "Distribution analysis records:",

    len(df_11_distribution)
)

print(

    "Risk-adjusted performance records:",

    len(df_11_risk_adjusted)
)

print(

    "Rolling risk panel:",

    df_11_rolling_risk.shape
)

print(

    "VaR backtest models:",

    len(df_11_backtest)
)

print(

    "Backtest observations:",

    len(df_11_backtest_exceptions)
)

if not df_11_backtest.empty:

    print(

        "Kupiec coverage rejections:",

        int(

            df_11_backtest["COVERAGE_STATUS"]

            .eq("COVERAGE_REJECTED").sum()
        )
    )

    print(

        "Conditional coverage rejections:",

        int(

            df_11_backtest[

                "CONDITIONAL_COVERAGE_STATUS"

            ].eq("REJECTED").sum()
        )
    )

print(

    "Historical stress observations:",

    len(df_11_historical_stress)
)

print(

    "Hypothetical stress observations:",

    len(df_11_hypothetical_stress)
)

print(

    "Common portfolio observations:",

    len(df_11_common_returns)
)

print(

    "Annual covariance matrix:",

    df_11_covariance_annual.shape
)

print(

    "Equal-weight portfolio volatility:",

    f"{portfolio_volatility_11 * 100:.4f}%"
)

print(

    "Sector risk records:",

    len(df_11_sector_risk)
)

print(

    "Validation checks:",

    len(df_11_validation)
)

print(

    "Validation failures:",

    int(df_11_validation["FAILED"].sum())
)

print(

    "Validation checks not tested:",

    int(

        df_11_validation["STATUS"]

        .eq("NOT_TESTED").sum()
    )
)

print(

    "Generated plots:",

    len(PLOTS_11)
)

print(

    "Skipped plots:",

    len(SKIPPED_PLOTS_11)
)

print(

    "Reports saved:",

    len(REPORTS_11)
)

print(

    "Output files saved:",

    SAVE_OUTPUTS_11
)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_11:.2f}s"
)

print("Additional API requests: NO")
print("Original source modification: NO")
print("Synthetic historical data: NO")
print("Monte Carlo hypothetical simulation: YES")
print("Rolling VaR backtesting: IMPLEMENTED")
print("Expected Shortfall backtesting: PENDING")
print("Portfolio optimization: PENDING SCRIPT 12")
print("Production risk model ready: NO")
print("Point-in-time ready: NO")
print("Machine learning ready: NO")
print("Investment recommendation ready: NO")

print("=" * 95)

if (

    df_11_validation["FAILED"].sum() == 0

    and not df_11_backtest.empty

    and len(df_11_risk_adjusted)

    == len(eligible_assets_11)
):

    print(

        "STATUS: FINANCIAL RISK ANALYTICS COMPLETED"
    )

else:

    print(

        "STATUS: FINANCIAL RISK ANALYTICS REVIEW REQUIRED"
    )

print("=" * 95)