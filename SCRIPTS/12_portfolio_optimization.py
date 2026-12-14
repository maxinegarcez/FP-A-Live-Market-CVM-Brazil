# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 15:00:18 2026

@author: maxin
"""

"""
====================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 12 - PORTFOLIO OPTIMIZATION & DIVERSIFICATION
====================================================================

QUANTITATIVE PORTFOLIO MANAGEMENT

01. Equal Weight Portfolio
02. Global Minimum Variance
03. Maximum Sharpe Ratio
04. Risk Parity
05. Minimum Conditional Value at Risk
06. Maximum Diversification
07. Maximum Sortino Ratio
08. Equal Sector Allocation
09. Maximum Expected Return

Additional components:

- Markowitz Efficient Frontier
- Ledoit-Wolf Covariance Shrinkage
- Asset Concentration Constraints
- Sector Concentration Constraints
- Chronological Train/Test Separation
- Out-of-Sample Portfolio Evaluation
- Benchmark Comparison
- Portfolio Drawdown
- Historical VaR and Expected Shortfall
- Marginal and Component Risk Contributions
- Diversification Ratio
- Effective Number of Assets
- Herfindahl-Hirschman Index
- Transaction Cost Sensitivity
- Portfolio Allocation Validation

Existing in-memory data only.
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

from scipy.optimize import minimize, linprog
from sklearn.covariance import LedoitWolf
from IPython import get_ipython


# ==================================================================
# 01. CONFIGURATION
# ==================================================================

START_TIME_12 = time.perf_counter()

SAVE_OUTPUTS_12 = True

PROJECT_ROOT_12 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_12 = PROJECT_ROOT_12 / "OUTPUT" / "REPORTS"
PLOTS_DIR_12 = PROJECT_ROOT_12 / "OUTPUT" / "PLOTS"

TRADING_DAYS_12 = 252

TRAIN_RATIO_12 = 0.75

MIN_TRAIN_OBSERVATIONS_12 = 504
MIN_TEST_OBSERVATIONS_12 = 252

MAX_ASSET_WEIGHT_12 = 0.15
MAX_SECTOR_WEIGHT_12 = 0.30

CONFIDENCE_LEVELS_12 = [0.95, 0.99]
OPTIMIZATION_CVAR_CONFIDENCE_12 = 0.95

FRONTIER_POINTS_12 = 40

INITIAL_CAPITAL_12 = 100000.00

TRANSACTION_COST_BPS_12 = [0, 5, 10, 25, 50]

BENCHMARK_12 = "^BVSP"

RANDOM_SEED_12 = 42

MAX_ITERATIONS_12 = 2000

OPTIMIZATION_TOLERANCE_12 = 1e-10
CONSTRAINT_TOLERANCE_12 = 1e-6

DPI_12 = 300

VALIDATIONS_12 = []
ERRORS_12 = []
WARNINGS_12 = []
PLOTS_12 = []
REPORTS_12 = []
SKIPPED_PLOTS_12 = []

SOURCE_DIMENSIONS_12 = {}

if SAVE_OUTPUTS_12:

    REPORTS_DIR_12.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOTS_DIR_12.mkdir(
        parents=True,
        exist_ok=True
    )


# ==================================================================
# 02. UTILITY FUNCTIONS
# ==================================================================

def section_12(title):

    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def get_memory_12(name):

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

                SOURCE_DIMENSIONS_12[name] = obj.shape

                return obj.copy(deep=True)

            if isinstance(obj, pd.Series):

                SOURCE_DIMENSIONS_12[name] = obj.shape

                return obj.copy(deep=True)

            return obj

    raise NameError(
        f"Required memory source unavailable: {name}"
    )


def require_columns_12(df, columns, name):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise KeyError(
            f"{name}: missing columns {missing}"
        )


def safe_ratio_12(numerator, denominator):

    if (
        pd.notna(numerator)
        and pd.notna(denominator)
        and abs(denominator) > 1e-12
    ):

        return numerator / denominator

    return np.nan


def validate_12(name, conditions):

    series = pd.Series(
        conditions,
        dtype="boolean"
    ).fillna(False)

    tested = len(series)
    passed = int(series.sum())
    failed = tested - passed

    VALIDATIONS_12.append({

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


def finish_plot_12(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_12:

        fig.savefig(

            PLOTS_DIR_12
            / f"{number:03d}_{name}.png",

            dpi=DPI_12,

            bbox_inches="tight"
        )

    PLOTS_12.append(number)

    plt.show()
    plt.close(fig)


def save_report_12(df, filename, index=False):

    if SAVE_OUTPUTS_12:

        df.to_csv(

            REPORTS_DIR_12 / filename,

            index=index,

            encoding="utf-8-sig"
        )

        REPORTS_12.append(filename)


def historical_var_es_12(returns, confidence):

    values = np.asarray(
        returns,
        dtype=float
    )

    values = values[np.isfinite(values)]

    if len(values) < 30:

        return np.nan, np.nan

    losses = -values

    var = np.quantile(
        losses,
        confidence,
        method="linear"
    )

    ordered = np.sort(losses)[::-1]

    tail_mass = (
        len(ordered) * (1 - confidence)
    )

    whole = int(np.floor(tail_mass))
    fraction = tail_mass - whole

    tail_sum = ordered[:whole].sum()

    if fraction > 0 and whole < len(ordered):

        tail_sum += fraction * ordered[whole]

    es = tail_sum / tail_mass

    return float(var), float(es)


def drawdown_12(returns):

    wealth = (1 + returns).cumprod()

    running_peak = wealth.cummax().clip(
        lower=1.0
    )

    return wealth / running_peak - 1


# ==================================================================
# 03. EXECUTION HEADER
# ==================================================================

section_12(
    "SCRIPT 12 - PORTFOLIO OPTIMIZATION & DIVERSIFICATION"
)

print("Execution timestamp:", pd.Timestamp.now())
print("Project root:", PROJECT_ROOT_12)
print("Save outputs:", SAVE_OUTPUTS_12)

print("Training ratio:", TRAIN_RATIO_12)
print("Maximum asset weight:", MAX_ASSET_WEIGHT_12)
print("Maximum sector weight:", MAX_SECTOR_WEIGHT_12)

print("Initial capital:", INITIAL_CAPITAL_12)
print("Additional API requests: DISABLED")
print("Dependency installation: DISABLED")


# ==================================================================
# 04. MEMORY SOURCE VALIDATION
# ==================================================================

section_12(
    "IN-MEMORY SOURCE VALIDATION"
)

source_returns_12 = get_memory_12(
    "df_11_common_returns"
)

source_assets_12 = get_memory_12(
    "df_11_asset_master"
)

source_risk_12 = get_memory_12(
    "df_11_risk_snapshot"
)

source_market_12 = get_memory_12(
    "df_11_market"
)

source_macro_12 = get_memory_12(
    "df_macro_long"
)

require_columns_12(

    source_assets_12,

    [
        "TICKER",
        "COMPANY",
        "SECTOR"
    ],

    "df_11_asset_master"
)

require_columns_12(

    source_market_12,

    [
        "DATE",
        "TICKER",
        "BENCHMARK_RETURN"
    ],

    "df_11_market"
)

require_columns_12(

    source_macro_12,

    [
        "REFERENCE_DATE",
        "INDICATOR",
        "VALUE",
        "QUALITY_STATUS"
    ],

    "df_macro_long"
)

for name, dimensions in SOURCE_DIMENSIONS_12.items():

    print(
        f"{name:<35}",
        dimensions,
        "OK"
    )


# ==================================================================
# 05. MARKET RETURN PREPARATION
# ==================================================================

section_12(
    "PORTFOLIO INVESTMENT UNIVERSE"
)

df_12_returns = source_returns_12.copy()

df_12_returns.index = pd.to_datetime(

    df_12_returns.index,

    errors="coerce",

    utc=True

).tz_convert(None).normalize()

df_12_returns = df_12_returns.loc[
    df_12_returns.index.notna()
]

df_12_returns = df_12_returns.sort_index()

if df_12_returns.index.duplicated().any():

    raise ValueError(
        "Duplicated portfolio return dates"
    )

if df_12_returns.columns.duplicated().any():

    raise ValueError(
        "Duplicated asset columns"
    )

df_12_returns = df_12_returns.apply(

    pd.to_numeric,

    errors="coerce"
)

df_12_returns = df_12_returns.replace(

    [np.inf, -np.inf],

    np.nan
)

if df_12_returns.le(-1).any().any():

    raise ValueError(
        "Invalid simple returns detected"
    )

df_12_returns = df_12_returns.drop(

    columns=[BENCHMARK_12],

    errors="ignore"
)

df_12_returns = df_12_returns.dropna(
    how="any"
)

asset_names_12 = df_12_returns.columns.tolist()

n_assets_12 = len(asset_names_12)

if n_assets_12 < 2:

    raise RuntimeError(
        "At least two assets are required"
    )

df_12_asset_master = (

    source_assets_12.loc[

        source_assets_12["TICKER"].isin(
            asset_names_12
        ),

        [
            "TICKER",
            "COMPANY",
            "SECTOR"
        ]

    ].drop_duplicates()
)

if df_12_asset_master["TICKER"].duplicated().any():

    raise ValueError(
        "Conflicting asset metadata"
    )

df_12_asset_master = (

    df_12_asset_master.set_index("TICKER")

    .reindex(asset_names_12)

    .reset_index()
)

if df_12_asset_master["SECTOR"].isna().any():

    raise ValueError(
        "Sector metadata unavailable for one or more assets"
    )

df_12_asset_master["SECTOR"] = (

    df_12_asset_master["SECTOR"]

    .astype(str)

    .str.strip()
)

if df_12_asset_master["SECTOR"].eq("").any():

    raise ValueError(
        "Empty sector classifications"
    )

sector_names_12 = sorted(

    df_12_asset_master["SECTOR"].unique()
)

n_sectors_12 = len(sector_names_12)

company_map_12 = (

    df_12_asset_master.set_index("TICKER")
    ["COMPANY"].to_dict()
)

sector_map_12 = (

    df_12_asset_master.set_index("TICKER")
    ["SECTOR"].to_dict()
)

print("Eligible assets:", n_assets_12)
print("Pilot sectors:", n_sectors_12)
print("Common observations:", len(df_12_returns))

print(

    df_12_asset_master.to_string(
        index=False
    )
)


# ==================================================================
# 06. BENCHMARK PREPARATION
# ==================================================================

section_12(
    "BENCHMARK ALIGNMENT"
)

source_market_12["DATE"] = pd.to_datetime(

    source_market_12["DATE"],

    errors="coerce",

    utc=True

).dt.tz_convert(None).dt.normalize()

source_market_12["BENCHMARK_RETURN"] = (

    pd.to_numeric(

        source_market_12["BENCHMARK_RETURN"],

        errors="coerce"
    )
)

benchmark_conflicts_12 = (

    source_market_12.groupby("DATE")
    ["BENCHMARK_RETURN"]

    .nunique(dropna=True)

    .gt(1)
)

if benchmark_conflicts_12.any():

    raise ValueError(
        "Conflicting benchmark observations"
    )

benchmark_returns_12 = (

    source_market_12.groupby("DATE")
    ["BENCHMARK_RETURN"]

    .first()

    .reindex(df_12_returns.index)
)

benchmark_returns_12 = (

    benchmark_returns_12.replace(

        [np.inf, -np.inf],

        np.nan
    )
)

benchmark_returns_12 = (

    benchmark_returns_12.where(

        benchmark_returns_12.gt(-1)
    )
)

benchmark_available_12 = (

    benchmark_returns_12.notna()
)

df_12_returns = df_12_returns.loc[
    benchmark_available_12
]

benchmark_returns_12 = benchmark_returns_12.loc[
    benchmark_available_12
]

print(

    "Benchmark aligned observations:",

    len(benchmark_returns_12)
)


# ==================================================================
# 07. CHRONOLOGICAL TRAIN / TEST SPLIT
# ==================================================================

section_12(
    "CHRONOLOGICAL TRAINING AND OUT-OF-SAMPLE TEST"
)

split_position_12 = int(

    len(df_12_returns) * TRAIN_RATIO_12
)

df_12_train_returns = (

    df_12_returns.iloc[:split_position_12]

    .copy()
)

df_12_test_returns = (

    df_12_returns.iloc[split_position_12:]

    .copy()
)

if len(df_12_train_returns) < MIN_TRAIN_OBSERVATIONS_12:

    raise RuntimeError(
        "Insufficient training observations"
    )

if len(df_12_test_returns) < MIN_TEST_OBSERVATIONS_12:

    raise RuntimeError(
        "Insufficient out-of-sample observations"
    )

train_start_12 = df_12_train_returns.index.min()
train_end_12 = df_12_train_returns.index.max()

test_start_12 = df_12_test_returns.index.min()
test_end_12 = df_12_test_returns.index.max()

if train_end_12 >= test_start_12:

    raise RuntimeError(
        "Chronological train/test overlap"
    )

df_12_sample_split = pd.DataFrame([

    {

        "SAMPLE": "TRAIN",

        "START_DATE": train_start_12,

        "END_DATE": train_end_12,

        "OBSERVATIONS": len(df_12_train_returns)
    },

    {

        "SAMPLE": "OUT_OF_SAMPLE",

        "START_DATE": test_start_12,

        "END_DATE": test_end_12,

        "OBSERVATIONS": len(df_12_test_returns)
    }
])

print(

    df_12_sample_split.to_string(
        index=False
    )
)


# ==================================================================
# 08. HISTORICAL RISK-FREE RATE
# ==================================================================

section_12(
    "TRAINING RISK-FREE RATE"
)

df_12_risk_free = source_macro_12.loc[

    source_macro_12["INDICATOR"].eq(
        "SELIC_ANNUALIZED"
    )

    &

    source_macro_12["QUALITY_STATUS"].eq(
        "PASSED_BASIC_CHECKS"
    )

].copy()

df_12_risk_free["REFERENCE_DATE"] = pd.to_datetime(

    df_12_risk_free["REFERENCE_DATE"],

    errors="coerce",

    utc=True

).dt.tz_convert(None).dt.normalize()

df_12_risk_free["VALUE"] = pd.to_numeric(

    df_12_risk_free["VALUE"],

    errors="coerce"
)

df_12_risk_free = df_12_risk_free.replace(

    [np.inf, -np.inf],

    np.nan
)

df_12_risk_free = df_12_risk_free.dropna(

    subset=["REFERENCE_DATE", "VALUE"]
)

df_12_risk_free = df_12_risk_free.loc[

    df_12_risk_free["VALUE"].gt(-100)

    &

    df_12_risk_free["REFERENCE_DATE"].le(
        test_end_12
    )
]

rf_conflicts_12 = (

    df_12_risk_free.groupby("REFERENCE_DATE")
    ["VALUE"]

    .nunique()

    .gt(1)
)

if rf_conflicts_12.any():

    raise ValueError(
        "Conflicting historical Selic values"
    )

df_12_risk_free = (

    df_12_risk_free.sort_values(
        "REFERENCE_DATE"
    )

    .drop_duplicates("REFERENCE_DATE")
)

df_12_risk_free["DAILY_RISK_FREE"] = (

    (1 + df_12_risk_free["VALUE"] / 100)

    ** (1 / TRADING_DAYS_12)

    - 1
)

risk_free_daily_12 = (

    df_12_risk_free.set_index("REFERENCE_DATE")
    ["DAILY_RISK_FREE"]

    .reindex(df_12_returns.index)
)

train_rf_12 = risk_free_daily_12.reindex(

    df_12_train_returns.index
)

test_rf_12 = risk_free_daily_12.reindex(

    df_12_test_returns.index
)

if train_rf_12.count() < MIN_TEST_OBSERVATIONS_12:

    raise RuntimeError(
        "Insufficient historical training risk-free observations"
    )

risk_free_annual_train_12 = (

    train_rf_12.mean()

    * TRADING_DAYS_12
)

risk_free_daily_train_12 = train_rf_12.mean()

print(

    "Training annualized arithmetic risk-free rate:",

    f"{risk_free_annual_train_12 * 100:.4f}%"
)

print(

    "Training matched risk-free observations:",

    train_rf_12.count()
)

print(

    "Test matched risk-free observations:",

    test_rf_12.count()
)

print("Risk-free proxy: Historical Selic")
print("Publication vintage audit: PENDING")


# ==================================================================
# 09. EXPECTED RETURNS AND COVARIANCE ESTIMATION
# ==================================================================

section_12(
    "TRAINING EXPECTED RETURNS AND COVARIANCE"
)

# Only training observations are used to estimate
# portfolio optimization parameters.

train_matrix_12 = (

    df_12_train_returns.to_numpy(
        dtype=float
    )
)

test_matrix_12 = (

    df_12_test_returns.to_numpy(
        dtype=float
    )
)

mu_12 = (

    df_12_train_returns.mean()

    .to_numpy(dtype=float)

    * TRADING_DAYS_12
)

sample_covariance_12 = (

    df_12_train_returns.cov()

    .to_numpy(dtype=float)

    * TRADING_DAYS_12
)

shrinkage_model_12 = LedoitWolf()

shrinkage_model_12.fit(
    train_matrix_12
)

covariance_12 = (

    shrinkage_model_12.covariance_

    * TRADING_DAYS_12
)

asset_volatility_12 = np.sqrt(

    np.diag(covariance_12)
)

df_12_expected_returns = pd.DataFrame({

    "TICKER": asset_names_12,

    "COMPANY": [

        company_map_12[ticker]

        for ticker in asset_names_12
    ],

    "SECTOR": [

        sector_map_12[ticker]

        for ticker in asset_names_12
    ],

    "EXPECTED_RETURN_ANN_PCT":

        mu_12 * 100,

    "ESTIMATED_VOLATILITY_ANN_PCT":

        asset_volatility_12 * 100,

    "ESTIMATION_METHOD":

        "TRAINING_HISTORICAL_ARITHMETIC_MEAN",

    "FORWARD_VALUATION_TARGET_INCLUDED":

        False
})

df_12_covariance_sample = pd.DataFrame(

    sample_covariance_12,

    index=asset_names_12,

    columns=asset_names_12
)

df_12_covariance_shrinkage = pd.DataFrame(

    covariance_12,

    index=asset_names_12,

    columns=asset_names_12
)

df_12_covariance_diagnostics = pd.DataFrame({

    "METRIC": [

        "TRAINING_OBSERVATIONS",

        "ASSETS",

        "LEDOIT_WOLF_SHRINKAGE",

        "SAMPLE_CONDITION_NUMBER",

        "SHRINKAGE_CONDITION_NUMBER",

        "SAMPLE_MINIMUM_EIGENVALUE",

        "SHRINKAGE_MINIMUM_EIGENVALUE"
    ],

    "VALUE": [

        len(df_12_train_returns),

        n_assets_12,

        shrinkage_model_12.shrinkage_,

        np.linalg.cond(sample_covariance_12),

        np.linalg.cond(covariance_12),

        np.linalg.eigvalsh(
            sample_covariance_12
        ).min(),

        np.linalg.eigvalsh(
            covariance_12
        ).min()
    ]
})

print(

    df_12_covariance_diagnostics

    .round(8)

    .to_string(index=False)
)


# ==================================================================
# 10. SECTOR CONSTRAINT MATRIX
# ==================================================================

section_12(
    "ASSET AND SECTOR CONCENTRATION CONSTRAINTS"
)

sector_matrix_12 = np.array([

    [

        float(
            sector_map_12[ticker] == sector
        )

        for ticker in asset_names_12
    ]

    for sector in sector_names_12

], dtype=float)

sector_limits_12 = np.full(

    n_sectors_12,

    MAX_SECTOR_WEIGHT_12
)

bounds_12 = [

    (0.0, MAX_ASSET_WEIGHT_12)

    for _ in asset_names_12
]

constraints_12 = [

    {

        "type": "eq",

        "fun": lambda w: np.sum(w) - 1.0
    },

    {

        "type": "ineq",

        "fun": lambda w:

            sector_limits_12

            - sector_matrix_12 @ w
    }
]

df_12_sector_capacity = pd.DataFrame({

    "SECTOR": sector_names_12,

    "AVAILABLE_ASSETS":

        sector_matrix_12.sum(axis=1).astype(int),

    "SECTOR_LIMIT_PCT":

        sector_limits_12 * 100,

    "EFFECTIVE_SECTOR_CAPACITY_PCT":

        np.minimum(

            sector_matrix_12.sum(axis=1)

            * MAX_ASSET_WEIGHT_12,

            sector_limits_12

        ) * 100
})

print(

    df_12_sector_capacity.to_string(
        index=False
    )
)


# ==================================================================
# 11. CONSTRAINT FEASIBILITY
# ==================================================================

section_12(
    "PORTFOLIO CONSTRAINT FEASIBILITY"
)

feasibility_12 = linprog(

    c=np.zeros(n_assets_12),

    A_ub=sector_matrix_12,

    b_ub=sector_limits_12,

    A_eq=np.ones((1, n_assets_12)),

    b_eq=np.array([1.0]),

    bounds=bounds_12,

    method="highs"
)

if not feasibility_12.success:

    raise RuntimeError(

        "Portfolio constraints are infeasible. "

        "Review asset and sector limits. "

        "No automatic relaxation was performed."
    )

feasible_weights_12 = feasibility_12.x

equal_weights_12 = np.repeat(

    1 / n_assets_12,

    n_assets_12
)


def check_weights_12(weights):

    weights = np.asarray(
        weights,
        dtype=float
    )

    return bool(

        len(weights) == n_assets_12

        and np.isfinite(weights).all()

        and abs(weights.sum() - 1.0)
        <= CONSTRAINT_TOLERANCE_12

        and weights.min()
        >= -CONSTRAINT_TOLERANCE_12

        and weights.max()
        <= MAX_ASSET_WEIGHT_12
        + CONSTRAINT_TOLERANCE_12

        and np.all(

            sector_matrix_12 @ weights

            <= sector_limits_12
            + CONSTRAINT_TOLERANCE_12
        )
    )


if check_weights_12(equal_weights_12):

    initial_weights_12 = equal_weights_12.copy()

else:

    initial_weights_12 = feasible_weights_12.copy()

print("Constraint feasibility: PASSED")
print("Long-only: YES")
print("Leverage: NO")
print("Full investment: YES")
print("Automatic constraint relaxation: NO")


# ==================================================================
# 12. PORTFOLIO OBJECTIVE FUNCTIONS
# ==================================================================

def portfolio_return_12(weights):

    return float(
        weights @ mu_12
    )


def portfolio_variance_12(weights):

    return float(

        weights @ covariance_12 @ weights
    )


def portfolio_volatility_12(weights):

    return np.sqrt(

        max(
            portfolio_variance_12(weights),
            0.0
        )
    )


def portfolio_sharpe_12(weights):

    volatility = portfolio_volatility_12(
        weights
    )

    if volatility <= 1e-12:

        return np.nan

    return (

        portfolio_return_12(weights)

        - risk_free_annual_train_12

    ) / volatility


def objective_min_variance_12(weights):

    return portfolio_variance_12(weights)


def objective_max_sharpe_12(weights):

    value = portfolio_sharpe_12(weights)

    return -value if np.isfinite(value) else 1e6


def objective_max_return_12(weights):

    return -portfolio_return_12(weights)


def objective_risk_parity_12(weights):

    variance = portfolio_variance_12(
        weights
    )

    if variance <= 1e-12:

        return 1e6

    risk_shares = (

        weights

        * (covariance_12 @ weights)

        / variance
    )

    target = np.repeat(

        1 / n_assets_12,

        n_assets_12
    )

    return float(

        np.sum(
            (risk_shares - target) ** 2
        )
    )


def objective_max_diversification_12(weights):

    volatility = portfolio_volatility_12(
        weights
    )

    if volatility <= 1e-12:

        return 1e6

    ratio = (

        weights @ asset_volatility_12

    ) / volatility

    return -float(ratio)


def objective_max_sortino_12(weights):

    # Historical daily excess returns matched
    # to observed daily Selic values.

    portfolio_returns = (

        train_matrix_12 @ weights
    )

    rf = train_rf_12.to_numpy(
        dtype=float
    )

    valid = np.isfinite(rf)

    excess = (

        portfolio_returns[valid]

        - rf[valid]
    )

    downside = np.sqrt(

        np.mean(

            np.minimum(excess, 0.0) ** 2
        )
    )

    if downside <= 1e-12:

        return 1e6

    sortino = (

        excess.mean()

        * np.sqrt(TRADING_DAYS_12)

        / downside
    )

    return -float(sortino)


def objective_equal_sector_12(weights):

    sector_weights = (

        sector_matrix_12 @ weights
    )

    target = np.repeat(

        1 / n_sectors_12,

        n_sectors_12
    )

    sector_error = np.sum(

        (sector_weights - target) ** 2
    )

    # Small secondary penalty favors balanced
    # allocations within sectors.

    asset_error = np.sum(

        (weights - equal_weights_12) ** 2
    )

    return float(

        sector_error + 0.001 * asset_error
    )


# ==================================================================
# 13. OPTIMIZATION ENGINE
# ==================================================================

section_12(
    "PORTFOLIO OPTIMIZATION ENGINE"
)

portfolio_weights_12 = {}

optimization_records_12 = []


def register_portfolio_12(

    strategy,

    weights,

    success,

    message,

    objective_value=np.nan,

    iterations=np.nan,

    solver="REFERENCE",

    constraints_required=True
):

    weights = np.asarray(
        weights,
        dtype=float
    )

    feasible = check_weights_12(weights)

    basic_valid = bool(

        np.isfinite(weights).all()

        and abs(weights.sum() - 1)
        <= CONSTRAINT_TOLERANCE_12

        and weights.min()
        >= -CONSTRAINT_TOLERANCE_12
    )

    accepted = bool(

        success

        and basic_valid

        and (
            feasible
            or not constraints_required
        )
    )

    optimization_records_12.append({

        "STRATEGY": strategy,

        "SOLVER": solver,

        "SOLVER_SUCCESS": bool(success),

        "CONSTRAINTS_REQUIRED":
            constraints_required,

        "CONSTRAINTS_SATISFIED":
            feasible,

        "ACCEPTED": accepted,

        "OBJECTIVE_VALUE":
            objective_value,

        "ITERATIONS": iterations,

        "MESSAGE": str(message)
    })

    if accepted:

        portfolio_weights_12[strategy] = (
            weights.copy()
        )

        print(

            f"{strategy:<30}",

            "ACCEPTED"
        )

    else:

        ERRORS_12.append({

            "STRATEGY": strategy,

            "ERROR": str(message)
        })

        print(

            f"{strategy:<30}",

            "REJECTED"
        )


def optimize_slsqp_12(

    strategy,

    objective,

    extra_constraints=None
):

    active_constraints = list(
        constraints_12
    )

    if extra_constraints is not None:

        active_constraints.extend(
            extra_constraints
        )

    starting_points = [

        initial_weights_12,

        feasible_weights_12
    ]

    valid_results = []

    for starting_point in starting_points:

        result = minimize(

            objective,

            x0=starting_point.copy(),

            method="SLSQP",

            bounds=bounds_12,

            constraints=active_constraints,

            options={

                "maxiter": MAX_ITERATIONS_12,

                "ftol": OPTIMIZATION_TOLERANCE_12,

                "disp": False
            }
        )

        if (

            result.success

            and check_weights_12(result.x)

            and np.isfinite(result.fun)
        ):

            valid_results.append(result)

    if not valid_results:

        optimization_records_12.append({

            "STRATEGY": strategy,

            "SOLVER": "SLSQP",

            "SOLVER_SUCCESS": False,

            "CONSTRAINTS_REQUIRED": True,

            "CONSTRAINTS_SATISFIED": False,

            "ACCEPTED": False,

            "OBJECTIVE_VALUE": np.nan,

            "ITERATIONS": np.nan,

            "MESSAGE":

                "No successful feasible solution"
        })

        ERRORS_12.append({

            "STRATEGY": strategy,

            "ERROR":

                "No successful feasible solution"
        })

        print(strategy, "REJECTED")

        return None

    best = min(

        valid_results,

        key=lambda result: result.fun
    )

    register_portfolio_12(

        strategy=strategy,

        weights=best.x,

        success=best.success,

        message=best.message,

        objective_value=best.fun,

        iterations=best.nit,

        solver="SLSQP"
    )

    return best


# ==================================================================
# 14. STRATEGY 01 - EQUAL WEIGHT
# ==================================================================

register_portfolio_12(

    strategy="EQUAL_WEIGHT",

    weights=equal_weights_12,

    success=True,

    message="Unoptimized reference portfolio",

    constraints_required=False
)


# ==================================================================
# 15. STRATEGY 02 - GLOBAL MINIMUM VARIANCE
# ==================================================================

minimum_variance_result_12 = optimize_slsqp_12(

    "MINIMUM_VARIANCE",

    objective_min_variance_12
)


# ==================================================================
# 16. STRATEGY 03 - MAXIMUM SHARPE
# ==================================================================

maximum_sharpe_result_12 = optimize_slsqp_12(

    "MAXIMUM_SHARPE",

    objective_max_sharpe_12
)


# ==================================================================
# 17. STRATEGY 04 - RISK PARITY
# ==================================================================

risk_parity_result_12 = optimize_slsqp_12(

    "RISK_PARITY",

    objective_risk_parity_12
)


# ==================================================================
# 18. STRATEGY 05 - MINIMUM CVAR
# ==================================================================

section_12(
    "MINIMUM CONDITIONAL VALUE AT RISK"
)

# Rockafellar-Uryasev linear programming formulation.
#
# Variables:
#
# w = portfolio weights
# alpha = VaR auxiliary threshold
# u = nonnegative scenario excess losses
#
# Objective:
#
# alpha + sum(u) / [(1-confidence) * N]
#
# Historical training returns are the scenario inputs.

n_scenarios_12 = len(train_matrix_12)

n_variables_12 = (

    n_assets_12

    + 1

    + n_scenarios_12
)

c_cvar_12 = np.zeros(
    n_variables_12
)

c_cvar_12[n_assets_12] = 1.0

c_cvar_12[n_assets_12 + 1:] = (

    1.0

    /

    (

        (1 - OPTIMIZATION_CVAR_CONFIDENCE_12)

        * n_scenarios_12
    )
)

scenario_constraints_12 = np.column_stack([

    -train_matrix_12,

    -np.ones(n_scenarios_12),

    -np.eye(n_scenarios_12)
])

sector_constraints_cvar_12 = np.column_stack([

    sector_matrix_12,

    np.zeros((n_sectors_12, 1)),

    np.zeros((n_sectors_12, n_scenarios_12))
])

A_ub_cvar_12 = np.vstack([

    scenario_constraints_12,

    sector_constraints_cvar_12
])

b_ub_cvar_12 = np.concatenate([

    np.zeros(n_scenarios_12),

    sector_limits_12
])

A_eq_cvar_12 = np.zeros(

    (1, n_variables_12)
)

A_eq_cvar_12[0, :n_assets_12] = 1.0

bounds_cvar_12 = (

    bounds_12

    + [(None, None)]

    + [(0, None)] * n_scenarios_12
)

cvar_result_12 = linprog(

    c=c_cvar_12,

    A_ub=A_ub_cvar_12,

    b_ub=b_ub_cvar_12,

    A_eq=A_eq_cvar_12,

    b_eq=np.array([1.0]),

    bounds=bounds_cvar_12,

    method="highs"
)

if cvar_result_12.success:

    register_portfolio_12(

        strategy="MINIMUM_CVAR",

        weights=cvar_result_12.x[:n_assets_12],

        success=True,

        message=cvar_result_12.message,

        objective_value=cvar_result_12.fun,

        iterations=cvar_result_12.nit,

        solver="LINEAR_PROGRAMMING_HIGHS"
    )

else:

    optimization_records_12.append({

        "STRATEGY": "MINIMUM_CVAR",

        "SOLVER": "LINEAR_PROGRAMMING_HIGHS",

        "SOLVER_SUCCESS": False,

        "CONSTRAINTS_REQUIRED": True,

        "CONSTRAINTS_SATISFIED": False,

        "ACCEPTED": False,

        "OBJECTIVE_VALUE": np.nan,

        "ITERATIONS": cvar_result_12.nit,

        "MESSAGE": cvar_result_12.message
    })

    ERRORS_12.append({

        "STRATEGY": "MINIMUM_CVAR",

        "ERROR": cvar_result_12.message
    })


# ==================================================================
# 19. STRATEGY 06 - MAXIMUM DIVERSIFICATION
# ==================================================================

maximum_diversification_result_12 = (

    optimize_slsqp_12(

        "MAXIMUM_DIVERSIFICATION",

        objective_max_diversification_12
    )
)


# ==================================================================
# 20. STRATEGY 07 - MAXIMUM SORTINO
# ==================================================================

maximum_sortino_result_12 = optimize_slsqp_12(

    "MAXIMUM_SORTINO",

    objective_max_sortino_12
)


# ==================================================================
# 21. STRATEGY 08 - EQUAL SECTOR ALLOCATION
# ==================================================================

equal_sector_result_12 = optimize_slsqp_12(

    "EQUAL_SECTOR",

    objective_equal_sector_12
)


# ==================================================================
# 22. STRATEGY 09 - MAXIMUM EXPECTED RETURN
# ==================================================================

maximum_return_result_12 = linprog(

    c=-mu_12,

    A_ub=sector_matrix_12,

    b_ub=sector_limits_12,

    A_eq=np.ones((1, n_assets_12)),

    b_eq=np.array([1.0]),

    bounds=bounds_12,

    method="highs"
)

if maximum_return_result_12.success:

    register_portfolio_12(

        strategy="MAXIMUM_RETURN",

        weights=maximum_return_result_12.x,

        success=True,

        message=maximum_return_result_12.message,

        objective_value=maximum_return_result_12.fun,

        iterations=maximum_return_result_12.nit,

        solver="LINEAR_PROGRAMMING_HIGHS"
    )

else:

    optimization_records_12.append({

        "STRATEGY": "MAXIMUM_RETURN",

        "SOLVER": "LINEAR_PROGRAMMING_HIGHS",

        "SOLVER_SUCCESS": False,

        "CONSTRAINTS_REQUIRED": True,

        "CONSTRAINTS_SATISFIED": False,

        "ACCEPTED": False,

        "OBJECTIVE_VALUE": np.nan,

        "ITERATIONS": maximum_return_result_12.nit,

        "MESSAGE": maximum_return_result_12.message
    })

    ERRORS_12.append({

        "STRATEGY": "MAXIMUM_RETURN",

        "ERROR": maximum_return_result_12.message
    })

df_12_optimization_status = pd.DataFrame(

    optimization_records_12
)

print(

    "Accepted portfolio strategies:",

    len(portfolio_weights_12)
)


# ==================================================================
# 23. MARKOWITZ EFFICIENT FRONTIER
# ==================================================================

section_12(
    "MARKOWITZ EFFICIENT FRONTIER"
)

frontier_records_12 = []
frontier_weights_records_12 = []

if (

    "MINIMUM_VARIANCE" in portfolio_weights_12

    and

    "MAXIMUM_RETURN" in portfolio_weights_12
):

    frontier_min_return_12 = portfolio_return_12(

        portfolio_weights_12["MINIMUM_VARIANCE"]
    )

    frontier_max_return_12 = portfolio_return_12(

        portfolio_weights_12["MAXIMUM_RETURN"]
    )

    frontier_targets_12 = np.linspace(

        frontier_min_return_12,

        frontier_max_return_12,

        FRONTIER_POINTS_12
    )

    previous_weights_12 = (

        portfolio_weights_12["MINIMUM_VARIANCE"]

        .copy()
    )

    for point, target in enumerate(

        frontier_targets_12,

        start=1
    ):

        target_constraint = {

            "type": "eq",

            "fun": lambda w, t=target:

                portfolio_return_12(w) - t
        }

        result = minimize(

            objective_min_variance_12,

            x0=previous_weights_12,

            method="SLSQP",

            bounds=bounds_12,

            constraints=(

                constraints_12

                + [target_constraint]
            ),

            options={

                "maxiter": MAX_ITERATIONS_12,

                "ftol": OPTIMIZATION_TOLERANCE_12,

                "disp": False
            }
        )

        accepted = bool(

            result.success

            and check_weights_12(result.x)

            and abs(

                portfolio_return_12(result.x)

                - target

            ) <= CONSTRAINT_TOLERANCE_12
        )

        if accepted:

            weights = result.x

            previous_weights_12 = weights.copy()

            frontier_records_12.append({

                "FRONTIER_POINT": point,

                "TARGET_RETURN_PCT":
                    target * 100,

                "EXPECTED_RETURN_PCT":

                    portfolio_return_12(weights)
                    * 100,

                "VOLATILITY_PCT":

                    portfolio_volatility_12(weights)
                    * 100,

                "SHARPE_RATIO":

                    portfolio_sharpe_12(weights),

                "OPTIMIZATION_SUCCESS": True
            })

            for ticker, weight in zip(

                asset_names_12,

                weights
            ):

                frontier_weights_records_12.append({

                    "FRONTIER_POINT": point,

                    "TICKER": ticker,

                    "WEIGHT": weight,

                    "WEIGHT_PCT": weight * 100
                })

        else:

            WARNINGS_12.append({

                "COMPONENT": "EFFICIENT_FRONTIER",

                "WARNING":

                    f"Frontier point {point} rejected: "

                    f"{result.message}"
            })

df_12_efficient_frontier = pd.DataFrame(

    frontier_records_12,

    columns=[

        "FRONTIER_POINT",

        "TARGET_RETURN_PCT",

        "EXPECTED_RETURN_PCT",

        "VOLATILITY_PCT",

        "SHARPE_RATIO",

        "OPTIMIZATION_SUCCESS"
    ]
)

df_12_frontier_weights = pd.DataFrame(

    frontier_weights_records_12,

    columns=[

        "FRONTIER_POINT",

        "TICKER",

        "WEIGHT",

        "WEIGHT_PCT"
    ]
)

print(

    "Efficient frontier points:",

    len(df_12_efficient_frontier)
)


# ==================================================================
# 24. PORTFOLIO WEIGHT CONSOLIDATION
# ==================================================================

section_12(
    "PORTFOLIO ASSET ALLOCATION"
)

weight_records_12 = []

for strategy, weights in portfolio_weights_12.items():

    for ticker, weight in zip(

        asset_names_12,

        weights
    ):

        weight_records_12.append({

            "STRATEGY": strategy,

            "TICKER": ticker,

            "COMPANY": company_map_12[ticker],

            "SECTOR": sector_map_12[ticker],

            "WEIGHT": weight,

            "WEIGHT_PCT": weight * 100,

            "INITIAL_CAPITAL_BRL":

                INITIAL_CAPITAL_12 * weight,

            "ACTIVE_POSITION":

                weight > 1e-6,

            "ESTIMATION_END_DATE":

                train_end_12
        })

df_12_portfolio_weights = pd.DataFrame(

    weight_records_12
)

df_12_weight_matrix = (

    df_12_portfolio_weights.pivot(

        index="TICKER",

        columns="STRATEGY",

        values="WEIGHT_PCT"
    )

    .reindex(asset_names_12)
)

df_12_sector_weights = (

    df_12_portfolio_weights.groupby(

        ["STRATEGY", "SECTOR"],

        as_index=False

    ).agg(

        SECTOR_WEIGHT=("WEIGHT", "sum"),

        SECTOR_WEIGHT_PCT=("WEIGHT_PCT", "sum"),

        CAPITAL_BRL=("INITIAL_CAPITAL_BRL", "sum"),

        ACTIVE_ASSETS=("ACTIVE_POSITION", "sum")
    )
)

df_12_sector_weight_matrix = (

    df_12_sector_weights.pivot(

        index="SECTOR",

        columns="STRATEGY",

        values="SECTOR_WEIGHT_PCT"
    )

    .reindex(sector_names_12)
)

print(

    df_12_weight_matrix

    .round(2)

    .to_string()
)


# ==================================================================
# 25. TRAINING PORTFOLIO METRICS
# ==================================================================

section_12(
    "TRAINING PORTFOLIO METRICS"
)

training_records_12 = []

for strategy, weights in portfolio_weights_12.items():

    expected_return = portfolio_return_12(
        weights
    )

    volatility = portfolio_volatility_12(
        weights
    )

    variance = portfolio_variance_12(
        weights
    )

    portfolio_returns = train_matrix_12 @ weights

    var95, es95 = historical_var_es_12(

        portfolio_returns,

        0.95
    )

    var99, es99 = historical_var_es_12(

        portfolio_returns,

        0.99
    )

    diversification_ratio = safe_ratio_12(

        weights @ asset_volatility_12,

        volatility
    )

    hhi = np.sum(weights ** 2)

    sector_weights = sector_matrix_12 @ weights

    sector_hhi = np.sum(sector_weights ** 2)

    if variance > 1e-12:

        risk_shares = (

            weights

            * (covariance_12 @ weights)

            / variance
        )

        risk_parity_rmse = np.sqrt(

            np.mean(

                (

                    risk_shares

                    - 1 / n_assets_12

                ) ** 2
            )
        )

    else:

        risk_parity_rmse = np.nan

    training_records_12.append({

        "STRATEGY": strategy,

        "EXPECTED_RETURN_ANN_PCT":

            expected_return * 100,

        "ESTIMATED_VOLATILITY_ANN_PCT":

            volatility * 100,

        "ESTIMATED_SHARPE_RATIO":

            portfolio_sharpe_12(weights),

        "TRAINING_VAR_95_PCT":

            var95 * 100,

        "TRAINING_CVAR_95_PCT":

            es95 * 100,

        "TRAINING_VAR_99_PCT":

            var99 * 100,

        "TRAINING_CVAR_99_PCT":

            es99 * 100,

        "DIVERSIFICATION_RATIO":

            diversification_ratio,

        "ASSET_HHI": hhi,

        "SECTOR_HHI": sector_hhi,

        "EFFECTIVE_NUMBER_OF_ASSETS":

            safe_ratio_12(1, hhi),

        "EFFECTIVE_NUMBER_OF_SECTORS":

            safe_ratio_12(1, sector_hhi),

        "ACTIVE_ASSETS":

            int(np.sum(weights > 1e-6)),

        "ACTIVE_SECTORS":

            int(np.sum(sector_weights > 1e-6)),

        "MAXIMUM_ASSET_WEIGHT_PCT":

            weights.max() * 100,

        "MAXIMUM_SECTOR_WEIGHT_PCT":

            sector_weights.max() * 100,

        "RISK_PARITY_RMSE":

            risk_parity_rmse,

        "CONSTRAINTS_SATISFIED":

            check_weights_12(weights),

        "ESTIMATION_SAMPLE":

            "TRAIN_ONLY",

        "EXPECTED_RETURN_SOURCE":

            "HISTORICAL_MEAN_NOT_DCF_TARGET"
    })

df_12_training_metrics = pd.DataFrame(

    training_records_12
)

print(

    df_12_training_metrics[

        [

            "STRATEGY",

            "EXPECTED_RETURN_ANN_PCT",

            "ESTIMATED_VOLATILITY_ANN_PCT",

            "ESTIMATED_SHARPE_RATIO",

            "ACTIVE_ASSETS",

            "ACTIVE_SECTORS"
        ]

    ].round(3).to_string(index=False)
)


# ==================================================================
# 26. OUT-OF-SAMPLE PORTFOLIO SIMULATION
# ==================================================================

section_12(
    "OUT-OF-SAMPLE PORTFOLIO SIMULATION"
)

# Portfolio weights are estimated exclusively from
# the training sample and remain fixed targets.
#
# The gross strategy assumes daily rebalancing.
#
# Transaction cost sensitivity is evaluated separately.
#
# No test observations are used to optimize weights.

df_12_test_portfolio_returns = pd.DataFrame(

    {

        strategy:

            test_matrix_12 @ weights

        for strategy, weights

        in portfolio_weights_12.items()
    },

    index=df_12_test_returns.index
)

df_12_test_portfolio_returns["IBOVESPA"] = (

    benchmark_returns_12.reindex(

        df_12_test_returns.index
    )
)

df_12_test_wealth = (

    1 + df_12_test_portfolio_returns

).cumprod()

df_12_test_capital = (

    df_12_test_wealth

    * INITIAL_CAPITAL_12
)

df_12_test_drawdown = (

    df_12_test_wealth

    /

    df_12_test_wealth.cummax().clip(
        lower=1.0
    )

    - 1
)

print(

    "Out-of-sample portfolio return panel:",

    df_12_test_portfolio_returns.shape
)

print(

    "Out-of-sample start:",

    test_start_12
)

print(

    "Out-of-sample end:",

    test_end_12
)


# ==================================================================
# 27. OUT-OF-SAMPLE PERFORMANCE METRICS
# ==================================================================

section_12(
    "OUT-OF-SAMPLE RISK AND PERFORMANCE"
)

performance_records_12 = []

benchmark_test_12 = (

    df_12_test_portfolio_returns["IBOVESPA"]
)

for strategy in df_12_test_portfolio_returns.columns:

    returns = (

        df_12_test_portfolio_returns[strategy]

        .dropna()
    )

    n = len(returns)

    wealth = (1 + returns).cumprod()

    cumulative_return = wealth.iloc[-1] - 1

    cagr = (

        wealth.iloc[-1]

        ** (TRADING_DAYS_12 / n)

        - 1
    )

    annualized_return = (

        returns.mean()

        * TRADING_DAYS_12
    )

    annualized_volatility = (

        returns.std(ddof=1)

        * np.sqrt(TRADING_DAYS_12)
    )

    max_drawdown = drawdown_12(

        returns

    ).min()

    aligned_rf = pd.concat(

        [

            returns.rename("RETURN"),

            test_rf_12.rename("RF")
        ],

        axis=1

    ).dropna()

    sharpe = np.nan
    sortino = np.nan
    downside_deviation = np.nan

    if len(aligned_rf) >= 30:

        excess = (

            aligned_rf["RETURN"]

            - aligned_rf["RF"]
        )

        sharpe = safe_ratio_12(

            excess.mean()

            * np.sqrt(TRADING_DAYS_12),

            excess.std(ddof=1)
        )

        downside_deviation = np.sqrt(

            np.mean(

                np.minimum(excess, 0.0) ** 2
            )
        )

        sortino = safe_ratio_12(

            excess.mean()

            * np.sqrt(TRADING_DAYS_12),

            downside_deviation
        )

    aligned_market = pd.concat(

        [

            returns.rename("PORTFOLIO"),

            benchmark_test_12.rename("MARKET")
        ],

        axis=1

    ).dropna()

    active_returns = (

        aligned_market["PORTFOLIO"]

        - aligned_market["MARKET"]
    )

    tracking_error = (

        active_returns.std(ddof=1)

        * np.sqrt(TRADING_DAYS_12)
    )

    information_ratio = safe_ratio_12(

        active_returns.mean()

        * TRADING_DAYS_12,

        tracking_error
    )

    market_variance = (

        aligned_market["MARKET"].var(ddof=1)
    )

    beta = safe_ratio_12(

        aligned_market["PORTFOLIO"].cov(

            aligned_market["MARKET"]
        ),

        market_variance
    )

    var95, es95 = historical_var_es_12(

        returns,

        0.95
    )

    var99, es99 = historical_var_es_12(

        returns,

        0.99
    )

    performance_records_12.append({

        "STRATEGY": strategy,

        "OBSERVATIONS": n,

        "START_DATE": returns.index.min(),

        "END_DATE": returns.index.max(),

        "INITIAL_CAPITAL_BRL":

            INITIAL_CAPITAL_12,

        "FINAL_CAPITAL_BRL":

            INITIAL_CAPITAL_12
            * wealth.iloc[-1],

        "CUMULATIVE_RETURN_PCT":

            cumulative_return * 100,

        "CAGR_PCT":

            cagr * 100,

        "ANNUALIZED_ARITHMETIC_RETURN_PCT":

            annualized_return * 100,

        "ANNUALIZED_VOLATILITY_PCT":

            annualized_volatility * 100,

        "MAX_DRAWDOWN_PCT":

            max_drawdown * 100,

        "SHARPE_RATIO": sharpe,

        "SORTINO_RATIO": sortino,

        "CALMAR_RATIO":

            safe_ratio_12(

                cagr,

                abs(max_drawdown)
            ),

        "DOWNSIDE_DEVIATION_ANN_PCT":

            downside_deviation

            * np.sqrt(TRADING_DAYS_12)

            * 100,

        "TRACKING_ERROR_PCT":

            tracking_error * 100,

        "INFORMATION_RATIO":

            information_ratio,

        "MARKET_BETA": beta,

        "VAR_95_PCT": var95 * 100,

        "CVAR_95_PCT": es95 * 100,

        "VAR_99_PCT": var99 * 100,

        "CVAR_99_PCT": es99 * 100,

        "EXPECTED_TAIL_COUNT_99":

            n * 0.01,

        "TAIL_SAMPLE_STATUS_99":

            "LIMITED_TAIL_SAMPLE"

            if n * 0.01 < 30

            else "BASIC_THRESHOLD_MET",

        "POSITIVE_SESSIONS_PCT":

            returns.gt(0).mean() * 100,

        "RISK_FREE_MATCHED_OBSERVATIONS":

            len(aligned_rf),

        "TRANSACTION_COSTS_INCLUDED":

            False,

        "EVALUATION_TYPE":

            "CHRONOLOGICAL_HOLDOUT",

        "PRODUCTION_READY":

            False
    })

df_12_test_performance = pd.DataFrame(

    performance_records_12
)

print(

    df_12_test_performance[

        [

            "STRATEGY",

            "CUMULATIVE_RETURN_PCT",

            "CAGR_PCT",

            "ANNUALIZED_VOLATILITY_PCT",

            "SHARPE_RATIO",

            "MAX_DRAWDOWN_PCT"
        ]

    ].round(3).to_string(index=False)
)


# ==================================================================
# 28. PORTFOLIO RISK CONTRIBUTION
# ==================================================================

section_12(
    "PORTFOLIO MARGINAL AND COMPONENT RISK"
)

risk_contribution_records_12 = []

for strategy, weights in portfolio_weights_12.items():

    volatility = portfolio_volatility_12(
        weights
    )

    if volatility <= 1e-12:

        continue

    marginal_risk = (

        covariance_12 @ weights

        / volatility
    )

    component_risk = (

        weights * marginal_risk
    )

    percentage_risk = (

        component_risk

        / volatility

        * 100
    )

    for position, ticker in enumerate(

        asset_names_12
    ):

        risk_contribution_records_12.append({

            "STRATEGY": strategy,

            "TICKER": ticker,

            "COMPANY": company_map_12[ticker],

            "SECTOR": sector_map_12[ticker],

            "WEIGHT_PCT":

                weights[position] * 100,

            "MARGINAL_VOLATILITY_PCT":

                marginal_risk[position] * 100,

            "COMPONENT_VOLATILITY_PCT":

                component_risk[position] * 100,

            "RISK_CONTRIBUTION_PCT":

                percentage_risk[position],

            "COVARIANCE_ESTIMATOR":

                "LEDOIT_WOLF_TRAINING"
        })

df_12_risk_contribution = pd.DataFrame(

    risk_contribution_records_12
)

df_12_sector_risk_contribution = (

    df_12_risk_contribution.groupby(

        ["STRATEGY", "SECTOR"],

        as_index=False

    ).agg(

        WEIGHT_PCT=("WEIGHT_PCT", "sum"),

        RISK_CONTRIBUTION_PCT=(

            "RISK_CONTRIBUTION_PCT",

            "sum"
        ),

        COMPONENT_VOLATILITY_PCT=(

            "COMPONENT_VOLATILITY_PCT",

            "sum"
        )
    )
)


# ==================================================================
# 29. DAILY REBALANCING AND TRANSACTION COSTS
# ==================================================================

section_12(
    "TRANSACTION COST SENSITIVITY"
)

# The transaction cost model uses:
#
# Gross traded notional = sum(abs(target - drifted weights))
#
# Trading costs are charged on both purchases and sales.
#
# Initial deployment from cash is also charged.
#
# No final liquidation is assumed.
#
# Taxes, bid-ask spread variation and market impact
# are not explicitly modeled.

cost_records_12 = []
turnover_records_12 = []
net_return_records_12 = []

for strategy, target_weights in portfolio_weights_12.items():

    gross_returns = (

        test_matrix_12 @ target_weights
    )

    turnover = np.zeros(

        len(test_matrix_12)
    )

    # Initial investment from cash.

    turnover[0] = 1.0

    for day in range(1, len(test_matrix_12)):

        previous_asset_returns = (

            test_matrix_12[day - 1]
        )

        previous_portfolio_return = (

            gross_returns[day - 1]
        )

        drifted_weights = (

            target_weights

            * (1 + previous_asset_returns)

            / (1 + previous_portfolio_return)
        )

        turnover[day] = np.abs(

            target_weights

            - drifted_weights

        ).sum()

    for date, daily_turnover in zip(

        df_12_test_returns.index,

        turnover
    ):

        turnover_records_12.append({

            "DATE": date,

            "STRATEGY": strategy,

            "GROSS_TRADED_NOTIONAL_RATIO":

                daily_turnover,

            "GROSS_TRADED_NOTIONAL_PCT":

                daily_turnover * 100
        })

    for cost_bps in TRANSACTION_COST_BPS_12:

        cost_rate = cost_bps / 10000

        daily_cost = turnover * cost_rate

        net_returns = (

            (1 - daily_cost)

            * (1 + gross_returns)

            - 1
        )

        gross_wealth = np.prod(

            1 + gross_returns
        )

        net_wealth = np.prod(

            1 + net_returns
        )

        net_cagr = (

            net_wealth

            ** (

                TRADING_DAYS_12

                / len(net_returns)
            )

            - 1
        )

        cost_records_12.append({

            "STRATEGY": strategy,

            "TRANSACTION_COST_BPS":

                cost_bps,

            "TOTAL_GROSS_TURNOVER_PCT":

                turnover.sum() * 100,

            "MEAN_DAILY_GROSS_TURNOVER_PCT":

                turnover.mean() * 100,

            "GROSS_FINAL_CAPITAL_BRL":

                gross_wealth
                * INITIAL_CAPITAL_12,

            "NET_FINAL_CAPITAL_BRL":

                net_wealth
                * INITIAL_CAPITAL_12,

            "GROSS_CUMULATIVE_RETURN_PCT":

                (gross_wealth - 1) * 100,

            "NET_CUMULATIVE_RETURN_PCT":

                (net_wealth - 1) * 100,

            "NET_CAGR_PCT":

                net_cagr * 100,

            "TERMINAL_WEALTH_DRAG_BRL":

                (

                    gross_wealth

                    - net_wealth

                ) * INITIAL_CAPITAL_12,

            "REBALANCING_FREQUENCY":

                "DAILY",

            "INITIAL_DEPLOYMENT_COST_INCLUDED":

                True,

            "FINAL_LIQUIDATION_COST_INCLUDED":

                False,

            "TAXES_INCLUDED":

                False,

            "MARKET_IMPACT_INCLUDED":

                False
        })

        for date, net_return in zip(

            df_12_test_returns.index,

            net_returns
        ):

            net_return_records_12.append({

                "DATE": date,

                "STRATEGY": strategy,

                "TRANSACTION_COST_BPS":

                    cost_bps,

                "NET_RETURN": net_return
            })

df_12_transaction_costs = pd.DataFrame(

    cost_records_12
)

df_12_turnover = pd.DataFrame(

    turnover_records_12
)

df_12_net_returns = pd.DataFrame(

    net_return_records_12
)

print(

    df_12_transaction_costs.loc[

        df_12_transaction_costs[

            "TRANSACTION_COST_BPS"

        ].eq(10),

        [

            "STRATEGY",

            "GROSS_FINAL_CAPITAL_BRL",

            "NET_FINAL_CAPITAL_BRL",

            "TERMINAL_WEALTH_DRAG_BRL"
        ]

    ].round(2).to_string(index=False)
)


# ==================================================================
# 30. CONSOLIDATED PORTFOLIO COMPARISON
# ==================================================================

section_12(
    "CONSOLIDATED PORTFOLIO COMPARISON"
)

df_12_portfolio_comparison = (

    df_12_training_metrics.merge(

        df_12_test_performance,

        on="STRATEGY",

        how="left",

        validate="one_to_one"
    )
)

cost_base_12 = (

    df_12_transaction_costs.loc[

        df_12_transaction_costs[

            "TRANSACTION_COST_BPS"

        ].eq(10),

        [

            "STRATEGY",

            "NET_FINAL_CAPITAL_BRL",

            "NET_CUMULATIVE_RETURN_PCT",

            "NET_CAGR_PCT",

            "TERMINAL_WEALTH_DRAG_BRL"
        ]

    ].copy()
)

df_12_portfolio_comparison = (

    df_12_portfolio_comparison.merge(

        cost_base_12,

        on="STRATEGY",

        how="left",

        validate="one_to_one"
    )
)

df_12_portfolio_comparison["TEST_SHARPE_RANK"] = (

    df_12_portfolio_comparison["SHARPE_RATIO"]

    .rank(

        ascending=False,

        method="min"
    )
)

df_12_portfolio_comparison["TEST_RETURN_RANK"] = (

    df_12_portfolio_comparison["CUMULATIVE_RETURN_PCT"]

    .rank(

        ascending=False,

        method="min"
    )
)

df_12_portfolio_comparison["TEST_CVAR_RANK"] = (

    df_12_portfolio_comparison["CVAR_95_PCT"]

    .rank(

        ascending=True,

        method="min"
    )
)

df_12_portfolio_comparison["TEST_NET_RETURN_RANK"] = (

    df_12_portfolio_comparison["NET_CUMULATIVE_RETURN_PCT"]

    .rank(

        ascending=False,

        method="min"
    )
)

df_12_portfolio_comparison["RANKING_STATUS"] = (

    "RETROSPECTIVE_HOLDOUT_COMPARISON"

)

df_12_portfolio_comparison["INVESTMENT_RECOMMENDATION"] = (

    False
)

df_12_portfolio_comparison = (

    df_12_portfolio_comparison.sort_values(

        "TEST_SHARPE_RANK"
    )
)

print(

    df_12_portfolio_comparison[

        [

            "STRATEGY",

            "TEST_SHARPE_RANK",

            "TEST_RETURN_RANK",

            "TEST_CVAR_RANK",

            "TEST_NET_RETURN_RANK"
        ]

    ].to_string(index=False)
)


# ==================================================================
# 31. CROSS-STRATEGY ASSET ALLOCATION SUMMARY
# ==================================================================

section_12(
    "CROSS-STRATEGY ASSET ALLOCATION SUMMARY"
)

# This summary measures how frequently assets receive
# allocations across the different quantitative models.
#
# It is not a fundamental valuation or price target ranking.

optimized_weights_only_12 = (

    df_12_portfolio_weights.loc[

        df_12_portfolio_weights["STRATEGY"].ne(

            "EQUAL_WEIGHT"
        )
    ].copy()
)

df_12_asset_allocation_summary = (

    optimized_weights_only_12.groupby(

        [

            "TICKER",

            "COMPANY",

            "SECTOR"
        ],

        as_index=False

    ).agg(

        STRATEGIES_EVALUATED=(

            "STRATEGY",

            "nunique"
        ),

        STRATEGIES_WITH_ALLOCATION=(

            "ACTIVE_POSITION",

            "sum"
        ),

        MEAN_WEIGHT_PCT=(

            "WEIGHT_PCT",

            "mean"
        ),

        MEDIAN_WEIGHT_PCT=(

            "WEIGHT_PCT",

            "median"
        ),

        MAXIMUM_WEIGHT_PCT=(

            "WEIGHT_PCT",

            "max"
        )
    )
)

df_12_asset_allocation_summary[

    "ALLOCATION_FREQUENCY_PCT"

] = (

    df_12_asset_allocation_summary[

        "STRATEGIES_WITH_ALLOCATION"
    ]

    /

    df_12_asset_allocation_summary[

        "STRATEGIES_EVALUATED"
    ]

    * 100
)

df_12_asset_allocation_summary[

    "INTERPRETATION"

] = (

    "QUANTITATIVE_ALLOCATION_NOT_PRICE_TARGET"
)

df_12_asset_allocation_summary = (

    df_12_asset_allocation_summary.sort_values(

        "MEAN_WEIGHT_PCT",

        ascending=False
    )
)

print(

    df_12_asset_allocation_summary[

        [

            "TICKER",

            "SECTOR",

            "STRATEGIES_WITH_ALLOCATION",

            "MEAN_WEIGHT_PCT",

            "MAXIMUM_WEIGHT_PCT"
        ]

    ].round(3).to_string(index=False)
)


# ==================================================================
# 32. VALIDATION ENGINE
# ==================================================================

section_12(
    "PORTFOLIO VALIDATION ENGINE"
)

validate_12(

    "Chronological training precedes testing",

    [train_end_12 < test_start_12]
)

validate_12(

    "Training and testing dates do not overlap",

    [

        len(

            df_12_train_returns.index.intersection(

                df_12_test_returns.index
            )

        ) == 0
    ]
)

validate_12(

    "Minimum training sample",

    [

        len(df_12_train_returns)

        >= MIN_TRAIN_OBSERVATIONS_12
    ]
)

validate_12(

    "Minimum testing sample",

    [

        len(df_12_test_returns)

        >= MIN_TEST_OBSERVATIONS_12
    ]
)

validate_12(

    "All portfolio weights sum to one",

    [

        np.isclose(

            weights.sum(),

            1.0,

            atol=CONSTRAINT_TOLERANCE_12
        )

        for weights in portfolio_weights_12.values()
    ]
)

validate_12(

    "All portfolios are long-only",

    [

        weights.min()

        >= -CONSTRAINT_TOLERANCE_12

        for weights in portfolio_weights_12.values()
    ]
)

validate_12(

    "Optimized portfolios satisfy concentration constraints",

    [

        check_weights_12(weights)

        for strategy, weights

        in portfolio_weights_12.items()

        if strategy != "EQUAL_WEIGHT"
    ]
)

validate_12(

    "Unique portfolio asset allocations",

    [

        not df_12_portfolio_weights.duplicated(

            ["STRATEGY", "TICKER"]

        ).any()
    ]
)

validate_12(

    "Shrinkage covariance symmetry",

    [

        np.allclose(

            covariance_12,

            covariance_12.T,

            atol=1e-10
        )
    ]
)

validate_12(

    "Shrinkage covariance positive semidefinite",

    [

        np.linalg.eigvalsh(

            covariance_12

        ).min() >= -1e-10
    ]
)

validate_12(

    "Nonnegative estimated portfolio volatility",

    df_12_training_metrics[

        "ESTIMATED_VOLATILITY_ANN_PCT"

    ].ge(0)
)

validate_12(

    "Training CVaR 95 greater than or equal to VaR",

    df_12_training_metrics[

        "TRAINING_CVAR_95_PCT"

    ].ge(

        df_12_training_metrics[

            "TRAINING_VAR_95_PCT"
        ]

        - 1e-8
    )
)

validate_12(

    "Test CVaR 95 greater than or equal to VaR",

    df_12_test_performance[

        "CVAR_95_PCT"

    ].ge(

        df_12_test_performance[

            "VAR_95_PCT"
        ]

        - 1e-8
    )
)

validate_12(

    "Test CVaR 99 greater than or equal to VaR",

    df_12_test_performance[

        "CVAR_99_PCT"

    ].ge(

        df_12_test_performance[

            "VAR_99_PCT"
        ]

        - 1e-8
    )
)

validate_12(

    "Test VaR confidence monotonicity",

    df_12_test_performance[

        "VAR_99_PCT"

    ].ge(

        df_12_test_performance[

            "VAR_95_PCT"
        ]

        - 1e-8
    )
)

validate_12(

    "Test CVaR confidence monotonicity",

    df_12_test_performance[

        "CVAR_99_PCT"

    ].ge(

        df_12_test_performance[

            "CVAR_95_PCT"
        ]

        - 1e-8
    )
)

validate_12(

    "Portfolio drawdown is nonpositive",

    (

        df_12_test_drawdown.to_numpy()

        <= 1e-10

    ).ravel()
)

risk_totals_12 = (

    df_12_risk_contribution.groupby("STRATEGY")

    ["RISK_CONTRIBUTION_PCT"]

    .sum()
)

validate_12(

    "Portfolio risk contributions sum to one hundred",

    np.isclose(

        risk_totals_12.to_numpy(),

        100.0,

        atol=1e-6
    )
)

sector_totals_12 = (

    df_12_sector_weights.groupby("STRATEGY")

    ["SECTOR_WEIGHT_PCT"]

    .sum()
)

validate_12(

    "Sector weights sum to one hundred",

    np.isclose(

        sector_totals_12.to_numpy(),

        100.0,

        atol=1e-6
    )
)

validate_12(

    "Nonnegative transaction turnover",

    df_12_turnover[

        "GROSS_TRADED_NOTIONAL_RATIO"

    ].ge(-1e-10)
)

validate_12(

    "Transaction costs do not increase terminal wealth",

    df_12_transaction_costs[

        "NET_FINAL_CAPITAL_BRL"

    ].le(

        df_12_transaction_costs[

            "GROSS_FINAL_CAPITAL_BRL"
        ]

        + 1e-6
    )
)

zero_cost_12 = df_12_transaction_costs.loc[

    df_12_transaction_costs[

        "TRANSACTION_COST_BPS"

    ].eq(0)
]

validate_12(

    "Zero transaction cost reconciliation",

    np.isclose(

        zero_cost_12[

            "NET_FINAL_CAPITAL_BRL"
        ],

        zero_cost_12[

            "GROSS_FINAL_CAPITAL_BRL"
        ],

        rtol=1e-9,

        atol=1e-6
    )
)

cost_monotonicity_12 = []

for strategy, group in (

    df_12_transaction_costs.groupby("STRATEGY")
):

    ordered = group.sort_values(

        "TRANSACTION_COST_BPS"
    )

    cost_monotonicity_12.append(

        np.all(

            np.diff(

                ordered["NET_FINAL_CAPITAL_BRL"]

            ) <= 1e-6
        )
    )

validate_12(

    "Terminal wealth decreases with trading costs",

    cost_monotonicity_12
)

validate_12(

    "Efficient frontier target return reconciliation",

    np.isclose(

        df_12_efficient_frontier[

            "TARGET_RETURN_PCT"
        ],

        df_12_efficient_frontier[

            "EXPECTED_RETURN_PCT"
        ],

        atol=1e-4
    )
)

if len(df_12_efficient_frontier) > 1:

    ordered_frontier_12 = (

        df_12_efficient_frontier.sort_values(

            "EXPECTED_RETURN_PCT"
        )
    )

    validate_12(

        "Efficient frontier volatility monotonicity",

        np.diff(

            ordered_frontier_12["VOLATILITY_PCT"]

        ) >= -1e-4
    )

else:

    validate_12(

        "Efficient frontier volatility monotonicity",

        []
    )

validate_12(

    "No fundamental price targets used in optimization",

    df_12_expected_returns[

        "FORWARD_VALUATION_TARGET_INCLUDED"

    ].eq(False)
)

validate_12(

    "Production readiness blocked",

    df_12_test_performance[

        "PRODUCTION_READY"

    ].eq(False)
)

df_12_validation = pd.DataFrame(

    VALIDATIONS_12
)

print(

    df_12_validation.to_string(index=False)
)


# ==================================================================
# 33. MODEL GOVERNANCE
# ==================================================================

df_12_readiness = pd.DataFrame([

    {

        "COMPONENT": "Historical expected returns",

        "STATUS": "AVAILABLE_TRAINING_ONLY"
    },

    {

        "COMPONENT": "Ledoit-Wolf covariance shrinkage",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Asset concentration constraints",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Sector concentration constraints",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Chronological holdout evaluation",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Rolling walk-forward optimization",

        "STATUS": "PENDING_SCRIPT_14"
    },

    {

        "COMPONENT": "Risk parity exact equality",

        "STATUS": "APPROXIMATE_CONSTRAINED_SOLUTION"
    },

    {

        "COMPONENT": "Nonconvex optimization global optimality",

        "STATUS": "NOT_GUARANTEED"
    },

    {

        "COMPONENT": "Transaction cost sensitivity",

        "STATUS": "IMPLEMENTED_SIMPLIFIED_MODEL"
    },

    {

        "COMPONENT": "Market impact and liquidity constraints",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Taxes and actual execution costs",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Survivorship bias control",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Historical publication vintage audit",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Fundamental expected returns",

        "STATUS": "PENDING_SCRIPT_15"
    },

    {

        "COMPONENT": "Stock price targets through 2031",

        "STATUS": "PENDING_SCRIPT_15"
    },

    {

        "COMPONENT": "Sector representation",

        "STATUS": "PILOT_SAMPLE_ONLY"
    },

    {

        "COMPONENT": "Production portfolio recommendation",

        "STATUS": "BLOCKED"
    }
])


# ==================================================================
# 34. VISUALIZATION UTILITIES
# ==================================================================

section_12(
    "PORTFOLIO VISUAL ANALYTICS"
)

strategy_labels_12 = {

    "EQUAL_WEIGHT": "Equal Weight",

    "MINIMUM_VARIANCE": "Min Variance",

    "MAXIMUM_SHARPE": "Max Sharpe",

    "RISK_PARITY": "Risk Parity",

    "MINIMUM_CVAR": "Min CVaR",

    "MAXIMUM_DIVERSIFICATION": "Max Diversification",

    "MAXIMUM_SORTINO": "Max Sortino",

    "EQUAL_SECTOR": "Equal Sector",

    "MAXIMUM_RETURN": "Max Return",

    "IBOVESPA": "Ibovespa"
}


def label_12(strategy):

    return strategy_labels_12.get(

        strategy,

        strategy
    )


def heatmap_12(

    matrix,

    title,

    number,

    filename,

    cmap="YlGnBu",

    decimals=1
):

    if matrix.empty:

        SKIPPED_PLOTS_12.append({

            "PLOT": number,

            "REASON": "No eligible observations"
        })

        return

    matrix = matrix.astype(float)

    fig, ax = plt.subplots(

        figsize=(

            max(12, len(matrix.columns) * 1.45),

            max(7, len(matrix.index) * 0.48)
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

        [label_12(c) for c in matrix.columns],

        rotation=40,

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

                    fontsize=8
                )

    ax.set_title(

        title,

        fontsize=14
    )

    fig.colorbar(

        image,

        ax=ax,

        shrink=0.8
    )

    finish_plot_12(

        fig,

        number,

        filename
    )


# ==================================================================
# 35. PLOT 300 - MARKOWITZ EFFICIENT FRONTIER
# ==================================================================

fig, ax = plt.subplots(

    figsize=(13, 8)
)

if not df_12_efficient_frontier.empty:

    frontier_plot = (

        df_12_efficient_frontier.sort_values(

            "VOLATILITY_PCT"
        )
    )

    ax.plot(

        frontier_plot["VOLATILITY_PCT"],

        frontier_plot["EXPECTED_RETURN_PCT"],

        linewidth=3,

        label="Constrained Efficient Frontier"
    )

ax.scatter(

    df_12_expected_returns[

        "ESTIMATED_VOLATILITY_ANN_PCT"
    ],

    df_12_expected_returns[

        "EXPECTED_RETURN_ANN_PCT"
    ],

    alpha=0.55,

    s=35,

    label="Individual Assets"
)

for _, row in df_12_expected_returns.iterrows():

    ax.annotate(

        row["TICKER"].replace(".SA", ""),

        (

            row["ESTIMATED_VOLATILITY_ANN_PCT"],

            row["EXPECTED_RETURN_ANN_PCT"]
        ),

        xytext=(4, 4),

        textcoords="offset points",

        fontsize=7
    )

for _, row in df_12_training_metrics.iterrows():

    ax.scatter(

        row["ESTIMATED_VOLATILITY_ANN_PCT"],

        row["EXPECTED_RETURN_ANN_PCT"],

        s=85,

        marker="D",

        label=label_12(row["STRATEGY"])
    )

ax.set_title(

    "Markowitz Efficient Frontier - Brazilian Equity Universe",

    fontsize=15
)

ax.set_xlabel(

    "Estimated Annualized Volatility (%)"
)

ax.set_ylabel(

    "Estimated Annualized Return (%)"
)

ax.grid(alpha=0.2)

ax.legend(

    loc="best",

    fontsize=8,

    ncol=2
)

finish_plot_12(

    fig,

    300,

    "markowitz_efficient_frontier"
)


# ==================================================================
# 36. PLOT 301 - OPTIMIZED ASSET ALLOCATION
# ==================================================================

heatmap_12(

    df_12_weight_matrix,

    "Cross-Strategy Asset Allocation (%)",

    301,

    "optimized_portfolio_asset_allocation"
)


# ==================================================================
# 37. PLOT 302 - SECTOR DIVERSIFICATION
# ==================================================================

sector_plot_12 = (

    df_12_sector_weight_matrix.T
)

fig, ax = plt.subplots(

    figsize=(15, 8)
)

bottom = np.zeros(

    len(sector_plot_12)
)

x = np.arange(

    len(sector_plot_12)
)

for sector in sector_plot_12.columns:

    values = (

        sector_plot_12[sector]

        .fillna(0)

        .to_numpy()
    )

    ax.bar(

        x,

        values,

        bottom=bottom,

        label=sector
    )

    bottom += values

ax.set_xticks(x)

ax.set_xticklabels(

    [label_12(s) for s in sector_plot_12.index],

    rotation=35,

    ha="right"
)

ax.set_ylim(0, 105)

ax.set_ylabel(

    "Portfolio Allocation (%)"
)

ax.set_title(

    "Portfolio Sector Diversification",

    fontsize=15
)

ax.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left",

    fontsize=8
)

finish_plot_12(

    fig,

    302,

    "portfolio_sector_diversification"
)


# ==================================================================
# 38. PLOT 303 - OUT-OF-SAMPLE RISK VS RETURN
# ==================================================================

fig, ax = plt.subplots(

    figsize=(13, 8)
)

for _, row in df_12_test_performance.iterrows():

    strategy = row["STRATEGY"]

    marker = (

        "*"

        if strategy == "IBOVESPA"

        else "o"
    )

    ax.scatter(

        row["ANNUALIZED_VOLATILITY_PCT"],

        row["CAGR_PCT"],

        s=180 if strategy == "IBOVESPA" else 90,

        marker=marker,

        label=label_12(strategy)
    )

ax.axhline(

    0,

    color="gray",

    linewidth=1,

    linestyle="--"
)

ax.set_xlabel(

    "Realized Annualized Volatility (%)"
)

ax.set_ylabel(

    "Realized Annualized Compound Return (%)"
)

ax.set_title(

    "Out-of-Sample Portfolio Risk versus Return",

    fontsize=15
)

ax.grid(alpha=0.2)

ax.legend(

    fontsize=9,

    ncol=2
)

finish_plot_12(

    fig,

    303,

    "out_of_sample_risk_return"
)


# ==================================================================
# 39. PLOT 304 - PORTFOLIO CAPITAL EVOLUTION
# ==================================================================

fig, ax = plt.subplots(

    figsize=(16, 8)
)

for strategy in df_12_test_capital.columns:

    ax.plot(

        df_12_test_capital.index,

        df_12_test_capital[strategy],

        linewidth=(

            2.8

            if strategy == "IBOVESPA"

            else 1.6
        ),

        linestyle=(

            "--"

            if strategy == "IBOVESPA"

            else "-"
        ),

        label=label_12(strategy)
    )

ax.axhline(

    INITIAL_CAPITAL_12,

    color="gray",

    linestyle=":",

    label="Initial Capital"
)

ax.set_title(

    "Out-of-Sample Portfolio Capital Evolution",

    fontsize=15
)

ax.set_ylabel(

    "Portfolio Value (BRL)"
)

ax.set_xlabel("Date")

ax.grid(alpha=0.2)

ax.legend(

    ncol=2,

    fontsize=9
)

finish_plot_12(

    fig,

    304,

    "portfolio_capital_evolution"
)


# ==================================================================
# 40. PLOT 305 - PORTFOLIO DRAWDOWN
# ==================================================================

fig, ax = plt.subplots(

    figsize=(16, 8)
)

for strategy in df_12_test_drawdown.columns:

    ax.plot(

        df_12_test_drawdown.index,

        df_12_test_drawdown[strategy] * 100,

        linewidth=(

            2.5

            if strategy == "IBOVESPA"

            else 1.3
        ),

        linestyle=(

            "--"

            if strategy == "IBOVESPA"

            else "-"
        ),

        label=label_12(strategy)
    )

ax.set_title(

    "Out-of-Sample Portfolio Drawdown Comparison",

    fontsize=15
)

ax.set_ylabel("Drawdown (%)")

ax.set_xlabel("Date")

ax.grid(alpha=0.2)

ax.legend(

    ncol=2,

    fontsize=9
)

finish_plot_12(

    fig,

    305,

    "portfolio_drawdown_comparison"
)


# ==================================================================
# 41. PLOT 306 - PORTFOLIO TAIL RISK
# ==================================================================

tail_plot_12 = (

    df_12_test_performance.sort_values(

        "CVAR_95_PCT"
    )
)

fig, axes = plt.subplots(

    1,

    2,

    figsize=(16, 8),

    sharey=True
)

y = np.arange(len(tail_plot_12))

for ax, confidence in zip(

    axes,

    [95, 99]
):

    ax.barh(

        y - 0.18,

        tail_plot_12[f"VAR_{confidence}_PCT"],

        height=0.35,

        label="VaR"
    )

    ax.barh(

        y + 0.18,

        tail_plot_12[f"CVAR_{confidence}_PCT"],

        height=0.35,

        label="Expected Shortfall"
    )

    ax.set_title(

        f"Historical Tail Risk - {confidence}%"
    )

    ax.set_xlabel(

        "One-session Loss (%)"
    )

    ax.grid(

        axis="x",

        alpha=0.2
    )

    ax.legend()

axes[0].set_yticks(y)

axes[0].set_yticklabels(

    [

        label_12(s)

        for s in tail_plot_12["STRATEGY"]
    ]
)

fig.suptitle(

    "Out-of-Sample Portfolio VaR and CVaR",

    fontsize=15
)

finish_plot_12(

    fig,

    306,

    "portfolio_var_cvar_comparison"
)


# ==================================================================
# 42. PLOT 307 - PORTFOLIO RISK CONTRIBUTION
# ==================================================================

risk_matrix_12 = (

    df_12_risk_contribution.pivot(

        index="TICKER",

        columns="STRATEGY",

        values="RISK_CONTRIBUTION_PCT"
    )

    .reindex(asset_names_12)
)

heatmap_12(

    risk_matrix_12,

    "Cross-Strategy Contribution to Portfolio Risk (%)",

    307,

    "portfolio_risk_contribution_heatmap",

    cmap="RdBu_r"
)


# ==================================================================
# 43. REPORT GENERATION
# ==================================================================

section_12(
    "REPORT GENERATION"
)

df_12_errors = pd.DataFrame(

    ERRORS_12,

    columns=[

        "STRATEGY",

        "ERROR"
    ]
)

df_12_warnings = pd.DataFrame(

    WARNINGS_12,

    columns=[

        "COMPONENT",

        "WARNING"
    ]
)

df_12_skipped_plots = pd.DataFrame(

    SKIPPED_PLOTS_12,

    columns=[

        "PLOT",

        "REASON"
    ]
)

REPORT_DATAFRAMES_12 = {

    "12_asset_master.csv":

        df_12_asset_master,

    "12_sample_split.csv":

        df_12_sample_split,

    "12_expected_returns.csv":

        df_12_expected_returns,

    "12_covariance_diagnostics.csv":

        df_12_covariance_diagnostics,

    "12_sector_capacity.csv":

        df_12_sector_capacity,

    "12_optimization_status.csv":

        df_12_optimization_status,

    "12_efficient_frontier.csv":

        df_12_efficient_frontier,

    "12_frontier_weights.csv":

        df_12_frontier_weights,

    "12_portfolio_weights.csv":

        df_12_portfolio_weights,

    "12_sector_weights.csv":

        df_12_sector_weights,

    "12_training_metrics.csv":

        df_12_training_metrics,

    "12_test_performance.csv":

        df_12_test_performance,

    "12_risk_contribution.csv":

        df_12_risk_contribution,

    "12_sector_risk_contribution.csv":

        df_12_sector_risk_contribution,

    "12_transaction_cost_sensitivity.csv":

        df_12_transaction_costs,

    "12_daily_turnover.csv":

        df_12_turnover,

    "12_net_portfolio_returns.csv":

        df_12_net_returns,

    "12_portfolio_comparison.csv":

        df_12_portfolio_comparison,

    "12_asset_allocation_summary.csv":

        df_12_asset_allocation_summary,

    "12_validation.csv":

        df_12_validation,

    "12_readiness.csv":

        df_12_readiness,

    "12_errors.csv":

        df_12_errors,

    "12_warnings.csv":

        df_12_warnings,

    "12_skipped_plots.csv":

        df_12_skipped_plots
}

for filename, dataframe in (

    REPORT_DATAFRAMES_12.items()
):

    save_report_12(

        dataframe,

        filename
    )

INDEXED_REPORTS_12 = {

    "12_covariance_sample.csv":

        df_12_covariance_sample,

    "12_covariance_shrinkage.csv":

        df_12_covariance_shrinkage,

    "12_weight_matrix.csv":

        df_12_weight_matrix,

    "12_sector_weight_matrix.csv":

        df_12_sector_weight_matrix,

    "12_test_portfolio_returns.csv":

        df_12_test_portfolio_returns,

    "12_test_portfolio_capital.csv":

        df_12_test_capital,

    "12_test_portfolio_drawdown.csv":

        df_12_test_drawdown
}

for filename, dataframe in (

    INDEXED_REPORTS_12.items()
):

    save_report_12(

        dataframe,

        filename,

        index=True
    )


# ==================================================================
# 44. EXPORT TO SPYDER
# ==================================================================

ip_12 = get_ipython()

if ip_12 is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_12_")

            and isinstance(value, pd.DataFrame)
        ):

            ip_12.user_ns[name] = value

    ip_12.user_ns["portfolio_weights_12"] = (

        {

            strategy: weights.copy()

            for strategy, weights

            in portfolio_weights_12.items()
        }
    )

    ip_12.user_ns["asset_names_12"] = (

        asset_names_12.copy()
    )


# ==================================================================
# 45. FINAL EXECUTION STATUS
# ==================================================================

section_12(
    "FINAL EXECUTION STATUS - SCRIPT 12"
)

print("Eligible assets:", n_assets_12)

print("Pilot sectors:", n_sectors_12)

print(

    "Common market observations:",

    len(df_12_returns)
)

print(

    "Training observations:",

    len(df_12_train_returns)
)

print(

    "Out-of-sample observations:",

    len(df_12_test_returns)
)

print(

    "Training end date:",

    train_end_12.date()
)

print(

    "Out-of-sample start date:",

    test_start_12.date()
)

print(

    "Out-of-sample end date:",

    test_end_12.date()
)

print(

    "Portfolio strategies requested:",

    9
)

print(

    "Portfolio strategies accepted:",

    len(portfolio_weights_12)
)

print(

    "Optimized portfolios accepted:",

    len(portfolio_weights_12) - 1
)

print(

    "Efficient frontier points:",

    len(df_12_efficient_frontier)
)

print(

    "Asset allocation records:",

    len(df_12_portfolio_weights)
)

print(

    "Sector allocation records:",

    len(df_12_sector_weights)
)

print(

    "Risk contribution records:",

    len(df_12_risk_contribution)
)

print(

    "Transaction cost scenarios:",

    len(df_12_transaction_costs)
)

print(

    "Covariance shrinkage coefficient:",

    round(

        shrinkage_model_12.shrinkage_,

        6
    )
)

print(

    "Validation checks:",

    len(df_12_validation)
)

print(

    "Validation failures:",

    int(

        df_12_validation["FAILED"].sum()
    )
)

print(

    "Validation checks not tested:",

    int(

        df_12_validation["STATUS"]

        .eq("NOT_TESTED")

        .sum()
    )
)

print(

    "Optimization errors:",

    len(df_12_errors)
)

print(

    "Generated plots:",

    len(PLOTS_12)
)

print(

    "Skipped plots:",

    len(SKIPPED_PLOTS_12)
)

print(

    "Reports saved:",

    len(REPORTS_12)
)

print(

    "Output files saved:",

    SAVE_OUTPUTS_12
)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_12:.2f}s"
)

print("\nRETROSPECTIVE OUT-OF-SAMPLE COMPARISON")

print(

    df_12_portfolio_comparison[

        [

            "STRATEGY",

            "CUMULATIVE_RETURN_PCT",

            "NET_CUMULATIVE_RETURN_PCT",

            "SHARPE_RATIO",

            "CVAR_95_PCT",

            "MAX_DRAWDOWN_PCT"
        ]

    ].round(3).to_string(index=False)
)

print("\nCROSS-STRATEGY ASSET ALLOCATION")

print(

    df_12_asset_allocation_summary[

        [

            "TICKER",

            "SECTOR",

            "MEAN_WEIGHT_PCT",

            "ALLOCATION_FREQUENCY_PCT"
        ]

    ].round(3).to_string(index=False)
)

print("\nAdditional API requests: NO")
print("Dependency installation: NO")
print("Original source modification: NO")
print("Synthetic historical data: NO")
print("Chronological holdout evaluation: YES")
print("Transaction cost sensitivity: YES")
print("Walk-forward optimization: PENDING SCRIPT 14")
print("Fundamental price targets: PENDING SCRIPT 15")
print("2031 investment outlook: PENDING SCRIPT 15")
print("Production portfolio ready: NO")
print("Investment recommendation ready: NO")

print("=" * 95)

if (

    df_12_validation["FAILED"].sum() == 0

    and len(portfolio_weights_12) == 9

    and len(df_12_efficient_frontier)
    == FRONTIER_POINTS_12

    and df_12_errors.empty
):

    print(

        "STATUS: PORTFOLIO OPTIMIZATION COMPLETED"
    )

else:

    print(

        "STATUS: PORTFOLIO OPTIMIZATION REVIEW REQUIRED"
    )

print("=" * 95)