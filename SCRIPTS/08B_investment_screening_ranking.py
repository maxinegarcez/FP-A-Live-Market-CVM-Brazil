# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:52:49 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 08B - INVESTMENT SCREENING AND VALUATION RANKING

Complete eligible company population.
Individual corporate comparison.
Financial growth and cash generation.
Economic value creation proxies.
Scenario resilience.
Multicriteria percentile scoring.

Not a market investment recommendation.
No additional API requests.
No machine learning forecasts.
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

start_08b = time.perf_counter()

# ============================================================
# 02. EXECUTION PARAMETERS
# ============================================================

PROJECT_ROOT_08B = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

PLOTS_DIR_08B = PROJECT_ROOT_08B / "OUTPUT" / "PLOTS"

REPORTS_DIR_08B = PROJECT_ROOT_08B / "OUTPUT" / "REPORTS"

SAVE_OUTPUTS_08B = True

DPI_08B = 300

MINIMUM_SCORE_POPULATION_08B = 5

MINIMUM_SECTOR_POPULATION_08B = 3

WEIGHTS_08B = {
    "CASH_GENERATION_SCORE": 0.25,
    "PROFITABILITY_SCORE": 0.20,
    "GROWTH_SCORE": 0.20,
    "VALUE_CREATION_SCORE": 0.15,
    "FINANCIAL_STRENGTH_SCORE": 0.10,
    "RESILIENCE_SCORE": 0.10
}

KEYS_08B = ["CNPJ_NORMALIZED", "CVM_CODE"]

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 08B - INVESTMENT SCREENING AND RANKING")
print("=" * 90)
print(f"Execution date: {datetime.now()}")
print(f"Save outputs: {SAVE_OUTPUTS_08B}")
print("Population restriction: ALL ELIGIBLE COMPANIES")

if not np.isclose(sum(WEIGHTS_08B.values()), 1):
    raise RuntimeError("Investment score weights must sum to 1.")

for directory in [PLOTS_DIR_08B, REPORTS_DIR_08B]:

    if not directory.exists():
        raise RuntimeError(f"Missing directory: {directory}")

# ============================================================
# 03. SOURCE NAMESPACE
# ============================================================

def resolve_08b(name):

    namespaces = [globals()]

    shell = get_ipython()

    if shell is not None:

        for attribute in ["user_ns", "user_global_ns"]:

            namespace = getattr(shell, attribute, None)

            if isinstance(namespace, dict):
                namespaces.append(namespace)

    for namespace in namespaces:

        value = namespace.get(name)

        if isinstance(value, pd.DataFrame):
            return value

    raise RuntimeError(
        f"Required source unavailable: {name}. "
        "No extraction was performed."
    )


required_08b = {
    "df_08_financial": {
        "CNPJ_NORMALIZED", "CVM_CODE"
    },
    "df_08_eligible": {
        "CNPJ_NORMALIZED", "CVM_CODE",
        "COMPANY_NAME", "COMPANY_LABEL", "CVM_SECTOR",
        "REVENUE", "EBITDA_PRELIMINARY", "NET_DEBT"
    },
    "df_08_forecast": {
        "CNPJ_NORMALIZED", "CVM_CODE",
        "YEAR", "SCENARIO", "REVENUE",
        "EBITDA", "EBIT", "FCFF",
        "FCFF_MARGIN_PCT", "EBIT_MARGIN_PCT"
    },
    "df_08_valuation": {
        "CNPJ_NORMALIZED", "CVM_CODE", "SCENARIO",
        "ENTERPRISE_VALUE", "EQUITY_VALUE_PROXY",
        "WACC_PCT", "BETA_SOURCE",
        "TERMINAL_VALUE_SHARE_PCT"
    }
}

sources_08b = {}

for name, columns in required_08b.items():

    data = resolve_08b(name)

    missing = columns - set(data.columns)

    if missing:
        raise RuntimeError(
            f"{name}: missing columns {sorted(missing)}"
        )

    sources_08b[name] = data

    print(f"[OK] {name}: {data.shape}")

source_shapes_08b = {
    name: data.shape
    for name, data in sources_08b.items()
}

# ============================================================
# 04. COMPLETE ELIGIBLE POPULATION
# ============================================================

financial_columns_08b = KEYS_08B + [
    "COMPANY_NAME",
    "COMPANY_LABEL",
    "CVM_SECTOR",
    "REVENUE",
    "EBITDA_PRELIMINARY",
    "NET_DEBT"
]

df_08b_ranking = sources_08b[
    "df_08_eligible"
][financial_columns_08b].copy()

df_08b_ranking = df_08b_ranking.rename(columns={
    "REVENUE": "HISTORICAL_REVENUE",
    "EBITDA_PRELIMINARY": "HISTORICAL_EBITDA",
    "NET_DEBT": "HISTORICAL_NET_DEBT"
})

if df_08b_ranking.empty:
    raise RuntimeError("No eligible DCF companies.")

if df_08b_ranking.duplicated(KEYS_08B).any():
    raise RuntimeError("Duplicate company identifiers.")

# Historical ROIC is optional.
# Missing values remain unavailable.

historical_source_08b = sources_08b["df_08_eligible"]

if "ROIC_SCENARIO_PCT" in historical_source_08b.columns:

    df_08b_ranking = df_08b_ranking.merge(
        historical_source_08b[
            KEYS_08B + ["ROIC_SCENARIO_PCT"]
        ],
        on=KEYS_08B,
        how="left",
        validate="one_to_one"
    )

else:

    df_08b_ranking["ROIC_SCENARIO_PCT"] = np.nan

# ============================================================
# 05. BASE CASE VALUATION
# ============================================================

df_08b_valuation_base = sources_08b[
    "df_08_valuation"
].loc[
    sources_08b["df_08_valuation"]["SCENARIO"].eq("BASE")
].copy()

base_value_columns_08b = KEYS_08B + [
    "ENTERPRISE_VALUE",
    "EQUITY_VALUE_PROXY",
    "WACC_PCT",
    "BETA_SOURCE",
    "TERMINAL_VALUE_SHARE_PCT"
]

df_08b_ranking = df_08b_ranking.merge(
    df_08b_valuation_base[base_value_columns_08b],
    on=KEYS_08B,
    how="left",
    validate="one_to_one"
)

df_08b_ranking["BASE_VALUATION_AVAILABLE"] = (
    df_08b_ranking["ENTERPRISE_VALUE"].notna()
)

# ============================================================
# 06. INDIVIDUAL FORECAST PANEL
# ============================================================

df_08b_forecast = sources_08b[
    "df_08_forecast"
].loc[
    sources_08b["df_08_forecast"]["SCENARIO"].eq("BASE")
].copy()

if df_08b_forecast.duplicated(
    KEYS_08B + ["YEAR"]
).any():
    raise RuntimeError("Duplicate Base Case forecast records.")

forecast_columns_08b = [
    "REVENUE",
    "EBITDA",
    "EBIT",
    "FCFF",
    "FCFF_MARGIN_PCT",
    "EBIT_MARGIN_PCT"
]

for year in [2026, 2031]:

    year_data = df_08b_forecast.loc[
        df_08b_forecast["YEAR"].eq(year),
        KEYS_08B + forecast_columns_08b
    ].copy()

    year_data = year_data.rename(columns={
        column: f"{column}_{year}"
        for column in forecast_columns_08b
    })

    df_08b_ranking = df_08b_ranking.merge(
        year_data,
        on=KEYS_08B,
        how="left",
        validate="one_to_one"
    )

# ============================================================
# 07. CUMULATIVE FCFF
# ============================================================

df_08b_cumulative = (
    df_08b_forecast.loc[
        df_08b_forecast["YEAR"].between(2027, 2031)
    ]
    .groupby(KEYS_08B, as_index=False)
    .agg(
        CUMULATIVE_FCFF_2027_2031=(
            "FCFF",
            lambda x: x.sum(min_count=5)
        ),
        FCFF_OBSERVATIONS=("FCFF", "count"),
        FORECAST_YEARS=("YEAR", "nunique")
    )
)

df_08b_cumulative.loc[
    df_08b_cumulative["FORECAST_YEARS"].ne(5),
    "CUMULATIVE_FCFF_2027_2031"
] = np.nan

df_08b_ranking = df_08b_ranking.merge(
    df_08b_cumulative,
    on=KEYS_08B,
    how="left",
    validate="one_to_one"
)

# ============================================================
# 08. SAFE FINANCIAL CALCULATIONS
# ============================================================

def divide_08b(numerator, denominator):

    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")

    return (
        numerator.div(denominator.where(denominator.gt(0)))
        .replace([np.inf, -np.inf], np.nan)
    )


def cagr_08b(initial, final, periods=5):

    initial = pd.to_numeric(initial, errors="coerce")
    final = pd.to_numeric(final, errors="coerce")

    valid = initial.gt(0) & final.gt(0)

    result = pd.Series(np.nan, index=initial.index)

    result.loc[valid] = (
        (final.loc[valid] / initial.loc[valid])
        ** (1 / periods) - 1
    ) * 100

    return result.replace([np.inf, -np.inf], np.nan)


for metric in ["REVENUE", "EBITDA", "EBIT", "FCFF"]:

    df_08b_ranking[f"{metric}_CAGR_PCT"] = cagr_08b(
        df_08b_ranking[f"{metric}_2026"],
        df_08b_ranking[f"{metric}_2031"]
    )

df_08b_ranking["PROJECTED_FCFF_YIELD_2031_PCT"] = (
    divide_08b(
        df_08b_ranking["FCFF_2031"],
        df_08b_ranking["ENTERPRISE_VALUE"]
    ) * 100
)

df_08b_ranking["NET_DEBT_TO_EBITDA_PROXY"] = divide_08b(
    df_08b_ranking["HISTORICAL_NET_DEBT"],
    df_08b_ranking["HISTORICAL_EBITDA"]
)

# Historical ROIC vs scenario WACC.
# Not a forecast ROIC and not a complete EVA calculation.

df_08b_ranking["ECONOMIC_VALUE_SPREAD_PROXY_PP"] = (
    df_08b_ranking["ROIC_SCENARIO_PCT"]
    - df_08b_ranking["WACC_PCT"]
)

# ============================================================
# 09. SCENARIO COMPARISON
# ============================================================

scenario_source_08b = sources_08b["df_08_valuation"]

if scenario_source_08b.duplicated(
    KEYS_08B + ["SCENARIO"]
).any():
    raise RuntimeError("Duplicate valuation scenarios.")

df_08b_scenarios = (
    scenario_source_08b.pivot(
        index=KEYS_08B,
        columns="SCENARIO",
        values="ENTERPRISE_VALUE"
    )
    .reset_index()
)

for scenario in ["BEAR", "BASE", "BULL"]:

    if scenario not in df_08b_scenarios.columns:
        df_08b_scenarios[scenario] = np.nan

df_08b_scenarios = df_08b_scenarios.rename(columns={
    "BEAR": "EV_BEAR",
    "BASE": "EV_BASE",
    "BULL": "EV_BULL"
})

df_08b_ranking = df_08b_ranking.merge(
    df_08b_scenarios,
    on=KEYS_08B,
    how="left",
    validate="one_to_one"
)

df_08b_ranking["BEAR_RESILIENCE_PCT"] = (
    divide_08b(
        df_08b_ranking["EV_BEAR"],
        df_08b_ranking["EV_BASE"]
    ) * 100
)

df_08b_ranking["BEAR_EV_CHANGE_PCT"] = (
    divide_08b(
        df_08b_ranking["EV_BEAR"],
        df_08b_ranking["EV_BASE"]
    ) - 1
) * 100

df_08b_ranking["BULL_EV_CHANGE_PCT"] = (
    divide_08b(
        df_08b_ranking["EV_BULL"],
        df_08b_ranking["EV_BASE"]
    ) - 1
) * 100

df_08b_ranking["SCENARIO_DISPERSION_PCT"] = (
    divide_08b(
        df_08b_ranking[
            ["EV_BEAR", "EV_BASE", "EV_BULL"]
        ].max(axis=1, skipna=False)
        - df_08b_ranking[
            ["EV_BEAR", "EV_BASE", "EV_BULL"]
        ].min(axis=1, skipna=False),
        df_08b_ranking["EV_BASE"]
    ) * 100
)

df_08b_ranking["SCENARIO_ORDER_REVIEW"] = (
    df_08b_ranking[
        ["EV_BEAR", "EV_BASE", "EV_BULL"]
    ].notna().all(axis=1)
    & ~(
        df_08b_ranking["EV_BEAR"].le(
            df_08b_ranking["EV_BASE"]
        )
        & df_08b_ranking["EV_BASE"].le(
            df_08b_ranking["EV_BULL"]
        )
    )
)

# ============================================================
# 10. INVESTMENT SCORE DEFINITIONS
# ============================================================

score_definitions_08b = {
    "CASH_GENERATION_SCORE": (
        "FCFF_MARGIN_PCT_2031", True
    ),
    "PROFITABILITY_SCORE": (
        "EBIT_MARGIN_PCT_2031", True
    ),
    "GROWTH_SCORE": (
        "REVENUE_CAGR_PCT", True
    ),
    "VALUE_CREATION_SCORE": (
        "ECONOMIC_VALUE_SPREAD_PROXY_PP", True
    ),
    "FINANCIAL_STRENGTH_SCORE": (
        "NET_DEBT_TO_EBITDA_PROXY", False
    ),
    "RESILIENCE_SCORE": (
        "BEAR_RESILIENCE_PCT", True
    )
}

df_08b_ranking = df_08b_ranking.replace(
    [np.inf, -np.inf],
    np.nan
)

score_input_columns_08b = [
    definition[0]
    for definition in score_definitions_08b.values()
]

df_08b_ranking["SCORE_INPUTS_AVAILABLE"] = (
    df_08b_ranking[score_input_columns_08b]
    .notna()
    .sum(axis=1)
)

df_08b_ranking["SCORE_COVERAGE_PCT"] = (
    df_08b_ranking["SCORE_INPUTS_AVAILABLE"]
    / len(score_input_columns_08b)
    * 100
)

# Common complete-case cohort.
# All six scores use the same comparison population.

score_eligible_08b = (
    df_08b_ranking[score_input_columns_08b]
    .notna()
    .all(axis=1)
    & df_08b_ranking["ENTERPRISE_VALUE"].gt(0)
    & ~df_08b_ranking["SCENARIO_ORDER_REVIEW"]
)

df_08b_ranking["SCORE_ELIGIBLE"] = score_eligible_08b

score_population_08b = int(score_eligible_08b.sum())

# ============================================================
# 11. PERCENTILE NORMALIZATION
# ============================================================

for score_name, definition in score_definitions_08b.items():

    metric, higher_is_better = definition

    df_08b_ranking[score_name] = np.nan

    if score_population_08b < MINIMUM_SCORE_POPULATION_08B:
        continue

    values = df_08b_ranking.loc[
        score_eligible_08b,
        metric
    ]

    ranks = values.rank(
        method="average",
        ascending=higher_is_better
    )

    normalized = (
        (ranks - 1)
        / (len(values) - 1)
        * 100
    )

    df_08b_ranking.loc[
        score_eligible_08b,
        score_name
    ] = normalized

# ============================================================
# 12. WEIGHTED MULTICRITERIA SCORE
# ============================================================

score_columns_08b = list(WEIGHTS_08B)

weighted_scores_08b = df_08b_ranking[
    score_columns_08b
].mul(pd.Series(WEIGHTS_08B), axis=1)

df_08b_ranking["INVESTMENT_SCORE"] = (
    weighted_scores_08b.sum(
        axis=1,
        min_count=len(score_columns_08b)
    )
)

df_08b_ranking["INVESTMENT_RANK"] = (
    df_08b_ranking["INVESTMENT_SCORE"]
    .rank(method="min", ascending=False)
    .astype("Int64")
)

df_08b_ranking["SCORE_STATUS"] = np.select(
    [
        df_08b_ranking["INVESTMENT_SCORE"].notna(),
        df_08b_ranking["SCORE_ELIGIBLE"]
    ],
    [
        "PRELIMINARY_RELATIVE_FINANCIAL_SCORE",
        "INSUFFICIENT_COMPARISON_POPULATION"
    ],
    default="INCOMPLETE_OR_REVIEW_REQUIRED"
)

df_08b_ranking["MARKET_RETURN_VALIDATED"] = False

df_08b_ranking["PRODUCTION_READY"] = False

df_08b_ranking = df_08b_ranking.sort_values(
    "INVESTMENT_SCORE",
    ascending=False,
    na_position="last"
).reset_index(drop=True)

df_08b_scored = df_08b_ranking.loc[
    df_08b_ranking["INVESTMENT_SCORE"].notna()
].copy()

# ============================================================
# 13. SCORE METHODOLOGY INVENTORY
# ============================================================

df_08b_score_methodology = pd.DataFrame([
    {
        "SCORE": score,
        "SOURCE_METRIC": definition[0],
        "HIGHER_IS_BETTER": definition[1],
        "WEIGHT_PCT": WEIGHTS_08B[score] * 100,
        "NORMALIZATION": "COMMON_COHORT_PERCENTILE",
        "CALIBRATION": "HYPOTHETICAL_WEIGHTS"
    }
    for score, definition in score_definitions_08b.items()
])

# ============================================================
# 14. SECTOR SCREENING
# ============================================================

df_08b_sector_summary = (
    df_08b_ranking.groupby(
        "CVM_SECTOR",
        dropna=False
    )
    .agg(
        COMPANIES=("CVM_CODE", "nunique"),
        SCORED_COMPANIES=("INVESTMENT_SCORE", "count"),
        MEDIAN_INVESTMENT_SCORE=("INVESTMENT_SCORE", "median"),
        MEDIAN_REVENUE_CAGR=("REVENUE_CAGR_PCT", "median"),
        MEDIAN_FCFF_MARGIN=("FCFF_MARGIN_PCT_2031", "median"),
        MEDIAN_VALUE_SPREAD=(
            "ECONOMIC_VALUE_SPREAD_PROXY_PP",
            "median"
        ),
        MEDIAN_BEAR_RESILIENCE=("BEAR_RESILIENCE_PCT", "median")
    )
    .reset_index()
)

df_08b_sector_summary["SCORE_COVERAGE_PCT"] = (
    df_08b_sector_summary["SCORED_COMPANIES"]
    / df_08b_sector_summary["COMPANIES"]
    * 100
)

df_08b_sector_summary["SECTOR_STATUS"] = np.where(
    df_08b_sector_summary["SCORED_COMPANIES"].ge(
        MINIMUM_SECTOR_POPULATION_08B
    ),
    "PILOT_COMPARISON_ONLY",
    "INSUFFICIENT_SECTOR_OBSERVATIONS"
)

# ============================================================
# 15. SCREENING COVERAGE
# ============================================================

coverage_metrics_08b = [
    "ENTERPRISE_VALUE",
    "EQUITY_VALUE_PROXY",
    "REVENUE_CAGR_PCT",
    "EBITDA_CAGR_PCT",
    "EBIT_CAGR_PCT",
    "FCFF_CAGR_PCT",
    "FCFF_2031",
    "FCFF_MARGIN_PCT_2031",
    "PROJECTED_FCFF_YIELD_2031_PCT",
    "CUMULATIVE_FCFF_2027_2031",
    "ROIC_SCENARIO_PCT",
    "ECONOMIC_VALUE_SPREAD_PROXY_PP",
    "NET_DEBT_TO_EBITDA_PROXY",
    "BEAR_RESILIENCE_PCT",
    "BULL_EV_CHANGE_PCT",
    "SCENARIO_DISPERSION_PCT",
    "INVESTMENT_SCORE"
]

df_08b_coverage = pd.DataFrame([
    {
        "METRIC": metric,
        "AVAILABLE": int(df_08b_ranking[metric].notna().sum()),
        "TOTAL_ELIGIBLE": len(df_08b_ranking),
        "COVERAGE_PCT":
            df_08b_ranking[metric].notna().mean() * 100
    }
    for metric in coverage_metrics_08b
])

df_08b_population = pd.DataFrame([
    (
        "Corporate financial population",
        len(sources_08b["df_08_financial"])
    ),
    (
        "DCF eligible population",
        len(df_08b_ranking)
    ),
    (
        "Completed Base Case valuations",
        int(df_08b_ranking["BASE_VALUATION_AVAILABLE"].sum())
    ),
    (
        "Positive Base Case enterprise value",
        int(df_08b_ranking["ENTERPRISE_VALUE"].gt(0).sum())
    ),
    (
        "Complete score population",
        score_population_08b
    ),
    (
        "Investment scores calculated",
        len(df_08b_scored)
    )
], columns=["POPULATION", "COMPANIES"])

# ============================================================
# 16. PLOT CONFIGURATION
# ============================================================

sns.set_theme(style="whitegrid", context="notebook")

generated_08b = []
skipped_08b = []


def finish_08b(fig, filename):

    fig.text(
        0.01, 0.01,
        "Source: CVM | Preliminary DCF scenarios | "
        "Relative financial screening, not market return",
        fontsize=8,
        color="gray"
    )

    fig.tight_layout(rect=[0, 0.035, 1, 1])

    if SAVE_OUTPUTS_08B:

        fig.savefig(
            PLOTS_DIR_08B / filename,
            dpi=DPI_08B,
            bbox_inches="tight"
        )

    generated_08b.append(filename)

    print(f"Plot generated: {filename}")

    plt.show()
    plt.close(fig)


def skip_08b(filename, reason):

    skipped_08b.append({
        "PLOT": filename,
        "REASON": reason
    })

    print(f"Plot skipped: {filename} | {reason}")


def ranking_chart_08b(
    metric,
    title,
    xlabel,
    filename,
    scale=1,
    data=None,
    fmt="%.2f",
    higher_is_better=True
):

    if data is None:
        data = df_08b_ranking

    plot_data = (
        data[["COMPANY_LABEL", metric]]
        .dropna()
        .sort_values(
            metric,
            ascending=higher_is_better
        )
    )

    if plot_data.empty:
        skip_08b(filename, "No eligible observations")
        return

    values = plot_data[metric] / scale

    fig, ax = plt.subplots(
        figsize=(16, max(7, len(plot_data) * 0.36 + 2.5))
    )

    bars = ax.barh(
        plot_data["COMPANY_LABEL"],
        values,
        color=np.where(
            values.ge(0),
            "#376996",
            "#C0392B"
        ),
        edgecolor="white"
    )

    ax.bar_label(
        bars,
        fmt=fmt,
        padding=3,
        fontsize=8
    )

    ax.axvline(0, color="black", linewidth=0.7)
    ax.margins(x=0.20)

    ax.set_title(
        f"{title}\n"
        f"Available companies: {len(plot_data)} "
        f"of {len(df_08b_ranking)} eligible"
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Company")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    finish_08b(fig, filename)


def scatter_08b(
    x,
    y,
    title,
    xlabel,
    ylabel,
    filename
):

    data = df_08b_ranking.dropna(subset=[x, y]).copy()

    if data.empty:
        skip_08b(filename, "No paired observations")
        return

    fig, ax = plt.subplots(figsize=(15, 10))

    ax.scatter(
        data[x],
        data[y],
        color="#376996",
        s=65,
        alpha=0.75,
        edgecolor="white"
    )

    for _, row in data.iterrows():

        ax.annotate(
            str(row["CVM_CODE"]),
            (row[x], row[y]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7
        )

    ax.axvline(
        data[x].median(),
        color="gray",
        linestyle="--",
        linewidth=1
    )

    ax.axhline(
        data[y].median(),
        color="gray",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    finish_08b(fig, filename)

# ============================================================
# 17. PLOT 147 - PROJECTED FCFF YIELD
# ============================================================

ranking_chart_08b(
    "PROJECTED_FCFF_YIELD_2031_PCT",
    "Projected FCFF Yield 2031 - Base Case",
    "2031 FCFF / Modeled Enterprise Value (%)",
    "147_projected_fcff_yield_ranking.png",
    fmt="%.2f%%"
)

# ============================================================
# 18. PLOT 148 - INDIVIDUAL FCFF EVOLUTION
# ============================================================

complete_fcff_08b = (
    df_08b_forecast.groupby(KEYS_08B)
    .agg(
        YEARS=("YEAR", "nunique"),
        AVAILABLE=("FCFF", "count")
    )
    .reset_index()
)

complete_fcff_08b = complete_fcff_08b.loc[
    complete_fcff_08b["YEARS"].eq(6)
    & complete_fcff_08b["AVAILABLE"].eq(6),
    KEYS_08B
]

fcff_plot_data_08b = (
    df_08b_forecast.merge(
        complete_fcff_08b,
        on=KEYS_08B,
        how="inner",
        validate="many_to_one"
    )
    .merge(
        df_08b_ranking[
            KEYS_08B + ["COMPANY_LABEL"]
        ],
        on=KEYS_08B,
        how="inner",
        suffixes=("_SOURCE", ""),
        validate="many_to_one"
    )
)

if not fcff_plot_data_08b.empty:

    fig, ax = plt.subplots(figsize=(20, 12))

    company_count = fcff_plot_data_08b[
        "COMPANY_LABEL"
    ].nunique()

    palette = sns.color_palette(
        "husl",
        n_colors=company_count
    )

    for color, (label, group) in zip(
        palette,
        fcff_plot_data_08b.groupby("COMPANY_LABEL")
    ):

        group = group.sort_values("YEAR")

        ax.plot(
            group["YEAR"],
            group["FCFF"] / 1e9,
            marker="o",
            linewidth=1.6,
            color=color,
            label=label
        )

    ax.set_xticks(range(2026, 2032))
    ax.set_xlim(2026, 2031)
    ax.axhline(0, color="black", linewidth=0.7)

    ax.set_title(
        "Individual Company FCFF Evolution 2026-2031\n"
        f"All complete forecast companies: {company_count}"
    )

    ax.set_ylabel("FCFF (BRL Billion)")
    ax.set_xlabel("2026 Estimate | 2027-2031 Forecast")

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=7,
        ncol=max(1, int(np.ceil(company_count / 35)))
    )

    finish_08b(fig, "148_individual_fcff_evolution.png")

else:

    skip_08b(
        "148_individual_fcff_evolution.png",
        "No complete individual FCFF forecasts"
    )

# ============================================================
# 19. PLOT 149 - REVENUE CAGR
# ============================================================

ranking_chart_08b(
    "REVENUE_CAGR_PCT",
    "Revenue CAGR Ranking 2026-2031",
    "Projected Revenue CAGR (%)",
    "149_revenue_cagr_ranking.png",
    fmt="%.2f%%"
)

# ============================================================
# 20. PLOT 150 - EBITDA CAGR
# ============================================================

ranking_chart_08b(
    "EBITDA_CAGR_PCT",
    "EBITDA CAGR Ranking 2026-2031",
    "Projected EBITDA CAGR (%)",
    "150_ebitda_cagr_ranking.png",
    fmt="%.2f%%"
)

# ============================================================
# 21. PLOT 151 - EBIT CAGR
# ============================================================

ranking_chart_08b(
    "EBIT_CAGR_PCT",
    "EBIT CAGR Ranking 2026-2031",
    "Projected EBIT CAGR (%)",
    "151_ebit_cagr_ranking.png",
    fmt="%.2f%%"
)

# ============================================================
# 22. PLOT 152 - FCFF MARGIN
# ============================================================

ranking_chart_08b(
    "FCFF_MARGIN_PCT_2031",
    "Projected FCFF Margin Ranking - 2031",
    "FCFF / Revenue (%)",
    "152_fcff_margin_ranking.png",
    fmt="%.2f%%"
)

# ============================================================
# 23. PLOT 153 - CUMULATIVE FCFF
# ============================================================

ranking_chart_08b(
    "CUMULATIVE_FCFF_2027_2031",
    "Cumulative Nominal FCFF 2027-2031",
    "Cumulative FCFF (BRL Billion)",
    "153_cumulative_fcff_ranking.png",
    scale=1e9
)

# ============================================================
# 24. PLOT 154 - ENTERPRISE VALUE
# ============================================================

ranking_chart_08b(
    "ENTERPRISE_VALUE",
    "Illustrative Enterprise Value Ranking",
    "DCF Enterprise Value (BRL Billion)",
    "154_enterprise_value_ranking.png",
    scale=1e9
)

# ============================================================
# 25. PLOT 155 - EQUITY VALUE
# ============================================================

ranking_chart_08b(
    "EQUITY_VALUE_PROXY",
    "Equity Value Proxy Ranking",
    "Equity Value Proxy (BRL Billion)",
    "155_equity_value_ranking.png",
    scale=1e9
)

# ============================================================
# 26. PLOT 156 - ROIC VS WACC
# ============================================================

roic_data_08b = df_08b_ranking.dropna(
    subset=["ROIC_SCENARIO_PCT", "WACC_PCT"]
).copy()

if not roic_data_08b.empty:

    fig, ax = plt.subplots(figsize=(14, 10))

    spread_08b = (
        roic_data_08b["ROIC_SCENARIO_PCT"]
        - roic_data_08b["WACC_PCT"]
    )

    ax.scatter(
        roic_data_08b["WACC_PCT"],
        roic_data_08b["ROIC_SCENARIO_PCT"],
        c=np.where(
            spread_08b.ge(0),
            "#16876B",
            "#C0392B"
        ),
        s=85,
        alpha=0.8
    )

    lower = min(
        roic_data_08b["WACC_PCT"].min(),
        roic_data_08b["ROIC_SCENARIO_PCT"].min()
    )

    upper = max(
        roic_data_08b["WACC_PCT"].max(),
        roic_data_08b["ROIC_SCENARIO_PCT"].max()
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="gray",
        label="ROIC = WACC"
    )

    for _, row in roic_data_08b.iterrows():

        ax.annotate(
            str(row["CVM_CODE"]),
            (
                row["WACC_PCT"],
                row["ROIC_SCENARIO_PCT"]
            ),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7
        )

    ax.set_title("Historical ROIC vs Scenario WACC")
    ax.set_xlabel("Scenario WACC (%)")
    ax.set_ylabel("Historical ROIC Scenario (%)")
    ax.legend()

    finish_08b(fig, "156_roic_vs_wacc.png")

else:

    skip_08b(
        "156_roic_vs_wacc.png",
        "ROIC or WACC unavailable"
    )

# ============================================================
# 27. PLOT 157 - ECONOMIC VALUE SPREAD
# ============================================================

ranking_chart_08b(
    "ECONOMIC_VALUE_SPREAD_PROXY_PP",
    "Economic Value Spread Proxy Ranking",
    "Historical ROIC - Scenario WACC (pp)",
    "157_economic_value_spread_ranking.png"
)

# ============================================================
# 28. PLOT 158 - GROWTH VS CASH GENERATION
# ============================================================

scatter_08b(
    "REVENUE_CAGR_PCT",
    "FCFF_MARGIN_PCT_2031",
    "Growth vs Cash Generation Matrix",
    "Revenue CAGR 2026-2031 (%)",
    "Projected FCFF Margin 2031 (%)",
    "158_growth_cash_generation_matrix.png"
)

# ============================================================
# 29. PLOT 159 - PROFITABILITY VS LEVERAGE
# ============================================================

scatter_08b(
    "NET_DEBT_TO_EBITDA_PROXY",
    "EBIT_MARGIN_PCT_2031",
    "Profitability vs Historical Financial Leverage",
    "Historical Net Debt / EBITDA Proxy (x)",
    "Projected EBIT Margin 2031 (%)",
    "159_profitability_vs_leverage.png"
)

# ============================================================
# 30. PLOT 160 - BEAR CASE RESILIENCE
# ============================================================

ranking_chart_08b(
    "BEAR_RESILIENCE_PCT",
    "Bear Case Valuation Resilience",
    "Bear Enterprise Value / Base Enterprise Value (%)",
    "160_bear_case_resilience.png",
    fmt="%.2f%%"
)

# ============================================================
# 31. PLOT 161 - BULL CASE VALUATION POTENTIAL
# ============================================================

ranking_chart_08b(
    "BULL_EV_CHANGE_PCT",
    "Bull Case Enterprise Value Change",
    "Bull vs Base Modeled Enterprise Value (%)",
    "161_bull_case_valuation_potential.png",
    fmt="%.2f%%"
)

# ============================================================
# 32. PLOT 162 - SCENARIO DISPERSION
# ============================================================

ranking_chart_08b(
    "SCENARIO_DISPERSION_PCT",
    "Valuation Scenario Dispersion",
    "Scenario EV Range / Base EV (%)",
    "162_valuation_scenario_dispersion.png",
    fmt="%.2f%%",
    higher_is_better=False
)

# ============================================================
# 33. PLOT 163 - TERMINAL VALUE DEPENDENCE
# ============================================================

ranking_chart_08b(
    "TERMINAL_VALUE_SHARE_PCT",
    "Terminal Value Dependence Ranking",
    "PV Terminal Value / Enterprise Value (%)",
    "163_terminal_value_dependence_ranking.png",
    fmt="%.2f%%",
    higher_is_better=False
)

# ============================================================
# 34. PLOT 164 - CORPORATE INVESTMENT SCORE
# ============================================================

ranking_chart_08b(
    "INVESTMENT_SCORE",
    "Corporate Investment Screening Score",
    "Relative Multicriteria Score (0-100)",
    "164_corporate_investment_score.png",
    data=df_08b_scored
)

# ============================================================
# 35. PLOT 165 - SECTOR INVESTMENT SCREENING
# ============================================================

sector_plot_08b = df_08b_sector_summary.loc[
    df_08b_sector_summary["SCORED_COMPANIES"].ge(
        MINIMUM_SECTOR_POPULATION_08B
    )
].dropna(
    subset=["MEDIAN_INVESTMENT_SCORE"]
).sort_values("MEDIAN_INVESTMENT_SCORE")

if not sector_plot_08b.empty:

    fig, ax = plt.subplots(figsize=(15, 8))

    labels = (
        sector_plot_08b["CVM_SECTOR"].astype(str)
        + " (n="
        + sector_plot_08b["SCORED_COMPANIES"].astype(str)
        + ")"
    )

    bars = ax.barh(
        labels,
        sector_plot_08b["MEDIAN_INVESTMENT_SCORE"],
        color="#376996"
    )

    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xlim(0, 108)
    ax.set_title("Sector Financial Screening - Pilot Cohort")
    ax.set_xlabel("Median Relative Financial Score")

    finish_08b(fig, "165_sector_investment_screening.png")

else:

    skip_08b(
        "165_sector_investment_screening.png",
        "Insufficient scored companies per sector"
    )

# ============================================================
# 36. PLOT 166 - MULTICRITERIA HEATMAP
# ============================================================

if not df_08b_scored.empty:

    heatmap_08b = (
        df_08b_scored.set_index("COMPANY_LABEL")[
            score_columns_08b
        ]
        .rename(columns={
            "CASH_GENERATION_SCORE": "Cash",
            "PROFITABILITY_SCORE": "Profitability",
            "GROWTH_SCORE": "Growth",
            "VALUE_CREATION_SCORE": "Value Creation",
            "FINANCIAL_STRENGTH_SCORE": "Financial Strength",
            "RESILIENCE_SCORE": "Resilience"
        })
    )

    fig, ax = plt.subplots(
        figsize=(15, max(8, len(heatmap_08b) * 0.4 + 2))
    )

    sns.heatmap(
        heatmap_08b,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Percentile Score"}
    )

    ax.set_title("Corporate Investment Screening Heatmap")
    ax.set_xlabel("Financial Dimension")
    ax.set_ylabel("Company")

    finish_08b(fig, "166_investment_screening_heatmap.png")

else:

    skip_08b(
        "166_investment_screening_heatmap.png",
        "No complete multicriteria scores"
    )

# ============================================================
# 37. PLOT 167 - COMPLETE INVESTMENT SCORECARD
# ============================================================

if not df_08b_scored.empty:

    scorecard_08b = df_08b_scored[
        [
            "INVESTMENT_RANK",
            "COMPANY_LABEL",
            "INVESTMENT_SCORE",
            "REVENUE_CAGR_PCT",
            "FCFF_MARGIN_PCT_2031",
            "ECONOMIC_VALUE_SPREAD_PROXY_PP",
            "BEAR_RESILIENCE_PCT"
        ]
    ].copy()

    for column in scorecard_08b.columns[2:]:

        scorecard_08b[column] = (
            scorecard_08b[column].map(
                lambda value: f"{value:.2f}"
                if pd.notna(value)
                else "N/A"
            )
        )

    fig, ax = plt.subplots(
        figsize=(20, max(8, len(scorecard_08b) * 0.42 + 3))
    )

    ax.axis("off")

    ax.set_title(
        "Corporate Investment Scorecard - Complete Scored Cohort",
        fontsize=16,
        pad=20
    )

    table = ax.table(
        cellText=scorecard_08b.values,
        colLabels=[
            "Rank",
            "Company",
            "Score",
            "Revenue CAGR %",
            "FCFF Margin %",
            "ROIC-WACC pp",
            "Bear EV/Base EV %"
        ],
        colWidths=[
            0.06, 0.34, 0.10, 0.13,
            0.12, 0.12, 0.13
        ],
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.6)

    for (row, column), cell in table.get_celld().items():

        cell.set_edgecolor("#DCE3EA")

        if row == 0:

            cell.set_facecolor("#17324D")
            cell.set_text_props(
                color="white",
                weight="bold"
            )

        elif row % 2 == 0:

            cell.set_facecolor("#EEF3F8")

    finish_08b(fig, "167_corporate_investment_scorecard.png")

else:

    skip_08b(
        "167_corporate_investment_scorecard.png",
        "No complete multicriteria scores"
    )

# ============================================================
# 38. PLOT 168 - SCREENING DATA COVERAGE
# ============================================================

coverage_plot_08b = df_08b_coverage.sort_values(
    "COVERAGE_PCT"
)

fig, ax = plt.subplots(figsize=(16, 10))

bars = ax.barh(
    coverage_plot_08b["METRIC"],
    coverage_plot_08b["COVERAGE_PCT"],
    color="#376996"
)

ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.set_xlim(0, 110)
ax.set_title("Investment Screening Data Coverage")
ax.set_xlabel("Available / Eligible Companies (%)")

finish_08b(fig, "168_investment_screening_coverage.png")

# ============================================================
# 39. MATHEMATICAL VALIDATION
# ============================================================

validation_records_08b = []


def validate_08b(name, condition):

    condition = pd.Series(
        condition,
        dtype="boolean"
    ).dropna()

    total = len(condition)

    passed = int(condition.sum())

    validation_records_08b.append({
        "CHECK": name,
        "OBSERVATIONS": total,
        "PASSED": passed,
        "FAILED": total - passed,
        "STATUS": (
            "NOT_TESTED" if total == 0
            else "PASSED" if total == passed
            else "REVIEW"
        )
    })


validate_08b(
    "Complete eligible population preserved",
    [len(df_08b_ranking) == len(sources_08b["df_08_eligible"])]
)

validate_08b(
    "Unique company identifiers",
    ~df_08b_ranking.duplicated(KEYS_08B, keep=False)
)

validate_08b(
    "Score weights sum to 100 percent",
    [np.isclose(sum(WEIGHTS_08B.values()), 1)]
)

validate_08b(
    "Investment score within zero and 100",
    df_08b_scored["INVESTMENT_SCORE"].between(
        -1e-8, 100 + 1e-8
    )
)

validate_08b(
    "All scored companies have six inputs",
    df_08b_scored["SCORE_INPUTS_AVAILABLE"].eq(6)
)

validate_08b(
    "Scored companies have positive enterprise value",
    df_08b_scored["ENTERPRISE_VALUE"].gt(0)
)

validate_08b(
    "Scored companies have valid scenario ordering",
    ~df_08b_scored["SCENARIO_ORDER_REVIEW"]
)

recalculated_scores_08b = (
    df_08b_scored[score_columns_08b]
    .mul(pd.Series(WEIGHTS_08B), axis=1)
    .sum(axis=1, min_count=6)
)

validate_08b(
    "Weighted score mathematical identity",
    np.isclose(
        df_08b_scored["INVESTMENT_SCORE"],
        recalculated_scores_08b,
        rtol=1e-8,
        atol=1e-8
    )
)

validate_08b(
    "No infinite numeric results",
    [
        not np.isinf(
            df_08b_ranking.select_dtypes(
                include=[np.number]
            ).to_numpy(dtype=float, na_value=np.nan)
        ).any()
    ]
)

validate_08b(
    "Original source shapes preserved",
    [
        source.shape == source_shapes_08b[name]
        for name, source in sources_08b.items()
    ]
)

df_08b_validation = pd.DataFrame(validation_records_08b)

# ============================================================
# 40. SCORE WEIGHT SENSITIVITY
# ============================================================

# Alternative equal-weight score.
# This checks sensitivity to subjective initial weights.

df_08b_ranking["EQUAL_WEIGHT_SCORE"] = (
    df_08b_ranking[score_columns_08b]
    .sum(axis=1, min_count=6)
    / 6
)

df_08b_ranking["EQUAL_WEIGHT_RANK"] = (
    df_08b_ranking["EQUAL_WEIGHT_SCORE"]
    .rank(method="min", ascending=False)
    .astype("Int64")
)

df_08b_ranking["RANK_CHANGE_EQUAL_WEIGHTS"] = (
    df_08b_ranking["EQUAL_WEIGHT_RANK"]
    - df_08b_ranking["INVESTMENT_RANK"]
)

df_08b_weight_sensitivity = df_08b_ranking[
    KEYS_08B + [
        "COMPANY_NAME",
        "INVESTMENT_SCORE",
        "INVESTMENT_RANK",
        "EQUAL_WEIGHT_SCORE",
        "EQUAL_WEIGHT_RANK",
        "RANK_CHANGE_EQUAL_WEIGHTS"
    ]
].copy()

# ============================================================
# 41. REPORT EXPORTS
# ============================================================

df_08b_skipped_plots = pd.DataFrame(
    skipped_08b,
    columns=["PLOT", "REASON"]
)

reports_08b = {
    "08B_complete_investment_ranking.csv":
        df_08b_ranking,

    "08B_complete_scored_population.csv":
        df_08b_ranking.loc[
            df_08b_ranking["INVESTMENT_SCORE"].notna()
        ],

    "08B_individual_fcff_forecasts.csv":
        df_08b_forecast,

    "08B_score_methodology.csv":
        df_08b_score_methodology,

    "08B_sector_screening.csv":
        df_08b_sector_summary,

    "08B_data_coverage.csv":
        df_08b_coverage,

    "08B_population_summary.csv":
        df_08b_population,

    "08B_validation.csv":
        df_08b_validation,

    "08B_weight_sensitivity.csv":
        df_08b_weight_sensitivity,

    "08B_skipped_plots.csv":
        df_08b_skipped_plots
}

saved_reports_08b = []

if SAVE_OUTPUTS_08B:

    for filename, data in reports_08b.items():

        data.to_csv(
            REPORTS_DIR_08B / filename,
            index=False,
            encoding="utf-8-sig"
        )

        saved_reports_08b.append(filename)

        print(f"Report saved: {filename}")

# ============================================================
# 42. COMPLETE INVESTMENT RANKING
# ============================================================

display_columns_08b = [
    "INVESTMENT_RANK",
    "CVM_CODE",
    "COMPANY_NAME",
    "INVESTMENT_SCORE",
    "REVENUE_CAGR_PCT",
    "FCFF_MARGIN_PCT_2031",
    "ECONOMIC_VALUE_SPREAD_PROXY_PP",
    "BEAR_RESILIENCE_PCT"
]

print("\n" + "=" * 110)
print("COMPLETE CORPORATE INVESTMENT SCREENING")
print("=" * 110)

print(
    df_08b_ranking[display_columns_08b]
    .round(2)
    .to_string(index=False)
)

print("\nPOPULATION SUMMARY")
print(df_08b_population.to_string(index=False))

print("\nSCREENING COVERAGE")
print(df_08b_coverage.round(2).to_string(index=False))

print("\nMATHEMATICAL VALIDATION")
print(df_08b_validation.to_string(index=False))

# ============================================================
# 43. FINAL EXECUTION STATUS
# ============================================================

validation_failures_08b = int(
    df_08b_validation["FAILED"].sum()
)

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 08B")
print("=" * 90)

print(
    "Corporate financial population: "
    f"{len(sources_08b['df_08_financial'])}"
)

print(f"DCF eligible companies: {len(df_08b_ranking)}")

print(
    "Completed Base Case valuations: "
    f"{df_08b_ranking['BASE_VALUATION_AVAILABLE'].sum()}"
)

print(
    "Complete investment score population: "
    f"{len(df_08b_scored)}"
)

print(
    "Companies without complete score: "
    f"{len(df_08b_ranking) - len(df_08b_scored)}"
)

print(
    "Scenario ordering reviews: "
    f"{df_08b_ranking['SCENARIO_ORDER_REVIEW'].sum()}"
)

print(
    "Generic beta inputs: "
    f"{df_08b_ranking['BETA_SOURCE'].eq('GENERIC_PILOT_MARKET_MEDIAN').sum()}"
)

print(f"Generated plots: {len(generated_08b)}")
print(f"Skipped plots: {len(skipped_08b)}")
print(f"Reports saved: {len(saved_reports_08b)}")
print(f"Validation failures: {validation_failures_08b}")

print(
    "Validation checks not tested: "
    f"{df_08b_validation['STATUS'].eq('NOT_TESTED').sum()}"
)

print(f"Output files saved: {SAVE_OUTPUTS_08B}")
print(f"Execution time: {time.perf_counter() - start_08b:.2f}s")

print("Additional API requests: NO")
print("Original source modified: NO")
print("Machine learning forecast: NO")
print("Market investment return validated: NO")
print("Investment recommendation ready: NO")

print("=" * 90)

if validation_failures_08b > 0:

    print("STATUS: SCREENING VALIDATION REVIEW REQUIRED")

elif df_08b_scored.empty:

    print(
        "STATUS: INDIVIDUAL RANKINGS COMPLETED - "
        "COMPOSITE SCORE UNAVAILABLE"
    )

else:

    print(
        "STATUS: PRELIMINARY INVESTMENT SCREENING COMPLETED"
    )

print("=" * 90)