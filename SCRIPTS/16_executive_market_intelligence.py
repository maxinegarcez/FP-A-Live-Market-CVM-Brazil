# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 16:48:12 2026

@author: maxin
"""

"""
===============================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 16 - EXECUTIVE MARKET INTELLIGENCE
===============================================================================

Executive consolidation of:
    Market Intelligence
    Equity Research
    Fundamental Valuation
    Investment Outlook 2031
    Risk Analytics
    Sector Intelligence
    Model Governance

Visual identity:
    Black / Graphite / Petroleum Blue
    Cyan / Emerald / Turquoise / Blue / Purple

No external downloads.
No dependency installation.
No previous script execution.
No valuation recalculation.
No Plotly.
No Dash.
===============================================================================
"""

import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython import get_ipython
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


# =============================================================================
# 01. CONFIGURATION
# =============================================================================

START_TIME_16 = time.time()

SAVE_OUTPUTS_16 = True
SHOW_PLOTS_16 = True

PROJECT_ROOT_16 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_16 = PROJECT_ROOT_16 / "OUTPUT" / "REPORTS"
PLOTS_DIR_16 = PROJECT_ROOT_16 / "OUTPUT" / "PLOTS"

REPORTS_DIR_16.mkdir(parents=True, exist_ok=True)
PLOTS_DIR_16.mkdir(parents=True, exist_ok=True)

BASE_YEAR_16 = 2026
TARGET_YEAR_16 = 2031

generated_plots_16 = []
saved_reports_16 = []
validation_records_16 = []
warning_records_16 = []

print("=" * 100)
print("SCRIPT 16 - EXECUTIVE MARKET INTELLIGENCE")
print("=" * 100)
print("Execution timestamp:", datetime.now())
print("Save outputs:", SAVE_OUTPUTS_16)
print("External downloads: NO")
print("Dependency installation: NO")
print("Valuation recalculation: NO")
print("Plotly / Dash: NO")


# =============================================================================
# 02. EXECUTIVE VISUAL IDENTITY
# =============================================================================

PALETTE_16 = {

    "BACKGROUND": "#080C12",
    "PANEL": "#111C29",
    "PANEL_SECONDARY": "#142334",
    "BORDER": "#24364B",
    "GRID": "#233244",

    "TEXT": "#E2E8F0",
    "MUTED": "#94A3B8",
    "SUBTLE": "#64748B",

    "CYAN": "#22D3EE",
    "BLUE": "#3B82F6",
    "SKY": "#38BDF8",
    "TEAL": "#2DD4BF",
    "GREEN": "#34D399",
    "EMERALD": "#10B981",

    "PURPLE": "#A78BFA",
    "VIOLET": "#8B5CF6",
    "INDIGO": "#6366F1",

    "UNAVAILABLE": "#475569"

}

ACCENT_SEQUENCE_16 = [

    PALETTE_16["CYAN"],
    PALETTE_16["TEAL"],
    PALETTE_16["BLUE"],
    PALETTE_16["PURPLE"],
    PALETTE_16["GREEN"],
    PALETTE_16["INDIGO"],
    PALETTE_16["SKY"],
    PALETTE_16["VIOLET"]

]

SCENARIO_COLORS_16 = {

    "BEAR": PALETTE_16["PURPLE"],
    "BASE": PALETTE_16["CYAN"],
    "BULL": PALETTE_16["GREEN"]

}

STYLE_16 = {

    "figure.facecolor": PALETTE_16["BACKGROUND"],
    "axes.facecolor": PALETTE_16["PANEL"],
    "axes.edgecolor": PALETTE_16["BORDER"],
    "axes.labelcolor": PALETTE_16["TEXT"],
    "axes.titlecolor": PALETTE_16["TEXT"],

    "text.color": PALETTE_16["TEXT"],

    "xtick.color": PALETTE_16["MUTED"],
    "ytick.color": PALETTE_16["MUTED"],

    "grid.color": PALETTE_16["GRID"],
    "grid.alpha": 0.45,

    "font.family": "DejaVu Sans",
    "font.size": 10,

    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,

    "legend.facecolor": PALETTE_16["PANEL"],
    "legend.edgecolor": PALETTE_16["BORDER"],
    "legend.labelcolor": PALETTE_16["TEXT"],

    "savefig.facecolor": PALETTE_16["BACKGROUND"],
    "savefig.edgecolor": PALETTE_16["BACKGROUND"],

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.unicode_minus": True

}


# =============================================================================
# 03. MEMORY AND SOURCE VALIDATION
# =============================================================================

shell_16 = get_ipython()

namespace_16 = dict(globals())

if shell_16 is not None:

    namespace_16.update(
        getattr(shell_16, "user_global_ns", {})
    )

    namespace_16.update(
        getattr(shell_16, "user_ns", {})
    )


def load_source_16(name, required=False):

    obj = namespace_16.get(name)

    if isinstance(obj, pd.DataFrame):

        print(
            f"[SOURCE] {name:<42s} "
            f"| {len(obj):>8,} records"
        )

        return obj.copy(deep=True)

    if required:

        raise RuntimeError(
            f"Required source unavailable: {name}"
        )

    warning_records_16.append({

        "SOURCE": name,
        "WARNING": "OPTIONAL_SOURCE_UNAVAILABLE"

    })

    print(f"[OPTIONAL SOURCE UNAVAILABLE] {name}")

    return pd.DataFrame()


print("\n" + "=" * 100)
print("SOURCE INVENTORY")
print("=" * 100)

df_16_outlook_source = load_source_16(
    "df_15c_outlook",
    required=True
)

df_16_valuation_source = load_source_16(
    "df_15c_valuation",
    required=True
)

df_16_forecast_source = load_source_16(
    "df_15c_forecast",
    required=True
)

df_16_wacc_source = load_source_16(
    "df_15c_wacc",
    required=True
)

df_16_validation_source = load_source_16(
    "df_15c_validation",
    required=True
)

df_16_sector_source = load_source_16(
    "df_15c_sector_outlook"
)

df_16_governance_source = load_source_16(
    "df_15c_governance"
)

df_16_economic_warnings = load_source_16(
    "df_15c_warnings"
)

df_16_exclusions_source = load_source_16(
    "df_15c_exclusions"
)

df_16_risk_source = load_source_16(
    "df_15_individual_risk"
)

df_16_technical_source = load_source_16(
    "df_10_technical"
)

df_16_macro_source = load_source_16(
    "df_macro_summary"
)

df_16_fundamentals_source = load_source_16(
    "df_15b1_fundamentals"
)

if df_16_fundamentals_source.empty:

    df_16_fundamentals_source = load_source_16(
        "df_15b_fundamentals"
    )


required_columns_16 = [

    "TICKER",
    "COMPANY",
    "SECTOR",
    "CURRENT_PRICE",
    "FUNDAMENTAL_COMPLETE",
    "TARGET_2026_BASE",
    "TARGET_2031_BEAR",
    "TARGET_2031_BASE",
    "TARGET_2031_BULL",
    "UPSIDE_2031_BASE_PCT",
    "EXPECTED_PRICE_CAGR_PCT",
    "SCENARIO_RANK",
    "VALUATION_STATUS",
    "PRODUCTION_READY"

]

missing_columns_16 = [

    column

    for column in required_columns_16

    if column not in df_16_outlook_source.columns

]

if missing_columns_16:

    raise RuntimeError(

        "Missing required outlook columns: "

        + ", ".join(missing_columns_16)

    )

if not df_16_outlook_source["TICKER"].is_unique:

    raise RuntimeError(
        "Duplicated tickers in Script 15C outlook."
    )

if "STATUS" not in df_16_validation_source.columns:

    raise RuntimeError(
        "Previous validation status unavailable."
    )

if df_16_validation_source["STATUS"].astype(str).str.upper().isin(
    ["FAILED", "FAIL"]
).any():

    raise RuntimeError(
        "Script 15C contains validation failures."
    )


# =============================================================================
# 04. AUXILIARY FUNCTIONS
# =============================================================================

def number_16(value):

    try:

        result = float(value)

        return result if np.isfinite(result) else np.nan

    except Exception:

        return np.nan


def boolean_16(value):

    if pd.isna(value):

        return False

    if isinstance(value, str):

        return value.strip().upper() in {
            "TRUE", "YES", "1"
        }

    return bool(value)


def ticker_16(value):

    return str(value).replace(".SA", "")


def fmt_price_16(value):

    value = number_16(value)

    if not np.isfinite(value):

        return "N/A"

    return f"{value:,.2f}"


def fmt_pct_16(value, signed=False):

    value = number_16(value)

    if not np.isfinite(value):

        return "N/A"

    if signed:

        return f"{value:+.1f}%"

    return f"{value:.1f}%"


def fmt_number_16(value, decimals=2):

    value = number_16(value)

    if not np.isfinite(value):

        return "N/A"

    return f"{value:,.{decimals}f}"


def pct_axis_16(value, position=None):

    return f"{value:.0f}%"


def direction_color_16(value):

    value = number_16(value)

    if not np.isfinite(value):

        return PALETTE_16["SUBTLE"]

    if value >= 0:

        return PALETTE_16["GREEN"]

    return PALETTE_16["PURPLE"]


def validate_16(name, condition):

    validation_records_16.append({

        "VALIDATION": name,

        "STATUS": "PASSED" if bool(condition) else "FAILED"

    })


def save_report_16(frame, filename):

    if not SAVE_OUTPUTS_16:

        return

    path = REPORTS_DIR_16 / filename

    frame.to_csv(

        path,
        index=False,
        encoding="utf-8-sig"

    )

    saved_reports_16.append(str(path))


def style_axis_16(ax, title, grid_axis="y"):

    ax.set_facecolor(PALETTE_16["PANEL"])

    ax.set_title(

        title,

        loc="left",

        pad=14,

        fontweight="bold"

    )

    ax.grid(

        axis=grid_axis,

        alpha=0.35,

        linewidth=0.7

    )

    ax.set_axisbelow(True)

    ax.tick_params(

        axis="both",

        length=0,

        pad=7

    )

    for spine in ax.spines.values():

        spine.set_color(PALETTE_16["BORDER"])


def empty_panel_16(ax, message):

    ax.set_xticks([])
    ax.set_yticks([])

    ax.text(

        0.5,
        0.5,
        message,

        transform=ax.transAxes,

        ha="center",
        va="center",

        color=PALETTE_16["MUTED"],

        fontsize=12

    )


def dashboard_header_16(fig, number, title, subtitle):

    fig.text(

        0.045,
        0.963,

        f"MARKET INTELLIGENCE  /  BRAZIL  /  {number}",

        color=PALETTE_16["CYAN"],

        fontsize=10,

        fontweight="bold"

    )

    fig.text(

        0.045,
        0.925,

        title,

        fontsize=25,

        fontweight="bold",

        color=PALETTE_16["TEXT"]

    )

    fig.text(

        0.045,
        0.894,

        subtitle,

        fontsize=11,

        color=PALETTE_16["MUTED"]

    )

    fig.text(

        0.955,
        0.958,

        "FP&A  /  EQUITY RESEARCH",

        ha="right",

        fontsize=9,

        color=PALETTE_16["MUTED"]

    )


def dashboard_footer_16(fig):

    fig.text(

        0.045,
        0.023,

        "Sources: CVM | Market data | Scripts 15B1 and 15C"
        "  •  Preliminary scenario analysis",

        fontsize=9,

        color=PALETTE_16["SUBTLE"]

    )

    fig.text(

        0.955,
        0.023,

        "Not a validated investment recommendation",

        ha="right",

        fontsize=9,

        color=PALETTE_16["PURPLE"]

    )


def finish_dashboard_16(fig, filename):

    dashboard_footer_16(fig)

    if SAVE_OUTPUTS_16:

        path = PLOTS_DIR_16 / filename

        fig.savefig(

            path,

            dpi=300,

            facecolor=PALETTE_16["BACKGROUND"],

            bbox_inches="tight",

            pad_inches=0.25

        )

        generated_plots_16.append(str(path))

    if SHOW_PLOTS_16:

        plt.show()

    plt.close(fig)


def kpi_card_16(ax, label, value, detail, color):

    ax.set_axis_off()

    card = FancyBboxPatch(

        (0.015, 0.04),

        0.97,
        0.92,

        boxstyle="round,pad=0.012,rounding_size=0.035",

        transform=ax.transAxes,

        facecolor=PALETTE_16["PANEL"],

        edgecolor=PALETTE_16["BORDER"],

        linewidth=1

    )

    ax.add_patch(card)

    ax.plot(

        [0.07, 0.07],

        [0.18, 0.82],

        transform=ax.transAxes,

        color=color,

        linewidth=3,

        solid_capstyle="round"

    )

    ax.text(

        0.12,
        0.75,

        label.upper(),

        transform=ax.transAxes,

        color=PALETTE_16["MUTED"],

        fontsize=10,

        fontweight="bold"

    )

    ax.text(

        0.12,
        0.43,

        str(value),

        transform=ax.transAxes,

        color=color,

        fontsize=28,

        fontweight="bold"

    )

    ax.text(

        0.12,
        0.16,

        detail,

        transform=ax.transAxes,

        color=PALETTE_16["MUTED"],

        fontsize=9

    )


# =============================================================================
# 05. CONSOLIDATED EXECUTIVE MARKET PANEL
# =============================================================================

df_16_market_overview = df_16_outlook_source.copy()

optional_numeric_columns_16 = [

    "BETA",
    "ANNUAL_VOLATILITY_PCT",
    "HISTORICAL_VAR_99_PCT",
    "HISTORICAL_CVAR_99_PCT",
    "MAX_DRAWDOWN_PCT",
    "WACC_PCT",
    "COST_OF_EQUITY_PCT",
    "ROIC_PROXY_PCT",
    "ROE_PROXY_PCT",
    "ROIC_WACC_SPREAD_PP",
    "MARGIN_OF_SAFETY_PCT",
    "CURRENT_INTRINSIC_UPSIDE_PCT",
    "TERMINAL_VALUE_SHARE_PCT",
    "MARKET_CAP_SCENARIO",
    "PROJECTED_DIVIDENDS_PER_SHARE",
    "TOTAL_RETURN_SCENARIO_PCT"

]

for column_16 in optional_numeric_columns_16:

    if column_16 not in df_16_market_overview.columns:

        df_16_market_overview[column_16] = np.nan

numeric_columns_16 = optional_numeric_columns_16 + [

    "CURRENT_PRICE",
    "TARGET_2026_BASE",
    "TARGET_2031_BEAR",
    "TARGET_2031_BASE",
    "TARGET_2031_BULL",
    "UPSIDE_2031_BASE_PCT",
    "EXPECTED_PRICE_CAGR_PCT",
    "SCENARIO_RANK"

]

for column_16 in numeric_columns_16:

    df_16_market_overview[column_16] = pd.to_numeric(

        df_16_market_overview[column_16],

        errors="coerce"

    ).replace(

        [np.inf, -np.inf],

        np.nan

    )

df_16_market_overview["FUNDAMENTAL_COMPLETE"] = (

    df_16_market_overview["FUNDAMENTAL_COMPLETE"]

    .map(boolean_16)

)

df_16_market_overview["SHORT_TICKER"] = (

    df_16_market_overview["TICKER"]

    .map(ticker_16)

)

df_16_market_overview["HAS_PRICE_TARGET"] = (

    df_16_market_overview["TARGET_2031_BASE"].notna()

    &

    df_16_market_overview["TARGET_2031_BASE"].gt(0)

)

df_16_market_overview["HAS_RANKED_TARGET"] = (

    df_16_market_overview["SCENARIO_RANK"].notna()

    &

    df_16_market_overview["HAS_PRICE_TARGET"]

)

df_16_market_overview["SCENARIO_COMPLETE"] = (

    df_16_market_overview[

        [

            "TARGET_2031_BEAR",
            "TARGET_2031_BASE",
            "TARGET_2031_BULL"

        ]

    ].notna().all(axis=1)

)

df_16_market_overview["RESEARCH_STATUS"] = np.select(

    [

        ~df_16_market_overview["FUNDAMENTAL_COMPLETE"],

        ~df_16_market_overview["HAS_PRICE_TARGET"],

        ~df_16_market_overview["HAS_RANKED_TARGET"]

    ],

    [

        "INCOMPLETE_FUNDAMENTALS",

        "PRICE_TARGET_UNAVAILABLE",

        "VALUATION_REVIEW_REQUIRED"

    ],

    default="PRELIMINARY_RANKED_SCENARIO"

)

df_16_market_overview["VALIDATED_INVESTMENT_TARGET"] = False

df_16_market_overview["PRODUCTION_READY"] = False

df_16_market_overview = (

    df_16_market_overview.sort_values(

        ["SCENARIO_RANK", "TICKER"],

        na_position="last"

    ).reset_index(drop=True)

)

df_16_investment_ranking = (

    df_16_market_overview.loc[

        df_16_market_overview["HAS_RANKED_TARGET"]

    ].copy()

)

df_16_pending_companies = (

    df_16_market_overview.loc[

        ~df_16_market_overview["HAS_RANKED_TARGET"]

    ].copy()

)

TOTAL_COMPANIES_16 = len(df_16_market_overview)

COMPLETE_FUNDAMENTALS_16 = int(

    df_16_market_overview["FUNDAMENTAL_COMPLETE"].sum()

)

PRICE_TARGETS_16 = int(

    df_16_market_overview["HAS_PRICE_TARGET"].sum()

)

RANKED_COMPANIES_16 = len(

    df_16_investment_ranking

)

POSITIVE_UPSIDE_16 = int(

    df_16_investment_ranking[

        "UPSIDE_2031_BASE_PCT"

    ].gt(0).sum()

)

NEGATIVE_UPSIDE_16 = int(

    df_16_investment_ranking[

        "UPSIDE_2031_BASE_PCT"

    ].lt(0).sum()

)

FUNDAMENTAL_COVERAGE_16 = (

    COMPLETE_FUNDAMENTALS_16

    / TOTAL_COMPANIES_16 * 100

    if TOTAL_COMPANIES_16 else 0

)

TARGET_COVERAGE_16 = (

    PRICE_TARGETS_16

    / TOTAL_COMPANIES_16 * 100

    if TOTAL_COMPANIES_16 else 0

)


# =============================================================================
# 06. FINANCIAL INTELLIGENCE
# =============================================================================

financial_metrics_16 = [

    "REVENUE",
    "EBIT",
    "DA",
    "CAPEX",
    "GROSS_DEBT",
    "NET_DEBT",
    "OPERATING_NWC",
    "TOTAL_EQUITY",
    "NET_INCOME",
    "REVENUE_GROWTH_PCT"

]

df_16_financial_intelligence = (

    df_16_market_overview[

        [

            "TICKER",
            "COMPANY",
            "SECTOR",
            "METHOD",
            "FUNDAMENTAL_COMPLETE"

        ]

    ].copy()

)

if (

    not df_16_fundamentals_source.empty

    and "TICKER" in df_16_fundamentals_source.columns

    and df_16_fundamentals_source["TICKER"].is_unique

):

    available_financial_metrics_16 = [

        column

        for column in financial_metrics_16

        if column in df_16_fundamentals_source.columns

    ]

    df_16_financial_intelligence = (

        df_16_financial_intelligence.merge(

            df_16_fundamentals_source[

                ["TICKER"] + available_financial_metrics_16

            ],

            on="TICKER",

            how="left",

            validate="one_to_one"

        )

    )

for column_16 in financial_metrics_16:

    if column_16 not in df_16_financial_intelligence.columns:

        df_16_financial_intelligence[column_16] = np.nan

    df_16_financial_intelligence[column_16] = pd.to_numeric(

        df_16_financial_intelligence[column_16],

        errors="coerce"

    )

corporate_mask_16 = (

    df_16_financial_intelligence["METHOD"]

    .eq("FCFF_DCF")

    &

    df_16_financial_intelligence["FUNDAMENTAL_COMPLETE"]

)

bank_mask_16 = (

    df_16_financial_intelligence["METHOD"]

    .eq("RESIDUAL_INCOME")

    &

    df_16_financial_intelligence["FUNDAMENTAL_COMPLETE"]

)

df_16_financial_intelligence["EBITDA"] = np.nan

df_16_financial_intelligence.loc[

    corporate_mask_16,

    "EBITDA"

] = (

    df_16_financial_intelligence["EBIT"]

    + df_16_financial_intelligence["DA"]

)

df_16_financial_intelligence["EBITDA_MARGIN_PCT"] = np.nan

valid_revenue_mask_16 = (

    corporate_mask_16

    &

    df_16_financial_intelligence["REVENUE"].gt(0)

)

df_16_financial_intelligence.loc[

    valid_revenue_mask_16,

    "EBITDA_MARGIN_PCT"

] = (

    df_16_financial_intelligence["EBITDA"]

    / df_16_financial_intelligence["REVENUE"]

    * 100

)

df_16_financial_intelligence["NET_DEBT_TO_EBITDA"] = np.nan

valid_ebitda_mask_16 = (

    corporate_mask_16

    &

    df_16_financial_intelligence["EBITDA"].gt(0)

)

df_16_financial_intelligence.loc[

    valid_ebitda_mask_16,

    "NET_DEBT_TO_EBITDA"

] = (

    df_16_financial_intelligence["NET_DEBT"]

    / df_16_financial_intelligence["EBITDA"]

)

df_16_financial_intelligence["BANK_ROE_PROXY_PCT"] = np.nan

valid_equity_mask_16 = (

    bank_mask_16

    &

    df_16_financial_intelligence["TOTAL_EQUITY"].gt(0)

)

df_16_financial_intelligence.loc[

    valid_equity_mask_16,

    "BANK_ROE_PROXY_PCT"

] = (

    df_16_financial_intelligence["NET_INCOME"]

    / df_16_financial_intelligence["TOTAL_EQUITY"]

    * 100

)


# =============================================================================
# 07. SECTOR INTELLIGENCE
# =============================================================================

sector_records_16 = []

for sector_16, group_16 in df_16_market_overview.groupby(

    "SECTOR",

    dropna=False

):

    ranked_16 = group_16.loc[

        group_16["HAS_RANKED_TARGET"]

    ]

    sector_records_16.append({

        "SECTOR": sector_16,

        "COMPANIES": len(group_16),

        "COMPLETE_FUNDAMENTALS": int(

            group_16["FUNDAMENTAL_COMPLETE"].sum()

        ),

        "RANKED_COMPANIES": len(ranked_16),

        "TARGET_COVERAGE_PCT":

            len(ranked_16) / len(group_16) * 100,

        "MEDIAN_UPSIDE_2031_PCT":

            ranked_16["UPSIDE_2031_BASE_PCT"].median(),

        "MEDIAN_EXPECTED_PRICE_CAGR_PCT":

            ranked_16["EXPECTED_PRICE_CAGR_PCT"].median(),

        "MEDIAN_VOLATILITY_PCT":

            group_16["ANNUAL_VOLATILITY_PCT"].median(),

        "MEDIAN_BETA":

            group_16["BETA"].median(),

        "SECTOR_REPRESENTATIVENESS":

            "SINGLE_COMPANY_SAMPLE"

            if len(group_16) == 1

            else "MULTIPLE_COMPANY_SAMPLE"

    })

df_16_sector_intelligence = pd.DataFrame(

    sector_records_16

).sort_values(

    "MEDIAN_UPSIDE_2031_PCT",

    ascending=False,

    na_position="last"

)


# =============================================================================
# 08. RISK INTELLIGENCE
# =============================================================================

risk_columns_16 = [

    "TICKER",
    "COMPANY",
    "SECTOR",
    "BETA",
    "ANNUAL_VOLATILITY_PCT",
    "HISTORICAL_VAR_99_PCT",
    "HISTORICAL_CVAR_99_PCT",
    "MAX_DRAWDOWN_PCT",
    "EXPECTED_PRICE_CAGR_PCT",
    "UPSIDE_2031_BASE_PCT",
    "WACC_PCT",
    "COST_OF_EQUITY_PCT",
    "HAS_RANKED_TARGET"

]

df_16_risk_intelligence = (

    df_16_market_overview[risk_columns_16].copy()

)

df_16_risk_intelligence["PRICE_CAGR_TO_VOLATILITY_PROXY"] = (

    np.where(

        df_16_risk_intelligence["ANNUAL_VOLATILITY_PCT"].gt(0),

        df_16_risk_intelligence["EXPECTED_PRICE_CAGR_PCT"]

        / df_16_risk_intelligence["ANNUAL_VOLATILITY_PCT"],

        np.nan

    )

)

# This is not a Sharpe ratio.
# Expected price CAGR excludes corporate dividends.


# =============================================================================
# 09. MODEL GOVERNANCE
# =============================================================================

df_16_governance = pd.DataFrame([

    {

        "COMPONENT": "Investment universe",

        "STATUS": "AVAILABLE",

        "DETAIL": f"{TOTAL_COMPANIES_16} companies"

    },

    {

        "COMPONENT": "Fundamental accounting coverage",

        "STATUS": "PARTIAL",

        "DETAIL":

            f"{COMPLETE_FUNDAMENTALS_16}/{TOTAL_COMPANIES_16}"

    },

    {

        "COMPONENT": "Price target coverage",

        "STATUS": "PARTIAL",

        "DETAIL":

            f"{PRICE_TARGETS_16}/{TOTAL_COMPANIES_16}"

    },

    {

        "COMPONENT": "Official share quantity units",

        "STATUS": "NOT_VERIFIED",

        "DETAIL": "Per-share valuations remain preliminary"

    },

    {

        "COMPONENT": "Share economic rights",

        "STATUS": "NOT_VERIFIED",

        "DETAIL": "Dual-class valuation assumptions"

    },

    {

        "COMPONENT": "Economic valuation warnings",

        "STATUS": "REVIEW_REQUIRED",

        "DETAIL": f"{len(df_16_economic_warnings)} records"

    },

    {

        "COMPONENT": "Valuation arithmetic",

        "STATUS": "PASSED",

        "DETAIL": "Inherited Script 15C validation"

    },

    {

        "COMPONENT": "Machine learning contribution",

        "STATUS": "NOT_APPROVED",

        "DETAIL": "No ML forecast included"

    },

    {

        "COMPONENT": "Production investment valuation",

        "STATUS": "NOT_APPROVED",

        "DETAIL": "Zero validated investment targets"

    },

    {

        "COMPONENT": "Portfolio optimization",

        "STATUS": "NOT_RECALCULATED",

        "DETAIL": "Historical optimization remains in Script 12"

    },

    {

        "COMPONENT": "Macroeconomic intelligence",

        "STATUS": "SOURCE_INVENTORY_ONLY",

        "DETAIL": "Previous macroeconomic outputs retained"

    },

    {

        "COMPONENT": "Technical analysis",

        "STATUS": "SOURCE_INVENTORY_ONLY",

        "DETAIL": "Previous technical outputs retained"

    }

])


# =============================================================================
# 10. EXECUTIVE KPI SUMMARY
# =============================================================================

df_16_kpi_summary = pd.DataFrame([

    {

        "METRIC": "Investment companies",

        "VALUE": TOTAL_COMPANIES_16

    },

    {

        "METRIC": "Complete fundamentals",

        "VALUE": COMPLETE_FUNDAMENTALS_16

    },

    {

        "METRIC": "Fundamental coverage percentage",

        "VALUE": FUNDAMENTAL_COVERAGE_16

    },

    {

        "METRIC": "Companies with 2031 price targets",

        "VALUE": PRICE_TARGETS_16

    },

    {

        "METRIC": "Price target coverage percentage",

        "VALUE": TARGET_COVERAGE_16

    },

    {

        "METRIC": "Ranked companies",

        "VALUE": RANKED_COMPANIES_16

    },

    {

        "METRIC": "Positive upside companies",

        "VALUE": POSITIVE_UPSIDE_16

    },

    {

        "METRIC": "Negative upside companies",

        "VALUE": NEGATIVE_UPSIDE_16

    },

    {

        "METRIC": "Economic warning records",

        "VALUE": len(df_16_economic_warnings)

    },

    {

        "METRIC": "Validated investment targets",

        "VALUE": 0

    }

])


# =============================================================================
# 11. DASHBOARD 357 - MARKET INTELLIGENCE OVERVIEW
# =============================================================================

with plt.rc_context(STYLE_16):

    fig = plt.figure(figsize=(20, 13))

    dashboard_header_16(

        fig,

        "01",

        "Brazilian Equity Market Overview",

        "Investment universe | Market prices | Fundamental coverage"
        " | 2031 valuation outlook"

    )

    grid = fig.add_gridspec(

        2,
        4,

        height_ratios=[1, 5.2],

        left=0.045,
        right=0.955,
        bottom=0.075,
        top=0.855,

        hspace=0.23,
        wspace=0.12

    )

    kpi_card_16(

        fig.add_subplot(grid[0, 0]),

        "Investment universe",

        TOTAL_COMPANIES_16,

        "B3 listed companies",

        PALETTE_16["CYAN"]

    )

    kpi_card_16(

        fig.add_subplot(grid[0, 1]),

        "Fundamental coverage",

        f"{FUNDAMENTAL_COVERAGE_16:.0f}%",

        f"{COMPLETE_FUNDAMENTALS_16} complete companies",

        PALETTE_16["TEAL"]

    )

    kpi_card_16(

        fig.add_subplot(grid[0, 2]),

        "Price target coverage",

        f"{TARGET_COVERAGE_16:.0f}%",

        f"{PRICE_TARGETS_16} preliminary targets",

        PALETTE_16["BLUE"]

    )

    kpi_card_16(

        fig.add_subplot(grid[0, 3]),

        "Positive upside",

        POSITIVE_UPSIDE_16,

        f"{NEGATIVE_UPSIDE_16} negative scenarios",

        PALETTE_16["PURPLE"]

    )

    ax = fig.add_subplot(grid[1, :])

    ax.set_axis_off()

    table_data_16 = []

    for _, row in df_16_market_overview.iterrows():

        status = row["RESEARCH_STATUS"]

        if status == "PRELIMINARY_RANKED_SCENARIO":

            status = "Preliminary"

        elif status == "INCOMPLETE_FUNDAMENTALS":

            status = "Incomplete fundamentals"

        elif status == "PRICE_TARGET_UNAVAILABLE":

            status = "Target unavailable"

        else:

            status = "Review required"

        table_data_16.append([

            row["SHORT_TICKER"],

            str(row["SECTOR"]),

            fmt_price_16(row["CURRENT_PRICE"]),

            fmt_price_16(row["TARGET_2026_BASE"]),

            fmt_price_16(row["TARGET_2031_BASE"]),

            fmt_pct_16(

                row["UPSIDE_2031_BASE_PCT"],

                signed=True

            ),

            fmt_pct_16(

                row["EXPECTED_PRICE_CAGR_PCT"],

                signed=True

            ),

            fmt_pct_16(

                row["ANNUAL_VOLATILITY_PCT"]

            ),

            status

        ])

    headers_16 = [

        "Ticker",

        "Sector",

        "Market BRL",

        "Intrinsic BRL",

        "2031 BRL",

        "Upside",

        "Price CAGR",

        "Volatility",

        "Research status"

    ]

    table = ax.table(

        cellText=table_data_16,

        colLabels=headers_16,

        cellLoc="center",

        colLoc="center",

        colWidths=[

            0.075,
            0.185,
            0.095,
            0.095,
            0.095,
            0.085,
            0.085,
            0.085,
            0.20

        ],

        bbox=[0, 0, 1, 1]

    )

    table.auto_set_font_size(False)

    table.set_fontsize(10)

    for (r, c), cell in table.get_celld().items():

        cell.set_edgecolor(PALETTE_16["BORDER"])

        cell.set_linewidth(0.45)

        if r == 0:

            cell.set_facecolor(

                PALETTE_16["PANEL_SECONDARY"]

            )

            cell.get_text().set_color(

                PALETTE_16["CYAN"]

            )

            cell.get_text().set_fontweight("bold")

        else:

            cell.set_facecolor(

                PALETTE_16["PANEL"]

                if r % 2

                else PALETTE_16["BACKGROUND"]

            )

            cell.get_text().set_color(

                PALETTE_16["TEXT"]

            )

            if c == 0:

                cell.get_text().set_color(

                    PALETTE_16["CYAN"]

                )

                cell.get_text().set_fontweight("bold")

            if c == 5:

                value = df_16_market_overview.iloc[

                    r - 1

                ]["UPSIDE_2031_BASE_PCT"]

                cell.get_text().set_color(

                    direction_color_16(value)

                )

                cell.get_text().set_fontweight("bold")

            if c == 8:

                has_target = df_16_market_overview.iloc[

                    r - 1

                ]["HAS_RANKED_TARGET"]

                cell.get_text().set_color(

                    PALETTE_16["TEAL"]

                    if has_target

                    else PALETTE_16["MUTED"]

                )

    finish_dashboard_16(

        fig,

        "357_executive_market_intelligence_overview.png"

    )


# =============================================================================
# 12. DASHBOARD 358 - VALUATION AND INVESTMENT OUTLOOK
# =============================================================================

with plt.rc_context(STYLE_16):

    fig = plt.figure(figsize=(20, 13))

    dashboard_header_16(

        fig,

        "02",

        "Valuation & Investment Outlook 2031",

        "Fundamental scenarios | Intrinsic value |"
        " Forward price targets | Expected appreciation"

    )

    grid = fig.add_gridspec(

        2,
        2,

        left=0.075,
        right=0.955,
        bottom=0.085,
        top=0.845,

        hspace=0.38,
        wspace=0.28

    )

    ranked = df_16_investment_ranking.copy()

    # -------------------------------------------------------------------------
    # A. UPSIDE RANKING
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[0, 0])

    style_axis_16(

        ax,

        "01  /  Potential price appreciation",

        grid_axis="x"

    )

    chart = ranked.sort_values(

        "UPSIDE_2031_BASE_PCT"

    )

    if chart.empty:

        empty_panel_16(ax, "No ranked valuation targets")

    else:

        values = chart["UPSIDE_2031_BASE_PCT"]

        ax.barh(

            chart["SHORT_TICKER"],

            values,

            color=[

                direction_color_16(value)

                for value in values

            ],

            height=0.52,

            alpha=0.9

        )

        for position, value in enumerate(values):

            ax.annotate(

                fmt_pct_16(value, signed=True),

                (value, position),

                xytext=(6 if value >= 0 else -6, 0),

                textcoords="offset points",

                ha="left" if value >= 0 else "right",

                va="center",

                fontsize=10,

                color=direction_color_16(value)

            )

        ax.axvline(

            0,

            color=PALETTE_16["MUTED"],

            linewidth=0.8

        )

        ax.xaxis.set_major_formatter(

            FuncFormatter(pct_axis_16)

        )

        ax.margins(x=0.22)

        ax.set_xlabel("Base scenario upside to 2031")

    # -------------------------------------------------------------------------
    # B. SCENARIO PRICE RANGE
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[0, 1])

    style_axis_16(

        ax,

        "02  /  2031 scenario price ranges",

        grid_axis="x"

    )

    chart = ranked.iloc[::-1].reset_index(drop=True)

    if chart.empty:

        empty_panel_16(ax, "No price scenarios available")

    else:

        for position, row in chart.iterrows():

            bear = number_16(row["TARGET_2031_BEAR"])

            base = number_16(row["TARGET_2031_BASE"])

            bull = number_16(row["TARGET_2031_BULL"])

            current = number_16(row["CURRENT_PRICE"])

            if np.isfinite(bear) and np.isfinite(bull):

                ax.hlines(

                    position,

                    min(bear, bull),

                    max(bear, bull),

                    color=PALETTE_16["INDIGO"],

                    linewidth=3,

                    alpha=0.65

                )

            for value, color in [

                (bear, SCENARIO_COLORS_16["BEAR"]),

                (base, SCENARIO_COLORS_16["BASE"]),

                (bull, SCENARIO_COLORS_16["BULL"])

            ]:

                if np.isfinite(value):

                    ax.scatter(

                        value,

                        position,

                        color=color,

                        s=65,

                        zorder=4

                    )

            if np.isfinite(current):

                ax.scatter(

                    current,

                    position,

                    marker="D",

                    color=PALETTE_16["TEXT"],

                    s=35,

                    zorder=5

                )

        ax.set_yticks(range(len(chart)))

        ax.set_yticklabels(chart["SHORT_TICKER"])

        ax.set_xlabel("BRL per share")

        handles = [

            Line2D(

                [0], [0],

                marker="o",

                linestyle="none",

                color=SCENARIO_COLORS_16["BEAR"],

                label="Bear"

            ),

            Line2D(

                [0], [0],

                marker="o",

                linestyle="none",

                color=SCENARIO_COLORS_16["BASE"],

                label="Base"

            ),

            Line2D(

                [0], [0],

                marker="o",

                linestyle="none",

                color=SCENARIO_COLORS_16["BULL"],

                label="Bull"

            ),

            Line2D(

                [0], [0],

                marker="D",

                linestyle="none",

                color=PALETTE_16["TEXT"],

                label="Market"

            )

        ]

        ax.legend(

            handles=handles,

            loc="upper center",

            bbox_to_anchor=(0.5, -0.15),

            ncol=4,

            frameon=False,

            fontsize=9

        )

    # -------------------------------------------------------------------------
    # C. CURRENT PRICE VS INTRINSIC VALUE
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[1, 0])

    style_axis_16(

        ax,

        "03  /  Market price versus intrinsic value"

    )

    chart = ranked.dropna(

        subset=[

            "CURRENT_PRICE",

            "TARGET_2026_BASE"

        ]

    ).copy()

    if chart.empty:

        empty_panel_16(ax, "Intrinsic value unavailable")

    else:

        x = np.arange(len(chart))

        ax.bar(

            x - 0.19,

            chart["CURRENT_PRICE"],

            width=0.36,

            color=PALETTE_16["INDIGO"],

            label="Market price"

        )

        ax.bar(

            x + 0.19,

            chart["TARGET_2026_BASE"],

            width=0.36,

            color=PALETTE_16["CYAN"],

            label="Intrinsic value"

        )

        ax.set_xticks(x)

        ax.set_xticklabels(

            chart["SHORT_TICKER"],

            rotation=35,

            ha="right"

        )

        ax.set_ylabel("BRL per share")

        ax.legend(

            frameon=False,

            fontsize=9

        )

    # -------------------------------------------------------------------------
    # D. FORWARD PRICE TRAJECTORIES
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[1, 1])

    style_axis_16(

        ax,

        "04  /  Forward intrinsic price trajectories"

    )

    # Limit the chart to five lines.
    # All available company paths remain in the reports.

    chart = ranked.head(5)

    years = list(range(2026, 2032))

    if chart.empty:

        empty_panel_16(ax, "Forward trajectories unavailable")

    else:

        for position, (_, row) in enumerate(chart.iterrows()):

            current = number_16(row["CURRENT_PRICE"])

            if not np.isfinite(current) or current <= 0:

                continue

            path = [

                number_16(

                    row.get(f"TARGET_{year}_BASE")

                )

                / current * 100

                for year in years

            ]

            ax.plot(

                years,

                path,

                marker="o",

                markersize=4,

                linewidth=2.2,

                color=ACCENT_SEQUENCE_16[position],

                label=row["SHORT_TICKER"]

            )

        ax.axhline(

            100,

            color=PALETTE_16["MUTED"],

            linestyle="--",

            linewidth=1

        )

        ax.set_xticks(years)

        ax.set_ylabel("Intrinsic price / market price × 100")

        ax.legend(

            frameon=False,

            fontsize=9,

            ncol=2

        )

        ax.text(

            0.01,
            -0.18,

            "Five highest-ranked companies shown."
            " All available paths are retained in the report.",

            transform=ax.transAxes,

            fontsize=8,

            color=PALETTE_16["MUTED"]

        )

    finish_dashboard_16(

        fig,

        "358_executive_valuation_investment_outlook_2031.png"

    )


# =============================================================================
# 13. DASHBOARD 359 - RISK AND FINANCIAL INTELLIGENCE
# =============================================================================

with plt.rc_context(STYLE_16):

    fig = plt.figure(figsize=(20, 13))

    dashboard_header_16(

        fig,

        "03",

        "Risk & Financial Intelligence",

        "Historical risk | Expected price return |"
        " Cost of capital | Operating performance"

    )

    grid = fig.add_gridspec(

        2,
        2,

        left=0.085,
        right=0.955,
        bottom=0.085,
        top=0.845,

        hspace=0.38,
        wspace=0.30

    )

    # -------------------------------------------------------------------------
    # A. RISK RETURN
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[0, 0])

    style_axis_16(

        ax,

        "01  /  Historical risk versus expected price return"

    )

    chart = df_16_investment_ranking.dropna(

        subset=[

            "ANNUAL_VOLATILITY_PCT",

            "EXPECTED_PRICE_CAGR_PCT"

        ]

    )

    if chart.empty:

        empty_panel_16(ax, "Risk-return observations unavailable")

    else:

        for position, (_, row) in enumerate(chart.iterrows()):

            x = row["ANNUAL_VOLATILITY_PCT"]

            y = row["EXPECTED_PRICE_CAGR_PCT"]

            ax.scatter(

                x,

                y,

                s=95,

                color=ACCENT_SEQUENCE_16[

                    position % len(ACCENT_SEQUENCE_16)

                ],

                edgecolors=PALETTE_16["TEXT"],

                linewidth=0.5,

                alpha=0.95

            )

            ax.annotate(

                row["SHORT_TICKER"],

                (x, y),

                xytext=(6, 6),

                textcoords="offset points",

                fontsize=9

            )

        ax.axhline(

            0,

            color=PALETTE_16["MUTED"],

            linewidth=0.8

        )

        ax.set_xlabel("Historical annualized volatility")

        ax.set_ylabel("Scenario annualized price return")

        ax.xaxis.set_major_formatter(

            FuncFormatter(pct_axis_16)

        )

        ax.yaxis.set_major_formatter(

            FuncFormatter(pct_axis_16)

        )

        ax.margins(0.18)

    # -------------------------------------------------------------------------
    # B. VOLATILITY
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[0, 1])

    style_axis_16(

        ax,

        "02  /  Historical annualized volatility",

        grid_axis="x"

    )

    chart = df_16_market_overview.dropna(

        subset=["ANNUAL_VOLATILITY_PCT"]

    ).sort_values(

        "ANNUAL_VOLATILITY_PCT"

    )

    if chart.empty:

        empty_panel_16(ax, "Volatility unavailable")

    else:

        colors = plt.get_cmap("winter")(

            np.linspace(0.25, 0.95, len(chart))

        )

        ax.barh(

            chart["SHORT_TICKER"],

            chart["ANNUAL_VOLATILITY_PCT"],

            color=colors,

            height=0.62

        )

        ax.tick_params(axis="y", labelsize=8)

        ax.xaxis.set_major_formatter(

            FuncFormatter(pct_axis_16)

        )

        ax.set_xlabel("Annualized historical volatility")

    # -------------------------------------------------------------------------
    # C. COST OF CAPITAL
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[1, 0])

    style_axis_16(

        ax,

        "03  /  Base scenario cost of capital",

        grid_axis="x"

    )

    chart = df_16_market_overview.copy()

    chart["DISCOUNT_RATE_PCT"] = np.where(

        chart["METHOD"].eq("RESIDUAL_INCOME"),

        chart["COST_OF_EQUITY_PCT"],

        chart["WACC_PCT"]

    )

    chart = chart.dropna(

        subset=["DISCOUNT_RATE_PCT"]

    ).sort_values(

        "DISCOUNT_RATE_PCT"

    )

    if chart.empty:

        empty_panel_16(ax, "Cost of capital unavailable")

    else:

        colors = [

            PALETTE_16["PURPLE"]

            if method == "RESIDUAL_INCOME"

            else PALETTE_16["SKY"]

            for method in chart["METHOD"]

        ]

        ax.barh(

            chart["SHORT_TICKER"],

            chart["DISCOUNT_RATE_PCT"],

            color=colors,

            height=0.62

        )

        ax.tick_params(axis="y", labelsize=8)

        ax.xaxis.set_major_formatter(

            FuncFormatter(pct_axis_16)

        )

        ax.set_xlabel("Scenario discount rate")

        ax.legend(

            handles=[

                Line2D(

                    [0], [0],

                    color=PALETTE_16["SKY"],

                    linewidth=5,

                    label="Corporate WACC"

                ),

                Line2D(

                    [0], [0],

                    color=PALETTE_16["PURPLE"],

                    linewidth=5,

                    label="Bank cost of equity"

                )

            ],

            frameon=False,

            fontsize=8,

            loc="lower right"

        )

    # -------------------------------------------------------------------------
    # D. CORPORATE EBITDA MARGIN
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[1, 1])

    style_axis_16(

        ax,

        "04  /  Reconciled corporate EBITDA margins",

        grid_axis="x"

    )

    chart = df_16_financial_intelligence.dropna(

        subset=["EBITDA_MARGIN_PCT"]

    ).sort_values(

        "EBITDA_MARGIN_PCT"

    )

    if chart.empty:

        empty_panel_16(ax, "Reconciled EBITDA margins unavailable")

    else:

        values = chart["EBITDA_MARGIN_PCT"]

        ax.barh(

            chart["TICKER"].map(ticker_16),

            values,

            color=[

                PALETTE_16["TEAL"]

                if value >= 0

                else PALETTE_16["PURPLE"]

                for value in values

            ],

            height=0.58

        )

        for position, value in enumerate(values):

            ax.annotate(

                fmt_pct_16(value),

                (value, position),

                xytext=(5 if value >= 0 else -5, 0),

                textcoords="offset points",

                ha="left" if value >= 0 else "right",

                va="center",

                fontsize=9

            )

        ax.axvline(

            0,

            color=PALETTE_16["MUTED"],

            linewidth=0.8

        )

        ax.xaxis.set_major_formatter(

            FuncFormatter(pct_axis_16)

        )

        ax.margins(x=0.20)

        ax.set_xlabel("EBITDA / Revenue")

    finish_dashboard_16(

        fig,

        "359_executive_risk_financial_intelligence.png"

    )


# =============================================================================
# 14. DASHBOARD 360 - SECTOR INTELLIGENCE AND GOVERNANCE
# =============================================================================

with plt.rc_context(STYLE_16):

    fig = plt.figure(figsize=(20, 13))

    dashboard_header_16(

        fig,

        "04",

        "Sector Intelligence & Research Governance",

        "Sector opportunities | Coverage transparency"
        " | Economic warnings | Model limitations"

    )

    grid = fig.add_gridspec(

        2,
        2,

        left=0.14,
        right=0.955,
        bottom=0.08,
        top=0.845,

        hspace=0.38,
        wspace=0.32

    )

    # -------------------------------------------------------------------------
    # A. SECTOR OPPORTUNITIES
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[0, 0])

    style_axis_16(

        ax,

        "01  /  Sector median valuation upside",

        grid_axis="x"

    )

    chart = df_16_sector_intelligence.sort_values(

        "MEDIAN_UPSIDE_2031_PCT",

        ascending=True,

        na_position="first"

    ).reset_index(drop=True)

    for position, row in chart.iterrows():

        value = number_16(

            row["MEDIAN_UPSIDE_2031_PCT"]

        )

        coverage = (

            f"{int(row['RANKED_COMPANIES'])}"

            f"/{int(row['COMPANIES'])}"

        )

        if np.isfinite(value):

            ax.barh(

                position,

                value,

                height=0.56,

                color=direction_color_16(value)

            )

            ax.annotate(

                f"{value:+.1f}%  ({coverage})",

                (value, position),

                xytext=(5 if value >= 0 else -5, 0),

                textcoords="offset points",

                ha="left" if value >= 0 else "right",

                va="center",

                fontsize=8

            )

        else:

            ax.text(

                0,

                position,

                f"  N/A ({coverage})",

                va="center",

                fontsize=8,

                color=PALETTE_16["SUBTLE"]

            )

    ax.set_yticks(range(len(chart)))

    ax.set_yticklabels(

        chart["SECTOR"].astype(str),

        fontsize=9

    )

    ax.axvline(

        0,

        color=PALETTE_16["MUTED"],

        linewidth=0.8

    )

    ax.xaxis.set_major_formatter(

        FuncFormatter(pct_axis_16)

    )

    ax.margins(x=0.28)

    ax.set_xlabel("Median upside among ranked companies")

    # -------------------------------------------------------------------------
    # B. RESEARCH COVERAGE
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[0, 1])

    style_axis_16(

        ax,

        "02  /  Research coverage funnel",

        grid_axis="x"

    )

    labels = [

        "Investment universe",

        "Complete fundamentals",

        "Preliminary price targets",

        "Validated investment targets"

    ]

    values = [

        TOTAL_COMPANIES_16,

        COMPLETE_FUNDAMENTALS_16,

        PRICE_TARGETS_16,

        0

    ]

    colors = [

        PALETTE_16["BLUE"],

        PALETTE_16["TEAL"],

        PALETTE_16["CYAN"],

        PALETTE_16["PURPLE"]

    ]

    ax.barh(

        labels[::-1],

        values[::-1],

        color=colors[::-1],

        height=0.48

    )

    for position, value in enumerate(values[::-1]):

        ax.text(

            value + 0.35,

            position,

            f"{value}/{TOTAL_COMPANIES_16}",

            va="center",

            fontsize=11,

            fontweight="bold"

        )

    ax.set_xlim(

        0,

        max(TOTAL_COMPANIES_16 * 1.25, 1)

    )

    ax.set_xlabel("Number of companies")

    # -------------------------------------------------------------------------
    # C. ECONOMIC WARNINGS
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[1, 0])

    style_axis_16(

        ax,

        "03  /  Economic warning inventory",

        grid_axis="x"

    )

    if (

        df_16_economic_warnings.empty

        or "WARNING" not in df_16_economic_warnings.columns

    ):

        empty_panel_16(ax, "No warning records available")

    else:

        warning_counts = (

            df_16_economic_warnings["WARNING"]

            .value_counts()

            .sort_values()

        )

        labels = [

            str(value)

            .replace("_", " ")

            .capitalize()

            for value in warning_counts.index

        ]

        # Wrap long warning labels inside the plotting area.

        ax.barh(

            np.arange(len(warning_counts)),

            warning_counts.values,

            color=PALETTE_16["VIOLET"],

            height=0.48,

            alpha=0.85

        )

        ax.set_yticks([])

        for position, (label, value) in enumerate(

            zip(labels, warning_counts.values)

        ):

            ax.text(

                0.08,

                position,

                label,

                va="center",

                fontsize=8,

                color=PALETTE_16["TEXT"]

            )

            ax.text(

                value + 0.12,

                position,

                str(value),

                va="center",

                fontsize=11,

                color=PALETTE_16["PURPLE"]

            )

        ax.set_xlim(

            0,

            max(warning_counts.values) * 1.25 + 1

        )

        ax.set_xlabel("Company-scenario warning records")

    # -------------------------------------------------------------------------
    # D. MODEL GOVERNANCE
    # -------------------------------------------------------------------------

    ax = fig.add_subplot(grid[1, 1])

    ax.set_axis_off()

    ax.set_title(

        "04  /  Research governance",

        loc="left",

        pad=14,

        fontweight="bold"

    )

    governance_rows = [

        [

            "Accounting fundamentals",

            f"{COMPLETE_FUNDAMENTALS_16}/{TOTAL_COMPANIES_16}"

        ],

        [

            "Preliminary price targets",

            f"{PRICE_TARGETS_16}/{TOTAL_COMPANIES_16}"

        ],

        [

            "Official share units",

            "Not verified"

        ],

        [

            "Economic share rights",

            "Not verified"

        ],

        [

            "Valuation arithmetic",

            "Passed"

        ],

        [

            "Economic warnings",

            str(len(df_16_economic_warnings))

        ],

        [

            "ML forecast contribution",

            "Not approved"

        ],

        [

            "Production valuation",

            "Not approved"

        ]

    ]

    table = ax.table(

        cellText=governance_rows,

        colLabels=["Research component", "Status"],

        cellLoc="left",

        colLoc="left",

        colWidths=[0.65, 0.35],

        bbox=[0, 0, 1, 1]

    )

    table.auto_set_font_size(False)

    table.set_fontsize(10)

    for (r, c), cell in table.get_celld().items():

        cell.set_edgecolor(PALETTE_16["BORDER"])

        cell.set_linewidth(0.5)

        cell.set_facecolor(

            PALETTE_16["PANEL"]

            if r % 2

            else PALETTE_16["BACKGROUND"]

        )

        if r == 0:

            cell.set_facecolor(

                PALETTE_16["PANEL_SECONDARY"]

            )

            cell.get_text().set_color(

                PALETTE_16["CYAN"]

            )

            cell.get_text().set_fontweight("bold")

        elif c == 1:

            value = cell.get_text().get_text()

            if value == "Passed":

                color = PALETTE_16["GREEN"]

            elif value in [

                "Not verified",

                "Not approved"

            ]:

                color = PALETTE_16["PURPLE"]

            else:

                color = PALETTE_16["CYAN"]

            cell.get_text().set_color(color)

    finish_dashboard_16(

        fig,

        "360_sector_intelligence_research_governance.png"

    )


# =============================================================================
# 15. ANNUAL PRICE TARGET REPORT
# =============================================================================

annual_target_columns_16 = [

    "TICKER",

    "COMPANY",

    "SECTOR",

    "CURRENT_PRICE"

]

for year_16 in range(2026, 2032):

    column_16 = f"TARGET_{year_16}_BASE"

    if column_16 not in df_16_market_overview.columns:

        df_16_market_overview[column_16] = np.nan

    annual_target_columns_16.append(column_16)

annual_target_columns_16 += [

    "TARGET_2031_BEAR",

    "TARGET_2031_BULL",

    "UPSIDE_2031_BASE_PCT",

    "EXPECTED_PRICE_CAGR_PCT",

    "RESEARCH_STATUS"

]

df_16_annual_price_targets = (

    df_16_market_overview[

        annual_target_columns_16

    ].copy()

)


# =============================================================================
# 16. FINAL VALIDATION
# =============================================================================

validate_16(

    "Original investment universe preserved",

    len(df_16_market_overview)

    == len(df_16_outlook_source)

)

validate_16(

    "Original ticker set preserved",

    set(df_16_market_overview["TICKER"])

    == set(df_16_outlook_source["TICKER"])

)

validate_16(

    "Unique investment tickers",

    df_16_market_overview["TICKER"].is_unique

)

validate_16(

    "Financial report preserves full universe",

    len(df_16_financial_intelligence)

    == TOTAL_COMPANIES_16

)

validate_16(

    "Risk report preserves full universe",

    len(df_16_risk_intelligence)

    == TOTAL_COMPANIES_16

)

validate_16(

    "Annual price report preserves full universe",

    len(df_16_annual_price_targets)

    == TOTAL_COMPANIES_16

)

validate_16(

    "No unsupported production approvals",

    not df_16_market_overview["PRODUCTION_READY"].any()

)

validate_16(

    "No unsupported validated targets",

    not df_16_market_overview[

        "VALIDATED_INVESTMENT_TARGET"

    ].any()

)

validate_16(

    "No incomplete fundamental companies ranked",

    df_16_market_overview.loc[

        ~df_16_market_overview["FUNDAMENTAL_COMPLETE"],

        "HAS_RANKED_TARGET"

    ].eq(False).all()

)

validate_16(

    "Ranked companies have available price targets",

    df_16_investment_ranking["HAS_PRICE_TARGET"].all()

)

validate_16(

    "Ranking and pending coverage reconcile",

    len(df_16_investment_ranking)

    + len(df_16_pending_companies)

    == TOTAL_COMPANIES_16

)

source_targets_16 = (

    df_16_outlook_source.set_index("TICKER")[

        "TARGET_2031_BASE"

    ].sort_index()

)

final_targets_16 = (

    df_16_market_overview.set_index("TICKER")[

        "TARGET_2031_BASE"

    ].sort_index()

)

validate_16(

    "Original valuation targets unchanged",

    np.allclose(

        pd.to_numeric(

            source_targets_16,

            errors="coerce"

        ).to_numpy(dtype=float),

        final_targets_16.to_numpy(dtype=float),

        equal_nan=True

    )

)

validate_16(

    "Sector company coverage reconciles",

    df_16_sector_intelligence["COMPANIES"].sum()

    == TOTAL_COMPANIES_16

)

df_16_validation = pd.DataFrame(

    validation_records_16

)

df_16_execution_warnings = pd.DataFrame(

    warning_records_16,

    columns=["SOURCE", "WARNING"]

)

validation_failures_16 = int(

    df_16_validation["STATUS"].eq("FAILED").sum()

)


# =============================================================================
# 17. SAVE CONSOLIDATED REPORTS
# =============================================================================

reports_16 = {

    "16_executive_market_overview.csv":

        df_16_market_overview,

    "16_investment_ranking_2031.csv":

        df_16_investment_ranking,

    "16_annual_price_targets_2031.csv":

        df_16_annual_price_targets,

    "16_financial_intelligence.csv":

        df_16_financial_intelligence,

    "16_risk_intelligence.csv":

        df_16_risk_intelligence,

    "16_sector_intelligence.csv":

        df_16_sector_intelligence,

    "16_pending_company_coverage.csv":

        df_16_pending_companies,

    "16_executive_kpi_summary.csv":

        df_16_kpi_summary,

    "16_model_governance.csv":

        df_16_governance,

    "16_validation.csv":

        df_16_validation

}

if validation_failures_16 == 0:

    for filename_16, frame_16 in reports_16.items():

        save_report_16(

            frame_16,

            filename_16

        )

else:

    save_report_16(

        df_16_validation,

        "16_validation_failed.csv"

    )

    print(

        "[WARNING] Consolidated report export blocked "

        "because validation failed."

    )


# =============================================================================
# 18. PUBLISH FINAL EXECUTIVE DATAFRAMES
# =============================================================================

if shell_16 is not None and validation_failures_16 == 0:

    shell_16.user_ns.update({

        name: value

        for name, value in list(globals().items())

        if name.startswith("df_16_")

    })


# =============================================================================
# 19. EXECUTIVE CONSOLE SUMMARY
# =============================================================================

print("\n" + "=" * 120)

print("EXECUTIVE MARKET INTELLIGENCE - ALL COMPANIES")

print("=" * 120)

console_columns_16 = [

    "TICKER",

    "CURRENT_PRICE",

    "TARGET_2026_BASE",

    "TARGET_2031_BASE",

    "UPSIDE_2031_BASE_PCT",

    "EXPECTED_PRICE_CAGR_PCT",

    "ANNUAL_VOLATILITY_PCT",

    "RESEARCH_STATUS"

]

print(

    df_16_market_overview[

        console_columns_16

    ].round(2).to_string(index=False)

)

print("\n" + "=" * 100)

print("INVESTMENT RANKING - PRELIMINARY SCENARIOS")

print("=" * 100)

print(

    df_16_investment_ranking[

        [

            "SCENARIO_RANK",

            "TICKER",

            "CURRENT_PRICE",

            "TARGET_2031_BEAR",

            "TARGET_2031_BASE",

            "TARGET_2031_BULL",

            "UPSIDE_2031_BASE_PCT"

        ]

    ].round(2).to_string(index=False)

)

print("\n" + "=" * 100)

print("EXECUTIVE KPI SUMMARY")

print("=" * 100)

print(

    df_16_kpi_summary.round(2).to_string(index=False)

)

print("\n" + "=" * 100)

print("VALIDATION RESULTS")

print("=" * 100)

print(

    df_16_validation.to_string(index=False)

)

print("\n" + "=" * 100)

print("FINAL EXECUTION STATUS - SCRIPT 16")

print("=" * 100)

print("Investment companies:", TOTAL_COMPANIES_16)

print("Complete fundamentals:", COMPLETE_FUNDAMENTALS_16)

print("Fundamental coverage:", f"{FUNDAMENTAL_COVERAGE_16:.1f}%")

print("Companies with price targets:", PRICE_TARGETS_16)

print("Price target coverage:", f"{TARGET_COVERAGE_16:.1f}%")

print("Ranked companies:", RANKED_COMPANIES_16)

print("Positive upside companies:", POSITIVE_UPSIDE_16)

print("Negative upside companies:", NEGATIVE_UPSIDE_16)

print("Pending companies:", len(df_16_pending_companies))

print("Sectors represented:", len(df_16_sector_intelligence))

print("Economic warnings:", len(df_16_economic_warnings))

print("Validation checks:", len(df_16_validation))

print("Validation failures:", validation_failures_16)

print("Generated executive dashboards:", len(generated_plots_16))

print("Reports saved:", len(saved_reports_16))

print("Save outputs:", SAVE_OUTPUTS_16)

print("External downloads: NO")

print("Dependency installation: NO")

print("Previous scripts modified: NO")

print("Valuation recalculation: NO")

print("Plotly: NO")

print("Dash: NO")

print("Official share units verified: NO")

print("Official economic rights verified: NO")

print("Validated investment targets: 0")

print("Production valuation approved: NO")

print(

    "Execution time:",

    round(time.time() - START_TIME_16, 2),

    "seconds"

)

print("=" * 100)

if validation_failures_16 == 0:

    print(

        "STATUS: EXECUTIVE MARKET INTELLIGENCE COMPLETED"

    )

else:

    print(

        "STATUS: EXECUTIVE VALIDATION FAILED"

    )

print("=" * 100)