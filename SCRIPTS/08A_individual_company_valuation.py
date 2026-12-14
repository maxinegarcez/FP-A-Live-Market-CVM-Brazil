# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:52:23 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 08A - INDIVIDUAL COMPANY VALUATION

Individual Equity Research
Corporate Financial Forecast 2026-2031
Discounted Cash Flow
Scenario Analysis
Cost of Capital
Valuation Sensitivity

No additional API requests.
No source data modification.
No machine learning forecasts.
"""

# ============================================================
# 01. IMPORTS
# ============================================================

import time
import re
import unicodedata

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from IPython import get_ipython

start_08a = time.perf_counter()

# ============================================================
# 02. EXECUTION PARAMETERS
# ============================================================

PROJECT_ROOT_08A = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

SAVE_OUTPUTS_08A = True

DPI_08A = 300

# None = interactive company selection.
# Alternatively, enter a valid CVM code.

SELECTED_CVM_CODE_08A = None

COLORS_08A = {
    "BEAR": "#C0392B",
    "BASE": "#376996",
    "BULL": "#16876B"
}

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 08A - INDIVIDUAL COMPANY VALUATION")
print("=" * 90)
print(f"Execution date: {datetime.now()}")
print(f"Save outputs: {SAVE_OUTPUTS_08A}")
print("Additional API requests: DISABLED")

# ============================================================
# 03. SOURCE NAMESPACE
# ============================================================

def resolve_08a(name):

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
        f"Required DataFrame unavailable: {name}. "
        "No source extraction was performed."
    )


required_08a = {
    "df_08_eligible": {
        "CNPJ_NORMALIZED", "CVM_CODE", "COMPANY_NAME",
        "CVM_SECTOR", "REVENUE", "EBIT", "NET_DEBT"
    },
    "df_08_historical": {
        "CNPJ_NORMALIZED", "CVM_CODE", "YEAR", "REVENUE"
    },
    "df_08_forecast": {
        "CNPJ_NORMALIZED", "CVM_CODE", "SCENARIO",
        "YEAR", "REVENUE", "EBIT", "EBITDA",
        "EBIT_MARGIN_PCT", "EBITDA_MARGIN_PCT",
        "NOPAT", "CAPEX", "DA", "OPERATING_NWC",
        "FCFF", "DISCOUNTED_FCFF", "WACC_PCT",
        "COST_OF_EQUITY_PCT", "COST_OF_DEBT_PCT"
    },
    "df_08_valuation": {
        "CNPJ_NORMALIZED", "CVM_CODE", "SCENARIO",
        "ENTERPRISE_VALUE", "EQUITY_VALUE_PROXY",
        "PV_EXPLICIT_FCFF", "PV_TERMINAL_VALUE",
        "HISTORICAL_NET_DEBT", "TERMINAL_VALUE_SHARE_PCT",
        "WACC_PCT", "TERMINAL_GROWTH_PCT", "BETA_SOURCE"
    },
    "df_08_sensitivity": {
        "CNPJ_NORMALIZED", "CVM_CODE", "WACC_PCT",
        "TERMINAL_GROWTH_PCT", "ENTERPRISE_VALUE"
    }
}

sources_08a = {}

for name, columns in required_08a.items():

    source = resolve_08a(name)

    missing = columns - set(source.columns)

    if missing:
        raise RuntimeError(
            f"{name}: missing columns {sorted(missing)}"
        )

    sources_08a[name] = source

    print(f"[OK] {name}: {source.shape}")

source_shapes_08a = {
    name: data.shape
    for name, data in sources_08a.items()
}

# ============================================================
# 04. AVAILABLE COMPANY UNIVERSE
# ============================================================

base_valuations_08a = sources_08a[
    "df_08_valuation"
].loc[
    sources_08a["df_08_valuation"]["SCENARIO"].eq("BASE")
].copy()

df_08a_company_list = (
    sources_08a["df_08_eligible"][
        [
            "CNPJ_NORMALIZED",
            "CVM_CODE",
            "COMPANY_NAME",
            "CVM_SECTOR"
        ]
    ]
    .merge(
        base_valuations_08a[
            [
                "CNPJ_NORMALIZED",
                "CVM_CODE",
                "ENTERPRISE_VALUE"
            ]
        ],
        on=["CNPJ_NORMALIZED", "CVM_CODE"],
        how="inner",
        validate="one_to_one"
    )
    .sort_values("COMPANY_NAME")
    .reset_index(drop=True)
)

if df_08a_company_list.empty:
    raise RuntimeError("No completed Base Case valuations.")

print("\nAVAILABLE COMPANIES")
print("=" * 90)

print(
    df_08a_company_list[
        ["CVM_CODE", "COMPANY_NAME", "CVM_SECTOR"]
    ].to_string(index=False)
)

print("=" * 90)
print(f"Available companies: {len(df_08a_company_list)}")

# ============================================================
# 05. INTERACTIVE COMPANY SELECTION
# ============================================================

if SELECTED_CVM_CODE_08A is None:

    selected_input_08a = input(
        "\nEnter the CVM code of the selected company: "
    ).strip()

else:

    selected_input_08a = str(SELECTED_CVM_CODE_08A)

try:

    selected_code_08a = int(selected_input_08a)

except ValueError:

    raise RuntimeError("Invalid CVM code. Enter an integer.")

selected_company_08a = df_08a_company_list.loc[
    df_08a_company_list["CVM_CODE"].eq(selected_code_08a)
]

if len(selected_company_08a) != 1:
    raise RuntimeError(
        "Company unavailable or CVM identifier ambiguous."
    )

selected_company_08a = selected_company_08a.iloc[0]

COMPANY_NAME_08A = str(
    selected_company_08a["COMPANY_NAME"]
)

COMPANY_CNPJ_08A = str(
    selected_company_08a["CNPJ_NORMALIZED"]
)

COMPANY_SECTOR_08A = str(
    selected_company_08a["CVM_SECTOR"]
)

print("\nSELECTED COMPANY")
print(f"Company: {COMPANY_NAME_08A}")
print(f"CVM code: {selected_code_08a}")
print(f"CNPJ: {COMPANY_CNPJ_08A}")
print(f"Sector: {COMPANY_SECTOR_08A}")

# ============================================================
# 06. INDIVIDUAL OUTPUT DIRECTORIES
# ============================================================

safe_name_08a = unicodedata.normalize(
    "NFKD", COMPANY_NAME_08A
).encode("ascii", "ignore").decode("ascii")

safe_name_08a = re.sub(
    r"[^A-Za-z0-9]+", "_", safe_name_08a
).strip("_")[:65]

company_folder_08a = (
    f"{selected_code_08a}_{safe_name_08a}"
)

PLOTS_DIR_08A = (
    PROJECT_ROOT_08A / "OUTPUT" / "PLOTS"
    / "INDIVIDUAL_VALUATION" / company_folder_08a
)

REPORTS_DIR_08A = (
    PROJECT_ROOT_08A / "OUTPUT" / "REPORTS"
    / "INDIVIDUAL_VALUATION" / company_folder_08a
)

if SAVE_OUTPUTS_08A:

    PLOTS_DIR_08A.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR_08A.mkdir(parents=True, exist_ok=True)

# ============================================================
# 07. INDIVIDUAL DATA EXTRACTION
# ============================================================

def select_company_08a(data):

    return data.loc[
        data["CVM_CODE"].eq(selected_code_08a)
        & data["CNPJ_NORMALIZED"].astype(str).eq(
            COMPANY_CNPJ_08A
        )
    ].copy()


df_08a_financial = select_company_08a(
    sources_08a["df_08_eligible"]
)

df_08a_historical = select_company_08a(
    sources_08a["df_08_historical"]
)

df_08a_forecast = select_company_08a(
    sources_08a["df_08_forecast"]
)

df_08a_valuation = select_company_08a(
    sources_08a["df_08_valuation"]
)

df_08a_sensitivity = select_company_08a(
    sources_08a["df_08_sensitivity"]
)

df_08a_base = (
    df_08a_forecast.loc[
        df_08a_forecast["SCENARIO"].eq("BASE")
    ]
    .sort_values("YEAR")
    .copy()
)

if df_08a_base["YEAR"].tolist() != list(range(2026, 2032)):
    raise RuntimeError("Incomplete Base Case forecast.")

if len(df_08a_financial) != 1:
    raise RuntimeError("Invalid individual financial panel.")

base_value_rows_08a = df_08a_valuation.loc[
    df_08a_valuation["SCENARIO"].eq("BASE")
]

if len(base_value_rows_08a) != 1:
    raise RuntimeError("Invalid Base Case valuation.")

financial_08a = df_08a_financial.iloc[0]

valuation_08a = base_value_rows_08a.iloc[0]

first_08a = df_08a_base.iloc[0]

last_08a = df_08a_base.iloc[-1]

# ============================================================
# 08. INDIVIDUAL FINANCIAL MODEL
# ============================================================

forecast_metrics_08a = [
    "REVENUE",
    "EBITDA",
    "EBIT",
    "NOPAT",
    "DA",
    "CAPEX",
    "OPERATING_NWC",
    "FCFF",
    "DISCOUNTED_FCFF",
    "EBIT_MARGIN_PCT",
    "EBITDA_MARGIN_PCT"
]

df_08a_financial_model = (
    df_08a_base.set_index("YEAR")[
        forecast_metrics_08a
    ].T
)

df_08a_financial_model.index.name = "METRIC"

# ============================================================
# 09. GROWTH AND CASH GENERATION
# ============================================================

def cagr_08a(initial, final, periods):

    if (
        pd.notna(initial)
        and pd.notna(final)
        and initial > 0
        and final > 0
        and periods > 0
    ):
        return (
            (final / initial) ** (1 / periods) - 1
        ) * 100

    return np.nan


revenue_cagr_08a = cagr_08a(
    first_08a["REVENUE"],
    last_08a["REVENUE"],
    5
)

ebitda_cagr_08a = cagr_08a(
    first_08a["EBITDA"],
    last_08a["EBITDA"],
    5
)

fcff_cagr_08a = cagr_08a(
    first_08a["FCFF"],
    last_08a["FCFF"],
    5
)

cumulative_fcff_08a = df_08a_base.loc[
    df_08a_base["YEAR"].between(2027, 2031),
    "FCFF"
].sum(min_count=5)

enterprise_value_08a = valuation_08a[
    "ENTERPRISE_VALUE"
]

equity_value_08a = valuation_08a[
    "EQUITY_VALUE_PROXY"
]

fcff_yield_08a = (
    last_08a["FCFF"] / enterprise_value_08a * 100
    if enterprise_value_08a > 0
    else np.nan
)

fcff_margin_08a = (
    last_08a["FCFF"] / last_08a["REVENUE"] * 100
    if last_08a["REVENUE"] > 0
    else np.nan
)

# ============================================================
# 10. HISTORICAL KPI SCORECARD
# ============================================================

kpi_definitions_08a = [
    ("ROIC_SCENARIO_PCT", "Historical ROIC scenario", "%"),
    ("ROE_PCT", "Historical ROE", "%"),
    ("ROA_PCT", "Historical ROA", "%"),
    ("EBIT_MARGIN_PCT", "Historical EBIT margin", "%"),
    ("CURRENT_RATIO", "Current ratio", "x"),
    ("QUICK_RATIO", "Quick ratio", "x"),
    (
        "NET_DEBT_TO_EBITDA_PRELIMINARY",
        "Net debt / EBITDA",
        "x"
    ),
    ("DSO_DAYS", "DSO", "days"),
    ("DIO_DAYS", "DIO", "days"),
    ("DPO_PROXY_DAYS", "DPO proxy", "days"),
    ("CCC_PROXY_DAYS", "Cash conversion cycle proxy", "days")
]

df_08a_kpi_scorecard = pd.DataFrame([
    {
        "METRIC": label,
        "VALUE": financial_08a.get(column, np.nan),
        "UNIT": unit,
        "REFERENCE_YEAR": 2025
    }
    for column, label, unit in kpi_definitions_08a
])

# ============================================================
# 11. VALUATION SUMMARY
# ============================================================

df_08a_summary = pd.DataFrame([
    ("Company", COMPANY_NAME_08A),
    ("CVM code", selected_code_08a),
    ("Sector", COMPANY_SECTOR_08A),
    ("Enterprise value BRL", enterprise_value_08a),
    ("Equity value proxy BRL", equity_value_08a),
    ("WACC %", valuation_08a["WACC_PCT"]),
    (
        "Terminal growth %",
        valuation_08a["TERMINAL_GROWTH_PCT"]
    ),
    ("Revenue CAGR %", revenue_cagr_08a),
    ("EBITDA CAGR %", ebitda_cagr_08a),
    ("FCFF CAGR %", fcff_cagr_08a),
    ("FCFF 2031 BRL", last_08a["FCFF"]),
    ("FCFF margin 2031 %", fcff_margin_08a),
    ("Cumulative FCFF BRL", cumulative_fcff_08a),
    ("Projected FCFF / modeled EV %", fcff_yield_08a),
    (
        "Terminal value dependence %",
        valuation_08a["TERMINAL_VALUE_SHARE_PCT"]
    ),
    ("Beta source", valuation_08a["BETA_SOURCE"]),
    ("Market upside", "NOT VALIDATED"),
    ("Production valuation", "NOT READY")
], columns=["METRIC", "VALUE"])

# ============================================================
# 12. PLOT CONFIGURATION
# ============================================================

sns.set_theme(style="whitegrid", context="notebook")

generated_08a = []
skipped_08a = []

def finish_08a(fig, filename):

    fig.suptitle(
        COMPANY_NAME_08A,
        fontsize=15,
        fontweight="bold"
    )

    fig.text(
        0.01, 0.01,
        "CVM | Preliminary DCF scenarios | "
        "Not a market investment recommendation",
        fontsize=8,
        color="gray"
    )

    fig.tight_layout(rect=[0, 0.035, 1, 0.94])

    if SAVE_OUTPUTS_08A:

        fig.savefig(
            PLOTS_DIR_08A / filename,
            dpi=DPI_08A,
            bbox_inches="tight"
        )

    generated_08a.append(filename)

    print(f"Plot generated: {filename}")

    plt.show()
    plt.close(fig)


def skip_08a(filename, reason):

    skipped_08a.append({
        "PLOT": filename,
        "REASON": reason
    })

    print(f"Plot skipped: {filename} | {reason}")


def forecast_chart_08a(
    metric, title, ylabel, filename, scale=1e9
):

    data = df_08a_forecast.dropna(subset=[metric])

    if data.empty:
        skip_08a(filename, "No available observations")
        return

    fig, ax = plt.subplots(figsize=(13, 7))

    for scenario in ["BEAR", "BASE", "BULL"]:

        group = data.loc[
            data["SCENARIO"].eq(scenario)
        ].sort_values("YEAR")

        if group.empty:
            continue

        ax.plot(
            group["YEAR"],
            group[metric] / scale,
            marker="o",
            linewidth=2.3,
            color=COLORS_08A[scenario],
            label=scenario
        )

    ax.set_xticks(range(2026, 2032))
    ax.set_xlim(2026, 2031)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("2026 Estimate | 2027-2031 Forecast")
    ax.legend()

    finish_08a(fig, filename)


def multi_metric_08a(
    metrics, title, ylabel, filename, scale=1e9
):

    fig, ax = plt.subplots(figsize=(13, 7))

    available = False

    for metric, label in metrics:

        if df_08a_base[metric].notna().any():

            available = True

            ax.plot(
                df_08a_base["YEAR"],
                df_08a_base[metric] / scale,
                marker="o",
                linewidth=2.3,
                label=label
            )

    if not available:
        plt.close(fig)
        skip_08a(filename, "No available metrics")
        return

    ax.set_xticks(range(2026, 2032))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Year - Base Case")
    ax.legend()

    finish_08a(fig, filename)


def format_value_08a(value, decimals=2):

    if pd.isna(value):
        return "N/A"

    return f"{float(value):,.{decimals}f}"


def table_chart_08a(rows, title, filename):

    fig, ax = plt.subplots(
        figsize=(14, max(6, len(rows) * 0.46 + 2))
    )

    ax.axis("off")
    ax.set_title(title, fontsize=15, pad=20)

    table = ax.table(
        cellText=rows,
        colLabels=["Financial indicator", "Value"],
        cellLoc="left",
        colLoc="left",
        colWidths=[0.65, 0.35],
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.65)

    for (row, column), cell in table.get_celld().items():

        cell.set_edgecolor("#DCE3EA")

        if row == 0:
            cell.set_facecolor("#17324D")
            cell.set_text_props(color="white", weight="bold")

        elif row % 2 == 0:
            cell.set_facecolor("#EEF3F8")

    finish_08a(fig, filename)

# ============================================================
# 13. PLOT 130 - FINANCIAL OVERVIEW
# ============================================================

overview_metrics_08a = [
    ("REVENUE", "Revenue"),
    ("EBITDA_PRELIMINARY", "EBITDA"),
    ("EBIT", "EBIT"),
    ("NET_INCOME", "Net income"),
    ("CAPEX_PRELIMINARY", "CAPEX"),
    ("FCFF_SCENARIO", "FCFF scenario"),
    ("NET_DEBT", "Net debt")
]

overview_rows_08a = []

for column, label in overview_metrics_08a:

    value = financial_08a.get(column, np.nan)

    if pd.notna(value):
        overview_rows_08a.append(
            (label, value / 1e9)
        )

if overview_rows_08a:

    overview_data_08a = pd.DataFrame(
        overview_rows_08a,
        columns=["METRIC", "VALUE"]
    )

    fig, ax = plt.subplots(figsize=(13, 7))

    ax.barh(
        overview_data_08a["METRIC"],
        overview_data_08a["VALUE"],
        color=np.where(
            overview_data_08a["VALUE"].ge(0),
            "#376996",
            "#C0392B"
        )
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Historical Financial Overview - 2025")
    ax.set_xlabel("BRL Billion")

    finish_08a(fig, "130_individual_financial_overview.png")

else:

    skip_08a(
        "130_individual_financial_overview.png",
        "Historical financial metrics unavailable"
    )

# ============================================================
# 14. PLOT 131 - HISTORICAL AND PROJECTED REVENUE
# ============================================================

fig, ax = plt.subplots(figsize=(14, 8))

historical_08a = df_08a_historical.sort_values("YEAR")

ax.plot(
    historical_08a["YEAR"],
    historical_08a["REVENUE"] / 1e9,
    color="#172B4D",
    marker="o",
    linewidth=3,
    label="Historical / reconstructed"
)

for scenario in ["BEAR", "BASE", "BULL"]:

    group = df_08a_forecast.loc[
        df_08a_forecast["SCENARIO"].eq(scenario)
    ].sort_values("YEAR")

    if group.empty:
        continue

    years = np.r_[2025, group["YEAR"].to_numpy()]

    revenues = np.r_[
        financial_08a["REVENUE"],
        group["REVENUE"].to_numpy()
    ] / 1e9

    ax.plot(
        years,
        revenues,
        marker="o",
        linewidth=2.3,
        linestyle="--",
        color=COLORS_08A[scenario],
        label=scenario
    )

ax.axvspan(2025.5, 2026.5, color="gray", alpha=0.10)
ax.set_xticks(range(2024, 2032))
ax.set_title("Historical and Projected Revenue 2024-2031")
ax.set_ylabel("Revenue (BRL Billion)")
ax.legend()

finish_08a(fig, "131_individual_revenue_forecast.png")

# ============================================================
# 15. PLOT 132 - EBITDA AND EBIT
# ============================================================

multi_metric_08a(
    [("EBITDA", "EBITDA"), ("EBIT", "EBIT")],
    "EBITDA and EBIT Forecast",
    "BRL Billion",
    "132_individual_ebitda_ebit.png"
)

# ============================================================
# 16. PLOT 133 - OPERATING MARGINS
# ============================================================

multi_metric_08a(
    [
        ("EBIT_MARGIN_PCT", "EBIT margin"),
        ("EBITDA_MARGIN_PCT", "EBITDA margin")
    ],
    "Operating and EBITDA Margins",
    "Margin (%)",
    "133_individual_operating_margins.png",
    scale=1
)

# ============================================================
# 17. PLOT 134 - NOPAT
# ============================================================

forecast_chart_08a(
    "NOPAT",
    "Net Operating Profit After Tax",
    "NOPAT (BRL Billion)",
    "134_individual_nopat.png"
)

# ============================================================
# 18. PLOT 135 - CAPEX AND DEPRECIATION
# ============================================================

multi_metric_08a(
    [("CAPEX", "CAPEX"), ("DA", "D&A")],
    "Capital Expenditure vs Depreciation",
    "BRL Billion",
    "135_individual_capex_depreciation.png"
)

# ============================================================
# 19. PLOT 136 - WORKING CAPITAL
# ============================================================

forecast_chart_08a(
    "OPERATING_NWC",
    "Operating Working Capital Forecast",
    "Operating NWC Proxy (BRL Billion)",
    "136_individual_working_capital.png"
)

# ============================================================
# 20. PLOT 137 - FCFF FORECAST
# ============================================================

forecast_chart_08a(
    "FCFF",
    "Free Cash Flow to the Firm 2026-2031",
    "FCFF (BRL Billion)",
    "137_individual_fcff_forecast.png"
)

# ============================================================
# 21. PLOT 138 - DISCOUNTED CASH FLOW
# ============================================================

dcf_data_08a = df_08a_base.loc[
    df_08a_base["YEAR"].between(2027, 2031)
]

fig, ax = plt.subplots(figsize=(13, 7))

x_08a = np.arange(len(dcf_data_08a))

ax.bar(
    x_08a - 0.18,
    dcf_data_08a["FCFF"] / 1e9,
    width=0.36,
    label="Nominal FCFF",
    color="#376996"
)

ax.bar(
    x_08a + 0.18,
    dcf_data_08a["DISCOUNTED_FCFF"] / 1e9,
    width=0.36,
    label="Discounted FCFF",
    color="#16876B"
)

ax.set_xticks(x_08a, dcf_data_08a["YEAR"])
ax.set_title("Discounted Cash Flow - Base Case")
ax.set_ylabel("BRL Billion")
ax.legend()

finish_08a(fig, "138_individual_discounted_cash_flow.png")

# ============================================================
# 22. PLOT 139 - ENTERPRISE VALUE COMPOSITION
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

components_08a = [
    valuation_08a["PV_EXPLICIT_FCFF"] / 1e9,
    valuation_08a["PV_TERMINAL_VALUE"] / 1e9,
    enterprise_value_08a / 1e9
]

bars = ax.bar(
    ["PV Explicit FCFF", "PV Terminal Value", "Enterprise Value"],
    components_08a,
    color=["#376996", "#16876B", "#17324D"]
)

ax.bar_label(bars, fmt="%.2f", padding=4)
ax.margins(y=0.15)
ax.set_title("Enterprise Value Composition")
ax.set_ylabel("BRL Billion")

finish_08a(fig, "139_individual_enterprise_value_composition.png")

# ============================================================
# 23. PLOT 140 - ENTERPRISE TO EQUITY BRIDGE
# ============================================================

net_debt_08a = valuation_08a["HISTORICAL_NET_DEBT"]

if pd.notna(net_debt_08a) and pd.notna(equity_value_08a):

    ev_bn = enterprise_value_08a / 1e9
    eq_bn = equity_value_08a / 1e9

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.bar(
        0, ev_bn,
        color="#376996",
        width=0.55
    )

    ax.bar(
        1,
        abs(eq_bn - ev_bn),
        bottom=min(ev_bn, eq_bn),
        color="#C0392B" if net_debt_08a >= 0 else "#16876B",
        width=0.55
    )

    ax.bar(
        2, eq_bn,
        color="#17324D",
        width=0.55
    )

    ax.plot([0.275, 0.725], [ev_bn, ev_bn], color="gray")
    ax.plot([1.275, 1.725], [eq_bn, eq_bn], color="gray")

    ax.set_xticks(
        [0, 1, 2],
        ["Enterprise Value", "Net Debt Adjustment", "Equity Proxy"]
    )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Enterprise to Equity Value Bridge")
    ax.set_ylabel("BRL Billion")
    ax.set_xlabel("Net debt reference: historical 2025")

    finish_08a(fig, "140_individual_equity_value_bridge.png")

else:

    skip_08a(
        "140_individual_equity_value_bridge.png",
        "Historical net debt unavailable"
    )

# ============================================================
# 24. PLOT 141 - VALUATION SCENARIOS
# ============================================================

scenario_values_08a = (
    df_08a_valuation.set_index("SCENARIO")
    .reindex(["BEAR", "BASE", "BULL"])
)

fig, ax = plt.subplots(figsize=(12, 7))

scenario_values_08a[
    ["ENTERPRISE_VALUE", "EQUITY_VALUE_PROXY"]
].div(1e9).plot(
    kind="bar",
    ax=ax,
    color=["#376996", "#16876B"],
    rot=0
)

ax.set_title("Bear, Base and Bull Valuation")
ax.set_ylabel("BRL Billion")
ax.set_xlabel("Scenario")
ax.legend(["Enterprise Value", "Equity Value Proxy"])

finish_08a(fig, "141_individual_valuation_scenarios.png")

# ============================================================
# 25. PLOT 142 - WACC SENSITIVITY
# ============================================================

if not df_08a_sensitivity.empty:

    sensitivity_matrix_08a = (
        df_08a_sensitivity.assign(
            WACC_PCT=lambda d: d["WACC_PCT"].round(2),
            TERMINAL_GROWTH_PCT=lambda d:
                d["TERMINAL_GROWTH_PCT"].round(2)
        )
        .pivot_table(
            index="WACC_PCT",
            columns="TERMINAL_GROWTH_PCT",
            values="ENTERPRISE_VALUE",
            aggfunc="first"
        ) / 1e9
    )

    fig, ax = plt.subplots(figsize=(13, 9))

    sns.heatmap(
        sensitivity_matrix_08a,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Enterprise Value (BRL Billion)"}
    )

    ax.set_title("Individual DCF Sensitivity")
    ax.set_xlabel("Terminal Growth (%)")
    ax.set_ylabel("WACC (%)")

    finish_08a(fig, "142_individual_wacc_sensitivity.png")

else:

    skip_08a(
        "142_individual_wacc_sensitivity.png",
        "Sensitivity observations unavailable"
    )

# ============================================================
# 26. PLOT 143 - COST OF CAPITAL
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

cost_values_08a = [
    first_08a["COST_OF_EQUITY_PCT"],
    first_08a["COST_OF_DEBT_PCT"],
    first_08a["WACC_PCT"]
]

bars = ax.bar(
    ["Cost of Equity", "Pre-tax Cost of Debt", "WACC"],
    cost_values_08a,
    color=["#376996", "#C28E3B", "#16876B"]
)

ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.margins(y=0.15)
ax.set_title("Cost of Capital - Hypothetical Base Case")
ax.set_ylabel("Annual Rate (%)")

finish_08a(fig, "143_individual_cost_of_capital.png")

# ============================================================
# 27. PLOT 144 - TERMINAL VALUE DEPENDENCE
# ============================================================

terminal_share_08a = valuation_08a[
    "TERMINAL_VALUE_SHARE_PCT"
]

if pd.notna(terminal_share_08a):

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.barh(
        ["Terminal Value Dependence"],
        [terminal_share_08a],
        color=(
            "#C28E3B"
            if terminal_share_08a > 80
            else "#16876B"
        )
    )

    ax.axvline(
        80,
        linestyle="--",
        color="#C0392B",
        label="80% review threshold"
    )

    ax.set_xlim(
        min(0, terminal_share_08a - 10),
        max(105, terminal_share_08a * 1.12)
    )

    ax.set_title("Terminal Value Dependence")
    ax.set_xlabel("PV Terminal Value / Enterprise Value (%)")
    ax.legend()

    finish_08a(fig, "144_individual_terminal_dependence.png")

else:

    skip_08a(
        "144_individual_terminal_dependence.png",
        "Positive enterprise value required"
    )

# ============================================================
# 28. PLOT 145 - FINANCIAL KPI SCORECARD
# ============================================================

kpi_rows_08a = []

for _, row in df_08a_kpi_scorecard.iterrows():

    value = format_value_08a(row["VALUE"])

    if value != "N/A":
        value += f" {row['UNIT']}"

    kpi_rows_08a.append([row["METRIC"], value])

table_chart_08a(
    kpi_rows_08a,
    "Historical Financial KPI Scorecard - 2025",
    "145_individual_kpi_scorecard.png"
)

# ============================================================
# 29. PLOT 146 - EXECUTIVE VALUATION SUMMARY
# ============================================================

summary_rows_08a = [
    [
        "Enterprise Value - Base Case",
        f"BRL {format_value_08a(enterprise_value_08a / 1e9)} B"
    ],
    [
        "Equity Value Proxy",
        f"BRL {format_value_08a(equity_value_08a / 1e9)} B"
    ],
    [
        "WACC",
        f"{format_value_08a(valuation_08a['WACC_PCT'])}%"
    ],
    [
        "Terminal Growth",
        f"{format_value_08a(valuation_08a['TERMINAL_GROWTH_PCT'])}%"
    ],
    [
        "Revenue CAGR 2026-2031",
        f"{format_value_08a(revenue_cagr_08a)}%"
    ],
    [
        "EBITDA CAGR 2026-2031",
        f"{format_value_08a(ebitda_cagr_08a)}%"
    ],
    [
        "FCFF 2031",
        f"BRL {format_value_08a(last_08a['FCFF'] / 1e9)} B"
    ],
    [
        "Cumulative FCFF 2027-2031",
        f"BRL {format_value_08a(cumulative_fcff_08a / 1e9)} B"
    ],
    [
        "FCFF Margin 2031",
        f"{format_value_08a(fcff_margin_08a)}%"
    ],
    [
        "Projected FCFF / Modeled EV",
        f"{format_value_08a(fcff_yield_08a)}%"
    ],
    [
        "Terminal Value Dependence",
        f"{format_value_08a(terminal_share_08a)}%"
    ],
    [
        "Beta Source",
        str(valuation_08a["BETA_SOURCE"])
    ],
    [
        "Market Upside",
        "NOT VALIDATED"
    ]
]

table_chart_08a(
    summary_rows_08a,
    "Individual Company Valuation - Executive Summary",
    "146_individual_valuation_summary.png"
)

# ============================================================
# 30. VALIDATION
# ============================================================

checks_08a = {
    "Complete Base Case forecast":
        len(df_08a_base) == 6,

    "Unique forecast scenario and year":
        not df_08a_forecast.duplicated(
            ["SCENARIO", "YEAR"]
        ).any(),

    "Single selected company":
        df_08a_forecast["CVM_CODE"].nunique() == 1,

    "Enterprise value identity":
        np.isclose(
            enterprise_value_08a,
            valuation_08a["PV_EXPLICIT_FCFF"]
            + valuation_08a["PV_TERMINAL_VALUE"],
            rtol=1e-8,
            atol=0.01
        ),

    "WACC exceeds terminal growth":
        valuation_08a["WACC_PCT"]
        > valuation_08a["TERMINAL_GROWTH_PCT"],

    "Original source shapes preserved":
        all(
            source.shape == source_shapes_08a[name]
            for name, source in sources_08a.items()
        )
}

df_08a_validation = pd.DataFrame([
    {
        "CHECK": name,
        "STATUS": "PASSED" if bool(result) else "REVIEW"
    }
    for name, result in checks_08a.items()
])

# ============================================================
# 31. REPORT EXPORTS
# ============================================================

reports_08a = {
    "08A_individual_historical.csv":
        df_08a_historical,

    "08A_individual_forecast.csv":
        df_08a_forecast,

    "08A_individual_financial_model.csv":
        df_08a_financial_model.reset_index(),

    "08A_individual_valuation.csv":
        df_08a_valuation,

    "08A_individual_sensitivity.csv":
        df_08a_sensitivity,

    "08A_individual_kpi_scorecard.csv":
        df_08a_kpi_scorecard,

    "08A_individual_executive_summary.csv":
        df_08a_summary,

    "08A_individual_validation.csv":
        df_08a_validation,

    "08A_skipped_plots.csv":
        pd.DataFrame(
            skipped_08a,
            columns=["PLOT", "REASON"]
        )
}

saved_reports_08a = []

if SAVE_OUTPUTS_08A:

    for filename, data in reports_08a.items():

        data.to_csv(
            REPORTS_DIR_08A / filename,
            index=False,
            encoding="utf-8-sig"
        )

        saved_reports_08a.append(filename)

# ============================================================
# 32. FINAL EXECUTION STATUS
# ============================================================

print("\n" + "=" * 90)
print("INDIVIDUAL COMPANY VALUATION SUMMARY")
print("=" * 90)

print(df_08a_summary.to_string(index=False))

print("\nFINANCIAL MODEL - BASE CASE")
print(df_08a_financial_model.to_string())

print("\nVALIDATION")
print(df_08a_validation.to_string(index=False))

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 08A")
print("=" * 90)

print(f"Selected company: {COMPANY_NAME_08A}")
print(f"CVM code: {selected_code_08a}")
print(f"Available company universe: {len(df_08a_company_list)}")
print(f"Forecast observations: {len(df_08a_forecast)}")
print(f"Valuation scenarios: {len(df_08a_valuation)}")
print(f"Generated plots: {len(generated_08a)}")
print(f"Skipped plots: {len(skipped_08a)}")
print(f"Reports saved: {len(saved_reports_08a)}")

print(
    "Validation failures: "
    f"{df_08a_validation['STATUS'].eq('REVIEW').sum()}"
)

print(f"Output files saved: {SAVE_OUTPUTS_08A}")
print(f"Execution time: {time.perf_counter() - start_08a:.2f}s")

print("Additional API requests: NO")
print("Original source modified: NO")
print("Machine learning forecast: NO")
print("Market investment return validated: NO")
print("Production valuation ready: NO")

if SAVE_OUTPUTS_08A:

    print(f"Company plots: {PLOTS_DIR_08A}")
    print(f"Company reports: {REPORTS_DIR_08A}")

print("=" * 90)
print("STATUS: INDIVIDUAL VALUATION ANALYSIS COMPLETED")
print("=" * 90)