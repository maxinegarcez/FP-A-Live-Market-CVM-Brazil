# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 12:40:55 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL

SCRIPT 08E - INTEGRATED DCF RECALCULATION

Corporate Finance
Equity Research
Financial Modeling
Discounted Cash Flow
"""

# =============================================================================
# 01. IMPORTS
# =============================================================================

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython import get_ipython


# =============================================================================
# 02. CONFIGURATION
# =============================================================================

START_TIME_08E = time.perf_counter()

SAVE_OUTPUTS_08E = False

DPI_08E = 300

PROJECT_ROOT_08E = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

PLOTS_DIR_08E = PROJECT_ROOT_08E / "OUTPUT" / "PLOTS"
REPORTS_DIR_08E = PROJECT_ROOT_08E / "OUTPUT" / "REPORTS"

VALUATION_DATE_08E = pd.Timestamp("2026-12-31")

HISTORICAL_YEAR_08E = 2025
TRANSITION_YEAR_08E = 2026

FORECAST_YEARS_08E = list(range(2027, 2032))
TERMINAL_YEAR_08E = 2032

TAX_RATE_08E = 0.34

DEBT_WEIGHT_08E = 0.30
EQUITY_WEIGHT_08E = 0.70

TOP_COMPANIES_08E = 15

MINIMUM_WACC_GROWTH_SPREAD_08E = 0.01

COMPANY_KEYS_08E = [
    "CNPJ_NORMALIZED",
    "CVM_CODE"
]

SCENARIO_KEYS_08E = COMPANY_KEYS_08E + [
    "SCENARIO"
]

SCENARIOS_08E = {

    "BEAR": {
        "ERP": 0.08,
        "CREDIT_SPREAD": 0.06,
        "GROWTH_ADJUSTMENT": -0.03,
        "MARGIN_ADJUSTMENT": -0.02,
        "TERMINAL_GROWTH": 0.025
    },

    "BASE": {
        "ERP": 0.06,
        "CREDIT_SPREAD": 0.04,
        "GROWTH_ADJUSTMENT": 0.00,
        "MARGIN_ADJUSTMENT": 0.00,
        "TERMINAL_GROWTH": 0.04
    },

    "BULL": {
        "ERP": 0.04,
        "CREDIT_SPREAD": 0.02,
        "GROWTH_ADJUSTMENT": 0.03,
        "MARGIN_ADJUSTMENT": 0.02,
        "TERMINAL_GROWTH": 0.05
    }
}

GENERATED_PLOTS_08E = []
SKIPPED_PLOTS_08E = []
SAVED_REPORTS_08E = []


# =============================================================================
# 03. SUPPORT FUNCTIONS
# =============================================================================

def section_08e(title):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def get_source_08e(name):

    namespaces = [globals()]

    ipython = get_ipython()

    if ipython is not None:

        namespaces.append(ipython.user_ns)

        if hasattr(ipython, "user_global_ns"):
            namespaces.append(ipython.user_global_ns)

    for namespace in namespaces:

        if name in namespace:
            return namespace[name]

    raise NameError(
        f"Required in-memory object unavailable: {name}"
    )


def safe_number_08e(value):

    try:

        value = float(value)

        if np.isfinite(value):
            return value

    except (TypeError, ValueError):
        pass

    return np.nan


def save_report_08e(dataframe, filename):

    if SAVE_OUTPUTS_08E:

        REPORTS_DIR_08E.mkdir(
            parents=True,
            exist_ok=True
        )

        dataframe.to_csv(
            REPORTS_DIR_08E / filename,
            index=False,
            encoding="utf-8-sig"
        )

        SAVED_REPORTS_08E.append(filename)


def finish_plot_08e(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_08E:

        PLOTS_DIR_08E.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            PLOTS_DIR_08E / f"{number:03d}_{name}.png",
            dpi=DPI_08E,
            bbox_inches="tight"
        )

    GENERATED_PLOTS_08E.append(number)

    plt.show()
    plt.close(fig)


def skip_plot_08e(number, reason):

    SKIPPED_PLOTS_08E.append(number)

    print(
        f"SKIPPED PLOT {number}: {reason}"
    )


def clean_plot_series_08e(data):

    return pd.to_numeric(
        data,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()


def bar_plot_08e(
    data,
    number,
    filename,
    title,
    ylabel,
    horizontal=False
):

    data = clean_plot_series_08e(data)

    if data.empty:

        skip_plot_08e(
            number,
            "No eligible observations"
        )

        return

    fig, ax = plt.subplots(figsize=(13, 7))

    data.plot(
        kind="barh" if horizontal else "bar",
        ax=ax
    )

    ax.set_title(title)

    if horizontal:
        ax.set_xlabel(ylabel)
    else:
        ax.set_ylabel(ylabel)

    ax.grid(
        axis="x" if horizontal else "y",
        alpha=0.25
    )

    finish_plot_08e(
        fig,
        number,
        filename
    )


def histogram_08e(
    data,
    number,
    filename,
    title,
    xlabel
):

    data = clean_plot_series_08e(data)

    if data.empty:

        skip_plot_08e(
            number,
            "No eligible observations"
        )

        return

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(
        data,
        bins=25,
        edgecolor="black",
        alpha=0.80
    )

    ax.axvline(
        data.median(),
        linestyle="--",
        label="Median"
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Companies")
    ax.legend()
    ax.grid(alpha=0.20)

    finish_plot_08e(
        fig,
        number,
        filename
    )


# =============================================================================
# 04. EXECUTION HEADER
# =============================================================================

section_08e(
    "SCRIPT 08E - INTEGRATED DCF RECALCULATION"
)

print("Execution timestamp:", pd.Timestamp.now())
print("Project root:", PROJECT_ROOT_08E)
print("Valuation date:", VALUATION_DATE_08E.date())
print("Save outputs:", SAVE_OUTPUTS_08E)
print("Additional API requests: DISABLED")
print("Original source modification: DISABLED")
print("Unverified market mappings: BLOCKED")


# =============================================================================
# 05. SOURCE SCHEMA VALIDATION
# =============================================================================

REQUIRED_SCHEMAS_08E = {

    "df_08c_enriched": [

        "CNPJ_NORMALIZED",
        "CVM_CODE",
        "COMPANY_NAME",
        "CVM_SECTOR",
        "PERIOD_END",
        "REVENUE",
        "PRIOR_REVENUE",
        "EBIT",
        "NET_DEBT",
        "GROSS_DEBT",
        "TOTAL_EQUITY",
        "DA_EXPANDED_08C",
        "CAPEX_EXPANDED_08C",
        "EBITDA_EXPANDED_08C",
        "FCFF_EXPANDED_08C",
        "OPERATING_WORKING_CAPITAL_PROXY",
        "VALUATION_BETA",
        "BETA_SOURCE"
    ],

    "df_08c_eligibility": [

        "CNPJ_NORMALIZED",
        "CVM_CODE",
        "DCF_ELIGIBLE_EXPANDED",
        "FAILED_GATES_EXPANDED"
    ],

    "df_08_valuation": [

        "CNPJ_NORMALIZED",
        "CVM_CODE",
        "SCENARIO",
        "ENTERPRISE_VALUE",
        "EQUITY_VALUE_PROXY",
        "WACC_PCT"
    ],

    "df_macro_long": [

        "REFERENCE_DATE",
        "INDICATOR",
        "VALUE",
        "QUALITY_STATUS"
    ]
}

SOURCE_OBJECTS_08E = {}
SCHEMA_ERRORS_08E = []

section_08e(
    "IN-MEMORY SOURCE AND SCHEMA VALIDATION"
)

for name, required_columns in REQUIRED_SCHEMAS_08E.items():

    try:

        source = get_source_08e(name)

        if not isinstance(source, pd.DataFrame):

            raise TypeError(
                "Object is not a DataFrame"
            )

        missing_columns = [

            column
            for column in required_columns
            if column not in source.columns
        ]

        if missing_columns:

            SCHEMA_ERRORS_08E.append(
                f"{name}: {missing_columns}"
            )

        else:

            SOURCE_OBJECTS_08E[name] = source

            print(
                f"{name:<35}",
                str(source.shape).ljust(20),
                "OK"
            )

    except Exception as error:

        SCHEMA_ERRORS_08E.append(
            f"{name}: {error}"
        )

if SCHEMA_ERRORS_08E:

    raise RuntimeError(

        "Schema validation failed:\n"

        + "\n".join(SCHEMA_ERRORS_08E)
    )

SOURCE_SHAPES_08E = {

    name: source.shape

    for name, source in SOURCE_OBJECTS_08E.items()
}


# =============================================================================
# 06. CORPORATE INPUT PANEL
# =============================================================================

df_08e_financial = SOURCE_OBJECTS_08E[
    "df_08c_enriched"
].copy()

df_08e_eligibility = SOURCE_OBJECTS_08E[
    "df_08c_eligibility"
].copy()

if df_08e_financial.duplicated(
    COMPANY_KEYS_08E
).any():

    raise ValueError(
        "Duplicate corporate identifiers"
    )

if df_08e_eligibility.duplicated(
    COMPANY_KEYS_08E
).any():

    raise ValueError(
        "Duplicate eligibility identifiers"
    )

eligibility_columns_08e = [

    "DCF_ELIGIBLE_EXPANDED",
    "FAILED_GATES_EXPANDED"
]

df_08e_financial = df_08e_financial.drop(

    columns=eligibility_columns_08e,

    errors="ignore"
)

df_08e_financial = df_08e_financial.merge(

    df_08e_eligibility[

        COMPANY_KEYS_08E

        + eligibility_columns_08e
    ],

    on=COMPANY_KEYS_08E,

    how="left",

    validate="one_to_one"
)

df_08e_eligible = df_08e_financial.loc[

    df_08e_financial[
        "DCF_ELIGIBLE_EXPANDED"
    ].eq(True)

].copy()

section_08e(
    "CORPORATE VALUATION POPULATION"
)

print(
    "Corporate population:",
    len(df_08e_financial)
)

print(
    "Expanded DCF eligible companies:",
    len(df_08e_eligible)
)

print(
    "Companies outside expanded eligibility:",
    len(df_08e_financial) - len(df_08e_eligible)
)


# =============================================================================
# 07. RISK-FREE RATE
# =============================================================================

macro_08e = SOURCE_OBJECTS_08E[
    "df_macro_long"
].copy()

macro_08e["REFERENCE_DATE"] = pd.to_datetime(

    macro_08e["REFERENCE_DATE"],

    errors="coerce"
)

macro_08e["VALUE"] = pd.to_numeric(

    macro_08e["VALUE"],

    errors="coerce"
)

MARKET_REFERENCE_DATE_08E = pd.Timestamp(
    "2026-12-11"
)

rf_candidates_08e = macro_08e.loc[

    macro_08e["INDICATOR"].eq(
        "SELIC_ANNUALIZED"
    )

    & macro_08e["QUALITY_STATUS"].eq(
        "PASSED_BASIC_CHECKS"
    )

    & macro_08e["REFERENCE_DATE"].le(
        MARKET_REFERENCE_DATE_08E
    )

    & macro_08e["VALUE"].notna()

].sort_values("REFERENCE_DATE")

if rf_candidates_08e.empty:

    raise ValueError(
        "Validated annualized Selic unavailable"
    )

rf_date_08e = rf_candidates_08e[
    "REFERENCE_DATE"
].max()

rf_latest_08e = rf_candidates_08e.loc[

    rf_candidates_08e[
        "REFERENCE_DATE"
    ].eq(rf_date_08e)
]

if rf_latest_08e["VALUE"].nunique() != 1:

    raise ValueError(
        "Conflicting risk-free rate observations"
    )

RISK_FREE_RATE_08E = (

    float(
        rf_latest_08e["VALUE"].iloc[0]
    ) / 100
)

if not 0 < RISK_FREE_RATE_08E < 1:

    raise ValueError(
        "Risk-free rate outside accepted range"
    )

rf_age_08e = (

    MARKET_REFERENCE_DATE_08E

    - rf_date_08e

).days

if rf_age_08e > 10:

    raise ValueError(
        "Risk-free rate exceeds maximum staleness"
    )

section_08e("RISK-FREE RATE")

print(
    "Market reference date:",
    MARKET_REFERENCE_DATE_08E.date()
)

print(
    "Risk-free observation date:",
    rf_date_08e.date()
)

print(
    "Annualized Selic proxy:",
    f"{RISK_FREE_RATE_08E:.4%}"
)

print(
    "Long-term sovereign yield:",
    "NOT AVAILABLE"
)


# =============================================================================
# 08. MARKET INTEGRATION GOVERNANCE
# =============================================================================

MARKET_INTEGRATION_STATUS_08E = (
    "UNVERIFIED_CORPORATE_MARKET_MAPPING_BLOCKED"
)

VALUATION_TIER_08E = (
    "TIER_3_REFERENCE_BETA_SCENARIO_WACC"
)

df_08e_market_governance = pd.DataFrame([

    {
        "COMPONENT": "Individual corporate beta",
        "STATUS": "BLOCKED_UNVERIFIED_MAPPING"
    },

    {
        "COMPONENT": "Market capitalization",
        "STATUS": "BLOCKED_UNVERIFIED_SHARE_STRUCTURE"
    },

    {
        "COMPONENT": "Capital structure",
        "STATUS": "HYPOTHETICAL_70_30"
    },

    {
        "COMPONENT": "Cost of debt",
        "STATUS": "SELIC_PLUS_SCENARIO_SPREAD"
    },

    {
        "COMPONENT": "Fair value per share",
        "STATUS": "BLOCKED"
    },

    {
        "COMPONENT": "Market upside downside",
        "STATUS": "BLOCKED"
    },

    {
        "COMPONENT": "Historical net debt",
        "STATUS": "2025_REFERENCE_PROXY"
    },

    {
        "COMPONENT": "Historical revenue growth",
        "STATUS": "RECALCULATED_FROM_REVENUE"
    }
])

section_08e(
    "MARKET INTEGRATION GOVERNANCE"
)

print(
    df_08e_market_governance.to_string(
        index=False
    )
)


# =============================================================================
# 09. SCENARIO PARAMETERS
# =============================================================================

scenario_parameter_records_08e = []

for scenario, parameters in SCENARIOS_08E.items():

    scenario_parameter_records_08e.append({

        "SCENARIO": scenario,

        "RISK_FREE_RATE_PCT":
            RISK_FREE_RATE_08E * 100,

        "ERP_PCT":
            parameters["ERP"] * 100,

        "CREDIT_SPREAD_PCT":
            parameters["CREDIT_SPREAD"] * 100,

        "GROWTH_ADJUSTMENT_PP":
            parameters["GROWTH_ADJUSTMENT"] * 100,

        "MARGIN_ADJUSTMENT_PP":
            parameters["MARGIN_ADJUSTMENT"] * 100,

        "TERMINAL_GROWTH_PCT":
            parameters["TERMINAL_GROWTH"] * 100,

        "TAX_RATE_PCT":
            TAX_RATE_08E * 100,

        "DEBT_WEIGHT_PCT":
            DEBT_WEIGHT_08E * 100,

        "EQUITY_WEIGHT_PCT":
            EQUITY_WEIGHT_08E * 100
    })

df_08e_scenario_parameters = pd.DataFrame(
    scenario_parameter_records_08e
)

section_08e(
    "DCF SCENARIO PARAMETERS"
)

print(
    df_08e_scenario_parameters.to_string(
        index=False
    )
)


# =============================================================================
# 10. CORPORATE DCF ENGINE
# =============================================================================

forecast_records_08e = []
valuation_records_08e = []
exclusion_records_08e = []
historical_records_08e = []

for _, company in df_08e_eligible.iterrows():

    company_identity = {

        "CNPJ_NORMALIZED":
            company["CNPJ_NORMALIZED"],

        "CVM_CODE":
            company["CVM_CODE"],

        "COMPANY_NAME":
            company["COMPANY_NAME"],

        "CVM_SECTOR":
            company["CVM_SECTOR"]
    }

    revenue = safe_number_08e(
        company["REVENUE"]
    )

    prior_revenue = safe_number_08e(
        company["PRIOR_REVENUE"]
    )

    ebit = safe_number_08e(
        company["EBIT"]
    )

    da = safe_number_08e(
        company["DA_EXPANDED_08C"]
    )

    capex = safe_number_08e(
        company["CAPEX_EXPANDED_08C"]
    )

    net_debt = safe_number_08e(
        company["NET_DEBT"]
    )

    nwc = safe_number_08e(

        company[
            "OPERATING_WORKING_CAPITAL_PROXY"
        ]
    )

    historical_fcff = safe_number_08e(
        company["FCFF_EXPANDED_08C"]
    )

    beta = safe_number_08e(
        company["VALUATION_BETA"]
    )

    beta_source = str(
        company["BETA_SOURCE"]
    )

    period_end = pd.to_datetime(

        company["PERIOD_END"],

        errors="coerce"
    )

    required_values = [

        revenue,
        prior_revenue,
        ebit,
        da,
        capex,
        net_debt,
        nwc,
        historical_fcff,
        beta
    ]

    input_errors = []

    if not np.isfinite(required_values).all():

        input_errors.append(
            "NON_FINITE_FINANCIAL_INPUT"
        )

    if revenue <= 0:

        input_errors.append(
            "NON_POSITIVE_REVENUE"
        )

    if prior_revenue <= 0:

        input_errors.append(
            "NON_POSITIVE_PRIOR_REVENUE"
        )

    if da < 0 or capex < 0:

        input_errors.append(
            "NEGATIVE_DA_OR_CAPEX"
        )

    if beta <= 0:

        input_errors.append(
            "NON_POSITIVE_REFERENCE_BETA"
        )

    if pd.isna(period_end):

        input_errors.append(
            "MISSING_HISTORICAL_PERIOD"
        )

    elif (

        period_end.year != HISTORICAL_YEAR_08E

        or period_end.month != 12
    ):

        input_errors.append(
            "UNEXPECTED_HISTORICAL_PERIOD"
        )

    beta_source_upper = beta_source.upper()

    if not any(

        term in beta_source_upper

        for term in [

            "GENERIC",
            "REFERENCE",
            "MEDIAN",
            "PROXY"
        ]
    ):

        input_errors.append(
            "BETA_SOURCE_REQUIRES_REVIEW"
        )

    if input_errors:

        exclusion_records_08e.append({

            **company_identity,

            "SCENARIO": "ALL",

            "EXCLUSION_REASON":
                " | ".join(input_errors)
        })

        continue

    historical_growth = (

        revenue / prior_revenue - 1
    )

    initial_growth = float(

        np.clip(

            historical_growth,

            -0.10,

            0.20
        )
    )

    historical_ebit_margin = ebit / revenue

    da_ratio = da / revenue

    capex_ratio = capex / revenue

    nwc_ratio = nwc / revenue

    historical_records_08e.append({

        **company_identity,

        "YEAR": HISTORICAL_YEAR_08E,

        "REVENUE": revenue,

        "PRIOR_REVENUE": prior_revenue,

        "EBIT": ebit,

        "DA": da,

        "EBITDA": ebit + da,

        "CAPEX": capex,

        "OPERATING_NWC": nwc,

        "FCFF": historical_fcff,

        "NET_DEBT": net_debt,

        "EBIT_MARGIN":
            historical_ebit_margin,

        "DA_RATIO": da_ratio,

        "CAPEX_RATIO": capex_ratio,

        "NWC_RATIO": nwc_ratio,

        "HISTORICAL_REVENUE_GROWTH":
            historical_growth,

        "INITIAL_GROWTH":
            initial_growth,

        "GROWTH_CAPPED_FLAG":

            not np.isclose(
                historical_growth,
                initial_growth
            ),

        "BETA": beta,

        "BETA_SOURCE": beta_source
    })

    for scenario, parameters in SCENARIOS_08E.items():

        cost_of_equity = (

            RISK_FREE_RATE_08E

            + beta * parameters["ERP"]
        )

        cost_of_debt = (

            RISK_FREE_RATE_08E

            + parameters["CREDIT_SPREAD"]
        )

        wacc = (

            EQUITY_WEIGHT_08E
            * cost_of_equity

            + DEBT_WEIGHT_08E
            * cost_of_debt
            * (1 - TAX_RATE_08E)
        )

        terminal_growth = parameters[
            "TERMINAL_GROWTH"
        ]

        if (

            not np.isfinite(wacc)

            or wacc - terminal_growth
            < MINIMUM_WACC_GROWTH_SPREAD_08E
        ):

            exclusion_records_08e.append({

                **company_identity,

                "SCENARIO": scenario,

                "EXCLUSION_REASON":
                    "INSUFFICIENT_WACC_GROWTH_SPREAD"
            })

            continue

        scenario_growth = float(

            np.clip(

                initial_growth
                + parameters["GROWTH_ADJUSTMENT"],

                -0.15,

                0.25
            )
        )

        scenario_margin = (

            historical_ebit_margin

            + parameters["MARGIN_ADJUSTMENT"]
        )

        previous_revenue = revenue
        previous_nwc = nwc

        scenario_forecasts = []

        years = [

            TRANSITION_YEAR_08E

        ] + FORECAST_YEARS_08E

        for position, year in enumerate(years):

            convergence_weight = (

                position / (len(years) - 1)
            )

            growth = (

                scenario_growth
                * (1 - convergence_weight)

                + terminal_growth
                * convergence_weight
            )

            projected_revenue = (

                previous_revenue * (1 + growth)
            )

            projected_ebit = (

                projected_revenue * scenario_margin
            )

            projected_da = (

                projected_revenue * da_ratio
            )

            projected_capex = (

                projected_revenue * capex_ratio
            )

            projected_nwc = (

                projected_revenue * nwc_ratio
            )

            delta_nwc = (

                projected_nwc - previous_nwc
            )

            operating_tax = (

                max(projected_ebit, 0)
                * TAX_RATE_08E
            )

            nopat = (

                projected_ebit - operating_tax
            )

            fcff = (

                nopat

                + projected_da

                - projected_capex

                - delta_nwc
            )

            discount_period = (

                year - TRANSITION_YEAR_08E
            )

            discount_factor = (

                1 / (1 + wacc) ** discount_period
            )

            discounted_fcff = (

                fcff * discount_factor

                if discount_period > 0

                else np.nan
            )

            scenario_forecasts.append({

                **company_identity,

                "SCENARIO": scenario,

                "YEAR": year,

                "PERIOD_STATUS":

                    "TRANSITION_ESTIMATE"

                    if year == TRANSITION_YEAR_08E

                    else "EXPLICIT_FORECAST",

                "REVENUE": projected_revenue,

                "REVENUE_GROWTH_PCT":
                    growth * 100,

                "EBIT": projected_ebit,

                "EBIT_MARGIN_PCT":
                    scenario_margin * 100,

                "OPERATING_TAX":
                    operating_tax,

                "NOPAT": nopat,

                "DA": projected_da,

                "EBITDA":
                    projected_ebit + projected_da,

                "CAPEX": projected_capex,

                "OPENING_OPERATING_NWC":
                    previous_nwc,

                "OPERATING_NWC":
                    projected_nwc,

                "DELTA_NWC":
                    delta_nwc,

                "FCFF": fcff,

                "FCFF_MARGIN_PCT":

                    fcff / projected_revenue * 100,

                "DISCOUNT_PERIOD":
                    discount_period,

                "DISCOUNT_FACTOR":
                    discount_factor,

                "DISCOUNTED_FCFF":
                    discounted_fcff,

                "WACC_PCT":
                    wacc * 100,

                "COST_OF_EQUITY_PCT":
                    cost_of_equity * 100,

                "COST_OF_DEBT_PCT":
                    cost_of_debt * 100,

                "TAX_RATE_PCT":
                    TAX_RATE_08E * 100
            })

            previous_revenue = projected_revenue

            previous_nwc = projected_nwc

        forecast_frame = pd.DataFrame(
            scenario_forecasts
        )

        terminal_revenue = (

            previous_revenue
            * (1 + terminal_growth)
        )

        terminal_ebit = (

            terminal_revenue * scenario_margin
        )

        terminal_tax = (

            max(terminal_ebit, 0)
            * TAX_RATE_08E
        )

        terminal_nopat = (

            terminal_ebit - terminal_tax
        )

        terminal_da = (

            terminal_revenue * da_ratio
        )

        terminal_capex = (

            terminal_revenue * capex_ratio
        )

        terminal_nwc = (

            terminal_revenue * nwc_ratio
        )

        terminal_delta_nwc = (

            terminal_nwc - previous_nwc
        )

        terminal_fcff = (

            terminal_nopat

            + terminal_da

            - terminal_capex

            - terminal_delta_nwc
        )

        if (

            not np.isfinite(terminal_fcff)

            or terminal_fcff <= 0
        ):

            exclusion_records_08e.append({

                **company_identity,

                "SCENARIO": scenario,

                "EXCLUSION_REASON":
                    "NON_POSITIVE_OR_INVALID_TERMINAL_FCFF"
            })

            continue

        terminal_value = (

            terminal_fcff

            / (wacc - terminal_growth)
        )

        pv_terminal_value = (

            terminal_value

            / (1 + wacc) ** len(
                FORECAST_YEARS_08E
            )
        )

        pv_explicit_fcff = forecast_frame.loc[

            forecast_frame["YEAR"].isin(
                FORECAST_YEARS_08E
            ),

            "DISCOUNTED_FCFF"

        ].sum(

            min_count=len(
                FORECAST_YEARS_08E
            )
        )

        enterprise_value = (

            pv_explicit_fcff
            + pv_terminal_value
        )

        equity_value = (

            enterprise_value - net_debt
        )

        if (

            not np.isfinite(enterprise_value)

            or enterprise_value <= 0
        ):

            exclusion_records_08e.append({

                **company_identity,

                "SCENARIO": scenario,

                "EXCLUSION_REASON":
                    "NON_POSITIVE_OR_INVALID_EV"
            })

            continue

        terminal_share = (

            pv_terminal_value

            / enterprise_value

            * 100
        )

        forecast_records_08e.extend(
            scenario_forecasts
        )

        valuation_records_08e.append({

            **company_identity,

            "SCENARIO": scenario,

            "VALUATION_DATE":
                VALUATION_DATE_08E,

            "HISTORICAL_REFERENCE_DATE":
                period_end,

            "NET_DEBT_REFERENCE_DATE":
                period_end,

            "VALUATION_TIER":
                VALUATION_TIER_08E,

            "BETA": beta,

            "BETA_SOURCE": beta_source,

            "RISK_FREE_RATE_PCT":
                RISK_FREE_RATE_08E * 100,

            "ERP_PCT":
                parameters["ERP"] * 100,

            "CREDIT_SPREAD_PCT":
                parameters["CREDIT_SPREAD"] * 100,

            "COST_OF_EQUITY_PCT":
                cost_of_equity * 100,

            "COST_OF_DEBT_PCT":
                cost_of_debt * 100,

            "TAX_RATE_PCT":
                TAX_RATE_08E * 100,

            "DEBT_WEIGHT_PCT":
                DEBT_WEIGHT_08E * 100,

            "EQUITY_WEIGHT_PCT":
                EQUITY_WEIGHT_08E * 100,

            "WACC_PCT":
                wacc * 100,

            "TERMINAL_GROWTH_PCT":
                terminal_growth * 100,

            "WACC_GROWTH_SPREAD_PP":

                (wacc - terminal_growth) * 100,

            "TERMINAL_YEAR":
                TERMINAL_YEAR_08E,

            "TERMINAL_REVENUE":
                terminal_revenue,

            "TERMINAL_EBIT":
                terminal_ebit,

            "TERMINAL_TAX":
                terminal_tax,

            "TERMINAL_NOPAT":
                terminal_nopat,

            "TERMINAL_DA":
                terminal_da,

            "TERMINAL_CAPEX":
                terminal_capex,

            "TERMINAL_OPERATING_NWC":
                terminal_nwc,

            "TERMINAL_DELTA_NWC":
                terminal_delta_nwc,

            "TERMINAL_FCFF":
                terminal_fcff,

            "TERMINAL_VALUE":
                terminal_value,

            "PV_TERMINAL_VALUE":
                pv_terminal_value,

            "PV_EXPLICIT_FCFF":
                pv_explicit_fcff,

            "ENTERPRISE_VALUE":
                enterprise_value,

            "HISTORICAL_NET_DEBT":
                net_debt,

            "EQUITY_VALUE_PROXY":
                equity_value,

            "TERMINAL_VALUE_SHARE_PCT":
                terminal_share,

            "TERMINAL_DEPENDENCE_FLAG":
                terminal_share > 80,

            "NEGATIVE_EQUITY_FLAG":
                equity_value < 0,

            "FAIR_VALUE_PER_SHARE":
                np.nan,

            "UPSIDE_DOWNSIDE_PCT":
                np.nan,

            "MARGIN_OF_SAFETY_PCT":
                np.nan,

            "MARKET_INTEGRATION_STATUS":
                MARKET_INTEGRATION_STATUS_08E,

            "VALUATION_STATUS":
                "PRELIMINARY_SCENARIO_DCF",

            "PRODUCTION_READY": False,

            "POINT_IN_TIME_READY": False,

            "ML_READY": False
        })


# =============================================================================
# 11. CONSOLIDATED DATAFRAMES
# =============================================================================

df_08e_historical = pd.DataFrame(
    historical_records_08e
)

df_08e_forecast = pd.DataFrame(
    forecast_records_08e
)

df_08e_valuation = pd.DataFrame(
    valuation_records_08e
)

df_08e_exclusions = pd.DataFrame(

    exclusion_records_08e,

    columns=COMPANY_KEYS_08E + [

        "COMPANY_NAME",

        "CVM_SECTOR",

        "SCENARIO",

        "EXCLUSION_REASON"
    ]
)

if df_08e_valuation.empty:

    print(
        df_08e_exclusions.to_string(
            index=False
        )
    )

    raise RuntimeError(

        "No completed DCF scenarios. "

        "Review the exclusion diagnostics."
    )

df_08e_base = df_08e_valuation.loc[

    df_08e_valuation["SCENARIO"].eq("BASE")

].copy()

section_08e(
    "DCF RECALCULATION RESULTS"
)

print(
    "Historical input panel:",
    df_08e_historical.shape
)

print(
    "Forecast panel:",
    df_08e_forecast.shape
)

print(
    "Valuation panel:",
    df_08e_valuation.shape
)

print(
    "Completed Base Case companies:",
    len(df_08e_base)
)

print(
    "Excluded scenario records:",
    len(df_08e_exclusions)
)


# =============================================================================
# 12. ORIGINAL VERSUS RECALCULATED DCF
# =============================================================================

original_08e = SOURCE_OBJECTS_08E[
    "df_08_valuation"
].copy()

original_base_08e = original_08e.loc[

    original_08e["SCENARIO"].eq("BASE"),

    COMPANY_KEYS_08E + [

        "ENTERPRISE_VALUE",

        "EQUITY_VALUE_PROXY",

        "WACC_PCT"
    ]

].rename(columns={

    "ENTERPRISE_VALUE":
        "ORIGINAL_ENTERPRISE_VALUE",

    "EQUITY_VALUE_PROXY":
        "ORIGINAL_EQUITY_VALUE",

    "WACC_PCT":
        "ORIGINAL_WACC_PCT"
})

df_08e_comparison = df_08e_base.merge(

    original_base_08e,

    on=COMPANY_KEYS_08E,

    how="left",

    validate="one_to_one"
)

df_08e_comparison[
    "EV_CHANGE_ABSOLUTE"
] = (

    df_08e_comparison["ENTERPRISE_VALUE"]

    - df_08e_comparison[
        "ORIGINAL_ENTERPRISE_VALUE"
    ]
)

original_ev_08e = df_08e_comparison[
    "ORIGINAL_ENTERPRISE_VALUE"
].where(

    df_08e_comparison[
        "ORIGINAL_ENTERPRISE_VALUE"
    ].gt(0)
)

df_08e_comparison[
    "EV_CHANGE_PCT"
] = (

    df_08e_comparison["ENTERPRISE_VALUE"]

    / original_ev_08e

    - 1

) * 100

df_08e_comparison[
    "VALUATION_TRANSITION"
] = np.where(

    df_08e_comparison[
        "ORIGINAL_ENTERPRISE_VALUE"
    ].notna(),

    "RECALCULATED_EXISTING_VALUATION",

    "NEW_COMPLETED_VALUATION"
)


# =============================================================================
# 13. SCENARIO CONSISTENCY - CORRECTED
# =============================================================================

df_08e_scenario_comparison = (

    df_08e_valuation.pivot(

        index=COMPANY_KEYS_08E,

        columns="SCENARIO",

        values="ENTERPRISE_VALUE"

    ).reset_index()
)

company_labels_08e = df_08e_eligible[

    COMPANY_KEYS_08E + [

        "COMPANY_NAME",

        "CVM_SECTOR"
    ]

].copy()

df_08e_scenario_comparison = (

    df_08e_scenario_comparison.merge(

        company_labels_08e,

        on=COMPANY_KEYS_08E,

        how="left",

        validate="one_to_one"
    )
)

for scenario in ["BEAR", "BASE", "BULL"]:

    if scenario not in df_08e_scenario_comparison:

        df_08e_scenario_comparison[
            scenario
        ] = np.nan

df_08e_scenario_comparison[
    "COMPLETE_SCENARIO_SET"
] = (

    df_08e_scenario_comparison[

        ["BEAR", "BASE", "BULL"]

    ].notna().all(axis=1)
)

bear_above_base_08e = (

    df_08e_scenario_comparison["BEAR"]

    > df_08e_scenario_comparison["BASE"]
)

base_above_bull_08e = (

    df_08e_scenario_comparison["BASE"]

    > df_08e_scenario_comparison["BULL"]
)

df_08e_scenario_comparison[
    "SCENARIO_ORDER_REVIEW"
] = (

    df_08e_scenario_comparison[
        "COMPLETE_SCENARIO_SET"
    ]

    & (

        bear_above_base_08e

        | base_above_bull_08e
    )
)

df_08e_scenario_comparison[
    "SCENARIO_ORDER_STATUS"
] = np.select(

    [

        ~df_08e_scenario_comparison[
            "COMPLETE_SCENARIO_SET"
        ],

        df_08e_scenario_comparison[
            "SCENARIO_ORDER_REVIEW"
        ]
    ],

    [

        "NOT_TESTED_INCOMPLETE_SCENARIOS",

        "REVIEW_SCENARIO_ORDER"
    ],

    default="PASSED"
)


# =============================================================================
# 14. WACC AND TERMINAL GROWTH SENSITIVITY
# =============================================================================

sensitivity_records_08e = []

for _, valuation in df_08e_base.iterrows():

    company_forecast = df_08e_forecast.loc[

        df_08e_forecast["CNPJ_NORMALIZED"].eq(
            valuation["CNPJ_NORMALIZED"]
        )

        & df_08e_forecast["CVM_CODE"].eq(
            valuation["CVM_CODE"]
        )

        & df_08e_forecast["SCENARIO"].eq(
            "BASE"
        )

        & df_08e_forecast["YEAR"].isin(
            FORECAST_YEARS_08E
        )

    ].sort_values("YEAR")

    if (

        company_forecast["YEAR"].tolist()

        != FORECAST_YEARS_08E
    ):

        continue

    final_year = company_forecast.iloc[-1]

    base_wacc = valuation["WACC_PCT"] / 100

    base_growth = (

        valuation["TERMINAL_GROWTH_PCT"] / 100
    )

    for wacc_shift in [

        -0.02, -0.01, 0.00, 0.01, 0.02
    ]:

        for growth_shift in [

            -0.02, -0.01, 0.00, 0.01, 0.02
        ]:

            wacc = base_wacc + wacc_shift

            growth = base_growth + growth_shift

            if (

                wacc <= 0

                or wacc - growth

                < MINIMUM_WACC_GROWTH_SPREAD_08E
            ):

                continue

            terminal_revenue = (

                final_year["REVENUE"]

                * (1 + growth)
            )

            terminal_ebit = (

                final_year["EBIT"]

                * (1 + growth)
            )

            terminal_da = (

                final_year["DA"]

                * (1 + growth)
            )

            terminal_capex = (

                final_year["CAPEX"]

                * (1 + growth)
            )

            terminal_delta_nwc = (

                final_year["OPERATING_NWC"]

                * growth
            )

            terminal_nopat = (

                terminal_ebit

                - max(terminal_ebit, 0)

                * TAX_RATE_08E
            )

            terminal_fcff = (

                terminal_nopat

                + terminal_da

                - terminal_capex

                - terminal_delta_nwc
            )

            if (

                not np.isfinite(terminal_fcff)

                or terminal_fcff <= 0
            ):

                continue

            explicit_pv = np.sum(

                company_forecast[
                    "FCFF"
                ].to_numpy(dtype=float)

                / (

                    1 + wacc

                ) ** company_forecast[
                    "DISCOUNT_PERIOD"
                ].to_numpy(dtype=float)
            )

            terminal_pv = (

                terminal_fcff

                / (wacc - growth)

                / (1 + wacc) ** 5
            )

            enterprise_value = (

                explicit_pv + terminal_pv
            )

            sensitivity_records_08e.append({

                "CNPJ_NORMALIZED":
                    valuation["CNPJ_NORMALIZED"],

                "CVM_CODE":
                    valuation["CVM_CODE"],

                "COMPANY_NAME":
                    valuation["COMPANY_NAME"],

                "WACC_PCT":
                    wacc * 100,

                "TERMINAL_GROWTH_PCT":
                    growth * 100,

                "WACC_SHIFT_PP":
                    wacc_shift * 100,

                "GROWTH_SHIFT_PP":
                    growth_shift * 100,

                "TERMINAL_REVENUE":
                    terminal_revenue,

                "TERMINAL_FCFF":
                    terminal_fcff,

                "PV_EXPLICIT_FCFF":
                    explicit_pv,

                "PV_TERMINAL_VALUE":
                    terminal_pv,

                "ENTERPRISE_VALUE":
                    enterprise_value
            })

df_08e_sensitivity = pd.DataFrame(

    sensitivity_records_08e,

    columns=COMPANY_KEYS_08E + [

        "COMPANY_NAME",

        "WACC_PCT",

        "TERMINAL_GROWTH_PCT",

        "WACC_SHIFT_PP",

        "GROWTH_SHIFT_PP",

        "TERMINAL_REVENUE",

        "TERMINAL_FCFF",

        "PV_EXPLICIT_FCFF",

        "PV_TERMINAL_VALUE",

        "ENTERPRISE_VALUE"
    ]
)


# =============================================================================
# 15. COVERAGE AND SECTOR SUMMARY
# =============================================================================

original_eligibility_count_08e = np.nan

if "DCF_ELIGIBLE_ORIGINAL" in df_08e_eligibility:

    original_eligibility_count_08e = int(

        df_08e_eligibility[
            "DCF_ELIGIBLE_ORIGINAL"
        ].eq(True).sum()
    )

elif "DCF_ELIGIBLE" in df_08e_financial:

    original_eligibility_count_08e = int(

        df_08e_financial[
            "DCF_ELIGIBLE"
        ].eq(True).sum()
    )

df_08e_coverage = pd.DataFrame({

    "STAGE": [

        "Corporate population",

        "Original DCF eligibility",

        "Expanded DCF eligibility",

        "Original Base Case valuation",

        "Recalculated Base Case valuation",

        "Complete scenario sets"
    ],

    "COMPANIES": [

        len(df_08e_financial),

        original_eligibility_count_08e,

        len(df_08e_eligible),

        len(original_base_08e),

        len(df_08e_base),

        int(

            df_08e_scenario_comparison[
                "COMPLETE_SCENARIO_SET"
            ].sum()
        )
    ]
})

df_08e_coverage["COVERAGE_PCT"] = (

    df_08e_coverage["COMPANIES"]

    / len(df_08e_financial)

    * 100
)

df_08e_sector_summary = (

    df_08e_base.groupby(

        "CVM_SECTOR",

        dropna=False

    ).agg(

        COMPANIES=(
            "CVM_CODE",
            "count"
        ),

        MEDIAN_ENTERPRISE_VALUE=(
            "ENTERPRISE_VALUE",
            "median"
        ),

        MEDIAN_EQUITY_VALUE=(
            "EQUITY_VALUE_PROXY",
            "median"
        ),

        MEDIAN_WACC_PCT=(
            "WACC_PCT",
            "median"
        ),

        MEDIAN_TERMINAL_SHARE_PCT=(
            "TERMINAL_VALUE_SHARE_PCT",
            "median"
        )

    ).reset_index()
)

section_08e("VALUATION COVERAGE")

print(
    df_08e_coverage.to_string(
        index=False
    )
)


# =============================================================================
# 16. BASIC ENGINE VALIDATION
# =============================================================================

validation_records_08e = []


def add_validation_08e(name, condition):

    condition = pd.Series(

        condition,

        dtype="boolean"

    ).fillna(False)

    tested = len(condition)

    passed = int(condition.sum())

    failed = tested - passed

    validation_records_08e.append({

        "VALIDATION": name,

        "TESTED": tested,

        "PASSED": passed,

        "FAILED": failed,

        "STATUS":

            "NOT_TESTED"

            if tested == 0

            else "PASSED"

            if failed == 0

            else "FAILED"
    })


add_validation_08e(

    "Corporate population preserved",

    [

        len(df_08e_financial)

        == len(
            SOURCE_OBJECTS_08E[
                "df_08c_enriched"
            ]
        )
    ]
)

add_validation_08e(

    "Unique valuation scenario identifiers",

    [

        not df_08e_valuation.duplicated(

            SCENARIO_KEYS_08E

        ).any()
    ]
)

add_validation_08e(

    "Unique forecast identifiers",

    [

        not df_08e_forecast.duplicated(

            SCENARIO_KEYS_08E + ["YEAR"]

        ).any()
    ]
)

forecast_year_checks_08e = (

    df_08e_forecast.groupby(

        SCENARIO_KEYS_08E

    )["YEAR"].apply(

        lambda years:

        sorted(years.tolist())

        == [2026, 2027, 2028, 2029, 2030, 2031]
    )
)

add_validation_08e(

    "Complete forecast years",

    forecast_year_checks_08e
)

add_validation_08e(

    "WACC greater than terminal growth",

    df_08e_valuation["WACC_PCT"]

    > df_08e_valuation["TERMINAL_GROWTH_PCT"]
)

add_validation_08e(

    "Minimum WACC growth spread",

    df_08e_valuation[
        "WACC_GROWTH_SPREAD_PP"
    ].ge(

        MINIMUM_WACC_GROWTH_SPREAD_08E * 100

        - 1e-10
    )
)

add_validation_08e(

    "Positive enterprise value",

    df_08e_valuation[
        "ENTERPRISE_VALUE"
    ].gt(0)
)

add_validation_08e(

    "Positive terminal FCFF",

    df_08e_valuation[
        "TERMINAL_FCFF"
    ].gt(0)
)

add_validation_08e(

    "FCFF accounting identity",

    np.isclose(

        df_08e_forecast["FCFF"],

        df_08e_forecast["NOPAT"]

        + df_08e_forecast["DA"]

        - df_08e_forecast["CAPEX"]

        - df_08e_forecast["DELTA_NWC"],

        rtol=1e-9,

        atol=0.01
    )
)

add_validation_08e(

    "NOPAT identity",

    np.isclose(

        df_08e_forecast["NOPAT"],

        df_08e_forecast["EBIT"]

        - df_08e_forecast["OPERATING_TAX"],

        rtol=1e-9,

        atol=0.01
    )
)

add_validation_08e(

    "Enterprise value identity",

    np.isclose(

        df_08e_valuation["ENTERPRISE_VALUE"],

        df_08e_valuation["PV_EXPLICIT_FCFF"]

        + df_08e_valuation["PV_TERMINAL_VALUE"],

        rtol=1e-9,

        atol=0.01
    )
)

add_validation_08e(

    "Equity value identity",

    np.isclose(

        df_08e_valuation["EQUITY_VALUE_PROXY"],

        df_08e_valuation["ENTERPRISE_VALUE"]

        - df_08e_valuation["HISTORICAL_NET_DEBT"],

        rtol=1e-9,

        atol=0.01
    )
)

add_validation_08e(

    "Capital structure weights",

    np.isclose(

        df_08e_valuation["DEBT_WEIGHT_PCT"]

        + df_08e_valuation["EQUITY_WEIGHT_PCT"],

        100
    )
)

add_validation_08e(

    "Fair value blocked",

    df_08e_valuation[
        "FAIR_VALUE_PER_SHARE"
    ].isna()
)

add_validation_08e(

    "Production readiness blocked",

    df_08e_valuation[
        "PRODUCTION_READY"
    ].eq(False)
)

add_validation_08e(

    "Original source dimensions preserved",

    [

        source.shape == SOURCE_SHAPES_08E[name]

        for name, source
        in SOURCE_OBJECTS_08E.items()
    ]
)

add_validation_08e(

    "No infinite valuation values",

    [

        not np.isinf(

            df_08e_valuation.select_dtypes(

                include=np.number

            ).to_numpy(dtype=float)

        ).any()
    ]
)

sensitivity_center_08e = df_08e_sensitivity.loc[

    df_08e_sensitivity[
        "WACC_SHIFT_PP"
    ].eq(0)

    & df_08e_sensitivity[
        "GROWTH_SHIFT_PP"
    ].eq(0),

    COMPANY_KEYS_08E + [

        "ENTERPRISE_VALUE"
    ]

].rename(columns={

    "ENTERPRISE_VALUE":
        "SENSITIVITY_CENTER_EV"
})

df_08e_sensitivity_validation = (

    df_08e_base[

        COMPANY_KEYS_08E + [

            "ENTERPRISE_VALUE"
        ]

    ].merge(

        sensitivity_center_08e,

        on=COMPANY_KEYS_08E,

        how="left",

        validate="one_to_one"
    )
)

add_validation_08e(

    "Sensitivity center matches Base Case",

    np.isclose(

        df_08e_sensitivity_validation[
            "ENTERPRISE_VALUE"
        ],

        df_08e_sensitivity_validation[
            "SENSITIVITY_CENTER_EV"
        ],

        rtol=1e-9,

        atol=0.01
    )
)

df_08e_validation = pd.DataFrame(
    validation_records_08e
)

section_08e(
    "BASIC ENGINE VALIDATION"
)

print(
    df_08e_validation.to_string(
        index=False
    )
)


# =============================================================================
# 17. VISUALIZATION INPUTS
# =============================================================================

top_08e = df_08e_base.nlargest(

    TOP_COMPANIES_08E,

    "ENTERPRISE_VALUE"

).copy()

top_08e["PLOT_LABEL"] = (

    top_08e["COMPANY_NAME"].astype(str)

    + " ["

    + top_08e["CVM_CODE"].astype(str)

    + "]"
)

top_indexed_08e = top_08e.set_index(
    "PLOT_LABEL"
)

base_forecast_08e = df_08e_forecast.loc[

    df_08e_forecast["SCENARIO"].eq("BASE")

].copy()


# =============================================================================
# 18. PLOTS 211-230
# =============================================================================

# 211 - Corporate coverage

bar_plot_08e(

    df_08e_coverage.set_index(
        "STAGE"
    )["COMPANIES"],

    211,

    "integrated_dcf_coverage",

    "Integrated DCF - Corporate Coverage",

    "Companies",

    horizontal=True
)


# 212 - Completed scenarios

bar_plot_08e(

    df_08e_valuation[
        "SCENARIO"
    ].value_counts().reindex(

        ["BEAR", "BASE", "BULL"],

        fill_value=0
    ),

    212,

    "completed_dcf_scenarios",

    "Completed DCF Scenarios",

    "Companies"
)


# 213 - Enterprise value

bar_plot_08e(

    top_indexed_08e[
        "ENTERPRISE_VALUE"
    ] / 1e9,

    213,

    "top_enterprise_value",

    "Top Companies - Enterprise Value",

    "BRL Billion",

    horizontal=True
)


# 214 - Equity value

bar_plot_08e(

    top_indexed_08e[
        "EQUITY_VALUE_PROXY"
    ] / 1e9,

    214,

    "top_equity_value",

    "Top Companies by EV - Equity Value Proxy",

    "BRL Billion",

    horizontal=True
)


# 215 - WACC distribution

histogram_08e(

    df_08e_base["WACC_PCT"],

    215,

    "wacc_distribution",

    "Base Case - Scenario WACC Distribution",

    "WACC (%)"
)


# 216 - Terminal dependence

histogram_08e(

    df_08e_base[
        "TERMINAL_VALUE_SHARE_PCT"
    ],

    216,

    "terminal_value_dependency",

    "Terminal Value Dependency",

    "Terminal Value / Enterprise Value (%)"
)


# 217 - Sector coverage

bar_plot_08e(

    df_08e_sector_summary.set_index(
        "CVM_SECTOR"
    )["COMPANIES"].sort_values().tail(15),

    217,

    "sector_valuation_coverage",

    "Completed Valuations by Sector",

    "Companies",

    horizontal=True
)


# 218 - Sector median enterprise value

bar_plot_08e(

    df_08e_sector_summary.set_index(
        "CVM_SECTOR"
    )["MEDIAN_ENTERPRISE_VALUE"].nlargest(15)
    / 1e9,

    218,

    "sector_median_enterprise_value",

    "Median Enterprise Value by Sector",

    "BRL Billion",

    horizontal=True
)


# 219 - Sector median WACC

bar_plot_08e(

    df_08e_sector_summary.set_index(
        "CVM_SECTOR"
    )["MEDIAN_WACC_PCT"].nlargest(15),

    219,

    "sector_median_wacc",

    "Median Scenario WACC by Sector",

    "WACC (%)",

    horizontal=True
)


# 220 - Original versus recalculated EV

comparison_plot_08e = df_08e_comparison.dropna(

    subset=[

        "ORIGINAL_ENTERPRISE_VALUE",

        "ENTERPRISE_VALUE"
    ]

).copy()

if not comparison_plot_08e.empty:

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(

        comparison_plot_08e[
            "ORIGINAL_ENTERPRISE_VALUE"
        ] / 1e9,

        comparison_plot_08e[
            "ENTERPRISE_VALUE"
        ] / 1e9,

        alpha=0.70
    )

    maximum = max(

        comparison_plot_08e[
            "ORIGINAL_ENTERPRISE_VALUE"
        ].max(),

        comparison_plot_08e[
            "ENTERPRISE_VALUE"
        ].max()

    ) / 1e9

    ax.plot(

        [0, maximum],

        [0, maximum],

        linestyle="--",

        label="Equal valuation"
    )

    ax.set_title(
        "Original vs Recalculated Enterprise Value"
    )

    ax.set_xlabel(
        "Original EV - BRL Billion"
    )

    ax.set_ylabel(
        "Recalculated EV - BRL Billion"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    finish_plot_08e(

        fig,

        220,

        "original_vs_recalculated_ev"
    )

else:

    skip_plot_08e(

        220,

        "No matched original valuations"
    )


# 221 - Valuation change distribution

histogram_08e(

    df_08e_comparison["EV_CHANGE_PCT"],

    221,

    "enterprise_value_change",

    "Enterprise Value Change Distribution",

    "Change (%)"
)


# 222 - New versus existing valuations

bar_plot_08e(

    df_08e_comparison[
        "VALUATION_TRANSITION"
    ].value_counts(),

    222,

    "valuation_transition",

    "New vs Existing Recalculated Valuations",

    "Companies",

    horizontal=True
)


# 223 - Exclusion reasons

bar_plot_08e(

    df_08e_exclusions[
        "EXCLUSION_REASON"
    ].value_counts().head(15),

    223,

    "valuation_exclusions",

    "DCF Exclusion Diagnostics",

    "Excluded Records",

    horizontal=True
)


# 224 - Scenario comparison

complete_scenarios_08e = (

    df_08e_scenario_comparison.loc[

        df_08e_scenario_comparison[
            "COMPLETE_SCENARIO_SET"
        ]

    ].nlargest(10, "BASE")
)

if not complete_scenarios_08e.empty:

    fig, ax = plt.subplots(figsize=(15, 8))

    (

        complete_scenarios_08e.set_index(

            "COMPANY_NAME"

        )[["BEAR", "BASE", "BULL"]] / 1e9

    ).plot(

        kind="barh",

        ax=ax
    )

    ax.set_title(
        "Enterprise Value - Bear, Base and Bull"
    )

    ax.set_xlabel("BRL Billion")

    ax.grid(alpha=0.25)

    finish_plot_08e(

        fig,

        224,

        "enterprise_value_scenarios"
    )

else:

    skip_plot_08e(

        224,

        "No complete scenario sets"
    )


# 225 - Revenue forecasts

forecast_top_08e = base_forecast_08e.merge(

    top_08e[
        COMPANY_KEYS_08E
    ].head(5),

    on=COMPANY_KEYS_08E,

    how="inner"
)

if not forecast_top_08e.empty:

    fig, ax = plt.subplots(figsize=(13, 7))

    for name, group in forecast_top_08e.groupby(
        "COMPANY_NAME"
    ):

        group = group.sort_values("YEAR")

        ax.plot(

            group["YEAR"],

            group["REVENUE"] / 1e9,

            marker="o",

            label=name
        )

    ax.set_title(
        "Base Case - Individual Revenue Forecasts"
    )

    ax.set_ylabel("BRL Billion")

    ax.set_xticks(
        range(2026, 2032)
    )

    ax.legend()
    ax.grid(alpha=0.25)

    finish_plot_08e(

        fig,

        225,

        "individual_revenue_forecasts"
    )

else:

    skip_plot_08e(

        225,

        "No eligible forecasts"
    )


# 226 - FCFF forecasts

if not forecast_top_08e.empty:

    fig, ax = plt.subplots(figsize=(13, 7))

    for name, group in forecast_top_08e.groupby(
        "COMPANY_NAME"
    ):

        group = group.sort_values("YEAR")

        ax.plot(

            group["YEAR"],

            group["FCFF"] / 1e9,

            marker="o",

            label=name
        )

    ax.set_title(
        "Base Case - Individual FCFF Forecasts"
    )

    ax.set_ylabel("BRL Billion")

    ax.set_xticks(
        range(2026, 2032)
    )

    ax.axhline(0, linewidth=1)

    ax.legend()
    ax.grid(alpha=0.25)

    finish_plot_08e(

        fig,

        226,

        "individual_fcff_forecasts"
    )

else:

    skip_plot_08e(

        226,

        "No eligible forecasts"
    )


# 227 - Enterprise value composition

if not top_indexed_08e.empty:

    fig, ax = plt.subplots(figsize=(14, 8))

    (

        top_indexed_08e[[

            "PV_EXPLICIT_FCFF",

            "PV_TERMINAL_VALUE"

        ]] / 1e9

    ).plot(

        kind="barh",

        stacked=True,

        ax=ax
    )

    ax.set_title(
        "Enterprise Value Composition"
    )

    ax.set_xlabel("BRL Billion")

    ax.grid(alpha=0.25)

    finish_plot_08e(

        fig,

        227,

        "enterprise_value_composition"
    )

else:

    skip_plot_08e(

        227,

        "No eligible valuation"
    )


# 228 - Sensitivity heatmap

if (

    not df_08e_sensitivity.empty

    and not df_08e_base.empty
):

    selected_08e = df_08e_base.nlargest(

        1,

        "ENTERPRISE_VALUE"

    ).iloc[0]

    sensitivity_company_08e = (

        df_08e_sensitivity.loc[

            df_08e_sensitivity[
                "CVM_CODE"
            ].eq(
                selected_08e["CVM_CODE"]
            )

            & df_08e_sensitivity[
                "CNPJ_NORMALIZED"
            ].eq(
                selected_08e["CNPJ_NORMALIZED"]
            )
        ]
    )

    matrix_08e = (

        sensitivity_company_08e.pivot(

            index="WACC_SHIFT_PP",

            columns="GROWTH_SHIFT_PP",

            values="ENTERPRISE_VALUE"

        ) / 1e9
    )

    if not matrix_08e.empty:

        fig, ax = plt.subplots(figsize=(10, 7))

        image = ax.imshow(

            matrix_08e.to_numpy(),

            aspect="auto",

            cmap="viridis"
        )

        ax.set_xticks(

            range(len(matrix_08e.columns))
        )

        ax.set_xticklabels([

            f"{value:+.1f}"

            for value in matrix_08e.columns
        ])

        ax.set_yticks(

            range(len(matrix_08e.index))
        )

        ax.set_yticklabels([

            f"{value:+.1f}"

            for value in matrix_08e.index
        ])

        for row in range(len(matrix_08e.index)):

            for column in range(
                len(matrix_08e.columns)
            ):

                value = matrix_08e.iloc[
                    row,
                    column
                ]

                if np.isfinite(value):

                    ax.text(

                        column,

                        row,

                        f"{value:.2f}",

                        ha="center",

                        va="center"
                    )

        ax.set_title(

            "DCF Sensitivity - "

            + str(
                selected_08e["COMPANY_NAME"]
            )
        )

        ax.set_xlabel(
            "Terminal Growth Shift (pp)"
        )

        ax.set_ylabel(
            "WACC Shift (pp)"
        )

        fig.colorbar(

            image,

            ax=ax,

            label="Enterprise Value - BRL Billion"
        )

        finish_plot_08e(

            fig,

            228,

            "dcf_sensitivity_heatmap"
        )

    else:

        skip_plot_08e(

            228,

            "Empty sensitivity matrix"
        )

else:

    skip_plot_08e(

        228,

        "No sensitivity observations"
    )


# 229 - Economic review flags

bar_plot_08e(

    pd.Series({

        "High terminal dependence":

            int(

                df_08e_base[
                    "TERMINAL_DEPENDENCE_FLAG"
                ].sum()
            ),

        "Negative equity value":

            int(

                df_08e_base[
                    "NEGATIVE_EQUITY_FLAG"
                ].sum()
            ),

        "Scenario ordering review":

            int(

                df_08e_scenario_comparison[
                    "SCENARIO_ORDER_REVIEW"
                ].sum()
            )
    }),

    229,

    "dcf_economic_review_flags",

    "DCF Economic Review Flags",

    "Companies",

    horizontal=True
)


# 230 - Engine validation

bar_plot_08e(

    df_08e_validation[
        "STATUS"
    ].value_counts(),

    230,

    "dcf_engine_validation",

    "DCF Engine Validation Summary",

    "Validation Checks"
)


# =============================================================================
# 19. EXPORT REPORTS
# =============================================================================

REPORTS_08E = {

    "08E_historical_inputs.csv":
        df_08e_historical,

    "08E_integrated_forecast.csv":
        df_08e_forecast,

    "08E_integrated_valuation.csv":
        df_08e_valuation,

    "08E_base_case_valuation.csv":
        df_08e_base,

    "08E_valuation_exclusions.csv":
        df_08e_exclusions,

    "08E_original_vs_recalculated.csv":
        df_08e_comparison,

    "08E_scenario_comparison.csv":
        df_08e_scenario_comparison,

    "08E_wacc_growth_sensitivity.csv":
        df_08e_sensitivity,

    "08E_valuation_coverage.csv":
        df_08e_coverage,

    "08E_sector_summary.csv":
        df_08e_sector_summary,

    "08E_engine_validation.csv":
        df_08e_validation,

    "08E_scenario_parameters.csv":
        df_08e_scenario_parameters,

    "08E_market_governance.csv":
        df_08e_market_governance,

    "08E_sensitivity_validation.csv":
        df_08e_sensitivity_validation
}

for filename, dataframe in REPORTS_08E.items():

    save_report_08e(

        dataframe,

        filename
    )


# =============================================================================
# 20. EXPORT OBJECTS TO SPYDER NAMESPACE
# =============================================================================

ipython_08e = get_ipython()

if ipython_08e is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_08e_")

            and isinstance(value, pd.DataFrame)
        ):

            ipython_08e.user_ns[name] = value


# =============================================================================
# 21. FINAL EXECUTION STATUS
# =============================================================================

elapsed_08e = (

    time.perf_counter()

    - START_TIME_08E
)

section_08e(
    "FINAL EXECUTION STATUS - SCRIPT 08E"
)

print(

    "Corporate financial population:",

    len(df_08e_financial)
)

print(

    "Expanded DCF eligible companies:",

    len(df_08e_eligible)
)

print(

    "Completed Base Case valuations:",

    len(df_08e_base)
)

print(

    "Total completed scenario valuations:",

    len(df_08e_valuation)
)

print(

    "Complete Bear Base Bull sets:",

    int(

        df_08e_scenario_comparison[
            "COMPLETE_SCENARIO_SET"
        ].sum()
    )
)

print(

    "New completed Base Case valuations:",

    int(

        df_08e_comparison[
            "VALUATION_TRANSITION"
        ].eq(

            "NEW_COMPLETED_VALUATION"

        ).sum()
    )
)

print(

    "Excluded scenario records:",

    len(df_08e_exclusions)
)

print(

    "Sensitivity observations:",

    len(df_08e_sensitivity)
)

print(

    "Scenario ordering reviews:",

    int(

        df_08e_scenario_comparison[
            "SCENARIO_ORDER_REVIEW"
        ].sum()
    )
)

print(

    "Incomplete scenario sets:",

    int(

        (~df_08e_scenario_comparison[
            "COMPLETE_SCENARIO_SET"
        ]).sum()
    )
)

print(

    "High terminal dependence flags:",

    int(

        df_08e_base[
            "TERMINAL_DEPENDENCE_FLAG"
        ].sum()
    )
)

print(

    "Negative equity value flags:",

    int(

        df_08e_base[
            "NEGATIVE_EQUITY_FLAG"
        ].sum()
    )
)

print(

    "Validation failures:",

    int(
        df_08e_validation["FAILED"].sum()
    )
)

print(

    "Validation checks not tested:",

    int(

        df_08e_validation[
            "STATUS"
        ].eq("NOT_TESTED").sum()
    )
)

print(

    "Generated plots:",

    len(GENERATED_PLOTS_08E)
)

print(

    "Skipped plots:",

    len(SKIPPED_PLOTS_08E)
)

print(

    "Reports saved:",

    len(SAVED_REPORTS_08E)
)

print(

    "Output files saved:",

    SAVE_OUTPUTS_08E
)

print(

    "Execution time:",

    f"{elapsed_08e:.2f}s"
)

print("Additional API requests: NO")

print("Original source modified: NO")

print("Individual corporate market WACC: NO")

print("Fair value per share available: NO")

print("Market upside downside available: NO")

print("Independent DCF validation completed: NO")

print("Production valuation ready: NO")

print("Point-in-time ready: NO")

print("Machine learning ready: NO")

print("Investment recommendation ready: NO")

print("=" * 90)

if df_08e_validation["FAILED"].sum() == 0:

    print(

        "STATUS: PRELIMINARY INTEGRATED DCF COMPLETED"
    )

else:

    print(

        "STATUS: INTEGRATED DCF REQUIRES REVIEW"
    )

print("=" * 90)