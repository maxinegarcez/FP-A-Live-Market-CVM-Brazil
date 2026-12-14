# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 16:33:32 2026

@author: maxin
"""

"""
===============================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 15C - INTEGRATED FUNDAMENTAL VALUATION 2031
===============================================================================

Corporate Valuation:
    Discounted Cash Flow - FCFF

Bank Valuation:
    Residual Income Model

Investment Outlook:
    2026 Intrinsic Value
    2027-2031 Annual Price Targets
    Bear / Base / Bull Scenarios
    Expected Price CAGR
    Margin of Safety
    Risk-Return Analysis
    Sector Investment Opportunities

Data Sources:
    Reconciled CVM fundamentals from Script 15B1
    Market data and individual risk from Script 15
    Historical financial information from previous scripts

No external downloads.
No dependency installation.
No synthetic historical accounting data.
===============================================================================
"""

import time
import warnings

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython import get_ipython
from matplotlib.ticker import PercentFormatter


# =============================================================================
# 01. CONFIGURATION
# =============================================================================

START_TIME_15C = time.time()

SAVE_OUTPUTS_15C = True
SHOW_PLOTS_15C = True

ALLOW_EXTERNAL_DOWNLOADS_15C = False
ALLOW_DEPENDENCY_INSTALLATION_15C = False
ALLOW_ML_FORECAST_15C = False

BASE_YEAR_15C = 2026
TARGET_YEAR_15C = 2031
TERMINAL_YEAR_15C = 2032

FORECAST_YEARS_15C = list(
    range(BASE_YEAR_15C + 1, TERMINAL_YEAR_15C + 1)
)

VALUATION_YEARS_15C = list(
    range(BASE_YEAR_15C, TARGET_YEAR_15C + 1)
)

TAX_RATE_15C = 0.34

# Long-run nominal BRL scenario assumption.
# This is not a verified government bond yield or market forward curve.

LONG_RUN_RISK_FREE_RATE_15C = 0.10

MINIMUM_DISCOUNT_SPREAD_15C = 0.01

DEFAULT_DEBT_WEIGHT_15C = 0.30

ALLOW_HYPOTHETICAL_CAPITAL_STRUCTURE_15C = True

ALLOW_EQUAL_ECONOMIC_RIGHTS_SCENARIO_15C = True

MINIMUM_GROWTH_15C = -0.15
MAXIMUM_GROWTH_15C = 0.25

PROJECT_ROOT_15C = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_15C = PROJECT_ROOT_15C / "OUTPUT" / "REPORTS"
PLOTS_DIR_15C = PROJECT_ROOT_15C / "OUTPUT" / "PLOTS"

REPORTS_DIR_15C.mkdir(parents=True, exist_ok=True)
PLOTS_DIR_15C.mkdir(parents=True, exist_ok=True)

BANKS_15C = {
    "ITUB3.SA",
    "BBAS3.SA",
    "BBDC3.SA"
}

SCENARIOS_15C = ["BEAR", "BASE", "BULL"]

SCENARIO_PARAMETERS_15C = {

    "BEAR": {

        "ERP": 0.08,
        "CREDIT_SPREAD": 0.06,
        "GROWTH_ADJUSTMENT": -0.03,
        "MARGIN_ADJUSTMENT": -0.02,
        "TERMINAL_GROWTH": 0.025,
        "BANK_ROE_ADJUSTMENT": -0.03

    },

    "BASE": {

        "ERP": 0.06,
        "CREDIT_SPREAD": 0.04,
        "GROWTH_ADJUSTMENT": 0.00,
        "MARGIN_ADJUSTMENT": 0.00,
        "TERMINAL_GROWTH": 0.04,
        "BANK_ROE_ADJUSTMENT": 0.00

    },

    "BULL": {

        "ERP": 0.04,
        "CREDIT_SPREAD": 0.02,
        "GROWTH_ADJUSTMENT": 0.03,
        "MARGIN_ADJUSTMENT": 0.02,
        "TERMINAL_GROWTH": 0.05,
        "BANK_ROE_ADJUSTMENT": 0.03

    }

}

SCENARIO_COLORS_15C = {

    "BEAR": "#B83D46",
    "BASE": "#3268A8",
    "BULL": "#16876B"

}

forecast_records_15C = []
valuation_records_15C = []
wacc_records_15C = []
exclusion_records_15C = []
eligibility_records_15C = []
sensitivity_records_15C = []
audit_records_15C = []
validation_records_15C = []
warning_records_15C = []

saved_reports_15C = []
generated_plots_15C = []

print("=" * 100)
print("SCRIPT 15C - INTEGRATED FUNDAMENTAL VALUATION 2031")
print("=" * 100)

print("Execution timestamp:", datetime.now())
print("Base year:", BASE_YEAR_15C)
print("Target year:", TARGET_YEAR_15C)
print("Terminal year:", TERMINAL_YEAR_15C)
print("Save outputs:", SAVE_OUTPUTS_15C)
print("External downloads: NO")
print("Dependency installation: NO")


# =============================================================================
# 02. MEMORY VALIDATION
# =============================================================================

shell_15C = get_ipython()

namespace_15C = dict(globals())

if shell_15C is not None:

    namespace_15C.update(
        getattr(shell_15C, "user_global_ns", {})
    )

    namespace_15C.update(
        getattr(shell_15C, "user_ns", {})
    )

# Prefer the explicit Script 15B1 output.

if "df_15b1_fundamentals" in namespace_15C:

    df_15c_fundamentals = namespace_15C[
        "df_15b1_fundamentals"
    ].copy(deep=True)

    FUNDAMENTAL_SOURCE_15C = "SCRIPT_15B1"

elif "df_15b_fundamentals" in namespace_15C:

    df_15c_fundamentals = namespace_15C[
        "df_15b_fundamentals"
    ].copy(deep=True)

    FUNDAMENTAL_SOURCE_15C = "SCRIPT_15B_INTERFACE"

else:

    raise RuntimeError(
        "Reconciled fundamental panel not found in memory."
    )

if "df_15b1_validation" in namespace_15C:

    source_validation_15C = namespace_15C[
        "df_15b1_validation"
    ].copy()

elif "df_15b_validation" in namespace_15C:

    source_validation_15C = namespace_15C[
        "df_15b_validation"
    ].copy()

else:

    raise RuntimeError(
        "Fundamental validation results not found."
    )

if "STATUS" not in source_validation_15C.columns:

    raise RuntimeError(
        "Validation status column not found."
    )

if source_validation_15C["STATUS"].astype(str).str.upper().eq(
    "FAILED"
).any():

    raise RuntimeError(
        "Previous fundamental validation contains failures."
    )

required_columns_15C = [

    "TICKER",
    "COMPANY",
    "SECTOR",
    "FUNDAMENTAL_COMPLETE",
    "FUNDAMENTAL_BASIS",
    "CURRENT_PRICE",
    "BETA",
    "REVENUE",
    "EBIT",
    "DA",
    "CAPEX",
    "GROSS_DEBT",
    "NET_DEBT",
    "OPERATING_NWC",
    "TOTAL_EQUITY",
    "NET_INCOME",
    "REVENUE_GROWTH_PCT",
    "OUTSTANDING_TOTAL_NORMALIZED"

]

missing_columns_15C = [

    column

    for column in required_columns_15C

    if column not in df_15c_fundamentals.columns

]

if missing_columns_15C:

    raise RuntimeError(

        "Missing fundamental columns: "

        + ", ".join(missing_columns_15C)

    )

if not df_15c_fundamentals["TICKER"].is_unique:

    raise RuntimeError(
        "Duplicated tickers in fundamental panel."
    )

print("\nFundamental source:", FUNDAMENTAL_SOURCE_15C)

print(
    "Investment companies:",
    len(df_15c_fundamentals)
)

print(
    "Complete fundamental companies:",
    df_15c_fundamentals["FUNDAMENTAL_COMPLETE"].sum()
)


# =============================================================================
# 03. AUXILIARY FUNCTIONS
# =============================================================================

def number_15C(value):

    try:

        result = float(value)

        return result if np.isfinite(result) else np.nan

    except Exception:

        return np.nan


def finite_15C(value):

    return np.isfinite(number_15C(value))


def positive_15C(value):

    return finite_15C(value) and number_15C(value) > 0


def boolean_15C(value):

    if pd.isna(value):

        return False

    if isinstance(value, str):

        return value.strip().upper() in {

            "TRUE", "YES", "1"

        }

    return bool(value)


def divide_15C(numerator, denominator):

    if not finite_15C(numerator):

        return np.nan

    if not finite_15C(denominator):

        return np.nan

    if denominator == 0:

        return np.nan

    return numerator / denominator


def validate_15C(name, condition):

    validation_records_15C.append({

        "VALIDATION": name,

        "STATUS": "PASSED" if bool(condition) else "FAILED"

    })


def save_report_15C(frame, filename):

    if SAVE_OUTPUTS_15C:

        path = REPORTS_DIR_15C / filename

        frame.to_csv(

            path,
            index=False,
            encoding="utf-8-sig"

        )

        saved_reports_15C.append(str(path))


def finish_plot_15C(fig, filename):

    fig.tight_layout()

    if SAVE_OUTPUTS_15C:

        path = PLOTS_DIR_15C / filename

        fig.savefig(

            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"

        )

        generated_plots_15C.append(str(path))

    if SHOW_PLOTS_15C:

        plt.show()

    plt.close(fig)


def short_ticker_15C(value):

    return str(value).replace(".SA", "")


def add_exclusion_15C(ticker, scenario, reason):

    exclusion_records_15C.append({

        "TICKER": ticker,

        "SCENARIO": scenario,

        "REASON": reason

    })


def add_warning_15C(ticker, scenario, warning):

    warning_records_15C.append({

        "TICKER": ticker,

        "SCENARIO": scenario,

        "WARNING": warning

    })


# =============================================================================
# 04. SCENARIO PARAMETERS
# =============================================================================

scenario_parameter_records_15C = []

for scenario_15C, params_15C in SCENARIO_PARAMETERS_15C.items():

    scenario_parameter_records_15C.append({

        "SCENARIO": scenario_15C,

        "RISK_FREE_RATE_PCT":
            LONG_RUN_RISK_FREE_RATE_15C * 100,

        "ERP_PCT":
            params_15C["ERP"] * 100,

        "CREDIT_SPREAD_PCT":
            params_15C["CREDIT_SPREAD"] * 100,

        "GROWTH_ADJUSTMENT_PP":
            params_15C["GROWTH_ADJUSTMENT"] * 100,

        "MARGIN_ADJUSTMENT_PP":
            params_15C["MARGIN_ADJUSTMENT"] * 100,

        "TERMINAL_GROWTH_PCT":
            params_15C["TERMINAL_GROWTH"] * 100,

        "BANK_ROE_ADJUSTMENT_PP":
            params_15C["BANK_ROE_ADJUSTMENT"] * 100,

        "PARAMETER_STATUS":
            "HYPOTHETICAL_LONG_RUN_SCENARIO"

    })

df_15c_scenario_parameters = pd.DataFrame(
    scenario_parameter_records_15C
)


# =============================================================================
# 05. INDIVIDUAL COST OF CAPITAL
# =============================================================================

def calculate_cost_of_capital_15C(row, scenario):

    ticker = row["TICKER"]

    params = SCENARIO_PARAMETERS_15C[scenario]

    beta = number_15C(row.get("BETA"))

    result = {

        "TICKER": ticker,

        "SCENARIO": scenario,

        "BETA": beta,

        "RISK_FREE_RATE_PCT":
            LONG_RUN_RISK_FREE_RATE_15C * 100,

        "ERP_PCT":
            params["ERP"] * 100,

        "COST_OF_EQUITY_PCT": np.nan,

        "COST_OF_DEBT_PROXY_PCT": np.nan,

        "AFTER_TAX_COST_OF_DEBT_PCT": np.nan,

        "DEBT_WEIGHT_PCT": np.nan,

        "EQUITY_WEIGHT_PCT": np.nan,

        "WACC_PCT": np.nan,

        "DISCOUNT_RATE_PCT": np.nan,

        "CAPITAL_STRUCTURE_SOURCE": "UNAVAILABLE",

        "COST_OF_CAPITAL_STATUS": "UNAVAILABLE",

        "PRODUCTION_READY": False

    }

    if not finite_15C(beta):

        return result

    cost_of_equity = (

        LONG_RUN_RISK_FREE_RATE_15C

        + beta * params["ERP"]

    )

    if cost_of_equity <= 0:

        return result

    result["COST_OF_EQUITY_PCT"] = (

        cost_of_equity * 100

    )

    if ticker in BANKS_15C:

        result["DISCOUNT_RATE_PCT"] = (

            cost_of_equity * 100

        )

        result["CAPITAL_STRUCTURE_SOURCE"] = (

            "BANK_COST_OF_EQUITY_ONLY"

        )

        result["COST_OF_CAPITAL_STATUS"] = (

            "RESIDUAL_INCOME_DISCOUNT_RATE_SCENARIO"

        )

        return result

    market_cap = number_15C(

        row.get("MARKET_CAP_SCENARIO")

    )

    gross_debt = number_15C(

        row.get("GROSS_DEBT")

    )

    if (

        positive_15C(market_cap)

        and finite_15C(gross_debt)

        and gross_debt >= 0

    ):

        total_capital = market_cap + gross_debt

        debt_weight = gross_debt / total_capital

        equity_weight = market_cap / total_capital

        structure_source = (

            "PRELIMINARY_MARKET_CAP_AND_ACCOUNTING_DEBT"

        )

    elif ALLOW_HYPOTHETICAL_CAPITAL_STRUCTURE_15C:

        debt_weight = DEFAULT_DEBT_WEIGHT_15C

        equity_weight = 1 - debt_weight

        structure_source = (

            "HYPOTHETICAL_30_PERCENT_DEBT"

        )

    else:

        return result

    cost_of_debt = (

        LONG_RUN_RISK_FREE_RATE_15C

        + params["CREDIT_SPREAD"]

    )

    after_tax_cost_of_debt = (

        cost_of_debt * (1 - TAX_RATE_15C)

    )

    wacc = (

        equity_weight * cost_of_equity

        + debt_weight * after_tax_cost_of_debt

    )

    result.update({

        "COST_OF_DEBT_PROXY_PCT":
            cost_of_debt * 100,

        "AFTER_TAX_COST_OF_DEBT_PCT":
            after_tax_cost_of_debt * 100,

        "DEBT_WEIGHT_PCT":
            debt_weight * 100,

        "EQUITY_WEIGHT_PCT":
            equity_weight * 100,

        "WACC_PCT":
            wacc * 100,

        "DISCOUNT_RATE_PCT":
            wacc * 100,

        "CAPITAL_STRUCTURE_SOURCE":
            structure_source,

        "COST_OF_CAPITAL_STATUS":
            "PRELIMINARY_WACC_SCENARIO"

    })

    return result


# =============================================================================
# 06. FUNDAMENTAL ELIGIBILITY
# =============================================================================

def fundamental_eligibility_15C(row):

    ticker = row["TICKER"]

    reasons = []

    if not boolean_15C(

        row.get("FUNDAMENTAL_COMPLETE")

    ):

        reasons.append(

            "INCOMPLETE_RECONCILED_FUNDAMENTALS"

        )

    if not positive_15C(row.get("CURRENT_PRICE")):

        reasons.append("MARKET_PRICE_UNAVAILABLE")

    if not finite_15C(row.get("BETA")):

        reasons.append("BETA_UNAVAILABLE")

    if ticker in BANKS_15C:

        if not positive_15C(row.get("TOTAL_EQUITY")):

            reasons.append(

                "PARENT_EQUITY_UNAVAILABLE"

            )

        if not finite_15C(row.get("NET_INCOME")):

            reasons.append(

                "PARENT_NET_INCOME_UNAVAILABLE"

            )

    else:

        required = [

            "REVENUE",
            "EBIT",
            "DA",
            "CAPEX",
            "NET_DEBT",
            "GROSS_DEBT",
            "OPERATING_NWC",
            "REVENUE_GROWTH_PCT"

        ]

        for metric in required:

            if not finite_15C(row.get(metric)):

                reasons.append(

                    f"MISSING_{metric}"

                )

        if not positive_15C(row.get("REVENUE")):

            reasons.append("NON_POSITIVE_REVENUE")

        for metric in ["DA", "CAPEX", "GROSS_DEBT"]:

            value = number_15C(row.get(metric))

            if np.isfinite(value) and value < 0:

                reasons.append(

                    f"NEGATIVE_{metric}"

                )

    return len(reasons) == 0, reasons


# =============================================================================
# 07. SHARE PRICE SCENARIO
# =============================================================================

def calculate_price_target_15C(row, equity_value):

    if not positive_15C(equity_value):

        return np.nan, "NON_POSITIVE_EQUITY_VALUE"

    total_shares = number_15C(

        row.get("OUTSTANDING_TOTAL_NORMALIZED")

    )

    if not positive_15C(total_shares):

        return np.nan, "SHARE_QUANTITY_UNAVAILABLE"

    if not boolean_15C(

        row.get("SHARE_ARITHMETIC_VALID", False)

    ):

        return np.nan, "SHARE_ARITHMETIC_NOT_VALIDATED"

    if not boolean_15C(

        row.get("SHARE_STRUCTURE_RECENT", False)

    ):

        return np.nan, "STALE_SHARE_STRUCTURE"

    single_class = boolean_15C(

        row.get("SINGLE_ORDINARY_CLASS", False)

    )

    if single_class:

        return (

            equity_value / total_shares,

            "PRELIMINARY_SINGLE_CLASS_SCENARIO"

        )

    if ALLOW_EQUAL_ECONOMIC_RIGHTS_SCENARIO_15C:

        return (

            equity_value / total_shares,

            "HYPOTHETICAL_EQUAL_ECONOMIC_RIGHTS"

        )

    return np.nan, "ECONOMIC_RIGHTS_NOT_VERIFIED"


# =============================================================================
# 08. CORPORATE DCF VALUATION
# =============================================================================

def corporate_dcf_15C(row, scenario, capital):

    ticker = row["TICKER"]

    params = SCENARIO_PARAMETERS_15C[scenario]

    discount_rate = number_15C(

        capital["DISCOUNT_RATE_PCT"]

    ) / 100

    terminal_growth = params["TERMINAL_GROWTH"]

    if not finite_15C(discount_rate):

        return [], [], "DISCOUNT_RATE_UNAVAILABLE"

    if (

        discount_rate - terminal_growth

        < MINIMUM_DISCOUNT_SPREAD_15C

    ):

        return [], [], "INSUFFICIENT_WACC_GROWTH_SPREAD"

    revenue = number_15C(row["REVENUE"])

    ebit = number_15C(row["EBIT"])

    da = number_15C(row["DA"])

    capex = number_15C(row["CAPEX"])

    operating_nwc = number_15C(

        row["OPERATING_NWC"]

    )

    net_debt = number_15C(row["NET_DEBT"])

    historical_growth = number_15C(

        row["REVENUE_GROWTH_PCT"]

    ) / 100

    historical_margin = ebit / revenue

    da_ratio = da / revenue

    capex_ratio = capex / revenue

    nwc_ratio = operating_nwc / revenue

    if not all(

        np.isfinite(value)

        for value in [

            historical_growth,
            historical_margin,
            da_ratio,
            capex_ratio,
            nwc_ratio

        ]

    ):

        return [], [], "INVALID_OPERATING_RATIOS"

    if (

        da_ratio < 0

        or capex_ratio < 0

        or da_ratio > 1

        or capex_ratio > 1

        or abs(nwc_ratio) > 1

    ):

        return [], [], "OPERATING_RATIO_REVIEW_REQUIRED"

    initial_growth = np.clip(

        historical_growth

        + params["GROWTH_ADJUSTMENT"],

        MINIMUM_GROWTH_15C,

        MAXIMUM_GROWTH_15C

    )

    forecast_margin = np.clip(

        historical_margin

        + params["MARGIN_ADJUSTMENT"],

        -0.30,

        0.65

    )

    # FY 2025 is rolled forward to a 2026 scenario base.
    # LTM 2026 is treated as an approximate 2026 base.

    if row["FUNDAMENTAL_BASIS"] == "FY":

        revenue = revenue * (1 + initial_growth)

        operating_nwc = revenue * nwc_ratio

        base_status = "FY_ROLLED_TO_2026_SCENARIO"

    else:

        base_status = "LTM_2026_BASE_PROXY"

    previous_revenue = revenue

    previous_nwc = operating_nwc

    forecast = []

    growth_path = np.linspace(

        initial_growth,

        terminal_growth,

        TARGET_YEAR_15C - BASE_YEAR_15C

    )

    for year in FORECAST_YEARS_15C:

        if year == TERMINAL_YEAR_15C:

            growth = terminal_growth

        else:

            growth = growth_path[

                year - BASE_YEAR_15C - 1

            ]

        projected_revenue = (

            previous_revenue * (1 + growth)

        )

        projected_ebit = (

            projected_revenue * forecast_margin

        )

        projected_da = (

            projected_revenue * da_ratio

        )

        projected_capex = (

            projected_revenue * capex_ratio

        )

        projected_ebitda = (

            projected_ebit + projected_da

        )

        projected_nwc = (

            projected_revenue * nwc_ratio

        )

        delta_nwc = (

            projected_nwc - previous_nwc

        )

        taxes = (

            max(projected_ebit, 0) * TAX_RATE_15C

        )

        nopat = projected_ebit - taxes

        fcff = (

            nopat

            + projected_da

            - projected_capex

            - delta_nwc

        )

        reinvestment = (

            projected_capex

            - projected_da

            + delta_nwc

        )

        reinvestment_rate = divide_15C(

            reinvestment, nopat

        )

        implied_roic = (

            divide_15C(growth, reinvestment_rate)

            if positive_15C(reinvestment_rate)

            else np.nan

        )

        forecast.append({

            "TICKER": ticker,

            "COMPANY": row["COMPANY"],

            "SECTOR": row["SECTOR"],

            "SCENARIO": scenario,

            "METHOD": "FCFF_DCF",

            "YEAR": year,

            "REVENUE": projected_revenue,

            "REVENUE_GROWTH_PCT": growth * 100,

            "EBIT": projected_ebit,

            "EBITDA": projected_ebitda,

            "EBIT_MARGIN_PCT":
                forecast_margin * 100,

            "EBITDA_MARGIN_PCT":
                divide_15C(

                    projected_ebitda,

                    projected_revenue

                ) * 100,

            "DA": projected_da,

            "CAPEX": projected_capex,

            "OPERATING_NWC": projected_nwc,

            "CHANGE_OPERATING_NWC": delta_nwc,

            "NOPAT": nopat,

            "FCFF": fcff,

            "FCFF_MARGIN_PCT":
                divide_15C(

                    fcff,

                    projected_revenue

                ) * 100,

            "REINVESTMENT": reinvestment,

            "REINVESTMENT_RATE_PCT":
                reinvestment_rate * 100,

            "IMPLIED_ROIC_PCT":
                implied_roic * 100,

            "WACC_PCT":
                discount_rate * 100,

            "TERMINAL_GROWTH_PCT":
                terminal_growth * 100,

            "BASE_STATUS": base_status

        })

        previous_revenue = projected_revenue

        previous_nwc = projected_nwc

    terminal_row = forecast[-1]

    terminal_fcff = terminal_row["FCFF"]

    if not positive_15C(terminal_fcff):

        return (

            forecast,

            [],

            "NON_POSITIVE_TERMINAL_FCFF"

        )

    terminal_reinvestment = terminal_row[

        "REINVESTMENT"

    ]

    terminal_nopat = terminal_row["NOPAT"]

    if (

        terminal_growth > 0

        and terminal_reinvestment <= 0

    ):

        add_warning_15C(

            ticker,

            scenario,

            "POSITIVE_TERMINAL_GROWTH_WITHOUT_POSITIVE_REINVESTMENT"

        )

    if (

        positive_15C(terminal_nopat)

        and terminal_reinvestment >= terminal_nopat

    ):

        add_warning_15C(

            ticker,

            scenario,

            "HIGH_TERMINAL_REINVESTMENT_REQUIREMENT"

        )

    terminal_value = (

        terminal_fcff

        / (discount_rate - terminal_growth)

    )

    if not positive_15C(terminal_value):

        return forecast, [], "INVALID_TERMINAL_VALUE"

    valuations = []

    # Annual forward intrinsic values.
    # Each year discounts only the remaining future cash flows.

    for valuation_year in VALUATION_YEARS_15C:

        explicit_rows = [

            item

            for item in forecast

            if valuation_year < item["YEAR"] <= TARGET_YEAR_15C

        ]

        pv_explicit = sum(

            item["FCFF"]

            / (1 + discount_rate) ** (

                item["YEAR"] - valuation_year

            )

            for item in explicit_rows

        )

        pv_terminal = (

            terminal_value

            / (1 + discount_rate) ** (

                TARGET_YEAR_15C - valuation_year

            )

        )

        enterprise_value = (

            pv_explicit + pv_terminal

        )

        # Net debt is held constant because a fully integrated
        # financing and distribution forecast is not available.

        equity_value_before_nci = (

            enterprise_value - net_debt

        )

        nci = number_15C(

            row.get("NON_CONTROLLING_INTEREST")

        )

        if finite_15C(nci):

            equity_value = (

                equity_value_before_nci - nci

            )

            nci_status = "ACCOUNTING_NCI_DEDUCTED_PROXY"

        else:

            equity_value = equity_value_before_nci

            nci_status = "NCI_UNAVAILABLE_NOT_DEDUCTED"

        price_target, price_status = (

            calculate_price_target_15C(

                row,

                equity_value

            )

        )

        valuations.append({

            "TICKER": ticker,

            "COMPANY": row["COMPANY"],

            "SECTOR": row["SECTOR"],

            "SCENARIO": scenario,

            "METHOD": "FCFF_DCF",

            "VALUATION_YEAR": valuation_year,

            "ENTERPRISE_VALUE": enterprise_value,

            "EQUITY_VALUE": equity_value,

            "PV_EXPLICIT": pv_explicit,

            "PV_TERMINAL": pv_terminal,

            "TERMINAL_VALUE": terminal_value,

            "TERMINAL_CASH_FLOW": terminal_fcff,

            "TERMINAL_VALUE_SHARE_PCT":

                divide_15C(

                    pv_terminal,

                    enterprise_value

                ) * 100,

            "NET_DEBT_ASSUMPTION": net_debt,

            "NCI_ASSUMPTION": nci,

            "NCI_STATUS": nci_status,

            "DISCOUNT_RATE_PCT":
                discount_rate * 100,

            "TERMINAL_GROWTH_PCT":
                terminal_growth * 100,

            "PRICE_TARGET_SCENARIO": price_target,

            "PRICE_TARGET_STATUS": price_status,

            "DIVIDENDS_PROJECTED": np.nan,

            "NET_DEBT_PROJECTION_STATUS":
                "CONSTANT_ACCOUNTING_NET_DEBT",

            "PRODUCTION_READY": False

        })

    return forecast, valuations, None


# =============================================================================
# 09. BANK RESIDUAL INCOME VALUATION
# =============================================================================

def bank_residual_income_15C(row, scenario, capital):

    ticker = row["TICKER"]

    params = SCENARIO_PARAMETERS_15C[scenario]

    cost_of_equity = number_15C(

        capital["DISCOUNT_RATE_PCT"]

    ) / 100

    terminal_growth = params["TERMINAL_GROWTH"]

    if not positive_15C(cost_of_equity):

        return [], [], "BANK_COST_OF_EQUITY_UNAVAILABLE"

    if (

        cost_of_equity - terminal_growth

        < MINIMUM_DISCOUNT_SPREAD_15C

    ):

        return [], [], "BANK_DISCOUNT_GROWTH_SPREAD_INVALID"

    book_equity = number_15C(

        row["TOTAL_EQUITY"]

    )

    net_income = number_15C(

        row["NET_INCOME"]

    )

    if not positive_15C(book_equity):

        return [], [], "BANK_BOOK_EQUITY_INVALID"

    historical_roe = net_income / book_equity

    scenario_roe = (

        historical_roe

        + params["BANK_ROE_ADJUSTMENT"]

    )

    if not (

        np.isfinite(scenario_roe)

        and 0 < scenario_roe <= 0.40

    ):

        return [], [], "BANK_ROE_REVIEW_REQUIRED"

    terminal_roe = (

        scenario_roe + cost_of_equity

    ) / 2

    if terminal_roe <= terminal_growth:

        return [], [], "TERMINAL_ROE_CANNOT_SUPPORT_GROWTH"

    terminal_payout = (

        1 - terminal_growth / terminal_roe

    )

    if not 0 <= terminal_payout <= 1:

        return [], [], "INVALID_TERMINAL_PAYOUT"

    if row["FUNDAMENTAL_BASIS"] == "FY":

        transition_income = book_equity * scenario_roe

        transition_dividends = (

            transition_income * terminal_payout

        )

        book_equity = (

            book_equity

            + transition_income

            - transition_dividends

        )

        base_status = "FY_EQUITY_ROLLED_TO_2026_SCENARIO"

    else:

        base_status = "LATEST_RECONCILED_BOOK_EQUITY"

    opening_book_equity = book_equity

    book_equity_by_year = {

        BASE_YEAR_15C: book_equity

    }

    roe_path = np.linspace(

        scenario_roe,

        terminal_roe,

        TARGET_YEAR_15C - BASE_YEAR_15C

    )

    forecast = []

    for year in FORECAST_YEARS_15C:

        if year == TERMINAL_YEAR_15C:

            roe = terminal_roe

        else:

            roe = roe_path[

                year - BASE_YEAR_15C - 1

            ]

        projected_net_income = (

            opening_book_equity * roe

        )

        dividends = (

            projected_net_income * terminal_payout

        )

        closing_book_equity = (

            opening_book_equity

            + projected_net_income

            - dividends

        )

        residual_income = (

            projected_net_income

            - cost_of_equity * opening_book_equity

        )

        forecast.append({

            "TICKER": ticker,

            "COMPANY": row["COMPANY"],

            "SECTOR": row["SECTOR"],

            "SCENARIO": scenario,

            "METHOD": "RESIDUAL_INCOME",

            "YEAR": year,

            "OPENING_BOOK_EQUITY":
                opening_book_equity,

            "NET_INCOME":
                projected_net_income,

            "DIVIDENDS":
                dividends,

            "CLOSING_BOOK_EQUITY":
                closing_book_equity,

            "ROE_PCT":
                roe * 100,

            "PAYOUT_RATIO_PCT":
                terminal_payout * 100,

            "COST_OF_EQUITY_PCT":
                cost_of_equity * 100,

            "RESIDUAL_INCOME":
                residual_income,

            "TERMINAL_GROWTH_PCT":
                terminal_growth * 100,

            "BASE_STATUS":
                base_status

        })

        book_equity_by_year[year] = (

            closing_book_equity

        )

        opening_book_equity = closing_book_equity

    terminal_residual_income = forecast[-1][

        "RESIDUAL_INCOME"

    ]

    terminal_value = (

        terminal_residual_income

        / (cost_of_equity - terminal_growth)

    )

    valuations = []

    for valuation_year in VALUATION_YEARS_15C:

        explicit_rows = [

            item

            for item in forecast

            if valuation_year < item["YEAR"] <= TARGET_YEAR_15C

        ]

        pv_explicit = sum(

            item["RESIDUAL_INCOME"]

            / (1 + cost_of_equity) ** (

                item["YEAR"] - valuation_year

            )

            for item in explicit_rows

        )

        pv_terminal = (

            terminal_value

            / (1 + cost_of_equity) ** (

                TARGET_YEAR_15C - valuation_year

            )

        )

        current_book_equity = (

            book_equity_by_year[valuation_year]

        )

        equity_value = (

            current_book_equity

            + pv_explicit

            + pv_terminal

        )

        price_target, price_status = (

            calculate_price_target_15C(

                row,

                equity_value

            )

        )

        projected_dividends = sum(

            item["DIVIDENDS"]

            for item in explicit_rows

        )

        valuations.append({

            "TICKER": ticker,

            "COMPANY": row["COMPANY"],

            "SECTOR": row["SECTOR"],

            "SCENARIO": scenario,

            "METHOD": "RESIDUAL_INCOME",

            "VALUATION_YEAR": valuation_year,

            "ENTERPRISE_VALUE": np.nan,

            "EQUITY_VALUE": equity_value,

            "BOOK_EQUITY": current_book_equity,

            "PV_EXPLICIT": pv_explicit,

            "PV_TERMINAL": pv_terminal,

            "TERMINAL_VALUE": terminal_value,

            "TERMINAL_CASH_FLOW":
                terminal_residual_income,

            "TERMINAL_VALUE_SHARE_PCT":

                divide_15C(

                    pv_terminal,

                    equity_value

                ) * 100,

            "NET_DEBT_ASSUMPTION": np.nan,

            "NCI_ASSUMPTION": np.nan,

            "NCI_STATUS":
                "PARENT_EQUITY_BASIS",

            "DISCOUNT_RATE_PCT":
                cost_of_equity * 100,

            "TERMINAL_GROWTH_PCT":
                terminal_growth * 100,

            "PRICE_TARGET_SCENARIO": price_target,

            "PRICE_TARGET_STATUS": price_status,

            "DIVIDENDS_PROJECTED":
                projected_dividends,

            "NET_DEBT_PROJECTION_STATUS":
                "NOT_APPLICABLE_TO_BANKS",

            "PRODUCTION_READY": False

        })

    return forecast, valuations, None


# =============================================================================
# 10. EXECUTE INDIVIDUAL VALUATIONS
# =============================================================================

print("\n" + "=" * 100)
print("INDIVIDUAL COMPANY VALUATION")
print("=" * 100)

for _, row_15C in df_15c_fundamentals.iterrows():

    ticker_15C = row_15C["TICKER"]

    eligible_15C, reasons_15C = (

        fundamental_eligibility_15C(row_15C)

    )

    method_15C = (

        "RESIDUAL_INCOME"

        if ticker_15C in BANKS_15C

        else "FCFF_DCF"

    )

    eligibility_records_15C.append({

        "TICKER": ticker_15C,

        "COMPANY": row_15C["COMPANY"],

        "SECTOR": row_15C["SECTOR"],

        "METHOD": method_15C,

        "FUNDAMENTAL_BASIS":
            row_15C["FUNDAMENTAL_BASIS"],

        "VALUATION_ELIGIBLE": eligible_15C,

        "EXCLUSION_REASON":
            " | ".join(reasons_15C)

    })

    for scenario_15C in SCENARIOS_15C:

        capital_15C = (

            calculate_cost_of_capital_15C(

                row_15C,

                scenario_15C

            )

        )

        wacc_records_15C.append(capital_15C)

        if not eligible_15C:

            add_exclusion_15C(

                ticker_15C,

                scenario_15C,

                " | ".join(reasons_15C)

            )

            continue

        if ticker_15C in BANKS_15C:

            forecast_15C, valuation_15C, error_15C = (

                bank_residual_income_15C(

                    row_15C,

                    scenario_15C,

                    capital_15C

                )

            )

        else:

            forecast_15C, valuation_15C, error_15C = (

                corporate_dcf_15C(

                    row_15C,

                    scenario_15C,

                    capital_15C

                )

            )

        forecast_records_15C.extend(forecast_15C)

        if error_15C is not None:

            add_exclusion_15C(

                ticker_15C,

                scenario_15C,

                error_15C

            )

            print(

                f"[EXCLUDED] {ticker_15C:12s} "

                f"| {scenario_15C:5s} "

                f"| {error_15C}"

            )

            continue

        valuation_records_15C.extend(valuation_15C)

        target_15C = valuation_15C[-1][

            "PRICE_TARGET_SCENARIO"

        ]

        print(

            f"[VALUATION] {ticker_15C:12s} "

            f"| {scenario_15C:5s} "

            f"| 2031 Target: {target_15C:,.2f}"

        )

df_15c_forecast = pd.DataFrame(
    forecast_records_15C
)

df_15c_valuation = pd.DataFrame(
    valuation_records_15C
)

df_15c_wacc = pd.DataFrame(
    wacc_records_15C
)

df_15c_eligibility = pd.DataFrame(
    eligibility_records_15C
)

df_15c_exclusions = pd.DataFrame(

    exclusion_records_15C,

    columns=[

        "TICKER",

        "SCENARIO",

        "REASON"

    ]

)

df_15c_warnings = pd.DataFrame(

    warning_records_15C,

    columns=[

        "TICKER",

        "SCENARIO",

        "WARNING"

    ]

)

valuation_columns_15C = [

    "TICKER",
    "COMPANY",
    "SECTOR",
    "SCENARIO",
    "METHOD",
    "VALUATION_YEAR",
    "ENTERPRISE_VALUE",
    "EQUITY_VALUE",
    "BOOK_EQUITY",
    "PV_EXPLICIT",
    "PV_TERMINAL",
    "TERMINAL_VALUE",
    "TERMINAL_CASH_FLOW",
    "TERMINAL_VALUE_SHARE_PCT",
    "NET_DEBT_ASSUMPTION",
    "NCI_ASSUMPTION",
    "NCI_STATUS",
    "DISCOUNT_RATE_PCT",
    "TERMINAL_GROWTH_PCT",
    "PRICE_TARGET_SCENARIO",
    "PRICE_TARGET_STATUS",
    "DIVIDENDS_PROJECTED",
    "PRODUCTION_READY"

]

for column_15C in valuation_columns_15C:

    if column_15C not in df_15c_valuation.columns:

        df_15c_valuation[column_15C] = pd.Series(

            dtype="object"

        )


# =============================================================================
# 11. INDEPENDENT VALUATION ARITHMETIC AUDIT
# =============================================================================

for _, row_15C in df_15c_valuation.iterrows():

    ticker_15C = row_15C["TICKER"]

    scenario_15C = row_15C["SCENARIO"]

    year_15C = int(row_15C["VALUATION_YEAR"])

    rate_15C = row_15C["DISCOUNT_RATE_PCT"] / 100

    growth_15C = row_15C["TERMINAL_GROWTH_PCT"] / 100

    forecast_subset_15C = df_15c_forecast[

        df_15c_forecast["TICKER"].eq(ticker_15C)

        &

        df_15c_forecast["SCENARIO"].eq(scenario_15C)

    ].copy()

    explicit_subset_15C = forecast_subset_15C[

        forecast_subset_15C["YEAR"].gt(year_15C)

        &

        forecast_subset_15C["YEAR"].le(TARGET_YEAR_15C)

    ]

    terminal_subset_15C = forecast_subset_15C[

        forecast_subset_15C["YEAR"].eq(

            TERMINAL_YEAR_15C

        )

    ]

    if len(terminal_subset_15C) != 1:

        audit_records_15C.append({

            "TICKER": ticker_15C,

            "SCENARIO": scenario_15C,

            "VALUATION_YEAR": year_15C,

            "STATUS": "FAILED",

            "REASON": "TERMINAL_FORECAST_NOT_UNIQUE"

        })

        continue

    if row_15C["METHOD"] == "FCFF_DCF":

        cash_flow_column_15C = "FCFF"

    else:

        cash_flow_column_15C = "RESIDUAL_INCOME"

    cash_flows_15C = explicit_subset_15C[

        cash_flow_column_15C

    ].to_numpy(dtype=float)

    discount_periods_15C = (

        explicit_subset_15C["YEAR"]

        .to_numpy(dtype=float)

        - year_15C

    )

    independent_explicit_15C = np.sum(

        cash_flows_15C

        / np.power(

            1 + rate_15C,

            discount_periods_15C

        )

    )

    independent_terminal_15C = (

        float(

            terminal_subset_15C[

                cash_flow_column_15C

            ].iloc[0]

        )

        / (rate_15C - growth_15C)

        / (1 + rate_15C) ** (

            TARGET_YEAR_15C - year_15C

        )

    )

    if row_15C["METHOD"] == "FCFF_DCF":

        independent_equity_15C = (

            independent_explicit_15C

            + independent_terminal_15C

            - row_15C["NET_DEBT_ASSUMPTION"]

        )

        if finite_15C(row_15C["NCI_ASSUMPTION"]):

            independent_equity_15C -= (

                row_15C["NCI_ASSUMPTION"]

            )

    else:

        independent_equity_15C = (

            row_15C["BOOK_EQUITY"]

            + independent_explicit_15C

            + independent_terminal_15C

        )

    difference_15C = (

        independent_equity_15C

        - row_15C["EQUITY_VALUE"]

    )

    passed_15C = np.isclose(

        independent_equity_15C,

        row_15C["EQUITY_VALUE"],

        rtol=1e-9,

        atol=1

    )

    audit_records_15C.append({

        "TICKER": ticker_15C,

        "SCENARIO": scenario_15C,

        "VALUATION_YEAR": year_15C,

        "REPORTED_EQUITY_VALUE":

            row_15C["EQUITY_VALUE"],

        "INDEPENDENT_EQUITY_VALUE":

            independent_equity_15C,

        "DIFFERENCE_BRL": difference_15C,

        "STATUS":

            "PASSED" if passed_15C else "FAILED",

        "REASON":

            "ARITHMETIC_RECONCILIATION"

    })

df_15c_independent_audit = pd.DataFrame(

    audit_records_15C

)


# =============================================================================
# 12. CONSOLIDATED INVESTMENT OUTLOOK
# =============================================================================

outlook_records_15C = []

for _, row_15C in df_15c_fundamentals.iterrows():

    ticker_15C = row_15C["TICKER"]

    current_price_15C = number_15C(

        row_15C.get("CURRENT_PRICE")

    )

    company_valuation_15C = df_15c_valuation[

        df_15c_valuation["TICKER"].eq(ticker_15C)

    ]

    def get_target_15C(scenario, year):

        selected = company_valuation_15C[

            company_valuation_15C["SCENARIO"].eq(

                scenario

            )

            &

            company_valuation_15C["VALUATION_YEAR"].eq(

                year

            )

        ]

        if len(selected) != 1:

            return np.nan

        return number_15C(

            selected["PRICE_TARGET_SCENARIO"].iloc[0]

        )

    record_15C = {

        "TICKER": ticker_15C,

        "COMPANY": row_15C["COMPANY"],

        "SECTOR": row_15C["SECTOR"],

        "METHOD":

            "RESIDUAL_INCOME"

            if ticker_15C in BANKS_15C

            else "FCFF_DCF",

        "FUNDAMENTAL_BASIS":

            row_15C["FUNDAMENTAL_BASIS"],

        "FUNDAMENTAL_COMPLETE":

            boolean_15C(

                row_15C["FUNDAMENTAL_COMPLETE"]

            ),

        "CURRENT_PRICE": current_price_15C,

        "MARKET_PRICE_DATE":

            row_15C.get("MARKET_PRICE_DATE"),

        "MARKET_CAP_SCENARIO":

            row_15C.get("MARKET_CAP_SCENARIO"),

        "BETA":

            number_15C(row_15C.get("BETA")),

        "ANNUAL_VOLATILITY_PCT":

            number_15C(

                row_15C.get("ANNUAL_VOLATILITY_PCT")

            ),

        "HISTORICAL_VAR_99_PCT":

            number_15C(

                row_15C.get("HISTORICAL_VAR_99_PCT")

            ),

        "HISTORICAL_CVAR_99_PCT":

            number_15C(

                row_15C.get("HISTORICAL_CVAR_99_PCT")

            ),

        "MAX_DRAWDOWN_PCT":

            number_15C(

                row_15C.get("MAX_DRAWDOWN_PCT")

            ),

        "ROIC_PROXY_PCT":

            number_15C(

                row_15C.get(

                    "ROIC_RECONCILED_PROXY_PCT"

                )

            ),

        "ROE_PROXY_PCT":

            number_15C(

                row_15C.get(

                    "ROE_CLOSING_EQUITY_PROXY_PCT"

                )

            ),

        "VALIDATED_INVESTMENT_TARGET": False,

        "PRODUCTION_READY": False,

        "ML_CONTRIBUTION": False

    }

    for year_15C in VALUATION_YEARS_15C:

        record_15C[f"TARGET_{year_15C}_BASE"] = (

            get_target_15C("BASE", year_15C)

        )

    record_15C["TARGET_2031_BEAR"] = (

        get_target_15C("BEAR", TARGET_YEAR_15C)

    )

    record_15C["TARGET_2031_BULL"] = (

        get_target_15C("BULL", TARGET_YEAR_15C)

    )

    base_target_15C = record_15C[

        "TARGET_2031_BASE"

    ]

    current_intrinsic_15C = record_15C[

        "TARGET_2026_BASE"

    ]

    record_15C["UPSIDE_2031_BASE_PCT"] = np.nan

    record_15C["EXPECTED_PRICE_CAGR_PCT"] = np.nan

    record_15C["CURRENT_INTRINSIC_UPSIDE_PCT"] = np.nan

    record_15C["MARGIN_OF_SAFETY_PCT"] = np.nan

    record_15C["PROJECTED_DIVIDENDS_PER_SHARE"] = np.nan

    record_15C["TOTAL_RETURN_SCENARIO_PCT"] = np.nan

    if (

        positive_15C(current_price_15C)

        and positive_15C(base_target_15C)

    ):

        record_15C["UPSIDE_2031_BASE_PCT"] = (

            base_target_15C / current_price_15C

            - 1

        ) * 100

        record_15C["EXPECTED_PRICE_CAGR_PCT"] = (

            (

                base_target_15C / current_price_15C

            ) ** (

                1 / (TARGET_YEAR_15C - BASE_YEAR_15C)

            )

            - 1

        ) * 100

    if (

        positive_15C(current_price_15C)

        and positive_15C(current_intrinsic_15C)

    ):

        record_15C["CURRENT_INTRINSIC_UPSIDE_PCT"] = (

            current_intrinsic_15C / current_price_15C

            - 1

        ) * 100

        record_15C["MARGIN_OF_SAFETY_PCT"] = (

            1

            - current_price_15C / current_intrinsic_15C

        ) * 100

    base_capital_15C = df_15c_wacc[

        df_15c_wacc["TICKER"].eq(ticker_15C)

        &

        df_15c_wacc["SCENARIO"].eq("BASE")

    ]

    if len(base_capital_15C) == 1:

        record_15C["WACC_PCT"] = (

            base_capital_15C["WACC_PCT"].iloc[0]

        )

        record_15C["COST_OF_EQUITY_PCT"] = (

            base_capital_15C[

                "COST_OF_EQUITY_PCT"

            ].iloc[0]

        )

        record_15C["CAPITAL_STRUCTURE_SOURCE"] = (

            base_capital_15C[

                "CAPITAL_STRUCTURE_SOURCE"

            ].iloc[0]

        )

    else:

        record_15C["WACC_PCT"] = np.nan

        record_15C["COST_OF_EQUITY_PCT"] = np.nan

        record_15C["CAPITAL_STRUCTURE_SOURCE"] = (

            "UNAVAILABLE"

        )

    record_15C["ROIC_WACC_SPREAD_PP"] = (

        record_15C["ROIC_PROXY_PCT"]

        - record_15C["WACC_PCT"]

    )

    bear_15C = record_15C["TARGET_2031_BEAR"]

    bull_15C = record_15C["TARGET_2031_BULL"]

    if all(

        positive_15C(value)

        for value in [

            bear_15C,

            base_target_15C,

            bull_15C

        ]

    ):

        record_15C["SCENARIO_ORDER_STATUS"] = (

            "ORDERED"

            if bear_15C <= base_target_15C <= bull_15C

            else "SCENARIO_ORDER_REVIEW"

        )

    else:

        record_15C["SCENARIO_ORDER_STATUS"] = (

            "INCOMPLETE_SCENARIOS"

        )

    if not positive_15C(base_target_15C):

        record_15C["VALUATION_STATUS"] = (

            "PRICE_TARGET_UNAVAILABLE"

        )

    elif record_15C["SCENARIO_ORDER_STATUS"] == (

        "SCENARIO_ORDER_REVIEW"

    ):

        record_15C["VALUATION_STATUS"] = (

            "SCENARIO_ORDER_REVIEW"

        )

    else:

        record_15C["VALUATION_STATUS"] = (

            "PRELIMINARY_PRICE_TARGET"

        )

    current_base_valuation_15C = company_valuation_15C[

        company_valuation_15C["SCENARIO"].eq("BASE")

        &

        company_valuation_15C["VALUATION_YEAR"].eq(

            BASE_YEAR_15C

        )

    ]

    if len(current_base_valuation_15C) == 1:

        current_base_row_15C = (

            current_base_valuation_15C.iloc[0]

        )

        record_15C["EQUITY_VALUE_2026_BASE"] = (

            current_base_row_15C["EQUITY_VALUE"]

        )

        record_15C["TERMINAL_VALUE_SHARE_PCT"] = (

            current_base_row_15C[

                "TERMINAL_VALUE_SHARE_PCT"

            ]

        )

        record_15C["PRICE_TARGET_STATUS"] = (

            current_base_row_15C["PRICE_TARGET_STATUS"]

        )

        shares_15C = number_15C(

            row_15C.get("OUTSTANDING_TOTAL_NORMALIZED")

        )

        dividends_15C = number_15C(

            current_base_row_15C.get(

                "DIVIDENDS_PROJECTED"

            )

        )

        if (

            ticker_15C in BANKS_15C

            and positive_15C(shares_15C)

            and finite_15C(dividends_15C)

            and positive_15C(current_price_15C)

            and positive_15C(base_target_15C)

        ):

            dividends_per_share_15C = (

                dividends_15C / shares_15C

            )

            record_15C[

                "PROJECTED_DIVIDENDS_PER_SHARE"

            ] = dividends_per_share_15C

            record_15C[

                "TOTAL_RETURN_SCENARIO_PCT"

            ] = (

                (

                    base_target_15C

                    + dividends_per_share_15C

                )

                / current_price_15C

                - 1

            ) * 100

    else:

        record_15C["EQUITY_VALUE_2026_BASE"] = np.nan

        record_15C["TERMINAL_VALUE_SHARE_PCT"] = np.nan

        record_15C["PRICE_TARGET_STATUS"] = (

            "UNAVAILABLE"

        )

    outlook_records_15C.append(record_15C)

df_15c_outlook = pd.DataFrame(

    outlook_records_15C

)

# Rank only companies with a positive base price target
# and no scenario-order inversion.
# Missing targets are never treated as zero returns.

ranking_mask_15C = (

    df_15c_outlook["UPSIDE_2031_BASE_PCT"].notna()

    &

    df_15c_outlook["SCENARIO_ORDER_STATUS"].ne(

        "SCENARIO_ORDER_REVIEW"

    )

)

df_15c_outlook["SCENARIO_RANK"] = np.nan

df_15c_outlook.loc[

    ranking_mask_15C,

    "SCENARIO_RANK"

] = (

    df_15c_outlook.loc[

        ranking_mask_15C,

        "UPSIDE_2031_BASE_PCT"

    ].rank(

        ascending=False,

        method="min"

    )

)

df_15c_outlook = df_15c_outlook.sort_values(

    ["SCENARIO_RANK", "TICKER"],

    na_position="last"

).reset_index(drop=True)

df_15c_ranking = df_15c_outlook[

    df_15c_outlook["SCENARIO_RANK"].notna()

].copy()


# =============================================================================
# 13. WACC AND TERMINAL GROWTH SENSITIVITY
# =============================================================================

# Partial sensitivity analysis:
# Explicit cash-flow forecasts are held constant.
# Terminal FCFF is also held constant.
# This isolates discount-rate and Gordon denominator effects.

sensitivity_shifts_15C = [

    -0.02,

    -0.01,

    0.00,

    0.01,

    0.02

]

base_dcf_15C = df_15c_valuation[

    df_15c_valuation["SCENARIO"].eq("BASE")

    &

    df_15c_valuation["METHOD"].eq("FCFF_DCF")

    &

    df_15c_valuation["VALUATION_YEAR"].eq(

        BASE_YEAR_15C

    )

]

for _, row_15C in base_dcf_15C.iterrows():

    ticker_15C = row_15C["TICKER"]

    fundamental_row_15C = df_15c_fundamentals[

        df_15c_fundamentals["TICKER"].eq(ticker_15C)

    ].iloc[0]

    base_wacc_15C = (

        row_15C["DISCOUNT_RATE_PCT"] / 100

    )

    base_growth_15C = (

        row_15C["TERMINAL_GROWTH_PCT"] / 100

    )

    terminal_fcff_15C = (

        row_15C["TERMINAL_CASH_FLOW"]

    )

    explicit_forecast_15C = df_15c_forecast[

        df_15c_forecast["TICKER"].eq(ticker_15C)

        &

        df_15c_forecast["SCENARIO"].eq("BASE")

        &

        df_15c_forecast["YEAR"].le(TARGET_YEAR_15C)

    ]

    for wacc_shift_15C in sensitivity_shifts_15C:

        for growth_shift_15C in sensitivity_shifts_15C:

            wacc_15C = base_wacc_15C + wacc_shift_15C

            growth_15C = base_growth_15C + growth_shift_15C

            if (

                wacc_15C <= 0

                or growth_15C < 0

                or wacc_15C - growth_15C

                < MINIMUM_DISCOUNT_SPREAD_15C

            ):

                continue

            pv_explicit_15C = np.sum(

                explicit_forecast_15C["FCFF"]

                / (1 + wacc_15C) ** (

                    explicit_forecast_15C["YEAR"]

                    - BASE_YEAR_15C

                )

            )

            terminal_value_15C = (

                terminal_fcff_15C

                / (wacc_15C - growth_15C)

            )

            pv_terminal_15C = (

                terminal_value_15C

                / (1 + wacc_15C) ** (

                    TARGET_YEAR_15C - BASE_YEAR_15C

                )

            )

            equity_value_15C = (

                pv_explicit_15C

                + pv_terminal_15C

                - row_15C["NET_DEBT_ASSUMPTION"]

            )

            if finite_15C(row_15C["NCI_ASSUMPTION"]):

                equity_value_15C -= (

                    row_15C["NCI_ASSUMPTION"]

                )

            target_15C, status_15C = (

                calculate_price_target_15C(

                    fundamental_row_15C,

                    equity_value_15C

                )

            )

            sensitivity_records_15C.append({

                "TICKER": ticker_15C,

                "WACC_PCT": wacc_15C * 100,

                "TERMINAL_GROWTH_PCT":

                    growth_15C * 100,

                "EQUITY_VALUE":

                    equity_value_15C,

                "INTRINSIC_PRICE_SCENARIO":

                    target_15C,

                "PRICE_STATUS":

                    status_15C,

                "SENSITIVITY_METHOD":

                    "CONSTANT_TERMINAL_FCFF_PARTIAL_SENSITIVITY"

            })

df_15c_sensitivity = pd.DataFrame(

    sensitivity_records_15C

)


# =============================================================================
# 14. SECTOR INVESTMENT OUTLOOK
# =============================================================================

sector_records_15C = []

for sector_15C, group_15C in df_15c_outlook.groupby(

    "SECTOR",

    dropna=False

):

    available_15C = group_15C[

        group_15C["SCENARIO_RANK"].notna()

    ]

    sector_records_15C.append({

        "SECTOR": sector_15C,

        "COMPANIES_IN_UNIVERSE": len(group_15C),

        "COMPANIES_WITH_RANKED_TARGET":

            len(available_15C),

        "VALUATION_COVERAGE_PCT":

            len(available_15C) / len(group_15C) * 100,

        "MEDIAN_UPSIDE_2031_PCT":

            available_15C[

                "UPSIDE_2031_BASE_PCT"

            ].median(),

        "MEDIAN_EXPECTED_PRICE_CAGR_PCT":

            available_15C[

                "EXPECTED_PRICE_CAGR_PCT"

            ].median(),

        "MEDIAN_ANNUAL_VOLATILITY_PCT":

            available_15C[

                "ANNUAL_VOLATILITY_PCT"

            ].median(),

        "POSITIVE_UPSIDE_COMPANIES":

            available_15C[

                "UPSIDE_2031_BASE_PCT"

            ].gt(0).sum()

    })

df_15c_sector_outlook = pd.DataFrame(

    sector_records_15C

).sort_values(

    "MEDIAN_UPSIDE_2031_PCT",

    ascending=False,

    na_position="last"

)


# =============================================================================
# 15. COMPARISON WITH SCRIPT 15A
# =============================================================================

if "df_15a_outlook" in namespace_15C:

    previous_outlook_15C = namespace_15C[

        "df_15a_outlook"

    ].copy()

    if {

        "TICKER",

        "TARGET_2031_BASE"

    }.issubset(previous_outlook_15C.columns):

        df_15c_comparison = previous_outlook_15C[

            ["TICKER", "TARGET_2031_BASE"]

        ].rename(columns={

            "TARGET_2031_BASE":

                "TARGET_2031_SCRIPT_15A"

        }).merge(

            df_15c_outlook[

                ["TICKER", "TARGET_2031_BASE"]

            ].rename(columns={

                "TARGET_2031_BASE":

                    "TARGET_2031_SCRIPT_15C"

            }),

            on="TICKER",

            how="outer",

            validate="one_to_one"

        )

        df_15c_comparison["TARGET_CHANGE_BRL"] = (

            df_15c_comparison["TARGET_2031_SCRIPT_15C"]

            - df_15c_comparison["TARGET_2031_SCRIPT_15A"]

        )

    else:

        df_15c_comparison = pd.DataFrame()

else:

    df_15c_comparison = pd.DataFrame()


# =============================================================================
# 16. GOVERNANCE AND MODEL LIMITATIONS
# =============================================================================

df_15c_governance = pd.DataFrame([

    {

        "COMPONENT": "Fundamental accounting data",

        "STATUS": "RECONCILED_WHERE_AVAILABLE",

        "LIMITATION": "Incomplete companies remain excluded."

    },

    {

        "COMPONENT": "Risk-free rate",

        "STATUS": "SCENARIO_ASSUMPTION",

        "LIMITATION": "10% nominal BRL long-run assumption."

    },

    {

        "COMPONENT": "Equity risk premium",

        "STATUS": "SCENARIO_ASSUMPTION",

        "LIMITATION": "Not independently calibrated to market consensus."

    },

    {

        "COMPONENT": "Cost of debt",

        "STATUS": "SCENARIO_PROXY",

        "LIMITATION": "Risk-free rate plus assumed credit spread."

    },

    {

        "COMPONENT": "Capital structure",

        "STATUS": "PRELIMINARY",

        "LIMITATION": "Market-cap proxy or hypothetical debt weight."

    },

    {

        "COMPONENT": "Share quantity units",

        "STATUS": "NOT_OFFICIALLY_VERIFIED",

        "LIMITATION": "All per-share valuations remain preliminary."

    },

    {

        "COMPONENT": "Economic rights",

        "STATUS": "NOT_OFFICIALLY_VERIFIED",

        "LIMITATION": "Equal economic rights assumed in dual-class scenarios."

    },

    {

        "COMPONENT": "Corporate net debt",

        "STATUS": "CONSTANT_SCENARIO",

        "LIMITATION": "No integrated future financing schedule."

    },

    {

        "COMPONENT": "Corporate dividends",

        "STATUS": "NOT_PROJECTED",

        "LIMITATION": "Corporate price CAGR excludes dividends."

    },

    {

        "COMPONENT": "Bank dividends",

        "STATUS": "SCENARIO_PROJECTION",

        "LIMITATION": "Payout derived from terminal ROE and growth."

    },

    {

        "COMPONENT": "Machine learning",

        "STATUS": "NOT_INCLUDED",

        "LIMITATION": "Previous models did not satisfy production gates."

    },

    {

        "COMPONENT": "Valuation audit",

        "STATUS": "ARITHMETIC_ONLY",

        "LIMITATION": "Arithmetic validation does not establish economic accuracy."

    },

    {

        "COMPONENT": "Analyst consensus",

        "STATUS": "NOT_INCLUDED",

        "LIMITATION": "No independently verified analyst forecasts or company guidance."

    },

    {

        "COMPONENT": "Investment target",

        "STATUS": "PRELIMINARY_SCENARIO",

        "LIMITATION": "Not a validated investment recommendation."

    }

])


# =============================================================================
# 17. VALIDATION
# =============================================================================

validate_15C(

    "Original investment universe preserved",

    len(df_15c_outlook) == len(df_15c_fundamentals)

)

validate_15C(

    "Unique investment tickers",

    df_15c_outlook["TICKER"].is_unique

)

validate_15C(

    "Original ticker set preserved",

    set(df_15c_outlook["TICKER"])

    == set(df_15c_fundamentals["TICKER"])

)

validate_15C(

    "Three cost-of-capital scenarios per company",

    len(df_15c_wacc)

    == len(df_15c_fundamentals) * 3

)

validate_15C(

    "Unique valuation records",

    not df_15c_valuation.duplicated([

        "TICKER",

        "SCENARIO",

        "VALUATION_YEAR"

    ]).any()

)

validate_15C(

    "No unsupported production approvals",

    not df_15c_outlook["PRODUCTION_READY"].any()

)

validate_15C(

    "No unsupported validated price targets",

    not df_15c_outlook[

        "VALIDATED_INVESTMENT_TARGET"

    ].any()

)

validate_15C(

    "No unapproved machine learning forecasts",

    not df_15c_outlook["ML_CONTRIBUTION"].any()

)

validate_15C(

    "Incomplete fundamentals excluded from price targets",

    df_15c_outlook.loc[

        ~df_15c_outlook["FUNDAMENTAL_COMPLETE"],

        "TARGET_2031_BASE"

    ].isna().all()

)

validate_15C(

    "Positive accepted price targets",

    df_15c_outlook[

        "TARGET_2031_BASE"

    ].dropna().gt(0).all()

)

validate_15C(

    "Scenario-order inversions excluded from ranking",

    df_15c_outlook.loc[

        df_15c_outlook["SCENARIO_ORDER_STATUS"].eq(

            "SCENARIO_ORDER_REVIEW"

        ),

        "SCENARIO_RANK"

    ].isna().all()

)

validate_15C(

    "Discount rates exceed terminal growth",

    (

        pd.to_numeric(

            df_15c_valuation["DISCOUNT_RATE_PCT"],

            errors="coerce"

        )

        -

        pd.to_numeric(

            df_15c_valuation["TERMINAL_GROWTH_PCT"],

            errors="coerce"

        )

    ).ge(

        MINIMUM_DISCOUNT_SPREAD_15C * 100 - 1e-8

    ).all()

)

if not df_15c_independent_audit.empty:

    validate_15C(

        "Independent valuation arithmetic reconciliation",

        df_15c_independent_audit["STATUS"].eq(

            "PASSED"

        ).all()

    )

else:

    validation_records_15C.append({

        "VALIDATION":

            "Independent valuation arithmetic reconciliation",

        "STATUS": "NOT_TESTED"

    })

if not df_15c_valuation.empty:

    scenario_counts_15C = df_15c_valuation.groupby([

        "TICKER",

        "SCENARIO"

    ])["VALUATION_YEAR"].nunique()

    validate_15C(

        "Completed scenarios contain all valuation years",

        scenario_counts_15C.eq(

            len(VALUATION_YEARS_15C)

        ).all()

    )

else:

    validation_records_15C.append({

        "VALIDATION":

            "Completed scenarios contain all valuation years",

        "STATUS": "NOT_TESTED"

    })

df_15c_validation = pd.DataFrame(

    validation_records_15C

)

validation_failures_15C = int(

    df_15c_validation["STATUS"].eq("FAILED").sum()

)


# =============================================================================
# 18. EXECUTIVE INVESTMENT CHARTS
# =============================================================================

# Only six investor-facing charts.
# Companies without a usable price target are explicitly identified.


# -----------------------------------------------------------------------------
# PLOT 351 - STOCK UPSIDE RANKING
# -----------------------------------------------------------------------------

ranking_chart_15C = df_15c_outlook.sort_values(

    "UPSIDE_2031_BASE_PCT",

    ascending=True,

    na_position="first"

).copy()

fig, ax = plt.subplots(figsize=(13, 10))

for position, (_, row) in enumerate(

    ranking_chart_15C.iterrows()

):

    value = number_15C(

        row["UPSIDE_2031_BASE_PCT"]

    )

    if not np.isfinite(value):

        ax.text(

            0,

            position,

            "  N/A",

            va="center",

            color="#777777"

        )

        continue

    color = (

        "#16876B"

        if value >= 0

        else "#B83D46"

    )

    if row["SCENARIO_ORDER_STATUS"] == (

        "SCENARIO_ORDER_REVIEW"

    ):

        color = "#C88C32"

    ax.barh(

        position,

        value,

        color=color,

        alpha=0.90

    )

    ax.annotate(

        f"{value:+.1f}%",

        xy=(value, position),

        xytext=(5 if value >= 0 else -5, 0),

        textcoords="offset points",

        ha="left" if value >= 0 else "right",

        va="center",

        fontsize=9

    )

ax.set_yticks(

    np.arange(len(ranking_chart_15C))

)

ax.set_yticklabels(

    ranking_chart_15C["TICKER"].apply(

        short_ticker_15C

    )

)

ax.axvline(0, color="black", linewidth=1)

ax.xaxis.set_major_formatter(

    PercentFormatter(xmax=100)

)

ax.set_title(

    "B3 Stock Upside Potential to 2031\n"

    "Base Valuation Scenario - Preliminary Estimates",

    fontsize=15,

    fontweight="bold"

)

ax.set_xlabel(

    "Potential Price Appreciation / Depreciation"

)

ax.grid(axis="x", alpha=0.20)

ax.margins(x=0.18)

finish_plot_15C(

    fig,

    "351_b3_stock_upside_ranking_2031.png"

)


# -----------------------------------------------------------------------------
# PLOT 352 - CURRENT PRICE VS INTRINSIC VALUE
# -----------------------------------------------------------------------------

price_chart_15C = df_15c_outlook.sort_values(

    "CURRENT_INTRINSIC_UPSIDE_PCT",

    ascending=False,

    na_position="last"

).copy()

positions_15C = np.arange(len(price_chart_15C))

fig, ax = plt.subplots(figsize=(15, 8))

ax.bar(

    positions_15C - 0.20,

    price_chart_15C["CURRENT_PRICE"],

    width=0.40,

    color="#8796A8",

    label="Current Market Price"

)

ax.bar(

    positions_15C + 0.20,

    price_chart_15C["TARGET_2026_BASE"],

    width=0.40,

    color="#3268A8",

    label="2026 Intrinsic Value Scenario"

)

for position, (_, row) in enumerate(

    price_chart_15C.iterrows()

):

    if not finite_15C(row["TARGET_2026_BASE"]):

        ax.text(

            position + 0.20,

            0,

            "N/A",

            rotation=90,

            fontsize=8,

            color="#777777"

        )

ax.set_xticks(positions_15C)

ax.set_xticklabels(

    price_chart_15C["TICKER"].apply(

        short_ticker_15C

    ),

    rotation=45,

    ha="right"

)

ax.set_ylabel("BRL per Share")

ax.set_title(

    "Current Stock Price vs Intrinsic Value\n"

    "2026 Base Scenario",

    fontsize=15,

    fontweight="bold"

)

ax.legend()

ax.grid(axis="y", alpha=0.20)

finish_plot_15C(

    fig,

    "352_current_price_vs_intrinsic_value.png"

)


# -----------------------------------------------------------------------------
# PLOT 353 - ANNUAL PRICE TARGET PATH
# -----------------------------------------------------------------------------

# Normalize the current market price to 100.
# This allows companies with different nominal share prices
# to be compared in the same chart.

trajectory_chart_15C = df_15c_ranking.copy()

if not trajectory_chart_15C.empty:

    fig, ax = plt.subplots(figsize=(15, 9))

    cmap_15C = plt.get_cmap("tab20")

    for position, (_, row) in enumerate(

        trajectory_chart_15C.iterrows()

    ):

        current_price = number_15C(

            row["CURRENT_PRICE"]

        )

        if not positive_15C(current_price):

            continue

        years = [BASE_YEAR_15C]

        values = [100.0]

        for year in range(

            BASE_YEAR_15C + 1,

            TARGET_YEAR_15C + 1

        ):

            target = number_15C(

                row.get(f"TARGET_{year}_BASE")

            )

            years.append(year)

            values.append(

                target / current_price * 100

                if finite_15C(target)

                else np.nan

            )

        ax.plot(

            years,

            values,

            marker="o",

            linewidth=1.8,

            color=cmap_15C(position % 20),

            label=short_ticker_15C(row["TICKER"])

        )

    ax.axhline(

        100,

        color="black",

        linestyle="--",

        linewidth=1

    )

    ax.set_xticks(VALUATION_YEARS_15C)

    ax.set_ylabel(

        "Normalized Price Target (Current Price = 100)"

    )

    ax.set_xlabel("Year")

    ax.set_title(

        "B3 Stock Price Target Trajectories 2026-2031\n"

        "Comparable Base Scenario Price Paths",

        fontsize=15,

        fontweight="bold"

    )

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=9

    )

    ax.grid(alpha=0.20)

    finish_plot_15C(

        fig,

        "353_stock_price_target_trajectories_2031.png"

    )


# -----------------------------------------------------------------------------
# PLOT 354 - BEAR BASE BULL PRICE TARGETS
# -----------------------------------------------------------------------------

scenario_chart_15C = df_15c_outlook.copy()

scenario_chart_15C = scenario_chart_15C.sort_values(

    "UPSIDE_2031_BASE_PCT",

    ascending=False,

    na_position="last"

)

fig, ax = plt.subplots(figsize=(16, 9))

positions_15C = np.arange(len(scenario_chart_15C))

width_15C = 0.25

for scenario, offset in [

    ("BEAR", -width_15C),

    ("BASE", 0),

    ("BULL", width_15C)

]:

    column = f"TARGET_2031_{scenario}"

    ax.bar(

        positions_15C + offset,

        scenario_chart_15C[column],

        width=width_15C,

        color=SCENARIO_COLORS_15C[scenario],

        label=scenario

    )

ax.scatter(

    positions_15C,

    scenario_chart_15C["CURRENT_PRICE"],

    color="black",

    marker="D",

    s=24,

    label="Current Price",

    zorder=5

)

for position, (_, row) in enumerate(

    scenario_chart_15C.iterrows()

):

    if not finite_15C(row["TARGET_2031_BASE"]):

        ax.text(

            position,

            0,

            "N/A",

            rotation=90,

            fontsize=8,

            color="#777777"

        )

ax.set_xticks(positions_15C)

ax.set_xticklabels(

    scenario_chart_15C["TICKER"].apply(

        short_ticker_15C

    ),

    rotation=45,

    ha="right"

)

ax.set_ylabel("BRL per Share")

ax.set_title(

    "2031 Stock Price Targets by Investment Scenario\n"

    "Bear vs Base vs Bull",

    fontsize=15,

    fontweight="bold"

)

ax.legend(ncol=4)

ax.grid(axis="y", alpha=0.20)

finish_plot_15C(

    fig,

    "354_bear_base_bull_price_targets_2031.png"

)


# -----------------------------------------------------------------------------
# PLOT 355 - RISK VS EXPECTED RETURN
# -----------------------------------------------------------------------------

risk_chart_15C = df_15c_ranking.dropna(

    subset=[

        "ANNUAL_VOLATILITY_PCT",

        "EXPECTED_PRICE_CAGR_PCT"

    ]

).copy()

if not risk_chart_15C.empty:

    fig, ax = plt.subplots(figsize=(13, 9))

    sectors_15C = sorted(

        risk_chart_15C["SECTOR"]

        .fillna("Unclassified")

        .astype(str)

        .unique()

    )

    cmap_15C = plt.get_cmap("tab20")

    for position, sector in enumerate(sectors_15C):

        group = risk_chart_15C[

            risk_chart_15C["SECTOR"]

            .fillna("Unclassified")

            .astype(str)

            .eq(sector)

        ]

        ax.scatter(

            group["ANNUAL_VOLATILITY_PCT"],

            group["EXPECTED_PRICE_CAGR_PCT"],

            s=110,

            color=cmap_15C(position % 20),

            label=sector,

            alpha=0.85,

            edgecolors="white"

        )

        for _, row in group.iterrows():

            ax.annotate(

                short_ticker_15C(row["TICKER"]),

                (

                    row["ANNUAL_VOLATILITY_PCT"],

                    row["EXPECTED_PRICE_CAGR_PCT"]

                ),

                xytext=(6, 6),

                textcoords="offset points",

                fontsize=9

            )

    ax.axhline(

        0,

        color="black",

        linewidth=1

    )

    ax.axhline(

        LONG_RUN_RISK_FREE_RATE_15C * 100,

        color="#777777",

        linestyle="--",

        linewidth=1,

        label="Long-run Risk-Free Scenario"

    )

    ax.xaxis.set_major_formatter(

        PercentFormatter(xmax=100)

    )

    ax.yaxis.set_major_formatter(

        PercentFormatter(xmax=100)

    )

    ax.set_xlabel("Historical Annualized Volatility")

    ax.set_ylabel("Expected Annualized Price Return")

    ax.set_title(

        "B3 Investment Risk vs Expected Return\n"

        "2031 Fundamental Valuation Scenario",

        fontsize=15,

        fontweight="bold"

    )

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=8

    )

    ax.grid(alpha=0.20)

    finish_plot_15C(

        fig,

        "355_investment_risk_vs_expected_return.png"

    )


# -----------------------------------------------------------------------------
# PLOT 356 - SECTOR INVESTMENT OPPORTUNITIES
# -----------------------------------------------------------------------------

sector_chart_15C = df_15c_sector_outlook.sort_values(

    "MEDIAN_UPSIDE_2031_PCT",

    ascending=True,

    na_position="first"

)

fig, ax = plt.subplots(figsize=(13, 9))

for position, (_, row) in enumerate(

    sector_chart_15C.iterrows()

):

    value = number_15C(

        row["MEDIAN_UPSIDE_2031_PCT"]

    )

    coverage = (

        f"{int(row['COMPANIES_WITH_RANKED_TARGET'])}"

        f"/{int(row['COMPANIES_IN_UNIVERSE'])}"

    )

    if not np.isfinite(value):

        ax.text(

            0,

            position,

            f"  N/A ({coverage})",

            va="center",

            color="#777777"

        )

        continue

    color = (

        "#16876B"

        if value >= 0

        else "#B83D46"

    )

    ax.barh(

        position,

        value,

        color=color

    )

    ax.annotate(

        f"{value:+.1f}% ({coverage})",

        xy=(value, position),

        xytext=(5 if value >= 0 else -5, 0),

        textcoords="offset points",

        ha="left" if value >= 0 else "right",

        va="center",

        fontsize=9

    )

ax.set_yticks(

    np.arange(len(sector_chart_15C))

)

ax.set_yticklabels(

    sector_chart_15C["SECTOR"].astype(str)

)

ax.axvline(

    0,

    color="black",

    linewidth=1

)

ax.xaxis.set_major_formatter(

    PercentFormatter(xmax=100)

)

ax.set_xlabel("Median Potential Price Appreciation")

ax.set_title(

    "B3 Sector Investment Opportunities to 2031\n"

    "Median Base Scenario Upside and Sample Coverage",

    fontsize=15,

    fontweight="bold"

)

ax.grid(axis="x", alpha=0.20)

ax.margins(x=0.22)

finish_plot_15C(

    fig,

    "356_sector_investment_opportunities_2031.png"

)


# =============================================================================
# 19. EXECUTIVE SUMMARY TABLE
# =============================================================================

executive_columns_15C = [

    "SCENARIO_RANK",

    "TICKER",

    "COMPANY",

    "SECTOR",

    "METHOD",

    "FUNDAMENTAL_BASIS",

    "CURRENT_PRICE",

    "TARGET_2026_BASE",

    "TARGET_2027_BASE",

    "TARGET_2028_BASE",

    "TARGET_2029_BASE",

    "TARGET_2030_BASE",

    "TARGET_2031_BASE",

    "TARGET_2031_BEAR",

    "TARGET_2031_BULL",

    "UPSIDE_2031_BASE_PCT",

    "EXPECTED_PRICE_CAGR_PCT",

    "MARGIN_OF_SAFETY_PCT",

    "WACC_PCT",

    "COST_OF_EQUITY_PCT",

    "BETA",

    "ANNUAL_VOLATILITY_PCT",

    "HISTORICAL_VAR_99_PCT",

    "HISTORICAL_CVAR_99_PCT",

    "PROJECTED_DIVIDENDS_PER_SHARE",

    "TOTAL_RETURN_SCENARIO_PCT",

    "SCENARIO_ORDER_STATUS",

    "VALUATION_STATUS",

    "PRICE_TARGET_STATUS",

    "VALIDATED_INVESTMENT_TARGET"

]

df_15c_executive_summary = df_15c_outlook[

    executive_columns_15C

].copy()


# =============================================================================
# 20. COVERAGE SUMMARY
# =============================================================================

df_15c_coverage = pd.DataFrame([

    {

        "METRIC": "Investment companies",

        "VALUE": len(df_15c_fundamentals)

    },

    {

        "METRIC": "Complete fundamental companies",

        "VALUE": int(

            df_15c_fundamentals[

                "FUNDAMENTAL_COMPLETE"

            ].sum()

        )

    },

    {

        "METRIC": "Valuation eligible companies",

        "VALUE": int(

            df_15c_eligibility[

                "VALUATION_ELIGIBLE"

            ].sum()

        )

    },

    {

        "METRIC": "Companies with base price targets",

        "VALUE": int(

            df_15c_outlook[

                "TARGET_2031_BASE"

            ].notna().sum()

        )

    },

    {

        "METRIC": "Ranked companies",

        "VALUE": len(df_15c_ranking)

    },

    {

        "METRIC": "Positive upside companies",

        "VALUE": int(

            df_15c_ranking[

                "UPSIDE_2031_BASE_PCT"

            ].gt(0).sum()

        )

    },

    {

        "METRIC": "Negative upside companies",

        "VALUE": int(

            df_15c_ranking[

                "UPSIDE_2031_BASE_PCT"

            ].lt(0).sum()

        )

    },

    {

        "METRIC": "Validated investment targets",

        "VALUE": 0

    }

])


# =============================================================================
# 21. SAVE OUTPUTS
# =============================================================================

reports_15C = {

    "15C_b3_investment_outlook_2031.csv":

        df_15c_outlook,

    "15C_executive_investment_summary.csv":

        df_15c_executive_summary,

    "15C_stock_upside_ranking_2031.csv":

        df_15c_ranking,

    "15C_individual_financial_forecasts.csv":

        df_15c_forecast,

    "15C_annual_company_valuations.csv":

        df_15c_valuation,

    "15C_individual_wacc_capm.csv":

        df_15c_wacc,

    "15C_valuation_eligibility.csv":

        df_15c_eligibility,

    "15C_valuation_exclusions.csv":

        df_15c_exclusions,

    "15C_valuation_sensitivity.csv":

        df_15c_sensitivity,

    "15C_independent_valuation_audit.csv":

        df_15c_independent_audit,

    "15C_sector_investment_outlook.csv":

        df_15c_sector_outlook,

    "15C_previous_valuation_comparison.csv":

        df_15c_comparison,

    "15C_scenario_parameters.csv":

        df_15c_scenario_parameters,

    "15C_model_governance.csv":

        df_15c_governance,

    "15C_valuation_coverage.csv":

        df_15c_coverage,

    "15C_validation.csv":

        df_15c_validation,

    "15C_warnings.csv":

        df_15c_warnings

}

for filename_15C, frame_15C in reports_15C.items():

    save_report_15C(

        frame_15C,

        filename_15C

    )


# =============================================================================
# 22. PUBLISH OUTPUTS FOR SCRIPT 16
# =============================================================================

if shell_15C is not None:

    shell_15C.user_ns.update({

        name: value

        for name, value in list(globals().items())

        if name.startswith("df_15c_")

    })


# =============================================================================
# 23. FINAL INVESTMENT OUTLOOK
# =============================================================================

print("\n" + "=" * 120)

print("B3 INVESTMENT OUTLOOK 2031 - BASE SCENARIO")

print("=" * 120)

console_columns_15C = [

    "SCENARIO_RANK",

    "TICKER",

    "CURRENT_PRICE",

    "TARGET_2026_BASE",

    "TARGET_2031_BEAR",

    "TARGET_2031_BASE",

    "TARGET_2031_BULL",

    "UPSIDE_2031_BASE_PCT",

    "EXPECTED_PRICE_CAGR_PCT",

    "VALUATION_STATUS"

]

print(

    df_15c_outlook[

        console_columns_15C

    ].round(2).to_string(index=False)

)

print("\n" + "=" * 100)

print("ANNUAL PRICE TARGETS - 2027 TO 2031")

print("=" * 100)

annual_columns_15C = [

    "TICKER",

    "CURRENT_PRICE",

    "TARGET_2027_BASE",

    "TARGET_2028_BASE",

    "TARGET_2029_BASE",

    "TARGET_2030_BASE",

    "TARGET_2031_BASE"

]

print(

    df_15c_outlook[

        annual_columns_15C

    ].round(2).to_string(index=False)

)

print("\n" + "=" * 100)

print("VALUATION EXCLUSIONS")

print("=" * 100)

if not df_15c_exclusions.empty:

    print(

        df_15c_exclusions.to_string(index=False)

    )

else:

    print("No valuation exclusions.")

print("\n" + "=" * 100)

print("VALIDATION RESULTS")

print("=" * 100)

print(

    df_15c_validation.to_string(index=False)

)

print("\n" + "=" * 100)

print("FINAL EXECUTION STATUS - SCRIPT 15C")

print("=" * 100)

print(

    "Investment companies:",

    len(df_15c_fundamentals)

)

print(

    "Complete fundamental companies:",

    df_15c_fundamentals[

        "FUNDAMENTAL_COMPLETE"

    ].sum()

)

print(

    "Valuation eligible companies:",

    df_15c_eligibility[

        "VALUATION_ELIGIBLE"

    ].sum()

)

print(

    "Individual cost-of-capital records:",

    len(df_15c_wacc)

)

print(

    "Financial forecast records:",

    len(df_15c_forecast)

)

print(

    "Annual valuation records:",

    len(df_15c_valuation)

)

print(

    "Completed valuation scenarios:",

    len(

        df_15c_valuation[

            ["TICKER", "SCENARIO"]

        ].drop_duplicates()

    )

)

print(

    "Companies with 2031 base price targets:",

    df_15c_outlook[

        "TARGET_2031_BASE"

    ].notna().sum()

)

print(

    "Ranked investment companies:",

    len(df_15c_ranking)

)

print(

    "Positive upside companies:",

    df_15c_ranking[

        "UPSIDE_2031_BASE_PCT"

    ].gt(0).sum()

)

print(

    "Negative upside companies:",

    df_15c_ranking[

        "UPSIDE_2031_BASE_PCT"

    ].lt(0).sum()

)

print(

    "Scenario order reviews:",

    df_15c_outlook[

        "SCENARIO_ORDER_STATUS"

    ].eq(

        "SCENARIO_ORDER_REVIEW"

    ).sum()

)

print(

    "Sensitivity records:",

    len(df_15c_sensitivity)

)

print(

    "Independent arithmetic audit records:",

    len(df_15c_independent_audit)

)

print(

    "Valuation exclusions:",

    len(df_15c_exclusions)

)

print(

    "Economic warnings:",

    len(df_15c_warnings)

)

print(

    "Validation checks:",

    len(df_15c_validation)

)

print(

    "Validation failures:",

    validation_failures_15C

)

print(

    "Generated plots:",

    len(generated_plots_15C)

)

print(

    "Reports saved:",

    len(saved_reports_15C)

)

print("Save outputs:", SAVE_OUTPUTS_15C)

print("External downloads: NO")

print("Dependency installation: NO")

print("Previous scripts modified: NO")

print("Official share units verified: NO")

print("Official economic rights verified: NO")

print("Validated investment targets: 0")

print("Machine learning contribution: NO")

print("Production valuation approved: NO")

print(

    "Execution time:",

    round(time.time() - START_TIME_15C, 2),

    "seconds"

)

print("=" * 100)

if validation_failures_15C == 0:

    print(

        "STATUS: PRELIMINARY INVESTMENT VALUATION COMPLETED"

    )

else:

    print(

        "STATUS: VALUATION VALIDATION FAILED"

    )

print("=" * 100)