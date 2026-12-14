# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 16:03:15 2026

@author: maxin
"""

"""
================================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 15A - FUNDAMENTAL DATA RECONCILIATION & VALUATION RECOVERY
================================================================================

Recovery and audit layer for Script 15.

- Preserve original results
- Recover accounting fundamentals
- Correct revenue growth units
- Recover banking equity
- Investigate CAPEX and depreciation
- Recalculate scenario WACC
- Recalculate fundamental valuation
- Compare valuation coverage
- Save reports and executive plots

================================================================================
"""

import time
import re
import unicodedata

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython import get_ipython


# =============================================================================
# 01. CONFIGURATION
# =============================================================================

START_TIME_15A = time.time()

SAVE_OUTPUTS_15A = True
SHOW_PLOTS_15A = True

ALLOW_SYNTHETIC_DATA_15A = False
ALLOW_DEPENDENCY_INSTALLATION_15A = False

HISTORICAL_YEAR_15A = 2025

PROJECT_ROOT_15A = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_15A = PROJECT_ROOT_15A / "OUTPUT" / "REPORTS"
PLOTS_DIR_15A = PROJECT_ROOT_15A / "OUTPUT" / "PLOTS"

REPORTS_DIR_15A.mkdir(parents=True, exist_ok=True)
PLOTS_DIR_15A.mkdir(parents=True, exist_ok=True)

BANKS_15A = {
    "ITUB3.SA",
    "BBAS3.SA",
    "BBDC3.SA"
}

SCENARIOS_15A = ["BEAR", "BASE", "BULL"]

FORECAST_YEARS_15A = list(range(2027, 2032))

errors_15A = []
warnings_15A = []
audit_15A = []
validation_15A = []
saved_reports_15A = []
generated_plots_15A = []

print("=" * 100)
print("SCRIPT 15A - FUNDAMENTAL DATA RECONCILIATION")
print("=" * 100)
print("Execution timestamp:", datetime.now())
print("Save outputs:", SAVE_OUTPUTS_15A)


# =============================================================================
# 02. NAMESPACE VALIDATION
# =============================================================================

shell_15A = get_ipython()

namespace_15A = dict(globals())

if shell_15A is not None:

    namespace_15A.update(
        getattr(shell_15A, "user_global_ns", {})
    )

    namespace_15A.update(
        getattr(shell_15A, "user_ns", {})
    )

required_15A = [

    "df_15_universe",
    "df_15_investment_outlook",
    "df_15_wacc",
    "df_15_share_reconciliation",
    "df_15_valuation_exclusions",
    "df_financial_clean",
    "df_financial_valid",
    "df_08c_enriched",
    "df_kpi_banking",
    "SCENARIO_PARAMETERS_15",
    "RISK_FREE_RATE_15",
    "corporate_dcf_15",
    "banking_residual_income_15"

]

missing_15A = [

    name

    for name in required_15A

    if name not in namespace_15A

]

if missing_15A:

    raise RuntimeError(

        "Required objects unavailable: "

        + ", ".join(missing_15A)

        + ". No previous files were modified."

    )

print("Required memory objects: AVAILABLE")


# =============================================================================
# 03. AUXILIARY FUNCTIONS
# =============================================================================

def number_15A(value):

    try:

        result = float(value)

        if np.isfinite(result):

            return result

    except Exception:

        pass

    return np.nan


def finite_15A(value):

    return np.isfinite(number_15A(value))


def positive_15A(value):

    return finite_15A(value) and number_15A(value) > 0


def normalize_text_15A(value):

    text = str(value).lower().strip()

    text = unicodedata.normalize("NFKD", text)

    text = "".join(

        char

        for char in text

        if not unicodedata.combining(char)

    )

    text = re.sub(r"\s+", " ", text)

    return text


def cvm_key_15A(value):

    value = number_15A(value)

    if np.isfinite(value):

        return str(int(value))

    return None


def cnpj_key_15A(value):

    if pd.isna(value):

        return None

    text = str(value).strip()

    if text.endswith(".0"):

        text = text[:-2]

    digits = re.sub(r"\D", "", text)

    return digits.zfill(14) if digits else None


def add_warning_15A(ticker, stage, message):

    warnings_15A.append({

        "TICKER": ticker,
        "STAGE": stage,
        "WARNING": str(message)

    })

    print(f"[REVIEW] {ticker} | {stage} | {message}")


def add_validation_15A(name, condition, details=""):

    validation_15A.append({

        "VALIDATION": name,

        "STATUS": "PASSED" if bool(condition) else "FAILED",

        "DETAILS": details

    })


def save_report_15A(frame, filename):

    if SAVE_OUTPUTS_15A:

        path = REPORTS_DIR_15A / filename

        frame.to_csv(

            path,

            index=False,

            encoding="utf-8-sig"

        )

        saved_reports_15A.append(str(path))


def finish_plot_15A(fig, filename):

    fig.tight_layout()

    if SAVE_OUTPUTS_15A:

        path = PLOTS_DIR_15A / filename

        fig.savefig(

            path,

            dpi=300,

            bbox_inches="tight",

            facecolor="white"

        )

        generated_plots_15A.append(str(path))

    if SHOW_PLOTS_15A:

        plt.show()

    plt.close(fig)


# =============================================================================
# 04. PRESERVE ORIGINAL RESULTS
# =============================================================================

df_15a_original = namespace_15A[
    "df_15_universe"
].copy(deep=True)

df_15a_reconciled = df_15a_original.copy(deep=True)

df_15a_original_outlook = namespace_15A[
    "df_15_investment_outlook"
].copy(deep=True)

df_15a_original_wacc = namespace_15A[
    "df_15_wacc"
].copy(deep=True)

df_15a_original_exclusions = namespace_15A[
    "df_15_valuation_exclusions"
].copy(deep=True)

df_15a_corporate_source = namespace_15A[
    "df_08c_enriched"
].copy()

df_15a_banking_source = namespace_15A[
    "df_kpi_banking"
].copy()

df_15a_reconciled["CVM_KEY"] = (

    df_15a_reconciled["CVM_CODE"]

    .apply(cvm_key_15A)

)

df_15a_reconciled["CNPJ_KEY"] = (

    df_15a_reconciled["CNPJ_NORMALIZED"]

    .apply(cnpj_key_15A)

)

for source_15A in [

    df_15a_corporate_source,

    df_15a_banking_source

]:

    source_15A["CVM_KEY"] = (

        source_15A["CVM_CODE"]

        .apply(cvm_key_15A)

    )

    source_15A["CNPJ_KEY"] = (

        source_15A["CNPJ_NORMALIZED"]

        .apply(cnpj_key_15A)

    )


# =============================================================================
# 05. PREPARE ORIGINAL CVM ACCOUNTING RECORDS
# =============================================================================

account_columns_15A = [

    "CNPJ_NORMALIZED",
    "CVM_CODE",
    "DOCUMENT_TYPE",
    "STATEMENT_TYPE",
    "REFERENCE_DATE",
    "PERIOD_START",
    "PERIOD_END",
    "REPORT_VERSION",
    "ACCOUNT_CODE",
    "ACCOUNT_DESCRIPTION",
    "VALUE_BRL"

]

financial_source_15A = namespace_15A[
    "df_financial_clean"
]

missing_columns_15A = [

    column

    for column in account_columns_15A

    if column not in financial_source_15A.columns

]

if missing_columns_15A:

    raise RuntimeError(

        "Financial schema mismatch: "

        + ", ".join(missing_columns_15A)

    )

df_15a_accounts = financial_source_15A.loc[

    financial_source_15A["DOCUMENT_TYPE"].eq("DFP"),

    account_columns_15A

].copy()

df_15a_accounts["CVM_KEY"] = (

    df_15a_accounts["CVM_CODE"]

    .apply(cvm_key_15A)

)

df_15a_accounts["CNPJ_KEY"] = (

    df_15a_accounts["CNPJ_NORMALIZED"]

    .apply(cnpj_key_15A)

)

df_15a_accounts["REFERENCE_DATE"] = pd.to_datetime(

    df_15a_accounts["REFERENCE_DATE"],

    errors="coerce"

)

df_15a_accounts["PERIOD_END"] = pd.to_datetime(

    df_15a_accounts["PERIOD_END"],

    errors="coerce"

)

df_15a_accounts["PERIOD_START"] = pd.to_datetime(

    df_15a_accounts["PERIOD_START"],

    errors="coerce"

)

df_15a_accounts["VALUE_BRL"] = pd.to_numeric(

    df_15a_accounts["VALUE_BRL"],

    errors="coerce"

)

df_15a_accounts["ACCOUNT_CODE"] = (

    df_15a_accounts["ACCOUNT_CODE"]

    .astype(str)

    .str.strip()

)

df_15a_accounts["DESCRIPTION_NORMALIZED"] = (

    df_15a_accounts["ACCOUNT_DESCRIPTION"]

    .apply(normalize_text_15A)

)

df_15a_accounts = df_15a_accounts[

    df_15a_accounts["REFERENCE_DATE"].eq(

        pd.Timestamp("2025-12-31")

    )

    &

    df_15a_accounts["PERIOD_END"].eq(

        pd.Timestamp("2025-12-31")

    )

    &

    df_15a_accounts["CVM_KEY"].isin(

        df_15a_reconciled["CVM_KEY"]

    )

    &

    df_15a_accounts["VALUE_BRL"].notna()

].copy()

print("Accounting records selected:", len(df_15a_accounts))


# =============================================================================
# 06. ACCOUNTING RECOVERY FUNCTIONS
# =============================================================================

def issuer_accounts_15A(row):

    return df_15a_accounts[

        df_15a_accounts["CVM_KEY"].eq(row["CVM_KEY"])

        &

        df_15a_accounts["CNPJ_KEY"].eq(row["CNPJ_KEY"])

    ].copy()


def exact_account_15A(accounts, statement, code):

    selected = accounts[

        accounts["STATEMENT_TYPE"].eq(statement)

        &

        accounts["ACCOUNT_CODE"].eq(code)

    ].copy()

    if statement in ["DRE", "DFC_MI", "DFC_MD"]:

        selected = selected[

            selected["PERIOD_START"].eq(

                pd.Timestamp("2025-01-01")

            )

        ]

    if selected.empty:

        return np.nan

    values = selected["VALUE_BRL"].dropna().unique()

    if len(values) != 1:

        return np.nan

    return float(values[0])


def recover_value_15A(

    index,

    ticker,

    field,

    new_value,

    source,

    overwrite=False

):

    old_value = number_15A(

        df_15a_reconciled.loc[index, field]

    )

    new_value = number_15A(new_value)

    if not np.isfinite(new_value):

        return False

    if np.isfinite(old_value) and not overwrite:

        return False

    df_15a_reconciled.loc[index, field] = new_value

    audit_15A.append({

        "TICKER": ticker,

        "FIELD": field,

        "ORIGINAL_VALUE": old_value,

        "RECOVERED_VALUE": new_value,

        "SOURCE": source

    })

    return True


# =============================================================================
# 07. CORE ACCOUNTING RECOVERY
# =============================================================================

ACCOUNT_MAP_15A = {

    "REVENUE": ("DRE", "3.01"),

    "EBIT": ("DRE", "3.05"),

    "NET_INCOME": ("DRE", "3.11"),

    "TOTAL_EQUITY": ("BPP", "2.03")

}

for index_15A, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    accounts_15A = issuer_accounts_15A(row_15A)

    if accounts_15A.empty:

        add_warning_15A(

            ticker_15A,

            "ACCOUNT_RECOVERY",

            "No matching annual accounting records."

        )

        continue

    for field_15A, specification_15A in ACCOUNT_MAP_15A.items():

        statement_15A, code_15A = specification_15A

        # Banking revenue and EBIT are not used in residual income.

        if (

            ticker_15A in BANKS_15A

            and field_15A in ["REVENUE", "EBIT"]

        ):

            continue

        recovered_15A = exact_account_15A(

            accounts_15A,

            statement_15A,

            code_15A

        )

        recover_value_15A(

            index_15A,

            ticker_15A,

            field_15A,

            recovered_15A,

            f"CVM_DFP_2025_{statement_15A}_{code_15A}"

        )


# =============================================================================
# 08. INVESTIGATE BANKING EQUITY
# =============================================================================

bank_audit_15A = []

for index_15A, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    if ticker_15A not in BANKS_15A:

        continue

    accounts_15A = issuer_accounts_15A(row_15A)

    equity_accounts_15A = accounts_15A[

        accounts_15A["STATEMENT_TYPE"].eq("BPP")

        &

        accounts_15A["ACCOUNT_CODE"].str.startswith("2.03")

    ].copy()

    for _, account_15A in equity_accounts_15A.iterrows():

        bank_audit_15A.append({

            "TICKER": ticker_15A,

            "ACCOUNT_CODE": account_15A["ACCOUNT_CODE"],

            "ACCOUNT_DESCRIPTION":

                account_15A["ACCOUNT_DESCRIPTION"],

            "VALUE_BRL": account_15A["VALUE_BRL"]

        })

    # Prefer equity attributable to controlling shareholders,
    # where explicitly identified by account description.

    parent_equity_15A = equity_accounts_15A[

        equity_accounts_15A[

            "DESCRIPTION_NORMALIZED"

        ].str.fullmatch(

            r"patrimonio liquido atribuido aos socios da controladora"

            r"|patrimonio liquido atribuivel aos acionistas da controladora"

            r"|patrimonio liquido da controladora",

            na=False

        )

    ]

    values_15A = parent_equity_15A["VALUE_BRL"].unique()

    if len(values_15A) == 1 and values_15A[0] > 0:

        recover_value_15A(

            index_15A,

            ticker_15A,

            "TOTAL_EQUITY",

            values_15A[0],

            "CVM_PARENT_SHAREHOLDER_EQUITY",

            overwrite=True

        )

df_15a_bank_account_audit = pd.DataFrame(

    bank_audit_15A,

    columns=[

        "TICKER",

        "ACCOUNT_CODE",

        "ACCOUNT_DESCRIPTION",

        "VALUE_BRL"

    ]

)


# =============================================================================
# 09. CAPEX AND DEPRECIATION CANDIDATE RECOVERY
# =============================================================================

CAPEX_PATTERN_15A = (

    r"(aquisicao|compra|adicao|investimento|investimentos)"

    r".{0,70}"

    r"(imobilizado|intangivel|intangiveis)"

)

DA_PATTERN_15A = (

    r"depreciacao"

    r"|amortizacao"

    r"|exaustao"

)

EXCLUSION_PATTERN_15A = (

    r"alienacao|venda|baixa|reversao|impairment"

    r"|perda|recebimento|arrendamento"

    r"|combinacao de negocios"

)

candidate_records_15A = []


def resolve_components_15A(candidates, metric):

    if candidates.empty:

        return np.nan, "NO_CANDIDATES"

    candidates = candidates.copy()

    if candidates["ACCOUNT_CODE"].duplicated().any():

        return np.nan, "DUPLICATE_ACCOUNT_REVIEW"

    candidates["DEPTH"] = (

        candidates["ACCOUNT_CODE"]

        .str.count(r"\.")

    )

    candidates = candidates.sort_values("DEPTH")

    selected = []

    for _, account in candidates.iterrows():

        code = account["ACCOUNT_CODE"]

        if any(

            code.startswith(parent["ACCOUNT_CODE"] + ".")

            for parent in selected

        ):

            continue

        selected.append(account)

    if not selected:

        return np.nan, "NO_RESOLVED_COMPONENTS"

    if metric == "DA":

        combined = [

            item

            for item in selected

            if (

                "depreciacao" in item["DESCRIPTION_NORMALIZED"]

                and

                "amortizacao" in item["DESCRIPTION_NORMALIZED"]

            )

        ]

        if len(combined) == 1 and len(selected) == 1:

            value = number_15A(combined[0]["VALUE_BRL"])

            if value >= 0:

                return value, "EXPLICIT_COMBINED_DA"

        return np.nan, "DA_COMPLETENESS_REVIEW"

    if metric == "CAPEX":

        combined = [

            item

            for item in selected

            if (

                "imobilizado" in item["DESCRIPTION_NORMALIZED"]

                and

                "intangiv" in item["DESCRIPTION_NORMALIZED"]

            )

        ]

        if len(combined) == 1 and len(selected) == 1:

            value = number_15A(combined[0]["VALUE_BRL"])

            if value < 0:

                return -value, "EXPLICIT_COMBINED_CAPEX"

        ppe = [

            item

            for item in selected

            if (

                "imobilizado" in item["DESCRIPTION_NORMALIZED"]

                and

                "intangiv" not in item["DESCRIPTION_NORMALIZED"]

            )

        ]

        intangible = [

            item

            for item in selected

            if (

                "intangiv" in item["DESCRIPTION_NORMALIZED"]

                and

                "imobilizado" not in item["DESCRIPTION_NORMALIZED"]

            )

        ]

        if (

            len(ppe) == 1

            and len(intangible) == 1

            and len(selected) == 2

        ):

            values = [

                number_15A(ppe[0]["VALUE_BRL"]),

                number_15A(intangible[0]["VALUE_BRL"])

            ]

            if all(value <= 0 for value in values):

                return -sum(values), "PPE_PLUS_INTANGIBLES"

        return np.nan, "CAPEX_COMPLETENESS_REVIEW"

    return np.nan, "UNKNOWN_METRIC"


for index_15A, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    if ticker_15A in BANKS_15A:

        continue

    accounts_15A = issuer_accounts_15A(row_15A)

    cash_flow_15A = accounts_15A[

        accounts_15A["STATEMENT_TYPE"].isin(

            ["DFC_MI", "DFC_MD"]

        )

        &

        accounts_15A["PERIOD_START"].eq(

            pd.Timestamp("2025-01-01")

        )

    ].copy()

    if cash_flow_15A["STATEMENT_TYPE"].eq("DFC_MI").any():

        cash_flow_15A = cash_flow_15A[

            cash_flow_15A["STATEMENT_TYPE"].eq("DFC_MI")

        ]

    for metric_15A, pattern_15A in [

        ("CAPEX", CAPEX_PATTERN_15A),

        ("DA", DA_PATTERN_15A)

    ]:

        if metric_15A == "CAPEX":

            statement_subset_15A = cash_flow_15A[

                cash_flow_15A["ACCOUNT_CODE"].str.startswith("6.02.")

            ]

        else:

            statement_subset_15A = cash_flow_15A[

                cash_flow_15A["ACCOUNT_CODE"].str.startswith("6.01.")

            ]

        candidates_15A = statement_subset_15A[

            statement_subset_15A[

                "DESCRIPTION_NORMALIZED"

            ].str.contains(

                pattern_15A,

                regex=True,

                na=False

            )

            &

            ~statement_subset_15A[

                "DESCRIPTION_NORMALIZED"

            ].str.contains(

                EXCLUSION_PATTERN_15A,

                regex=True,

                na=False

            )

        ].copy()

        recovered_15A, status_15A = resolve_components_15A(

            candidates_15A,

            metric_15A

        )

        for _, account_15A in candidates_15A.iterrows():

            candidate_records_15A.append({

                "TICKER": ticker_15A,

                "METRIC": metric_15A,

                "STATEMENT_TYPE": account_15A["STATEMENT_TYPE"],

                "ACCOUNT_CODE": account_15A["ACCOUNT_CODE"],

                "ACCOUNT_DESCRIPTION":

                    account_15A["ACCOUNT_DESCRIPTION"],

                "VALUE_BRL": account_15A["VALUE_BRL"],

                "RESOLUTION_STATUS": status_15A

            })

        recover_value_15A(

            index_15A,

            ticker_15A,

            metric_15A,

            recovered_15A,

            f"CVM_DFP_2025_{status_15A}"

        )

df_15a_account_candidates = pd.DataFrame(

    candidate_records_15A,

    columns=[

        "TICKER",
        "METRIC",
        "STATEMENT_TYPE",
        "ACCOUNT_CODE",
        "ACCOUNT_DESCRIPTION",
        "VALUE_BRL",
        "RESOLUTION_STATUS"

    ]

)


# =============================================================================
# 10. REVENUE GROWTH UNIT CORRECTION
# =============================================================================

for index_15A, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    if ticker_15A in BANKS_15A:

        continue

    matched_15A = df_15a_corporate_source[

        df_15a_corporate_source["CVM_KEY"].eq(

            row_15A["CVM_KEY"]

        )

        &

        df_15a_corporate_source["CNPJ_KEY"].eq(

            row_15A["CNPJ_KEY"]

        )

    ]

    if len(matched_15A) != 1:

        continue

    source_row_15A = matched_15A.iloc[0]

    revenue_15A = number_15A(

        source_row_15A.get("REVENUE")

    )

    prior_revenue_15A = number_15A(

        source_row_15A.get("PRIOR_REVENUE")

    )

    # Reconstruct the percentage directly from accounting values.
    # Do not infer the unit from magnitude.

    if (

        positive_15A(revenue_15A)

        and

        positive_15A(prior_revenue_15A)

    ):

        growth_pct_15A = (

            revenue_15A / prior_revenue_15A - 1

        ) * 100

        recover_value_15A(

            index_15A,

            ticker_15A,

            "REVENUE_GROWTH_PCT",

            growth_pct_15A,

            "RECONSTRUCTED_REVENUE_GROWTH_PERCENT",

            overwrite=True

        )

    else:

        df_15a_reconciled.loc[

            index_15A,

            "REVENUE_GROWTH_PCT"

        ] = np.nan

        add_warning_15A(

            ticker_15A,

            "GROWTH_RECOVERY",

            "Prior-year positive revenue unavailable."

        )


# =============================================================================
# 11. ZERO-FUNDAMENTAL DIAGNOSTICS
# =============================================================================

zero_fields_15A = [

    "REVENUE",

    "EBIT",

    "TOTAL_EQUITY",

    "NET_INCOME",

    "GROSS_DEBT",

    "CAPEX",

    "DA"

]

zero_review_records_15A = []

for index_15A, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    if ticker_15A in BANKS_15A:

        continue

    values_15A = pd.to_numeric(

        row_15A[zero_fields_15A],

        errors="coerce"

    )

    zero_panel_15A = (

        values_15A.notna().all()

        and values_15A.eq(0).all()

    )

    if zero_panel_15A:

        zero_review_records_15A.append({

            "TICKER": ticker_15A,

            "STATUS": "ALL_ZERO_FUNDAMENTAL_PANEL",

            "ACTION": "EXCLUDED_PENDING_SOURCE_RECONCILIATION"

        })

        add_warning_15A(

            ticker_15A,

            "ZERO_FUNDAMENTALS",

            "All core accounting values are zero."

        )

        df_15a_reconciled.loc[

            index_15A,

            zero_fields_15A

        ] = np.nan

df_15a_zero_fundamental_review = pd.DataFrame(

    zero_review_records_15A,

    columns=["TICKER", "STATUS", "ACTION"]

)


# =============================================================================
# 12. SHARE CAPITAL RECONCILIATION AUDIT
# =============================================================================

share_audit_records_15A = []

for index_15A, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    raw_on_15A = number_15A(

        row_15A.get("RAW_OUTSTANDING_ON")

    )

    raw_pn_15A = number_15A(

        row_15A.get("RAW_OUTSTANDING_PN")

    )

    raw_total_15A = number_15A(

        row_15A.get("RAW_OUTSTANDING_TOTAL")

    )

    vendor_shares_15A = number_15A(

        row_15A.get("VENDOR_SHARES_OUTSTANDING")

    )

    vendor_cap_15A = number_15A(

        row_15A.get("VENDOR_MARKET_CAP")

    )

    current_price_15A = number_15A(

        row_15A.get("CURRENT_PRICE")

    )

    preferred_price_15A = number_15A(

        row_15A.get("PREFERRED_SHARE_PRICE")

    )

    for multiplier_15A in [1, 1000, 1000000]:

        candidate_total_15A = raw_total_15A * multiplier_15A

        candidate_on_15A = raw_on_15A * multiplier_15A

        candidate_pn_15A = raw_pn_15A * multiplier_15A

        shares_error_15A = np.nan

        cap_error_15A = np.nan

        candidate_cap_15A = np.nan

        if (

            positive_15A(candidate_total_15A)

            and positive_15A(vendor_shares_15A)

        ):

            shares_error_15A = abs(

                candidate_total_15A / vendor_shares_15A - 1

            )

        if (

            positive_15A(candidate_on_15A)

            and positive_15A(current_price_15A)

        ):

            if candidate_pn_15A == 0:

                candidate_cap_15A = (

                    candidate_on_15A * current_price_15A

                )

            elif positive_15A(preferred_price_15A):

                candidate_cap_15A = (

                    candidate_on_15A * current_price_15A

                    +

                    candidate_pn_15A * preferred_price_15A

                )

        if (

            positive_15A(candidate_cap_15A)

            and positive_15A(vendor_cap_15A)

        ):

            cap_error_15A = abs(

                candidate_cap_15A / vendor_cap_15A - 1

            )

        share_audit_records_15A.append({

            "TICKER": ticker_15A,

            "SCALE_CANDIDATE": multiplier_15A,

            "RAW_TOTAL_SHARES": raw_total_15A,

            "CANDIDATE_TOTAL_SHARES": candidate_total_15A,

            "VENDOR_SHARES": vendor_shares_15A,

            "VENDOR_MARKET_CAP": vendor_cap_15A,

            "CANDIDATE_MARKET_CAP": candidate_cap_15A,

            "SHARES_RELATIVE_ERROR": shares_error_15A,

            "MARKET_CAP_RELATIVE_ERROR": cap_error_15A,

            "OFFICIAL_UNIT_VERIFIED": False

        })

df_15a_share_scale_audit = pd.DataFrame(

    share_audit_records_15A

)


# =============================================================================
# 13. MARKET CAPITALIZATION RECOVERY
# =============================================================================

df_15a_reconciled["MARKET_CAP_SOURCE_15A"] = np.where(

    df_15a_reconciled["MARKET_CAP_SCENARIO"].notna(),

    "SCRIPT_15_SCENARIO",

    "UNAVAILABLE"

)

for index_15A, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    if positive_15A(row_15A.get("MARKET_CAP_SCENARIO")):

        continue

    candidates_15A = df_15a_share_scale_audit[

        df_15a_share_scale_audit["TICKER"].eq(ticker_15A)

        &

        df_15a_share_scale_audit[

            "SHARES_RELATIVE_ERROR"

        ].le(0.02)

        &

        df_15a_share_scale_audit[

            "MARKET_CAP_RELATIVE_ERROR"

        ].le(0.05)

    ]

    if len(candidates_15A) != 1:

        continue

    candidate_15A = candidates_15A.iloc[0]

    candidate_cap_15A = number_15A(

        candidate_15A["CANDIDATE_MARKET_CAP"]

    )

    if not positive_15A(candidate_cap_15A):

        continue

    recover_value_15A(

        index_15A,

        ticker_15A,

        "MARKET_CAP_SCENARIO",

        candidate_cap_15A,

        "DUAL_VENDOR_RECONCILIATION_SCENARIO"

    )

    df_15a_reconciled.loc[

        index_15A,

        "MARKET_CAP_SOURCE_15A"

    ] = "DUAL_VENDOR_RECONCILIATION_SCENARIO"

    # Vendor comparisons are supporting evidence only.
    # Do not mark the share unit as officially verified.


# =============================================================================
# 14. INDIVIDUAL WACC RECALCULATION
# =============================================================================

risk_free_15A = number_15A(

    namespace_15A["RISK_FREE_RATE_15"]

)

scenario_parameters_15A = namespace_15A[

    "SCENARIO_PARAMETERS_15"

]

wacc_records_15A = []

for _, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    beta_15A = number_15A(row_15A["BETA"])

    debt_15A = number_15A(row_15A["GROSS_DEBT"])

    equity_market_15A = number_15A(

        row_15A["MARKET_CAP_SCENARIO"]

    )

    for scenario_15A in SCENARIOS_15A:

        params_15A = scenario_parameters_15A[scenario_15A]

        ke_15A = (

            risk_free_15A

            + beta_15A * params_15A["ERP"]

        )

        kd_15A = (

            risk_free_15A

            + params_15A["CREDIT_SPREAD"]

        )

        wacc_15A = np.nan

        debt_weight_15A = np.nan

        equity_weight_15A = np.nan

        status_15A = "UNAVAILABLE"

        if ticker_15A in BANKS_15A:

            status_15A = "BANK_COST_OF_EQUITY_ONLY"

        elif (

            positive_15A(equity_market_15A)

            and finite_15A(debt_15A)

            and debt_15A >= 0

            and positive_15A(ke_15A)

        ):

            debt_weight_15A = (

                debt_15A / (debt_15A + equity_market_15A)

            )

            equity_weight_15A = 1 - debt_weight_15A

            wacc_15A = (

                equity_weight_15A * ke_15A

                +

                debt_weight_15A * kd_15A * (1 - 0.34)

            )

            status_15A = "INDIVIDUAL_SCENARIO_WACC"

        wacc_records_15A.append({

            "TICKER": ticker_15A,

            "SCENARIO": scenario_15A,

            "COST_OF_EQUITY_PCT": ke_15A * 100,

            "COST_OF_DEBT_PROXY_PCT": kd_15A * 100,

            "DEBT_WEIGHT_PCT": debt_weight_15A * 100,

            "EQUITY_WEIGHT_PCT": equity_weight_15A * 100,

            "WACC_PCT": wacc_15A * 100,

            "STATUS": status_15A,

            "PRODUCTION_READY": False

        })

df_15a_wacc = pd.DataFrame(wacc_records_15A)


# =============================================================================
# 15. EXPLICIT VALUATION ELIGIBILITY
# =============================================================================

eligibility_records_15A = []

for _, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    is_bank_15A = ticker_15A in BANKS_15A

    required_fields_15A = (

        ["TOTAL_EQUITY", "NET_INCOME", "BETA"]

        if is_bank_15A

        else [

            "REVENUE",

            "EBIT",

            "DA",

            "CAPEX",

            "OPERATING_NWC",

            "NET_DEBT",

            "REVENUE_GROWTH_PCT",

            "BETA"

        ]

    )

    missing_fields_15A = [

        field

        for field in required_fields_15A

        if not finite_15A(row_15A.get(field))

    ]

    invalid_fields_15A = []

    if is_bank_15A:

        if not positive_15A(row_15A.get("TOTAL_EQUITY")):

            invalid_fields_15A.append("NON_POSITIVE_EQUITY")

    else:

        if not positive_15A(row_15A.get("REVENUE")):

            invalid_fields_15A.append("NON_POSITIVE_REVENUE")

        for field_15A in ["DA", "CAPEX"]:

            if (

                finite_15A(row_15A.get(field_15A))

                and row_15A[field_15A] < 0

            ):

                invalid_fields_15A.append(

                    f"NEGATIVE_{field_15A}"

                )

    base_rate_15A = df_15a_wacc[

        df_15a_wacc["TICKER"].eq(ticker_15A)

        &

        df_15a_wacc["SCENARIO"].eq("BASE")

    ]

    rate_column_15A = (

        "COST_OF_EQUITY_PCT"

        if is_bank_15A

        else "WACC_PCT"

    )

    rate_available_15A = (

        len(base_rate_15A) == 1

        and

        positive_15A(

            base_rate_15A[rate_column_15A].iloc[0]

        )

    )

    if not rate_available_15A:

        missing_fields_15A.append(rate_column_15A)

    eligibility_records_15A.append({

        "TICKER": ticker_15A,

        "VALUATION_METHOD": (

            "RESIDUAL_INCOME"

            if is_bank_15A

            else "FCFF_DCF"

        ),

        "MISSING_FIELDS": ", ".join(missing_fields_15A),

        "INVALID_FIELDS": ", ".join(invalid_fields_15A),

        "MISSING_FIELD_COUNT": len(missing_fields_15A),

        "INVALID_FIELD_COUNT": len(invalid_fields_15A),

        "VALUATION_ELIGIBLE": (

            not missing_fields_15A

            and not invalid_fields_15A

        )

    })

df_15a_eligibility = pd.DataFrame(

    eligibility_records_15A

)


# =============================================================================
# 16. VALUATION RECALCULATION
# =============================================================================

corporate_function_15A = namespace_15A[

    "corporate_dcf_15"

]

bank_function_15A = namespace_15A[

    "banking_residual_income_15"

]

forecast_frames_15A = []
valuation_frames_15A = []
exclusions_15A = []

for _, row_15A in df_15a_reconciled.iterrows():

    ticker_15A = row_15A["TICKER"]

    eligibility_15A = df_15a_eligibility[

        df_15a_eligibility["TICKER"].eq(ticker_15A)

    ].iloc[0]

    for scenario_15A in SCENARIOS_15A:

        if not eligibility_15A["VALUATION_ELIGIBLE"]:

            exclusions_15A.append({

                "TICKER": ticker_15A,

                "SCENARIO": scenario_15A,

                "REASON": (

                    "Missing: "

                    + eligibility_15A["MISSING_FIELDS"]

                    + " | Invalid: "

                    + eligibility_15A["INVALID_FIELDS"]

                )

            })

            continue

        try:

            rate_15A = df_15a_wacc[

                df_15a_wacc["TICKER"].eq(ticker_15A)

                &

                df_15a_wacc["SCENARIO"].eq(scenario_15A)

            ].iloc[0]

            params_15A = scenario_parameters_15A[scenario_15A]

            if ticker_15A in BANKS_15A:

                forecast_15A, valuation_15A = bank_function_15A(

                    row_15A,

                    scenario_15A,

                    params_15A,

                    rate_15A["COST_OF_EQUITY_PCT"] / 100

                )

            else:

                forecast_15A, valuation_15A = corporate_function_15A(

                    row_15A,

                    scenario_15A,

                    params_15A,

                    rate_15A["WACC_PCT"] / 100

                )

            forecast_frames_15A.append(forecast_15A)

            valuation_frames_15A.append(valuation_15A)

            print(

                f"{ticker_15A:12s} | "

                f"{scenario_15A:5s} | RECALCULATED"

            )

        except Exception as exc_15A:

            exclusions_15A.append({

                "TICKER": ticker_15A,

                "SCENARIO": scenario_15A,

                "REASON": str(exc_15A)

            })

df_15a_forecast = (

    pd.concat(

        forecast_frames_15A,

        ignore_index=True,

        sort=False

    )

    if forecast_frames_15A

    else pd.DataFrame()

)

df_15a_valuation = (

    pd.concat(

        valuation_frames_15A,

        ignore_index=True,

        sort=False

    )

    if valuation_frames_15A

    else pd.DataFrame(

        columns=[

            "TICKER",

            "SCENARIO",

            "VALUATION_YEAR",

            "METHOD",

            "EQUITY_VALUE",

            "ENTERPRISE_VALUE"

        ]

    )

)

df_15a_exclusions = pd.DataFrame(

    exclusions_15A,

    columns=["TICKER", "SCENARIO", "REASON"]

)


# =============================================================================
# 17. PRICE TARGET RECONCILIATION
# =============================================================================

share_columns_15A = [

    "TICKER",

    "COMPANY",

    "SECTOR",

    "CURRENT_PRICE",

    "OUTSTANDING_TOTAL_NORMALIZED",

    "SINGLE_ORDINARY_CLASS",

    "SHARE_ARITHMETIC_VALID",

    "SHARE_STRUCTURE_RECENT",

    "OFFICIAL_SHARE_UNIT_VERIFIED",

    "ECONOMIC_RIGHTS_VERIFIED"

]

df_15a_price_targets = df_15a_valuation.merge(

    df_15a_reconciled[share_columns_15A],

    on="TICKER",

    how="left",

    validate="many_to_one"

)

target_mask_15A = (

    df_15a_price_targets["EQUITY_VALUE"].gt(0)

    &

    df_15a_price_targets[

        "OUTSTANDING_TOTAL_NORMALIZED"

    ].gt(0)

    &

    df_15a_price_targets[

        "SHARE_ARITHMETIC_VALID"

    ].eq(True)

    &

    df_15a_price_targets[

        "SHARE_STRUCTURE_RECENT"

    ].eq(True)

)

df_15a_price_targets["PRICE_TARGET_SCENARIO"] = np.nan

df_15a_price_targets.loc[

    target_mask_15A,

    "PRICE_TARGET_SCENARIO"

] = (

    df_15a_price_targets.loc[

        target_mask_15A,

        "EQUITY_VALUE"

    ]

    /

    df_15a_price_targets.loc[

        target_mask_15A,

        "OUTSTANDING_TOTAL_NORMALIZED"

    ]

)

df_15a_price_targets["PRICE_TARGET_STATUS"] = np.select(

    [

        ~target_mask_15A,

        df_15a_price_targets["SINGLE_ORDINARY_CLASS"].eq(True)

    ],

    [

        "UNAVAILABLE",

        "PRELIMINARY_SINGLE_CLASS"

    ],

    default="EQUAL_ECONOMIC_RIGHTS_SCENARIO"

)

df_15a_price_targets["VALIDATED_PRICE_TARGET"] = np.nan

df_15a_price_targets["PRODUCTION_READY"] = False


# =============================================================================
# 18. CONSOLIDATED OUTLOOK
# =============================================================================

df_15a_outlook = df_15a_reconciled[

    [

        "TICKER",

        "COMPANY",

        "SECTOR",

        "CURRENT_PRICE",

        "BETA",

        "ANNUAL_VOLATILITY_PCT",

        "HISTORICAL_VAR_99_PCT",

        "HISTORICAL_CVAR_99_PCT",

        "MARKET_CAP_SCENARIO"

    ]

].copy()

for year_15A in range(2026, 2032):

    selected_15A = df_15a_price_targets[

        df_15a_price_targets["SCENARIO"].eq("BASE")

        &

        df_15a_price_targets["VALUATION_YEAR"].eq(year_15A)

    ][

        ["TICKER", "PRICE_TARGET_SCENARIO"]

    ].rename(

        columns={

            "PRICE_TARGET_SCENARIO":

                f"TARGET_{year_15A}_BASE"

        }

    )

    df_15a_outlook = df_15a_outlook.merge(

        selected_15A,

        on="TICKER",

        how="left",

        validate="one_to_one"

    )

for scenario_15A in ["BEAR", "BULL"]:

    selected_15A = df_15a_price_targets[

        df_15a_price_targets["SCENARIO"].eq(scenario_15A)

        &

        df_15a_price_targets["VALUATION_YEAR"].eq(2031)

    ][

        ["TICKER", "PRICE_TARGET_SCENARIO"]

    ].rename(

        columns={

            "PRICE_TARGET_SCENARIO":

                f"TARGET_2031_{scenario_15A}"

        }

    )

    df_15a_outlook = df_15a_outlook.merge(

        selected_15A,

        on="TICKER",

        how="left",

        validate="one_to_one"

    )

df_15a_outlook["UPSIDE_2031_BASE_PCT"] = (

    df_15a_outlook["TARGET_2031_BASE"]

    /

    df_15a_outlook["CURRENT_PRICE"].where(

        df_15a_outlook["CURRENT_PRICE"].gt(0)

    )

    - 1

) * 100

df_15a_outlook["EXPECTED_PRICE_CAGR_PCT"] = (

    (

        df_15a_outlook["TARGET_2031_BASE"].where(

            df_15a_outlook["TARGET_2031_BASE"].gt(0)

        )

        /

        df_15a_outlook["CURRENT_PRICE"].where(

            df_15a_outlook["CURRENT_PRICE"].gt(0)

        )

    ) ** (1 / 5)

    - 1

) * 100

df_15a_outlook["VALUATION_STATUS"] = np.where(

    df_15a_outlook["TARGET_2031_BASE"].notna(),

    "PRELIMINARY_SCENARIO",

    "INSUFFICIENT_DATA"

)

df_15a_outlook["PRODUCTION_READY"] = False

df_15a_outlook = df_15a_outlook.sort_values(

    "UPSIDE_2031_BASE_PCT",

    ascending=False,

    na_position="last"

).reset_index(drop=True)


# =============================================================================
# 19. BEFORE AND AFTER COMPARISON
# =============================================================================

df_15a_comparison = df_15a_original_outlook[

    [

        "TICKER",

        "TARGET_2026_BASE",

        "TARGET_2031_BASE",

        "UPSIDE_2031_BASE_PCT"

    ]

].rename(

    columns={

        "TARGET_2026_BASE": "ORIGINAL_TARGET_2026",

        "TARGET_2031_BASE": "ORIGINAL_TARGET_2031",

        "UPSIDE_2031_BASE_PCT": "ORIGINAL_UPSIDE_PCT"

    }

).merge(

    df_15a_outlook[

        [

            "TICKER",

            "TARGET_2026_BASE",

            "TARGET_2031_BASE",

            "UPSIDE_2031_BASE_PCT"

        ]

    ].rename(

        columns={

            "TARGET_2026_BASE": "RECALCULATED_TARGET_2026",

            "TARGET_2031_BASE": "RECALCULATED_TARGET_2031",

            "UPSIDE_2031_BASE_PCT": "RECALCULATED_UPSIDE_PCT"

        }

    ),

    on="TICKER",

    how="outer",

    validate="one_to_one"

)

df_15a_comparison["TARGET_CHANGE_PCT"] = (

    df_15a_comparison["RECALCULATED_TARGET_2031"]

    /

    df_15a_comparison["ORIGINAL_TARGET_2031"].where(

        df_15a_comparison["ORIGINAL_TARGET_2031"].gt(0)

    )

    - 1

) * 100

df_15a_comparison["COVERAGE_TRANSITION"] = np.select(

    [

        df_15a_comparison["ORIGINAL_TARGET_2031"].isna()

        &

        df_15a_comparison["RECALCULATED_TARGET_2031"].notna(),

        df_15a_comparison["ORIGINAL_TARGET_2031"].notna()

        &

        df_15a_comparison["RECALCULATED_TARGET_2031"].notna(),

        df_15a_comparison["ORIGINAL_TARGET_2031"].notna()

        &

        df_15a_comparison["RECALCULATED_TARGET_2031"].isna()

    ],

    [

        "NEWLY_RECOVERED",

        "RECALCULATED",

        "LOST_AFTER_REVIEW"

    ],

    default="STILL_UNAVAILABLE"

)


# =============================================================================
# 20. COVERAGE AUDIT
# =============================================================================

coverage_fields_15A = [

    "REVENUE",

    "EBIT",

    "DA",

    "CAPEX",

    "OPERATING_NWC",

    "NET_DEBT",

    "GROSS_DEBT",

    "TOTAL_EQUITY",

    "NET_INCOME",

    "REVENUE_GROWTH_PCT",

    "MARKET_CAP_SCENARIO"

]

coverage_records_15A = []

for field_15A in coverage_fields_15A:

    before_15A = df_15a_original[field_15A].notna().sum()

    after_15A = df_15a_reconciled[field_15A].notna().sum()

    coverage_records_15A.append({

        "METRIC": field_15A,

        "BEFORE": before_15A,

        "AFTER": after_15A,

        "CHANGE": after_15A - before_15A

    })

before_targets_15A = (

    df_15a_original_outlook["TARGET_2031_BASE"]

    .notna().sum()

)

after_targets_15A = (

    df_15a_outlook["TARGET_2031_BASE"]

    .notna().sum()

)

coverage_records_15A.append({

    "METRIC": "2031_BASE_PRICE_TARGET",

    "BEFORE": before_targets_15A,

    "AFTER": after_targets_15A,

    "CHANGE": after_targets_15A - before_targets_15A

})

df_15a_coverage = pd.DataFrame(

    coverage_records_15A

)

df_15a_recovery_audit = pd.DataFrame(

    audit_15A,

    columns=[

        "TICKER",

        "FIELD",

        "ORIGINAL_VALUE",

        "RECOVERED_VALUE",

        "SOURCE"

    ]

)


# =============================================================================
# 21. VALIDATION
# =============================================================================

add_validation_15A(

    "Original investment universe preserved",

    len(df_15a_reconciled) == len(df_15a_original)

)

add_validation_15A(

    "Unique investment tickers",

    df_15a_reconciled["TICKER"].is_unique

)

add_validation_15A(

    "No duplicate valuation scenarios",

    not df_15a_valuation.duplicated(

        ["TICKER", "SCENARIO", "VALUATION_YEAR"]

    ).any()

)

add_validation_15A(

    "No duplicate WACC scenarios",

    not df_15a_wacc.duplicated(

        ["TICKER", "SCENARIO"]

    ).any()

)

add_validation_15A(

    "Complete eligibility audit",

    len(df_15a_eligibility) == len(df_15a_reconciled)

)

add_validation_15A(

    "All requested scenarios accounted for",

    (

        len(

            df_15a_valuation[

                ["TICKER", "SCENARIO"]

            ].drop_duplicates()

        )

        + len(df_15a_exclusions)

    ) == len(df_15a_reconciled) * 3

)

growth_audit_15A = df_15a_recovery_audit[

    df_15a_recovery_audit["FIELD"].eq("REVENUE_GROWTH_PCT")

]

add_validation_15A(

    "Growth corrections reconstructed from revenue",

    growth_audit_15A["SOURCE"].eq(

        "RECONSTRUCTED_REVENUE_GROWTH_PERCENT"

    ).all()

)

add_validation_15A(

    "No unverified target presented as validated",

    df_15a_price_targets["VALIDATED_PRICE_TARGET"].isna().all()

)

add_validation_15A(

    "Production readiness blocked",

    not df_15a_outlook["PRODUCTION_READY"].any()

)

add_validation_15A(

    "Original Script 15 DataFrame unchanged",

    namespace_15A["df_15_universe"].equals(df_15a_original)

)

valid_targets_15A = df_15a_price_targets.dropna(

    subset=["PRICE_TARGET_SCENARIO"]

)

if not valid_targets_15A.empty:

    add_validation_15A(

        "Per-share valuation arithmetic",

        np.allclose(

            valid_targets_15A["PRICE_TARGET_SCENARIO"]

            *

            valid_targets_15A["OUTSTANDING_TOTAL_NORMALIZED"],

            valid_targets_15A["EQUITY_VALUE"],

            rtol=1e-9,

            atol=1

        )

    )

df_15a_validation = pd.DataFrame(validation_15A)


# =============================================================================
# 22. EXECUTIVE PLOTS
# =============================================================================

# -----------------------------------------------------------------------------
# PLOT 334 - FUNDAMENTAL DATA COVERAGE
# -----------------------------------------------------------------------------

chart_15A = df_15a_coverage.copy()

positions_15A = np.arange(len(chart_15A))

fig, ax = plt.subplots(figsize=(15, 9))

ax.barh(

    positions_15A - 0.2,

    chart_15A["BEFORE"],

    height=0.4,

    label="Script 15",

    color="#8796A8"

)

ax.barh(

    positions_15A + 0.2,

    chart_15A["AFTER"],

    height=0.4,

    label="Script 15A",

    color="#16876B"

)

ax.set_yticks(positions_15A)

ax.set_yticklabels(chart_15A["METRIC"])

ax.set_xlim(0, 22)

ax.set_xlabel("Available Company Records")

ax.set_title("Fundamental Data Recovery - Before vs. After")

ax.legend()

ax.grid(axis="x", alpha=0.25)

finish_plot_15A(

    fig,

    "334_fundamental_data_recovery.png"

)


# -----------------------------------------------------------------------------
# PLOT 335 - REVENUE GROWTH UNIT CORRECTION
# -----------------------------------------------------------------------------

if not growth_audit_15A.empty:

    chart_15A = growth_audit_15A.sort_values(

        "RECOVERED_VALUE"

    )

    positions_15A = np.arange(len(chart_15A))

    fig, ax = plt.subplots(figsize=(15, 9))

    ax.barh(

        positions_15A - 0.2,

        chart_15A["ORIGINAL_VALUE"],

        height=0.4,

        label="Original Incorrect Percentage",

        color="#8796A8"

    )

    ax.barh(

        positions_15A + 0.2,

        chart_15A["RECOVERED_VALUE"],

        height=0.4,

        label="Reconstructed Growth Percentage",

        color="#3268A8"

    )

    ax.set_yticks(positions_15A)

    ax.set_yticklabels(chart_15A["TICKER"])

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("Revenue Growth (%)")

    ax.set_title("Historical Revenue Growth - Unit Correction")

    ax.legend()

    ax.grid(axis="x", alpha=0.25)

    finish_plot_15A(

        fig,

        "335_revenue_growth_unit_correction.png"

    )


# -----------------------------------------------------------------------------
# PLOT 336 - REMAINING VALUATION GAPS
# -----------------------------------------------------------------------------

chart_15A = df_15a_eligibility.sort_values(

    "MISSING_FIELD_COUNT"

)

fig, ax = plt.subplots(figsize=(14, 9))

ax.barh(

    chart_15A["TICKER"],

    chart_15A["MISSING_FIELD_COUNT"],

    color=np.where(

        chart_15A["MISSING_FIELD_COUNT"].eq(0),

        "#16876B",

        "#B83D46"

    )

)

ax.set_xlabel("Missing Required Fields")

ax.set_title("Remaining Fundamental Valuation Data Gaps")

ax.grid(axis="x", alpha=0.25)

finish_plot_15A(

    fig,

    "336_remaining_valuation_data_gaps.png"

)


# -----------------------------------------------------------------------------
# PLOT 337 - PRICE TARGET COVERAGE
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

bars_15A = ax.bar(

    ["Script 15", "Script 15A"],

    [before_targets_15A, after_targets_15A],

    color=["#8796A8", "#16876B"]

)

ax.set_ylim(0, 22)

ax.bar_label(bars_15A)

ax.set_ylabel("Companies with Preliminary Targets")

ax.set_title("2031 Price Target Coverage Recovery")

ax.grid(axis="y", alpha=0.25)

finish_plot_15A(

    fig,

    "337_price_target_coverage_recovery.png"

)


# -----------------------------------------------------------------------------
# PLOT 338 - RECALCULATED UPSIDE
# -----------------------------------------------------------------------------

chart_15A = df_15a_outlook.dropna(

    subset=["UPSIDE_2031_BASE_PCT"]

).sort_values("UPSIDE_2031_BASE_PCT")

if not chart_15A.empty:

    fig, ax = plt.subplots(figsize=(14, 9))

    ax.barh(

        chart_15A["TICKER"],

        chart_15A["UPSIDE_2031_BASE_PCT"],

        color=np.where(

            chart_15A["UPSIDE_2031_BASE_PCT"].ge(0),

            "#16876B",

            "#B83D46"

        )

    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("Scenario Price Appreciation (%)")

    ax.set_title(

        "Recalculated Fundamental Outlook 2031\n"

        "Preliminary Scenarios - Not Validated Targets"

    )

    ax.grid(axis="x", alpha=0.25)

    finish_plot_15A(

        fig,

        "338_recalculated_fundamental_outlook.png"

    )


# -----------------------------------------------------------------------------
# PLOT 339 - PRICE TARGET COMPARISON
# -----------------------------------------------------------------------------

chart_15A = df_15a_comparison.dropna(

    subset=[

        "ORIGINAL_TARGET_2031",

        "RECALCULATED_TARGET_2031"

    ]

)

if not chart_15A.empty:

    positions_15A = np.arange(len(chart_15A))

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.bar(

        positions_15A - 0.2,

        chart_15A["ORIGINAL_TARGET_2031"],

        width=0.4,

        label="Original Scenario",

        color="#8796A8"

    )

    ax.bar(

        positions_15A + 0.2,

        chart_15A["RECALCULATED_TARGET_2031"],

        width=0.4,

        label="Recalculated Scenario",

        color="#3268A8"

    )

    ax.set_xticks(positions_15A)

    ax.set_xticklabels(

        chart_15A["TICKER"],

        rotation=45,

        ha="right"

    )

    ax.set_ylabel("BRL per Share")

    ax.set_title("2031 Price Target Scenario Comparison")

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    finish_plot_15A(

        fig,

        "339_price_target_scenario_comparison.png"

    )


# =============================================================================
# 23. GOVERNANCE AND LIMITATIONS
# =============================================================================

df_15a_readiness = pd.DataFrame([

    {

        "COMPONENT": "Original scripts preserved",

        "STATUS": "YES"

    },

    {

        "COMPONENT": "Revenue growth unit correction",

        "STATUS": "IMPLEMENTED"

    },

    {

        "COMPONENT": "Annual accounting recovery",

        "STATUS": "IMPLEMENTED_WHERE_SUPPORTED"

    },

    {

        "COMPONENT": "Banking equity recovery",

        "STATUS": "ACCOUNTING_RECONCILIATION_PRELIMINARY"

    },

    {

        "COMPONENT": "CAPEX and DA recovery",

        "STATUS": "CONSERVATIVE_ACCOUNT_SELECTION"

    },

    {

        "COMPONENT": "Share quantity official unit verification",

        "STATUS": "PENDING"

    },

    {

        "COMPONENT": "ON and PN economic rights",

        "STATUS": "PENDING"

    },

    {

        "COMPONENT": "2026 ITR refresh",

        "STATUS": "NOT_IMPLEMENTED"

    },

    {

        "COMPONENT": "LTM reconstruction",

        "STATUS": "NOT_IMPLEMENTED"

    },

    {

        "COMPONENT": "Independent DCF audit",

        "STATUS": "PENDING"

    },

    {

        "COMPONENT": "Machine learning contribution",

        "STATUS": "EXCLUDED"

    },

    {

        "COMPONENT": "Production investment recommendation",

        "STATUS": "NOT_APPROVED"

    }

])

df_15a_warnings = pd.DataFrame(

    warnings_15A,

    columns=["TICKER", "STAGE", "WARNING"]

)


# =============================================================================
# 24. SAVE REPORTS
# =============================================================================

reports_15A = {

    "15A_reconciled_fundamentals.csv":

        df_15a_reconciled,

    "15A_accounting_recovery_audit.csv":

        df_15a_recovery_audit,

    "15A_bank_account_audit.csv":

        df_15a_bank_account_audit,

    "15A_capex_da_candidates.csv":

        df_15a_account_candidates,

    "15A_zero_fundamental_review.csv":

        df_15a_zero_fundamental_review,

    "15A_share_scale_audit.csv":

        df_15a_share_scale_audit,

    "15A_individual_wacc.csv":

        df_15a_wacc,

    "15A_valuation_eligibility.csv":

        df_15a_eligibility,

    "15A_financial_forecasts.csv":

        df_15a_forecast,

    "15A_fundamental_valuation.csv":

        df_15a_valuation,

    "15A_annual_price_targets.csv":

        df_15a_price_targets,

    "15A_investment_outlook_2031.csv":

        df_15a_outlook,

    "15A_valuation_comparison.csv":

        df_15a_comparison,

    "15A_data_coverage.csv":

        df_15a_coverage,

    "15A_valuation_exclusions.csv":

        df_15a_exclusions,

    "15A_validation.csv":

        df_15a_validation,

    "15A_governance_readiness.csv":

        df_15a_readiness,

    "15A_execution_warnings.csv":

        df_15a_warnings

}

for filename_15A, frame_15A in reports_15A.items():

    save_report_15A(frame_15A, filename_15A)


# =============================================================================
# 25. EXPORT TO SPYDER NAMESPACE
# =============================================================================

if shell_15A is not None:

    shell_15A.user_ns.update({

        name: value

        for name, value in list(globals().items())

        if name.startswith("df_15a_")

    })


# =============================================================================
# 26. FINAL RESULTS
# =============================================================================

print("\n" + "=" * 100)
print("FUNDAMENTAL DATA RECOVERY")
print("=" * 100)

print(

    df_15a_recovery_audit.to_string(index=False)

)

print("\n" + "=" * 100)
print("VALUATION ELIGIBILITY")
print("=" * 100)

print(

    df_15a_eligibility.to_string(index=False)

)

print("\n" + "=" * 100)
print("RECALCULATED INVESTMENT OUTLOOK 2031")
print("=" * 100)

print(

    df_15a_outlook[

        [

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

    ].round(2).to_string(index=False)

)

print("\n" + "=" * 100)
print("COVERAGE COMPARISON")
print("=" * 100)

print(df_15a_coverage.to_string(index=False))

print("\n" + "=" * 100)
print("REMAINING EXCLUSIONS")
print("=" * 100)

if not df_15a_exclusions.empty:

    print(

        df_15a_exclusions.groupby("REASON").agg(

            EXCLUSIONS=("TICKER", "size"),

            COMPANIES=(

                "TICKER",

                lambda x: ", ".join(sorted(set(x)))

            )

        ).to_string()

    )

else:

    print("No scenario exclusions.")

print("\n" + "=" * 100)
print("VALIDATION RESULTS")
print("=" * 100)

print(df_15a_validation.to_string(index=False))

failures_15A = df_15a_validation[

    "STATUS"

].eq("FAILED").sum()

print("\n" + "=" * 100)
print("FINAL EXECUTION STATUS - SCRIPT 15A")
print("=" * 100)

print("Investment companies:", len(df_15a_reconciled))

print("Accounting recovery records:", len(df_15a_recovery_audit))

print("Revenue growth corrections:", len(growth_audit_15A))

print("CAPEX and DA candidate records:", len(df_15a_account_candidates))

print("Banking account audit records:", len(df_15a_bank_account_audit))

print("Share scale audit records:", len(df_15a_share_scale_audit))

print(

    "Eligible companies:",

    df_15a_eligibility["VALUATION_ELIGIBLE"].sum()

)

print("Original valuation exclusions:", len(df_15a_original_exclusions))

print("Remaining valuation exclusions:", len(df_15a_exclusions))

print("Valuation records:", len(df_15a_valuation))

print("Original 2031 targets:", before_targets_15A)

print("Recalculated 2031 targets:", after_targets_15A)

print("Net target coverage change:", after_targets_15A - before_targets_15A)

print("Validated price targets: 0")

print("Validation checks:", len(df_15a_validation))

print("Validation failures:", failures_15A)

print("Generated plots:", len(generated_plots_15A))

print("Reports saved:", len(saved_reports_15A))

print("Save outputs:", SAVE_OUTPUTS_15A)

print("Previous scripts modified: NO")

print("Dependency installation: NO")

print("2026 financial statement refresh: NO")

print("Official share unit verification completed: NO")

print("Production investment recommendation: NO")

print(

    "Execution time:",

    round(time.time() - START_TIME_15A, 2),

    "seconds"

)

print("=" * 100)

if failures_15A == 0:

    print("STATUS: FUNDAMENTAL RECONCILIATION COMPLETED")

else:

    print("STATUS: FUNDAMENTAL RECONCILIATION REVIEW REQUIRED")

print("=" * 100)