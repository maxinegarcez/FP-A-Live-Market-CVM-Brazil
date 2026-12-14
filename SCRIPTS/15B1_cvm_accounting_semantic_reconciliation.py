# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 16:24:12 2026

@author: maxin
"""

"""
===============================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 15B1 - CVM ACCOUNTING SEMANTIC RECONCILIATION
===============================================================================

OBJECTIVES
----------
1. Reuse live CVM accounting records extracted by Script 15B.
2. Resolve company-specific accounting classifications.
3. Recover depreciation, amortization, depletion and CAPEX.
4. Reconcile banking shareholders' equity and net income.
5. Reconstruct annual and LTM fundamentals.
6. Preserve accounting provenance and reconciliation evidence.
7. Prepare coherent fundamental inputs for Script 15C.

No external downloads.
No dependency installation.
No synthetic accounting data.
===============================================================================
"""

import re
import time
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

START_TIME_15B1 = time.time()

SAVE_OUTPUTS_15B1 = True
SHOW_PLOTS_15B1 = True

ALLOW_EXTERNAL_DOWNLOADS_15B1 = False
ALLOW_DEPENDENCY_INSTALLATION_15B1 = False
ALLOW_SYNTHETIC_DATA_15B1 = False

# Publish reconciled fundamentals to the interface expected by Script 15C.
PUBLISH_TO_15C_15B1 = True

AS_OF_DATE_15B1 = (
    pd.Timestamp.today().normalize()
    - pd.offsets.BDay(1)
)

CURRENT_YEAR_15B1 = AS_OF_DATE_15B1.year
PRIOR_YEAR_15B1 = CURRENT_YEAR_15B1 - 1

PROJECT_ROOT_15B1 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_15B1 = PROJECT_ROOT_15B1 / "OUTPUT" / "REPORTS"
PLOTS_DIR_15B1 = PROJECT_ROOT_15B1 / "OUTPUT" / "PLOTS"

REPORTS_DIR_15B1.mkdir(parents=True, exist_ok=True)
PLOTS_DIR_15B1.mkdir(parents=True, exist_ok=True)

BANKS_15B1 = {
    "ITUB3.SA",
    "BBAS3.SA",
    "BBDC3.SA"
}

TAX_RATE_15B1 = 0.34

audit_records_15B1 = []
period_records_15B1 = []
recovery_records_15B1 = []
warnings_15B1 = []
validation_records_15B1 = []
saved_reports_15B1 = []
generated_plots_15B1 = []

print("=" * 100)
print("SCRIPT 15B1 - CVM ACCOUNTING SEMANTIC RECONCILIATION")
print("=" * 100)
print("Execution timestamp:", datetime.now())
print("Reference date:", AS_OF_DATE_15B1.date())
print("Save outputs:", SAVE_OUTPUTS_15B1)
print("External downloads: NO")
print("Dependency installation: NO")


# =============================================================================
# 02. MEMORY VALIDATION
# =============================================================================

shell_15B1 = get_ipython()

namespace_15B1 = dict(globals())

if shell_15B1 is not None:

    namespace_15B1.update(
        getattr(shell_15B1, "user_global_ns", {})
    )

    namespace_15B1.update(
        getattr(shell_15B1, "user_ns", {})
    )

required_objects_15B1 = [

    "df_15b_accounts",
    "df_15b_fundamentals",
    "df_15b_coverage",
    "df_15b_validation"

]

missing_objects_15B1 = [

    name

    for name in required_objects_15B1

    if name not in namespace_15B1

]

if missing_objects_15B1:

    raise RuntimeError(

        "Missing memory objects: "

        + ", ".join(missing_objects_15B1)

    )

df_15b1_accounts = namespace_15B1[
    "df_15b_accounts"
].copy(deep=True)

df_15b1_original = namespace_15B1[
    "df_15b_fundamentals"
].copy(deep=True)

df_15b1_original_coverage = namespace_15B1[
    "df_15b_coverage"
].copy(deep=True)

required_account_columns_15B1 = [

    "CNPJ_KEY",
    "CVM_KEY",
    "DOCUMENT_TYPE",
    "STATEMENT_TYPE",
    "DT_REFER",
    "DT_INI_EXERC",
    "DT_FIM_EXERC",
    "VERSAO",
    "CD_CONTA",
    "DS_CONTA",
    "VALUE_BRL",
    "PUBLICATION_DATE"

]

missing_columns_15B1 = [

    column

    for column in required_account_columns_15B1

    if column not in df_15b1_accounts.columns

]

if missing_columns_15B1:

    raise RuntimeError(

        "Missing accounting columns: "

        + ", ".join(missing_columns_15B1)

    )

if not df_15b1_original["TICKER"].is_unique:

    raise RuntimeError("Duplicated company tickers.")

print("\nMemory validation completed.")
print("Accounting records:", len(df_15b1_accounts))
print("Investment companies:", len(df_15b1_original))


# =============================================================================
# 03. AUXILIARY FUNCTIONS
# =============================================================================

def number_15B1(value):

    try:

        result = float(value)

        return result if np.isfinite(result) else np.nan

    except Exception:

        return np.nan


def finite_15B1(value):

    return np.isfinite(number_15B1(value))


def positive_15B1(value):

    return finite_15B1(value) and number_15B1(value) > 0


def normalize_15B1(value):

    text = unicodedata.normalize(
        "NFKD",
        str(value).lower().strip()
    )

    text = "".join(

        char

        for char in text

        if not unicodedata.combining(char)

    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def cvm_key_15B1(value):

    value = number_15B1(value)

    return str(int(value)) if np.isfinite(value) else None


def cnpj_key_15B1(value):

    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.endswith(".0"):
        text = text[:-2]

    digits = re.sub(r"\D", "", text)

    return digits.zfill(14) if digits else None


def validate_15B1(name, condition):

    validation_records_15B1.append({

        "VALIDATION": name,

        "STATUS": "PASSED" if bool(condition) else "FAILED"

    })


def save_report_15B1(frame, filename):

    if SAVE_OUTPUTS_15B1:

        path = REPORTS_DIR_15B1 / filename

        frame.to_csv(

            path,
            index=False,
            encoding="utf-8-sig"

        )

        saved_reports_15B1.append(str(path))


def finish_plot_15B1(fig, filename):

    fig.tight_layout()

    if SAVE_OUTPUTS_15B1:

        path = PLOTS_DIR_15B1 / filename

        fig.savefig(

            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"

        )

        generated_plots_15B1.append(str(path))

    if SHOW_PLOTS_15B1:

        plt.show()

    plt.close(fig)


# =============================================================================
# 04. ACCOUNTING DATA STANDARDIZATION
# =============================================================================

df_15b1_accounts["CVM_KEY"] = (

    df_15b1_accounts["CVM_KEY"].apply(cvm_key_15B1)

)

df_15b1_accounts["CNPJ_KEY"] = (

    df_15b1_accounts["CNPJ_KEY"].apply(cnpj_key_15B1)

)

df_15b1_accounts["DESCRIPTION_NORMALIZED"] = (

    df_15b1_accounts["DS_CONTA"].apply(normalize_15B1)

)

df_15b1_accounts["CD_CONTA"] = (

    df_15b1_accounts["CD_CONTA"].astype(str).str.strip()

)

df_15b1_accounts["VALUE_BRL"] = pd.to_numeric(

    df_15b1_accounts["VALUE_BRL"],
    errors="coerce"

)

df_15b1_accounts["VERSAO"] = pd.to_numeric(

    df_15b1_accounts["VERSAO"],
    errors="coerce"

)

for column_15B1 in [

    "DT_REFER",
    "DT_INI_EXERC",
    "DT_FIM_EXERC",
    "PUBLICATION_DATE"

]:

    df_15b1_accounts[column_15B1] = pd.to_datetime(

        df_15b1_accounts[column_15B1],
        errors="coerce"

    )

df_15b1_accounts = df_15b1_accounts[

    df_15b1_accounts["VALUE_BRL"].notna()

    &

    np.isfinite(df_15b1_accounts["VALUE_BRL"])

    &

    df_15b1_accounts["PUBLICATION_DATE"].le(
        AS_OF_DATE_15B1
    )

    &

    df_15b1_accounts["PUBLICATION_DATE"].ge(
        df_15b1_accounts["DT_REFER"]
    )

].copy()

filing_keys_15B1 = [

    "CNPJ_KEY",
    "CVM_KEY",
    "DOCUMENT_TYPE",
    "DT_REFER"

]

latest_versions_15B1 = (

    df_15b1_accounts.groupby(

        filing_keys_15B1

    )["VERSAO"].transform("max")

)

df_15b1_accounts = df_15b1_accounts[

    df_15b1_accounts["VERSAO"].eq(
        latest_versions_15B1
    )

].copy()

df_15b1_original["CNPJ_KEY"] = (

    df_15b1_original["CNPJ_KEY"].apply(cnpj_key_15B1)

)

df_15b1_original["CVM_KEY"] = (

    df_15b1_original["CVM_KEY"].apply(cvm_key_15B1)

)

print("Eligible accounting records:", len(df_15b1_accounts))


# =============================================================================
# 05. COMPANY-SPECIFIC ACCOUNTING MAP
# =============================================================================

# These mappings are based on the actual CVM account descriptions
# identified in the diagnostic executed after Script 15B.
#
# Account codes are candidates only.
# Each account must also satisfy semantic and period-specific checks.

ACCOUNT_MAP_15B1 = {

    "9512": {

        "TICKER": "PETR3.SA",
        "DA_CODES": ["6.01.01.04"],
        "CAPEX_CODES": ["6.02.01"]

    },

    "22187": {

        "TICKER": "PRIO3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.01", "6.02.02"]

    },

    "4170": {

        "TICKER": "VALE3.SA",
        "DA_CODES": ["6.01.01.05", "6.01.01.06"],
        "CAPEX_CODES": ["6.02.04", "6.02.05"]

    },

    "3980": {

        "TICKER": "GGBR3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.01", "6.02.03"]

    },

    "19348": {

        "TICKER": "ITUB3.SA",
        "EQUITY_CODES": ["2.08"],
        "NCI_CODES": ["2.08.09"],
        "PARENT_INCOME_CODES": ["3.09.01", "3.11.01"]

    },

    "1023": {

        "TICKER": "BBAS3.SA",
        "EQUITY_CODES": ["2.07"],
        "NCI_CODES": ["2.07.02"],
        "PARENT_INCOME_CODES": ["3.09.01", "3.11.01"]

    },

    "906": {

        "TICKER": "BBDC3.SA",
        "EQUITY_CODES": ["2.07"],
        "NCI_CODES": ["2.07.02"],
        "PARENT_INCOME_CODES": ["3.09.01", "3.11.01"]

    },

    "17671": {

        "TICKER": "VIVT3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.01"]

    },

    "24929": {

        "TICKER": "TIMS3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.03", "6.02.05"]

    },

    "5410": {

        "TICKER": "WEGE3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.01", "6.02.02", "6.02.03"]

    },

    "19992": {

        "TICKER": "TOTS3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.03", "6.02.04"]

    },

    "24910": {

        "TICKER": "LWSA3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.01", "6.02.06"]

    },

    "20362": {

        "TICKER": "POSI3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.04", "6.02.05"]

    },

    "25453": {

        "TICKER": "INTB3.SA",
        "DA_CODES": ["6.01.01.03", "6.01.01.04"],
        "CAPEX_CODES": ["6.02.02", "6.02.04", "6.02.06"]

    },

    "6343": {

        "TICKER": "TUPY3.SA",
        "DA_CODES": ["6.01.01.02", "6.01.01.03"],
        "CAPEX_CODES": ["6.02.01", "6.02.02"]

    },

    "14109": {

        "TICKER": "RAPT3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.01", "6.02.02"]

    },

    "11932": {

        "TICKER": "MYPK3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.03", "6.02.04"]

    },

    "21610": {

        "TICKER": "B3SA3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.02"]

    },

    "19739": {

        "TICKER": "RENT3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.01", "6.02.02"]

    },

    "8451": {

        "TICKER": "POMO3.SA",
        "DA_CODES": ["6.01.01.02"],
        "CAPEX_CODES": ["6.02.03", "6.02.04", "6.02.05"]

    }

}

mapping_records_15B1 = []

for cvm_15B1, specification_15B1 in ACCOUNT_MAP_15B1.items():

    for metric_15B1, codes_15B1 in specification_15B1.items():

        if metric_15B1 == "TICKER":
            continue

        for code_15B1 in codes_15B1:

            mapping_records_15B1.append({

                "CVM_KEY": cvm_15B1,

                "TICKER": specification_15B1["TICKER"],

                "METRIC": metric_15B1,

                "ACCOUNT_CODE": code_15B1,

                "SEMANTIC_VALIDATION_REQUIRED": True

            })

df_15b1_account_mapping = pd.DataFrame(
    mapping_records_15B1
)


# =============================================================================
# 06. ACCOUNT SELECTION AND AUDIT
# =============================================================================

def account_value_15B1(frame, statement, code):

    subset = frame[

        frame["STATEMENT_TYPE"].eq(statement)

        &

        frame["CD_CONTA"].eq(code)

    ]

    values = subset["VALUE_BRL"].dropna().unique()

    if len(values) != 1:

        return np.nan

    return float(values[0])


def audit_account_15B1(

    row,
    ticker,
    period,
    metric,
    status

):

    audit_records_15B1.append({

        "TICKER": ticker,

        "CVM_KEY": row.get("CVM_KEY"),

        "PERIOD": period,

        "METRIC": metric,

        "DOCUMENT_TYPE": row.get("DOCUMENT_TYPE"),

        "STATEMENT_TYPE": row.get("STATEMENT_TYPE"),

        "REFERENCE_DATE": row.get("DT_REFER"),

        "PERIOD_START": row.get("DT_INI_EXERC"),

        "PERIOD_END": row.get("DT_FIM_EXERC"),

        "PUBLICATION_DATE": row.get("PUBLICATION_DATE"),

        "REPORT_VERSION": row.get("VERSAO"),

        "ACCOUNT_CODE": row.get("CD_CONTA"),

        "ACCOUNT_DESCRIPTION": row.get("DS_CONTA"),

        "VALUE_BRL": row.get("VALUE_BRL"),

        "SOURCE_URL": row.get("SOURCE_URL"),

        "SOURCE_FILE": row.get("SOURCE_FILE"),

        "STATUS": status

    })


def remove_account_conflicts_15B1(frame):

    frame = frame.drop_duplicates(

        ["CD_CONTA", "VALUE_BRL", "DESCRIPTION_NORMALIZED"]

    ).copy()

    conflicts = (

        frame.groupby("CD_CONTA")["VALUE_BRL"]

        .nunique()

        .gt(1)

    )

    if conflicts.any():

        return frame.iloc[0:0].copy(), False

    frame = frame.drop_duplicates(

        ["CD_CONTA", "VALUE_BRL"]

    )

    return frame, True


def remove_descendants_15B1(frame):

    if frame.empty:

        return frame.copy()

    frame = frame.assign(

        ACCOUNT_DEPTH=frame["CD_CONTA"].str.count(r"\.")

    ).sort_values(

        ["ACCOUNT_DEPTH", "CD_CONTA"]

    )

    selected_indices = []

    selected_codes = []

    for index, row in frame.iterrows():

        code = row["CD_CONTA"]

        if any(

            code.startswith(parent + ".")

            for parent in selected_codes

        ):

            continue

        selected_indices.append(index)

        selected_codes.append(code)

    return frame.loc[selected_indices].copy()


def cash_flow_frame_15B1(frame):

    indirect = frame[

        frame["STATEMENT_TYPE"].eq("DFC_MI")

    ].copy()

    if not indirect.empty:

        return indirect

    return frame[

        frame["STATEMENT_TYPE"].eq("DFC_MD")

    ].copy()


# =============================================================================
# 07. DEPRECIATION AND AMORTIZATION RESOLUTION
# =============================================================================

DA_EXCLUSION_PATTERN_15B1 = (

    r"emprest|financiament|debentur|"

    r"custo amortizado|mais valia|mais-valia|"

    r"estoque|forfait|imposto|"

    r"alienacao|venda|baixa|"

    r"reversao|impairment|"

    r"ajuste de depreciacao|"

    r"passivo de arrendamento"

)


def resolve_da_15B1(frame, ticker, cvm, period):

    cash = cash_flow_frame_15B1(frame)

    codes = ACCOUNT_MAP_15B1.get(

        cvm, {}

    ).get("DA_CODES", [])

    candidates = cash[

        cash["CD_CONTA"].isin(codes)

        &

        cash["CD_CONTA"].str.startswith(
            "6.01.", na=False
        )

        &

        cash["DESCRIPTION_NORMALIZED"].str.contains(

            r"depreci|amortiz|deplec|exaust",

            regex=True,

            na=False

        )

        &

        ~cash["DESCRIPTION_NORMALIZED"].str.contains(

            DA_EXCLUSION_PATTERN_15B1,

            regex=True,

            na=False

        )

    ].copy()

    candidates, conflict_free = (

        remove_account_conflicts_15B1(candidates)

    )

    if not conflict_free:

        return np.nan, "CONFLICTING_DA_ACCOUNTS"

    candidates = remove_descendants_15B1(candidates)

    if candidates.empty:

        return np.nan, "DA_NOT_IDENTIFIED"

    if candidates["VALUE_BRL"].lt(0).any():

        return np.nan, "NEGATIVE_DA_REVIEW"

    combined = candidates[

        candidates["DESCRIPTION_NORMALIZED"].str.contains(

            r"depreci",

            na=False

        )

        &

        candidates["DESCRIPTION_NORMALIZED"].str.contains(

            r"amortiz",

            na=False

        )

    ]

    # A combined D&A account is preferred.
    # Additional separate amortization is not silently added.

    if len(combined) == 1:

        remaining = candidates.drop(combined.index)

        if remaining["VALUE_BRL"].abs().gt(1).any():

            for _, row in candidates.iterrows():

                audit_account_15B1(

                    row,
                    ticker,
                    period,
                    "DA",
                    "POSSIBLE_ADDITIONAL_COMPONENT"

                )

            return np.nan, "DA_COMPONENT_OVERLAP_REVIEW"

        row = combined.iloc[0]

        audit_account_15B1(

            row,
            ticker,
            period,
            "DA",
            "ACCEPTED_COMBINED_DA"

        )

        return float(row["VALUE_BRL"]), "COMBINED_DA"

    if len(combined) > 1:

        return np.nan, "MULTIPLE_COMBINED_DA_ACCOUNTS"

    depreciation = candidates[

        candidates["DESCRIPTION_NORMALIZED"].str.fullmatch(

            r"depreciacao|depreciacoes",

            na=False

        )

    ]

    amortization = candidates[

        candidates["DESCRIPTION_NORMALIZED"].str.fullmatch(

            r"amortizacao|amortizacoes|"

            r"amortizacao de intangivel|"

            r"amortizacao de ativos intangiveis",

            na=False

        )

    ]

    if (

        len(depreciation) == 1

        and len(amortization) == 1

        and len(candidates) == 2

    ):

        selected = pd.concat(

            [depreciation, amortization]

        )

        for _, row in selected.iterrows():

            audit_account_15B1(

                row,
                ticker,
                period,
                "DA",
                "ACCEPTED_SEPARATE_DA"

            )

        return (

            float(selected["VALUE_BRL"].sum()),

            "SEPARATE_DEPRECIATION_AND_AMORTIZATION"

        )

    for _, row in candidates.iterrows():

        audit_account_15B1(

            row,
            ticker,
            period,
            "DA",
            "COMPLETENESS_REVIEW_REQUIRED"

        )

    return np.nan, "DA_COMPLETENESS_REVIEW_REQUIRED"


# =============================================================================
# 08. CAPITAL EXPENDITURE RESOLUTION
# =============================================================================

CAPEX_EXCLUSION_PATTERN_15B1 = (

    r"alienacao|venda|recebimento|"

    r"resgate|baixa|reversao|"

    r"combinacao de negocios|"

    r"ativos financeiros|titulos|"

    r"participacao societaria|"

    r"investimentos em controladas|"

    r"investimentos em coligadas|"

    r"arrendamento"

)

CAPEX_ACTION_PATTERN_15B1 = (

    r"aquisic|compra|adic|aumento|"

    r"desenvolvimento|investimento"

)


def resolve_capex_15B1(frame, ticker, cvm, period):

    cash = cash_flow_frame_15B1(frame)

    codes = ACCOUNT_MAP_15B1.get(

        cvm, {}

    ).get("CAPEX_CODES", [])

    candidates = cash[

        cash["CD_CONTA"].isin(codes)

        &

        cash["CD_CONTA"].str.startswith(

            "6.02.",

            na=False

        )

        &

        cash["DESCRIPTION_NORMALIZED"].str.contains(

            r"imobiliz|intangiv",

            regex=True,

            na=False

        )

        &

        ~cash["DESCRIPTION_NORMALIZED"].str.contains(

            CAPEX_EXCLUSION_PATTERN_15B1,

            regex=True,

            na=False

        )

    ].copy()

    action_match = (

        candidates["DESCRIPTION_NORMALIZED"].str.contains(

            CAPEX_ACTION_PATTERN_15B1,

            regex=True,

            na=False

        )

    )

    # WEG reports certain investing cash-flow lines simply
    # as "Imobilizado" and "Intangível".

    bare_asset_label = (

        candidates["DESCRIPTION_NORMALIZED"].str.fullmatch(

            r"imobilizado|intangivel|intangiveis",

            na=False

        )

        &

        (cvm == "5410")

    )

    candidates = candidates[

        action_match | bare_asset_label

    ].copy()

    # Reject mixed acquisition/investment lines where the
    # underlying components cannot be separated.

    mixed_investment = (

        candidates["DESCRIPTION_NORMALIZED"].str.contains(

            r"imobilizado e investimentos",

            na=False

        )

    )

    for _, row in candidates[mixed_investment].iterrows():

        audit_account_15B1(

            row,
            ticker,
            period,
            "CAPEX",
            "MIXED_INVESTMENT_ACCOUNT_REJECTED"

        )

    candidates = candidates[~mixed_investment].copy()

    candidates, conflict_free = (

        remove_account_conflicts_15B1(candidates)

    )

    if not conflict_free:

        return np.nan, "CONFLICTING_CAPEX_ACCOUNTS"

    candidates = remove_descendants_15B1(candidates)

    if candidates.empty:

        return np.nan, "CAPEX_NOT_IDENTIFIED"

    if candidates["VALUE_BRL"].gt(0).any():

        return np.nan, "CAPEX_CASH_FLOW_SIGN_REVIEW"

    has_ppe = (

        candidates["DESCRIPTION_NORMALIZED"].str.contains(

            r"imobiliz",

            na=False

        )

    )

    has_intangible = (

        candidates["DESCRIPTION_NORMALIZED"].str.contains(

            r"intangiv",

            na=False

        )

    )

    combined = candidates[has_ppe & has_intangible]

    if len(combined) == 1:

        remaining = candidates.drop(combined.index)

        if remaining["VALUE_BRL"].abs().gt(1).any():

            return np.nan, "CAPEX_COMPONENT_OVERLAP_REVIEW"

        row = combined.iloc[0]

        audit_account_15B1(

            row,
            ticker,
            period,
            "CAPEX",
            "ACCEPTED_COMBINED_CAPEX"

        )

        return (

            -float(row["VALUE_BRL"]),

            "COMBINED_PPE_AND_INTANGIBLES"

        )

    if len(combined) > 1:

        return np.nan, "MULTIPLE_COMBINED_CAPEX_ACCOUNTS"

    ppe = candidates[has_ppe & ~has_intangible]

    intangible = candidates[has_intangible & ~has_ppe]

    if len(ppe) == 1 and len(intangible) == 1:

        selected = pd.concat([ppe, intangible])

        for _, row in selected.iterrows():

            audit_account_15B1(

                row,
                ticker,
                period,
                "CAPEX",
                "ACCEPTED_SEPARATE_CAPEX"

            )

        return (

            -float(selected["VALUE_BRL"].sum()),

            "PPE_PLUS_INTANGIBLES"

        )

    # Multiple nonzero sibling accounts are not automatically
    # added because their economic scope may overlap.

    if len(ppe) > 1 or len(intangible) > 1:

        for _, row in candidates.iterrows():

            audit_account_15B1(

                row,
                ticker,
                period,
                "CAPEX",
                "MULTIPLE_COMPONENTS_REVIEW"

            )

        return np.nan, "CAPEX_COMPONENT_AMBIGUITY"

    # PPE-only CAPEX is recorded separately as a partial measure.
    # It is not automatically promoted to complete CAPEX.

    if len(ppe) == 1 and intangible.empty:

        row = ppe.iloc[0]

        audit_account_15B1(

            row,
            ticker,
            period,
            "CAPEX",
            "PPE_ONLY_PARTIAL_CAPEX"

        )

        return np.nan, "PPE_ONLY_CAPEX_COMPLETENESS_PENDING"

    for _, row in candidates.iterrows():

        audit_account_15B1(

            row,
            ticker,
            period,
            "CAPEX",
            "CAPEX_COMPLETENESS_REVIEW_REQUIRED"

        )

    return np.nan, "CAPEX_COMPLETENESS_REVIEW_REQUIRED"


# =============================================================================
# 09. BALANCE SHEET RECONCILIATION
# =============================================================================

def balance_sheet_15B1(frame):

    assets = account_value_15B1(

        frame, "BPA", "1"

    )

    liabilities_and_equity = account_value_15B1(

        frame, "BPP", "2"

    )

    valid = (

        positive_15B1(assets)

        and

        positive_15B1(liabilities_and_equity)

        and

        np.isclose(

            assets,

            liabilities_and_equity,

            rtol=0.0001,

            atol=1000

        )

    )

    return assets, liabilities_and_equity, valid


# =============================================================================
# 10. BANKING EQUITY AND NET INCOME
# =============================================================================

def resolve_bank_equity_15B1(frame, ticker, cvm, period):

    bpp = frame[

        frame["STATEMENT_TYPE"].eq("BPP")

    ].copy()

    specification = ACCOUNT_MAP_15B1.get(cvm, {})

    equity_codes = specification.get("EQUITY_CODES", [])

    nci_codes = specification.get("NCI_CODES", [])

    total_equity_rows = bpp[

        bpp["CD_CONTA"].isin(equity_codes)

        &

        bpp["DESCRIPTION_NORMALIZED"].str.fullmatch(

            r"patrimonio liquido|"

            r"patrimonio liquido consolidado|"

            r"total do patrimonio liquido",

            na=False

        )

    ].copy()

    total_equity_rows, valid = (

        remove_account_conflicts_15B1(total_equity_rows)

    )

    if not valid or len(total_equity_rows) != 1:

        return np.nan, np.nan, np.nan, "BANK_EQUITY_NOT_RESOLVED"

    equity_row = total_equity_rows.iloc[0]

    total_equity = float(equity_row["VALUE_BRL"])

    assets, total_balance, balance_valid = (

        balance_sheet_15B1(frame)

    )

    # Reconcile the entire first-level liability/equity structure.
    # Bank account codes differ from industrial companies.

    top_level = bpp[

        bpp["CD_CONTA"].str.fullmatch(

            r"2\.\d{2}",

            na=False

        )

    ].copy()

    top_level, valid_top_level = (

        remove_account_conflicts_15B1(top_level)

    )

    hierarchy_valid = (

        valid_top_level

        and not top_level.empty

        and finite_15B1(total_balance)

        and np.isclose(

            top_level["VALUE_BRL"].sum(),

            total_balance,

            rtol=0.0001,

            atol=1000

        )

    )

    if not balance_valid or not hierarchy_valid:

        return (

            np.nan,
            total_equity,
            np.nan,
            "BANK_BALANCE_HIERARCHY_NOT_RECONCILED"

        )

    nci_rows = bpp[

        bpp["CD_CONTA"].isin(nci_codes)

        &

        bpp["DESCRIPTION_NORMALIZED"].str.contains(

            r"nao controlador",

            na=False

        )

    ].copy()

    nci_rows, nci_valid = (

        remove_account_conflicts_15B1(nci_rows)

    )

    if not nci_valid or len(nci_rows) != 1:

        return (

            np.nan,
            total_equity,
            np.nan,
            "BANK_NCI_NOT_RESOLVED"

        )

    nci_row = nci_rows.iloc[0]

    nci = float(nci_row["VALUE_BRL"])

    parent_equity = total_equity - nci

    if not positive_15B1(parent_equity):

        return (

            np.nan,
            total_equity,
            nci,
            "INVALID_PARENT_EQUITY"

        )

    audit_account_15B1(

        equity_row,
        ticker,
        period,
        "TOTAL_BANK_EQUITY",
        "ACCEPTED_BANK_EQUITY"

    )

    audit_account_15B1(

        nci_row,
        ticker,
        period,
        "NON_CONTROLLING_INTEREST",
        "ACCEPTED_BANK_NCI"

    )

    return (

        parent_equity,

        total_equity,

        nci,

        "CONSOLIDATED_EQUITY_MINUS_NCI"

    )


def resolve_bank_income_15B1(frame, ticker, cvm, period):

    dre = frame[

        frame["STATEMENT_TYPE"].eq("DRE")

    ].copy()

    codes = ACCOUNT_MAP_15B1.get(

        cvm, {}

    ).get("PARENT_INCOME_CODES", [])

    candidates = dre[

        dre["CD_CONTA"].isin(codes)

        &

        dre["DESCRIPTION_NORMALIZED"].str.contains(

            r"controladora",

            na=False

        )

        &

        ~dre["DESCRIPTION_NORMALIZED"].str.contains(

            r"nao controlador",

            na=False

        )

    ].copy()

    candidates, valid = (

        remove_account_conflicts_15B1(candidates)

    )

    if not valid or candidates.empty:

        return np.nan, "BANK_PARENT_INCOME_NOT_RESOLVED"

    reconciled_values = []

    for _, row in candidates.iterrows():

        parent_code = row["CD_CONTA"]

        total_code = parent_code.rsplit(".", 1)[0]

        nci_code = total_code + ".02"

        total_income = account_value_15B1(

            frame, "DRE", total_code

        )

        nci_income = account_value_15B1(

            frame, "DRE", nci_code

        )

        parent_income = float(row["VALUE_BRL"])

        if not all(

            finite_15B1(value)

            for value in [total_income, nci_income]

        ):

            continue

        if not np.isclose(

            parent_income + nci_income,

            total_income,

            rtol=0.0001,

            atol=1000

        ):

            continue

        reconciled_values.append(parent_income)

        audit_account_15B1(

            row,
            ticker,
            period,
            "BANK_PARENT_NET_INCOME",
            "ACCEPTED_INCOME_RECONCILIATION"

        )

    if not reconciled_values:

        return np.nan, "BANK_INCOME_IDENTITY_FAILED"

    if not np.allclose(

        reconciled_values,

        reconciled_values[0],

        rtol=0.0001,

        atol=1000

    ):

        return np.nan, "MULTIPLE_BANK_INCOME_VALUES"

    return (

        float(reconciled_values[0]),

        "PARENT_PLUS_NCI_EQUALS_CONSOLIDATED_INCOME"

    )


# =============================================================================
# 11. PERIOD SELECTION
# =============================================================================

def select_period_15B1(

    frame,
    document,
    reference,
    start,
    end

):

    selected = frame[

        frame["DOCUMENT_TYPE"].eq(document)

        &

        frame["DT_REFER"].eq(reference)

        &

        frame["DT_FIM_EXERC"].eq(end)

    ].copy()

    balance = selected["STATEMENT_TYPE"].isin(

        ["BPA", "BPP"]

    )

    selected = selected[

        balance

        |

        selected["DT_INI_EXERC"].eq(start)

    ].copy()

    return selected


# =============================================================================
# 12. PERIOD FUNDAMENTALS
# =============================================================================

def calculate_period_15B1(frame, ticker, cvm, period):

    result = {

        "TICKER": ticker,

        "CVM_KEY": cvm,

        "PERIOD": period,

        "ACCOUNTING_RECORDS": len(frame),

        "PUBLICATION_DATE": (

            frame["PUBLICATION_DATE"].max()

            if not frame.empty else pd.NaT

        )

    }

    assets, total_balance, balance_valid = (

        balance_sheet_15B1(frame)

    )

    result["TOTAL_ASSETS"] = assets

    result["BALANCE_VALID"] = balance_valid

    result["REVENUE"] = account_value_15B1(

        frame, "DRE", "3.01"

    )

    if ticker in BANKS_15B1:

        (

            result["PARENT_EQUITY"],

            result["TOTAL_EQUITY"],

            result["NON_CONTROLLING_INTEREST"],

            result["EQUITY_STATUS"]

        ) = resolve_bank_equity_15B1(

            frame, ticker, cvm, period

        )

        (

            result["PARENT_NET_INCOME"],

            result["INCOME_STATUS"]

        ) = resolve_bank_income_15B1(

            frame, ticker, cvm, period

        )

        return result

    standard_accounts = {

        "EBIT": ("DRE", "3.05"),

        "NET_INCOME": ("DRE", "3.11"),

        "TOTAL_EQUITY": ("BPP", "2.03"),

        "NON_CONTROLLING_INTEREST": ("BPP", "2.03.09"),

        "CASH": ("BPA", "1.01.01"),

        "RECEIVABLES": ("BPA", "1.01.03"),

        "INVENTORIES": ("BPA", "1.01.04"),

        "SUPPLIERS": ("BPP", "2.01.02"),

        "SHORT_DEBT": ("BPP", "2.01.04"),

        "LONG_DEBT": ("BPP", "2.02.01"),

        "FINANCIAL_EXPENSE": ("DRE", "3.06.02")

    }

    for metric, specification in standard_accounts.items():

        result[metric] = account_value_15B1(

            frame,

            specification[0],

            specification[1]

        )

    liabilities_current = account_value_15B1(

        frame, "BPP", "2.01"

    )

    liabilities_noncurrent = account_value_15B1(

        frame, "BPP", "2.02"

    )

    result["BALANCE_VALID"] = (

        balance_valid

        and

        all(

            finite_15B1(value)

            for value in [

                liabilities_current,

                liabilities_noncurrent,

                result["TOTAL_EQUITY"]

            ]

        )

        and

        np.isclose(

            assets,

            liabilities_current

            + liabilities_noncurrent

            + result["TOTAL_EQUITY"],

            rtol=0.0001,

            atol=1000

        )

    )

    result["DA"], result["DA_STATUS"] = (

        resolve_da_15B1(

            frame, ticker, cvm, period

        )

    )

    result["CAPEX"], result["CAPEX_STATUS"] = (

        resolve_capex_15B1(

            frame, ticker, cvm, period

        )

    )

    result["GROSS_DEBT"] = (

        result["SHORT_DEBT"] + result["LONG_DEBT"]

        if all(

            finite_15B1(result[key])

            for key in ["SHORT_DEBT", "LONG_DEBT"]

        )

        else np.nan

    )

    result["NET_DEBT"] = (

        result["GROSS_DEBT"] - result["CASH"]

        if all(

            finite_15B1(result[key])

            for key in ["GROSS_DEBT", "CASH"]

        )

        else np.nan

    )

    result["OPERATING_NWC"] = (

        result["RECEIVABLES"]

        + result["INVENTORIES"]

        - result["SUPPLIERS"]

        if all(

            finite_15B1(result[key])

            for key in [

                "RECEIVABLES",

                "INVENTORIES",

                "SUPPLIERS"

            ]

        )

        else np.nan

    )

    result["EBITDA"] = (

        result["EBIT"] + result["DA"]

        if all(

            finite_15B1(result[key])

            for key in ["EBIT", "DA"]

        )

        else np.nan

    )

    return result


# =============================================================================
# 13. ANNUAL AND LTM RECONSTRUCTION
# =============================================================================

FLOW_METRICS_15B1 = [

    "REVENUE",

    "EBIT",

    "NET_INCOME",

    "PARENT_NET_INCOME",

    "DA",

    "CAPEX",

    "FINANCIAL_EXPENSE"

]

STOCK_METRICS_15B1 = [

    "TOTAL_ASSETS",

    "TOTAL_EQUITY",

    "PARENT_EQUITY",

    "NON_CONTROLLING_INTEREST",

    "CASH",

    "GROSS_DEBT",

    "NET_DEBT",

    "OPERATING_NWC"

]

live_records_15B1 = []

for _, issuer_15B1 in df_15b1_original.iterrows():

    ticker_15B1 = issuer_15B1["TICKER"]

    cvm_15B1 = issuer_15B1["CVM_KEY"]

    cnpj_15B1 = issuer_15B1["CNPJ_KEY"]

    accounts_15B1 = df_15b1_accounts[

        df_15b1_accounts["CVM_KEY"].eq(cvm_15B1)

        &

        df_15b1_accounts["CNPJ_KEY"].eq(cnpj_15B1)

    ].copy()

    annual_start_15B1 = pd.Timestamp(

        f"{PRIOR_YEAR_15B1}-01-01"

    )

    annual_end_15B1 = pd.Timestamp(

        f"{PRIOR_YEAR_15B1}-12-31"

    )

    annual_frame_15B1 = select_period_15B1(

        accounts_15B1,

        "DFP",

        annual_end_15B1,

        annual_start_15B1,

        annual_end_15B1

    )

    annual_metrics_15B1 = calculate_period_15B1(

        annual_frame_15B1,

        ticker_15B1,

        cvm_15B1,

        "FY"

    )

    period_records_15B1.append(

        annual_metrics_15B1.copy()

    )

    itr_dates_15B1 = accounts_15B1.loc[

        accounts_15B1["DOCUMENT_TYPE"].eq("ITR")

        &

        accounts_15B1["DT_REFER"].dt.year.eq(

            CURRENT_YEAR_15B1

        ),

        "DT_REFER"

    ].dropna()

    latest_itr_15B1 = (

        itr_dates_15B1.max()

        if not itr_dates_15B1.empty

        else pd.NaT

    )

    record_15B1 = {

        "TICKER": ticker_15B1,

        "CVM_KEY": cvm_15B1,

        "CNPJ_KEY": cnpj_15B1,

        "ANNUAL_REFERENCE_DATE": annual_end_15B1,

        "LATEST_ITR_REFERENCE_DATE": latest_itr_15B1,

        "ANNUAL_PUBLICATION_DATE":

            annual_metrics_15B1["PUBLICATION_DATE"],

        "ANNUAL_BALANCE_VALID":

            annual_metrics_15B1["BALANCE_VALID"],

        "LATEST_BALANCE_VALID": False,

        "LATEST_PUBLICATION_DATE": pd.NaT,

        "LTM_REVENUE_GROWTH_PCT": np.nan,

        "FY_REVENUE_GROWTH_PCT": np.nan

    }

    for metric_15B1 in FLOW_METRICS_15B1 + STOCK_METRICS_15B1:

        record_15B1[f"FY_{metric_15B1}"] = (

            annual_metrics_15B1.get(

                metric_15B1, np.nan

            )

        )

        record_15B1[f"LTM_{metric_15B1}"] = np.nan

    # Annual comparative revenue from the same DFP filing.

    prior_annual_frame_15B1 = select_period_15B1(

        accounts_15B1,

        "DFP",

        annual_end_15B1,

        annual_start_15B1 - pd.DateOffset(years=1),

        annual_end_15B1 - pd.DateOffset(years=1)

    )

    prior_annual_revenue_15B1 = account_value_15B1(

        prior_annual_frame_15B1,

        "DRE",

        "3.01"

    )

    if (

        positive_15B1(

            annual_metrics_15B1.get("REVENUE")

        )

        and

        positive_15B1(prior_annual_revenue_15B1)

    ):

        record_15B1["FY_REVENUE_GROWTH_PCT"] = (

            annual_metrics_15B1["REVENUE"]

            / prior_annual_revenue_15B1

            - 1

        ) * 100

    if pd.notna(latest_itr_15B1):

        current_start_15B1 = pd.Timestamp(

            f"{CURRENT_YEAR_15B1}-01-01"

        )

        prior_end_15B1 = (

            latest_itr_15B1

            - pd.DateOffset(years=1)

        )

        current_frame_15B1 = select_period_15B1(

            accounts_15B1,

            "ITR",

            latest_itr_15B1,

            current_start_15B1,

            latest_itr_15B1

        )

        prior_frame_15B1 = select_period_15B1(

            accounts_15B1,

            "ITR",

            latest_itr_15B1,

            annual_start_15B1,

            prior_end_15B1

        )

        current_metrics_15B1 = calculate_period_15B1(

            current_frame_15B1,

            ticker_15B1,

            cvm_15B1,

            "CURRENT_YTD"

        )

        prior_metrics_15B1 = calculate_period_15B1(

            prior_frame_15B1,

            ticker_15B1,

            cvm_15B1,

            "COMPARATIVE_YTD"

        )

        period_records_15B1.extend([

            current_metrics_15B1.copy(),

            prior_metrics_15B1.copy()

        ])

        for metric_15B1 in FLOW_METRICS_15B1:

            values_15B1 = [

                annual_metrics_15B1.get(metric_15B1),

                current_metrics_15B1.get(metric_15B1),

                prior_metrics_15B1.get(metric_15B1)

            ]

            if all(

                finite_15B1(value)

                for value in values_15B1

            ):

                ltm_value_15B1 = (

                    values_15B1[0]

                    + values_15B1[1]

                    - values_15B1[2]

                )

                if (

                    metric_15B1 in ["DA", "CAPEX"]

                    and ltm_value_15B1 < 0

                ):

                    warnings_15B1.append({

                        "TICKER": ticker_15B1,

                        "METRIC": metric_15B1,

                        "WARNING": "NEGATIVE_LTM_VALUE"

                    })

                    continue

                record_15B1[

                    f"LTM_{metric_15B1}"

                ] = ltm_value_15B1

        for metric_15B1 in STOCK_METRICS_15B1:

            record_15B1[f"LTM_{metric_15B1}"] = (

                current_metrics_15B1.get(

                    metric_15B1,

                    np.nan

                )

            )

        record_15B1["LATEST_BALANCE_VALID"] = (

            current_metrics_15B1["BALANCE_VALID"]

        )

        record_15B1["LATEST_PUBLICATION_DATE"] = (

            current_metrics_15B1["PUBLICATION_DATE"]

        )

        if (

            positive_15B1(

                current_metrics_15B1.get("REVENUE")

            )

            and

            positive_15B1(

                prior_metrics_15B1.get("REVENUE")

            )

        ):

            record_15B1["LTM_REVENUE_GROWTH_PCT"] = (

                current_metrics_15B1["REVENUE"]

                / prior_metrics_15B1["REVENUE"]

                - 1

            ) * 100

    live_records_15B1.append(record_15B1)

    print(

        f"[RECONCILIATION] {ticker_15B1:12s} | "

        f"LTM D&A: {record_15B1['LTM_DA']:,.2f} | "

        f"LTM CAPEX: {record_15B1['LTM_CAPEX']:,.2f}"

    )

df_15b1_live_fundamentals = pd.DataFrame(

    live_records_15B1

)

df_15b1_period_metrics = pd.DataFrame(

    period_records_15B1

)


# =============================================================================
# 14. INTEGRATED FUNDAMENTAL BASIS
# =============================================================================

# Remove old FY/LTM columns before merging updated calculations.
# Preserve market data, beta, risk, and share structure.

replacement_columns_15B1 = [

    column

    for column in df_15b1_live_fundamentals.columns

    if column not in ["TICKER", "CVM_KEY", "CNPJ_KEY"]

]

df_15b1_fundamentals = df_15b1_original.drop(

    columns=replacement_columns_15B1,

    errors="ignore"

).merge(

    df_15b1_live_fundamentals.drop(

        columns=["CVM_KEY", "CNPJ_KEY"]

    ),

    on="TICKER",

    how="left",

    validate="one_to_one"

)

df_15b1_fundamentals["FUNDAMENTAL_BASIS"] = "UNAVAILABLE"

df_15b1_fundamentals["FUNDAMENTAL_COMPLETE"] = False

df_15b1_fundamentals["FUNDAMENTAL_REFERENCE_DATE"] = pd.NaT

df_15b1_fundamentals["FUNDAMENTAL_PUBLICATION_DATE"] = pd.NaT

df_15b1_fundamentals["MISSING_FUNDAMENTAL_FIELDS"] = ""

df_15b1_fundamentals["GROWTH_SOURCE"] = "UNAVAILABLE"

df_15b1_fundamentals["ACCOUNTING_RECONCILIATION_STATUS"] = (

    "UNAVAILABLE"

)

df_15b1_fundamentals["PARENT_EQUITY_RECONCILED"] = False

df_15b1_fundamentals["PARENT_INCOME_RECONCILED"] = False

df_15b1_fundamentals["CAPEX_COMPLETENESS_STATUS"] = (

    "UNAVAILABLE"

)

df_15b1_fundamentals["DA_COMPLETENESS_STATUS"] = (

    "UNAVAILABLE"

)

for index_15B1, row_15B1 in df_15b1_fundamentals.iterrows():

    ticker_15B1 = row_15B1["TICKER"]

    is_bank_15B1 = ticker_15B1 in BANKS_15B1

    required_metrics_15B1 = (

        [

            "PARENT_EQUITY",

            "PARENT_NET_INCOME"

        ]

        if is_bank_15B1

        else [

            "REVENUE",

            "EBIT",

            "DA",

            "CAPEX",

            "GROSS_DEBT",

            "NET_DEBT",

            "OPERATING_NWC"

        ]

    )

    selected_basis_15B1 = None

    missing_by_basis_15B1 = {}

    for basis_15B1 in ["LTM", "FY"]:

        missing_15B1 = [

            metric

            for metric in required_metrics_15B1

            if not finite_15B1(

                row_15B1.get(f"{basis_15B1}_{metric}")

            )

        ]

        balance_flag_15B1 = (

            "LATEST_BALANCE_VALID"

            if basis_15B1 == "LTM"

            else "ANNUAL_BALANCE_VALID"

        )

        if not bool(row_15B1.get(balance_flag_15B1, False)):

            missing_15B1.append("BALANCE_RECONCILIATION")

        if is_bank_15B1:

            if not positive_15B1(

                row_15B1.get(f"{basis_15B1}_PARENT_EQUITY")

            ):

                missing_15B1.append("POSITIVE_PARENT_EQUITY")

        else:

            if not positive_15B1(

                row_15B1.get(f"{basis_15B1}_REVENUE")

            ):

                missing_15B1.append("POSITIVE_REVENUE")

            if not finite_15B1(

                row_15B1.get(

                    f"{basis_15B1}_REVENUE_GROWTH_PCT"

                )

            ):

                missing_15B1.append("REVENUE_GROWTH")

            for metric in ["DA", "CAPEX", "GROSS_DEBT"]:

                value = number_15B1(

                    row_15B1.get(f"{basis_15B1}_{metric}")

                )

                if np.isfinite(value) and value < 0:

                    missing_15B1.append(

                        f"NON_NEGATIVE_{metric}"

                    )

        missing_by_basis_15B1[basis_15B1] = sorted(

            set(missing_15B1)

        )

        if not missing_15B1:

            selected_basis_15B1 = basis_15B1

            break

    if selected_basis_15B1 is None:

        df_15b1_fundamentals.loc[

            index_15B1,

            "MISSING_FUNDAMENTAL_FIELDS"

        ] = (

            "LTM: "

            + ", ".join(

                missing_by_basis_15B1.get("LTM", [])

            )

            + " | FY: "

            + ", ".join(

                missing_by_basis_15B1.get("FY", [])

            )

        )

        continue

    destination_metrics_15B1 = (

        {

            "PARENT_EQUITY": "TOTAL_EQUITY",

            "PARENT_NET_INCOME": "NET_INCOME"

        }

        if is_bank_15B1

        else {

            metric: metric

            for metric in required_metrics_15B1

        }

    )

    if not is_bank_15B1:

        destination_metrics_15B1.update({

            "NET_INCOME": "NET_INCOME",

            "TOTAL_EQUITY": "TOTAL_EQUITY",

            "TOTAL_ASSETS": "TOTAL_ASSETS",

            "CASH": "CASH",

            "NON_CONTROLLING_INTEREST":

                "NON_CONTROLLING_INTEREST",

            "FINANCIAL_EXPENSE": "FINANCIAL_EXPENSE"

        })

    for source_metric, destination_metric in (

        destination_metrics_15B1.items()

    ):

        value_15B1 = row_15B1.get(

            f"{selected_basis_15B1}_{source_metric}",

            np.nan

        )

        previous_15B1 = number_15B1(

            row_15B1.get(destination_metric)

        )

        df_15b1_fundamentals.loc[

            index_15B1,

            destination_metric

        ] = value_15B1

        recovery_records_15B1.append({

            "TICKER": ticker_15B1,

            "METRIC": destination_metric,

            "PREVIOUS_VALUE": previous_15B1,

            "RECONCILED_VALUE": value_15B1,

            "BASIS": selected_basis_15B1,

            "SOURCE": "CVM",

            "RECOVERY_STATUS": (

                "RECOVERED"

                if not finite_15B1(previous_15B1)

                and finite_15B1(value_15B1)

                else "RECONCILED"

            )

        })

    df_15b1_fundamentals.loc[

        index_15B1,

        "FUNDAMENTAL_BASIS"

    ] = selected_basis_15B1

    df_15b1_fundamentals.loc[

        index_15B1,

        "FUNDAMENTAL_COMPLETE"

    ] = True

    df_15b1_fundamentals.loc[

        index_15B1,

        "ACCOUNTING_RECONCILIATION_STATUS"

    ] = "COHERENT_ACCOUNTING_BASIS"

    df_15b1_fundamentals.loc[

        index_15B1,

        "FUNDAMENTAL_REFERENCE_DATE"

    ] = (

        row_15B1["LATEST_ITR_REFERENCE_DATE"]

        if selected_basis_15B1 == "LTM"

        else row_15B1["ANNUAL_REFERENCE_DATE"]

    )

    df_15b1_fundamentals.loc[

        index_15B1,

        "FUNDAMENTAL_PUBLICATION_DATE"

    ] = (

        row_15B1["LATEST_PUBLICATION_DATE"]

        if selected_basis_15B1 == "LTM"

        else row_15B1["ANNUAL_PUBLICATION_DATE"]

    )

    if is_bank_15B1:

        df_15b1_fundamentals.loc[

            index_15B1,

            "PARENT_EQUITY_RECONCILED"

        ] = True

        df_15b1_fundamentals.loc[

            index_15B1,

            "PARENT_INCOME_RECONCILED"

        ] = True

    else:

        df_15b1_fundamentals.loc[

            index_15B1,

            "DA_COMPLETENESS_STATUS"

        ] = "RECONCILED_ACCOUNTING_COMPONENTS"

        df_15b1_fundamentals.loc[

            index_15B1,

            "CAPEX_COMPLETENESS_STATUS"

        ] = "RECONCILED_ACCOUNTING_COMPONENTS"

        growth_15B1 = row_15B1.get(

            f"{selected_basis_15B1}_REVENUE_GROWTH_PCT"

        )

        df_15b1_fundamentals.loc[

            index_15B1,

            "REVENUE_GROWTH_PCT"

        ] = growth_15B1

        df_15b1_fundamentals.loc[

            index_15B1,

            "GROWTH_SOURCE"

        ] = (

            "COMPARABLE_YTD_GROWTH"

            if selected_basis_15B1 == "LTM"

            else "COMPARABLE_ANNUAL_GROWTH"

        )


# =============================================================================
# 15. UPDATED FINANCIAL KPIS
# =============================================================================

for column_15B1 in [

    "EBITDA_RECONCILED",

    "EBIT_MARGIN_RECONCILED_PCT",

    "EBITDA_MARGIN_RECONCILED_PCT",

    "CAPEX_REVENUE_RECONCILED_PCT",

    "DA_REVENUE_RECONCILED_PCT",

    "NET_DEBT_EBITDA_RECONCILED",

    "ROE_CLOSING_EQUITY_PROXY_PCT",

    "ROIC_RECONCILED_PROXY_PCT",

    "NOPAT_RECONCILED"

]:

    df_15b1_fundamentals[column_15B1] = np.nan

for index_15B1, row_15B1 in df_15b1_fundamentals.iterrows():

    if not bool(row_15B1["FUNDAMENTAL_COMPLETE"]):

        continue

    ticker_15B1 = row_15B1["TICKER"]

    if ticker_15B1 in BANKS_15B1:

        if positive_15B1(row_15B1.get("TOTAL_EQUITY")):

            df_15b1_fundamentals.loc[

                index_15B1,

                "ROE_CLOSING_EQUITY_PROXY_PCT"

            ] = (

                row_15B1["NET_INCOME"]

                / row_15B1["TOTAL_EQUITY"]

            ) * 100

        continue

    revenue_15B1 = number_15B1(row_15B1.get("REVENUE"))

    ebit_15B1 = number_15B1(row_15B1.get("EBIT"))

    da_15B1 = number_15B1(row_15B1.get("DA"))

    capex_15B1 = number_15B1(row_15B1.get("CAPEX"))

    net_debt_15B1 = number_15B1(row_15B1.get("NET_DEBT"))

    equity_15B1 = number_15B1(row_15B1.get("TOTAL_EQUITY"))

    ebitda_15B1 = ebit_15B1 + da_15B1

    nopat_15B1 = (

        ebit_15B1

        - max(ebit_15B1, 0) * TAX_RATE_15B1

    )

    invested_capital_15B1 = (

        equity_15B1 + net_debt_15B1

    )

    df_15b1_fundamentals.loc[

        index_15B1,

        "EBITDA_RECONCILED"

    ] = ebitda_15B1

    df_15b1_fundamentals.loc[

        index_15B1,

        "NOPAT_RECONCILED"

    ] = nopat_15B1

    if revenue_15B1 > 0:

        df_15b1_fundamentals.loc[

            index_15B1,

            "EBIT_MARGIN_RECONCILED_PCT"

        ] = ebit_15B1 / revenue_15B1 * 100

        df_15b1_fundamentals.loc[

            index_15B1,

            "EBITDA_MARGIN_RECONCILED_PCT"

        ] = ebitda_15B1 / revenue_15B1 * 100

        df_15b1_fundamentals.loc[

            index_15B1,

            "CAPEX_REVENUE_RECONCILED_PCT"

        ] = capex_15B1 / revenue_15B1 * 100

        df_15b1_fundamentals.loc[

            index_15B1,

            "DA_REVENUE_RECONCILED_PCT"

        ] = da_15B1 / revenue_15B1 * 100

    if ebitda_15B1 > 0:

        df_15b1_fundamentals.loc[

            index_15B1,

            "NET_DEBT_EBITDA_RECONCILED"

        ] = net_debt_15B1 / ebitda_15B1

    if invested_capital_15B1 > 0:

        df_15b1_fundamentals.loc[

            index_15B1,

            "ROIC_RECONCILED_PROXY_PCT"

        ] = nopat_15B1 / invested_capital_15B1 * 100


# =============================================================================
# 16. SHARE STRUCTURE AND VALUATION GOVERNANCE
# =============================================================================

# This script does not independently verify share quantity units
# or economic rights between ordinary and preferred shares.

df_15b1_fundamentals[

    "SHARE_UNIT_OFFICIALLY_VERIFIED_15B1"

] = False

df_15b1_fundamentals[

    "SHARE_RIGHTS_OFFICIALLY_VERIFIED_15B1"

] = False

df_15b1_fundamentals["MARKET_CAP_VALIDATED_15B1"] = False

df_15b1_fundamentals["PRODUCTION_READY_15B1"] = False

df_15b1_fundamentals["POINT_IN_TIME_ML_READY_15B1"] = False

# Localiza requires additional fleet CAPEX analysis.
# Vale, Tupy and B3 may require separate intangible CAPEX evidence.

SPECIAL_REVIEW_15B1 = {

    "RENT3.SA":

        "Fleet CAPEX and vehicle sales classification require review.",

    "VALE3.SA":

        "Intangible CAPEX completeness requires additional evidence.",

    "TUPY3.SA":

        "Separate intangible amortization and CAPEX require review.",

    "B3SA3.SA":

        "Intangible investment completeness requires additional evidence."

}

df_15b1_fundamentals["SECTOR_SPECIFIC_REVIEW"] = (

    df_15b1_fundamentals["TICKER"]

    .map(SPECIAL_REVIEW_15B1)

    .fillna("")

)

# Localiza's other fixed-asset purchases must not be interpreted
# as total fleet and corporate CAPEX.

localiza_mask_15B1 = (

    df_15b1_fundamentals["TICKER"].eq("RENT3.SA")

    &

    df_15b1_fundamentals["FUNDAMENTAL_COMPLETE"]

)

df_15b1_fundamentals.loc[

    localiza_mask_15B1,

    "FUNDAMENTAL_COMPLETE"

] = False

df_15b1_fundamentals.loc[

    localiza_mask_15B1,

    "FUNDAMENTAL_BASIS"

] = "UNAVAILABLE"

df_15b1_fundamentals.loc[

    localiza_mask_15B1,

    "MISSING_FUNDAMENTAL_FIELDS"

] = "FLEET_CAPEX_COMPLETENESS_REVIEW"

df_15b1_fundamentals.loc[

    localiza_mask_15B1,

    "CAPEX_COMPLETENESS_STATUS"

] = "FLEET_CAPEX_REVIEW_REQUIRED"

df_15b1_fundamentals.loc[

    localiza_mask_15B1,

    "ACCOUNTING_RECONCILIATION_STATUS"

] = "SECTOR_SPECIFIC_REVIEW_REQUIRED"


# =============================================================================
# 17. ACCOUNTING AUDIT TABLES
# =============================================================================

df_15b1_account_audit = pd.DataFrame(

    audit_records_15B1,

    columns=[

        "TICKER",

        "CVM_KEY",

        "PERIOD",

        "METRIC",

        "DOCUMENT_TYPE",

        "STATEMENT_TYPE",

        "REFERENCE_DATE",

        "PERIOD_START",

        "PERIOD_END",

        "PUBLICATION_DATE",

        "REPORT_VERSION",

        "ACCOUNT_CODE",

        "ACCOUNT_DESCRIPTION",

        "VALUE_BRL",

        "SOURCE_URL",

        "SOURCE_FILE",

        "STATUS"

    ]

)

df_15b1_recovery_audit = pd.DataFrame(

    recovery_records_15B1,

    columns=[

        "TICKER",

        "METRIC",

        "PREVIOUS_VALUE",

        "RECONCILED_VALUE",

        "BASIS",

        "SOURCE",

        "RECOVERY_STATUS"

    ]

)

df_15b1_warnings = pd.DataFrame(

    warnings_15B1,

    columns=["TICKER", "METRIC", "WARNING"]

)

df_15b1_coverage = df_15b1_fundamentals[

    [

        "TICKER",

        "FUNDAMENTAL_BASIS",

        "FUNDAMENTAL_COMPLETE",

        "FUNDAMENTAL_REFERENCE_DATE",

        "MISSING_FUNDAMENTAL_FIELDS",

        "DA_COMPLETENESS_STATUS",

        "CAPEX_COMPLETENESS_STATUS",

        "PARENT_EQUITY_RECONCILED",

        "PARENT_INCOME_RECONCILED",

        "SECTOR_SPECIFIC_REVIEW"

    ]

].copy()

df_15b1_remaining_exclusions = df_15b1_coverage[

    ~df_15b1_coverage["FUNDAMENTAL_COMPLETE"]

].copy()


# =============================================================================
# 18. BEFORE AND AFTER COVERAGE
# =============================================================================

df_15b1_comparison = df_15b1_original[

    [

        "TICKER",

        "FUNDAMENTAL_BASIS",

        "FUNDAMENTAL_COMPLETE"

    ]

].rename(columns={

    "FUNDAMENTAL_BASIS": "BASIS_BEFORE",

    "FUNDAMENTAL_COMPLETE": "COMPLETE_BEFORE"

}).merge(

    df_15b1_fundamentals[

        [

            "TICKER",

            "FUNDAMENTAL_BASIS",

            "FUNDAMENTAL_COMPLETE"

        ]

    ].rename(columns={

        "FUNDAMENTAL_BASIS": "BASIS_AFTER",

        "FUNDAMENTAL_COMPLETE": "COMPLETE_AFTER"

    }),

    on="TICKER",

    how="outer",

    validate="one_to_one"

)

df_15b1_comparison["TRANSITION"] = np.select(

    [

        ~df_15b1_comparison["COMPLETE_BEFORE"]

        &

        df_15b1_comparison["COMPLETE_AFTER"],

        df_15b1_comparison["COMPLETE_BEFORE"]

        &

        df_15b1_comparison["COMPLETE_AFTER"],

        df_15b1_comparison["COMPLETE_BEFORE"]

        &

        ~df_15b1_comparison["COMPLETE_AFTER"]

    ],

    [

        "RECOVERED",

        "PRESERVED",

        "REMOVED_AFTER_RECONCILIATION"

    ],

    default="STILL_UNAVAILABLE"

)

metric_coverage_records_15B1 = []

for basis_15B1 in ["FY", "LTM"]:

    for metric_15B1 in [

        "REVENUE",

        "EBIT",

        "DA",

        "CAPEX",

        "GROSS_DEBT",

        "NET_DEBT",

        "OPERATING_NWC",

        "PARENT_EQUITY",

        "PARENT_NET_INCOME"

    ]:

        column_15B1 = f"{basis_15B1}_{metric_15B1}"

        is_bank_metric_15B1 = metric_15B1 in [

            "PARENT_EQUITY",

            "PARENT_NET_INCOME"

        ]

        population_15B1 = df_15b1_fundamentals[

            df_15b1_fundamentals["TICKER"].isin(BANKS_15B1)

            if is_bank_metric_15B1

            else

            ~df_15b1_fundamentals["TICKER"].isin(BANKS_15B1)

        ]

        available_15B1 = (

            pd.to_numeric(

                population_15B1[column_15B1],

                errors="coerce"

            ).notna().sum()

        )

        denominator_15B1 = len(population_15B1)

        metric_coverage_records_15B1.append({

            "BASIS": basis_15B1,

            "METRIC": metric_15B1,

            "AVAILABLE": available_15B1,

            "POPULATION": denominator_15B1,

            "COVERAGE_PCT": (

                available_15B1 / denominator_15B1 * 100

                if denominator_15B1 else np.nan

            )

        })

df_15b1_metric_coverage = pd.DataFrame(

    metric_coverage_records_15B1

)


# =============================================================================
# 19. VALIDATION
# =============================================================================

complete_15B1 = df_15b1_fundamentals[

    df_15b1_fundamentals["FUNDAMENTAL_COMPLETE"]

].copy()

complete_corporate_15B1 = complete_15B1[

    ~complete_15B1["TICKER"].isin(BANKS_15B1)

]

complete_banks_15B1 = complete_15B1[

    complete_15B1["TICKER"].isin(BANKS_15B1)

]

validate_15B1(

    "Original investment universe preserved",

    len(df_15b1_fundamentals) == len(df_15b1_original)

)

validate_15B1(

    "Unique investment tickers",

    df_15b1_fundamentals["TICKER"].is_unique

)

validate_15B1(

    "Original ticker set preserved",

    set(df_15b1_fundamentals["TICKER"])

    == set(df_15b1_original["TICKER"])

)

validate_15B1(

    "Publication cutoff respected",

    df_15b1_accounts["PUBLICATION_DATE"].le(

        AS_OF_DATE_15B1

    ).all()

)

validate_15B1(

    "No negative accepted D&A",

    complete_corporate_15B1["DA"].ge(0).all()

)

validate_15B1(

    "No negative accepted CAPEX",

    complete_corporate_15B1["CAPEX"].ge(0).all()

)

validate_15B1(

    "Positive accepted corporate revenue",

    complete_corporate_15B1["REVENUE"].gt(0).all()

)

validate_15B1(

    "Positive accepted bank parent equity",

    complete_banks_15B1["TOTAL_EQUITY"].gt(0).all()

)

validate_15B1(

    "Accepted bank equity reconciled",

    complete_banks_15B1["PARENT_EQUITY_RECONCILED"].all()

)

validate_15B1(

    "Accepted bank net income reconciled",

    complete_banks_15B1["PARENT_INCOME_RECONCILED"].all()

)

validate_15B1(

    "Accepted fundamentals have coherent basis",

    complete_15B1["FUNDAMENTAL_BASIS"].isin(

        ["FY", "LTM"]

    ).all()

)

validate_15B1(

    "Accepted fundamentals have publication date",

    complete_15B1["FUNDAMENTAL_PUBLICATION_DATE"].notna().all()

)

validate_15B1(

    "Accepted fundamentals respect publication cutoff",

    complete_15B1["FUNDAMENTAL_PUBLICATION_DATE"].le(

        AS_OF_DATE_15B1

    ).all()

)

validate_15B1(

    "No unsupported share-unit verification",

    not df_15b1_fundamentals[

        "SHARE_UNIT_OFFICIALLY_VERIFIED_15B1"

    ].any()

)

validate_15B1(

    "No production valuation approval",

    not df_15b1_fundamentals[

        "PRODUCTION_READY_15B1"

    ].any()

)

df_15b1_validation = pd.DataFrame(

    validation_records_15B1

)

validation_failures_15B1 = int(

    df_15b1_validation["STATUS"].eq("FAILED").sum()

)


# =============================================================================
# 20. EXECUTIVE PLOTS
# =============================================================================

before_15B1 = int(

    df_15b1_comparison["COMPLETE_BEFORE"].sum()

)

after_15B1 = int(

    df_15b1_comparison["COMPLETE_AFTER"].sum()

)

# Plot 348 - Coverage comparison.

fig, ax = plt.subplots(figsize=(10, 6))

bars_15B1 = ax.bar(

    ["Script 15B", "Script 15B1"],

    [before_15B1, after_15B1],

    color=["#8796A8", "#16876B"]

)

ax.bar_label(bars_15B1)

ax.set_ylim(

    0,

    len(df_15b1_fundamentals) + 2

)

ax.set_title("Fundamental Accounting Coverage Improvement")

ax.set_ylabel("Companies with Complete Accounting Basis")

ax.grid(axis="y", alpha=0.25)

finish_plot_15B1(

    fig,

    "348_fundamental_accounting_coverage_improvement.png"

)


# Plot 349 - Fundamental availability matrix.

matrix_columns_15B1 = [

    "LTM_REVENUE",

    "LTM_EBIT",

    "LTM_DA",

    "LTM_CAPEX",

    "LTM_GROSS_DEBT",

    "LTM_NET_DEBT",

    "LTM_OPERATING_NWC",

    "LTM_PARENT_EQUITY",

    "LTM_PARENT_NET_INCOME"

]

matrix_15B1 = (

    df_15b1_fundamentals

    .set_index("TICKER")[matrix_columns_15B1]

    .notna()

    .astype(float)

)

for ticker_15B1 in matrix_15B1.index:

    if ticker_15B1 in BANKS_15B1:

        matrix_15B1.loc[

            ticker_15B1,

            matrix_columns_15B1[:7]

        ] = np.nan

    else:

        matrix_15B1.loc[

            ticker_15B1,

            matrix_columns_15B1[7:]

        ] = np.nan

from matplotlib.colors import ListedColormap

cmap_15B1 = ListedColormap(

    ["#B83D46", "#16876B"]

)

cmap_15B1.set_bad("#D9DDE2")

fig, ax = plt.subplots(figsize=(14, 10))

ax.imshow(

    np.ma.masked_invalid(matrix_15B1.to_numpy()),

    cmap=cmap_15B1,

    vmin=0,

    vmax=1,

    aspect="auto"

)

ax.set_yticks(

    np.arange(len(matrix_15B1.index))

)

ax.set_yticklabels(matrix_15B1.index)

ax.set_xticks(

    np.arange(len(matrix_15B1.columns))

)

ax.set_xticklabels(

    [

        column.replace("LTM_", "").replace("_", " ")

        for column in matrix_15B1.columns

    ],

    rotation=45,

    ha="right"

)

for row_position in range(len(matrix_15B1.index)):

    for column_position in range(len(matrix_15B1.columns)):

        value = matrix_15B1.iloc[

            row_position,

            column_position

        ]

        label = (

            "N/A"

            if pd.isna(value)

            else "OK" if value == 1 else "MISS"

        )

        ax.text(

            column_position,

            row_position,

            label,

            ha="center",

            va="center",

            fontsize=8,

            color="black" if pd.isna(value) else "white"

        )

ax.set_title("LTM Fundamental Data Availability Matrix")

finish_plot_15B1(

    fig,

    "349_ltm_fundamental_data_availability_matrix.png"

)


# Plot 350 - Company accounting basis.

basis_chart_15B1 = (

    df_15b1_fundamentals[

        ["TICKER", "FUNDAMENTAL_BASIS"]

    ].copy()

)

basis_chart_15B1["VALUE"] = 1

basis_chart_15B1["COLOR"] = (

    basis_chart_15B1["FUNDAMENTAL_BASIS"].map({

        "LTM": "#16876B",

        "FY": "#3268A8",

        "UNAVAILABLE": "#B83D46"

    })

)

fig, ax = plt.subplots(figsize=(12, 9))

ax.barh(

    basis_chart_15B1["TICKER"],

    basis_chart_15B1["VALUE"],

    color=basis_chart_15B1["COLOR"]

)

for position, (_, row) in enumerate(

    basis_chart_15B1.iterrows()

):

    ax.text(

        0.5,

        position,

        row["FUNDAMENTAL_BASIS"],

        ha="center",

        va="center",

        color="white",

        fontweight="bold"

    )

ax.set_xlim(0, 1)

ax.set_xticks([])

ax.invert_yaxis()

ax.set_title("Company Fundamental Accounting Basis")

finish_plot_15B1(

    fig,

    "350_company_fundamental_accounting_basis.png"

)


# =============================================================================
# 21. SAVE OUTPUTS
# =============================================================================

reports_15B1 = {

    "15B1_company_account_mapping.csv":

        df_15b1_account_mapping,

    "15B1_accounting_period_metrics.csv":

        df_15b1_period_metrics,

    "15B1_live_fundamentals.csv":

        df_15b1_live_fundamentals,

    "15B1_integrated_fundamentals.csv":

        df_15b1_fundamentals,

    "15B1_accounting_source_audit.csv":

        df_15b1_account_audit,

    "15B1_fundamental_recovery_audit.csv":

        df_15b1_recovery_audit,

    "15B1_company_coverage.csv":

        df_15b1_coverage,

    "15B1_remaining_exclusions.csv":

        df_15b1_remaining_exclusions,

    "15B1_before_after_comparison.csv":

        df_15b1_comparison,

    "15B1_metric_coverage.csv":

        df_15b1_metric_coverage,

    "15B1_validation.csv":

        df_15b1_validation,

    "15B1_warnings.csv":

        df_15b1_warnings

}

for filename_15B1, frame_15B1 in reports_15B1.items():

    save_report_15B1(

        frame_15B1,

        filename_15B1

    )


# =============================================================================
# 22. PUBLISH RECONCILED INTERFACE TO SCRIPT 15C
# =============================================================================

published_15B1 = False

if (

    PUBLISH_TO_15C_15B1

    and validation_failures_15B1 == 0

    and shell_15B1 is not None

):

    # Preserve the original Script 15B interface before replacing
    # it with the reconciled fundamental panel.

    if "df_15b_fundamentals_before_15b1" not in shell_15B1.user_ns:

        shell_15B1.user_ns[

            "df_15b_fundamentals_before_15b1"

        ] = df_15b1_original.copy(deep=True)

    if "df_15b_validation_before_15b1" not in shell_15B1.user_ns:

        shell_15B1.user_ns[

            "df_15b_validation_before_15b1"

        ] = namespace_15B1[

            "df_15b_validation"

        ].copy(deep=True)

    shell_15B1.user_ns["df_15b_fundamentals"] = (

        df_15b1_fundamentals.copy(deep=True)

    )

    shell_15B1.user_ns["df_15b_validation"] = (

        df_15b1_validation.copy(deep=True)

    )

    published_15B1 = True

if shell_15B1 is not None:

    shell_15B1.user_ns.update({

        name: value

        for name, value in list(globals().items())

        if name.startswith("df_15b1_")

    })


# =============================================================================
# 23. FINAL EXECUTION STATUS
# =============================================================================

print("\n" + "=" * 100)
print("RECONCILED COMPANY FUNDAMENTALS")
print("=" * 100)

display_columns_15B1 = [

    "TICKER",

    "FUNDAMENTAL_BASIS",

    "FUNDAMENTAL_COMPLETE",

    "LTM_REVENUE",

    "LTM_DA",

    "LTM_CAPEX",

    "LTM_PARENT_EQUITY",

    "LTM_PARENT_NET_INCOME"

]

print(

    df_15b1_fundamentals[

        display_columns_15B1

    ].round(2).to_string(index=False)

)

print("\n" + "=" * 100)
print("ACCOUNTING COVERAGE TRANSITIONS")
print("=" * 100)

print(

    df_15b1_comparison.to_string(index=False)

)

print("\n" + "=" * 100)
print("REMAINING FUNDAMENTAL EXCLUSIONS")
print("=" * 100)

if not df_15b1_remaining_exclusions.empty:

    print(

        df_15b1_remaining_exclusions[

            [

                "TICKER",

                "MISSING_FUNDAMENTAL_FIELDS"

            ]

        ].to_string(index=False)

    )

else:

    print("No remaining fundamental exclusions.")

print("\n" + "=" * 100)
print("VALIDATION RESULTS")
print("=" * 100)

print(df_15b1_validation.to_string(index=False))

print("\n" + "=" * 100)
print("FINAL EXECUTION STATUS - SCRIPT 15B1")
print("=" * 100)

print(

    "Investment companies:",

    len(df_15b1_fundamentals)

)

print(

    "Accounting records reused:",

    len(df_15b1_accounts)

)

print(

    "Company-specific account mappings:",

    len(df_15b1_account_mapping)

)

print(

    "Accounting periods processed:",

    len(df_15b1_period_metrics)

)

print(

    "Accounting audit records:",

    len(df_15b1_account_audit)

)

print(

    "Fundamental recovery records:",

    len(df_15b1_recovery_audit)

)

print("Complete companies before:", before_15B1)

print("Complete companies after:", after_15B1)

print(

    "Net coverage improvement:",

    after_15B1 - before_15B1

)

print(

    "Complete LTM companies:",

    df_15b1_fundamentals[

        "FUNDAMENTAL_BASIS"

    ].eq("LTM").sum()

)

print(

    "Complete annual companies:",

    df_15b1_fundamentals[

        "FUNDAMENTAL_BASIS"

    ].eq("FY").sum()

)

print(

    "Complete banking companies:",

    len(complete_banks_15B1)

)

print(

    "Remaining exclusions:",

    len(df_15b1_remaining_exclusions)

)

print(

    "Validation checks:",

    len(df_15b1_validation)

)

print(

    "Validation failures:",

    validation_failures_15B1

)

print("Warnings:", len(df_15b1_warnings))

print("Generated plots:", len(generated_plots_15B1))

print("Reports saved:", len(saved_reports_15B1))

print("Save outputs:", SAVE_OUTPUTS_15B1)

print("External downloads: NO")

print("Dependency installation: NO")

print("Previous script files modified: NO")

print("Official share units verified: NO")

print("Official share economic rights verified: NO")

print("Production valuation approved: NO")

print(

    "Reconciled interface published to Script 15C:",

    "YES" if published_15B1 else "NO"

)

print(

    "Execution time:",

    round(time.time() - START_TIME_15B1, 2),

    "seconds"

)

print("=" * 100)

if validation_failures_15B1 == 0:

    print("STATUS: ACCOUNTING RECONCILIATION COMPLETED")

else:

    print("STATUS: ACCOUNTING VALIDATION FAILED")

print("=" * 100)