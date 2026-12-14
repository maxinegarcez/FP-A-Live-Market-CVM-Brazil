# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:25:26 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL

SCRIPT 06A
FINANCIAL KPI ENRICHMENT
AND ACCOUNTING VALIDATION

Objectives:
    Depreciation and amortization validation
    EBITDA calculation
    CAPEX identification
    Free cash flow calculation
    Financial leverage enrichment
    Interest expense identification
    Preliminary FCFF scenario
    Accounting hierarchy validation

Methodology:
    Annual consolidated DFP statements
    Conservative semantic account screening
    No missing value imputation
    No hierarchical double counting
    No additional API requests
    No modification of original source datasets
    No modification of previous scripts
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

execution_start = time.perf_counter()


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

TOP_COMPANIES = 15

TAX_RATE_SCENARIO = 0.34

MINIMUM_CORRELATION_OBSERVATIONS = 20

ACCOUNTING_TOLERANCE = 0.01

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 06A - FINANCIAL KPI ENRICHMENT")
print("=" * 90)

print(f"Execution date : {datetime.now()}")
print(f"Save outputs   : {SAVE_OUTPUTS}")
print("API requests   : DISABLED")
print("Source changes : DISABLED")
print("Financial scope: ANNUAL DFP")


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

def resolve_enrichment_source(name):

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


required_source_names = [

    "df_kpi_corporate",

    "df_kpi_banking",

    "df_kpi_annual_source",

    "df_kpi_depreciation_candidates",

    "df_kpi_capex_candidates",

    "df_financial_valid",

    "df_kpi_cash_accounts",

    "df_cash_flow_validation"
]

enrichment_sources = {

    name: resolve_enrichment_source(name)

    for name in required_source_names
}

missing_sources = [

    name

    for name, value in enrichment_sources.items()

    if not isinstance(value, pd.DataFrame)
]

if missing_sources:

    raise RuntimeError(

        f"Required Script 05/06 objects unavailable: "
        f"{missing_sources}. "

        "Use the existing IPython console. "
        "No extraction was performed."
    )

print("\nSOURCE DATA VALIDATION")

for name, value in enrichment_sources.items():

    print(
        f"[OK] {name}: {value.shape}"
    )


# ============================================================
# 05. SOURCE REFERENCES
# ============================================================

source_corporate = enrichment_sources[
    "df_kpi_corporate"
]

source_banking = enrichment_sources[
    "df_kpi_banking"
]

source_annual = enrichment_sources[
    "df_kpi_annual_source"
]

source_depreciation = enrichment_sources[
    "df_kpi_depreciation_candidates"
]

source_capex = enrichment_sources[
    "df_kpi_capex_candidates"
]

source_valid = enrichment_sources[
    "df_financial_valid"
]

source_cash_accounts = enrichment_sources[
    "df_kpi_cash_accounts"
]

source_cash_validation = enrichment_sources[
    "df_cash_flow_validation"
]

source_shapes_before = {

    name: value.shape

    for name, value in enrichment_sources.items()
}

df_kpi_enriched = source_corporate.copy(
    deep=True
)

df_kpi_banking_enriched = source_banking.copy(
    deep=True
)


# ============================================================
# 06. SCHEMA VALIDATION
# ============================================================

filing_keys_06a = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "REFERENCE_DATE",

    "PERIOD_END",

    "REPORT_VERSION"
]

required_corporate_columns = set(

    filing_keys_06a

    + [

        "COMPANY_NAME",

        "CVM_SECTOR",

        "REVENUE",

        "EBIT",

        "NET_INCOME",

        "NET_DEBT",

        "GROSS_DEBT",

        "FINANCIAL_EXPENSES",

        "VALIDATED_OPERATING_CASH_FLOW",

        "CASH_FLOW_APPROVED",

        "BALANCE_APPROVED"
    ]
)

required_account_columns = set(

    filing_keys_06a

    + [

        "STATEMENT_TYPE",

        "ACCOUNT_CODE",

        "ACCOUNT_DESCRIPTION",

        "VALUE_BRL"
    ]
)

schema_checks = [

    (
        "Corporate KPI panel",
        df_kpi_enriched,
        required_corporate_columns
    ),

    (
        "Annual accounting source",
        source_annual,
        required_account_columns
    ),

    (
        "Depreciation candidates",
        source_depreciation,
        required_account_columns
    ),

    (
        "CAPEX candidates",
        source_capex,
        required_account_columns
    ),

    (
        "Selected cash flow accounts",
        source_cash_accounts,
        set(
            filing_keys_06a
            + ["STATEMENT_TYPE"]
        )
    ),

    (
        "Valid financial records",
        source_valid,
        required_account_columns
        | {
            "DOCUMENT_TYPE",
            "PERIOD_TYPE",
            "IS_COMPARATIVE_EXERCISE"
        }
    )
]

for name, dataframe, required in schema_checks:

    missing = required - set(
        dataframe.columns
    )

    if missing:

        raise RuntimeError(

            f"{name}: missing columns "
            f"{sorted(missing)}"
        )

if df_kpi_enriched.empty:

    raise RuntimeError(
        "Corporate KPI source is empty."
    )

if df_kpi_enriched.duplicated(
    filing_keys_06a
).any():

    raise RuntimeError(
        "Duplicate corporate filing keys."
    )

print("\n[OK] Source schemas validated.")


# ============================================================
# 07. HELPER FUNCTIONS
# ============================================================

def normalize_06a_text(value):

    if pd.isna(value):

        return ""

    value = str(value).strip().upper()

    value = unicodedata.normalize(
        "NFKD",
        value
    )

    value = "".join(

        character

        for character in value

        if not unicodedata.combining(
            character
        )
    )

    return re.sub(
        r"\s+",
        " ",
        value
    )


def divide_06a(
    numerator,
    denominator,
    positive_denominator=False
):

    denominator = denominator.replace(
        0,
        np.nan
    )

    if positive_denominator:

        denominator = denominator.where(
            denominator > 0
        )

    result = numerator / denominator

    return result.replace(

        [np.inf, -np.inf],

        np.nan
    )


def is_descendant_06a(
    child_code,
    parent_code
):

    return str(child_code).startswith(

        str(parent_code) + "."
    )


def prepare_accounts_06a(dataframe):

    result = dataframe.copy()

    result["ACCOUNT_CODE"] = (

        result["ACCOUNT_CODE"]

        .astype(str)

        .str.strip()
    )

    result["NORMALIZED_DESCRIPTION"] = (

        result["ACCOUNT_DESCRIPTION"]

        .map(normalize_06a_text)
    )

    result["VALUE_BRL"] = pd.to_numeric(

        result["VALUE_BRL"],

        errors="coerce"
    )

    return result


# ============================================================
# 08. ELIGIBLE CORPORATE FILINGS
# ============================================================

eligible_filings = (

    df_kpi_enriched.loc[

        df_kpi_enriched[
            "BALANCE_APPROVED"
        ].eq(True),

        filing_keys_06a

    ].drop_duplicates()
)

eligible_cash_filings = (

    df_kpi_enriched.loc[

        df_kpi_enriched[
            "CASH_FLOW_APPROVED"
        ].eq(True),

        filing_keys_06a

    ].drop_duplicates()
)

selected_cash_methods_06a = (

    source_cash_accounts[

        filing_keys_06a

        + ["STATEMENT_TYPE"]
    ]

    .drop_duplicates()
)

ambiguous_cash_methods = (

    selected_cash_methods_06a.duplicated(

        subset=filing_keys_06a,

        keep=False
    )
)

selected_cash_methods_06a = (

    selected_cash_methods_06a.loc[

        ~ambiguous_cash_methods

    ].copy()
)

selected_cash_methods_06a = (

    selected_cash_methods_06a.merge(

        eligible_cash_filings,

        on=filing_keys_06a,

        how="inner",

        validate="one_to_one"
    )
)

print("\nELIGIBLE FINANCIAL FILINGS")

print(

    f"Corporate filings: "
    f"{len(eligible_filings):,}"
)

print(

    f"Approved cash flow filings: "
    f"{len(eligible_cash_filings):,}"
)

print(

    f"Unambiguous selected cash methods: "
    f"{len(selected_cash_methods_06a):,}"
)


# ============================================================
# 09. ACCOUNT CLASSIFICATION RULES
# ============================================================

# Only narrowly defined descriptions are accepted
# automatically as preliminary semantic matches.
#
# All other descriptions remain under review.

DA_ACCEPT_PATTERN = (

    r"^(?:"

    r"DEPRECIACAO"

    r"|AMORTIZACAO"

    r"|EXAUSTAO"

    r"|DEPRECIACAO E AMORTIZACAO"

    r"|DEPRECIACOES E AMORTIZACOES"

    r"|DEPRECIACAO, AMORTIZACAO E EXAUSTAO"

    r"|DEPRECIACAO E EXAUSTAO"

    r"|DEPRECIACAO E AMORTIZACAO DO PERIODO"

    r")$"
)

DA_EXCLUSION_PATTERN = (

    r"ACUMULAD"

    r"|IMPAIRMENT"

    r"|REVERSAO"

    r"|BAIXA"

    r"|JUROS"

    r"|FINANCIAMENTO"

    r"|EMPRESTIMO"

    r"|PERDA"

    r"|PROVISAO"

    r"|ALIENACAO"
)

CAPEX_ACCEPT_PATTERN = (

    r"^(?:"

    r"AQUISICAO"

    r"|AQUISICOES"

    r"|ADICAO"

    r"|ADICOES"

    r"|COMPRA"

    r"|COMPRAS"

    r")\s+"

    r"(?:DE\s+|DO\s+|DOS\s+)?"

    r"(?:ATIVO\s+|ATIVOS\s+)?"

    r"(?:"

    r"IMOBILIZADO"

    r"|INTANGIVEL"

    r"|INTANGIVEIS"

    r"|IMOBILIZADO E INTANGIVEL"

    r"|IMOBILIZADO E INTANGIVEIS"

    r")$"
)

CAPEX_EXCLUSION_PATTERN = (

    r"ALIENACAO"

    r"|VENDA"

    r"|LIQUID"

    r"|EMPRESAS"

    r"|CONTROLADAS"

    r"|PARTICIPAC"

    r"|INVESTIMENTOS FINANCEIROS"

    r"|COMBINACAO DE NEGOCIOS"

    r"|REEMBOLSO"

    r"|RECEBIMENTO"
)

INTEREST_ACCEPT_PATTERN = (

    r"^(?:"

    r"JUROS"

    r"|DESPESAS DE JUROS"

    r"|DESPESAS COM JUROS"

    r"|JUROS SOBRE EMPRESTIMOS"

    r"|JUROS SOBRE FINANCIAMENTOS"

    r"|JUROS SOBRE EMPRESTIMOS E FINANCIAMENTOS"

    r"|JUROS DE EMPRESTIMOS E FINANCIAMENTOS"

    r"|JUROS DE EMPRESTIMOS"

    r"|JUROS DE FINANCIAMENTOS"

    r")$"
)

INTEREST_EXCLUSION_PATTERN = (

    r"CAPITAL PROPRIO"

    r"|RECEITA"

    r"|RECEBIDO"

    r"|VARIACAO CAMBIAL"

    r"|MULTA"

    r"|DERIVATIVO"

    r"|MONETARIA"

    r"|CAPITALIZAD"

    r"|ATUALIZACAO"
)


# ============================================================
# 10. CANDIDATE CLASSIFICATION FUNCTION
# ============================================================

def classify_accounts_06a(
    dataframe,
    metric
):

    result = prepare_accounts_06a(
        dataframe
    )

    if metric == "DA":

        accepted_pattern = DA_ACCEPT_PATTERN

        exclusion_pattern = (
            DA_EXCLUSION_PATTERN
        )

        structural_mask = (

            result["STATEMENT_TYPE"].eq(
                "DFC_MI"
            )

            & result["ACCOUNT_CODE"].str.startswith(
                "6.01.",
                na=False
            )
        )

        sign_mask = (

            result["VALUE_BRL"].ge(0)
        )

    elif metric == "CAPEX":

        accepted_pattern = (
            CAPEX_ACCEPT_PATTERN
        )

        exclusion_pattern = (
            CAPEX_EXCLUSION_PATTERN
        )

        structural_mask = (

            result["STATEMENT_TYPE"].isin(
                ["DFC_MI", "DFC_MD"]
            )

            & result["ACCOUNT_CODE"].str.startswith(
                "6.02.",
                na=False
            )
        )

        sign_mask = (

            result["VALUE_BRL"].le(0)
        )

    elif metric == "INTEREST":

        accepted_pattern = (
            INTEREST_ACCEPT_PATTERN
        )

        exclusion_pattern = (
            INTEREST_EXCLUSION_PATTERN
        )

        structural_mask = (

            result["STATEMENT_TYPE"].eq(
                "DRE"
            )

            & result["ACCOUNT_CODE"].str.startswith(
                "3.06.02.",
                na=False
            )
        )

        sign_mask = (

            result["VALUE_BRL"].le(0)
        )

    else:

        raise ValueError(
            f"Unknown metric: {metric}"
        )

    semantic_mask = (

        result["NORMALIZED_DESCRIPTION"]

        .str.contains(

            accepted_pattern,

            regex=True,

            na=False
        )
    )

    exclusion_mask = (

        result["NORMALIZED_DESCRIPTION"]

        .str.contains(

            exclusion_pattern,

            regex=True,

            na=False
        )
    )

    finite_mask = (

        result["VALUE_BRL"].notna()

        & np.isfinite(
            result["VALUE_BRL"]
        )
    )

    result["METRIC"] = metric

    result["CLASSIFICATION_STATUS"] = (

        np.select(

            [

                ~structural_mask,

                ~finite_mask,

                exclusion_mask,

                ~semantic_mask,

                ~sign_mask
            ],

            [

                "REVIEW_STRUCTURE",

                "REVIEW_INVALID_VALUE",

                "REVIEW_EXCLUDED_DESCRIPTION",

                "REVIEW_SEMANTIC_DESCRIPTION",

                "REVIEW_ACCOUNTING_SIGN"
            ],

            default="SEMANTIC_CANDIDATE"
        )
    )

    return result


# ============================================================
# 11. DEPRECIATION CANDIDATES
# ============================================================

df_06a_da_candidates = (

    source_depreciation.merge(

        selected_cash_methods_06a,

        on=(

            filing_keys_06a

            + ["STATEMENT_TYPE"]
        ),

        how="inner",

        validate="many_to_one"
    )
)

df_06a_da_audit = classify_accounts_06a(

    df_06a_da_candidates,

    "DA"
)

print("\nDEPRECIATION ACCOUNT SCREENING")

print(

    df_06a_da_audit[
        "CLASSIFICATION_STATUS"
    ].value_counts()
)


# ============================================================
# 12. CAPEX CANDIDATES
# ============================================================

df_06a_capex_candidates = (

    source_capex.merge(

        selected_cash_methods_06a,

        on=(

            filing_keys_06a

            + ["STATEMENT_TYPE"]
        ),

        how="inner",

        validate="many_to_one"
    )
)

df_06a_capex_audit = classify_accounts_06a(

    df_06a_capex_candidates,

    "CAPEX"
)

print("\nCAPEX ACCOUNT SCREENING")

print(

    df_06a_capex_audit[
        "CLASSIFICATION_STATUS"
    ].value_counts()
)


# ============================================================
# 13. INTEREST EXPENSE DISCOVERY
# ============================================================

annual_interest_source = (

    prepare_accounts_06a(
        source_annual
    )
)

interest_mask = (

    annual_interest_source[
        "STATEMENT_TYPE"
    ].eq("DRE")

    & annual_interest_source[
        "ACCOUNT_CODE"
    ].str.startswith(

        "3.06.02.",

        na=False
    )

    & annual_interest_source[
        "NORMALIZED_DESCRIPTION"
    ].str.contains(

        r"JUROS",

        regex=True,

        na=False
    )
)

df_06a_interest_candidates = (

    annual_interest_source.loc[

        interest_mask

    ].merge(

        eligible_filings,

        on=filing_keys_06a,

        how="inner",

        validate="many_to_one"
    )
)

df_06a_interest_audit = (

    classify_accounts_06a(

        df_06a_interest_candidates,

        "INTEREST"
    )
)

print("\nINTEREST EXPENSE SCREENING")

print(

    df_06a_interest_audit[
        "CLASSIFICATION_STATUS"
    ].value_counts()
)


# ============================================================
# 14. HIERARCHICAL ACCOUNT RESOLUTION
# ============================================================

# Rules:
#
# 1. Reject conflicting duplicate account values.
# 2. Remove exact duplicate account observations.
# 3. Never add a parent account to its descendants.
# 4. Reject unresolved sibling account combinations.
# 5. Retain the accounting evidence for auditing.
#
# A semantic match is not proof of completeness.

def resolve_account_hierarchy_06a(
    audit_dataframe,
    metric
):

    audit = audit_dataframe.copy()

    audit["HIERARCHY_STATUS"] = (

        "NOT_ELIGIBLE"
    )

    aggregation_records = []

    eligible = audit.loc[

        audit["CLASSIFICATION_STATUS"].eq(
            "SEMANTIC_CANDIDATE"
        )
    ]

    for filing, group in eligible.groupby(

        filing_keys_06a,

        dropna=False,

        sort=False
    ):

        if not isinstance(filing, tuple):

            filing = (filing,)

        record = dict(

            zip(
                filing_keys_06a,
                filing
            )
        )

        duplicate_values = (

            group.groupby(
                "ACCOUNT_CODE"
            )["VALUE_BRL"]

            .nunique(dropna=False)
        )

        if duplicate_values.gt(1).any():

            audit.loc[

                group.index,

                "HIERARCHY_STATUS"

            ] = "REVIEW_CONFLICTING_VALUES"

            continue

        unique_group = (

            group.drop_duplicates(

                subset=[

                    "ACCOUNT_CODE",

                    "VALUE_BRL"
                ]
            )
        )

        duplicate_indexes = (

            group.index.difference(
                unique_group.index
            )
        )

        audit.loc[

            duplicate_indexes,

            "HIERARCHY_STATUS"

        ] = "IDENTICAL_DUPLICATE_REMOVED"

        account_codes = (

            unique_group[
                "ACCOUNT_CODE"
            ].tolist()
        )

        selected_indexes = []

        for index, row in unique_group.iterrows():

            code = row["ACCOUNT_CODE"]

            has_selected_ancestor = any(

                is_descendant_06a(

                    code,

                    other_code
                )

                for other_code in account_codes

                if other_code != code
            )

            if has_selected_ancestor:

                audit.loc[

                    index,

                    "HIERARCHY_STATUS"

                ] = "DESCENDANT_EXCLUDED"

            else:

                selected_indexes.append(
                    index
                )

        selected = unique_group.loc[
            selected_indexes
        ]

        if selected.empty:

            continue

        # A single eligible aggregate is accepted
        # as an identified preliminary component.
        #
        # Multiple sibling accounts require
        # additional evidence of non-overlap.

        if len(selected) > 1:

            audit.loc[

                selected.index,

                "HIERARCHY_STATUS"

            ] = "REVIEW_MULTIPLE_SIBLING_ACCOUNTS"

            continue

        selected_value = float(

            selected["VALUE_BRL"].iloc[0]
        )

        if metric in [
            "CAPEX",
            "INTEREST"
        ]:

            selected_value = -selected_value

        if not np.isfinite(selected_value):

            continue

        if selected_value < 0:

            continue

        audit.loc[

            selected.index,

            "HIERARCHY_STATUS"

        ] = "SELECTED_PRELIMINARY_COMPONENT"

        record.update({

            "METRIC": metric,

            "IDENTIFIED_VALUE_BRL":
                selected_value,

            "SELECTED_ACCOUNTS":
                len(selected),

            "ACCOUNT_CODES":

                " | ".join(

                    selected[
                        "ACCOUNT_CODE"
                    ].astype(str)
                ),

            "ACCOUNT_DESCRIPTIONS":

                " | ".join(

                    selected[
                        "ACCOUNT_DESCRIPTION"
                    ].astype(str)
                ),

            "COMPONENT_STATUS":
                "PRELIMINARY_IDENTIFIED_COMPONENT"
        })

        aggregation_records.append(
            record
        )

    output_columns = (

        filing_keys_06a

        + [

            "METRIC",

            "IDENTIFIED_VALUE_BRL",

            "SELECTED_ACCOUNTS",

            "ACCOUNT_CODES",

            "ACCOUNT_DESCRIPTIONS",

            "COMPONENT_STATUS"
        ]
    )

    aggregated = pd.DataFrame(

        aggregation_records,

        columns=output_columns
    )

    return audit, aggregated


# ============================================================
# 15. RESOLVE CURRENT ACCOUNT COMPONENTS
# ============================================================

df_06a_da_audit, df_06a_da_selected = (

    resolve_account_hierarchy_06a(

        df_06a_da_audit,

        "DA"
    )
)

df_06a_capex_audit, df_06a_capex_selected = (

    resolve_account_hierarchy_06a(

        df_06a_capex_audit,

        "CAPEX"
    )
)

df_06a_interest_audit, df_06a_interest_selected = (

    resolve_account_hierarchy_06a(

        df_06a_interest_audit,

        "INTEREST"
    )
)

print("\nHIERARCHICAL ACCOUNT RESOLUTION")

for name, dataframe in [

    ("Depreciation", df_06a_da_selected),

    ("CAPEX", df_06a_capex_selected),

    ("Interest", df_06a_interest_selected)
]:

    print(

        f"{name} identified filings: "
        f"{len(dataframe):,}"
    )


# ============================================================
# 16. COMPONENT COMPLETENESS SCREENING
# ============================================================

# Do not assume that one isolated account captures
# the entire financial component.
#
# Additional non-zero candidate accounts outside
# the selected hierarchy trigger a review.

def completeness_screen_06a(
    audit_dataframe,
    selected_dataframe
):

    selected = selected_dataframe.copy()

    selected["COMPLETENESS_STATUS"] = (

        "PRELIMINARY_NO_OTHER_CANDIDATE_FOUND"
    )

    if selected.empty:

        return selected

    audit_groups = {

        key: group

        for key, group in audit_dataframe.groupby(

            filing_keys_06a,

            dropna=False,

            sort=False
        )
    }

    for index, row in selected.iterrows():

        key = tuple(

            row[column]

            for column in filing_keys_06a
        )

        group = audit_groups.get(key)

        if group is None:

            selected.loc[

                index,

                "COMPLETENESS_STATUS"

            ] = "REVIEW_MISSING_ACCOUNT_EVIDENCE"

            continue

        selected_code = row[
            "ACCOUNT_CODES"
        ]

        other_accounts = group.loc[

            ~group["ACCOUNT_CODE"].eq(
                selected_code
            )

            & ~group["ACCOUNT_CODE"].map(

                lambda code:

                    is_descendant_06a(

                        code,

                        selected_code
                    )
            )

            & group["VALUE_BRL"].notna()

            & group["VALUE_BRL"].abs().gt(
                ACCOUNTING_TOLERANCE
            )
        ]

        if not other_accounts.empty:

            selected.loc[

                index,

                "COMPLETENESS_STATUS"

            ] = "REVIEW_ADDITIONAL_COMPONENTS"

    return selected


df_06a_da_selected = completeness_screen_06a(

    df_06a_da_audit,

    df_06a_da_selected
)

df_06a_capex_selected = completeness_screen_06a(

    df_06a_capex_audit,

    df_06a_capex_selected
)

df_06a_interest_selected = completeness_screen_06a(

    df_06a_interest_audit,

    df_06a_interest_selected
)


# ============================================================
# 17. MERGE IDENTIFIED COMPONENTS
# ============================================================

def merge_component_06a(

    panel,

    component,

    value_column,

    status_column
):

    if component.empty:

        panel[value_column] = np.nan

        panel[status_column] = (

            "UNAVAILABLE"
        )

        return panel

    component_data = component[

        filing_keys_06a

        + [

            "IDENTIFIED_VALUE_BRL",

            "COMPLETENESS_STATUS"
        ]
    ].copy()

    component_data = component_data.rename(

        columns={

            "IDENTIFIED_VALUE_BRL":
                value_column,

            "COMPLETENESS_STATUS":
                status_column
        }
    )

    result = panel.merge(

        component_data,

        on=filing_keys_06a,

        how="left",

        validate="one_to_one"
    )

    result[status_column] = (

        result[status_column].fillna(
            "UNAVAILABLE"
        )
    )

    return result


df_kpi_enriched = merge_component_06a(

    df_kpi_enriched,

    df_06a_da_selected,

    "IDENTIFIED_DA",

    "DA_COMPLETENESS_STATUS"
)

df_kpi_enriched = merge_component_06a(

    df_kpi_enriched,

    df_06a_capex_selected,

    "IDENTIFIED_CAPEX",

    "CAPEX_COMPLETENESS_STATUS"
)

df_kpi_enriched = merge_component_06a(

    df_kpi_enriched,

    df_06a_interest_selected,

    "IDENTIFIED_INTEREST_EXPENSE",

    "INTEREST_COMPLETENESS_STATUS"
)


# ============================================================
# 18. PRELIMINARY COMPONENT ELIGIBILITY
# ============================================================

component_status = (

    "PRELIMINARY_NO_OTHER_CANDIDATE_FOUND"
)

df_kpi_enriched[
    "DA_PRELIMINARY_ELIGIBLE"
] = (

    df_kpi_enriched[
        "DA_COMPLETENESS_STATUS"
    ].eq(component_status)
)

df_kpi_enriched[
    "CAPEX_PRELIMINARY_ELIGIBLE"
] = (

    df_kpi_enriched[
        "CAPEX_COMPLETENESS_STATUS"
    ].eq(component_status)
)

df_kpi_enriched[
    "INTEREST_PRELIMINARY_ELIGIBLE"
] = (

    df_kpi_enriched[
        "INTEREST_COMPLETENESS_STATUS"
    ].eq(component_status)
)

df_kpi_enriched[
    "DA_PRELIMINARY"
] = (

    df_kpi_enriched[
        "IDENTIFIED_DA"
    ].where(

        df_kpi_enriched[
            "DA_PRELIMINARY_ELIGIBLE"
        ]
    )
)

df_kpi_enriched[
    "CAPEX_PRELIMINARY"
] = (

    df_kpi_enriched[
        "IDENTIFIED_CAPEX"
    ].where(

        df_kpi_enriched[
            "CAPEX_PRELIMINARY_ELIGIBLE"
        ]
    )
)

df_kpi_enriched[
    "INTEREST_EXPENSE_PRELIMINARY"
] = (

    df_kpi_enriched[
        "IDENTIFIED_INTEREST_EXPENSE"
    ].where(

        df_kpi_enriched[
            "INTEREST_PRELIMINARY_ELIGIBLE"
        ]
    )
)


# ============================================================
# 19. EBITDA CALCULATION
# ============================================================

df_kpi_enriched[
    "EBITDA_PRELIMINARY"
] = (

    df_kpi_enriched["EBIT"]

    + df_kpi_enriched["DA_PRELIMINARY"]
)

df_kpi_enriched[
    "EBITDA_MARGIN_PRELIMINARY_PCT"
] = (

    divide_06a(

        df_kpi_enriched[
            "EBITDA_PRELIMINARY"
        ],

        df_kpi_enriched["REVENUE"],

        positive_denominator=True
    )

    * 100
)


# ============================================================
# 20. FREE CASH FLOW
# ============================================================

# OCF minus identified CAPEX.
#
# This is a cash flow measure after reported
# operating cash flow and capital expenditure.
#
# It is not automatically equivalent to FCFF.

df_kpi_enriched[
    "FCF_PRELIMINARY"
] = (

    df_kpi_enriched[
        "VALIDATED_OPERATING_CASH_FLOW"
    ]

    - df_kpi_enriched[
        "CAPEX_PRELIMINARY"
    ]
)

df_kpi_enriched[
    "FCF_MARGIN_PRELIMINARY_PCT"
] = (

    divide_06a(

        df_kpi_enriched[
            "FCF_PRELIMINARY"
        ],

        df_kpi_enriched["REVENUE"],

        positive_denominator=True
    )

    * 100
)


# ============================================================
# 21. NET DEBT / EBITDA
# ============================================================

df_kpi_enriched[
    "NET_DEBT_TO_EBITDA_PRELIMINARY"
] = (

    divide_06a(

        df_kpi_enriched["NET_DEBT"],

        df_kpi_enriched[
            "EBITDA_PRELIMINARY"
        ],

        positive_denominator=True
    )
)

df_kpi_enriched[
    "GROSS_DEBT_TO_EBITDA_PRELIMINARY"
] = (

    divide_06a(

        df_kpi_enriched["GROSS_DEBT"],

        df_kpi_enriched[
            "EBITDA_PRELIMINARY"
        ],

        positive_denominator=True
    )
)


# ============================================================
# 22. INTEREST COVERAGE
# ============================================================

df_kpi_enriched[
    "INTEREST_COVERAGE_PRELIMINARY"
] = (

    divide_06a(

        df_kpi_enriched["EBIT"],

        df_kpi_enriched[
            "INTEREST_EXPENSE_PRELIMINARY"
        ],

        positive_denominator=True
    )
)


# ============================================================
# 23. CASH FLOW CONVERSION
# ============================================================

df_kpi_enriched[
    "OCF_TO_EBITDA_PRELIMINARY_PCT"
] = (

    divide_06a(

        df_kpi_enriched[
            "VALIDATED_OPERATING_CASH_FLOW"
        ],

        df_kpi_enriched[
            "EBITDA_PRELIMINARY"
        ],

        positive_denominator=True
    )

    * 100
)

df_kpi_enriched[
    "FCF_TO_EBITDA_PRELIMINARY_PCT"
] = (

    divide_06a(

        df_kpi_enriched[
            "FCF_PRELIMINARY"
        ],

        df_kpi_enriched[
            "EBITDA_PRELIMINARY"
        ],

        positive_denominator=True
    )

    * 100
)


# ============================================================
# 24. CAPITAL EXPENDITURE INTENSITY
# ============================================================

df_kpi_enriched[
    "CAPEX_TO_REVENUE_PRELIMINARY_PCT"
] = (

    divide_06a(

        df_kpi_enriched[
            "CAPEX_PRELIMINARY"
        ],

        df_kpi_enriched["REVENUE"],

        positive_denominator=True
    )

    * 100
)

df_kpi_enriched[
    "CAPEX_TO_DA_PRELIMINARY"
] = (

    divide_06a(

        df_kpi_enriched[
            "CAPEX_PRELIMINARY"
        ],

        df_kpi_enriched[
            "DA_PRELIMINARY"
        ],

        positive_denominator=True
    )
)


# ============================================================
# 25. OPERATING WORKING CAPITAL CHANGE
# ============================================================

required_wc_columns = [

    "ACCOUNTS_RECEIVABLE",

    "INVENTORIES",

    "SUPPLIERS",

    "OPENING_RECEIVABLES",

    "OPENING_INVENTORIES",

    "OPENING_SUPPLIERS"
]

for column in required_wc_columns:

    if column not in df_kpi_enriched.columns:

        df_kpi_enriched[column] = np.nan

df_kpi_enriched[
    "CLOSING_OPERATING_WC_PROXY"
] = (

    df_kpi_enriched["ACCOUNTS_RECEIVABLE"]

    + df_kpi_enriched["INVENTORIES"]

    - df_kpi_enriched["SUPPLIERS"]
)

df_kpi_enriched[
    "OPENING_OPERATING_WC_PROXY"
] = (

    df_kpi_enriched["OPENING_RECEIVABLES"]

    + df_kpi_enriched["OPENING_INVENTORIES"]

    - df_kpi_enriched["OPENING_SUPPLIERS"]
)

df_kpi_enriched[
    "CHANGE_OPERATING_WC_PROXY"
] = (

    df_kpi_enriched[
        "CLOSING_OPERATING_WC_PROXY"
    ]

    - df_kpi_enriched[
        "OPENING_OPERATING_WC_PROXY"
    ]
)


# ============================================================
# 26. FCFF SCENARIO
# ============================================================

# FCFF = NOPAT + D&A - CAPEX - Change in OWC
#
# Important:
# This is a preliminary scenario.
# The operating working capital definition is partial.
# The tax rate is an assumed scenario.
# D&A and CAPEX completeness remain unverified.

df_kpi_enriched[
    "NOPAT_06A_SCENARIO"
] = (

    df_kpi_enriched["EBIT"]

    * (1 - TAX_RATE_SCENARIO)
)

df_kpi_enriched[
    "FCFF_SCENARIO"
] = (

    df_kpi_enriched[
        "NOPAT_06A_SCENARIO"
    ]

    + df_kpi_enriched[
        "DA_PRELIMINARY"
    ]

    - df_kpi_enriched[
        "CAPEX_PRELIMINARY"
    ]

    - df_kpi_enriched[
        "CHANGE_OPERATING_WC_PROXY"
    ]
)

df_kpi_enriched[
    "FCFF_SCENARIO_STATUS"
] = (

    "PRELIMINARY_TAX_AND_WORKING_CAPITAL_SCENARIO"
)


# ============================================================
# 27. COMPARATIVE DEPRECIATION DISCOVERY
# ============================================================

comparative_da_mask = (

    source_valid[
        "DOCUMENT_TYPE"
    ].eq("DFP")

    & source_valid[
        "STATEMENT_TYPE"
    ].eq("DFC_MI")

    & source_valid[
        "IS_COMPARATIVE_EXERCISE"
    ].eq(True)

    & source_valid[
        "PERIOD_TYPE"
    ].eq("ANNUAL")
)

df_06a_prior_da_candidates = (

    prepare_accounts_06a(

        source_valid.loc[
            comparative_da_mask
        ]
    )
)

df_06a_prior_da_candidates = (

    df_06a_prior_da_candidates.loc[

        df_06a_prior_da_candidates[
            "ACCOUNT_CODE"
        ].str.startswith(

            "6.01.",

            na=False
        )

        & df_06a_prior_da_candidates[
            "NORMALIZED_DESCRIPTION"
        ].str.contains(

            r"DEPRECIACAO|AMORTIZACAO|EXAUSTAO",

            regex=True,

            na=False
        )

    ].copy()
)

df_06a_prior_da_audit = (

    classify_accounts_06a(

        df_06a_prior_da_candidates,

        "DA"
    )
)

df_06a_prior_da_audit, df_06a_prior_da_selected = (

    resolve_account_hierarchy_06a(

        df_06a_prior_da_audit,

        "DA"
    )
)

df_06a_prior_da_selected = (

    completeness_screen_06a(

        df_06a_prior_da_audit,

        df_06a_prior_da_selected
    )
)


# ============================================================
# 28. COMPARATIVE PERIOD MATCHING
# ============================================================

prior_join_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "REFERENCE_DATE",

    "REPORT_VERSION"
]

df_kpi_enriched[
    "PRIOR_DA_CANDIDATE"
] = np.nan

if not df_06a_prior_da_selected.empty:

    prior_da = (

        df_06a_prior_da_selected.loc[

            df_06a_prior_da_selected[
                "COMPLETENESS_STATUS"
            ].eq(component_status)

        ].copy()
    )

    prior_da = prior_da.rename(

        columns={

            "PERIOD_END":
                "PRIOR_DA_PERIOD_END",

            "IDENTIFIED_VALUE_BRL":
                "PRIOR_DA_VALUE"
        }
    )

    current_filing_dates = (

        df_kpi_enriched[

            filing_keys_06a

        ].drop_duplicates()
    )

    current_filing_dates = (

        current_filing_dates.loc[

            ~current_filing_dates.duplicated(

                subset=prior_join_keys,

                keep=False
            )
        ]
    )

    prior_da = prior_da.merge(

        current_filing_dates,

        on=prior_join_keys,

        how="inner",

        validate="many_to_one"
    )

    expected_prior_date = (

        prior_da["PERIOD_END"]

        - pd.DateOffset(years=1)
    )

    prior_date_difference = (

        prior_da["PRIOR_DA_PERIOD_END"]

        - expected_prior_date

    ).dt.days.abs()

    prior_da = prior_da.loc[

        prior_date_difference.le(3)

    ].copy()

    prior_da = prior_da.loc[

        ~prior_da.duplicated(

            subset=filing_keys_06a,

            keep=False
        )
    ]

    df_kpi_enriched = (

        df_kpi_enriched.drop(

            columns=[
                "PRIOR_DA_CANDIDATE"
            ]
        )

        .merge(

            prior_da[

                filing_keys_06a

                + ["PRIOR_DA_VALUE"]
            ],

            on=filing_keys_06a,

            how="left",

            validate="one_to_one"
        )

        .rename(

            columns={

                "PRIOR_DA_VALUE":
                    "PRIOR_DA_CANDIDATE"
            }
        )
    )


# ============================================================
# 29. EBITDA GROWTH READINESS
# ============================================================

# Comparative D&A candidates are identified.
#
# EBITDA growth remains gated until the comparative
# cash flow reconciliation and period duration
# have been explicitly validated.

df_kpi_enriched[
    "PRIOR_EBITDA_CANDIDATE"
] = np.nan

if "PRIOR_EBIT" in df_kpi_enriched.columns:

    df_kpi_enriched[
        "PRIOR_EBITDA_CANDIDATE"
    ] = (

        df_kpi_enriched["PRIOR_EBIT"]

        + df_kpi_enriched[
            "PRIOR_DA_CANDIDATE"
        ]
    )

df_kpi_enriched[
    "EBITDA_GROWTH_PRELIMINARY_PCT"
] = np.nan

df_kpi_enriched[
    "EBITDA_GROWTH_06A_STATUS"
] = (

    "PENDING_COMPARATIVE_CASH_FLOW_VALIDATION"
)


# ============================================================
# 30. ACCOUNT AUDIT CONSOLIDATION
# ============================================================

df_06a_account_audit = pd.concat(

    [

        df_06a_da_audit,

        df_06a_capex_audit,

        df_06a_interest_audit
    ],

    ignore_index=True,

    sort=False
)

df_06a_account_summary = (

    df_06a_account_audit.groupby(

        [

            "METRIC",

            "CLASSIFICATION_STATUS",

            "HIERARCHY_STATUS"
        ],

        dropna=False
    )

    .size()

    .rename("RECORDS")

    .reset_index()
)

df_06a_selected_components = pd.concat(

    [

        df_06a_da_selected,

        df_06a_capex_selected,

        df_06a_interest_selected
    ],

    ignore_index=True,

    sort=False
)

print("\nACCOUNT RESOLUTION SUMMARY")

print(

    df_06a_account_summary.to_string(
        index=False
    )
)


# ============================================================
# 31. ENRICHED KPI DEFINITIONS
# ============================================================

ENRICHED_KPI_COLUMNS = [

    "DA_PRELIMINARY",

    "EBITDA_PRELIMINARY",

    "EBITDA_MARGIN_PRELIMINARY_PCT",

    "CAPEX_PRELIMINARY",

    "FCF_PRELIMINARY",

    "FCF_MARGIN_PRELIMINARY_PCT",

    "NET_DEBT_TO_EBITDA_PRELIMINARY",

    "GROSS_DEBT_TO_EBITDA_PRELIMINARY",

    "INTEREST_EXPENSE_PRELIMINARY",

    "INTEREST_COVERAGE_PRELIMINARY",

    "OCF_TO_EBITDA_PRELIMINARY_PCT",

    "FCF_TO_EBITDA_PRELIMINARY_PCT",

    "CAPEX_TO_REVENUE_PRELIMINARY_PCT",

    "CAPEX_TO_DA_PRELIMINARY",

    "CHANGE_OPERATING_WC_PROXY",

    "FCFF_SCENARIO",

    "EBITDA_GROWTH_PRELIMINARY_PCT"
]

df_kpi_enriched[
    "ENRICHMENT_STATUS"
] = (

    "PRELIMINARY_ACCOUNT_COMPONENT_SCREENING"
)

df_kpi_enriched[
    "VALUATION_READY"
] = False

df_kpi_enriched[
    "POINT_IN_TIME_READY"
] = False

df_kpi_enriched[
    "ML_READY"
] = False


# ============================================================
# 32. ENRICHMENT COVERAGE
# ============================================================

coverage_records_06a = []

for metric in ENRICHED_KPI_COLUMNS:

    observations = int(

        df_kpi_enriched[
            metric
        ].notna().sum()
    )

    coverage = (

        observations

        / len(df_kpi_enriched)

        * 100
    )

    coverage_records_06a.append({

        "KPI": metric,

        "AVAILABLE_OBSERVATIONS":
            observations,

        "MISSING_OBSERVATIONS":

            len(df_kpi_enriched)

            - observations,

        "COVERAGE_PCT":
            coverage,

        "STATUS":

            "PRELIMINARY"

            if observations > 0

            else "UNAVAILABLE"
    })

df_06a_kpi_coverage = pd.DataFrame(

    coverage_records_06a
)

print("\n" + "=" * 90)
print("ENRICHED KPI COVERAGE")
print("=" * 90)

print(

    df_06a_kpi_coverage.to_string(
        index=False
    )
)


# ============================================================
# 33. ACCOUNTING VALIDATION FUNCTIONS
# ============================================================

validation_records_06a = []


def register_validation_06a(
    name,
    condition
):

    condition = condition.dropna()

    observations = len(condition)

    passed = int(
        condition.sum()
    )

    validation_records_06a.append({

        "CHECK": name,

        "OBSERVATIONS": observations,

        "PASSED": passed,

        "FAILED":

            observations - passed,

        "PASS_RATE_PCT":

            passed / observations * 100

            if observations > 0

            else np.nan
    })


def validate_identity_06a(

    name,

    observed,

    expected
):

    valid = (

        observed.notna()

        & expected.notna()
    )

    condition = pd.Series(

        np.isclose(

            observed.loc[valid],

            expected.loc[valid],

            rtol=1e-10,

            atol=ACCOUNTING_TOLERANCE
        )
    )

    register_validation_06a(

        name,

        condition
    )


# ============================================================
# 34. EBITDA VALIDATION
# ============================================================

validate_identity_06a(

    "EBITDA = EBIT + D&A",

    df_kpi_enriched[
        "EBITDA_PRELIMINARY"
    ],

    df_kpi_enriched["EBIT"]

    + df_kpi_enriched[
        "DA_PRELIMINARY"
    ]
)

register_validation_06a(

    "Non-negative identified D&A",

    df_kpi_enriched[
        "DA_PRELIMINARY"
    ].dropna().ge(0)
)


# ============================================================
# 35. CAPEX AND FCF VALIDATION
# ============================================================

register_validation_06a(

    "Non-negative CAPEX outflow magnitude",

    df_kpi_enriched[
        "CAPEX_PRELIMINARY"
    ].dropna().ge(0)
)

validate_identity_06a(

    "FCF = OCF - CAPEX",

    df_kpi_enriched[
        "FCF_PRELIMINARY"
    ],

    df_kpi_enriched[
        "VALIDATED_OPERATING_CASH_FLOW"
    ]

    - df_kpi_enriched[
        "CAPEX_PRELIMINARY"
    ]
)

fcf_mask = (

    df_kpi_enriched[
        "FCF_PRELIMINARY"
    ].notna()

    & df_kpi_enriched[
        "VALIDATED_OPERATING_CASH_FLOW"
    ].notna()
)

register_validation_06a(

    "FCF <= operating cash flow",

    df_kpi_enriched.loc[

        fcf_mask,

        "FCF_PRELIMINARY"
    ].le(

        df_kpi_enriched.loc[

            fcf_mask,

            "VALIDATED_OPERATING_CASH_FLOW"
        ]

        + ACCOUNTING_TOLERANCE
    )
)


# ============================================================
# 36. INTEREST EXPENSE VALIDATION
# ============================================================

register_validation_06a(

    "Non-negative identified interest expense",

    df_kpi_enriched[
        "INTEREST_EXPENSE_PRELIMINARY"
    ].dropna().ge(0)
)

interest_comparison_mask = (

    df_kpi_enriched[
        "INTEREST_EXPENSE_PRELIMINARY"
    ].notna()

    & df_kpi_enriched[
        "FINANCIAL_EXPENSES"
    ].lt(0)
)

register_validation_06a(

    "Interest expense <= total financial expenses",

    df_kpi_enriched.loc[

        interest_comparison_mask,

        "INTEREST_EXPENSE_PRELIMINARY"

    ].le(

        -df_kpi_enriched.loc[

            interest_comparison_mask,

            "FINANCIAL_EXPENSES"
        ]

        + ACCOUNTING_TOLERANCE
    )
)

# Quarantine interest coverage where the identified
# expense exceeds its reported parent total.

interest_parent_conflict = (

    interest_comparison_mask

    & df_kpi_enriched[
        "INTEREST_EXPENSE_PRELIMINARY"
    ].gt(

        -df_kpi_enriched[
            "FINANCIAL_EXPENSES"
        ]

        + ACCOUNTING_TOLERANCE
    )
)

df_kpi_enriched.loc[

    interest_parent_conflict,

    [

        "INTEREST_EXPENSE_PRELIMINARY",

        "INTEREST_COVERAGE_PRELIMINARY"
    ]

] = np.nan

df_kpi_enriched.loc[

    interest_parent_conflict,

    "INTEREST_COMPLETENESS_STATUS"

] = "REVIEW_PARENT_TOTAL_CONFLICT"

df_kpi_enriched.loc[

    interest_parent_conflict,

    "INTEREST_PRELIMINARY_ELIGIBLE"

] = False


# ============================================================
# 37. GENERAL DATA VALIDATION
# ============================================================

observed_values = (

    df_kpi_enriched[
        ENRICHED_KPI_COLUMNS
    ]

    .stack()

    .to_numpy(dtype=float)
)

register_validation_06a(

    "Finite available enriched KPI values",

    pd.Series(
        np.isfinite(observed_values)
    )
)

register_validation_06a(

    "Unique corporate filing keys",

    ~df_kpi_enriched.duplicated(

        subset=filing_keys_06a,

        keep=False
    )
)

source_shapes_after = {

    name: value.shape

    for name, value in enrichment_sources.items()
}

register_validation_06a(

    "Original source shapes preserved",

    pd.Series([

        source_shapes_before[name]

        == source_shapes_after[name]

        for name in required_source_names
    ])
)

df_06a_validation = pd.DataFrame(

    validation_records_06a
)

# Refresh coverage after quarantine.

for index, row in df_06a_kpi_coverage.iterrows():

    metric = row["KPI"]

    available = int(

        df_kpi_enriched[
            metric
        ].notna().sum()
    )

    df_06a_kpi_coverage.loc[

        index,

        "AVAILABLE_OBSERVATIONS"

    ] = available

    df_06a_kpi_coverage.loc[

        index,

        "MISSING_OBSERVATIONS"

    ] = len(df_kpi_enriched) - available

    df_06a_kpi_coverage.loc[

        index,

        "COVERAGE_PCT"

    ] = (

        available

        / len(df_kpi_enriched)

        * 100
    )

    df_06a_kpi_coverage.loc[

        index,

        "STATUS"

    ] = (

        "PRELIMINARY"

        if available > 0

        else "UNAVAILABLE"
    )

print("\n" + "=" * 90)
print("ENRICHED KPI VALIDATION")
print("=" * 90)

print(

    df_06a_validation.to_string(
        index=False
    )
)


# ============================================================
# 38. LATEST CORPORATE OBSERVATIONS
# ============================================================

df_06a_latest = (

    df_kpi_enriched.sort_values(

        [

            "PERIOD_END",

            "REFERENCE_DATE",

            "REPORT_VERSION"
        ]
    )

    .drop_duplicates(

        subset=[

            "CNPJ_NORMALIZED",

            "CVM_CODE"
        ],

        keep="last"
    )

    .copy()
)


# ============================================================
# 39. SECTOR PERFORMANCE
# ============================================================

sector_metrics_06a = [

    "EBITDA_MARGIN_PRELIMINARY_PCT",

    "FCF_MARGIN_PRELIMINARY_PCT",

    "NET_DEBT_TO_EBITDA_PRELIMINARY",

    "CAPEX_TO_REVENUE_PRELIMINARY_PCT",

    "INTEREST_COVERAGE_PRELIMINARY"
]

df_06a_sector_summary = (

    df_06a_latest.groupby(

        "CVM_SECTOR",

        dropna=False

    )[sector_metrics_06a]

    .median()
)

df_06a_sector_counts = (

    df_06a_latest.groupby(

        "CVM_SECTOR",

        dropna=False

    )[sector_metrics_06a]

    .count()

    .add_suffix("_OBSERVATIONS")
)

df_06a_sector_summary = (

    df_06a_sector_summary.join(

        df_06a_sector_counts
    )

    .reset_index()
)


# ============================================================
# 40. KPI CORRELATION
# ============================================================

correlation_candidates_06a = [

    "EBITDA_MARGIN_PRELIMINARY_PCT",

    "FCF_MARGIN_PRELIMINARY_PCT",

    "NET_DEBT_TO_EBITDA_PRELIMINARY",

    "INTEREST_COVERAGE_PRELIMINARY",

    "OCF_TO_EBITDA_PRELIMINARY_PCT",

    "FCF_TO_EBITDA_PRELIMINARY_PCT",

    "CAPEX_TO_REVENUE_PRELIMINARY_PCT",

    "CAPEX_TO_DA_PRELIMINARY"
]

eligible_correlation_06a = [

    metric

    for metric in correlation_candidates_06a

    if (

        df_06a_latest[
            metric
        ].notna().sum()

        >= MINIMUM_CORRELATION_OBSERVATIONS
    )

    and (

        df_06a_latest[
            metric
        ].nunique()

        > 1
    )
]

df_06a_correlation = (

    df_06a_latest[
        eligible_correlation_06a
    ]

    .corr(

        method="spearman",

        min_periods=(
            MINIMUM_CORRELATION_OBSERVATIONS
        )
    )
)

correlation_availability_06a = (

    df_06a_latest[
        eligible_correlation_06a
    ]

    .notna()

    .astype("int64")
)

df_06a_correlation_counts = (

    correlation_availability_06a.T

    @ correlation_availability_06a
)


# ============================================================
# 41. VALUATION READINESS
# ============================================================

df_06a_valuation_readiness = pd.DataFrame([

    (
        "EBIT",
        "AVAILABLE_FROM_SCRIPT_06"
    ),

    (
        "Depreciation and amortization",
        "PRELIMINARY_COMPONENT_SCREENING"
    ),

    (
        "EBITDA",
        "PRELIMINARY"
    ),

    (
        "CAPEX",
        "PRELIMINARY_COMPONENT_SCREENING"
    ),

    (
        "Free cash flow",
        "PRELIMINARY"
    ),

    (
        "FCFF",
        "PRELIMINARY_SCENARIO"
    ),

    (
        "Interest coverage",
        "PRELIMINARY"
    ),

    (
        "EBITDA growth",
        "PENDING_COMPARATIVE_VALIDATION"
    ),

    (
        "Company-specific tax rates",
        "PENDING"
    ),

    (
        "Complete operating working capital",
        "PENDING"
    ),

    (
        "Ticker to CVM mapping",
        "PENDING"
    ),

    (
        "Historical financial coverage",
        "PENDING"
    ),

    (
        "WACC",
        "PENDING_SCRIPT_07"
    ),

    (
        "Production valuation",
        "NOT_READY"
    ),

    (
        "Machine learning",
        "NOT_READY"
    )

], columns=[

    "COMPONENT",

    "STATUS"
])


# ============================================================
# 42. PLOT CONFIGURATION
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

generated_06a_plots = []

skipped_06a_plots = []


def finalize_plot_06a(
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

        print(
            f"Plot saved: {filename}"
        )

    else:

        print(
            f"Plot preview: {filename}"
        )

    generated_06a_plots.append(
        filename
    )

    plt.show()

    plt.close(figure)


def skip_plot_06a(
    filename,
    reason
):

    skipped_06a_plots.append({

        "PLOT": filename,

        "REASON": reason
    })

    print(

        f"Plot skipped: {filename}"

        f" | {reason}"
    )


def ranking_plot_06a(

    metric,

    title,

    xlabel,

    filename,

    scale=1.0
):

    data = (

        df_06a_latest[

            [

                "COMPANY_NAME",

                metric
            ]
        ]

        .dropna()

        .nlargest(
            TOP_COMPANIES,
            metric
        )

        .sort_values(metric)
    )

    if data.empty:

        skip_plot_06a(

            filename,

            "No eligible observations"
        )

        return

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(

        data["COMPANY_NAME"],

        data[metric] / scale,

        color="#376996"
    )

    ax.axvline(

        0,

        color="black",

        linewidth=0.8
    )

    ax.set_title(title)

    ax.set_xlabel(xlabel)

    ax.set_ylabel("Company")

    finalize_plot_06a(

        fig,

        filename
    )


def distribution_plot_06a(

    metrics,

    title,

    xlabel,

    filename
):

    available = [

        metric

        for metric in metrics

        if df_06a_latest[
            metric
        ].notna().any()
    ]

    if not available:

        skip_plot_06a(

            filename,

            "No eligible observations"
        )

        return

    plot_data = (

        df_06a_latest[
            available
        ]

        .melt(

            var_name="KPI",

            value_name="VALUE"
        )

        .dropna()
    )

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    sns.boxplot(

        data=plot_data,

        x="VALUE",

        y="KPI",

        showfliers=True,

        ax=ax
    )

    ax.set_title(title)

    ax.set_xlabel(xlabel)

    ax.set_ylabel("Financial KPI")

    finalize_plot_06a(

        fig,

        filename
    )


# ============================================================
# 43. PLOT 56 - ENRICHMENT COVERAGE
# ============================================================

plot_data = (

    df_06a_kpi_coverage.sort_values(

        "COVERAGE_PCT"
    )
)

fig, ax = plt.subplots(
    figsize=(15, 10)
)

ax.barh(

    plot_data["KPI"],

    plot_data["COVERAGE_PCT"],

    color="#2A9D8F"
)

ax.set_xlim(0, 105)

ax.set_title(

    "Financial KPI Enrichment Coverage"
)

ax.set_xlabel(

    "Available Observations (%)"
)

finalize_plot_06a(

    fig,

    "56_enriched_kpi_coverage.png"
)


# ============================================================
# 44. PLOT 57 - ACCOUNT RESOLUTION
# ============================================================

if not df_06a_account_summary.empty:

    plot_data = (

        df_06a_account_summary.pivot_table(

            index="METRIC",

            columns="HIERARCHY_STATUS",

            values="RECORDS",

            aggfunc="sum",

            fill_value=0
        )
    )

    fig, ax = plt.subplots(
        figsize=(15, 8)
    )

    plot_data.plot(

        kind="bar",

        stacked=True,

        ax=ax
    )

    ax.set_title(

        "Accounting Component Resolution"
    )

    ax.set_xlabel("Financial Component")

    ax.set_ylabel("Candidate Records")

    ax.tick_params(

        axis="x",

        rotation=0
    )

    ax.legend(

        title="Resolution Status",

        bbox_to_anchor=(1.02, 1),

        loc="upper left"
    )

    finalize_plot_06a(

        fig,

        "57_account_resolution.png"
    )

else:

    skip_plot_06a(

        "57_account_resolution.png",

        "No account audit records"
    )


# ============================================================
# 45. PLOT 58 - DEPRECIATION
# ============================================================

ranking_plot_06a(

    "DA_PRELIMINARY",

    "Depreciation and Amortization - Preliminary",

    "D&A (BRL Millions)",

    "58_depreciation_amortization.png",

    scale=1000000
)


# ============================================================
# 46. PLOT 59 - EBITDA
# ============================================================

ranking_plot_06a(

    "EBITDA_PRELIMINARY",

    "Corporate EBITDA - Preliminary",

    "EBITDA (BRL Millions)",

    "59_corporate_ebitda.png",

    scale=1000000
)


# ============================================================
# 47. PLOT 60 - EBITDA MARGIN
# ============================================================

distribution_plot_06a(

    [

        "EBITDA_MARGIN_PRELIMINARY_PCT"
    ],

    "Corporate EBITDA Margin - Preliminary",

    "EBITDA Margin (%)",

    "60_ebitda_margin.png"
)


# ============================================================
# 48. PLOT 61 - CAPEX
# ============================================================

ranking_plot_06a(

    "CAPEX_PRELIMINARY",

    "Identified Corporate Capital Expenditure",

    "CAPEX (BRL Millions)",

    "61_corporate_capex.png",

    scale=1000000
)


# ============================================================
# 49. PLOT 62 - FREE CASH FLOW
# ============================================================

ranking_plot_06a(

    "FCF_PRELIMINARY",

    "Corporate Free Cash Flow - Preliminary",

    "FCF (BRL Millions)",

    "62_free_cash_flow.png",

    scale=1000000
)


# ============================================================
# 50. PLOT 63 - FCF MARGIN
# ============================================================

distribution_plot_06a(

    [

        "FCF_MARGIN_PRELIMINARY_PCT"
    ],

    "Free Cash Flow Margin Distribution",

    "FCF Margin (%)",

    "63_free_cash_flow_margin.png"
)


# ============================================================
# 51. PLOT 64 - FINANCIAL LEVERAGE
# ============================================================

distribution_plot_06a(

    [

        "NET_DEBT_TO_EBITDA_PRELIMINARY",

        "GROSS_DEBT_TO_EBITDA_PRELIMINARY"
    ],

    "Corporate Debt to EBITDA - Preliminary",

    "Financial Leverage (x)",

    "64_debt_to_ebitda.png"
)


# ============================================================
# 52. PLOT 65 - INTEREST COVERAGE
# ============================================================

distribution_plot_06a(

    [

        "INTEREST_COVERAGE_PRELIMINARY"
    ],

    "Interest Coverage - Identified Expenses",

    "EBIT / Interest Expense (x)",

    "65_interest_coverage.png"
)


# ============================================================
# 53. PLOT 66 - CASH FLOW CONVERSION
# ============================================================

distribution_plot_06a(

    [

        "OCF_TO_EBITDA_PRELIMINARY_PCT",

        "FCF_TO_EBITDA_PRELIMINARY_PCT"
    ],

    "Corporate Cash Flow Conversion",

    "Cash Flow Conversion (%)",

    "66_cash_flow_conversion.png"
)


# ============================================================
# 54. PLOT 67 - CAPEX INTENSITY
# ============================================================

distribution_plot_06a(

    [

        "CAPEX_TO_REVENUE_PRELIMINARY_PCT"
    ],

    "Corporate Capital Expenditure Intensity",

    "CAPEX / Revenue (%)",

    "67_capex_intensity.png"
)


# ============================================================
# 55. PLOT 68 - REINVESTMENT
# ============================================================

distribution_plot_06a(

    [

        "CAPEX_TO_DA_PRELIMINARY"
    ],

    "Corporate Capital Reinvestment Ratio",

    "CAPEX / D&A (x)",

    "68_capex_to_depreciation.png"
)


# ============================================================
# 56. PLOT 69 - FCFF SCENARIO
# ============================================================

ranking_plot_06a(

    "FCFF_SCENARIO",

    "Free Cash Flow to Firm - Preliminary Scenario",

    "FCFF Scenario (BRL Millions)",

    "69_fcff_scenario.png",

    scale=1000000
)


# ============================================================
# 57. PLOT 70 - SECTOR EBITDA PERFORMANCE
# ============================================================

sector_metric = (

    "EBITDA_MARGIN_PRELIMINARY_PCT"
)

sector_count_column = (

    sector_metric + "_OBSERVATIONS"
)

sector_plot_06a = (

    df_06a_sector_summary.loc[

        df_06a_sector_summary[
            sector_count_column
        ].ge(5)

    ]

    .dropna(

        subset=[sector_metric]
    )

    .nlargest(

        15,

        sector_metric
    )

    .sort_values(sector_metric)
)

if not sector_plot_06a.empty:

    fig, ax = plt.subplots(
        figsize=(15, 9)
    )

    ax.barh(

        sector_plot_06a["CVM_SECTOR"],

        sector_plot_06a[sector_metric],

        color="#457B9D"
    )

    ax.set_title(

        "Sector EBITDA Margin - Preliminary"
    )

    ax.set_xlabel(

        "Median EBITDA Margin (%)"
    )

    finalize_plot_06a(

        fig,

        "70_sector_ebitda_margin.png"
    )

else:

    skip_plot_06a(

        "70_sector_ebitda_margin.png",

        "Insufficient sector observations"
    )


# ============================================================
# 58. PLOT 71 - ENRICHED KPI CORRELATION
# ============================================================

if len(df_06a_correlation.columns) >= 2:

    fig, ax = plt.subplots(
        figsize=(15, 12)
    )

    upper_triangle = np.triu(

        np.ones_like(

            df_06a_correlation,

            dtype=bool
        ),

        k=1
    )

    sns.heatmap(

        df_06a_correlation,

        mask=upper_triangle,

        cmap="RdBu_r",

        center=0,

        vmin=-1,

        vmax=1,

        annot=True,

        fmt=".2f",

        linewidths=0.4,

        square=True,

        ax=ax
    )

    ax.set_title(

        "Enriched Financial KPI "

        "Spearman Correlation Matrix"
    )

    finalize_plot_06a(

        fig,

        "71_enriched_kpi_correlation.png"
    )

else:

    skip_plot_06a(

        "71_enriched_kpi_correlation.png",

        "Insufficient correlation coverage"
    )


# ============================================================
# 59. PLOT 72 - ENRICHMENT VALIDATION
# ============================================================

plot_data = (

    df_06a_validation.dropna(

        subset=["PASS_RATE_PCT"]
    )
)

if not plot_data.empty:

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

        "Financial Enrichment Validation"
    )

    ax.set_xlabel(

        "Validation Pass Rate (%)"
    )

    finalize_plot_06a(

        fig,

        "72_enrichment_validation.png"
    )

else:

    skip_plot_06a(

        "72_enrichment_validation.png",

        "No validation observations"
    )


# ============================================================
# 60. PLOT 73 - VALUATION READINESS
# ============================================================

readiness_counts = (

    df_06a_valuation_readiness[
        "STATUS"
    ].value_counts()

    .sort_values()
)

fig, ax = plt.subplots(
    figsize=(15, 8)
)

readiness_counts.plot(

    kind="barh",

    ax=ax,

    color="#457B9D"
)

ax.set_title(

    "Corporate Valuation Readiness"
)

ax.set_xlabel(

    "Financial Components"
)

ax.set_ylabel(

    "Readiness Status"
)

finalize_plot_06a(

    fig,

    "73_valuation_readiness.png"
)


# ============================================================
# 61. TECHNICAL BACKLOG
# ============================================================

backlog_entries_06a = [

    "SCRIPT 06A: Review all identified D&A accounts "
    "against original financial statement disclosures.",

    "SCRIPT 06A: Confirm D&A completeness, including "
    "right-of-use asset depreciation and sector differences.",

    "SCRIPT 06A: Validate multiple sibling account "
    "aggregation before expanding D&A coverage.",

    "SCRIPT 06A: Validate total CAPEX completeness "
    "including PPE, intangibles and other relevant assets.",

    "SCRIPT 06A: Review mixed acquisition descriptions "
    "and distinguish CAPEX from business combinations.",

    "SCRIPT 06A: Validate interest expense completeness "
    "including leases and capitalized interest.",

    "SCRIPT 06A: Validate comparative cash flow "
    "reconciliation before calculating EBITDA growth.",

    "SCRIPT 06A: Validate comparative period duration "
    "and fiscal year consistency.",

    "SCRIPT 06A: Review operating working capital "
    "definitions before production FCFF.",

    "SCRIPT 06A: Replace assumed 34% tax rate "
    "with validated company-specific methodology.",

    "SCRIPT 06A: Review preliminary financial ratios "
    "before integrating into valuation or ML models.",

    "SCRIPT 06A: Review companies with unavailable "
    "or incomplete accounting components.",

    "SCRIPT 06A: Confirm source publication dates "
    "and historical filing versions.",

    "SCRIPT 06A: Preserve separate financial institution "
    "valuation and regulatory capital methodology."
]

backlog_path_06a = (

    CONFIG_DIR

    / "TECHNICAL_BACKLOG.txt"
)

if SAVE_OUTPUTS:

    existing_text = (

        backlog_path_06a.read_text(

            encoding="utf-8-sig"
        )

        if backlog_path_06a.exists()

        else ""
    )

    existing_entries = set(

        line.strip()

        for line in existing_text.splitlines()
    )

    new_entries = [

        entry

        for entry in backlog_entries_06a

        if entry not in existing_entries
    ]

    if new_entries:

        with backlog_path_06a.open(

            "a",

            encoding="utf-8"
        ) as file:

            file.write("\n")

            for entry in new_entries:

                file.write(
                    entry + "\n"
                )

    print(

        "\nTechnical backlog updated."
    )

else:

    print(

        "\nTechnical backlog preview only."
    )


# ============================================================
# 62. REPORT EXPORTS
# ============================================================

df_06a_skipped_plots = pd.DataFrame(

    skipped_06a_plots,

    columns=[

        "PLOT",

        "REASON"
    ]
)

audit_export_columns = [

    "METRIC",

    "STATEMENT_TYPE",

    "ACCOUNT_CODE",

    "ACCOUNT_DESCRIPTION",

    "CLASSIFICATION_STATUS",

    "HIERARCHY_STATUS"
]

df_06a_account_inventory = (

    df_06a_account_audit[
        audit_export_columns
    ]

    .drop_duplicates()

    .sort_values(

        [

            "METRIC",

            "ACCOUNT_CODE",

            "ACCOUNT_DESCRIPTION"
        ]
    )
)

df_06a_component_inventory = (

    df_06a_selected_components[

        [

            "METRIC",

            "ACCOUNT_CODES",

            "ACCOUNT_DESCRIPTIONS",

            "COMPONENT_STATUS",

            "COMPLETENESS_STATUS"
        ]
    ]

    .drop_duplicates()
)

reports_06a = {

    "06A_account_resolution_summary.csv":
        df_06a_account_summary,

    "06A_account_inventory.csv":
        df_06a_account_inventory,

    "06A_component_inventory.csv":
        df_06a_component_inventory,

    "06A_kpi_coverage.csv":
        df_06a_kpi_coverage,

    "06A_kpi_validation.csv":
        df_06a_validation,

    "06A_sector_summary.csv":
        df_06a_sector_summary,

    "06A_kpi_correlation.csv":
        df_06a_correlation.reset_index(),

    "06A_correlation_observation_counts.csv":
        df_06a_correlation_counts.reset_index(),

    "06A_valuation_readiness.csv":
        df_06a_valuation_readiness,

    "06A_skipped_plots.csv":
        df_06a_skipped_plots
}

saved_06a_reports = []

if SAVE_OUTPUTS:

    for filename, report_df in (

        reports_06a.items()
    ):

        report_df.to_csv(

            REPORTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"
        )

        saved_06a_reports.append(
            filename
        )

        print(

            f"Report saved: {filename}"
        )


# ============================================================
# 63. FINAL EXECUTION STATUS
# ============================================================

execution_time_06a = (

    time.perf_counter()

    - execution_start
)

available_kpis_06a = int(

    df_06a_kpi_coverage[
        "AVAILABLE_OBSERVATIONS"
    ].gt(0).sum()
)

unavailable_kpis_06a = int(

    df_06a_kpi_coverage[
        "AVAILABLE_OBSERVATIONS"
    ].eq(0).sum()
)

validation_failures_06a = int(

    df_06a_validation[
        "FAILED"
    ].sum()
)

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 06A")
print("=" * 90)

print(

    f"Corporate source observations : "
    f"{len(source_corporate):,}"
)

print(

    f"Corporate companies           : "
    f"{df_kpi_enriched['CNPJ_NORMALIZED'].nunique():,}"
)

print(

    f"Banking observations preserved: "
    f"{len(df_kpi_banking_enriched):,}"
)

print(

    f"Original D&A candidates       : "
    f"{len(source_depreciation):,}"
)

print(

    f"Original CAPEX candidates     : "
    f"{len(source_capex):,}"
)

print(

    f"Interest candidates           : "
    f"{len(df_06a_interest_candidates):,}"
)

print(

    f"Identified D&A components     : "
    f"{len(df_06a_da_selected):,}"
)

print(

    f"Identified CAPEX components   : "
    f"{len(df_06a_capex_selected):,}"
)

print(

    f"Identified interest components: "
    f"{len(df_06a_interest_selected):,}"
)

print(

    f"Preliminary EBITDA available  : "
    f"{df_kpi_enriched['EBITDA_PRELIMINARY'].notna().sum():,}"
)

print(

    f"Preliminary CAPEX available   : "
    f"{df_kpi_enriched['CAPEX_PRELIMINARY'].notna().sum():,}"
)

print(

    f"Preliminary FCF available     : "
    f"{df_kpi_enriched['FCF_PRELIMINARY'].notna().sum():,}"
)

print(

    f"Preliminary leverage available: "
    f"{df_kpi_enriched['NET_DEBT_TO_EBITDA_PRELIMINARY'].notna().sum():,}"
)

print(

    f"Interest coverage available   : "
    f"{df_kpi_enriched['INTEREST_COVERAGE_PRELIMINARY'].notna().sum():,}"
)

print(

    f"FCFF scenarios available      : "
    f"{df_kpi_enriched['FCFF_SCENARIO'].notna().sum():,}"
)

print(

    f"Prior D&A candidates matched  : "
    f"{df_kpi_enriched['PRIOR_DA_CANDIDATE'].notna().sum():,}"
)

print(

    f"Interest conflicts quarantined: "
    f"{interest_parent_conflict.sum():,}"
)

print(

    f"Enriched KPI panel            : "
    f"{df_kpi_enriched.shape}"
)

print(

    f"Additional KPI definitions    : "
    f"{len(ENRICHED_KPI_COLUMNS)}"
)

print(

    f"Available preliminary KPIs    : "
    f"{available_kpis_06a}"
)

print(

    f"Unavailable KPIs              : "
    f"{unavailable_kpis_06a}"
)

print(

    f"Validation failures           : "
    f"{validation_failures_06a}"
)

print(

    f"Generated plots               : "
    f"{len(generated_06a_plots)}"
)

print(

    f"Skipped plots                 : "
    f"{len(skipped_06a_plots)}"
)

print(

    f"Reports saved                 : "
    f"{len(saved_06a_reports)}"
)

print(

    f"Execution time                : "
    f"{execution_time_06a:.2f} seconds"
)

print(

    f"Output files saved            : "
    f"{SAVE_OUTPUTS}"
)

print("Additional API requests       : NO")
print("Original source modified      : NO")
print("Raw historical files saved    : NO")
print("Production valuation ready    : NO")
print("Point-in-time ready           : NO")
print("Machine learning ready        : NO")

print("=" * 90)

if available_kpis_06a > 0:

    print(

        "STATUS: PRELIMINARY FINANCIAL "

        "KPI ENRICHMENT COMPLETED"
    )

else:

    print(

        "STATUS: ACCOUNT DISCOVERY COMPLETED "

        "- KPI COVERAGE UNAVAILABLE"
    )

print(

    "ACCOUNTING COMPLETENESS AND "

    "METHODOLOGICAL VALIDATION REQUIRED"
)

print("=" * 90)