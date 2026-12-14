# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 11:15:52 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL

SCRIPT 06 - FINANCIAL KPIs
AND CORPORATE PERFORMANCE ANALYTICS

Sources:
    Script 05 - Financial Statements Processing

Methodology:
    Annual consolidated financial statements.
    Semantic accounting account validation.
    Financial and non-financial company separation.
    No missing financial value imputation.
    No additional API requests.
    No point-in-time predictive integration.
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

DAYS_PER_YEAR = 365

MINIMUM_CORRELATION_OBSERVATIONS = 20

TOP_COMPANIES = 15

TAX_RATE_SCENARIO = 0.34

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 06 - FINANCIAL KPIs")
print("=" * 90)

print(f"Execution date : {datetime.now()}")
print(f"Save outputs   : {SAVE_OUTPUTS}")
print("API requests   : DISABLED")
print("Financial scope: ANNUAL DFP")
print("Source changes : DISABLED")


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

def resolve_kpi_source(name):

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

        if name in namespace:

            value = namespace[name]

            if value is not None:

                return value

    return None


source_financial_clean = resolve_kpi_source(
    "df_financial_clean"
)

source_financial_valid = resolve_kpi_source(
    "df_financial_valid"
)

source_company_master = resolve_kpi_source(
    "df_financial_company_master"
)

source_balance_validation = resolve_kpi_source(
    "df_balance_sheet_validation"
)

source_cash_validation = resolve_kpi_source(
    "df_cash_flow_validation"
)

required_sources = {

    "df_financial_clean":
        source_financial_clean,

    "df_financial_valid":
        source_financial_valid,

    "df_financial_company_master":
        source_company_master,

    "df_balance_sheet_validation":
        source_balance_validation,

    "df_cash_flow_validation":
        source_cash_validation
}

missing_sources = [

    name

    for name, value in required_sources.items()

    if not isinstance(value, pd.DataFrame)
]

if missing_sources:

    raise RuntimeError(

        f"Script 05 objects unavailable: "
        f"{missing_sources}. "

        "Use the existing IPython console. "
        "No extraction was performed."
    )

print("\nSOURCE DATA VALIDATION")

for name, value in required_sources.items():

    print(
        f"[OK] {name}: {value.shape}"
    )


# ============================================================
# 05. REQUIRED SCHEMA
# ============================================================

required_columns = {

    "CNPJ_NORMALIZED",
    "CVM_CODE",
    "COMPANY_NAME",
    "DOCUMENT_TYPE",
    "STATEMENT_TYPE",
    "REFERENCE_DATE",
    "PERIOD_START",
    "PERIOD_END",
    "PERIOD_TYPE",
    "REPORT_VERSION",
    "ACCOUNT_CODE",
    "ACCOUNT_DESCRIPTION",
    "VALUE_BRL",
    "BUSINESS_CLASS",
    "CVM_SECTOR"
}

missing_columns = (

    required_columns

    - set(source_financial_clean.columns)
)

if missing_columns:

    raise RuntimeError(

        f"Missing financial columns: "
        f"{sorted(missing_columns)}"
    )


# ============================================================
# 06. HELPER FUNCTIONS
# ============================================================

def normalize_kpi_text(value):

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


def safe_divide(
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


def strict_sum(*series):

    return pd.concat(

        series,

        axis=1

    ).sum(

        axis=1,

        min_count=len(series)
    )


# ============================================================
# 07. ANNUAL FINANCIAL SCOPE
# ============================================================

print("\n" + "=" * 90)
print("ANNUAL FINANCIAL STATEMENTS")
print("=" * 90)

annual_mask = (

    source_financial_clean[
        "DOCUMENT_TYPE"
    ].eq("DFP")

    & source_financial_clean[
        "PERIOD_TYPE"
    ].isin([

        "ANNUAL",

        "POINT_IN_TIME"
    ])
)

df_kpi_annual_source = (

    source_financial_clean.loc[

        annual_mask,

        sorted(required_columns)

    ].copy()
)

if df_kpi_annual_source.empty:

    raise RuntimeError(
        "No annual financial statements available."
    )

df_kpi_annual_source[
    "NORMALIZED_DESCRIPTION"
] = (

    df_kpi_annual_source[
        "ACCOUNT_DESCRIPTION"
    ].map(normalize_kpi_text)
)

print(

    f"Annual accounting records: "
    f"{len(df_kpi_annual_source):,}"
)

print(

    f"Annual companies: "
    f"{df_kpi_annual_source['CNPJ_NORMALIZED'].nunique():,}"
)

print(

    df_kpi_annual_source[
        "STATEMENT_TYPE"
    ].value_counts()
)


# ============================================================
# 08. SEMANTIC ACCOUNT DICTIONARY
# ============================================================

# A financial account is accepted only when both:
#
# 1. Its standardized CVM code matches.
# 2. Its accounting description matches.
#
# Non-standard descriptions remain under review.

KPI_ACCOUNT_RULES = [

    (
        "BPA", "1",
        "TOTAL_ASSETS",
        r"^ATIVO TOTAL$"
    ),

    (
        "BPA", "1.01",
        "CURRENT_ASSETS",
        r"^ATIVO CIRCULANTE$"
    ),

    (
        "BPA", "1.01.01",
        "CASH",
        r"CAIXA E EQUIVALENTES"
    ),

    (
        "BPA", "1.01.02",
        "CURRENT_FINANCIAL_INVESTMENTS",
        r"APLICACOES FINANCEIRAS"
    ),

    (
        "BPA", "1.01.03",
        "ACCOUNTS_RECEIVABLE",
        r"CONTAS A RECEBER"
    ),

    (
        "BPA", "1.01.04",
        "INVENTORIES",
        r"ESTOQUES"
    ),

    (
        "BPA", "1.02",
        "NON_CURRENT_ASSETS",
        r"^ATIVO NAO CIRCULANTE$"
    ),

    (
        "BPA", "1.02.03",
        "PPE",
        r"IMOBILIZADO"
    ),

    (
        "BPA", "1.02.04",
        "INTANGIBLE_ASSETS",
        r"INTANGIVEL"
    ),

    (
        "BPP", "2",
        "TOTAL_LIABILITIES_EQUITY",
        r"PASSIVO TOTAL"
    ),

    (
        "BPP", "2.01",
        "CURRENT_LIABILITIES",
        r"^PASSIVO CIRCULANTE$"
    ),

    (
        "BPP", "2.01.02",
        "SUPPLIERS",
        r"FORNECEDORES"
    ),

    (
        "BPP", "2.01.04",
        "SHORT_TERM_DEBT",
        r"EMPRESTIMOS|FINANCIAMENTOS"
    ),

    (
        "BPP", "2.02",
        "NON_CURRENT_LIABILITIES",
        r"^PASSIVO NAO CIRCULANTE$"
    ),

    (
        "BPP", "2.02.01",
        "LONG_TERM_DEBT",
        r"EMPRESTIMOS|FINANCIAMENTOS"
    ),

    (
        "BPP", "2.03",
        "TOTAL_EQUITY",
        r"PATRIMONIO LIQUIDO"
    ),

    (
        "DRE", "3.01",
        "REVENUE",
        r"RECEITA DE VENDA"
    ),

    (
        "DRE", "3.02",
        "COST_OF_SALES",
        r"CUSTO DOS BENS|CUSTO DOS PRODUTOS"
        r"|CUSTO DOS SERVICOS"
    ),

    (
        "DRE", "3.03",
        "GROSS_PROFIT",
        r"RESULTADO BRUTO|LUCRO BRUTO"
    ),

    (
        "DRE", "3.05",
        "EBIT",
        r"RESULTADO ANTES DO RESULTADO "
        r"FINANCEIRO E DOS TRIBUTOS"
    ),

    (
        "DRE", "3.06",
        "FINANCIAL_RESULT",
        r"RESULTADO FINANCEIRO"
    ),

    (
        "DRE", "3.06.01",
        "FINANCIAL_INCOME",
        r"RECEITAS FINANCEIRAS"
    ),

    (
        "DRE", "3.06.02",
        "FINANCIAL_EXPENSES",
        r"DESPESAS FINANCEIRAS"
    ),

    (
        "DRE", "3.07",
        "PROFIT_BEFORE_TAX",
        r"RESULTADO ANTES DOS TRIBUTOS"
    ),

    (
        "DRE", "3.08",
        "INCOME_TAX",
        r"IMPOSTO DE RENDA"
    ),

    (
        "DRE", "3.11",
        "NET_INCOME",
        r"LUCRO.*PREJUIZO.*PERIODO"
    )
]

for statement in [
    "DFC_MI",
    "DFC_MD"
]:

    KPI_ACCOUNT_RULES.extend([

        (
            statement, "6.01",
            "OPERATING_CASH_FLOW",
            r"ATIVIDADES OPERACIONAIS"
        ),

        (
            statement, "6.02",
            "INVESTING_CASH_FLOW",
            r"ATIVIDADES DE INVESTIMENTO"
        ),

        (
            statement, "6.03",
            "FINANCING_CASH_FLOW",
            r"ATIVIDADES DE FINANCIAMENTO"
        ),

        (
            statement, "6.05",
            "NET_CHANGE_IN_CASH",
            r"AUMENTO.*REDUCAO.*CAIXA"
        )
    ])

df_kpi_account_rules = pd.DataFrame(

    KPI_ACCOUNT_RULES,

    columns=[

        "STATEMENT_TYPE",

        "ACCOUNT_CODE",

        "FINANCIAL_METRIC",

        "DESCRIPTION_PATTERN"
    ]
)


# ============================================================
# 09. ACCOUNT SEMANTIC VALIDATION
# ============================================================

print("\n" + "=" * 90)
print("ACCOUNT SEMANTIC VALIDATION")
print("=" * 90)

df_kpi_account_candidates = (

    df_kpi_annual_source.merge(

        df_kpi_account_rules,

        on=[

            "STATEMENT_TYPE",

            "ACCOUNT_CODE"
        ],

        how="inner",

        validate="many_to_one"
    )
)

df_kpi_account_candidates[
    "SEMANTIC_VALIDATION"
] = [

    bool(
        re.search(
            pattern,
            description
        )
    )

    for pattern, description in zip(

        df_kpi_account_candidates[
            "DESCRIPTION_PATTERN"
        ],

        df_kpi_account_candidates[
            "NORMALIZED_DESCRIPTION"
        ]
    )
]

df_kpi_approved_accounts = (

    df_kpi_account_candidates.loc[

        df_kpi_account_candidates[
            "SEMANTIC_VALIDATION"
        ]

    ].copy()
)

df_kpi_rejected_accounts = (

    df_kpi_account_candidates.loc[

        ~df_kpi_account_candidates[
            "SEMANTIC_VALIDATION"
        ]

    ].copy()
)

df_kpi_semantic_audit = (

    df_kpi_account_candidates

    .groupby(

        [

            "STATEMENT_TYPE",

            "ACCOUNT_CODE",

            "FINANCIAL_METRIC",

            "SEMANTIC_VALIDATION"
        ],

        dropna=False
    )

    .size()

    .rename("RECORDS")

    .reset_index()
)

print(

    f"Account candidates: "
    f"{len(df_kpi_account_candidates):,}"
)

print(

    f"Semantic matches: "
    f"{len(df_kpi_approved_accounts):,}"
)

print(

    f"Accounts requiring review: "
    f"{len(df_kpi_rejected_accounts):,}"
)

if df_kpi_approved_accounts.empty:

    raise RuntimeError(
        "No accounts passed semantic validation."
    )


# ============================================================
# 10. DEPRECIATION AND CAPEX CANDIDATES
# ============================================================

# Description-based candidates are not automatically
# approved as accounting metrics.
#
# This avoids double counting hierarchical accounts
# or confusing acquisitions with capital expenditure.

depreciation_pattern = (

    r"DEPRECIACAO"

    r"|AMORTIZACAO"

    r"|EXAUSTAO"
)

capex_pattern = (

    r"AQUISICAO.*IMOBILIZADO"

    r"|AQUISICAO.*INTANGIVEL"

    r"|ADICOES.*IMOBILIZADO"

    r"|COMPRA.*IMOBILIZADO"
)

df_kpi_depreciation_candidates = (

    df_kpi_annual_source.loc[

        df_kpi_annual_source[
            "STATEMENT_TYPE"
        ].eq("DFC_MI")

        & df_kpi_annual_source[
            "ACCOUNT_CODE"
        ].str.startswith(
            "6.01.",
            na=False
        )

        & df_kpi_annual_source[
            "NORMALIZED_DESCRIPTION"
        ].str.contains(

            depreciation_pattern,

            regex=True,

            na=False
        )

    ].copy()
)

df_kpi_capex_candidates = (

    df_kpi_annual_source.loc[

        df_kpi_annual_source[
            "STATEMENT_TYPE"
        ].isin([

            "DFC_MI",

            "DFC_MD"
        ])

        & df_kpi_annual_source[
            "ACCOUNT_CODE"
        ].str.startswith(
            "6.02.",
            na=False
        )

        & df_kpi_annual_source[
            "NORMALIZED_DESCRIPTION"
        ].str.contains(

            capex_pattern,

            regex=True,

            na=False
        )

    ].copy()
)

print("\nNON-STANDARD ACCOUNT DISCOVERY")

print(

    f"Depreciation candidates: "
    f"{len(df_kpi_depreciation_candidates):,}"
)

print(

    f"CAPEX candidates: "
    f"{len(df_kpi_capex_candidates):,}"
)

print(
    "Depreciation and CAPEX require "
    "additional accounting review."
)


# ============================================================
# 11. CASH FLOW METHOD SELECTION
# ============================================================

# Prefer indirect cash flow statements.
# Never add direct and indirect statements together.

filing_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "REFERENCE_DATE",

    "PERIOD_END",

    "REPORT_VERSION"
]

cash_flow_mask = (

    df_kpi_approved_accounts[
        "STATEMENT_TYPE"
    ].isin([

        "DFC_MI",

        "DFC_MD"
    ])
)

df_kpi_cash_accounts = (

    df_kpi_approved_accounts.loc[
        cash_flow_mask
    ].copy()
)

df_kpi_non_cash_accounts = (

    df_kpi_approved_accounts.loc[
        ~cash_flow_mask
    ].copy()
)

df_kpi_cash_accounts[
    "METHOD_PRIORITY"
] = (

    df_kpi_cash_accounts[
        "STATEMENT_TYPE"
    ].map({

        "DFC_MI": 1,

        "DFC_MD": 2
    })
)

if not df_kpi_cash_accounts.empty:

    preferred_method = (

        df_kpi_cash_accounts

        .groupby(
            filing_keys,
            dropna=False
        )["METHOD_PRIORITY"]

        .transform("min")
    )

    df_kpi_cash_accounts = (

        df_kpi_cash_accounts.loc[

            df_kpi_cash_accounts[
                "METHOD_PRIORITY"
            ].eq(preferred_method)

        ].copy()
    )

df_kpi_selected_accounts = pd.concat(

    [

        df_kpi_non_cash_accounts,

        df_kpi_cash_accounts
    ],

    ignore_index=True
)


# ============================================================
# 12. ACCOUNT CONFLICT VALIDATION
# ============================================================

metric_keys = (

    filing_keys

    + ["FINANCIAL_METRIC"]
)

metric_conflict_mask = (

    df_kpi_selected_accounts.duplicated(

        subset=metric_keys,

        keep=False
    )
)

df_kpi_account_conflicts = (

    df_kpi_selected_accounts.loc[
        metric_conflict_mask
    ].copy()
)

df_kpi_selected_accounts = (

    df_kpi_selected_accounts.loc[
        ~metric_conflict_mask
    ].copy()
)

print(

    f"\nMetric conflicts quarantined: "
    f"{len(df_kpi_account_conflicts):,}"
)


# ============================================================
# 13. ANNUAL FINANCIAL PANEL
# ============================================================

df_kpi_financial_panel = (

    df_kpi_selected_accounts.pivot(

        index=filing_keys,

        columns="FINANCIAL_METRIC",

        values="VALUE_BRL"
    )

    .reset_index()
)

df_kpi_financial_panel.columns.name = None

company_metadata = (

    df_kpi_annual_source[

        [

            "CNPJ_NORMALIZED",

            "CVM_CODE",

            "COMPANY_NAME",

            "BUSINESS_CLASS",

            "CVM_SECTOR"
        ]
    ]

    .drop_duplicates()
)

company_metadata = (

    company_metadata.loc[

        ~company_metadata.duplicated(

            subset=[

                "CNPJ_NORMALIZED",

                "CVM_CODE"
            ],

            keep=False
        )
    ]
)

df_kpi_financial_panel = (

    df_kpi_financial_panel.merge(

        company_metadata,

        on=[

            "CNPJ_NORMALIZED",

            "CVM_CODE"
        ],

        how="left",

        validate="many_to_one"
    )
)

df_kpi_financial_panel[
    "BUSINESS_CLASS"
] = (

    df_kpi_financial_panel[
        "BUSINESS_CLASS"
    ].fillna("UNCLASSIFIED")
)

df_kpi_financial_panel[
    "CVM_SECTOR"
] = (

    df_kpi_financial_panel[
        "CVM_SECTOR"
    ].fillna("UNCLASSIFIED")
)

print(

    f"\nAnnual financial panel: "
    f"{df_kpi_financial_panel.shape}"
)


# ============================================================
# 14. ACCOUNT AVAILABILITY
# ============================================================

expected_metrics = sorted(

    df_kpi_account_rules[
        "FINANCIAL_METRIC"
    ].unique()
)

for metric in expected_metrics:

    if metric not in (
        df_kpi_financial_panel.columns
    ):

        df_kpi_financial_panel[
            metric
        ] = np.nan

df_kpi_account_coverage = pd.DataFrame({

    "FINANCIAL_METRIC": expected_metrics,

    "AVAILABLE_OBSERVATIONS": [

        int(

            df_kpi_financial_panel[
                metric
            ].notna().sum()
        )

        for metric in expected_metrics
    ]
})

df_kpi_account_coverage[
    "COVERAGE_PCT"
] = (

    df_kpi_account_coverage[
        "AVAILABLE_OBSERVATIONS"
    ]

    / len(df_kpi_financial_panel)

    * 100
)


# ============================================================
# 15. ACCOUNTING IDENTITY GATE
# ============================================================

balance_validation_columns = (

    filing_keys

    + ["VALIDATION_STATUS"]
)

df_kpi_balance_gate = (

    source_balance_validation.loc[

        source_balance_validation[
            "DOCUMENT_TYPE"
        ].eq("DFP"),

        balance_validation_columns

    ].copy()
)

df_kpi_balance_gate = (

    df_kpi_balance_gate.loc[

        ~df_kpi_balance_gate.duplicated(

            subset=filing_keys,

            keep=False
        )
    ]
)

df_kpi_balance_gate = (

    df_kpi_balance_gate.rename(

        columns={

            "VALIDATION_STATUS":
                "BALANCE_VALIDATION_STATUS"
        }
    )
)

df_kpi_financial_panel = (

    df_kpi_financial_panel.merge(

        df_kpi_balance_gate,

        on=filing_keys,

        how="left",

        validate="one_to_one"
    )
)

df_kpi_financial_panel[
    "BALANCE_APPROVED"
] = (

    df_kpi_financial_panel[
        "BALANCE_VALIDATION_STATUS"
    ].isin([

        "PASSED_EXACT",

        "PASSED_WITHIN_TOLERANCE"
    ])
)

print(

    f"\nApproved annual balance sheets: "
    f"{df_kpi_financial_panel['BALANCE_APPROVED'].sum():,}"
)


# ============================================================
# 16. COMPARATIVE BALANCE SHEETS
# ============================================================

# Use the comparative balance sheet from the same
# filing and reporting version.
#
# This avoids combining unrelated reporting versions.

comparative_metrics = {

    "BPA": {

        "1": (
            "OPENING_TOTAL_ASSETS",
            r"^ATIVO TOTAL$"
        ),

        "1.01.03": (
            "OPENING_RECEIVABLES",
            r"CONTAS A RECEBER"
        ),

        "1.01.04": (
            "OPENING_INVENTORIES",
            r"ESTOQUES"
        ),

        "1.01.01": (
            "OPENING_CASH",
            r"CAIXA E EQUIVALENTES"
        )
    },

    "BPP": {

        "2.03": (
            "OPENING_EQUITY",
            r"PATRIMONIO LIQUIDO"
        ),

        "2.01.02": (
            "OPENING_SUPPLIERS",
            r"FORNECEDORES"
        ),

        "2.01.04": (
            "OPENING_SHORT_TERM_DEBT",
            r"EMPRESTIMOS|FINANCIAMENTOS"
        ),

        "2.02.01": (
            "OPENING_LONG_TERM_DEBT",
            r"EMPRESTIMOS|FINANCIAMENTOS"
        )
    }
}

comparative_rules = []

for statement, accounts in (
    comparative_metrics.items()
):

    for code, rule in accounts.items():

        metric, pattern = rule

        comparative_rules.append({

            "STATEMENT_TYPE": statement,

            "ACCOUNT_CODE": code,

            "OPENING_METRIC": metric,

            "PATTERN": pattern
        })

df_kpi_comparative_rules = pd.DataFrame(
    comparative_rules
)

comparative_mask = (

    source_financial_valid[
        "DOCUMENT_TYPE"
    ].eq("DFP")

    & source_financial_valid[
        "IS_COMPARATIVE_EXERCISE"
    ]

    & source_financial_valid[
        "STATEMENT_TYPE"
    ].isin(["BPA", "BPP"])
)

comparative_columns = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "REFERENCE_DATE",

    "PERIOD_END",

    "REPORT_VERSION",

    "STATEMENT_TYPE",

    "ACCOUNT_CODE",

    "ACCOUNT_DESCRIPTION",

    "VALUE_BRL"
]

df_kpi_opening_accounts = (

    source_financial_valid.loc[

        comparative_mask,

        comparative_columns

    ].merge(

        df_kpi_comparative_rules,

        on=[

            "STATEMENT_TYPE",

            "ACCOUNT_CODE"
        ],

        how="inner"
    )
)

df_kpi_opening_accounts = (

    df_kpi_opening_accounts.loc[

        [

            bool(

                re.search(

                    pattern,

                    normalize_kpi_text(description)
                )
            )

            for pattern, description in zip(

                df_kpi_opening_accounts[
                    "PATTERN"
                ],

                df_kpi_opening_accounts[
                    "ACCOUNT_DESCRIPTION"
                ]
            )
        ]

    ].copy()
)

opening_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "REFERENCE_DATE",

    "REPORT_VERSION"
]

current_periods = (

    df_kpi_financial_panel[

        opening_keys

        + ["PERIOD_END"]

    ]

    .drop_duplicates()

    .rename(

        columns={

            "PERIOD_END":
                "CURRENT_PERIOD_END"
        }
    )
)

current_periods = (

    current_periods.loc[

        ~current_periods.duplicated(

            subset=opening_keys,

            keep=False
        )
    ]
)

df_kpi_opening_accounts = (

    df_kpi_opening_accounts.merge(

        current_periods,

        on=opening_keys,

        how="inner",

        validate="many_to_one"
    )
)

expected_opening_date = (

    df_kpi_opening_accounts[
        "CURRENT_PERIOD_END"
    ]

    - pd.DateOffset(years=1)
)

opening_date_difference = (

    df_kpi_opening_accounts[
        "PERIOD_END"
    ]

    - expected_opening_date

).dt.days.abs()

df_kpi_opening_accounts = (

    df_kpi_opening_accounts.loc[

        opening_date_difference.le(3)

    ].copy()
)

df_kpi_opening_accounts = (

    df_kpi_opening_accounts.drop_duplicates(

        subset=(

            opening_keys

            + [

                "PERIOD_END",

                "OPENING_METRIC",

                "VALUE_BRL"
            ]
        )
    )
)

opening_conflicts = (

    df_kpi_opening_accounts.duplicated(

        subset=(

            opening_keys

            + ["OPENING_METRIC"]
        ),

        keep=False
    )
)

df_kpi_opening_accounts = (

    df_kpi_opening_accounts.loc[
        ~opening_conflicts
    ].copy()
)

if not df_kpi_opening_accounts.empty:

    df_kpi_opening_panel = (

        df_kpi_opening_accounts.pivot(

            index=opening_keys,

            columns="OPENING_METRIC",

            values="VALUE_BRL"
        )

        .reset_index()
    )

    df_kpi_opening_panel.columns.name = None

    df_kpi_financial_panel = (

        df_kpi_financial_panel.merge(

            df_kpi_opening_panel,

            on=opening_keys,

            how="left",

            validate="many_to_one"
        )
    )

opening_metric_names = [

    "OPENING_TOTAL_ASSETS",

    "OPENING_EQUITY",

    "OPENING_RECEIVABLES",

    "OPENING_INVENTORIES",

    "OPENING_SUPPLIERS",

    "OPENING_CASH",

    "OPENING_SHORT_TERM_DEBT",

    "OPENING_LONG_TERM_DEBT"
]

for metric in opening_metric_names:

    if metric not in (
        df_kpi_financial_panel.columns
    ):

        df_kpi_financial_panel[
            metric
        ] = np.nan


# ============================================================
# 17. COMPANY SEGMENTATION
# ============================================================

df_kpi_non_financial = (

    df_kpi_financial_panel.loc[

        df_kpi_financial_panel[
            "BUSINESS_CLASS"
        ].eq("NON_FINANCIAL_PRELIMINARY")

        & df_kpi_financial_panel[
            "BALANCE_APPROVED"
        ]

    ].copy()
)

df_kpi_financial_institutions = (

    df_kpi_financial_panel.loc[

        df_kpi_financial_panel[
            "BUSINESS_CLASS"
        ].eq("FINANCIAL_PRELIMINARY")

        & df_kpi_financial_panel[
            "BALANCE_APPROVED"
        ]

    ].copy()
)

df_kpi_unclassified = (

    df_kpi_financial_panel.loc[

        df_kpi_financial_panel[
            "BUSINESS_CLASS"
        ].eq("UNCLASSIFIED")

    ].copy()
)

print("\nCOMPANY SEGMENTATION")

print(

    f"Non-financial observations: "
    f"{len(df_kpi_non_financial):,}"
)

print(

    f"Financial institution observations: "
    f"{len(df_kpi_financial_institutions):,}"
)

print(

    f"Unclassified observations: "
    f"{len(df_kpi_unclassified):,}"
)

if df_kpi_non_financial.empty:

    raise RuntimeError(
        "No eligible non-financial observations."
    )


# ============================================================
# 18. AVERAGE ACCOUNTING BALANCES
# ============================================================

df = df_kpi_non_financial

average_balance_rules = {

    "AVERAGE_ASSETS": (

        "TOTAL_ASSETS",

        "OPENING_TOTAL_ASSETS"
    ),

    "AVERAGE_EQUITY": (

        "TOTAL_EQUITY",

        "OPENING_EQUITY"
    ),

    "AVERAGE_RECEIVABLES": (

        "ACCOUNTS_RECEIVABLE",

        "OPENING_RECEIVABLES"
    ),

    "AVERAGE_INVENTORIES": (

        "INVENTORIES",

        "OPENING_INVENTORIES"
    ),

    "AVERAGE_SUPPLIERS": (

        "SUPPLIERS",

        "OPENING_SUPPLIERS"
    )
}

for metric, accounts in (
    average_balance_rules.items()
):

    closing_account, opening_account = accounts

    df[metric] = (

        df[closing_account]

        + df[opening_account]

    ) / 2


# ============================================================
# 19. PROFITABILITY
# ============================================================

df["ROA_PCT"] = (

    safe_divide(

        df["NET_INCOME"],

        df["AVERAGE_ASSETS"],

        positive_denominator=True
    )

    * 100
)

df["ROE_PCT"] = (

    safe_divide(

        df["NET_INCOME"],

        df["AVERAGE_EQUITY"],

        positive_denominator=True
    )

    * 100
)

df["GROSS_MARGIN_PCT"] = (

    safe_divide(

        df["GROSS_PROFIT"],

        df["REVENUE"],

        positive_denominator=True
    )

    * 100
)

df["EBIT_MARGIN_PCT"] = (

    safe_divide(

        df["EBIT"],

        df["REVENUE"],

        positive_denominator=True
    )

    * 100
)

df["NET_MARGIN_PCT"] = (

    safe_divide(

        df["NET_INCOME"],

        df["REVENUE"],

        positive_denominator=True
    )

    * 100
)


# ============================================================
# 20. LIQUIDITY RATIOS
# ============================================================

df["CURRENT_RATIO"] = safe_divide(

    df["CURRENT_ASSETS"],

    df["CURRENT_LIABILITIES"],

    positive_denominator=True
)

df["QUICK_RATIO"] = safe_divide(

    df["CURRENT_ASSETS"]

    - df["INVENTORIES"],

    df["CURRENT_LIABILITIES"],

    positive_denominator=True
)

df["CASH_RATIO"] = safe_divide(

    df["CASH"],

    df["CURRENT_LIABILITIES"],

    positive_denominator=True
)


# ============================================================
# 21. DEBT AND LEVERAGE
# ============================================================

df["GROSS_DEBT"] = strict_sum(

    df["SHORT_TERM_DEBT"],

    df["LONG_TERM_DEBT"]
)

df["NET_DEBT"] = (

    df["GROSS_DEBT"]

    - df["CASH"]
)

df["TOTAL_LIABILITIES"] = strict_sum(

    df["CURRENT_LIABILITIES"],

    df["NON_CURRENT_LIABILITIES"]
)

df["DEBT_TO_EQUITY"] = safe_divide(

    df["GROSS_DEBT"],

    df["TOTAL_EQUITY"],

    positive_denominator=True
)

df["DEBT_TO_ASSETS_PCT"] = (

    safe_divide(

        df["GROSS_DEBT"],

        df["TOTAL_ASSETS"],

        positive_denominator=True
    )

    * 100
)

df["LIABILITIES_TO_ASSETS_PCT"] = (

    safe_divide(

        df["TOTAL_LIABILITIES"],

        df["TOTAL_ASSETS"],

        positive_denominator=True
    )

    * 100
)

df["FINANCIAL_EXPENSE_COVERAGE_PROXY"] = (

    safe_divide(

        df["EBIT"],

        -df["FINANCIAL_EXPENSES"],

        positive_denominator=True
    )
)

# Financial expenses are not necessarily
# equivalent to pure interest expenses.


# ============================================================
# 22. INVESTED CAPITAL AND ROIC SCENARIO
# ============================================================

df["CLOSING_INVESTED_CAPITAL_PROXY"] = (

    df["TOTAL_EQUITY"]

    + df["GROSS_DEBT"]

    - df["CASH"]
)

df["OPENING_INVESTED_CAPITAL_PROXY"] = (

    df["OPENING_EQUITY"]

    + df["OPENING_SHORT_TERM_DEBT"]

    + df["OPENING_LONG_TERM_DEBT"]

    - df["OPENING_CASH"]
)

df["AVERAGE_INVESTED_CAPITAL_PROXY"] = (

    df["CLOSING_INVESTED_CAPITAL_PROXY"]

    + df["OPENING_INVESTED_CAPITAL_PROXY"]

) / 2

df["NOPAT_SCENARIO"] = (

    df["EBIT"]

    * (1 - TAX_RATE_SCENARIO)
)

df["ROIC_SCENARIO_PCT"] = (

    safe_divide(

        df["NOPAT_SCENARIO"],

        df["AVERAGE_INVESTED_CAPITAL_PROXY"],

        positive_denominator=True
    )

    * 100
)

df["ROIC_STATUS"] = (

    "PRELIMINARY_34_PERCENT_TAX_SCENARIO"
)


# ============================================================
# 23. WORKING CAPITAL
# ============================================================

df["WORKING_CAPITAL"] = (

    df["CURRENT_ASSETS"]

    - df["CURRENT_LIABILITIES"]
)

df["OPERATING_WORKING_CAPITAL_PROXY"] = (

    df["ACCOUNTS_RECEIVABLE"]

    + df["INVENTORIES"]

    - df["SUPPLIERS"]
)

df["WORKING_CAPITAL_TO_REVENUE_PCT"] = (

    safe_divide(

        df["WORKING_CAPITAL"],

        df["REVENUE"],

        positive_denominator=True
    )

    * 100
)


# ============================================================
# 24. CASH CONVERSION CYCLE
# ============================================================

df["COST_OF_SALES_POSITIVE"] = (

    -df["COST_OF_SALES"]
).where(

    df["COST_OF_SALES"] < 0
)

df["DSO_DAYS"] = (

    safe_divide(

        df["AVERAGE_RECEIVABLES"],

        df["REVENUE"],

        positive_denominator=True
    )

    * DAYS_PER_YEAR
)

df["DIO_DAYS"] = (

    safe_divide(

        df["AVERAGE_INVENTORIES"],

        df["COST_OF_SALES_POSITIVE"],

        positive_denominator=True
    )

    * DAYS_PER_YEAR
)

df["DPO_PROXY_DAYS"] = (

    safe_divide(

        df["AVERAGE_SUPPLIERS"],

        df["COST_OF_SALES_POSITIVE"],

        positive_denominator=True
    )

    * DAYS_PER_YEAR
)

df["CCC_PROXY_DAYS"] = (

    df["DSO_DAYS"]

    + df["DIO_DAYS"]

    - df["DPO_PROXY_DAYS"]
)

# DPO uses cost of sales as a proxy for purchases.
# Therefore CCC is also classified as a proxy.


# ============================================================
# 25. OPERATING EFFICIENCY
# ============================================================

df["ASSET_TURNOVER"] = safe_divide(

    df["REVENUE"],

    df["AVERAGE_ASSETS"],

    positive_denominator=True
)

df["EQUITY_MULTIPLIER"] = safe_divide(

    df["AVERAGE_ASSETS"],

    df["AVERAGE_EQUITY"],

    positive_denominator=True
)

df["DUPONT_ROE_PCT"] = (

    df["NET_MARGIN_PCT"]

    * df["ASSET_TURNOVER"]

    * df["EQUITY_MULTIPLIER"]
)

df["DUPONT_DIFFERENCE_PP"] = (

    df["ROE_PCT"]

    - df["DUPONT_ROE_PCT"]
)


# ============================================================
# 26. CASH FLOW VALIDATION GATE
# ============================================================

df_kpi_cash_gate = (

    source_cash_validation.loc[

        source_cash_validation[
            "DOCUMENT_TYPE"
        ].eq("DFP"),

        filing_keys

        + [

            "STATEMENT_TYPE",

            "VALIDATION_STATUS"
        ]

    ].copy()
)

selected_cash_methods = (

    df_kpi_cash_accounts[

        filing_keys

        + ["STATEMENT_TYPE"]

    ].drop_duplicates()
)

df_kpi_cash_gate = (

    df_kpi_cash_gate.merge(

        selected_cash_methods,

        on=(

            filing_keys

            + ["STATEMENT_TYPE"]
        ),

        how="inner"
    )
)

df_kpi_cash_gate = (

    df_kpi_cash_gate.loc[

        ~df_kpi_cash_gate.duplicated(

            subset=filing_keys,

            keep=False
        )
    ]
)

df_kpi_cash_gate = (

    df_kpi_cash_gate.rename(

        columns={

            "VALIDATION_STATUS":
                "CASH_VALIDATION_STATUS"
        }
    )
)

df = df.merge(

    df_kpi_cash_gate[

        filing_keys

        + ["CASH_VALIDATION_STATUS"]
    ],

    on=filing_keys,

    how="left",

    validate="one_to_one"
)

df["CASH_FLOW_APPROVED"] = (

    df["CASH_VALIDATION_STATUS"].isin([

        "PASSED_EXACT",

        "PASSED_WITHIN_TOLERANCE"
    ])
)

df["VALIDATED_OPERATING_CASH_FLOW"] = (

    df["OPERATING_CASH_FLOW"].where(

        df["CASH_FLOW_APPROVED"]
    )
)


# ============================================================
# 27. CASH FLOW PERFORMANCE
# ============================================================

df["OCF_MARGIN_PCT"] = (

    safe_divide(

        df["VALIDATED_OPERATING_CASH_FLOW"],

        df["REVENUE"],

        positive_denominator=True
    )

    * 100
)

df["CASH_CONVERSION_RATIO"] = (

    safe_divide(

        df["VALIDATED_OPERATING_CASH_FLOW"],

        df["NET_INCOME"],

        positive_denominator=True
    )
)

df["OCF_TO_DEBT"] = safe_divide(

    df["VALIDATED_OPERATING_CASH_FLOW"],

    df["GROSS_DEBT"],

    positive_denominator=True
)


# ============================================================
# 28. EBITDA AND FREE CASH FLOW GATES
# ============================================================

# Do not assume depreciation or CAPEX is zero.
# Do not use total investing cash flow as CAPEX.
#
# These metrics remain unavailable until the
# non-standard accounting accounts are approved.

df["DEPRECIATION_AMORTIZATION"] = np.nan

df["EBITDA"] = np.nan

df["EBITDA_MARGIN_PCT"] = np.nan

df["NET_DEBT_TO_EBITDA"] = np.nan

df["CAPEX"] = np.nan

df["FREE_CASH_FLOW"] = np.nan

df["INTEREST_COVERAGE"] = np.nan

df["EBITDA_STATUS"] = (
    "PENDING_DEPRECIATION_VALIDATION"
)

df["FCF_STATUS"] = (
    "PENDING_CAPEX_VALIDATION"
)

df["INTEREST_COVERAGE_STATUS"] = (
    "PENDING_INTEREST_EXPENSE_VALIDATION"
)


# ============================================================
# 29. COMPARATIVE INCOME STATEMENTS
# ============================================================

growth_rules = pd.DataFrame([

    {

        "ACCOUNT_CODE": "3.01",

        "GROWTH_METRIC": "PRIOR_REVENUE",

        "PATTERN": r"RECEITA DE VENDA"
    },

    {

        "ACCOUNT_CODE": "3.05",

        "GROWTH_METRIC": "PRIOR_EBIT",

        "PATTERN":

            r"RESULTADO ANTES DO RESULTADO "
            r"FINANCEIRO E DOS TRIBUTOS"
    },

    {

        "ACCOUNT_CODE": "3.11",

        "GROWTH_METRIC": "PRIOR_NET_INCOME",

        "PATTERN":

            r"LUCRO.*PREJUIZO.*PERIODO"
    }
])

growth_mask = (

    source_financial_valid[
        "DOCUMENT_TYPE"
    ].eq("DFP")

    & source_financial_valid[
        "STATEMENT_TYPE"
    ].eq("DRE")

    & source_financial_valid[
        "IS_COMPARATIVE_EXERCISE"
    ]

    & source_financial_valid[
        "PERIOD_TYPE"
    ].eq("ANNUAL")
)

growth_columns = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "REFERENCE_DATE",

    "REPORT_VERSION",

    "PERIOD_END",

    "ACCOUNT_CODE",

    "ACCOUNT_DESCRIPTION",

    "VALUE_BRL"
]

df_kpi_growth_accounts = (

    source_financial_valid.loc[

        growth_mask,

        growth_columns

    ].merge(

        growth_rules,

        on="ACCOUNT_CODE",

        how="inner"
    )
)

growth_semantic_mask = [

    bool(

        re.search(

            pattern,

            normalize_kpi_text(description)
        )
    )

    for pattern, description in zip(

        df_kpi_growth_accounts["PATTERN"],

        df_kpi_growth_accounts[
            "ACCOUNT_DESCRIPTION"
        ]
    )
]

df_kpi_growth_accounts = (

    df_kpi_growth_accounts.loc[
        growth_semantic_mask
    ].copy()
)

df_kpi_growth_accounts = (

    df_kpi_growth_accounts.merge(

        current_periods,

        on=opening_keys,

        how="inner",

        validate="many_to_one"
    )
)

expected_prior_date = (

    df_kpi_growth_accounts[
        "CURRENT_PERIOD_END"
    ]

    - pd.DateOffset(years=1)
)

growth_date_difference = (

    df_kpi_growth_accounts[
        "PERIOD_END"
    ]

    - expected_prior_date

).dt.days.abs()

df_kpi_growth_accounts = (

    df_kpi_growth_accounts.loc[

        growth_date_difference.le(3)

    ].copy()
)

df_kpi_growth_accounts = (

    df_kpi_growth_accounts.drop_duplicates(

        subset=(

            opening_keys

            + [

                "GROWTH_METRIC",

                "VALUE_BRL"
            ]
        )
    )
)

growth_conflicts = (

    df_kpi_growth_accounts.duplicated(

        subset=(

            opening_keys

            + ["GROWTH_METRIC"]
        ),

        keep=False
    )
)

df_kpi_growth_accounts = (

    df_kpi_growth_accounts.loc[
        ~growth_conflicts
    ].copy()
)

if not df_kpi_growth_accounts.empty:

    df_kpi_growth_panel = (

        df_kpi_growth_accounts.pivot(

            index=opening_keys,

            columns="GROWTH_METRIC",

            values="VALUE_BRL"
        )

        .reset_index()
    )

    df_kpi_growth_panel.columns.name = None

    df = df.merge(

        df_kpi_growth_panel,

        on=opening_keys,

        how="left",

        validate="many_to_one"
    )

for metric in [

    "PRIOR_REVENUE",

    "PRIOR_EBIT",

    "PRIOR_NET_INCOME"
]:

    if metric not in df.columns:

        df[metric] = np.nan


# ============================================================
# 30. CORPORATE GROWTH
# ============================================================

growth_calculations = {

    "REVENUE_GROWTH_PCT": (

        "REVENUE",

        "PRIOR_REVENUE"
    ),

    "EBIT_GROWTH_PCT": (

        "EBIT",

        "PRIOR_EBIT"
    ),

    "NET_INCOME_GROWTH_PCT": (

        "NET_INCOME",

        "PRIOR_NET_INCOME"
    )
}

for metric, accounts in (
    growth_calculations.items()
):

    current, previous = accounts

    df[metric] = (

        safe_divide(

            df[current]

            - df[previous],

            df[previous],

            positive_denominator=True
        )

        * 100
    )

df["EBITDA_GROWTH_PCT"] = np.nan


# ============================================================
# 31. FINANCIAL INSTITUTION METRICS
# ============================================================

# Do not apply industrial working capital,
# EBITDA or cash conversion cycle to banks.

bank_df = df_kpi_financial_institutions

bank_df["EQUITY_TO_ASSETS_PCT"] = (

    safe_divide(

        bank_df["TOTAL_EQUITY"],

        bank_df["TOTAL_ASSETS"],

        positive_denominator=True
    )

    * 100
)

bank_df["AVERAGE_ASSETS"] = (

    bank_df["TOTAL_ASSETS"]

    + bank_df["OPENING_TOTAL_ASSETS"]

) / 2

bank_df["AVERAGE_EQUITY"] = (

    bank_df["TOTAL_EQUITY"]

    + bank_df["OPENING_EQUITY"]

) / 2

bank_df["ROA_PCT"] = (

    safe_divide(

        bank_df["NET_INCOME"],

        bank_df["AVERAGE_ASSETS"],

        positive_denominator=True
    )

    * 100
)

bank_df["ROE_PCT"] = (

    safe_divide(

        bank_df["NET_INCOME"],

        bank_df["AVERAGE_EQUITY"],

        positive_denominator=True
    )

    * 100
)

bank_df["NIM_PCT"] = np.nan

bank_df["BASEL_RATIO_PCT"] = np.nan

bank_df["NPL_RATIO_PCT"] = np.nan

bank_df["EFFICIENCY_RATIO_PCT"] = np.nan

bank_df["BANKING_MODEL_STATUS"] = (

    "PRELIMINARY_DEDICATED_MODEL_REQUIRED"
)

df_kpi_banking = bank_df.copy()


# ============================================================
# 32. FINAL KPI DATASET
# ============================================================

df["KPI_SCOPE"] = "ANNUAL_DFP"

df["KPI_STATUS"] = "DESCRIPTIVE_PRELIMINARY"

df["PUBLICATION_DATE"] = pd.NaT

df["POINT_IN_TIME_READY"] = False

df["ML_READY"] = False

df_kpi_corporate = df.copy()

KPI_COLUMNS = [

    "ROIC_SCENARIO_PCT",

    "ROE_PCT",

    "ROA_PCT",

    "GROSS_MARGIN_PCT",

    "EBIT_MARGIN_PCT",

    "NET_MARGIN_PCT",

    "EBITDA_MARGIN_PCT",

    "CURRENT_RATIO",

    "QUICK_RATIO",

    "CASH_RATIO",

    "GROSS_DEBT",

    "NET_DEBT",

    "DEBT_TO_EQUITY",

    "DEBT_TO_ASSETS_PCT",

    "LIABILITIES_TO_ASSETS_PCT",

    "NET_DEBT_TO_EBITDA",

    "INTEREST_COVERAGE",

    "FINANCIAL_EXPENSE_COVERAGE_PROXY",

    "WORKING_CAPITAL",

    "OPERATING_WORKING_CAPITAL_PROXY",

    "DSO_DAYS",

    "DIO_DAYS",

    "DPO_PROXY_DAYS",

    "CCC_PROXY_DAYS",

    "ASSET_TURNOVER",

    "EQUITY_MULTIPLIER",

    "DUPONT_ROE_PCT",

    "VALIDATED_OPERATING_CASH_FLOW",

    "OCF_MARGIN_PCT",

    "CASH_CONVERSION_RATIO",

    "OCF_TO_DEBT",

    "EBITDA",

    "CAPEX",

    "FREE_CASH_FLOW",

    "REVENUE_GROWTH_PCT",

    "EBIT_GROWTH_PCT",

    "NET_INCOME_GROWTH_PCT",

    "EBITDA_GROWTH_PCT"
]

print(

    f"\nCorporate KPI panel: "
    f"{df_kpi_corporate.shape}"
)

print(

    f"Financial institution panel: "
    f"{df_kpi_banking.shape}"
)


# ============================================================
# 33. KPI COVERAGE AND QUALITY
# ============================================================

coverage_records = []

for metric in KPI_COLUMNS:

    series = df_kpi_corporate[metric]

    available = int(
        series.notna().sum()
    )

    coverage = (

        available

        / len(df_kpi_corporate)

        * 100
    )

    if available == 0:

        status = "UNAVAILABLE"

    elif (

        "PROXY" in metric

        or "SCENARIO" in metric
    ):

        status = "PRELIMINARY_PROXY"

    else:

        status = "CALCULATED"

    coverage_records.append({

        "KPI": metric,

        "AVAILABLE_OBSERVATIONS": available,

        "MISSING_OBSERVATIONS":

            len(series) - available,

        "COVERAGE_PCT": coverage,

        "STATUS": status
    })

df_kpi_coverage = pd.DataFrame(
    coverage_records
)

print("\n" + "=" * 90)
print("KPI COVERAGE")
print("=" * 90)

print(
    df_kpi_coverage.to_string(
        index=False
    )
)


# ============================================================
# 34. KPI VALIDATION
# ============================================================

validation_records = []

dupont_values = (

    df_kpi_corporate[
        "DUPONT_DIFFERENCE_PP"
    ].dropna()
)

validation_records.append({

    "CHECK": "DuPont ROE mathematical identity",

    "OBSERVATIONS": len(dupont_values),

    "PASSED": int(

        dupont_values.abs().le(
            0.000001
        ).sum()
    )
})

finite_values = (

    df_kpi_corporate[
        KPI_COLUMNS
    ].to_numpy(dtype=float)
)

validation_records.append({

    "CHECK": "No infinite KPI values",

    "OBSERVATIONS": finite_values.size,

    "PASSED": int(

        (~np.isinf(finite_values)).sum()
    )
})

liquidity_mask = (

    df_kpi_corporate[
        "CURRENT_RATIO"
    ].notna()

    & df_kpi_corporate[
        "QUICK_RATIO"
    ].notna()
)

liquidity_test = (

    df_kpi_corporate.loc[

        liquidity_mask,

        "CURRENT_RATIO"
    ]

    >= df_kpi_corporate.loc[

        liquidity_mask,

        "QUICK_RATIO"
    ]
)

validation_records.append({

    "CHECK": "Current ratio >= quick ratio",

    "OBSERVATIONS": len(liquidity_test),

    "PASSED": int(
        liquidity_test.sum()
    )
})

df_kpi_validation = pd.DataFrame(
    validation_records
)

df_kpi_validation["FAILED"] = (

    df_kpi_validation["OBSERVATIONS"]

    - df_kpi_validation["PASSED"]
)

df_kpi_validation["PASS_RATE_PCT"] = (

    safe_divide(

        df_kpi_validation["PASSED"],

        df_kpi_validation["OBSERVATIONS"]
    )

    * 100
)

print("\nKPI VALIDATION")

print(
    df_kpi_validation.to_string(
        index=False
    )
)


# ============================================================
# 35. LATEST ANNUAL OBSERVATIONS
# ============================================================

df_kpi_latest = (

    df_kpi_corporate.sort_values(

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

print(

    f"\nLatest annual companies: "
    f"{len(df_kpi_latest):,}"
)


# ============================================================
# 36. SECTOR FINANCIAL PERFORMANCE
# ============================================================

sector_metrics = [

    "ROIC_SCENARIO_PCT",

    "ROE_PCT",

    "ROA_PCT",

    "GROSS_MARGIN_PCT",

    "EBIT_MARGIN_PCT",

    "NET_MARGIN_PCT",

    "CURRENT_RATIO",

    "DEBT_TO_EQUITY",

    "CCC_PROXY_DAYS",

    "REVENUE_GROWTH_PCT"
]

df_kpi_sector_summary = (

    df_kpi_latest

    .groupby(
        "CVM_SECTOR"
    )[sector_metrics]

    .median()
)

df_kpi_sector_counts = (

    df_kpi_latest

    .groupby(
        "CVM_SECTOR"
    )["CNPJ_NORMALIZED"]

    .nunique()

    .rename("COMPANIES")
)

df_kpi_sector_summary = (

    df_kpi_sector_summary.join(

        df_kpi_sector_counts
    )

    .reset_index()
)


# ============================================================
# 37. KPI CORRELATION MATRIX
# ============================================================

correlation_metrics = [

    "ROIC_SCENARIO_PCT",

    "ROE_PCT",

    "ROA_PCT",

    "GROSS_MARGIN_PCT",

    "EBIT_MARGIN_PCT",

    "NET_MARGIN_PCT",

    "CURRENT_RATIO",

    "QUICK_RATIO",

    "CASH_RATIO",

    "DEBT_TO_EQUITY",

    "DEBT_TO_ASSETS_PCT",

    "DSO_DAYS",

    "DIO_DAYS",

    "DPO_PROXY_DAYS",

    "CCC_PROXY_DAYS",

    "ASSET_TURNOVER",

    "OCF_MARGIN_PCT",

    "REVENUE_GROWTH_PCT"
]

eligible_correlation_metrics = [

    metric

    for metric in correlation_metrics

    if (

        df_kpi_latest[metric]

        .notna()

        .sum()

        >= MINIMUM_CORRELATION_OBSERVATIONS
    )

    and (

        df_kpi_latest[metric]

        .nunique()

        > 1
    )
]

df_kpi_correlation = (

    df_kpi_latest[
        eligible_correlation_metrics
    ]

    .corr(

        method="spearman",

        min_periods=(
            MINIMUM_CORRELATION_OBSERVATIONS
        )
    )
)

correlation_availability = (

    df_kpi_latest[
        eligible_correlation_metrics
    ]

    .notna()

    .astype("int64")
)

df_kpi_correlation_counts = (

    correlation_availability.T

    @ correlation_availability
)


# ============================================================
# 38. KPI READINESS
# ============================================================

df_kpi_readiness = pd.DataFrame([

    (
        "Annual financial panel",
        "AVAILABLE"
    ),

    (
        "Semantic account screening",
        "PRELIMINARY"
    ),

    (
        "Profitability ratios",
        "AVAILABLE_WITH_COVERAGE_LIMITS"
    ),

    (
        "Liquidity ratios",
        "AVAILABLE_WITH_COVERAGE_LIMITS"
    ),

    (
        "Financial leverage",
        "PRELIMINARY"
    ),

    (
        "ROIC",
        "TAX_SCENARIO_PROXY"
    ),

    (
        "Cash conversion cycle",
        "PROXY"
    ),

    (
        "EBITDA",
        "PENDING"
    ),

    (
        "CAPEX",
        "PENDING"
    ),

    (
        "Free cash flow",
        "PENDING"
    ),

    (
        "Interest coverage",
        "PENDING"
    ),

    (
        "Banking-specific indicators",
        "PENDING"
    ),

    (
        "Quarterly KPI model",
        "PENDING"
    ),

    (
        "Point-in-time integration",
        "PENDING"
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
# 39. PLOT CONFIGURATION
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

generated_kpi_plots = []

skipped_kpi_plots = []


def finalize_kpi_plot(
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

    generated_kpi_plots.append(
        filename
    )

    plt.show()

    plt.close(figure)


def skip_kpi_plot(
    filename,
    reason
):

    skipped_kpi_plots.append({

        "PLOT": filename,

        "REASON": reason
    })

    print(

        f"Plot skipped: {filename} "

        f"| {reason}"
    )


def company_ranking_plot(

    metric,

    title,

    xlabel,

    filename,

    scale=1.0
):

    data = (

        df_kpi_latest[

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

        skip_kpi_plot(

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

    ax.set_title(title)

    ax.set_xlabel(xlabel)

    ax.set_ylabel("Company")

    finalize_kpi_plot(
        fig,
        filename
    )


def distribution_plot(

    metrics,

    title,

    xlabel,

    filename
):

    available = [

        metric

        for metric in metrics

        if df_kpi_latest[
            metric
        ].notna().any()
    ]

    if not available:

        skip_kpi_plot(

            filename,

            "No eligible observations"
        )

        return

    plot_data = (

        df_kpi_latest[
            available
        ]

        .melt(

            var_name="KPI",

            value_name="VALUE"
        )

        .dropna()
    )

    fig, ax = plt.subplots(
        figsize=(13, 8)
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

    finalize_kpi_plot(
        fig,
        filename
    )


# ============================================================
# 40. PLOT 37 - KPI DATA COVERAGE
# ============================================================

plot_data = (

    df_kpi_coverage.sort_values(
        "COVERAGE_PCT"
    )
)

fig, ax = plt.subplots(
    figsize=(15, 13)
)

ax.barh(

    plot_data["KPI"],

    plot_data["COVERAGE_PCT"],

    color="#2A9D8F"
)

ax.set_xlim(0, 105)

ax.set_title(
    "Financial KPI Data Coverage"
)

ax.set_xlabel(
    "Available Observations (%)"
)

finalize_kpi_plot(

    fig,

    "37_financial_kpi_coverage.png"
)


# ============================================================
# 41. PLOT 38 - ROIC
# ============================================================

company_ranking_plot(

    "ROIC_SCENARIO_PCT",

    "Return on Invested Capital - Tax Scenario",

    "ROIC Scenario (%)",

    "38_roic_scenario.png"
)


# ============================================================
# 42. PLOT 39 - ROE
# ============================================================

company_ranking_plot(

    "ROE_PCT",

    "Return on Equity - Annual Performance",

    "ROE (%)",

    "39_return_on_equity.png"
)


# ============================================================
# 43. PLOT 40 - ROA
# ============================================================

company_ranking_plot(

    "ROA_PCT",

    "Return on Assets - Annual Performance",

    "ROA (%)",

    "40_return_on_assets.png"
)


# ============================================================
# 44. PLOT 41 - PROFITABILITY MARGINS
# ============================================================

distribution_plot(

    [

        "GROSS_MARGIN_PCT",

        "EBIT_MARGIN_PCT",

        "NET_MARGIN_PCT"
    ],

    "Corporate Profitability Margin Distribution",

    "Profitability Margin (%)",

    "41_profitability_margins.png"
)


# ============================================================
# 45. PLOT 42 - EBIT PERFORMANCE
# ============================================================

company_ranking_plot(

    "EBIT",

    "Annual EBIT Performance",

    "EBIT (BRL Millions)",

    "42_ebit_performance.png",

    scale=1000000
)


# ============================================================
# 46. PLOT 43 - LIQUIDITY
# ============================================================

distribution_plot(

    [

        "CURRENT_RATIO",

        "QUICK_RATIO",

        "CASH_RATIO"
    ],

    "Corporate Liquidity Ratio Distribution",

    "Liquidity Ratio (x)",

    "43_corporate_liquidity.png"
)


# ============================================================
# 47. PLOT 44 - FINANCIAL LEVERAGE
# ============================================================

company_ranking_plot(

    "DEBT_TO_EQUITY",

    "Corporate Financial Leverage",

    "Debt-to-Equity Ratio (x)",

    "44_financial_leverage.png"
)


# ============================================================
# 48. PLOT 45 - NET DEBT
# ============================================================

company_ranking_plot(

    "NET_DEBT",

    "Corporate Net Debt Exposure",

    "Net Debt (BRL Millions)",

    "45_net_debt_exposure.png",

    scale=1000000
)


# ============================================================
# 49. PLOT 46 - FINANCIAL EXPENSE COVERAGE
# ============================================================

company_ranking_plot(

    "FINANCIAL_EXPENSE_COVERAGE_PROXY",

    "Financial Expense Coverage - Proxy",

    "EBIT / Financial Expenses (x)",

    "46_financial_expense_coverage.png"
)


# ============================================================
# 50. PLOT 47 - WORKING CAPITAL
# ============================================================

company_ranking_plot(

    "WORKING_CAPITAL",

    "Corporate Working Capital",

    "Working Capital (BRL Millions)",

    "47_working_capital.png",

    scale=1000000
)


# ============================================================
# 51. PLOT 48 - OPERATING CYCLE
# ============================================================

distribution_plot(

    [

        "DSO_DAYS",

        "DIO_DAYS",

        "DPO_PROXY_DAYS"
    ],

    "Corporate Operating Cycle Distribution",

    "Days",

    "48_operating_cycle.png"
)


# ============================================================
# 52. PLOT 49 - CASH CONVERSION CYCLE
# ============================================================

distribution_plot(

    ["CCC_PROXY_DAYS"],

    "Cash Conversion Cycle - Purchases Proxy",

    "Days",

    "49_cash_conversion_cycle.png"
)


# ============================================================
# 53. PLOT 50 - OPERATING CASH FLOW
# ============================================================

company_ranking_plot(

    "VALIDATED_OPERATING_CASH_FLOW",

    "Validated Operating Cash Flow",

    "Operating Cash Flow (BRL Millions)",

    "50_operating_cash_flow.png",

    scale=1000000
)


# ============================================================
# 54. PLOT 51 - CAPEX ACCOUNT DISCOVERY
# ============================================================

# No FCF ranking until CAPEX is validated.

if not df_kpi_capex_candidates.empty:

    plot_data = (

        df_kpi_capex_candidates

        .groupby(
            "NORMALIZED_DESCRIPTION"
        )

        .size()

        .nlargest(15)

        .sort_values()
    )

    fig, ax = plt.subplots(
        figsize=(15, 9)
    )

    plot_data.plot(

        kind="barh",

        ax=ax,

        color="#E9C46A"
    )

    ax.set_title(

        "CAPEX Account Discovery - "

        "Pending Validation"
    )

    ax.set_xlabel(
        "Candidate Accounting Records"
    )

    ax.set_ylabel(
        "Accounting Description"
    )

    finalize_kpi_plot(

        fig,

        "51_capex_account_discovery.png"
    )

else:

    skip_kpi_plot(

        "51_capex_account_discovery.png",

        "No CAPEX candidates available"
    )


# ============================================================
# 55. PLOT 52 - CORPORATE GROWTH
# ============================================================

distribution_plot(

    [

        "REVENUE_GROWTH_PCT",

        "EBIT_GROWTH_PCT",

        "NET_INCOME_GROWTH_PCT"
    ],

    "Annual Corporate Growth Distribution",

    "Year-over-Year Growth (%)",

    "52_corporate_growth.png"
)


# ============================================================
# 56. PLOT 53 - SECTOR PERFORMANCE
# ============================================================

sector_plot = (

    df_kpi_sector_summary.loc[

        df_kpi_sector_summary[
            "COMPANIES"
        ].ge(5)

    ].copy()
)

sector_plot = (

    sector_plot.dropna(

        subset=["ROE_PCT"]
    )

    .nlargest(
        15,
        "ROE_PCT"
    )

    .sort_values("ROE_PCT")
)

if not sector_plot.empty:

    fig, ax = plt.subplots(
        figsize=(15, 9)
    )

    ax.barh(

        sector_plot["CVM_SECTOR"],

        sector_plot["ROE_PCT"],

        color="#457B9D"
    )

    ax.set_title(

        "Sector Financial Performance - "

        "Median ROE"
    )

    ax.set_xlabel(
        "Median ROE (%)"
    )

    finalize_kpi_plot(

        fig,

        "53_sector_financial_performance.png"
    )

else:

    skip_kpi_plot(

        "53_sector_financial_performance.png",

        "Insufficient sector coverage"
    )


# ============================================================
# 57. PLOT 54 - KPI CORRELATION HEATMAP
# ============================================================

if len(df_kpi_correlation.columns) >= 2:

    fig, ax = plt.subplots(
        figsize=(16, 13)
    )

    upper_triangle = np.triu(

        np.ones_like(

            df_kpi_correlation,

            dtype=bool
        ),

        k=1
    )

    sns.heatmap(

        df_kpi_correlation,

        mask=upper_triangle,

        cmap="RdBu_r",

        center=0,

        vmin=-1,

        vmax=1,

        annot=True,

        fmt=".2f",

        linewidths=0.4,

        square=True,

        annot_kws={
            "size": 8
        },

        ax=ax
    )

    ax.set_title(

        "Financial KPI Spearman "

        "Correlation Matrix"
    )

    finalize_kpi_plot(

        fig,

        "54_financial_kpi_correlation.png"
    )

else:

    skip_kpi_plot(

        "54_financial_kpi_correlation.png",

        "Insufficient correlation coverage"
    )


# ============================================================
# 58. PLOT 55 - KPI VALIDATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(14, 7)
)

plot_data = (

    df_kpi_validation.dropna(

        subset=["PASS_RATE_PCT"]
    )
)

ax.barh(

    plot_data["CHECK"],

    plot_data["PASS_RATE_PCT"],

    color="#2A9D8F"
)

ax.set_xlim(0, 105)

ax.set_title(
    "Financial KPI Mathematical Validation"
)

ax.set_xlabel(
    "Validation Pass Rate (%)"
)

finalize_kpi_plot(

    fig,

    "55_financial_kpi_validation.png"
)


# ============================================================
# 59. TECHNICAL BACKLOG
# ============================================================

kpi_backlog_entries = [

    "SCRIPT 06: Validate depreciation and amortization "
    "accounts before calculating EBITDA.",

    "SCRIPT 06: Validate CAPEX accounts and hierarchical "
    "account aggregation before calculating FCF.",

    "SCRIPT 06: Validate interest-only expenses before "
    "calculating interest coverage.",

    "SCRIPT 06: Replace the ROIC 34% tax scenario with "
    "a validated company-specific tax methodology.",

    "SCRIPT 06: Review invested capital and net debt "
    "definitions, including leases and financial assets.",

    "SCRIPT 06: Validate purchases for DPO and CCC.",

    "SCRIPT 06: Validate comparative opening balances "
    "and historical accounting versions.",

    "SCRIPT 06: Expand the annual model to historical "
    "DFP and standalone quarterly ITR observations.",

    "SCRIPT 06: Validate sector-specific accounting "
    "definitions and company classifications.",

    "SCRIPT 06: Develop banking-specific NIM, NPL, "
    "capital adequacy and efficiency metrics.",

    "SCRIPT 06: Review extreme ratios and outliers "
    "without automatic financial data imputation.",

    "SCRIPT 06: Validate original publication dates "
    "before predictive feature construction.",

    "SCRIPT 06: Verify all semantic account matches "
    "before production valuation.",

    "SCRIPT 06: Validate ticker-to-CVM mapping before "
    "combining market and accounting indicators.",

    "SCRIPT 06: Review sector medians across compatible "
    "fiscal reporting periods."
]

backlog_path = (

    CONFIG_DIR

    / "TECHNICAL_BACKLOG.txt"
)

if SAVE_OUTPUTS:

    existing_text = (

        backlog_path.read_text(
            encoding="utf-8-sig"
        )

        if backlog_path.exists()

        else ""
    )

    existing_entries = set(

        line.strip()

        for line in existing_text.splitlines()
    )

    new_entries = [

        entry

        for entry in kpi_backlog_entries

        if entry not in existing_entries
    ]

    if new_entries:

        with backlog_path.open(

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
# 60. REPORT EXPORTS
# ============================================================

df_kpi_skipped_plots = pd.DataFrame(

    skipped_kpi_plots,

    columns=[

        "PLOT",

        "REASON"
    ]
)

kpi_reports = {

    "06_account_semantic_audit.csv":
        df_kpi_semantic_audit,

    "06_account_coverage.csv":
        df_kpi_account_coverage,

    "06_kpi_coverage.csv":
        df_kpi_coverage,

    "06_kpi_validation.csv":
        df_kpi_validation,

    "06_sector_summary.csv":
        df_kpi_sector_summary,

    "06_kpi_correlation.csv":
        df_kpi_correlation.reset_index(),

    "06_correlation_observation_counts.csv":
        df_kpi_correlation_counts.reset_index(),

    "06_kpi_readiness.csv":
        df_kpi_readiness,

    "06_skipped_plots.csv":
        df_kpi_skipped_plots,

    "06_depreciation_account_inventory.csv":

        df_kpi_depreciation_candidates[

            [

                "STATEMENT_TYPE",

                "ACCOUNT_CODE",

                "ACCOUNT_DESCRIPTION"
            ]
        ].drop_duplicates(),

    "06_capex_account_inventory.csv":

        df_kpi_capex_candidates[

            [

                "STATEMENT_TYPE",

                "ACCOUNT_CODE",

                "ACCOUNT_DESCRIPTION"
            ]
        ].drop_duplicates()
}

saved_kpi_reports = []

if SAVE_OUTPUTS:

    for filename, report_df in (
        kpi_reports.items()
    ):

        report_df.to_csv(

            REPORTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"
        )

        saved_kpi_reports.append(
            filename
        )

        print(
            f"Report saved: {filename}"
        )


# ============================================================
# 61. FINAL EXECUTION STATUS
# ============================================================

execution_time = (

    time.perf_counter()

    - execution_start
)

calculated_kpis = int(

    df_kpi_coverage[
        "STATUS"
    ].eq("CALCULATED").sum()
)

proxy_kpis = int(

    df_kpi_coverage[
        "STATUS"
    ].eq("PRELIMINARY_PROXY").sum()
)

unavailable_kpis = int(

    df_kpi_coverage[
        "STATUS"
    ].eq("UNAVAILABLE").sum()
)

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 06")
print("=" * 90)

print(

    f"Annual source records       : "
    f"{len(df_kpi_annual_source):,}"
)

print(

    f"Account candidates          : "
    f"{len(df_kpi_account_candidates):,}"
)

print(

    f"Semantic account matches    : "
    f"{len(df_kpi_approved_accounts):,}"
)

print(

    f"Accounts requiring review   : "
    f"{len(df_kpi_rejected_accounts):,}"
)

print(

    f"Account conflicts           : "
    f"{len(df_kpi_account_conflicts):,}"
)

print(

    f"Annual financial panel      : "
    f"{df_kpi_financial_panel.shape}"
)

print(

    f"Corporate KPI panel          : "
    f"{df_kpi_corporate.shape}"
)

print(

    f"Banking KPI panel            : "
    f"{df_kpi_banking.shape}"
)

print(

    f"Corporate companies          : "
    f"{df_kpi_corporate['CNPJ_NORMALIZED'].nunique():,}"
)

print(

    f"Financial institutions       : "
    f"{df_kpi_banking['CNPJ_NORMALIZED'].nunique():,}"
)

print(

    f"Total KPI definitions        : "
    f"{len(KPI_COLUMNS)}"
)

print(

    f"Calculated KPIs              : "
    f"{calculated_kpis}"
)

print(

    f"Preliminary proxy KPIs       : "
    f"{proxy_kpis}"
)

print(

    f"Unavailable KPIs             : "
    f"{unavailable_kpis}"
)

print(

    f"Depreciation candidates      : "
    f"{len(df_kpi_depreciation_candidates):,}"
)

print(

    f"CAPEX candidates             : "
    f"{len(df_kpi_capex_candidates):,}"
)

print(

    f"KPI validation failures      : "
    f"{df_kpi_validation['FAILED'].sum():,}"
)

print(

    f"Generated plots              : "
    f"{len(generated_kpi_plots)}"
)

print(

    f"Skipped plots                : "
    f"{len(skipped_kpi_plots)}"
)

print(

    f"Reports saved                : "
    f"{len(saved_kpi_reports)}"
)

print(

    f"Execution time               : "
    f"{execution_time:.2f} seconds"
)

print(

    f"Output files saved           : "
    f"{SAVE_OUTPUTS}"
)

print("Additional API requests      : NO")
print("Original source modified     : NO")
print("Raw historical files saved   : NO")
print("Point-in-time ready          : NO")
print("Machine learning ready       : NO")

print("=" * 90)

print(

    "STATUS: PRELIMINARY FINANCIAL KPI "

    "PROCESSING COMPLETED"
)

print(

    "ACCOUNTING AND METHODOLOGICAL "

    "VALIDATION REQUIRED"
)

print("=" * 90)