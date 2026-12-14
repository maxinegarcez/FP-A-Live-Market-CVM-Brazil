# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 12:08:10 2026

@author: maxin
"""

"""
===============================================================================
PROJECT: FP&A LIVE MARKET INTELLIGENCE - BRAZIL
SCRIPT: 08C - VALUATION COVERAGE EXPANSION
===============================================================================

OBJECTIVES
----------
1. Diagnose original DCF eligibility restrictions.
2. Expand accounting semantic recognition.
3. Recover depreciation and amortization components.
4. Recover capital expenditure components.
5. Prevent hierarchical double counting.
6. Reconstruct preliminary EBITDA and FCFF.
7. Reassess DCF input eligibility.
8. Compare original and expanded coverage.
9. Preserve accounting traceability.
10. Generate executive analytical reports.

DATA GOVERNANCE
---------------
- Existing in-memory CVM data only.
- No additional API requests.
- No synthetic accounting values.
- No artificial CAPEX imputation.
- No modification of original DataFrames.
- No automatic investment recommendation.
- No claim of production-ready valuation.

===============================================================================
"""

# =============================================================================
# 01. IMPORTS
# =============================================================================

import re
import time
import unicodedata
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython import get_ipython


# =============================================================================
# 02. CONFIGURATION
# =============================================================================

START_TIME_08C = time.perf_counter()

SAVE_OUTPUTS_08C = False

DPI_08C = 300

TAX_RATE_08C = 0.34

TOP_COMPANIES_08C = 15

ABS_TOLERANCE_08C = 0.01

REL_TOLERANCE_08C = 0.000001

MIN_SECTOR_OBSERVATIONS_08C = 3

ROOT_08C = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

PLOTS_08C = ROOT_08C / "OUTPUT" / "PLOTS"

REPORTS_08C = ROOT_08C / "OUTPUT" / "REPORTS"

COLLECTION_TIMESTAMP_08C = pd.Timestamp.now()

FILING_KEYS_08C = [
    "CNPJ_NORMALIZED",
    "CVM_CODE",
    "REFERENCE_DATE",
    "PERIOD_END",
    "REPORT_VERSION"
]

COMPANY_KEYS_08C = [
    "CNPJ_NORMALIZED",
    "CVM_CODE"
]

PLOT_COUNTER_08C = 0

SKIPPED_PLOTS_08C = 0

REPORT_COUNTER_08C = 0


# =============================================================================
# 03. EXECUTION HEADER
# =============================================================================

print("\n" + "=" * 90)

print("SCRIPT 08C - VALUATION COVERAGE EXPANSION")

print("=" * 90)

print("Execution timestamp:", COLLECTION_TIMESTAMP_08C)

print("Project root:", ROOT_08C)

print("Save outputs:", SAVE_OUTPUTS_08C)

print("Tax rate scenario:", TAX_RATE_08C)

print("Additional API requests: DISABLED")

print("Original source modification: DISABLED")


# =============================================================================
# 04. DIRECTORY VALIDATION
# =============================================================================

if not ROOT_08C.exists():

    raise FileNotFoundError(
        f"Project directory not found: {ROOT_08C}"
    )

if SAVE_OUTPUTS_08C:

    PLOTS_08C.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_08C.mkdir(
        parents=True,
        exist_ok=True
    )


# =============================================================================
# 05. NAMESPACE RESOLUTION
# =============================================================================

def resolve_object_08c(name):

    namespaces = [globals()]

    shell = get_ipython()

    if shell is not None:

        namespaces.append(
            getattr(shell, "user_ns", {})
        )

        namespaces.append(
            getattr(shell, "user_global_ns", {})
        )

    for namespace in namespaces:

        if name in namespace:

            return namespace[name]

    raise NameError(
        f"Required in-memory object not found: {name}"
    )


REQUIRED_OBJECTS_08C = [
    "df_08_financial",
    "df_08_eligibility",
    "df_08_valuation",
    "df_08_data_coverage",
    "df_kpi_enriched",
    "df_kpi_annual_source",
    "df_kpi_cash_accounts",
    "df_cash_flow_validation"
]

SOURCE_OBJECTS_08C = {}

SOURCE_SHAPES_08C = {}

print("\n" + "=" * 90)

print("IN-MEMORY SOURCE VALIDATION")

print("=" * 90)

for object_name in REQUIRED_OBJECTS_08C:

    source_object = resolve_object_08c(
        object_name
    )

    if not isinstance(
        source_object,
        pd.DataFrame
    ):

        raise TypeError(
            f"{object_name} is not a DataFrame."
        )

    SOURCE_OBJECTS_08C[
        object_name
    ] = source_object

    SOURCE_SHAPES_08C[
        object_name
    ] = source_object.shape

    print(
        f"{object_name:<40} "
        f"{str(source_object.shape):<20} OK"
    )


# =============================================================================
# 06. HELPER FUNCTIONS
# =============================================================================

def normalize_text_08c(value):

    if pd.isna(value):

        return ""

    value = str(value).upper().strip()

    value = unicodedata.normalize(
        "NFKD",
        value
    )

    value = "".join(
        char
        for char in value
        if not unicodedata.combining(char)
    )

    value = re.sub(
        r"[^A-Z0-9]+",
        " ",
        value
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    ).strip()

    replacements = {
        r"\bAMOTIZACAO\b": "AMORTIZACAO",
        r"\bAMORTIZACOES\b": "AMORTIZACAO",
        r"\bDEPRECIACOES\b": "DEPRECIACAO",
        r"\bIMOBILIADO\b": "IMOBILIZADO",
        r"\bIMOBILIZADOS\b": "IMOBILIZADO",
        r"\bINTNAGIVEL\b": "INTANGIVEL",
        r"\bINTANGIVEIS\b": "INTANGIVEL",
        r"\bINTANGIVESI\b": "INTANGIVEL",
        r"\bEINTANGIVEIS\b": "E INTANGIVEL",
        r"\bBEND\b": "BENS",
        r"\bIMOB\b": "IMOBILIZADO",
        r"\bINTANG\b": "INTANGIVEL",
        r"\bAMORT\b": "AMORTIZACAO"
    }

    for pattern, replacement in replacements.items():

        value = re.sub(
            pattern,
            replacement,
            value
        )

    return value


def validate_columns_08c(
    dataframe,
    required_columns,
    dataframe_name
):

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise KeyError(
            f"{dataframe_name} missing columns: "
            f"{missing_columns}"
        )


def safe_divide_08c(
    numerator,
    denominator,
    positive_denominator=False
):

    numerator = pd.to_numeric(
        numerator,
        errors="coerce"
    )

    denominator = pd.to_numeric(
        denominator,
        errors="coerce"
    )

    if positive_denominator:

        denominator = denominator.where(
            denominator > 0
        )

    else:

        denominator = denominator.where(
            denominator != 0
        )

    result = numerator / denominator

    return result.replace(
        [np.inf, -np.inf],
        np.nan
    )


def finite_numeric_08c(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    return values.replace(
        [np.inf, -np.inf],
        np.nan
    )


def is_descendant_08c(
    child,
    parent
):

    return str(child).startswith(
        str(parent) + "."
    )


def close_values_08c(
    first,
    second
):

    return np.isclose(
        first,
        second,
        atol=ABS_TOLERANCE_08C,
        rtol=REL_TOLERANCE_08C
    )


def save_plot_08c(
    fig,
    filename
):

    global PLOT_COUNTER_08C

    fig.tight_layout()

    if SAVE_OUTPUTS_08C:

        fig.savefig(
            PLOTS_08C / filename,
            dpi=DPI_08C,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.show()

    plt.close(fig)

    PLOT_COUNTER_08C += 1


def skip_plot_08c(
    plot_name,
    reason
):

    global SKIPPED_PLOTS_08C

    SKIPPED_PLOTS_08C += 1

    print(
        f"SKIPPED PLOT: {plot_name} | {reason}"
    )


def save_report_08c(
    dataframe,
    filename
):

    global REPORT_COUNTER_08C

    if SAVE_OUTPUTS_08C:

        dataframe.to_csv(
            REPORTS_08C / filename,
            index=False,
            encoding="utf-8-sig"
        )

        REPORT_COUNTER_08C += 1


# =============================================================================
# 07. SOURCE DATA PREPARATION
# =============================================================================

df_08c_original = SOURCE_OBJECTS_08C[
    "df_08_financial"
].copy()

df_08c_original_eligibility = SOURCE_OBJECTS_08C[
    "df_08_eligibility"
].copy()

df_08c_original_valuation = SOURCE_OBJECTS_08C[
    "df_08_valuation"
].copy()

df_08c_source_enriched = SOURCE_OBJECTS_08C[
    "df_kpi_enriched"
].copy()

validate_columns_08c(
    df_08c_original,
    FILING_KEYS_08C + [
        "COMPANY_NAME",
        "CVM_SECTOR",
        "REVENUE",
        "EBIT",
        "DA_PRELIMINARY",
        "EBITDA_PRELIMINARY",
        "CAPEX_PRELIMINARY",
        "FCFF_SCENARIO",
        "CHANGE_OPERATING_WC_PROXY"
    ],
    "df_08_financial"
)

validate_columns_08c(
    df_08c_original_eligibility,
    COMPANY_KEYS_08C + [
        "DCF_ELIGIBLE",
        "FAILED_GATES",
        "VALID_COMPANY_IDENTIFIER",
        "DECEMBER_FISCAL_YEAR_END",
        "POSITIVE_REVENUE",
        "EBIT_AVAILABLE",
        "DA_AVAILABLE",
        "CAPEX_AVAILABLE",
        "WORKING_CAPITAL_AVAILABLE",
        "HISTORICAL_FCFF_AVAILABLE",
        "HISTORICAL_GROWTH_AVAILABLE",
        "BETA_AVAILABLE"
    ],
    "df_08_eligibility"
)

if df_08c_original.duplicated(
    COMPANY_KEYS_08C
).any():

    raise ValueError(
        "Original valuation population contains "
        "duplicate company identifiers."
    )

if df_08c_original_eligibility.duplicated(
    COMPANY_KEYS_08C
).any():

    raise ValueError(
        "Original eligibility contains duplicate "
        "company identifiers."
    )

ACCOUNT_COLUMNS_08C = (
    FILING_KEYS_08C + [
        "STATEMENT_TYPE",
        "ACCOUNT_CODE",
        "ACCOUNT_DESCRIPTION",
        "VALUE_BRL"
    ]
)

annual_source_08c = SOURCE_OBJECTS_08C[
    "df_kpi_annual_source"
]

validate_columns_08c(
    annual_source_08c,
    ACCOUNT_COLUMNS_08C,
    "df_kpi_annual_source"
)

df_08c_account_source = annual_source_08c[
    ACCOUNT_COLUMNS_08C
].copy()

df_08c_account_source[
    "ACCOUNT_CODE"
] = df_08c_account_source[
    "ACCOUNT_CODE"
].astype(str).str.strip()

df_08c_account_source[
    "VALUE_BRL"
] = finite_numeric_08c(
    df_08c_account_source["VALUE_BRL"]
)

df_08c_account_source[
    "NORMALIZED_DESCRIPTION"
] = df_08c_account_source[
    "ACCOUNT_DESCRIPTION"
].map(
    normalize_text_08c
)

print("\n" + "=" * 90)

print("SOURCE POPULATION")

print("=" * 90)

print(
    "Corporate financial population:",
    len(df_08c_original)
)

print(
    "Annual accounting records:",
    len(df_08c_account_source)
)


# =============================================================================
# 08. ORIGINAL ELIGIBILITY DIAGNOSIS
# =============================================================================

GATE_COLUMNS_08C = [
    "VALID_COMPANY_IDENTIFIER",
    "DECEMBER_FISCAL_YEAR_END",
    "POSITIVE_REVENUE",
    "EBIT_AVAILABLE",
    "DA_AVAILABLE",
    "CAPEX_AVAILABLE",
    "WORKING_CAPITAL_AVAILABLE",
    "HISTORICAL_FCFF_AVAILABLE",
    "HISTORICAL_GROWTH_AVAILABLE",
    "BETA_AVAILABLE"
]

original_gate_records_08c = []

for gate in GATE_COLUMNS_08C:

    passed = (
        df_08c_original_eligibility[gate]
        .fillna(False)
        .eq(True)
    )

    original_gate_records_08c.append({
        "GATE": gate,
        "PASSED": int(passed.sum()),
        "FAILED": int((~passed).sum()),
        "COVERAGE_PCT": (
            passed.mean() * 100
        )
    })

df_08c_original_gate_summary = pd.DataFrame(
    original_gate_records_08c
)

print("\n" + "=" * 90)

print("ORIGINAL ELIGIBILITY GATES")

print("=" * 90)

print(
    df_08c_original_gate_summary.to_string(
        index=False
    )
)


# =============================================================================
# 09. CASH FLOW METHOD VALIDATION
# =============================================================================

cash_accounts_08c = SOURCE_OBJECTS_08C[
    "df_kpi_cash_accounts"
]

validate_columns_08c(
    cash_accounts_08c,
    FILING_KEYS_08C + [
        "STATEMENT_TYPE"
    ],
    "df_kpi_cash_accounts"
)

df_08c_cash_methods = cash_accounts_08c[
    FILING_KEYS_08C + [
        "STATEMENT_TYPE"
    ]
].drop_duplicates().copy()

method_counts_08c = (
    df_08c_cash_methods
    .groupby(
        FILING_KEYS_08C,
        dropna=False
    )["STATEMENT_TYPE"]
    .transform("nunique")
)

df_08c_cash_methods = df_08c_cash_methods.loc[
    method_counts_08c.eq(1)
].copy()

cash_validation_08c = SOURCE_OBJECTS_08C[
    "df_cash_flow_validation"
]

validate_columns_08c(
    cash_validation_08c,
    FILING_KEYS_08C + [
        "STATEMENT_TYPE",
        "VALIDATION_STATUS"
    ],
    "df_cash_flow_validation"
)

approved_status_08c = [
    "PASSED_EXACT",
    "PASSED_WITHIN_TOLERANCE"
]

df_08c_cash_validation_scope = (
    cash_validation_08c.loc[
        cash_validation_08c[
            "DOCUMENT_TYPE"
        ].eq("DFP")
    ].copy()
    if "DOCUMENT_TYPE" in cash_validation_08c.columns
    else cash_validation_08c.copy()
)

cash_validation_keys_08c = (
    FILING_KEYS_08C + [
        "STATEMENT_TYPE"
    ]
)

cash_status_counts_08c = (
    df_08c_cash_validation_scope
    .groupby(
        cash_validation_keys_08c,
        dropna=False
    )["VALIDATION_STATUS"]
    .transform("nunique")
)

df_08c_cash_approved = (
    df_08c_cash_validation_scope.loc[
        cash_status_counts_08c.eq(1)
        &
        df_08c_cash_validation_scope[
            "VALIDATION_STATUS"
        ].isin(approved_status_08c),
        cash_validation_keys_08c
    ]
    .drop_duplicates()
    .copy()
)

df_08c_cash_methods = (
    df_08c_cash_methods.merge(
        df_08c_cash_approved,
        on=cash_validation_keys_08c,
        how="inner",
        validate="one_to_one"
    )
)

df_08c_cash_methods = (
    df_08c_cash_methods.merge(
        df_08c_original[
            FILING_KEYS_08C
        ].drop_duplicates(),
        on=FILING_KEYS_08C,
        how="inner",
        validate="many_to_one"
    )
)

df_08c_cash_source = (
    df_08c_account_source.merge(
        df_08c_cash_methods,
        on=cash_validation_keys_08c,
        how="inner",
        validate="many_to_one"
    )
)

print("\nApproved cash flow filings:")

print(
    len(df_08c_cash_methods)
)

print(
    df_08c_cash_methods[
        "STATEMENT_TYPE"
    ].value_counts().to_string()
)


# =============================================================================
# 10. ACCOUNTING SEMANTIC RULES - D&A
# =============================================================================

DA_EXCLUSION_PATTERN_08C = (
    r"\b("
    r"JUROS|"
    r"DEBENTURES?|"
    r"EMPRESTIMOS?|"
    r"FINANCIAMENTOS?|"
    r"CAPTACAO|"
    r"TRANSACAO|"
    r"DIVIDAS?|"
    r"ENCARGOS FINANCEIROS|"
    r"DESPESAS ANTECIPADAS|"
    r"TRIBUTOS?|"
    r"FISCAL|"
    r"AGIO|"
    r"DESAGIO|"
    r"ATIVO FINANCEIRO"
    r")\b"
)

DA_REVIEW_PATTERN_08C = (
    r"\b("
    r"IMPAIRMENT|"
    r"PERDA|"
    r"PERDAS|"
    r"PROVISAO|"
    r"REVERSAO|"
    r"MAIS VALIA|"
    r"VALOR JUSTO|"
    r"AJUSTE|"
    r"AVP|"
    r"OUTROS AJUSTES|"
    r"CREDITOS|"
    r"REEMBOLSO|"
    r"ENTRESSAFRA|"
    r"SEGMENTO|"
    r"CONTRATUAL|"
    r"CONTRATOS|"
    r"ABANDONO"
    r")\b"
)


def classify_da_08c(description):

    text = normalize_text_08c(
        description
    )

    if not re.search(
        r"\b(DEPRECIACAO|AMORTIZACAO|"
        r"EXAUSTAO|DEPLECAO)\b",
        text
    ):

        return (
            "NOT_DA",
            "NOT_APPLICABLE"
        )

    if re.search(
        DA_EXCLUSION_PATTERN_08C,
        text
    ):

        return (
            "EXCLUDED_NON_OPERATING",
            "NOT_APPLICABLE"
        )

    if re.search(
        DA_REVIEW_PATTERN_08C,
        text
    ):

        return (
            "REVIEW_MIXED_COMPONENT",
            "UNCLASSIFIED"
        )

    # Remove explicit note references only.

    text = re.sub(
        r"\bNOTA\s+\d+"
        r"(?:\s+E\s+\d+)?\b",
        "",
        text
    ).strip()

    lease_component = bool(
        re.search(
            r"DIREITO DE USO|"
            r"DIREITOS DE USO|"
            r"ARRENDAMENTO|"
            r"IFRS\s*16|"
            r"CPC\s*06",
            text
        )
    )

    has_depreciation = bool(
        re.search(
            r"\bDEPRECIACAO\b",
            text
        )
    )

    has_amortization = bool(
        re.search(
            r"\bAMORTIZACAO\b",
            text
        )
    )

    has_depletion = bool(
        re.search(
            r"\b(EXAUSTAO|DEPLECAO)\b",
            text
        )
    )

    has_ppe = bool(
        re.search(
            r"\bIMOBILIZADO\b",
            text
        )
    )

    has_intangible = bool(
        re.search(
            r"\b(INTANGIVEL|SOFTWARE)\b",
            text
        )
    )

    # IFRS 16 components are identified but
    # not automatically inserted into FCFF.

    if lease_component:

        return (
            "REVIEW_LEASE_POLICY",
            "RIGHT_OF_USE"
        )

    generic_total = re.fullmatch(
        r"(?:DEPRECIACAO|AMORTIZACAO|"
        r"EXAUSTAO|DEPLECAO|E|\s)+",
        text
    )

    if (
        generic_total
        and has_depreciation
        and has_amortization
    ):

        return (
            "APPROVED_SEMANTIC",
            "DA_TOTAL"
        )

    if (
        has_depreciation
        and has_amortization
        and has_ppe
        and has_intangible
    ):

        return (
            "APPROVED_SEMANTIC",
            "DA_TOTAL"
        )

    if re.fullmatch(
        r"DESPESAS COM DEPRECIACAO E AMORTIZACAO",
        text
    ):

        return (
            "APPROVED_SEMANTIC",
            "DA_TOTAL"
        )

    if (
        has_depreciation
        and not has_amortization
        and not has_depletion
    ):

        if (
            text == "DEPRECIACAO"
            or (
                has_ppe
                and not has_intangible
            )
        ):

            return (
                "APPROVED_SEMANTIC",
                "DEPRECIATION"
            )

    if (
        has_amortization
        and not has_depreciation
        and not has_depletion
    ):

        if (
            text == "AMORTIZACAO"
            or has_intangible
        ):

            return (
                "APPROVED_SEMANTIC",
                "AMORTIZATION"
            )

    if (
        has_depletion
        and not has_depreciation
        and not has_amortization
    ):

        if (
            text in [
                "EXAUSTAO",
                "DEPLECAO"
            ]
            or "BIOLOGIC" in text
        ):

            return (
                "APPROVED_SEMANTIC",
                "DEPLETION"
            )

    return (
        "REVIEW_DESCRIPTION",
        "UNCLASSIFIED"
    )


# =============================================================================
# 11. ACCOUNTING SEMANTIC RULES - CAPEX
# =============================================================================

CAPEX_EXCLUSION_PATTERN_08C = (
    r"\b("
    r"CRIPTOMOEDAS?|"
    r"ATIVOS? FINANCEIROS?|"
    r"INVESTIMENTOS?|"
    r"CONTROLADAS?|"
    r"COLIGADAS?|"
    r"PARTICIPACOES"
    r")\b"
)

CAPEX_REVIEW_PATTERN_08C = (
    r"\b("
    r"LIQUID[OA]S?|"
    r"ALIENACAO|"
    r"VENDA|"
    r"VENDAS|"
    r"DISTRATO|"
    r"TRANSFERENCIA|"
    r"TRANSF|"
    r"INCORPORACAO|"
    r"PROVISAO|"
    r"ADIANTAMENTO|"
    r"PARCELADO|"
    r"ARRENDAMENTO|"
    r"CONTRATO|"
    r"CONTRATOS|"
    r"INDENIZAVEL|"
    r"DESCONTINUADAS|"
    r"BIOLOGICOS?|"
    r"CANAVIAIS"
    r")\b"
)


def classify_capex_08c(description):

    text = normalize_text_08c(
        description
    )

    acquisition = bool(
        re.search(
            r"\b("
            r"AQUISICAO|"
            r"COMPRA|"
            r"COMPRAS|"
            r"ADICAO|"
            r"ADICOES|"
            r"PAGAMENTO|"
            r"PAGAMENTOS|"
            r"DESENVOLVIMENTO"
            r")\b",
            text
        )
    )

    has_ppe = bool(
        re.search(
            r"\bIMOBILIZADO\b",
            text
        )
    )

    has_intangible = bool(
        re.search(
            r"\bINTANGIVEL\b",
            text
        )
    )

    if not (
        acquisition
        and (
            has_ppe
            or has_intangible
        )
    ):

        return (
            "NOT_CAPEX",
            "NOT_APPLICABLE"
        )

    if re.search(
        CAPEX_EXCLUSION_PATTERN_08C,
        text
    ):

        return (
            "EXCLUDED_OR_MIXED_INVESTMENT",
            "UNCLASSIFIED"
        )

    if re.search(
        CAPEX_REVIEW_PATTERN_08C,
        text
    ):

        return (
            "REVIEW_NET_OR_MIXED_FLOW",
            "UNCLASSIFIED"
        )

    if (
        has_ppe
        and has_intangible
    ):

        return (
            "APPROVED_SEMANTIC",
            "CAPEX_TOTAL"
        )

    if has_ppe:

        return (
            "APPROVED_SEMANTIC",
            "PPE_ACQUISITION"
        )

    if has_intangible:

        return (
            "APPROVED_SEMANTIC",
            "INTANGIBLE_ACQUISITION"
        )

    return (
        "REVIEW_DESCRIPTION",
        "UNCLASSIFIED"
    )


# =============================================================================
# 12. EXPANDED ACCOUNT EXTRACTION
# =============================================================================

da_scope_08c = (
    df_08c_cash_source[
        "STATEMENT_TYPE"
    ].eq("DFC_MI")
    &
    df_08c_cash_source[
        "ACCOUNT_CODE"
    ].str.startswith("6.01.")
)

df_08c_da_audit = (
    df_08c_cash_source.loc[
        da_scope_08c
    ].copy()
)

df_08c_da_audit = (
    df_08c_da_audit.loc[
        df_08c_da_audit[
            "NORMALIZED_DESCRIPTION"
        ].str.contains(
            r"DEPRECIACAO|AMORTIZACAO|"
            r"EXAUSTAO|DEPLECAO",
            regex=True,
            na=False
        )
    ].copy()
)

da_classification_08c = [
    classify_da_08c(description)
    for description in df_08c_da_audit[
        "ACCOUNT_DESCRIPTION"
    ]
]

df_08c_da_audit[
    "SEMANTIC_STATUS"
] = [
    item[0]
    for item in da_classification_08c
]

df_08c_da_audit[
    "COMPONENT_TYPE"
] = [
    item[1]
    for item in da_classification_08c
]

df_08c_da_audit[
    "METRIC"
] = "DA"

df_08c_da_audit[
    "COMPONENT_VALUE"
] = df_08c_da_audit[
    "VALUE_BRL"
].where(
    df_08c_da_audit[
        "VALUE_BRL"
    ].ge(0)
)

capex_scope_08c = (
    df_08c_cash_source[
        "STATEMENT_TYPE"
    ].isin([
        "DFC_MI",
        "DFC_MD"
    ])
    &
    df_08c_cash_source[
        "ACCOUNT_CODE"
    ].str.startswith("6.02.")
)

df_08c_capex_audit = (
    df_08c_cash_source.loc[
        capex_scope_08c
    ].copy()
)

df_08c_capex_audit = (
    df_08c_capex_audit.loc[
        df_08c_capex_audit[
            "NORMALIZED_DESCRIPTION"
        ].str.contains(
            r"IMOBILIZADO|INTANGIVEL",
            regex=True,
            na=False
        )
    ].copy()
)

capex_classification_08c = [
    classify_capex_08c(description)
    for description in df_08c_capex_audit[
        "ACCOUNT_DESCRIPTION"
    ]
]

df_08c_capex_audit[
    "SEMANTIC_STATUS"
] = [
    item[0]
    for item in capex_classification_08c
]

df_08c_capex_audit[
    "COMPONENT_TYPE"
] = [
    item[1]
    for item in capex_classification_08c
]

df_08c_capex_audit[
    "METRIC"
] = "CAPEX"

df_08c_capex_audit[
    "COMPONENT_VALUE"
] = (
    -df_08c_capex_audit[
        "VALUE_BRL"
    ].where(
        df_08c_capex_audit[
            "VALUE_BRL"
        ].le(0)
    )
)

for audit in [
    df_08c_da_audit,
    df_08c_capex_audit
]:

    invalid_sign = (
        audit["SEMANTIC_STATUS"]
        .eq("APPROVED_SEMANTIC")
        &
        audit["COMPONENT_VALUE"]
        .isna()
    )

    audit.loc[
        invalid_sign,
        "SEMANTIC_STATUS"
    ] = "REVIEW_ACCOUNT_SIGN"

df_08c_account_audit = pd.concat(
    [
        df_08c_da_audit,
        df_08c_capex_audit
    ],
    ignore_index=True
)

print("\n" + "=" * 90)

print("EXPANDED SEMANTIC ACCOUNT AUDIT")

print("=" * 90)

print(
    df_08c_account_audit.groupby(
        [
            "METRIC",
            "SEMANTIC_STATUS"
        ]
    ).size().to_string()
)


# =============================================================================
# 13. HIERARCHICAL ACCOUNT RESOLUTION
# =============================================================================

def resolve_components_08c(
    group,
    metric
):

    result = {
        "METRIC": metric,
        "IDENTIFIED_VALUE": np.nan,
        "RESOLUTION_STATUS": "NOT_RESOLVED",
        "SELECTED_COMPONENTS": 0,
        "SELECTED_CODES": "",
        "SELECTED_DESCRIPTIONS": "",
        "COMPLETENESS_STATUS": "NOT_ESTABLISHED"
    }

    approved = group.loc[
        group["SEMANTIC_STATUS"]
        .eq("APPROVED_SEMANTIC")
    ].copy()

    if approved.empty:

        result[
            "RESOLUTION_STATUS"
        ] = "NO_APPROVED_COMPONENT"

        return result

    # Remove identical records only.

    approved = approved.drop_duplicates(
        subset=[
            "ACCOUNT_CODE",
            "NORMALIZED_DESCRIPTION",
            "COMPONENT_VALUE",
            "COMPONENT_TYPE"
        ]
    )

    if approved.duplicated(
        "ACCOUNT_CODE",
        keep=False
    ).any():

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_CONFLICTING_ACCOUNT_CODE"

        return result

    # Reject unresolved competing definitions
    # associated with the same account code.

    approved_codes = set(
        approved["ACCOUNT_CODE"]
    )

    ambiguous_same_code = group.loc[
        group["ACCOUNT_CODE"].isin(
            approved_codes
        )
        &
        ~group["SEMANTIC_STATUS"]
        .eq("APPROVED_SEMANTIC")
        &
        group["VALUE_BRL"].fillna(0).ne(0)
    ]

    if not ambiguous_same_code.empty:

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_CONFLICTING_SEMANTICS"

        return result

    approved = approved.sort_values(
        "ACCOUNT_CODE",
        key=lambda series: series.str.count(
            r"\."
        )
    )

    retained_indices = []

    for index, row in approved.iterrows():

        code = row["ACCOUNT_CODE"]

        parent_rows = approved.loc[
            retained_indices
        ]

        if parent_rows.empty:

            retained_indices.append(index)

            continue

        parent_mask = (
            parent_rows["ACCOUNT_CODE"]
            .map(
                lambda parent:
                is_descendant_08c(
                    code,
                    parent
                )
            )
        )

        if parent_mask.any():

            # A parent and its descendants must
            # never be added together.

            continue

        retained_indices.append(index)

    selected = approved.loc[
        retained_indices
    ].copy()

    total_type = (
        "DA_TOTAL"
        if metric == "DA"
        else "CAPEX_TOTAL"
    )

    total_rows = selected.loc[
        selected["COMPONENT_TYPE"]
        .eq(total_type)
    ]

    if len(total_rows) > 1:

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_MULTIPLE_TOTALS"

        return result

    if (
        len(total_rows) == 1
        and len(selected) > 1
    ):

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_TOTAL_AND_SIBLINGS"

        return result

    if selected[
        "COMPONENT_TYPE"
    ].duplicated().any():

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_OVERLAPPING_COMPONENT_TYPES"

        return result

    # Reconcile a selected total against
    # independently identified descendants
    # when descendants are available.

    for _, selected_row in selected.iterrows():

        parent_code = selected_row[
            "ACCOUNT_CODE"
        ]

        descendants = approved.loc[
            approved["ACCOUNT_CODE"].map(
                lambda code:
                is_descendant_08c(
                    code,
                    parent_code
                )
            )
        ].copy()

        if descendants.empty:

            continue

        descendant_codes = (
            descendants["ACCOUNT_CODE"]
            .tolist()
        )

        leaf_mask = descendants[
            "ACCOUNT_CODE"
        ].map(
            lambda code:
            not any(
                is_descendant_08c(
                    other,
                    code
                )
                for other in descendant_codes
            )
        )

        leaves = descendants.loc[
            leaf_mask
        ]

        leaf_sum = leaves[
            "COMPONENT_VALUE"
        ].sum(
            min_count=1
        )

        parent_value = selected_row[
            "COMPONENT_VALUE"
        ]

        if (
            pd.notna(leaf_sum)
            and leaf_sum > parent_value
            and not close_values_08c(
                leaf_sum,
                parent_value
            )
        ):

            result[
                "RESOLUTION_STATUS"
            ] = "REVIEW_HIERARCHICAL_VALUE_CONFLICT"

            return result

    selected_codes = selected[
        "ACCOUNT_CODE"
    ].tolist()

    # Search for unresolved operational
    # components outside selected hierarchy.

    unresolved = group.loc[
        group["SEMANTIC_STATUS"].str.startswith(
            "REVIEW",
            na=False
        )
        &
        group["VALUE_BRL"].fillna(0).ne(0)
    ].copy()

    unresolved_outside = []

    for _, unresolved_row in unresolved.iterrows():

        unresolved_code = unresolved_row[
            "ACCOUNT_CODE"
        ]

        covered = any(
            is_descendant_08c(
                unresolved_code,
                selected_code
            )
            for selected_code in selected_codes
        )

        if not covered:

            unresolved_outside.append(
                unresolved_code
            )

    identified_value = selected[
        "COMPONENT_VALUE"
    ].sum(
        min_count=1
    )

    if pd.isna(identified_value):

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_MISSING_VALUE"

        return result

    result[
        "IDENTIFIED_VALUE"
    ] = identified_value

    result[
        "SELECTED_COMPONENTS"
    ] = len(selected)

    result[
        "SELECTED_CODES"
    ] = " | ".join(
        selected_codes
    )

    result[
        "SELECTED_DESCRIPTIONS"
    ] = " | ".join(
        selected[
            "ACCOUNT_DESCRIPTION"
        ].astype(str)
    )

    if unresolved_outside:

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_ADDITIONAL_COMPONENTS"

        return result

    if len(total_rows) == 1:

        result[
            "RESOLUTION_STATUS"
        ] = "RECOVERED_EXPLICIT_TOTAL"

        result[
            "COMPLETENESS_STATUS"
        ] = "EXPLICIT_TOTAL_PRELIMINARY"

        return result

    component_types = set(
        selected["COMPONENT_TYPE"]
    )

    if metric == "DA":

        expected_components = {
            "DEPRECIATION",
            "AMORTIZATION"
        }

    else:

        expected_components = {
            "PPE_ACQUISITION",
            "INTANGIBLE_ACQUISITION"
        }

    if expected_components.issubset(
        component_types
    ):

        result[
            "RESOLUTION_STATUS"
        ] = "RECOVERED_DISTINCT_COMPONENTS"

        result[
            "COMPLETENESS_STATUS"
        ] = "DISTINCT_COMPONENTS_PRELIMINARY"

    else:

        result[
            "RESOLUTION_STATUS"
        ] = "REVIEW_PARTIAL_COMPONENT"

    return result


# =============================================================================
# 14. EXECUTE HIERARCHICAL RECOVERY
# =============================================================================

resolved_records_08c = []

for metric_name, audit_frame in [
    ("DA", df_08c_da_audit),
    ("CAPEX", df_08c_capex_audit)
]:

    for filing_key, filing_group in audit_frame.groupby(
        FILING_KEYS_08C,
        dropna=False,
        sort=False
    ):

        resolved = resolve_components_08c(
            filing_group,
            metric_name
        )

        filing_record = dict(
            zip(
                FILING_KEYS_08C,
                filing_key
            )
        )

        filing_record.update(
            resolved
        )

        resolved_records_08c.append(
            filing_record
        )

RESOLUTION_COLUMNS_08C = (
    FILING_KEYS_08C + [
        "METRIC",
        "IDENTIFIED_VALUE",
        "RESOLUTION_STATUS",
        "SELECTED_COMPONENTS",
        "SELECTED_CODES",
        "SELECTED_DESCRIPTIONS",
        "COMPLETENESS_STATUS"
    ]
)

df_08c_component_resolution = pd.DataFrame(
    resolved_records_08c,
    columns=RESOLUTION_COLUMNS_08C
)

RECOVERY_STATUS_08C = [
    "RECOVERED_EXPLICIT_TOTAL",
    "RECOVERED_DISTINCT_COMPONENTS"
]

df_08c_recovered_accounts = (
    df_08c_component_resolution.loc[
        df_08c_component_resolution[
            "RESOLUTION_STATUS"
        ].isin(
            RECOVERY_STATUS_08C
        )
    ].copy()
)

df_08c_resolution_summary = (
    df_08c_component_resolution.groupby(
        [
            "METRIC",
            "RESOLUTION_STATUS"
        ],
        dropna=False
    ).size()
    .reset_index(
        name="FILINGS"
    )
)

print("\n" + "=" * 90)

print("HIERARCHICAL ACCOUNT RECOVERY")

print("=" * 90)

print(
    df_08c_resolution_summary.to_string(
        index=False
    )
)


# =============================================================================
# 15. BUILD EXPANDED FINANCIAL PANEL
# =============================================================================

df_08c_enriched = df_08c_original.copy()

for metric_name in [
    "DA",
    "CAPEX"
]:

    metric_resolution = (
        df_08c_component_resolution.loc[
            df_08c_component_resolution[
                "METRIC"
            ].eq(metric_name)
        ].copy()
    )

    metric_resolution[
        "RECOVERED_VALUE"
    ] = metric_resolution[
        "IDENTIFIED_VALUE"
    ].where(
        metric_resolution[
            "RESOLUTION_STATUS"
        ].isin(
            RECOVERY_STATUS_08C
        )
    )

    metric_resolution = metric_resolution[
        FILING_KEYS_08C + [
            "IDENTIFIED_VALUE",
            "RECOVERED_VALUE",
            "RESOLUTION_STATUS",
            "SELECTED_COMPONENTS",
            "COMPLETENESS_STATUS"
        ]
    ].rename(
        columns={
            "IDENTIFIED_VALUE":
                f"{metric_name}_IDENTIFIED_08C",
            "RECOVERED_VALUE":
                f"{metric_name}_RECOVERED_08C",
            "RESOLUTION_STATUS":
                f"{metric_name}_RESOLUTION_08C",
            "SELECTED_COMPONENTS":
                f"{metric_name}_COMPONENT_COUNT_08C",
            "COMPLETENESS_STATUS":
                f"{metric_name}_COMPLETENESS_08C"
        }
    )

    df_08c_enriched = (
        df_08c_enriched.merge(
            metric_resolution,
            on=FILING_KEYS_08C,
            how="left",
            validate="one_to_one"
        )
    )


# =============================================================================
# 16. PRESERVE ORIGINAL VALUES
# =============================================================================

for metric_name in [
    "DA",
    "CAPEX"
]:

    original_column = (
        f"{metric_name}_PRELIMINARY"
    )

    recovered_column = (
        f"{metric_name}_RECOVERED_08C"
    )

    expanded_column = (
        f"{metric_name}_EXPANDED_08C"
    )

    source_column = (
        f"{metric_name}_SOURCE_08C"
    )

    original_values = finite_numeric_08c(
        df_08c_enriched[
            original_column
        ]
    )

    recovered_values = finite_numeric_08c(
        df_08c_enriched[
            recovered_column
        ]
    )

    df_08c_enriched[
        expanded_column
    ] = original_values.combine_first(
        recovered_values
    )

    df_08c_enriched[
        source_column
    ] = np.select(
        [
            original_values.notna(),
            recovered_values.notna()
        ],
        [
            "ORIGINAL_06A",
            "RECOVERED_08C_PRELIMINARY"
        ],
        default="UNAVAILABLE"
    )

    comparable = (
        original_values.notna()
        &
        recovered_values.notna()
    )

    agreement = np.isclose(
        original_values.fillna(0),
        recovered_values.fillna(0),
        atol=ABS_TOLERANCE_08C,
        rtol=REL_TOLERANCE_08C
    )

    df_08c_enriched[
        f"{metric_name}_RECONCILIATION_08C"
    ] = np.select(
        [
            comparable & agreement,
            comparable & ~agreement
        ],
        [
            "MATCH",
            "REVIEW_DIFFERENCE"
        ],
        default="NOT_COMPARABLE"
    )

    # Existing values are preserved.
    # Disagreements are separately flagged.

    df_08c_enriched[
        f"{metric_name}_NEW_RECOVERY_08C"
    ] = (
        original_values.isna()
        &
        recovered_values.notna()
    )


# =============================================================================
# 17. RECONSTRUCT EBITDA
# =============================================================================

df_08c_enriched[
    "EBITDA_EXPANDED_08C"
] = (
    df_08c_enriched["EBIT"]
    +
    df_08c_enriched[
        "DA_EXPANDED_08C"
    ]
)

df_08c_enriched[
    "EBITDA_MARGIN_EXPANDED_PCT"
] = (
    safe_divide_08c(
        df_08c_enriched[
            "EBITDA_EXPANDED_08C"
        ],
        df_08c_enriched["REVENUE"],
        positive_denominator=True
    ) * 100
)

df_08c_enriched[
    "DA_TO_REVENUE_EXPANDED_PCT"
] = (
    safe_divide_08c(
        df_08c_enriched[
            "DA_EXPANDED_08C"
        ],
        df_08c_enriched["REVENUE"],
        positive_denominator=True
    ) * 100
)

df_08c_enriched[
    "CAPEX_TO_REVENUE_EXPANDED_PCT"
] = (
    safe_divide_08c(
        df_08c_enriched[
            "CAPEX_EXPANDED_08C"
        ],
        df_08c_enriched["REVENUE"],
        positive_denominator=True
    ) * 100
)

df_08c_enriched[
    "CAPEX_TO_DA_EXPANDED"
] = safe_divide_08c(
    df_08c_enriched[
        "CAPEX_EXPANDED_08C"
    ],
    df_08c_enriched[
        "DA_EXPANDED_08C"
    ],
    positive_denominator=True
)


# =============================================================================
# 18. RECONSTRUCT FCFF AND FCF
# =============================================================================

df_08c_enriched[
    "NOPAT_EXPANDED_08C"
] = (
    df_08c_enriched["EBIT"]
    *
    (1 - TAX_RATE_08C)
)

df_08c_enriched[
    "FCFF_EXPANDED_08C"
] = (
    df_08c_enriched[
        "NOPAT_EXPANDED_08C"
    ]
    +
    df_08c_enriched[
        "DA_EXPANDED_08C"
    ]
    -
    df_08c_enriched[
        "CAPEX_EXPANDED_08C"
    ]
    -
    df_08c_enriched[
        "CHANGE_OPERATING_WC_PROXY"
    ]
)

df_08c_enriched[
    "FCFF_MARGIN_EXPANDED_PCT"
] = (
    safe_divide_08c(
        df_08c_enriched[
            "FCFF_EXPANDED_08C"
        ],
        df_08c_enriched["REVENUE"],
        positive_denominator=True
    ) * 100
)

if "VALIDATED_OPERATING_CASH_FLOW" in (
    df_08c_enriched.columns
):

    df_08c_enriched[
        "FCF_EXPANDED_08C"
    ] = (
        df_08c_enriched[
            "VALIDATED_OPERATING_CASH_FLOW"
        ]
        -
        df_08c_enriched[
            "CAPEX_EXPANDED_08C"
        ]
    )

else:

    df_08c_enriched[
        "FCF_EXPANDED_08C"
    ] = np.nan

if "NET_DEBT" in df_08c_enriched.columns:

    df_08c_enriched[
        "NET_DEBT_TO_EBITDA_EXPANDED"
    ] = safe_divide_08c(
        df_08c_enriched["NET_DEBT"],
        df_08c_enriched[
            "EBITDA_EXPANDED_08C"
        ],
        positive_denominator=True
    )

else:

    df_08c_enriched[
        "NET_DEBT_TO_EBITDA_EXPANDED"
    ] = np.nan

df_08c_enriched[
    "ACCOUNTING_RECOVERY_STATUS"
] = np.where(
    df_08c_enriched[
        "DA_NEW_RECOVERY_08C"
    ]
    |
    df_08c_enriched[
        "CAPEX_NEW_RECOVERY_08C"
    ],
    "EXPANDED_PRELIMINARY",
    "ORIGINAL_INPUTS"
)

df_08c_enriched[
    "ACCOUNTING_RECONCILIATION_REVIEW"
] = (
    df_08c_enriched[
        "DA_RECONCILIATION_08C"
    ].eq("REVIEW_DIFFERENCE")
    |
    df_08c_enriched[
        "CAPEX_RECONCILIATION_08C"
    ].eq("REVIEW_DIFFERENCE")
)

df_08c_enriched[
    "PRODUCTION_VALUATION_READY"
] = False

df_08c_enriched[
    "POINT_IN_TIME_READY"
] = False

df_08c_enriched[
    "ML_READY"
] = False


# =============================================================================
# 19. REASSESS DCF ELIGIBILITY
# =============================================================================

df_08c_eligibility = (
    df_08c_original_eligibility.copy()
)

df_08c_eligibility = (
    df_08c_eligibility.rename(
        columns={
            "DCF_ELIGIBLE":
                "DCF_ELIGIBLE_ORIGINAL",
            "FAILED_GATES":
                "FAILED_GATES_ORIGINAL"
        }
    )
)

for gate in GATE_COLUMNS_08C:

    df_08c_eligibility[
        f"{gate}_ORIGINAL"
    ] = df_08c_eligibility[
        gate
    ].fillna(False).eq(True)

eligibility_inputs_08c = (
    COMPANY_KEYS_08C + [
        "DA_EXPANDED_08C",
        "CAPEX_EXPANDED_08C",
        "FCFF_EXPANDED_08C",
        "DA_NEW_RECOVERY_08C",
        "CAPEX_NEW_RECOVERY_08C",
        "ACCOUNTING_RECONCILIATION_REVIEW"
    ]
)

df_08c_eligibility = (
    df_08c_eligibility.merge(
        df_08c_enriched[
            eligibility_inputs_08c
        ],
        on=COMPANY_KEYS_08C,
        how="left",
        validate="one_to_one"
    )
)

df_08c_eligibility[
    "DA_AVAILABLE"
] = (
    df_08c_eligibility[
        "DA_EXPANDED_08C"
    ].notna()
    &
    df_08c_eligibility[
        "DA_EXPANDED_08C"
    ].ge(0)
)

df_08c_eligibility[
    "CAPEX_AVAILABLE"
] = (
    df_08c_eligibility[
        "CAPEX_EXPANDED_08C"
    ].notna()
    &
    df_08c_eligibility[
        "CAPEX_EXPANDED_08C"
    ].ge(0)
)

df_08c_eligibility[
    "HISTORICAL_FCFF_AVAILABLE"
] = (
    df_08c_eligibility[
        "FCFF_EXPANDED_08C"
    ].notna()
)

# Preserve all other original gates.

for gate in GATE_COLUMNS_08C:

    df_08c_eligibility[
        gate
    ] = df_08c_eligibility[
        gate
    ].fillna(False).eq(True)

df_08c_eligibility[
    "ACCOUNTING_RECONCILIATION_CLEAR"
] = ~df_08c_eligibility[
    "ACCOUNTING_RECONCILIATION_REVIEW"
].fillna(True)

EXPANDED_GATES_08C = (
    GATE_COLUMNS_08C + [
        "ACCOUNTING_RECONCILIATION_CLEAR"
    ]
)

df_08c_eligibility[
    "DCF_ELIGIBLE_EXPANDED"
] = (
    df_08c_eligibility[
        EXPANDED_GATES_08C
    ].all(axis=1)
)

df_08c_eligibility[
    "FAILED_GATES_EXPANDED"
] = (
    df_08c_eligibility[
        EXPANDED_GATES_08C
    ].apply(
        lambda row:
        " | ".join(
            gate
            for gate in EXPANDED_GATES_08C
            if not row[gate]
        ),
        axis=1
    )
)

df_08c_eligibility[
    "ELIGIBILITY_TRANSITION"
] = np.select(
    [
        (
            df_08c_eligibility[
                "DCF_ELIGIBLE_ORIGINAL"
            ].eq(True)
            &
            df_08c_eligibility[
                "DCF_ELIGIBLE_EXPANDED"
            ]
        ),
        (
            ~df_08c_eligibility[
                "DCF_ELIGIBLE_ORIGINAL"
            ].eq(True)
            &
            df_08c_eligibility[
                "DCF_ELIGIBLE_EXPANDED"
            ]
        ),
        (
            df_08c_eligibility[
                "DCF_ELIGIBLE_ORIGINAL"
            ].eq(True)
            &
            ~df_08c_eligibility[
                "DCF_ELIGIBLE_EXPANDED"
            ]
        )
    ],
    [
        "RETAINED_ELIGIBLE",
        "NEWLY_ELIGIBLE",
        "REVIEW_PREVIOUSLY_ELIGIBLE"
    ],
    default="REMAINS_INELIGIBLE"
)

df_08c_eligible = (
    df_08c_enriched.merge(
        df_08c_eligibility.loc[
            df_08c_eligibility[
                "DCF_ELIGIBLE_EXPANDED"
            ],
            COMPANY_KEYS_08C + [
                "DCF_ELIGIBLE_EXPANDED",
                "ELIGIBILITY_TRANSITION"
            ]
        ],
        on=COMPANY_KEYS_08C,
        how="inner",
        validate="one_to_one"
    )
)

df_08c_recovered_companies = (
    df_08c_eligible.loc[
        df_08c_eligible[
            "ELIGIBILITY_TRANSITION"
        ].eq("NEWLY_ELIGIBLE")
    ].copy()
)

df_08c_remaining_exclusions = (
    df_08c_eligibility.loc[
        ~df_08c_eligibility[
            "DCF_ELIGIBLE_EXPANDED"
        ]
    ].copy()
)

print("\n" + "=" * 90)

print("DCF ELIGIBILITY TRANSITION")

print("=" * 90)

print(
    df_08c_eligibility[
        "ELIGIBILITY_TRANSITION"
    ].value_counts().to_string()
)


# =============================================================================
# 20. ORIGINAL VALUATION COMPLETION DIAGNOSIS
# =============================================================================

validate_columns_08c(
    df_08c_original_valuation,
    COMPANY_KEYS_08C + [
        "SCENARIO",
        "ENTERPRISE_VALUE"
    ],
    "df_08_valuation"
)

df_08c_completed_base = (
    df_08c_original_valuation.loc[
        df_08c_original_valuation[
            "SCENARIO"
        ].astype(str).str.upper().eq("BASE")
        &
        finite_numeric_08c(
            df_08c_original_valuation[
                "ENTERPRISE_VALUE"
            ]
        ).notna(),
        COMPANY_KEYS_08C
    ].drop_duplicates()
)

df_08c_completed_base[
    "BASE_VALUATION_COMPLETED"
] = True

df_08c_valuation_gap = (
    df_08c_eligibility.merge(
        df_08c_completed_base,
        on=COMPANY_KEYS_08C,
        how="left",
        validate="one_to_one"
    )
)

df_08c_valuation_gap[
    "BASE_VALUATION_COMPLETED"
] = (
    df_08c_valuation_gap[
        "BASE_VALUATION_COMPLETED"
    ].eq(True)
)

df_08c_valuation_gap = (
    df_08c_valuation_gap.loc[
        df_08c_valuation_gap[
            "DCF_ELIGIBLE_ORIGINAL"
        ].eq(True)
        &
        ~df_08c_valuation_gap[
            "BASE_VALUATION_COMPLETED"
        ]
    ].copy()
)

df_08c_valuation_gap[
    "VALUATION_GAP_STATUS"
] = (
    "REQUIRES_SCRIPT_08_SCENARIO_DIAGNOSTICS"
)


# =============================================================================
# 21. COVERAGE COMPARISON
# =============================================================================

COVERAGE_MAPPING_08C = {
    "Depreciation & Amortization": (
        "DA_PRELIMINARY",
        "DA_EXPANDED_08C"
    ),
    "EBITDA": (
        "EBITDA_PRELIMINARY",
        "EBITDA_EXPANDED_08C"
    ),
    "CAPEX": (
        "CAPEX_PRELIMINARY",
        "CAPEX_EXPANDED_08C"
    ),
    "FCFF": (
        "FCFF_SCENARIO",
        "FCFF_EXPANDED_08C"
    )
}

population_08c = len(
    df_08c_enriched
)

coverage_records_08c = []

for metric, columns in (
    COVERAGE_MAPPING_08C.items()
):

    original_column, expanded_column = columns

    before = int(
        df_08c_enriched[
            original_column
        ].notna().sum()
    )

    after = int(
        df_08c_enriched[
            expanded_column
        ].notna().sum()
    )

    coverage_records_08c.append({
        "METRIC": metric,
        "BEFORE": before,
        "AFTER": after,
        "NET_RECOVERY": after - before,
        "BEFORE_PCT":
            before / population_08c * 100,
        "AFTER_PCT":
            after / population_08c * 100,
        "COVERAGE_GAIN_PP":
            (after - before)
            / population_08c * 100
    })

original_eligible_08c = int(
    df_08c_eligibility[
        "DCF_ELIGIBLE_ORIGINAL"
    ].eq(True).sum()
)

expanded_eligible_08c = len(
    df_08c_eligible
)

coverage_records_08c.append({
    "METRIC": "DCF Input Eligibility",
    "BEFORE": original_eligible_08c,
    "AFTER": expanded_eligible_08c,
    "NET_RECOVERY":
        expanded_eligible_08c
        - original_eligible_08c,
    "BEFORE_PCT":
        original_eligible_08c
        / population_08c * 100,
    "AFTER_PCT":
        expanded_eligible_08c
        / population_08c * 100,
    "COVERAGE_GAIN_PP":
        (
            expanded_eligible_08c
            - original_eligible_08c
        ) / population_08c * 100
})

df_08c_coverage_comparison = pd.DataFrame(
    coverage_records_08c
)

print("\n" + "=" * 90)

print("VALUATION COVERAGE - BEFORE VS AFTER")

print("=" * 90)

print(
    df_08c_coverage_comparison.round(2)
    .to_string(index=False)
)


# =============================================================================
# 22. REMAINING GATE DIAGNOSTICS
# =============================================================================

gate_records_08c = []

for gate in GATE_COLUMNS_08C:

    before = int(
        df_08c_eligibility[
            f"{gate}_ORIGINAL"
        ].sum()
    )

    after = int(
        df_08c_eligibility[
            gate
        ].sum()
    )

    gate_records_08c.append({
        "GATE": gate,
        "PASSED_BEFORE": before,
        "PASSED_AFTER": after,
        "FAILED_AFTER":
            population_08c - after,
        "NET_RECOVERY": after - before
    })

gate_records_08c.append({
    "GATE":
        "ACCOUNTING_RECONCILIATION_CLEAR",
    "PASSED_BEFORE": np.nan,
    "PASSED_AFTER": int(
        df_08c_eligibility[
            "ACCOUNTING_RECONCILIATION_CLEAR"
        ].sum()
    ),
    "FAILED_AFTER": int(
        (
            ~df_08c_eligibility[
                "ACCOUNTING_RECONCILIATION_CLEAR"
            ]
        ).sum()
    ),
    "NET_RECOVERY": np.nan
})

df_08c_gate_comparison = pd.DataFrame(
    gate_records_08c
)

df_08c_remaining_gate_summary = (
    df_08c_gate_comparison[
        [
            "GATE",
            "FAILED_AFTER"
        ]
    ].sort_values(
        "FAILED_AFTER",
        ascending=False
    )
)


# =============================================================================
# 23. SECTOR COVERAGE
# =============================================================================

sector_source_08c = (
    df_08c_enriched[
        COMPANY_KEYS_08C + [
            "CVM_SECTOR",
            "DA_NEW_RECOVERY_08C",
            "CAPEX_NEW_RECOVERY_08C",
            "FCFF_EXPANDED_08C"
        ]
    ].merge(
        df_08c_eligibility[
            COMPANY_KEYS_08C + [
                "DCF_ELIGIBLE_ORIGINAL",
                "DCF_ELIGIBLE_EXPANDED"
            ]
        ],
        on=COMPANY_KEYS_08C,
        how="inner",
        validate="one_to_one"
    )
)

sector_source_08c[
    "CVM_SECTOR"
] = sector_source_08c[
    "CVM_SECTOR"
].fillna("UNCLASSIFIED")

sector_source_08c[
    "FCFF_AVAILABLE"
] = sector_source_08c[
    "FCFF_EXPANDED_08C"
].notna()

df_08c_sector_summary = (
    sector_source_08c.groupby(
        "CVM_SECTOR",
        dropna=False
    ).agg(
        COMPANIES=(
            "CVM_CODE",
            "size"
        ),
        DA_RECOVERIES=(
            "DA_NEW_RECOVERY_08C",
            "sum"
        ),
        CAPEX_RECOVERIES=(
            "CAPEX_NEW_RECOVERY_08C",
            "sum"
        ),
        FCFF_AVAILABLE=(
            "FCFF_AVAILABLE",
            "sum"
        ),
        ORIGINAL_ELIGIBLE=(
            "DCF_ELIGIBLE_ORIGINAL",
            "sum"
        ),
        EXPANDED_ELIGIBLE=(
            "DCF_ELIGIBLE_EXPANDED",
            "sum"
        )
    ).reset_index()
)

df_08c_sector_summary[
    "ELIGIBILITY_BEFORE_PCT"
] = (
    df_08c_sector_summary[
        "ORIGINAL_ELIGIBLE"
    ]
    /
    df_08c_sector_summary[
        "COMPANIES"
    ] * 100
)

df_08c_sector_summary[
    "ELIGIBILITY_AFTER_PCT"
] = (
    df_08c_sector_summary[
        "EXPANDED_ELIGIBLE"
    ]
    /
    df_08c_sector_summary[
        "COMPANIES"
    ] * 100
)

df_08c_sector_summary[
    "NET_ELIGIBILITY_GAIN"
] = (
    df_08c_sector_summary[
        "EXPANDED_ELIGIBLE"
    ]
    -
    df_08c_sector_summary[
        "ORIGINAL_ELIGIBLE"
    ]
)


# =============================================================================
# 24. ACCOUNT RECONCILIATION REPORT
# =============================================================================

df_08c_reconciliation_review = (
    df_08c_enriched.loc[
        df_08c_enriched[
            "ACCOUNTING_RECONCILIATION_REVIEW"
        ],
        COMPANY_KEYS_08C + [
            "COMPANY_NAME",
            "CVM_SECTOR",
            "DA_PRELIMINARY",
            "DA_RECOVERED_08C",
            "DA_RECONCILIATION_08C",
            "CAPEX_PRELIMINARY",
            "CAPEX_RECOVERED_08C",
            "CAPEX_RECONCILIATION_08C"
        ]
    ].copy()
)


# =============================================================================
# 25. ACCOUNTING AND NUMERICAL VALIDATION
# =============================================================================

validation_records_08c = []


def add_validation_08c(
    name,
    checks
):

    checks = pd.Series(
        checks,
        dtype="boolean"
    ).dropna()

    tested = len(checks)

    passed = int(
        checks.sum()
    )

    failed = tested - passed

    if tested == 0:

        status = "NOT_TESTED"

    elif failed == 0:

        status = "PASSED"

    else:

        status = "FAILED"

    validation_records_08c.append({
        "VALIDATION": name,
        "TESTED": tested,
        "PASSED": passed,
        "FAILED": failed,
        "STATUS": status
    })


add_validation_08c(
    "Corporate population preserved",
    [
        len(df_08c_enriched)
        ==
        len(df_08c_original)
    ]
)

add_validation_08c(
    "Unique corporate identifiers",
    [
        not df_08c_enriched.duplicated(
            COMPANY_KEYS_08C
        ).any()
    ]
)

for metric in [
    "DA",
    "CAPEX"
]:

    original_column = (
        f"{metric}_PRELIMINARY"
    )

    expanded_column = (
        f"{metric}_EXPANDED_08C"
    )

    original_available = (
        df_08c_enriched[
            original_column
        ].notna()
    )

    add_validation_08c(
        f"Original {metric} values preserved",
        np.isclose(
            df_08c_enriched.loc[
                original_available,
                original_column
            ],
            df_08c_enriched.loc[
                original_available,
                expanded_column
            ],
            atol=ABS_TOLERANCE_08C,
            rtol=REL_TOLERANCE_08C
        )
    )

    expanded_available = (
        df_08c_enriched[
            expanded_column
        ].notna()
    )

    add_validation_08c(
        f"Non-negative {metric}",
        df_08c_enriched.loc[
            expanded_available,
            expanded_column
        ].ge(0)
    )

    new_recovery = df_08c_enriched[
        f"{metric}_NEW_RECOVERY_08C"
    ]

    add_validation_08c(
        f"{metric} recovery fills missing values only",
        [
            df_08c_enriched.loc[
                new_recovery,
                original_column
            ].isna().all()
        ]
    )

ebitda_available_08c = (
    df_08c_enriched[
        "EBITDA_EXPANDED_08C"
    ].notna()
)

add_validation_08c(
    "EBITDA accounting identity",
    np.isclose(
        df_08c_enriched.loc[
            ebitda_available_08c,
            "EBITDA_EXPANDED_08C"
        ],
        (
            df_08c_enriched.loc[
                ebitda_available_08c,
                "EBIT"
            ]
            +
            df_08c_enriched.loc[
                ebitda_available_08c,
                "DA_EXPANDED_08C"
            ]
        ),
        atol=ABS_TOLERANCE_08C,
        rtol=REL_TOLERANCE_08C
    )
)

fcff_available_08c = (
    df_08c_enriched[
        "FCFF_EXPANDED_08C"
    ].notna()
)

expected_fcff_08c = (
    df_08c_enriched[
        "NOPAT_EXPANDED_08C"
    ]
    +
    df_08c_enriched[
        "DA_EXPANDED_08C"
    ]
    -
    df_08c_enriched[
        "CAPEX_EXPANDED_08C"
    ]
    -
    df_08c_enriched[
        "CHANGE_OPERATING_WC_PROXY"
    ]
)

add_validation_08c(
    "FCFF accounting identity",
    np.isclose(
        df_08c_enriched.loc[
            fcff_available_08c,
            "FCFF_EXPANDED_08C"
        ],
        expected_fcff_08c.loc[
            fcff_available_08c
        ],
        atol=ABS_TOLERANCE_08C,
        rtol=REL_TOLERANCE_08C
    )
)

add_validation_08c(
    "All expanded eligibility gates passed",
    df_08c_eligibility.loc[
        df_08c_eligibility[
            "DCF_ELIGIBLE_EXPANDED"
        ],
        EXPANDED_GATES_08C
    ].all(axis=1)
)

add_validation_08c(
    "Eligibility population partition",
    [
        len(df_08c_eligible)
        +
        len(df_08c_remaining_exclusions)
        ==
        population_08c
    ]
)

numeric_columns_08c = (
    df_08c_enriched.select_dtypes(
        include=np.number
    ).columns
)

numeric_values_08c = (
    df_08c_enriched[
        numeric_columns_08c
    ].to_numpy(
        dtype=float,
        na_value=np.nan
    )
)

add_validation_08c(
    "No infinite numerical values",
    [
        not np.isinf(
            numeric_values_08c
        ).any()
    ]
)

add_validation_08c(
    "Original source dimensions preserved",
    [
        SOURCE_OBJECTS_08C[name].shape
        ==
        SOURCE_SHAPES_08C[name]
        for name in REQUIRED_OBJECTS_08C
    ]
)

add_validation_08c(
    "Production valuation flag remains disabled",
    ~df_08c_enriched[
        "PRODUCTION_VALUATION_READY"
    ]
)

df_08c_validation = pd.DataFrame(
    validation_records_08c
)

print("\n" + "=" * 90)

print("VALIDATION RESULTS")

print("=" * 90)

print(
    df_08c_validation.to_string(
        index=False
    )
)

validation_failures_08c = int(
    df_08c_validation[
        "FAILED"
    ].sum()
)

validation_not_tested_08c = int(
    df_08c_validation[
        "STATUS"
    ].eq("NOT_TESTED").sum()
)

if validation_failures_08c > 0:

    raise RuntimeError(
        "08C validation failures detected. "
        "Inspect df_08c_validation before "
        "exporting results."
    )


# =============================================================================
# 26. ANALYTICAL PLOTS
# =============================================================================

plt.rcParams.update({
    "figure.figsize": (13, 7),
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "font.size": 10
})

COLOR_ORIGINAL_08C = "#607D8B"

COLOR_EXPANDED_08C = "#00796B"

COLOR_RECOVERY_08C = "#1565C0"

COLOR_REVIEW_08C = "#C62828"

COLOR_ACCENT_08C = "#EF6C00"


# =============================================================================
# PLOT 169 - ACCOUNTING COVERAGE COMPARISON
# =============================================================================

fig, ax = plt.subplots()

positions = np.arange(
    len(df_08c_coverage_comparison)
)

width = 0.36

ax.bar(
    positions - width / 2,
    df_08c_coverage_comparison[
        "BEFORE_PCT"
    ],
    width,
    label="Original",
    color=COLOR_ORIGINAL_08C
)

ax.bar(
    positions + width / 2,
    df_08c_coverage_comparison[
        "AFTER_PCT"
    ],
    width,
    label="Expanded",
    color=COLOR_EXPANDED_08C
)

ax.set_xticks(
    positions
)

ax.set_xticklabels(
    df_08c_coverage_comparison[
        "METRIC"
    ],
    rotation=15,
    ha="right"
)

ax.set_ylim(0, 110)

ax.set_ylabel("Coverage (%)")

ax.set_title(
    "Accounting Coverage Expansion | Before vs After"
)

ax.legend()

save_plot_08c(
    fig,
    "169_accounting_coverage_comparison.png"
)


# =============================================================================
# PLOT 170 - NET RECOVERY BY METRIC
# =============================================================================

fig, ax = plt.subplots()

ax.barh(
    df_08c_coverage_comparison[
        "METRIC"
    ],
    df_08c_coverage_comparison[
        "NET_RECOVERY"
    ],
    color=COLOR_RECOVERY_08C
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlabel(
    "Net additional companies"
)

ax.set_title(
    "Net Accounting Coverage Recovery"
)

save_plot_08c(
    fig,
    "170_net_accounting_recovery.png"
)


# =============================================================================
# PLOT 171 - COVERAGE GAIN
# =============================================================================

fig, ax = plt.subplots()

ax.barh(
    df_08c_coverage_comparison[
        "METRIC"
    ],
    df_08c_coverage_comparison[
        "COVERAGE_GAIN_PP"
    ],
    color=COLOR_EXPANDED_08C
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlabel(
    "Coverage gain (percentage points)"
)

ax.set_title(
    "Financial Data Coverage Improvement"
)

save_plot_08c(
    fig,
    "171_coverage_gain_percentage_points.png"
)


# =============================================================================
# PLOT 172 - ORIGINAL ELIGIBILITY BOTTLENECKS
# =============================================================================

plot_data = (
    df_08c_original_gate_summary.sort_values(
        "FAILED"
    )
)

fig, ax = plt.subplots()

ax.barh(
    plot_data["GATE"],
    plot_data["FAILED"],
    color=COLOR_REVIEW_08C
)

ax.set_xlabel(
    "Companies failing each gate"
)

ax.set_title(
    "Original DCF Eligibility Bottlenecks"
)

save_plot_08c(
    fig,
    "172_original_eligibility_bottlenecks.png"
)


# =============================================================================
# PLOT 173 - REMAINING ELIGIBILITY BOTTLENECKS
# =============================================================================

plot_data = (
    df_08c_remaining_gate_summary.sort_values(
        "FAILED_AFTER"
    )
)

fig, ax = plt.subplots()

ax.barh(
    plot_data["GATE"],
    plot_data["FAILED_AFTER"],
    color=COLOR_ACCENT_08C
)

ax.set_xlabel(
    "Companies failing each gate"
)

ax.set_title(
    "Remaining DCF Eligibility Bottlenecks"
)

save_plot_08c(
    fig,
    "173_remaining_eligibility_bottlenecks.png"
)


# =============================================================================
# PLOT 174 - ELIGIBILITY TRANSITION
# =============================================================================

plot_data = (
    df_08c_eligibility[
        "ELIGIBILITY_TRANSITION"
    ].value_counts()
)

fig, ax = plt.subplots()

ax.barh(
    plot_data.index,
    plot_data.values,
    color=COLOR_RECOVERY_08C
)

ax.set_xlabel(
    "Number of companies"
)

ax.set_title(
    "DCF Eligibility Transition Analysis"
)

save_plot_08c(
    fig,
    "174_dcf_eligibility_transition.png"
)


# =============================================================================
# PLOT 175 - D&A SEMANTIC CLASSIFICATION
# =============================================================================

plot_data = (
    df_08c_da_audit[
        "SEMANTIC_STATUS"
    ].value_counts()
    .sort_values()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    ax.barh(
        plot_data.index,
        plot_data.values,
        color=COLOR_RECOVERY_08C
    )

    ax.set_xlabel(
        "Accounting records"
    )

    ax.set_title(
        "Depreciation and Amortization | Semantic Audit"
    )

    save_plot_08c(
        fig,
        "175_da_semantic_classification.png"
    )

else:

    skip_plot_08c(
        "175",
        "No D&A audit records"
    )


# =============================================================================
# PLOT 176 - CAPEX SEMANTIC CLASSIFICATION
# =============================================================================

plot_data = (
    df_08c_capex_audit[
        "SEMANTIC_STATUS"
    ].value_counts()
    .sort_values()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    ax.barh(
        plot_data.index,
        plot_data.values,
        color=COLOR_EXPANDED_08C
    )

    ax.set_xlabel(
        "Accounting records"
    )

    ax.set_title(
        "Capital Expenditure | Semantic Audit"
    )

    save_plot_08c(
        fig,
        "176_capex_semantic_classification.png"
    )

else:

    skip_plot_08c(
        "176",
        "No CAPEX audit records"
    )


# =============================================================================
# PLOT 177 - HIERARCHICAL D&A RESOLUTION
# =============================================================================

plot_data = (
    df_08c_component_resolution.loc[
        df_08c_component_resolution[
            "METRIC"
        ].eq("DA"),
        "RESOLUTION_STATUS"
    ].value_counts()
    .sort_values()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    ax.barh(
        plot_data.index,
        plot_data.values,
        color=COLOR_RECOVERY_08C
    )

    ax.set_xlabel(
        "Corporate filings"
    )

    ax.set_title(
        "D&A Hierarchical Account Resolution"
    )

    save_plot_08c(
        fig,
        "177_da_hierarchical_resolution.png"
    )

else:

    skip_plot_08c(
        "177",
        "No D&A resolution records"
    )


# =============================================================================
# PLOT 178 - HIERARCHICAL CAPEX RESOLUTION
# =============================================================================

plot_data = (
    df_08c_component_resolution.loc[
        df_08c_component_resolution[
            "METRIC"
        ].eq("CAPEX"),
        "RESOLUTION_STATUS"
    ].value_counts()
    .sort_values()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    ax.barh(
        plot_data.index,
        plot_data.values,
        color=COLOR_EXPANDED_08C
    )

    ax.set_xlabel(
        "Corporate filings"
    )

    ax.set_title(
        "CAPEX Hierarchical Account Resolution"
    )

    save_plot_08c(
        fig,
        "178_capex_hierarchical_resolution.png"
    )

else:

    skip_plot_08c(
        "178",
        "No CAPEX resolution records"
    )


# =============================================================================
# PLOT 179 - SECTOR ELIGIBILITY COVERAGE
# =============================================================================

plot_data = (
    df_08c_sector_summary.loc[
        df_08c_sector_summary[
            "COMPANIES"
        ].ge(
            MIN_SECTOR_OBSERVATIONS_08C
        )
    ].sort_values(
        "ELIGIBILITY_AFTER_PCT",
        ascending=False
    ).head(
        TOP_COMPANIES_08C
    ).sort_values(
        "ELIGIBILITY_AFTER_PCT"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    positions = np.arange(
        len(plot_data)
    )

    ax.barh(
        positions - 0.18,
        plot_data[
            "ELIGIBILITY_BEFORE_PCT"
        ],
        height=0.35,
        label="Original",
        color=COLOR_ORIGINAL_08C
    )

    ax.barh(
        positions + 0.18,
        plot_data[
            "ELIGIBILITY_AFTER_PCT"
        ],
        height=0.35,
        label="Expanded",
        color=COLOR_EXPANDED_08C
    )

    ax.set_yticks(
        positions
    )

    ax.set_yticklabels(
        plot_data["CVM_SECTOR"]
    )

    ax.set_xlabel(
        "DCF input eligibility (%)"
    )

    ax.set_title(
        "Sector Valuation Coverage | Before vs After"
    )

    ax.legend()

    save_plot_08c(
        fig,
        "179_sector_valuation_coverage.png"
    )

else:

    skip_plot_08c(
        "179",
        "Insufficient sector observations"
    )


# =============================================================================
# PLOT 180 - SECTOR ACCOUNTING RECOVERY
# =============================================================================

plot_data = (
    df_08c_sector_summary.assign(
        TOTAL_RECOVERIES=lambda frame:
        frame["DA_RECOVERIES"]
        +
        frame["CAPEX_RECOVERIES"]
    ).sort_values(
        "TOTAL_RECOVERIES",
        ascending=False
    ).head(
        TOP_COMPANIES_08C
    ).sort_values(
        "TOTAL_RECOVERIES"
    )
)

if plot_data[
    "TOTAL_RECOVERIES"
].sum() > 0:

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(
        plot_data["CVM_SECTOR"],
        plot_data["DA_RECOVERIES"],
        label="D&A recoveries",
        color=COLOR_RECOVERY_08C
    )

    ax.barh(
        plot_data["CVM_SECTOR"],
        plot_data["CAPEX_RECOVERIES"],
        left=plot_data["DA_RECOVERIES"],
        label="CAPEX recoveries",
        color=COLOR_EXPANDED_08C
    )

    ax.set_xlabel(
        "Metric recovery events"
    )

    ax.set_title(
        "Accounting Recovery by Sector"
    )

    ax.legend()

    save_plot_08c(
        fig,
        "180_sector_accounting_recovery.png"
    )

else:

    skip_plot_08c(
        "180",
        "No additional accounting recovery"
    )


# =============================================================================
# PLOT 181 - NEWLY RECOVERED D&A
# =============================================================================

plot_data = (
    df_08c_enriched.loc[
        df_08c_enriched[
            "DA_NEW_RECOVERY_08C"
        ]
    ].nlargest(
        TOP_COMPANIES_08C,
        "DA_EXPANDED_08C"
    ).sort_values(
        "DA_EXPANDED_08C"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(
        plot_data["COMPANY_NAME"],
        plot_data[
            "DA_EXPANDED_08C"
        ] / 1e6,
        color=COLOR_RECOVERY_08C
    )

    ax.set_xlabel(
        "Recovered D&A (BRL million)"
    )

    ax.set_title(
        "Largest Newly Identified D&A Values"
    )

    save_plot_08c(
        fig,
        "181_newly_recovered_da.png"
    )

else:

    skip_plot_08c(
        "181",
        "No new D&A recoveries"
    )


# =============================================================================
# PLOT 182 - NEWLY RECOVERED CAPEX
# =============================================================================

plot_data = (
    df_08c_enriched.loc[
        df_08c_enriched[
            "CAPEX_NEW_RECOVERY_08C"
        ]
    ].nlargest(
        TOP_COMPANIES_08C,
        "CAPEX_EXPANDED_08C"
    ).sort_values(
        "CAPEX_EXPANDED_08C"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    ax.barh(
        plot_data["COMPANY_NAME"],
        plot_data[
            "CAPEX_EXPANDED_08C"
        ] / 1e6,
        color=COLOR_EXPANDED_08C
    )

    ax.set_xlabel(
        "Recovered CAPEX (BRL million)"
    )

    ax.set_title(
        "Largest Newly Identified CAPEX Values"
    )

    save_plot_08c(
        fig,
        "182_newly_recovered_capex.png"
    )

else:

    skip_plot_08c(
        "182",
        "No new CAPEX recoveries"
    )


# =============================================================================
# PLOT 183 - NEWLY AVAILABLE FCFF
# =============================================================================

plot_data = (
    df_08c_enriched.loc[
        df_08c_enriched[
            "FCFF_SCENARIO"
        ].isna()
        &
        df_08c_enriched[
            "FCFF_EXPANDED_08C"
        ].notna()
    ].copy()
)

plot_data[
    "ABS_FCFF"
] = plot_data[
    "FCFF_EXPANDED_08C"
].abs()

plot_data = plot_data.nlargest(
    TOP_COMPANIES_08C,
    "ABS_FCFF"
).sort_values(
    "FCFF_EXPANDED_08C"
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    colors = np.where(
        plot_data[
            "FCFF_EXPANDED_08C"
        ].ge(0),
        COLOR_EXPANDED_08C,
        COLOR_REVIEW_08C
    )

    ax.barh(
        plot_data["COMPANY_NAME"],
        plot_data[
            "FCFF_EXPANDED_08C"
        ] / 1e6,
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "FCFF scenario (BRL million)"
    )

    ax.set_title(
        "Newly Available Free Cash Flow to Firm"
    )

    save_plot_08c(
        fig,
        "183_newly_available_fcff.png"
    )

else:

    skip_plot_08c(
        "183",
        "No additional FCFF observations"
    )


# =============================================================================
# PLOT 184 - EXPANDED CAPEX INTENSITY
# =============================================================================

plot_data = (
    df_08c_enriched[
        "CAPEX_TO_REVENUE_EXPANDED_PCT"
    ].dropna()
)

if len(plot_data) >= 3:

    fig, ax = plt.subplots()

    ax.hist(
        plot_data,
        bins=30,
        color=COLOR_EXPANDED_08C,
        edgecolor="white"
    )

    ax.axvline(
        plot_data.median(),
        color=COLOR_ACCENT_08C,
        linestyle="--",
        label=(
            f"Median: "
            f"{plot_data.median():.2f}%"
        )
    )

    ax.set_xlabel(
        "CAPEX / Revenue (%)"
    )

    ax.set_ylabel(
        "Companies"
    )

    ax.set_title(
        "Expanded Corporate CAPEX Intensity"
    )

    ax.legend()

    save_plot_08c(
        fig,
        "184_expanded_capex_intensity.png"
    )

else:

    skip_plot_08c(
        "184",
        "Insufficient CAPEX observations"
    )


# =============================================================================
# PLOT 185 - D&A VS CAPEX
# =============================================================================

plot_data = (
    df_08c_enriched[
        [
            "DA_EXPANDED_08C",
            "CAPEX_EXPANDED_08C"
        ]
    ].dropna()
)

if len(plot_data) >= 3:

    fig, ax = plt.subplots()

    ax.scatter(
        plot_data[
            "DA_EXPANDED_08C"
        ] / 1e6,
        plot_data[
            "CAPEX_EXPANDED_08C"
        ] / 1e6,
        alpha=0.65,
        color=COLOR_RECOVERY_08C
    )

    max_value = (
        plot_data.max().max() / 1e6
    )

    ax.plot(
        [0, max_value],
        [0, max_value],
        linestyle="--",
        color=COLOR_ACCENT_08C,
        label="CAPEX = D&A"
    )

    ax.set_xlabel(
        "D&A (BRL million)"
    )

    ax.set_ylabel(
        "CAPEX (BRL million)"
    )

    ax.set_title(
        "Corporate Reinvestment | CAPEX vs D&A"
    )

    ax.legend()

    save_plot_08c(
        fig,
        "185_expanded_capex_vs_da.png"
    )

else:

    skip_plot_08c(
        "185",
        "Insufficient paired observations"
    )


# =============================================================================
# PLOT 186 - EXECUTIVE COVERAGE SCORECARD
# =============================================================================

fig, ax = plt.subplots(
    figsize=(14, 8)
)

ax.axis("off")

scorecard_data_08c = (
    df_08c_coverage_comparison[
        [
            "METRIC",
            "BEFORE",
            "AFTER",
            "NET_RECOVERY",
            "COVERAGE_GAIN_PP"
        ]
    ].copy()
)

scorecard_data_08c[
    "COVERAGE_GAIN_PP"
] = scorecard_data_08c[
    "COVERAGE_GAIN_PP"
].map(
    lambda value:
    f"{value:+.2f} pp"
)

table = ax.table(
    cellText=scorecard_data_08c.values,
    colLabels=[
        "Financial Metric",
        "Before",
        "After",
        "Net Gain",
        "Coverage Gain"
    ],
    cellLoc="center",
    loc="center",
    colWidths=[
        0.34,
        0.13,
        0.13,
        0.16,
        0.20
    ]
)

table.auto_set_font_size(False)

table.set_fontsize(11)

table.scale(
    1,
    2.4
)

for (
    row,
    column
), cell in table.get_celld().items():

    if row == 0:

        cell.set_facecolor(
            "#16324F"
        )

        cell.set_text_props(
            color="white",
            weight="bold"
        )

    elif row % 2 == 0:

        cell.set_facecolor(
            "#E8F0F5"
        )

    else:

        cell.set_facecolor(
            "#F8FAFC"
        )

ax.set_title(
    "Valuation Coverage Expansion | Executive Scorecard",
    fontsize=18,
    fontweight="bold",
    pad=30
)

ax.text(
    0.5,
    0.12,
    (
        "Preliminary accounting recovery | "
        "Expanded DCF input eligibility only\n"
        "No new DCF valuations or market "
        "investment recommendations generated"
    ),
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    color="#455A64"
)

save_plot_08c(
    fig,
    "186_valuation_coverage_executive_scorecard.png"
)


# =============================================================================
# 27. GOVERNANCE AND READINESS
# =============================================================================

df_08c_readiness = pd.DataFrame([
    {
        "COMPONENT": "Original financial population",
        "STATUS": "PRESERVED",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Expanded D&A recognition",
        "STATUS": "PRELIMINARY",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Expanded CAPEX recognition",
        "STATUS": "PRELIMINARY",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Accounting completeness",
        "STATUS": "REQUIRES_FURTHER_REVIEW",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "IFRS 16 lease consistency",
        "STATUS": "PENDING",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Company-specific beta",
        "STATUS": "PENDING_SCRIPT_08D",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Expanded DCF execution",
        "STATUS": "PENDING_SCRIPT_08_REVALIDATION",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Market price integration",
        "STATUS": "PENDING_SCRIPT_08D",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Point-in-time validation",
        "STATUS": "PENDING",
        "PRODUCTION_READY": False
    },
    {
        "COMPONENT": "Investment recommendation",
        "STATUS": "NOT_READY",
        "PRODUCTION_READY": False
    }
])


# =============================================================================
# 28. REPORT EXPORT
# =============================================================================

REPORTS_MAPPING_08C = {
    "08C_original_gate_summary.csv":
        df_08c_original_gate_summary,

    "08C_da_account_audit.csv":
        df_08c_da_audit,

    "08C_capex_account_audit.csv":
        df_08c_capex_audit,

    "08C_component_resolution.csv":
        df_08c_component_resolution,

    "08C_recovered_accounts.csv":
        df_08c_recovered_accounts,

    "08C_resolution_summary.csv":
        df_08c_resolution_summary,

    "08C_coverage_comparison.csv":
        df_08c_coverage_comparison,

    "08C_gate_comparison.csv":
        df_08c_gate_comparison,

    "08C_expanded_eligibility.csv":
        df_08c_eligibility,

    "08C_recovered_companies.csv":
        df_08c_recovered_companies,

    "08C_remaining_exclusions.csv":
        df_08c_remaining_exclusions,

    "08C_sector_summary.csv":
        df_08c_sector_summary,

    "08C_original_valuation_gap.csv":
        df_08c_valuation_gap,

    "08C_reconciliation_review.csv":
        df_08c_reconciliation_review,

    "08C_validation.csv":
        df_08c_validation,

    "08C_readiness.csv":
        df_08c_readiness
}

for filename, dataframe in (
    REPORTS_MAPPING_08C.items()
):

    save_report_08c(
        dataframe,
        filename
    )


# =============================================================================
# 29. PUBLISH OUTPUTS TO SPYDER NAMESPACE
# =============================================================================

shell_08c = get_ipython()

if shell_08c is not None:

    output_objects_08c = {
        name: value
        for name, value in list(
            globals().items()
        )
        if (
            name.startswith("df_08c_")
            and isinstance(
                value,
                pd.DataFrame
            )
        )
    }

    shell_08c.user_ns.update(
        output_objects_08c
    )


# =============================================================================
# 30. EXECUTIVE COMPANY RECOVERY REPORT
# =============================================================================

print("\n" + "=" * 90)

print("NEWLY ELIGIBLE COMPANIES")

print("=" * 90)

if not df_08c_recovered_companies.empty:

    print(
        df_08c_recovered_companies[
            [
                "CVM_CODE",
                "COMPANY_NAME",
                "CVM_SECTOR",
                "DA_SOURCE_08C",
                "CAPEX_SOURCE_08C"
            ]
        ].sort_values(
            "COMPANY_NAME"
        ).to_string(
            index=False
        )
    )

else:

    print(
        "No additional companies passed "
        "all expanded eligibility gates."
    )

print("\n" + "=" * 90)

print("REMAINING ELIGIBILITY RESTRICTIONS")

print("=" * 90)

print(
    df_08c_remaining_gate_summary.to_string(
        index=False
    )
)


# =============================================================================
# 31. FINAL EXECUTION STATUS
# =============================================================================

execution_time_08c = (
    time.perf_counter()
    -
    START_TIME_08C
)

print("\n" + "=" * 90)

print("FINAL EXECUTION STATUS - SCRIPT 08C")

print("=" * 90)

print(
    "Corporate financial population:",
    population_08c
)

print(
    "Original D&A availability:",
    df_08c_enriched[
        "DA_PRELIMINARY"
    ].notna().sum()
)

print(
    "Expanded D&A availability:",
    df_08c_enriched[
        "DA_EXPANDED_08C"
    ].notna().sum()
)

print(
    "New D&A recoveries:",
    df_08c_enriched[
        "DA_NEW_RECOVERY_08C"
    ].sum()
)

print(
    "Original CAPEX availability:",
    df_08c_enriched[
        "CAPEX_PRELIMINARY"
    ].notna().sum()
)

print(
    "Expanded CAPEX availability:",
    df_08c_enriched[
        "CAPEX_EXPANDED_08C"
    ].notna().sum()
)

print(
    "New CAPEX recoveries:",
    df_08c_enriched[
        "CAPEX_NEW_RECOVERY_08C"
    ].sum()
)

print(
    "Expanded EBITDA availability:",
    df_08c_enriched[
        "EBITDA_EXPANDED_08C"
    ].notna().sum()
)

print(
    "Original FCFF availability:",
    df_08c_enriched[
        "FCFF_SCENARIO"
    ].notna().sum()
)

print(
    "Expanded FCFF availability:",
    df_08c_enriched[
        "FCFF_EXPANDED_08C"
    ].notna().sum()
)

print(
    "Original DCF eligible companies:",
    original_eligible_08c
)

print(
    "Expanded DCF input eligible companies:",
    expanded_eligible_08c
)

print(
    "Newly eligible companies:",
    len(df_08c_recovered_companies)
)

print(
    "Remaining excluded companies:",
    len(df_08c_remaining_exclusions)
)

print(
    "Original completed Base Case valuations:",
    len(df_08c_completed_base)
)

print(
    "Original eligible companies without valuation:",
    len(df_08c_valuation_gap)
)

print(
    "Accounting reconciliation reviews:",
    len(df_08c_reconciliation_review)
)

print(
    "Generated plots:",
    PLOT_COUNTER_08C
)

print(
    "Skipped plots:",
    SKIPPED_PLOTS_08C
)

print(
    "Reports saved:",
    REPORT_COUNTER_08C
)

print(
    "Validation failures:",
    validation_failures_08c
)

print(
    "Validation checks not tested:",
    validation_not_tested_08c
)

print(
    "Output files saved:",
    SAVE_OUTPUTS_08C
)

print(
    f"Execution time: "
    f"{execution_time_08c:.2f}s"
)

print("Additional API requests: NO")

print("Original source modified: NO")

print("Synthetic accounting values: NO")

print("New DCF valuations executed: NO")

print("Individual market beta integrated: NO")

print("Production valuation ready: NO")

print("Point-in-time ready: NO")

print("Machine learning ready: NO")

print("Investment recommendation ready: NO")

print("=" * 90)

print(
    "STATUS: PRELIMINARY VALUATION "
    "COVERAGE EXPANSION COMPLETED"
)

print("=" * 90)

# =============================================================================
# END OF SCRIPT 08C
# =============================================================================