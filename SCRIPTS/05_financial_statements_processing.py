# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 10:51:10 2026

@author: maxin
"""


"""
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 05 - FINANCIAL STATEMENTS PROCESSING

Financial statements standardization, accounting validation,
reporting period classification and financial account extraction.

Data source:
    CVM - DFP and ITR consolidated financial statements.

Processing principles:
    - Preserve original source datasets.
    - No additional API requests.
    - No synthetic financial data.
    - No financial statement imputation.
    - No premature point-in-time integration.
    - No mixing of DFP and ITR reporting periods.
    - Preserve reporting versions and comparative observations.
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
SCRIPTS_DIR = PROJECT_ROOT / "SCRIPTS"

OUTPUT_DIR = PROJECT_ROOT / "OUTPUT"
PLOTS_DIR = OUTPUT_DIR / "PLOTS"
REPORTS_DIR = OUTPUT_DIR / "REPORTS"
MODELS_DIR = OUTPUT_DIR / "MODELS"

SAVE_OUTPUTS = True

DPI = 300

ACCOUNTING_ABSOLUTE_TOLERANCE = 2000.0
ACCOUNTING_RELATIVE_TOLERANCE = 0.000001

MINIMUM_PLOT_OBSERVATIONS = 5

COLLECTION_TIMESTAMP = pd.Timestamp.now()

STATEMENT_TYPES = {
    "BPA": "Balance Sheet - Assets",
    "BPP": "Balance Sheet - Liabilities and Equity",
    "DRE": "Income Statement",
    "DFC_MI": "Cash Flow Statement - Indirect Method",
    "DFC_MD": "Cash Flow Statement - Direct Method"
}

MONETARY_SCALE = {
    "UNIDADE": 1.0,
    "UNIDADES": 1.0,
    "MIL": 1000.0,
    "MILHAR": 1000.0,
    "MILHARES": 1000.0,
    "MILHAO": 1000000.0,
    "MILHOES": 1000000.0
}

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 05 - FINANCIAL STATEMENTS PROCESSING")
print("=" * 90)

print(f"Execution date : {datetime.now()}")
print(f"Save outputs   : {SAVE_OUTPUTS}")
print("API requests   : DISABLED")
print("Source changes : DISABLED")


# ============================================================
# 03. PROJECT STRUCTURE VALIDATION
# ============================================================

required_directories = [
    CONFIG_DIR,
    INPUT_DIR,
    SCRIPTS_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    MODELS_DIR
]

missing_directories = [
    str(directory)
    for directory in required_directories
    if not directory.exists()
]

if missing_directories:
    raise RuntimeError(
        f"Missing project directories: {missing_directories}"
    )

print("\nProject structure validated.")


# ============================================================
# 04. SAFE SOURCE NAMESPACE RESOLUTION
# ============================================================

print("\n" + "=" * 90)
print("SOURCE NAMESPACE VALIDATION")
print("=" * 90)


def resolve_source_object(object_name):

    candidates = []

    candidates.append(globals())

    ipython_instance = get_ipython()

    if ipython_instance is not None:

        user_namespace = getattr(
            ipython_instance,
            "user_ns",
            None
        )

        global_namespace = getattr(
            ipython_instance,
            "user_global_ns",
            None
        )

        if isinstance(user_namespace, dict):
            candidates.append(user_namespace)

        if isinstance(global_namespace, dict):
            candidates.append(global_namespace)

    for namespace in candidates:

        if object_name in namespace:

            value = namespace[object_name]

            if value is not None:
                return value

    return None


source_financial_data = resolve_source_object(
    "cvm_financial_data"
)

source_registry = resolve_source_object(
    "df_cvm_registry"
)

if not isinstance(source_financial_data, dict):

    raise RuntimeError(
        "CVM financial datasets are not accessible in the "
        "current execution namespace. "
        "Use the existing IPython console without restarting "
        "the kernel. No API extraction was performed."
    )

if not isinstance(source_registry, pd.DataFrame):

    raise RuntimeError(
        "CVM corporate registry is not accessible. "
        "No API extraction was performed."
    )

print("[OK] CVM financial datasets available.")
print("[OK] CVM corporate registry available.")

print(
    f"Registry dimensions: "
    f"{source_registry.shape}"
)


# ============================================================
# 05. SOURCE DATASET INVENTORY
# ============================================================

print("\n" + "=" * 90)
print("FINANCIAL SOURCE INVENTORY")
print("=" * 90)

financial_source_inventory = []

financial_source_frames = []


def inventory_financial_data(
    node,
    path=()
):

    if isinstance(node, pd.DataFrame):

        financial_source_frames.append(
            (path, node)
        )

        financial_source_inventory.append({
            "SOURCE_PATH": str(path),
            "ROWS": len(node),
            "COLUMNS": len(node.columns),
            "COLUMN_NAMES": " | ".join(
                map(str, node.columns)
            )
        })

    elif isinstance(node, dict):

        for key, value in node.items():

            inventory_financial_data(
                value,
                path + (key,)
            )


inventory_financial_data(
    source_financial_data
)

df_financial_source_inventory = pd.DataFrame(
    financial_source_inventory
)

if df_financial_source_inventory.empty:

    raise RuntimeError(
        "No financial DataFrames found in source dictionary."
    )

print(
    df_financial_source_inventory[
        ["SOURCE_PATH", "ROWS", "COLUMNS"]
    ].to_string(index=False)
)

print(
    f"\nFinancial datasets found: "
    f"{len(financial_source_frames)}"
)

print(
    f"Financial records found: "
    f"{df_financial_source_inventory['ROWS'].sum():,}"
)


# ============================================================
# 06. TEXT AND IDENTIFIER STANDARDIZATION
# ============================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().upper()

    value = unicodedata.normalize(
        "NFKD",
        value
    )

    value = "".join(
        char
        for char in value
        if not unicodedata.combining(char)
    )

    return re.sub(
        r"\s+",
        " ",
        value
    ).strip()


def normalize_cnpj(value):

    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    digits = re.sub(
        r"\D",
        "",
        value
    )

    if not digits or len(digits) > 14:
        return pd.NA

    return digits.zfill(14)


def normalize_account(value):

    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    if not re.fullmatch(
        r"\d+(?:\.\d+)*",
        value
    ):
        return pd.NA

    return value


# ============================================================
# 07. SOURCE PATH CLASSIFICATION
# ============================================================

def classify_source_path(path):

    flattened = []

    for element in path:

        if isinstance(element, tuple):

            flattened.extend(
                str(item)
                for item in element
            )

        else:

            flattened.append(
                str(element)
            )

    tokens = [
        token.upper().strip()
        for token in flattened
    ]

    document_type = next(
        (
            token
            for token in tokens
            if token in {"DFP", "ITR"}
        ),
        None
    )

    statement_type = next(
        (
            token
            for token in tokens
            if token in STATEMENT_TYPES
        ),
        None
    )

    source_year = next(
        (
            int(token)
            for token in tokens
            if re.fullmatch(r"20\d{2}", token)
        ),
        None
    )

    return (
        document_type,
        statement_type,
        source_year
    )


# ============================================================
# 08. REQUIRED FINANCIAL SCHEMA
# ============================================================

REQUIRED_COLUMNS = {
    "CNPJ_CIA",
    "CD_CVM",
    "DENOM_CIA",
    "DT_REFER",
    "VERSAO",
    "ORDEM_EXERC",
    "DT_FIM_EXERC",
    "CD_CONTA",
    "DS_CONTA",
    "VL_CONTA",
    "MOEDA",
    "ESCALA_MOEDA"
}

OPTIONAL_COLUMNS = {
    "DT_INI_EXERC",
    "GRUPO_DFP",
    "ST_CONTA_FIXA",
    "DT_RECEB",
    "DT_ENTREGA",
    "DT_PUBLICACAO",
    "DT_ENVIO"
}

financial_processing_errors = []

financial_quality_records = []

processed_financial_frames = []


# ============================================================
# 09. REPORTING PERIOD CLASSIFICATION
# ============================================================

def classify_reporting_period(
    statement_type,
    start_dates,
    end_dates
):

    result = pd.Series(
        "UNKNOWN_PERIOD",
        index=end_dates.index,
        dtype="object"
    )

    if statement_type in {"BPA", "BPP"}:

        result.loc[
            end_dates.notna()
        ] = "POINT_IN_TIME"

        return result

    duration = (
        end_dates - start_dates
    ).dt.days + 1

    result.loc[
        duration.between(75, 110)
    ] = "QUARTERLY"

    result.loc[
        duration.between(160, 205)
    ] = "SIX_MONTH_CUMULATIVE"

    result.loc[
        duration.between(250, 295)
    ] = "NINE_MONTH_CUMULATIVE"

    result.loc[
        duration.between(350, 380)
    ] = "ANNUAL"

    result.loc[
        duration.notna()
        & result.eq("UNKNOWN_PERIOD")
    ] = "NON_STANDARD_PERIOD"

    return result


# ============================================================
# 10. FINANCIAL DATAFRAME STANDARDIZATION
# ============================================================

def process_financial_statement(
    source_path,
    source_df
):

    document_type, statement_type, source_year = (
        classify_source_path(source_path)
    )

    if document_type is None:

        raise ValueError(
            f"Document type not identified: {source_path}"
        )

    if statement_type is None:

        raise ValueError(
            f"Statement type not identified: {source_path}"
        )

    column_lookup = {
        str(column).strip().upper(): column
        for column in source_df.columns
    }

    missing_columns = (
        REQUIRED_COLUMNS
        - set(column_lookup)
    )

    if missing_columns:

        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    selected_columns = sorted(
        (
            REQUIRED_COLUMNS
            | OPTIONAL_COLUMNS
        )
        & set(column_lookup)
    )

    original_columns = [
        column_lookup[column]
        for column in selected_columns
    ]

    df = source_df[
        original_columns
    ].copy()

    df.columns = selected_columns

    original_rows = len(df)

    df["DOCUMENT_TYPE"] = document_type

    df["STATEMENT_TYPE"] = statement_type

    df["SOURCE_YEAR"] = source_year

    df["CNPJ_NORMALIZED"] = (
        df["CNPJ_CIA"]
        .map(normalize_cnpj)
        .astype("string")
    )

    df["CVM_CODE"] = pd.to_numeric(
        df["CD_CVM"],
        errors="coerce"
    ).astype("Int64")

    df["COMPANY_NAME"] = (
        df["DENOM_CIA"]
        .astype("string")
        .str.strip()
    )

    df["REFERENCE_DATE"] = pd.to_datetime(
        df["DT_REFER"],
        errors="coerce"
    )

    df["PERIOD_END"] = pd.to_datetime(
        df["DT_FIM_EXERC"],
        errors="coerce"
    )

    if "DT_INI_EXERC" in df.columns:

        df["PERIOD_START"] = pd.to_datetime(
            df["DT_INI_EXERC"],
            errors="coerce"
        )

    else:

        df["PERIOD_START"] = pd.NaT

    df["REPORT_VERSION"] = pd.to_numeric(
        df["VERSAO"],
        errors="coerce"
    ).astype("Int64")

    df["ACCOUNT_CODE"] = (
        df["CD_CONTA"]
        .map(normalize_account)
        .astype("string")
    )

    df["ACCOUNT_DESCRIPTION"] = (
        df["DS_CONTA"]
        .astype("string")
        .str.strip()
    )

    df["ACCOUNT_LEVEL"] = (
        df["ACCOUNT_CODE"]
        .str.count(r"\.")
        .add(1)
        .astype("Int64")
    )

    df["EXERCISE_ORDER"] = (
        df["ORDEM_EXERC"]
        .map(normalize_text)
    )

    df["IS_CURRENT_EXERCISE"] = (
        df["EXERCISE_ORDER"]
        .isin([
            "ULTIMO",
            "ULTIMO EXERCICIO"
        ])
    )

    df["IS_COMPARATIVE_EXERCISE"] = (
        df["EXERCISE_ORDER"]
        .isin([
            "PENULTIMO",
            "PENULTIMO EXERCICIO"
        ])
    )

    df["CURRENCY"] = (
        df["MOEDA"]
        .map(normalize_text)
    )

    df["MONETARY_SCALE"] = (
        df["ESCALA_MOEDA"]
        .map(normalize_text)
    )

    df["SCALE_MULTIPLIER"] = (
        df["MONETARY_SCALE"]
        .map(MONETARY_SCALE)
    )

    df["REPORTED_VALUE"] = pd.to_numeric(
        df["VL_CONTA"],
        errors="coerce"
    )

    df["IS_BRL"] = df["CURRENCY"].isin([
        "REAL",
        "REAIS",
        "BRL",
        "R$"
    ])

    df["VALUE_BRL"] = (
        df["REPORTED_VALUE"]
        * df["SCALE_MULTIPLIER"]
    ).where(
        df["IS_BRL"]
    )

    df["PERIOD_TYPE"] = (
        classify_reporting_period(
            statement_type,
            df["PERIOD_START"],
            df["PERIOD_END"]
        )
    )

    df["PUBLICATION_DATE"] = pd.NaT

    df["PUBLICATION_STATUS"] = (
        "PENDING_VERIFICATION"
    )

    df["COLLECTION_TIMESTAMP"] = (
        COLLECTION_TIMESTAMP
    )

    df["IS_VALID_ACCOUNTING_RECORD"] = (

        df["CNPJ_NORMALIZED"].notna()

        & df["CVM_CODE"].notna()

        & df["REFERENCE_DATE"].notna()

        & df["PERIOD_END"].notna()

        & df["ACCOUNT_CODE"].notna()

        & df["REPORT_VERSION"].notna()

        & df["VALUE_BRL"].notna()

        & np.isfinite(df["VALUE_BRL"])

        & (
            df["IS_CURRENT_EXERCISE"]
            | df["IS_COMPARATIVE_EXERCISE"]
        )

        & (
            df["PERIOD_START"].isna()
            | (
                df["PERIOD_START"]
                <= df["PERIOD_END"]
            )
        )
    )

    quality_record = {

        "DOCUMENT_TYPE": document_type,

        "STATEMENT_TYPE": statement_type,

        "SOURCE_YEAR": source_year,

        "SOURCE_ROWS": original_rows,

        "VALID_ROWS": int(
            df["IS_VALID_ACCOUNTING_RECORD"].sum()
        ),

        "INVALID_ROWS": int(
            (~df["IS_VALID_ACCOUNTING_RECORD"]).sum()
        ),

        "MISSING_CNPJ": int(
            df["CNPJ_NORMALIZED"].isna().sum()
        ),

        "MISSING_ACCOUNT_CODE": int(
            df["ACCOUNT_CODE"].isna().sum()
        ),

        "MISSING_VALUE": int(
            df["REPORTED_VALUE"].isna().sum()
        ),

        "UNKNOWN_MONETARY_SCALE": int(
            df["SCALE_MULTIPLIER"].isna().sum()
        ),

        "NON_BRL_ROWS": int(
            (~df["IS_BRL"]).sum()
        ),

        "CURRENT_EXERCISE_ROWS": int(
            df["IS_CURRENT_EXERCISE"].sum()
        ),

        "COMPARATIVE_ROWS": int(
            df["IS_COMPARATIVE_EXERCISE"].sum()
        ),

        "UNKNOWN_PERIOD_ROWS": int(
            df["PERIOD_TYPE"]
            .eq("UNKNOWN_PERIOD")
            .sum()
        ),

        "DISTINCT_COMPANIES": int(
            df["CNPJ_NORMALIZED"].nunique()
        )
    }

    financial_quality_records.append(
        quality_record
    )

    output_columns = [

        "CNPJ_NORMALIZED",
        "CVM_CODE",
        "COMPANY_NAME",
        "DOCUMENT_TYPE",
        "STATEMENT_TYPE",
        "SOURCE_YEAR",
        "REFERENCE_DATE",
        "PERIOD_START",
        "PERIOD_END",
        "PERIOD_TYPE",
        "REPORT_VERSION",
        "EXERCISE_ORDER",
        "IS_CURRENT_EXERCISE",
        "IS_COMPARATIVE_EXERCISE",
        "ACCOUNT_CODE",
        "ACCOUNT_DESCRIPTION",
        "ACCOUNT_LEVEL",
        "CURRENCY",
        "MONETARY_SCALE",
        "SCALE_MULTIPLIER",
        "REPORTED_VALUE",
        "VALUE_BRL",
        "PUBLICATION_DATE",
        "PUBLICATION_STATUS",
        "COLLECTION_TIMESTAMP",
        "IS_VALID_ACCOUNTING_RECORD"
    ]

    return df[output_columns].copy()


# ============================================================
# 11. PROCESS ALL FINANCIAL STATEMENTS
# ============================================================

print("\n" + "=" * 90)
print("FINANCIAL STATEMENTS STANDARDIZATION")
print("=" * 90)

for source_path, source_df in financial_source_frames:

    try:

        processed_df = process_financial_statement(
            source_path,
            source_df
        )

        processed_financial_frames.append(
            processed_df
        )

        print(
            f"[OK] {source_path} | "
            f"{len(processed_df):,} records"
        )

    except Exception as error:

        financial_processing_errors.append({

            "SOURCE_PATH": str(source_path),

            "ERROR_TYPE": type(error).__name__,

            "ERROR": str(error)
        })

        print(
            f"[ERROR] {source_path}: {error}"
        )

df_financial_processing_errors = pd.DataFrame(
    financial_processing_errors,
    columns=[
        "SOURCE_PATH",
        "ERROR_TYPE",
        "ERROR"
    ]
)

df_financial_quality = pd.DataFrame(
    financial_quality_records
)

if not processed_financial_frames:

    raise RuntimeError(
        "No financial statements were successfully processed."
    )

df_financial_standardized = pd.concat(
    processed_financial_frames,
    ignore_index=True
)

processed_financial_frames.clear()

print(
    f"\nStandardized financial dataset: "
    f"{df_financial_standardized.shape}"
)


# ============================================================
# 12. FINANCIAL DATA QUALITY GATE
# ============================================================

print("\n" + "=" * 90)
print("FINANCIAL DATA QUALITY GATE")
print("=" * 90)

df_financial_valid = (
    df_financial_standardized.loc[
        df_financial_standardized[
            "IS_VALID_ACCOUNTING_RECORD"
        ]
    ].copy()
)

df_financial_rejected = (
    df_financial_standardized.loc[
        ~df_financial_standardized[
            "IS_VALID_ACCOUNTING_RECORD"
        ]
    ].copy()
)

print(
    f"Valid records   : "
    f"{len(df_financial_valid):,}"
)

print(
    f"Rejected records: "
    f"{len(df_financial_rejected):,}"
)

print(
    df_financial_quality.to_string(
        index=False
    )
)

if df_financial_valid.empty:

    raise RuntimeError(
        "No valid accounting records remain."
    )


# ============================================================
# 13. CURRENT AND COMPARATIVE EXERCISES
# ============================================================

print("\n" + "=" * 90)
print("CURRENT AND COMPARATIVE EXERCISES")
print("=" * 90)

df_financial_current = (
    df_financial_valid.loc[
        df_financial_valid[
            "IS_CURRENT_EXERCISE"
        ]
    ].copy()
)

df_financial_comparative = (
    df_financial_valid.loc[
        df_financial_valid[
            "IS_COMPARATIVE_EXERCISE"
        ]
    ].copy()
)

print(
    f"Current exercise records    : "
    f"{len(df_financial_current):,}"
)

print(
    f"Comparative exercise records : "
    f"{len(df_financial_comparative):,}"
)


# ============================================================
# 14. REPORTING VERSION ANALYSIS
# ============================================================

print("\n" + "=" * 90)
print("REPORTING VERSION ANALYSIS")
print("=" * 90)

filing_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "DOCUMENT_TYPE",

    "REFERENCE_DATE"
]

df_financial_versions = (

    df_financial_current

    .groupby(
        filing_keys,
        dropna=False
    )

    .agg(

        VERSION_COUNT=(
            "REPORT_VERSION",
            "nunique"
        ),

        FIRST_VERSION=(
            "REPORT_VERSION",
            "min"
        ),

        LATEST_VERSION=(
            "REPORT_VERSION",
            "max"
        )
    )

    .reset_index()
)

df_financial_versions[
    "HAS_MULTIPLE_VERSIONS"
] = (

    df_financial_versions[
        "VERSION_COUNT"
    ] > 1
)

latest_version = (

    df_financial_current

    .groupby(
        filing_keys,
        dropna=False
    )["REPORT_VERSION"]

    .transform("max")
)

df_financial_latest = (

    df_financial_current.loc[

        df_financial_current[
            "REPORT_VERSION"
        ].eq(latest_version)

    ].copy()
)

df_financial_latest[
    "VERSION_SELECTION"
] = "LATEST_AVAILABLE_DESCRIPTIVE"

df_financial_latest[
    "POINT_IN_TIME_READY"
] = False

print(
    f"Reporting groups: "
    f"{len(df_financial_versions):,}"
)

print(
    f"Groups with multiple versions: "
    f"{df_financial_versions['HAS_MULTIPLE_VERSIONS'].sum():,}"
)

print(
    f"Latest-version records: "
    f"{len(df_financial_latest):,}"
)

print(
    "Historical reporting versions preserved."
)


# ============================================================
# 15. ACCOUNTING KEY VALIDATION
# ============================================================

print("\n" + "=" * 90)
print("ACCOUNTING KEY VALIDATION")
print("=" * 90)

accounting_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "DOCUMENT_TYPE",

    "STATEMENT_TYPE",

    "REFERENCE_DATE",

    "PERIOD_START",

    "PERIOD_END",

    "REPORT_VERSION",

    "ACCOUNT_CODE"
]

duplicate_mask = (
    df_financial_latest.duplicated(
        subset=accounting_keys,
        keep=False
    )
)

df_financial_duplicate_records = (
    df_financial_latest.loc[
        duplicate_mask
    ].copy()
)

df_financial_unique = (

    df_financial_latest.drop_duplicates(

        subset=accounting_keys + [
            "VALUE_BRL",
            "ACCOUNT_DESCRIPTION"
        ],

        keep="first"

    ).copy()
)

remaining_conflicts = (

    df_financial_unique.duplicated(

        subset=accounting_keys,

        keep=False
    )
)

df_financial_conflicts = (

    df_financial_unique.loc[
        remaining_conflicts
    ].copy()
)

df_financial_clean = (

    df_financial_unique.loc[
        ~remaining_conflicts
    ].copy()
)

print(
    f"Rows involved in duplicate keys: "
    f"{len(df_financial_duplicate_records):,}"
)

print(
    f"Identical duplicates removed: "
    f"{len(df_financial_latest) - len(df_financial_unique):,}"
)

print(
    f"Conflicting rows quarantined: "
    f"{len(df_financial_conflicts):,}"
)

print(
    f"Clean accounting records: "
    f"{len(df_financial_clean):,}"
)

if df_financial_clean.empty:

    raise RuntimeError(
        "No clean accounting records remain."
    )


# ============================================================
# 16. CORPORATE REGISTRY STANDARDIZATION
# ============================================================

print("\n" + "=" * 90)
print("CORPORATE REGISTRY CLASSIFICATION")
print("=" * 90)

registry_required = {

    "CNPJ_CIA",

    "CD_CVM",

    "DENOM_SOCIAL"
}

registry_missing = (
    registry_required
    - set(source_registry.columns)
)

if registry_missing:

    raise RuntimeError(
        f"Registry columns unavailable: "
        f"{sorted(registry_missing)}"
    )

registry_columns = [

    column

    for column in [

        "CNPJ_CIA",

        "CD_CVM",

        "DENOM_SOCIAL",

        "SETOR_ATIV",

        "SIT",

        "SIT_EMISSOR"
    ]

    if column in source_registry.columns
]

df_financial_company_master = (

    source_registry[
        registry_columns
    ].copy()
)

df_financial_company_master[
    "CNPJ_NORMALIZED"
] = (

    df_financial_company_master[
        "CNPJ_CIA"
    ].map(normalize_cnpj)

    .astype("string")
)

df_financial_company_master[
    "CVM_CODE"
] = pd.to_numeric(

    df_financial_company_master[
        "CD_CVM"
    ],

    errors="coerce"

).astype("Int64")

if "SETOR_ATIV" not in (
    df_financial_company_master.columns
):

    df_financial_company_master[
        "SETOR_ATIV"
    ] = pd.NA

df_financial_company_master[
    "CVM_SECTOR"
] = (

    df_financial_company_master[
        "SETOR_ATIV"
    ].map(normalize_text)
)

df_financial_company_master[
    "BUSINESS_CLASS"
] = "NON_FINANCIAL_PRELIMINARY"

financial_sector_pattern = (

    r"\bBANCO[S]?\b"

    r"|INSTITUICOES FINANCEIRAS"

    r"|INTERMEDIACAO FINANCEIRA"

    r"|SEGURADOR"

    r"|PREVIDENCIA"

    r"|ARRENDAMENTO MERCANTIL"

    r"|SERVICOS FINANCEIROS"

    r"|SOCIEDADE[S]? DE CREDITO"

    r"|SECURITIZ"

    r"|ADMINISTRACAO DE RECURSOS"
)

financial_sector_mask = (

    df_financial_company_master[
        "CVM_SECTOR"
    ]

    .str.contains(

        financial_sector_pattern,

        regex=True,

        na=False
    )
)

df_financial_company_master.loc[

    financial_sector_mask,

    "BUSINESS_CLASS"

] = "FINANCIAL_PRELIMINARY"

unknown_sector_mask = (

    df_financial_company_master[
        "CVM_SECTOR"
    ].eq("")
)

df_financial_company_master.loc[

    unknown_sector_mask,

    "BUSINESS_CLASS"

] = "UNCLASSIFIED"

df_financial_company_master = (

    df_financial_company_master.dropna(

        subset=[
            "CNPJ_NORMALIZED",
            "CVM_CODE"
        ]
    )

    .drop_duplicates()
)

registry_pair_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE"
]

registry_conflict_mask = (

    df_financial_company_master.duplicated(

        subset=registry_pair_keys,

        keep=False
    )
)

df_financial_registry_conflicts = (

    df_financial_company_master.loc[
        registry_conflict_mask
    ].copy()
)

df_financial_company_master = (

    df_financial_company_master.loc[
        ~registry_conflict_mask
    ].copy()
)

print(

    df_financial_company_master[
        "BUSINESS_CLASS"
    ]

    .value_counts(
        dropna=False
    )
)

print(
    "Business classification is preliminary."
)


# ============================================================
# 17. FINANCIAL STATEMENT ENTITY ENRICHMENT
# ============================================================

company_mapping_columns = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "CVM_SECTOR",

    "BUSINESS_CLASS"
]

df_financial_clean = (

    df_financial_clean.merge(

        df_financial_company_master[
            company_mapping_columns
        ],

        on=registry_pair_keys,

        how="left",

        validate="many_to_one"
    )
)

df_financial_clean[
    "BUSINESS_CLASS"
] = (

    df_financial_clean[
        "BUSINESS_CLASS"
    ].fillna("UNCLASSIFIED")
)

df_financial_clean[
    "CVM_SECTOR"
] = (

    df_financial_clean[
        "CVM_SECTOR"
    ].fillna("UNCLASSIFIED")
)

print(
    f"Financial records after registry enrichment: "
    f"{len(df_financial_clean):,}"
)


# ============================================================
# 18. FINANCIAL STATEMENT DATASETS
# ============================================================

print("\n" + "=" * 90)
print("FINANCIAL STATEMENT DATASETS")
print("=" * 90)

financial_statements = {}

for statement_code in STATEMENT_TYPES:

    statement_df = (

        df_financial_clean.loc[

            df_financial_clean[
                "STATEMENT_TYPE"
            ].eq(statement_code)

        ].copy()
    )

    financial_statements[
        statement_code
    ] = statement_df

    print(

        f"{statement_code:8s} | "

        f"{STATEMENT_TYPES[statement_code]:45s} | "

        f"{len(statement_df):,} records"
    )

df_balance_sheet_assets = (
    financial_statements["BPA"]
)

df_balance_sheet_liabilities = (
    financial_statements["BPP"]
)

df_income_statement = (
    financial_statements["DRE"]
)

df_cash_flow_indirect = (
    financial_statements["DFC_MI"]
)

df_cash_flow_direct = (
    financial_statements["DFC_MD"]
)


# ============================================================
# 19. REPORTING PERIOD INVENTORY
# ============================================================

print("\n" + "=" * 90)
print("REPORTING PERIOD INVENTORY")
print("=" * 90)

df_financial_period_summary = (

    df_financial_clean

    .groupby(

        [

            "DOCUMENT_TYPE",

            "STATEMENT_TYPE",

            "PERIOD_TYPE"
        ],

        dropna=False
    )

    .agg(

        RECORDS=(
            "ACCOUNT_CODE",
            "size"
        ),

        COMPANIES=(
            "CNPJ_NORMALIZED",
            "nunique"
        )
    )

    .reset_index()
)

print(
    df_financial_period_summary.to_string(
        index=False
    )
)


# ============================================================
# 20. STANDARD ACCOUNT DICTIONARY
# ============================================================

# Only standardized high-level CVM accounts.
#
# Account descriptions and applicability must be
# reviewed before financial KPI calculations.
#
# Financial institutions require a dedicated model.

ACCOUNT_DICTIONARY = {

    "BPA": {

        "1": "TOTAL_ASSETS",

        "1.01": "CURRENT_ASSETS",

        "1.01.01": "CASH_AND_CASH_EQUIVALENTS",

        "1.01.02": "CURRENT_FINANCIAL_INVESTMENTS",

        "1.01.03": "ACCOUNTS_RECEIVABLE",

        "1.01.04": "INVENTORIES",

        "1.02": "NON_CURRENT_ASSETS",

        "1.02.03": "PROPERTY_PLANT_EQUIPMENT",

        "1.02.04": "INTANGIBLE_ASSETS"
    },

    "BPP": {

        "2": "TOTAL_LIABILITIES_AND_EQUITY",

        "2.01": "CURRENT_LIABILITIES",

        "2.01.02": "SUPPLIERS",

        "2.01.04": "SHORT_TERM_BORROWINGS",

        "2.02": "NON_CURRENT_LIABILITIES",

        "2.02.01": "LONG_TERM_BORROWINGS",

        "2.03": "TOTAL_EQUITY"
    },

    "DRE": {

        "3.01": "NET_REVENUE_CANDIDATE",

        "3.02": "COST_OF_SALES_CANDIDATE",

        "3.03": "GROSS_PROFIT_CANDIDATE",

        "3.04": "OPERATING_EXPENSES_CANDIDATE",

        "3.05": "EBIT_CANDIDATE",

        "3.06": "FINANCIAL_RESULT_CANDIDATE",

        "3.07": "PROFIT_BEFORE_TAX_CANDIDATE",

        "3.08": "INCOME_TAX_CANDIDATE",

        "3.11": "NET_INCOME_CANDIDATE"
    },

    "DFC_MI": {

        "6.01": "OPERATING_CASH_FLOW",

        "6.02": "INVESTING_CASH_FLOW",

        "6.03": "FINANCING_CASH_FLOW",

        "6.04": "FX_EFFECT_ON_CASH",

        "6.05": "NET_CHANGE_IN_CASH",

        "6.05.01": "BEGINNING_CASH_BALANCE",

        "6.05.02": "ENDING_CASH_BALANCE"
    },

    "DFC_MD": {

        "6.01": "OPERATING_CASH_FLOW",

        "6.02": "INVESTING_CASH_FLOW",

        "6.03": "FINANCING_CASH_FLOW",

        "6.04": "FX_EFFECT_ON_CASH",

        "6.05": "NET_CHANGE_IN_CASH",

        "6.05.01": "BEGINNING_CASH_BALANCE",

        "6.05.02": "ENDING_CASH_BALANCE"
    }
}

account_dictionary_records = []

for statement_code, account_mapping in (
    ACCOUNT_DICTIONARY.items()
):

    for account_code, financial_metric in (
        account_mapping.items()
    ):

        account_dictionary_records.append({

            "STATEMENT_TYPE": statement_code,

            "ACCOUNT_CODE": account_code,

            "FINANCIAL_METRIC": financial_metric,

            "MAPPING_STATUS":
                "STANDARD_ACCOUNT_CANDIDATE"
        })

df_financial_account_dictionary = pd.DataFrame(
    account_dictionary_records
)


# ============================================================
# 21. CORE FINANCIAL ACCOUNT EXTRACTION
# ============================================================

print("\n" + "=" * 90)
print("CORE FINANCIAL ACCOUNT EXTRACTION")
print("=" * 90)

df_financial_core_accounts = (

    df_financial_clean.merge(

        df_financial_account_dictionary,

        on=[

            "STATEMENT_TYPE",

            "ACCOUNT_CODE"
        ],

        how="inner",

        validate="many_to_one"
    )
)

df_financial_core_accounts[
    "METRIC_VALIDATION_STATUS"
] = "PENDING_SEMANTIC_REVIEW"

df_financial_core_accounts.loc[

    df_financial_core_accounts[
        "BUSINESS_CLASS"
    ].eq("FINANCIAL_PRELIMINARY"),

    "METRIC_VALIDATION_STATUS"

] = "REQUIRES_FINANCIAL_SECTOR_MODEL"

print(
    f"Core financial account records: "
    f"{len(df_financial_core_accounts):,}"
)

print(
    f"Financial metric candidates: "
    f"{df_financial_core_accounts['FINANCIAL_METRIC'].nunique()}"
)


# ============================================================
# 22. ACCOUNT DESCRIPTION AUDIT
# ============================================================

df_financial_account_audit = (

    df_financial_core_accounts

    .groupby(

        [

            "STATEMENT_TYPE",

            "ACCOUNT_CODE",

            "FINANCIAL_METRIC",

            "ACCOUNT_DESCRIPTION",

            "BUSINESS_CLASS"
        ],

        dropna=False
    )

    .agg(

        RECORDS=(
            "VALUE_BRL",
            "size"
        ),

        COMPANIES=(
            "CNPJ_NORMALIZED",
            "nunique"
        )
    )

    .reset_index()

    .sort_values(

        [

            "STATEMENT_TYPE",

            "ACCOUNT_CODE",

            "RECORDS"
        ],

        ascending=[
            True,
            True,
            False
        ]
    )
)

print("\nAccount description audit prepared.")


# ============================================================
# 23. BALANCE SHEET IDENTITY VALIDATION
# ============================================================

print("\n" + "=" * 90)
print("BALANCE SHEET IDENTITY VALIDATION")
print("=" * 90)

balance_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "DOCUMENT_TYPE",

    "REFERENCE_DATE",

    "PERIOD_END",

    "REPORT_VERSION"
]

df_assets_total = (

    df_balance_sheet_assets.loc[

        df_balance_sheet_assets[
            "ACCOUNT_CODE"
        ].eq("1"),

        balance_keys + [
            "VALUE_BRL"
        ]
    ]

    .rename(

        columns={
            "VALUE_BRL": "TOTAL_ASSETS"
        }
    )
)

df_liabilities_total = (

    df_balance_sheet_liabilities.loc[

        df_balance_sheet_liabilities[
            "ACCOUNT_CODE"
        ].eq("2"),

        balance_keys + [
            "VALUE_BRL"
        ]
    ]

    .rename(

        columns={

            "VALUE_BRL":
                "TOTAL_LIABILITIES_AND_EQUITY"
        }
    )
)

df_assets_total = (

    df_assets_total.loc[

        ~df_assets_total.duplicated(

            subset=balance_keys,

            keep=False
        )
    ].copy()
)

df_liabilities_total = (

    df_liabilities_total.loc[

        ~df_liabilities_total.duplicated(

            subset=balance_keys,

            keep=False
        )
    ].copy()
)

df_balance_sheet_validation = (

    df_assets_total.merge(

        df_liabilities_total,

        on=balance_keys,

        how="outer",

        validate="one_to_one",

        indicator=True
    )
)

df_balance_sheet_validation[
    "ACCOUNTING_DIFFERENCE"
] = (

    df_balance_sheet_validation[
        "TOTAL_ASSETS"
    ]

    - df_balance_sheet_validation[
        "TOTAL_LIABILITIES_AND_EQUITY"
    ]
)

df_balance_sheet_validation[
    "ABSOLUTE_DIFFERENCE"
] = (

    df_balance_sheet_validation[
        "ACCOUNTING_DIFFERENCE"
    ].abs()
)

df_balance_sheet_validation[
    "RELATIVE_DIFFERENCE"
] = (

    df_balance_sheet_validation[
        "ABSOLUTE_DIFFERENCE"
    ]

    / df_balance_sheet_validation[
        "TOTAL_ASSETS"
    ].abs().replace(0, np.nan)
)

df_balance_sheet_validation[
    "ACCOUNTING_TOLERANCE"
] = np.maximum(

    ACCOUNTING_ABSOLUTE_TOLERANCE,

    df_balance_sheet_validation[
        "TOTAL_ASSETS"
    ].abs()

    * ACCOUNTING_RELATIVE_TOLERANCE
)

df_balance_sheet_validation[
    "VALIDATION_STATUS"
] = np.select(

    [

        df_balance_sheet_validation[
            "_merge"
        ].ne("both"),

        df_balance_sheet_validation[
            "ABSOLUTE_DIFFERENCE"
        ].eq(0),

        df_balance_sheet_validation[
            "ABSOLUTE_DIFFERENCE"
        ].le(

            df_balance_sheet_validation[
                "ACCOUNTING_TOLERANCE"
            ]
        )
    ],

    [

        "MISSING_COUNTERPART",

        "PASSED_EXACT",

        "PASSED_WITHIN_TOLERANCE"
    ],

    default="REVIEW_ACCOUNTING_DIFFERENCE"
)

df_balance_sheet_validation = (

    df_balance_sheet_validation.drop(
        columns="_merge"
    )
)

print(

    df_balance_sheet_validation[
        "VALIDATION_STATUS"
    ].value_counts(
        dropna=False
    )
)


# ============================================================
# 24. CASH FLOW IDENTITY VALIDATION
# ============================================================

print("\n" + "=" * 90)
print("CASH FLOW IDENTITY VALIDATION")
print("=" * 90)

cash_flow_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "DOCUMENT_TYPE",

    "STATEMENT_TYPE",

    "REFERENCE_DATE",

    "PERIOD_START",

    "PERIOD_END",

    "REPORT_VERSION"
]

cash_flow_required_accounts = [

    "6.01",

    "6.02",

    "6.03",

    "6.04",

    "6.05"
]

df_cash_flow_accounts = (

    df_financial_clean.loc[

        df_financial_clean[
            "STATEMENT_TYPE"
        ].isin(["DFC_MI", "DFC_MD"])

        & df_financial_clean[
            "ACCOUNT_CODE"
        ].isin(cash_flow_required_accounts)

        & df_financial_clean[
            "PERIOD_START"
        ].notna(),

        cash_flow_keys + [

            "ACCOUNT_CODE",

            "VALUE_BRL"
        ]
    ].copy()
)

if not df_cash_flow_accounts.empty:

    df_cash_flow_validation = (

        df_cash_flow_accounts.pivot(

            index=cash_flow_keys,

            columns="ACCOUNT_CODE",

            values="VALUE_BRL"
        )

        .reindex(
            columns=cash_flow_required_accounts
        )

        .reset_index()
    )

    df_cash_flow_validation.columns.name = None

    df_cash_flow_validation = (

        df_cash_flow_validation.rename(

            columns={

                "6.01": "OPERATING_CASH_FLOW",

                "6.02": "INVESTING_CASH_FLOW",

                "6.03": "FINANCING_CASH_FLOW",

                "6.04": "FX_EFFECT_ON_CASH",

                "6.05": "REPORTED_CHANGE_IN_CASH"
            }
        )
    )

    cash_components = [

        "OPERATING_CASH_FLOW",

        "INVESTING_CASH_FLOW",

        "FINANCING_CASH_FLOW",

        "FX_EFFECT_ON_CASH"
    ]

    df_cash_flow_validation[
        "CALCULATED_CHANGE_IN_CASH"
    ] = (

        df_cash_flow_validation[
            cash_components
        ]

        .sum(
            axis=1,
            min_count=4
        )
    )

    df_cash_flow_validation[
        "CASH_FLOW_DIFFERENCE"
    ] = (

        df_cash_flow_validation[
            "CALCULATED_CHANGE_IN_CASH"
        ]

        - df_cash_flow_validation[
            "REPORTED_CHANGE_IN_CASH"
        ]
    )

    df_cash_flow_validation[
        "CASH_FLOW_TOLERANCE"
    ] = np.maximum(

        ACCOUNTING_ABSOLUTE_TOLERANCE,

        df_cash_flow_validation[
            "REPORTED_CHANGE_IN_CASH"
        ].abs()

        * ACCOUNTING_RELATIVE_TOLERANCE
    )

    df_cash_flow_validation[
        "VALIDATION_STATUS"
    ] = np.select(

        [

            df_cash_flow_validation[
                "CASH_FLOW_DIFFERENCE"
            ].isna(),

            df_cash_flow_validation[
                "CASH_FLOW_DIFFERENCE"
            ].eq(0),

            df_cash_flow_validation[
                "CASH_FLOW_DIFFERENCE"
            ].abs().le(

                df_cash_flow_validation[
                    "CASH_FLOW_TOLERANCE"
                ]
            )
        ],

        [

            "MISSING_COMPONENTS",

            "PASSED_EXACT",

            "PASSED_WITHIN_TOLERANCE"
        ],

        default="REVIEW_CASH_FLOW_DIFFERENCE"
    )

else:

    df_cash_flow_validation = pd.DataFrame(

        columns=[

            "VALIDATION_STATUS",

            "CASH_FLOW_DIFFERENCE"
        ]
    )

print(

    df_cash_flow_validation[
        "VALIDATION_STATUS"
    ].value_counts(
        dropna=False
    )
)


# ============================================================
# 25. PRELIMINARY FINANCIAL METRIC PANEL
# ============================================================

print("\n" + "=" * 90)
print("PRELIMINARY FINANCIAL METRIC PANEL")
print("=" * 90)

# Preserve statement type and reporting period.
# DFP and ITR are never combined into a single
# accounting observation at this stage.

metric_panel_keys = [

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "DOCUMENT_TYPE",

    "STATEMENT_TYPE",

    "REFERENCE_DATE",

    "PERIOD_START",

    "PERIOD_END",

    "PERIOD_TYPE",

    "REPORT_VERSION",

    "BUSINESS_CLASS"
]

df_metric_panel_source = (

    df_financial_core_accounts[

        metric_panel_keys + [

            "FINANCIAL_METRIC",

            "VALUE_BRL"
        ]
    ].copy()
)

# Balance sheets do not have a period start.
# A temporary sentinel prevents their exclusion
# during pivot operations.

df_metric_panel_source[
    "PERIOD_START"
] = (

    df_metric_panel_source[
        "PERIOD_START"
    ].fillna(
        pd.Timestamp("1900-01-01")
    )
)

metric_duplicate_keys = (

    metric_panel_keys

    + ["FINANCIAL_METRIC"]
)

metric_conflict_mask = (

    df_metric_panel_source.duplicated(

        subset=metric_duplicate_keys,

        keep=False
    )
)

df_financial_metric_conflicts = (

    df_metric_panel_source.loc[
        metric_conflict_mask
    ].copy()
)

df_metric_panel_source = (

    df_metric_panel_source.loc[
        ~metric_conflict_mask
    ].copy()
)

if not df_metric_panel_source.empty:

    df_financial_metric_panel = (

        df_metric_panel_source.pivot(

            index=metric_panel_keys,

            columns="FINANCIAL_METRIC",

            values="VALUE_BRL"
        )

        .reset_index()
    )

    df_financial_metric_panel.columns.name = None

    df_financial_metric_panel[
        "PERIOD_START"
    ] = (

        df_financial_metric_panel[
            "PERIOD_START"
        ].replace(

            pd.Timestamp("1900-01-01"),

            pd.NaT
        )
    )

else:

    df_financial_metric_panel = pd.DataFrame(
        columns=metric_panel_keys
    )

df_financial_metric_panel[
    "PUBLICATION_DATE"
] = pd.NaT

df_financial_metric_panel[
    "METRIC_STATUS"
] = "PRELIMINARY"

df_financial_metric_panel[
    "ML_READY"
] = False

print(
    f"Financial metric panel: "
    f"{df_financial_metric_panel.shape}"
)


# ============================================================
# 26. FINANCIAL COMPANY COVERAGE
# ============================================================

df_financial_company_coverage = (

    df_financial_clean

    .groupby(

        [

            "CNPJ_NORMALIZED",

            "CVM_CODE",

            "COMPANY_NAME",

            "BUSINESS_CLASS"
        ],

        dropna=False
    )

    .agg(

        RECORDS=(
            "ACCOUNT_CODE",
            "size"
        ),

        STATEMENTS_AVAILABLE=(
            "STATEMENT_TYPE",
            "nunique"
        ),

        FIRST_REFERENCE_DATE=(
            "REFERENCE_DATE",
            "min"
        ),

        LAST_REFERENCE_DATE=(
            "REFERENCE_DATE",
            "max"
        ),

        REPORTING_DATES=(
            "REFERENCE_DATE",
            "nunique"
        )
    )

    .reset_index()
)

print("\n" + "=" * 90)
print("FINANCIAL COMPANY COVERAGE")
print("=" * 90)

print(

    df_financial_company_coverage

    .sort_values(
        "RECORDS",
        ascending=False
    )

    .head(20)

    .to_string(
        index=False
    )
)


# ============================================================
# 27. FINANCIAL METRIC COVERAGE
# ============================================================

df_financial_metric_coverage = (

    df_financial_core_accounts

    .groupby(

        [

            "STATEMENT_TYPE",

            "FINANCIAL_METRIC"
        ],

        dropna=False
    )

    .agg(

        OBSERVATIONS=(
            "VALUE_BRL",
            "size"
        ),

        COMPANIES=(
            "CNPJ_NORMALIZED",
            "nunique"
        )
    )

    .reset_index()

    .sort_values(

        "COMPANIES",

        ascending=False
    )
)

print("\nFinancial metric coverage prepared.")


# ============================================================
# 28. PROCESSING READINESS
# ============================================================

df_financial_readiness = pd.DataFrame([

    {

        "COMPONENT": "Financial statement standardization",

        "STATUS": "AVAILABLE",

        "DETAIL": "CVM consolidated financial statements"
    },

    {

        "COMPONENT": "Monetary scale normalization",

        "STATUS": "AVAILABLE",

        "DETAIL": "BRL conversion without FX imputation"
    },

    {

        "COMPONENT": "Reporting period classification",

        "STATUS": "AVAILABLE",

        "DETAIL": "Annual, quarterly and cumulative periods"
    },

    {

        "COMPONENT": "Latest reporting version",

        "STATUS": "DESCRIPTIVE_ONLY",

        "DETAIL": "Not point-in-time safe"
    },

    {

        "COMPONENT": "Accounting identities",

        "STATUS": "REVIEW_REQUIRED",

        "DETAIL": "Balance sheet and cash flow checks"
    },

    {

        "COMPONENT": "Financial metric mapping",

        "STATUS": "REVIEW_REQUIRED",

        "DETAIL": "Account descriptions and sector applicability"
    },

    {

        "COMPONENT": "Quarterly flow derivation",

        "STATUS": "PENDING",

        "DETAIL": "Comparable cumulative periods required"
    },

    {

        "COMPONENT": "Historical CVM coverage",

        "STATUS": "PILOT_ONLY",

        "DETAIL": "Expand annual extraction coverage"
    },

    {

        "COMPONENT": "Ticker-to-CVM mapping",

        "STATUS": "PENDING",

        "DETAIL": "Verified entity identifiers required"
    },

    {

        "COMPONENT": "Financial publication dates",

        "STATUS": "PENDING",

        "DETAIL": "Historical filing availability required"
    },

    {

        "COMPONENT": "Financial sector model",

        "STATUS": "PENDING",

        "DETAIL": "Dedicated banking and financial metrics"
    },

    {

        "COMPONENT": "Machine learning readiness",

        "STATUS": "NOT_READY",

        "DETAIL": "Point-in-time validation required"
    }
])

print("\n" + "=" * 90)
print("FINANCIAL PROCESSING READINESS")
print("=" * 90)

print(
    df_financial_readiness.to_string(
        index=False
    )
)


# ============================================================
# 29. PLOT CONFIGURATION
# ============================================================

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

generated_financial_plots = []

plt.rcParams.update({

    "figure.figsize": (13, 7),

    "figure.dpi": 110,

    "axes.titlesize": 15,

    "axes.labelsize": 11,

    "font.size": 10
})


def finalize_financial_plot(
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

    generated_financial_plots.append(
        filename
    )

    plt.show()

    plt.close(figure)


# ============================================================
# 30. PLOT 29 - FINANCIAL STATEMENT COVERAGE
# ============================================================

plot_data = (

    df_financial_clean

    .groupby(
        "STATEMENT_TYPE"
    )

    .size()

    .sort_values(
        ascending=False
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    plot_data.plot(

        kind="bar",

        ax=ax,

        color="#376996"
    )

    ax.set_title(
        "Financial Statement Data Coverage"
    )

    ax.set_xlabel(
        "Financial Statement"
    )

    ax.set_ylabel(
        "Accounting Records"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    finalize_financial_plot(

        fig,

        "29_financial_statement_coverage.png"
    )


# ============================================================
# 31. PLOT 30 - FINANCIAL DATA QUALITY
# ============================================================

if not df_financial_quality.empty:

    plot_data = (

        df_financial_quality

        .groupby(
            "STATEMENT_TYPE"
        )[

            [

                "VALID_ROWS",

                "INVALID_ROWS"
            ]
        ]

        .sum()
    )

    fig, ax = plt.subplots()

    plot_data.plot(

        kind="bar",

        stacked=True,

        ax=ax,

        color=[
            "#2A9D8F",
            "#E76F51"
        ]
    )

    ax.set_title(
        "Financial Data Quality by Statement"
    )

    ax.set_xlabel(
        "Financial Statement"
    )

    ax.set_ylabel(
        "Accounting Records"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.legend(
        ["Valid", "Rejected"]
    )

    finalize_financial_plot(

        fig,

        "30_financial_data_quality.png"
    )


# ============================================================
# 32. PLOT 31 - REPORTING PERIOD DISTRIBUTION
# ============================================================

plot_data = (

    df_financial_clean

    .groupby(
        "PERIOD_TYPE"
    )

    .size()

    .sort_values()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    plot_data.plot(

        kind="barh",

        ax=ax,

        color="#457B9D"
    )

    ax.set_title(
        "Financial Reporting Period Distribution"
    )

    ax.set_xlabel(
        "Accounting Records"
    )

    ax.set_ylabel(
        "Reporting Period"
    )

    finalize_financial_plot(

        fig,

        "31_reporting_period_distribution.png"
    )


# ============================================================
# 33. PLOT 32 - CORPORATE SECTOR CLASSIFICATION
# ============================================================

plot_data = (

    df_financial_company_coverage[

        [

            "CNPJ_NORMALIZED",

            "BUSINESS_CLASS"
        ]
    ]

    .drop_duplicates()

    ["BUSINESS_CLASS"]

    .value_counts()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    plot_data.plot(

        kind="barh",

        ax=ax,

        color="#6D597A"
    )

    ax.set_title(
        "Preliminary Corporate Business Classification"
    )

    ax.set_xlabel(
        "Companies"
    )

    ax.set_ylabel(
        "Business Classification"
    )

    finalize_financial_plot(

        fig,

        "32_corporate_sector_classification.png"
    )


# ============================================================
# 34. PLOT 33 - BALANCE SHEET VALIDATION
# ============================================================

plot_data = (

    df_balance_sheet_validation[
        "VALIDATION_STATUS"
    ]

    .value_counts()

    .sort_values()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    plot_data.plot(

        kind="barh",

        ax=ax,

        color="#2A9D8F"
    )

    ax.set_title(
        "Balance Sheet Accounting Identity Validation"
    )

    ax.set_xlabel(
        "Financial Statements"
    )

    ax.set_ylabel(
        "Validation Status"
    )

    finalize_financial_plot(

        fig,

        "33_balance_sheet_validation.png"
    )


# ============================================================
# 35. PLOT 34 - CASH FLOW VALIDATION
# ============================================================

plot_data = (

    df_cash_flow_validation[
        "VALIDATION_STATUS"
    ]

    .value_counts()

    .sort_values()
)

if not plot_data.empty:

    fig, ax = plt.subplots()

    plot_data.plot(

        kind="barh",

        ax=ax,

        color="#52796F"
    )

    ax.set_title(
        "Cash Flow Statement Reconciliation"
    )

    ax.set_xlabel(
        "Financial Statements"
    )

    ax.set_ylabel(
        "Validation Status"
    )

    finalize_financial_plot(

        fig,

        "34_cash_flow_validation.png"
    )


# ============================================================
# 36. PLOT 35 - FINANCIAL METRIC COVERAGE
# ============================================================

plot_data = (

    df_financial_metric_coverage

    .assign(

        METRIC_LABEL=lambda x:

            x["STATEMENT_TYPE"]

            + " | "

            + x["FINANCIAL_METRIC"]
    )

    .sort_values(

        "COMPANIES",

        ascending=False
    )

    .head(25)

    .sort_values(
        "COMPANIES"
    )
)

if not plot_data.empty:

    fig, ax = plt.subplots(
        figsize=(14, 11)
    )

    ax.barh(

        plot_data["METRIC_LABEL"],

        plot_data["COMPANIES"],

        color="#264653"
    )

    ax.set_title(
        "Core Financial Metric Coverage"
    )

    ax.set_xlabel(
        "Companies with Available Accounts"
    )

    ax.set_ylabel(
        "Financial Metric Candidate"
    )

    finalize_financial_plot(

        fig,

        "35_financial_metric_coverage.png"
    )


# ============================================================
# 37. PLOT 36 - PROCESSING READINESS
# ============================================================

readiness_scores = {

    "AVAILABLE": 3,

    "DESCRIPTIVE_ONLY": 2,

    "REVIEW_REQUIRED": 1,

    "PILOT_ONLY": 1,

    "PENDING": 0,

    "NOT_READY": 0
}

readiness_colors = {

    "AVAILABLE": "#2A9D8F",

    "DESCRIPTIVE_ONLY": "#457B9D",

    "REVIEW_REQUIRED": "#E9C46A",

    "PILOT_ONLY": "#F4A261",

    "PENDING": "#E76F51",

    "NOT_READY": "#B23A48"
}

plot_data = df_financial_readiness.copy()

plot_data["SCORE"] = (

    plot_data["STATUS"]
    .map(readiness_scores)
)

plot_data["COLOR"] = (

    plot_data["STATUS"]
    .map(readiness_colors)
)

fig, ax = plt.subplots(
    figsize=(14, 9)
)

positions = np.arange(
    len(plot_data)
)

ax.barh(

    positions,

    plot_data["SCORE"].replace(
        0,
        0.12
    ),

    color=plot_data["COLOR"]
)

ax.set_yticks(
    positions
)

ax.set_yticklabels(
    plot_data["COMPONENT"]
)

ax.set_xlim(
    0,
    4.1
)

ax.set_xticks(
    [0, 1, 2, 3]
)

ax.set_xticklabels(

    [

        "Pending",

        "Review",

        "Descriptive",

        "Available"
    ]
)

for position, row in enumerate(
    plot_data.itertuples()
):

    ax.text(

        max(row.SCORE, 0.12) + 0.08,

        position,

        row.STATUS,

        va="center",

        fontsize=9
    )

ax.invert_yaxis()

ax.set_title(
    "Financial Statements Processing Readiness"
)

finalize_financial_plot(

    fig,

    "36_financial_processing_readiness.png"
)


# ============================================================
# 38. TECHNICAL BACKLOG
# ============================================================

backlog_entries = [

    "SCRIPT 05: Expand CVM DFP and ITR historical coverage "
    "beyond the 2025 pilot.",

    "SCRIPT 05: Retrieve and verify original financial "
    "statement publication and filing dates.",

    "SCRIPT 05: Preserve original and restated reporting "
    "versions for point-in-time financial analysis.",

    "SCRIPT 05: Verify ticker, CNPJ and CVM code mapping "
    "before integrating market and financial data.",

    "SCRIPT 05: Audit financial account descriptions "
    "before approving KPI mappings.",

    "SCRIPT 05: Validate banking, insurance and financial "
    "institution-specific accounting structures.",

    "SCRIPT 05: Derive standalone quarterly flows only "
    "from compatible cumulative reporting periods.",

    "SCRIPT 05: Investigate balance sheet and cash flow "
    "reconciliation exceptions.",

    "SCRIPT 05: Review accounting reconciliation "
    "tolerances using source monetary precision.",

    "SCRIPT 05: Do not assume missing cash flow "
    "components are zero.",

    "SCRIPT 05: Prevent double counting of direct and "
    "indirect cash flow statements.",

    "SCRIPT 05: Review historical sector classifications "
    "and survivorship bias.",

    "SCRIPT 05: Keep financial metric candidates out "
    "of predictive models until semantic validation."
]

backlog_path = (

    CONFIG_DIR

    / "TECHNICAL_BACKLOG.txt"
)

if SAVE_OUTPUTS:

    existing_backlog = (

        backlog_path.read_text(
            encoding="utf-8-sig"
        )

        if backlog_path.exists()

        else ""
    )

    existing_entries = set(

        line.strip()

        for line in existing_backlog.splitlines()
    )

    new_entries = [

        entry

        for entry in backlog_entries

        if entry not in existing_entries
    ]

    if new_entries:

        with backlog_path.open(

            "a",

            encoding="utf-8"
        ) as backlog_file:

            backlog_file.write("\n")

            for entry in new_entries:

                backlog_file.write(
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
# 39. DIAGNOSTIC REPORT EXPORTS
# ============================================================

financial_reports = {

    "05_financial_source_inventory.csv":
        df_financial_source_inventory,

    "05_financial_data_quality.csv":
        df_financial_quality,

    "05_financial_processing_errors.csv":
        df_financial_processing_errors,

    "05_financial_period_summary.csv":
        df_financial_period_summary,

    "05_financial_reporting_versions.csv":
        df_financial_versions,

    "05_financial_account_dictionary.csv":
        df_financial_account_dictionary,

    "05_financial_account_audit.csv":
        df_financial_account_audit,

    "05_balance_sheet_validation.csv":
        df_balance_sheet_validation,

    "05_cash_flow_validation.csv":
        df_cash_flow_validation,

    "05_financial_company_coverage.csv":
        df_financial_company_coverage,

    "05_financial_metric_coverage.csv":
        df_financial_metric_coverage,

    "05_financial_processing_readiness.csv":
        df_financial_readiness
}

saved_financial_reports = []

if SAVE_OUTPUTS:

    for filename, report_df in (
        financial_reports.items()
    ):

        report_df.to_csv(

            REPORTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"
        )

        saved_financial_reports.append(
            filename
        )

        print(
            f"Report saved: {filename}"
        )


# ============================================================
# 40. FINAL EXECUTION STATUS
# ============================================================

execution_time = (

    time.perf_counter()

    - execution_start
)

balance_passed = int(

    df_balance_sheet_validation[
        "VALIDATION_STATUS"
    ].isin(

        [

            "PASSED_EXACT",

            "PASSED_WITHIN_TOLERANCE"
        ]

    ).sum()
)

cash_flow_passed = int(

    df_cash_flow_validation[
        "VALIDATION_STATUS"
    ].isin(

        [

            "PASSED_EXACT",

            "PASSED_WITHIN_TOLERANCE"
        ]

    ).sum()
)

source_record_count = int(

    df_financial_source_inventory[
        "ROWS"
    ].sum()
)

valid_record_percentage = (

    len(df_financial_valid)

    / len(df_financial_standardized)

    * 100
)

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - SCRIPT 05")
print("=" * 90)

print(
    f"Source datasets found       : "
    f"{len(financial_source_frames)}"
)

print(
    f"Source financial records    : "
    f"{source_record_count:,}"
)

print(
    f"Datasets processed          : "
    f"{len(df_financial_quality)}"
)

print(
    f"Dataset processing errors   : "
    f"{len(df_financial_processing_errors)}"
)

print(
    f"Standardized records        : "
    f"{len(df_financial_standardized):,}"
)

print(
    f"Valid accounting records    : "
    f"{len(df_financial_valid):,}"
)

print(
    f"Rejected accounting records : "
    f"{len(df_financial_rejected):,}"
)

print(
    f"Basic record validity       : "
    f"{valid_record_percentage:.2f}%"
)

print(
    f"Current exercise records    : "
    f"{len(df_financial_current):,}"
)

print(
    f"Comparative records         : "
    f"{len(df_financial_comparative):,}"
)

print(
    f"Latest-version records      : "
    f"{len(df_financial_latest):,}"
)

print(
    f"Clean accounting records    : "
    f"{len(df_financial_clean):,}"
)

print(
    f"Conflicting rows quarantined: "
    f"{len(df_financial_conflicts):,}"
)

print(
    f"Companies processed         : "
    f"{df_financial_clean['CNPJ_NORMALIZED'].nunique():,}"
)

print(
    f"Financial metric candidates : "
    f"{df_financial_core_accounts['FINANCIAL_METRIC'].nunique()}"
)

print(
    f"Core account records        : "
    f"{len(df_financial_core_accounts):,}"
)

print(
    f"Financial metric panel      : "
    f"{df_financial_metric_panel.shape}"
)

print(
    f"Balance sheet checks        : "
    f"{len(df_balance_sheet_validation):,}"
)

print(
    f"Balance sheet checks passed : "
    f"{balance_passed:,}"
)

print(
    f"Cash flow checks            : "
    f"{len(df_cash_flow_validation):,}"
)

print(
    f"Cash flow checks passed     : "
    f"{cash_flow_passed:,}"
)

print(
    f"Generated plots             : "
    f"{len(generated_financial_plots)}"
)

print(
    f"Reports saved               : "
    f"{len(saved_financial_reports)}"
)

print(
    f"Execution time              : "
    f"{execution_time:.2f} seconds"
)

print(
    f"Output files saved          : "
    f"{SAVE_OUTPUTS}"
)

print("Additional API requests     : NO")

print("Original source modified    : NO")

print("Raw historical files saved  : NO")

print("Point-in-time ready         : NO")

print("Machine learning ready      : NO")

print("=" * 90)

if len(df_financial_processing_errors) > 0:

    print(
        "STATUS: FINANCIAL PROCESSING PARTIALLY COMPLETED"
    )

else:

    print(
        "STATUS: FINANCIAL STANDARDIZATION COMPLETED"
    )

print(
    "ACCOUNTING AND METRIC VALIDATION: REVIEW REQUIRED"
)

print("=" * 90)