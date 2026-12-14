# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 13:41:26 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL

08D1 - VERSION 4.0
CVM / B3 SECURITY MASTER

Incremental security master reconciliation
FCA official security discovery
Complementary evidence consolidation
DFP / ITR share capital composition discovery
Treasury share reconciliation
Market capitalization governance

Validation mode:
    No dependency installation
    No environment modification
    No raw data storage
    No original source modification
    No automatic active mapping overwrite
"""

# =============================================================================
# 01. IMPORTS
# =============================================================================

import io
import re
import csv
import time
import zipfile
import unicodedata

from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

from IPython import get_ipython


# =============================================================================
# 02. CONFIGURATION
# =============================================================================

START_TIME_08D1 = time.perf_counter()

SAVE_OUTPUTS_08D1 = False

ENABLE_FCA_08D1 = True

ENABLE_CAPITAL_COMPOSITION_08D1 = True

PROJECT_ROOT_08D1 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_08D1 = (
    PROJECT_ROOT_08D1 / "OUTPUT" / "REPORTS"
)

PLOTS_DIR_08D1 = (
    PROJECT_ROOT_08D1 / "OUTPUT" / "PLOTS"
)

CVM_BASE_URL_08D1 = (
    "https://dados.cvm.gov.br/dados/CIA_ABERTA"
)

AS_OF_DATE_08D1 = pd.Timestamp(
    "2026-12-11"
)

FCA_YEARS_08D1 = [2025, 2026]

COMPOSITION_SOURCES_08D1 = [
    ("DFP", 2025),
    ("ITR", 2026)
]

MAX_ARCHIVE_BYTES_08D1 = (
    150 * 1024 * 1024
)

MAX_MEMBER_BYTES_08D1 = (
    100 * 1024 * 1024
)

MAX_PRICE_AGE_08D1 = 7

MAX_SHARE_AGE_08D1 = 120

DPI_08D1 = 300

COMPANY_KEYS_08D1 = [
    "CNPJ_NORMALIZED",
    "CVM_CODE"
]

ERRORS_V4_08D1 = []

SCHEMAS_V4_08D1 = []

SOURCE_ATTEMPTS_V4_08D1 = []

VALIDATIONS_V4_08D1 = []

PLOTS_V4_08D1 = []

REPORTS_V4_08D1 = []


# =============================================================================
# 03. GENERAL FUNCTIONS
# =============================================================================

def section_v4(title):

    print("\n" + "=" * 90)

    print(title)

    print("=" * 90)


def get_memory_v4(name, required=True):

    namespaces = [globals()]

    ip = get_ipython()

    if ip is not None:

        namespaces.append(ip.user_ns)

        if hasattr(ip, "user_global_ns"):

            namespaces.append(
                ip.user_global_ns
            )

    for namespace in namespaces:

        if name in namespace:

            value = namespace[name]

            if isinstance(
                value,
                pd.DataFrame
            ):

                return value.copy(deep=True)

            return value

    if required:

        raise NameError(
            f"Required memory source missing: {name}. "
            "Keep the Spyder kernel open."
        )

    return None


def normalize_text_v4(value):

    if value is None or pd.isna(value):

        return ""

    text = unicodedata.normalize(
        "NFKD",
        str(value)
    )

    text = "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )

    return text.strip().upper()


def normalize_column_v4(value):

    text = normalize_text_v4(value)

    text = text.replace("\ufeff", "")

    text = re.sub(
        r"[^A-Z0-9]+",
        "_",
        text
    )

    return text.strip("_")


def normalize_cnpj_v4(value):

    if value is None or pd.isna(value):

        return pd.NA

    text = str(value).strip()

    if text.endswith(".0"):

        text = text[:-2]

    digits = re.sub(
        r"\D",
        "",
        text
    )

    if len(digits) != 14:

        return pd.NA

    return digits


def normalize_code_v4(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    values = values.where(
        values.gt(0)
        & values.mod(1).eq(0)
    )

    return values.astype("Int64")


def normalize_id_v4(value):

    if value is None or pd.isna(value):

        return pd.NA

    text = str(value).strip()

    if text.endswith(".0"):

        text = text[:-2]

    return text if text else pd.NA


def normalize_ticker_v4(value):

    text = normalize_text_v4(value)

    text = re.sub(
        r"\.SA$",
        "",
        text
    )

    if not re.fullmatch(
        r"[A-Z0-9]{4}[0-9]{1,2}",
        text
    ):

        return pd.NA

    return text


def normalize_isin_v4(value):

    text = normalize_text_v4(value)

    if text in [
        "",
        "NONE",
        "NAN",
        "<NA>"
    ]:

        return pd.NA

    if not re.fullmatch(
        r"[A-Z]{2}[A-Z0-9]{9}[0-9]",
        text
    ):

        return pd.NA

    return text


def normalize_date_v4(series):

    return pd.to_datetime(
        series,
        errors="coerce",
        format="mixed"
    ).dt.normalize()


def parse_quantity_v4(series):

    text = series.astype(
        "string"
    ).str.strip()

    valid = text.str.fullmatch(
        r"\d+(?:[.,]0+)?",
        na=False
    )

    text = text.where(valid)

    text = text.str.replace(
        r"[.,]0+$",
        "",
        regex=True
    )

    values = pd.to_numeric(
        text,
        errors="coerce"
    )

    return values.where(
        values.ge(0)
    )


def ensure_columns_v4(dataframe, columns):

    dataframe = dataframe.copy()

    for column in columns:

        if column not in dataframe.columns:

            dataframe[column] = pd.NA

    return dataframe


def require_columns_v4(
    dataframe,
    columns,
    source
):

    missing = [
        column
        for column in columns
        if column not in dataframe.columns
    ]

    if missing:

        raise KeyError(
            f"{source}: missing columns {missing}"
        )


def resolve_column_v4(
    dataframe,
    candidates
):

    for candidate in candidates:

        if candidate in dataframe.columns:

            return candidate

    return None


def rename_alias_v4(
    dataframe,
    target,
    candidates
):

    if target in dataframe.columns:

        return dataframe

    source = resolve_column_v4(
        dataframe,
        candidates
    )

    if source is not None:

        dataframe = dataframe.rename(
            columns={
                source: target
            }
        )

    return dataframe


def register_error_v4(
    stage,
    source,
    error
):

    ERRORS_V4_08D1.append({

        "STAGE": stage,

        "SOURCE": source,

        "ERROR": str(error)
    })


def add_validation_v4(
    name,
    conditions
):

    conditions = pd.Series(
        conditions,
        dtype="boolean"
    ).fillna(False)

    tested = len(conditions)

    passed = int(
        conditions.sum()
    )

    failed = tested - passed

    VALIDATIONS_V4_08D1.append({

        "VALIDATION": name,

        "TESTED": tested,

        "PASSED": passed,

        "FAILED": failed,

        "STATUS": (

            "NOT_TESTED"

            if tested == 0

            else "PASSED"

            if failed == 0

            else "FAILED"
        )
    })


def save_report_v4(
    dataframe,
    filename
):

    if not SAVE_OUTPUTS_08D1:

        return

    REPORTS_DIR_08D1.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_csv(

        REPORTS_DIR_08D1 / filename,

        index=False,

        encoding="utf-8-sig"
    )

    REPORTS_V4_08D1.append(
        filename
    )


def finish_plot_v4(
    fig,
    number,
    filename
):

    fig.tight_layout()

    if SAVE_OUTPUTS_08D1:

        PLOTS_DIR_08D1.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(

            PLOTS_DIR_08D1
            / f"{number:03d}_{filename}.png",

            dpi=DPI_08D1,

            bbox_inches="tight"
        )

    PLOTS_V4_08D1.append(
        number
    )

    plt.show()

    plt.close(fig)


# =============================================================================
# 04. EXECUTION HEADER
# =============================================================================

section_v4(
    "SCRIPT 08D1 - SECURITY MASTER V4.0"
)

print(
    "Execution timestamp:",
    pd.Timestamp.now()
)

print(
    "Reference date:",
    AS_OF_DATE_08D1.date()
)

print(
    "Save outputs:",
    SAVE_OUTPUTS_08D1
)

print("V3 memory reuse: ENABLED")

print("FRE re-extraction: DISABLED")

print("Repeated B3 queries: DISABLED")

print("Official FCA discovery: ENABLED")

print("DFP / ITR composition discovery: ENABLED")

print("Raw data storage: DISABLED")


# =============================================================================
# 05. LOAD VALIDATED V3 MEMORY
# =============================================================================

section_v4(
    "V3 MEMORY SOURCE VALIDATION"
)

registry_original_v4 = get_memory_v4(
    "df_financial_company_master"
)

universe_original_v4 = get_memory_v4(
    "df_asset_universe"
)

market_original_v4 = get_memory_v4(
    "df_market_data"
)

v3_b3_raw = get_memory_v4(
    "df_08d1_b3_security_raw"
)

v3_share_panel = get_memory_v4(
    "df_08d1_share_panel"
)

v3_share_structure = get_memory_v4(
    "df_08d1_share_structure"
)

v3_free_float = get_memory_v4(
    "df_08d1_free_float"
)

v3_valid_documents = get_memory_v4(
    "df_08d1_valid_documents"
)

v3_pilot_mapping = get_memory_v4(
    "df_08d1_pilot_mapping"
)

v3_ticker_conflicts = get_memory_v4(
    "df_08d1_ticker_conflicts"
)

v3_latest_prices = get_memory_v4(
    "df_08d1_latest_prices"
)

financial_original_v4 = get_memory_v4(
    "df_08c_enriched",
    required=False
)

beta_original_v4 = get_memory_v4(
    "df_07_beta",
    required=False
)

require_columns_v4(

    registry_original_v4,

    [
        "CNPJ_NORMALIZED",
        "CVM_CODE",
        "DENOM_SOCIAL"
    ],

    "df_financial_company_master"
)

require_columns_v4(

    v3_b3_raw,

    [
        "TICKER_BASE",
        "CNPJ_NORMALIZED",
        "CVM_CODE",
        "ISIN",
        "MAPPING_SOURCE",
        "B3_CNPJ_DIRECT",
        "B3_DETAIL_CVM_CONFIRMED"
    ],

    "df_08d1_b3_security_raw"
)

print(
    "Original B3 evidence:",
    len(v3_b3_raw)
)

print(
    "Original ticker conflict records:",
    len(v3_ticker_conflicts)
)

print(
    "Preserved issuer capital:",
    len(v3_share_structure)
)

print(
    "Preserved free float:",
    len(v3_free_float)
)

print(
    "Preserved FRE documents:",
    len(v3_valid_documents)
)


# =============================================================================
# 06. REGISTRY IDENTITY MASTER
# =============================================================================

section_v4(
    "REGISTRY IDENTITY MASTER"
)

df_08d1_v4_registry = (
    registry_original_v4[
        [
            "CNPJ_NORMALIZED",
            "CVM_CODE",
            "DENOM_SOCIAL"
        ]
    ].copy()
)

df_08d1_v4_registry[
    "CNPJ_NORMALIZED"
] = df_08d1_v4_registry[
    "CNPJ_NORMALIZED"
].map(
    normalize_cnpj_v4
)

df_08d1_v4_registry[
    "CVM_CODE"
] = normalize_code_v4(
    df_08d1_v4_registry[
        "CVM_CODE"
    ]
)

df_08d1_v4_registry = (
    df_08d1_v4_registry
    .dropna(
        subset=COMPANY_KEYS_08D1
    )
    .drop_duplicates(
        subset=COMPANY_KEYS_08D1
    )
    .rename(
        columns={
            "DENOM_SOCIAL":
                "CVM_COMPANY_NAME"
        }
    )
)

# Exact CNPJ + CVM pair validation.
# Do not discard an otherwise valid pair merely
# because one identifier has historical alternatives.

df_08d1_v4_registry[
    "CNPJ_CODE_COUNT"
] = df_08d1_v4_registry.groupby(

    "CNPJ_NORMALIZED"

)["CVM_CODE"].transform(
    "nunique"
)

df_08d1_v4_registry[
    "CODE_CNPJ_COUNT"
] = df_08d1_v4_registry.groupby(

    "CVM_CODE"

)["CNPJ_NORMALIZED"].transform(
    "nunique"
)

df_08d1_v4_registry[
    "REGISTRY_PAIR_MATCH"
] = True

df_08d1_v4_registry[
    "REGISTRY_IDENTIFIER_REVIEW"
] = (

    df_08d1_v4_registry[
        "CNPJ_CODE_COUNT"
    ].gt(1)

    |

    df_08d1_v4_registry[
        "CODE_CNPJ_COUNT"
    ].gt(1)
)

df_08d1_v4_registry_review = (
    df_08d1_v4_registry.loc[

        df_08d1_v4_registry[
            "REGISTRY_IDENTIFIER_REVIEW"
        ]

    ].copy()
)

print(
    "Exact registry pairs:",
    len(df_08d1_v4_registry)
)

print(
    "Registry pairs requiring review:",
    len(df_08d1_v4_registry_review)
)


# =============================================================================
# 07. PILOT UNIVERSE
# =============================================================================

df_08d1_v4_pilot = (
    universe_original_v4.copy()
)

df_08d1_v4_pilot[
    "TICKER_BASE"
] = df_08d1_v4_pilot[
    "TICKER"
].map(
    normalize_ticker_v4
)

df_08d1_v4_pilot = (
    df_08d1_v4_pilot
    .dropna(
        subset=["TICKER_BASE"]
    )
    .drop_duplicates(
        subset=["TICKER_BASE"]
    )
)

pilot_tickers_v4 = set(
    df_08d1_v4_pilot[
        "TICKER_BASE"
    ]
)

print(
    "Pilot securities:",
    len(df_08d1_v4_pilot)
)


# =============================================================================
# 08. B3 COMPLEMENTARY EVIDENCE
# =============================================================================

section_v4(
    "B3 COMPLEMENTARY EVIDENCE RECOVERY"
)

EVIDENCE_COLUMNS_V4 = [

    "TICKER_BASE",

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "ISIN",

    "EVIDENCE_SOURCE",

    "EVIDENCE_URL",

    "EVIDENCE_REFERENCE_DATE",

    "EVIDENCE_PUBLICATION_DATE",

    "EVIDENCE_COLLECTION_DATE",

    "SOURCE_IDENTITY_CONFIRMED"
]

df_08d1_v4_b3_evidence = (
    v3_b3_raw.copy()
)

df_08d1_v4_b3_evidence[
    "ISIN"
] = df_08d1_v4_b3_evidence[
    "ISIN"
].map(
    normalize_isin_v4
)

df_08d1_v4_b3_evidence[
    "EVIDENCE_SOURCE"
] = "B3_COMPANY_DETAIL"

df_08d1_v4_b3_evidence[
    "EVIDENCE_URL"
] = df_08d1_v4_b3_evidence[
    "MAPPING_SOURCE"
]

df_08d1_v4_b3_evidence[
    "EVIDENCE_REFERENCE_DATE"
] = pd.NaT

df_08d1_v4_b3_evidence[
    "EVIDENCE_PUBLICATION_DATE"
] = pd.NaT

df_08d1_v4_b3_evidence[
    "EVIDENCE_COLLECTION_DATE"
] = pd.Timestamp.today().normalize()

df_08d1_v4_b3_evidence[
    "SOURCE_IDENTITY_CONFIRMED"
] = (

    df_08d1_v4_b3_evidence[
        "B3_CNPJ_DIRECT"
    ].eq(True)

    |

    df_08d1_v4_b3_evidence[
        "B3_DETAIL_CVM_CONFIRMED"
    ].eq(True)
)

df_08d1_v4_b3_evidence = (
    df_08d1_v4_b3_evidence[
        EVIDENCE_COLUMNS_V4
    ].copy()
)


# =============================================================================
# 09. SAFE OFFICIAL ARCHIVE EXTRACTION
# =============================================================================

session_v4 = requests.Session()

session_v4.headers.update({

    "User-Agent": (
        "FP&A Market Intelligence Research"
    ),

    "Accept": "*/*"
})


def download_archive_v4(url):

    buffer = io.BytesIO()

    try:

        with session_v4.get(

            url,

            stream=True,

            timeout=(10, 90)

        ) as response:

            SOURCE_ATTEMPTS_V4_08D1.append({

                "URL": url,

                "HTTP_STATUS":
                    response.status_code,

                "COLLECTION_TIMESTAMP":
                    pd.Timestamp.now()
            })

            response.raise_for_status()

            for chunk in response.iter_content(

                chunk_size=1024 * 1024
            ):

                if not chunk:

                    continue

                buffer.write(chunk)

                if buffer.tell() > (
                    MAX_ARCHIVE_BYTES_08D1
                ):

                    raise MemoryError(
                        "Archive exceeds memory limit"
                    )

        buffer.seek(0)

        return buffer

    except Exception:

        buffer.close()

        raise


def read_csv_v4(
    archive,
    member,
    source
):

    info = archive.getinfo(member)

    if info.file_size > (
        MAX_MEMBER_BYTES_08D1
    ):

        raise MemoryError(
            "CSV exceeds memory limit"
        )

    raw = archive.read(member)

    text = None

    selected_encoding = None

    for encoding in [

        "utf-8-sig",

        "cp1252",

        "latin1"
    ]:

        try:

            text = raw.decode(
                encoding,
                errors="strict"
            )

            selected_encoding = encoding

            break

        except UnicodeError:

            continue

    if text is None:

        raise UnicodeError(
            "Unable to decode CSV"
        )

    first_line = (
        text.splitlines()[0]
        if text.splitlines()
        else ""
    )

    try:

        delimiter = csv.Sniffer().sniff(

            first_line,

            delimiters=";,|\t"

        ).delimiter

    except csv.Error:

        delimiter = ";"

    dataframe = pd.read_csv(

        io.StringIO(text),

        sep=delimiter,

        dtype=str,

        low_memory=False,

        on_bad_lines="error"
    )

    dataframe.columns = [

        normalize_column_v4(column)

        for column in dataframe.columns
    ]

    if dataframe.columns.duplicated().any():

        raise ValueError(
            "Duplicate normalized columns"
        )

    SCHEMAS_V4_08D1.append({

        "SOURCE": source,

        "MEMBER": member,

        "ENCODING": selected_encoding,

        "DELIMITER": delimiter,

        "ROWS": len(dataframe),

        "COLUMNS": " | ".join(
            dataframe.columns
        )
    })

    print(

        Path(member).name,

        dataframe.shape,

        selected_encoding,

        repr(delimiter)
    )

    return dataframe


# =============================================================================
# 10. FCA SCHEMA NORMALIZATION
# =============================================================================

def normalize_fca_keys_v4(dataframe):

    aliases = {

        "CNPJ_NORMALIZED": [

            "CNPJ_CIA",

            "CNPJ_COMPANHIA",

            "CNPJ"
        ],

        "CVM_CODE": [

            "CD_CVM",

            "CODIGO_CVM",

            "COD_CVM"
        ],

        "REFERENCE_DATE": [

            "DT_REFER",

            "DATA_REFERENCIA"
        ],

        "REPORT_VERSION": [

            "VERSAO",

            "VERSAO_DOCUMENTO"
        ],

        "DOCUMENT_ID": [

            "ID_DOC",

            "ID_DOCUMENTO"
        ],

        "RECEIPT_DATE": [

            "DT_RECEB",

            "DATA_RECEBIMENTO"
        ],

        "DOCUMENT_LINK": [

            "LINK_DOC",

            "LINK_DOCUMENTO"
        ],

        "TICKER_REPORTED": [

            "CODIGO_NEGOCIACAO",

            "COD_NEGOCIACAO",

            "CODIGO_DE_NEGOCIACAO",

            "CODIGO_NEGOCIACAO_VALOR_MOBILIARIO",

            "CODIGO_VALOR_MOBILIARIO",

            "TICKER"
        ],

        "ISIN": [

            "CODIGO_ISIN",

            "COD_ISIN",

            "ISIN"
        ],

        "MARKET_REPORTED": [

            "MERCADO",

            "TIPO_MERCADO",

            "MERCADO_NEGOCIACAO"
        ],

        "MARKET_ADMINISTRATOR": [

            "ADMINISTRADORA",

            "ENTIDADE_ADMINISTRADORA",

            "ADMINISTRADORA_MERCADO"
        ],

        "SECURITY_TYPE_REPORTED": [

            "VALOR_MOBILIARIO",

            "TIPO_VALOR_MOBILIARIO",

            "ESPECIE_VALOR_MOBILIARIO"
        ],

        "LISTING_START_DATE": [

            "DATA_INICIO_LISTAGEM",

            "DATA_INICIO_NEGOCIACAO"
        ],

        "LISTING_END_DATE": [

            "DATA_FIM_LISTAGEM",

            "DATA_FIM_NEGOCIACAO"
        ]
    }

    result = dataframe.copy()

    for target, candidates in aliases.items():

        result = rename_alias_v4(

            result,

            target,

            candidates
        )

    result = ensure_columns_v4(

        result,

        list(aliases)
    )

    result[
        "CNPJ_NORMALIZED"
    ] = result[
        "CNPJ_NORMALIZED"
    ].map(
        normalize_cnpj_v4
    )

    result[
        "CVM_CODE"
    ] = normalize_code_v4(
        result["CVM_CODE"]
    )

    result[
        "REPORT_VERSION"
    ] = normalize_code_v4(
        result["REPORT_VERSION"]
    )

    result[
        "DOCUMENT_ID"
    ] = result[
        "DOCUMENT_ID"
    ].map(
        normalize_id_v4
    )

    for column in [

        "REFERENCE_DATE",

        "RECEIPT_DATE",

        "LISTING_START_DATE",

        "LISTING_END_DATE"
    ]:

        result[column] = normalize_date_v4(
            result[column]
        )

    return result


# =============================================================================
# 11. FCA OFFICIAL SECURITY DISCOVERY
# =============================================================================

section_v4(
    "CVM FCA OFFICIAL SECURITY DISCOVERY"
)

fca_header_frames_v4 = []

fca_security_frames_v4 = []

fca_archives_loaded_v4 = 0

fca_members_inventory_v4 = []

if ENABLE_FCA_08D1:

    for year in FCA_YEARS_08D1:

        url = (

            CVM_BASE_URL_08D1

            + "/DOC/FCA/DADOS/"

            + f"fca_cia_aberta_{year}.zip"
        )

        try:

            buffer = download_archive_v4(
                url
            )

            with buffer:

                with zipfile.ZipFile(
                    buffer
                ) as archive:

                    fca_archives_loaded_v4 += 1

                    for member in archive.namelist():

                        name = Path(
                            member
                        ).name.lower()

                        if not name.endswith(
                            ".csv"
                        ):

                            continue

                        fca_members_inventory_v4.append({

                            "YEAR": year,

                            "MEMBER": member,

                            "SOURCE_URL": url
                        })

                        is_header = (

                            name

                            ==

                            f"fca_cia_aberta_{year}.csv"
                        )

                        is_security_candidate = (

                            "valor_mobiliario" in name

                            or

                            "negociacao" in name

                            or

                            "listagem" in name
                        )

                        if not (

                            is_header

                            or

                            is_security_candidate
                        ):

                            continue

                        try:

                            dataframe = read_csv_v4(

                                archive,

                                member,

                                "CVM_FCA"
                            )

                            dataframe = (
                                normalize_fca_keys_v4(
                                    dataframe
                                )
                            )

                            dataframe[
                                "SOURCE_YEAR"
                            ] = year

                            dataframe[
                                "SOURCE_MEMBER"
                            ] = member

                            dataframe[
                                "SOURCE_URL"
                            ] = url

                            if is_header:

                                fca_header_frames_v4.append(
                                    dataframe
                                )

                            else:

                                fca_security_frames_v4.append(
                                    dataframe
                                )

                        except Exception as error:

                            register_error_v4(

                                "FCA_MEMBER",

                                member,

                                error
                            )

        except Exception as error:

            register_error_v4(

                "FCA_ARCHIVE",

                url,

                error
            )

FCA_DOCUMENT_KEYS_V4 = [

    "CNPJ_NORMALIZED",

    "REFERENCE_DATE",

    "REPORT_VERSION",

    "DOCUMENT_ID"
]

FCA_HEADER_COLUMNS_V4 = (

    FCA_DOCUMENT_KEYS_V4

    + [

        "CVM_CODE",

        "RECEIPT_DATE",

        "DOCUMENT_LINK"
    ]
)

if fca_header_frames_v4:

    df_08d1_v4_fca_headers = pd.concat(

        fca_header_frames_v4,

        ignore_index=True
    )

else:

    df_08d1_v4_fca_headers = pd.DataFrame(

        columns=FCA_HEADER_COLUMNS_V4
    )

df_08d1_v4_fca_headers = (
    ensure_columns_v4(

        df_08d1_v4_fca_headers,

        FCA_HEADER_COLUMNS_V4
    )
)

fca_headers_valid_v4 = (
    df_08d1_v4_fca_headers.loc[

        df_08d1_v4_fca_headers[
            "REFERENCE_DATE"
        ].le(
            AS_OF_DATE_08D1
        )

        &

        df_08d1_v4_fca_headers[
            "RECEIPT_DATE"
        ].le(
            AS_OF_DATE_08D1
        )

    ].dropna(

        subset=FCA_DOCUMENT_KEYS_V4

        + ["CVM_CODE"]

    ).copy()
)

fca_headers_valid_v4 = (
    fca_headers_valid_v4[
        FCA_HEADER_COLUMNS_V4
    ].drop_duplicates()
)

fca_header_conflict_v4 = (
    fca_headers_valid_v4.duplicated(

        subset=FCA_DOCUMENT_KEYS_V4,

        keep=False
    )
)

df_08d1_v4_fca_header_conflicts = (
    fca_headers_valid_v4.loc[
        fca_header_conflict_v4
    ].copy()
)

df_08d1_v4_fca_headers_valid = (
    fca_headers_valid_v4.loc[
        ~fca_header_conflict_v4
    ].copy()
)

df_08d1_v4_fca_members = pd.DataFrame(
    fca_members_inventory_v4
)

print(
    "FCA archives loaded:",
    fca_archives_loaded_v4
)

print(
    "FCA headers extracted:",
    len(df_08d1_v4_fca_headers)
)

print(
    "Valid FCA headers:",
    len(df_08d1_v4_fca_headers_valid)
)


# =============================================================================
# 12. FCA DOCUMENT-LEVEL SECURITY RECONCILIATION
# =============================================================================

section_v4(
    "FCA DOCUMENT-LEVEL SECURITY RECONCILIATION"
)

FCA_SECURITY_COLUMNS_V4 = (

    FCA_DOCUMENT_KEYS_V4

    + [

        "CVM_CODE",

        "RECEIPT_DATE",

        "DOCUMENT_LINK",

        "TICKER_REPORTED",

        "ISIN",

        "MARKET_REPORTED",

        "MARKET_ADMINISTRATOR",

        "SECURITY_TYPE_REPORTED",

        "LISTING_START_DATE",

        "LISTING_END_DATE",

        "SOURCE_URL",

        "SOURCE_MEMBER"
    ]
)

if fca_security_frames_v4:

    df_08d1_v4_fca_security_raw = pd.concat(

        fca_security_frames_v4,

        ignore_index=True
    )

else:

    df_08d1_v4_fca_security_raw = pd.DataFrame(

        columns=FCA_SECURITY_COLUMNS_V4
    )

df_08d1_v4_fca_security_raw = (
    ensure_columns_v4(

        df_08d1_v4_fca_security_raw,

        FCA_SECURITY_COLUMNS_V4
    )
)

fca_security_v4 = (
    df_08d1_v4_fca_security_raw.copy()
)

fca_security_v4 = (
    fca_security_v4.rename(

        columns={

            "CVM_CODE":
                "CHILD_CVM_CODE",

            "RECEIPT_DATE":
                "CHILD_RECEIPT_DATE",

            "DOCUMENT_LINK":
                "CHILD_DOCUMENT_LINK"
        }
    )
)

fca_security_v4 = (
    fca_security_v4.merge(

        df_08d1_v4_fca_headers_valid,

        on=FCA_DOCUMENT_KEYS_V4,

        how="left",

        validate="many_to_one"
    )
)

fca_security_v4[
    "TICKER_BASE"
] = fca_security_v4[
    "TICKER_REPORTED"
].map(
    normalize_ticker_v4
)

fca_security_v4[
    "ISIN"
] = fca_security_v4[
    "ISIN"
].map(
    normalize_isin_v4
)

fca_security_v4[
    "MARKET_TEXT"
] = (

    fca_security_v4[
        "MARKET_REPORTED"
    ].map(normalize_text_v4)

    + " "

    + fca_security_v4[
        "MARKET_ADMINISTRATOR"
    ].map(normalize_text_v4)
)

fca_security_v4[
    "SECURITY_TEXT"
] = fca_security_v4[
    "SECURITY_TYPE_REPORTED"
].map(
    normalize_text_v4
)

fca_security_v4[
    "DOMESTIC_MARKET_EVIDENCE"
] = fca_security_v4[
    "MARKET_TEXT"
].str.contains(

    r"\bB3\b|BM.?FBOVESPA|BOVESPA",

    regex=True,

    na=False
)

fca_security_v4[
    "EQUITY_SECURITY_EVIDENCE"
] = fca_security_v4[
    "SECURITY_TEXT"
].str.contains(

    r"ACAO|ACOES",

    regex=True,

    na=False
)

fca_security_v4[
    "DOCUMENT_MATCH"
] = (

    fca_security_v4[
        "CVM_CODE"
    ].notna()

    &

    fca_security_v4[
        "RECEIPT_DATE"
    ].notna()
)

fca_security_v4[
    "CHILD_CODE_CONSISTENT"
] = (

    fca_security_v4[
        "CHILD_CVM_CODE"
    ].isna()

    |

    fca_security_v4[
        "CHILD_CVM_CODE"
    ].eq(

        fca_security_v4[
            "CVM_CODE"
        ]
    ).fillna(False)
)

fca_security_v4[
    "LISTING_DATE_ELIGIBLE"
] = (

    (

        fca_security_v4[
            "LISTING_START_DATE"
        ].isna()

        |

        fca_security_v4[
            "LISTING_START_DATE"
        ].le(
            AS_OF_DATE_08D1
        )
    )

    &

    (

        fca_security_v4[
            "LISTING_END_DATE"
        ].isna()

        |

        fca_security_v4[
            "LISTING_END_DATE"
        ].gt(
            AS_OF_DATE_08D1
        )
    )
)

# Select latest valid issuer document before
# extracting security identities.

latest_fca_headers_v4 = (
    df_08d1_v4_fca_headers_valid.copy()
)

for column in [

    "REFERENCE_DATE",

    "REPORT_VERSION",

    "RECEIPT_DATE"
]:

    latest_values = (
        latest_fca_headers_v4.groupby(

            COMPANY_KEYS_08D1

        )[column].transform("max")
    )

    latest_fca_headers_v4 = (
        latest_fca_headers_v4.loc[

            latest_fca_headers_v4[
                column
            ].eq(latest_values)

        ].copy()
    )

latest_fca_keys_v4 = (
    latest_fca_headers_v4[
        FCA_DOCUMENT_KEYS_V4
    ].drop_duplicates()
)

latest_fca_keys_v4[
    "LATEST_FCA_DOCUMENT"
] = True

fca_security_v4 = (
    fca_security_v4.merge(

        latest_fca_keys_v4,

        on=FCA_DOCUMENT_KEYS_V4,

        how="left",

        validate="many_to_one"
    )
)

fca_security_v4[
    "LATEST_FCA_DOCUMENT"
] = fca_security_v4[
    "LATEST_FCA_DOCUMENT"
].eq(True)

df_08d1_v4_fca_security_audit = (
    fca_security_v4.copy()
)

fca_candidates_v4 = (
    fca_security_v4.loc[

        fca_security_v4[
            "TICKER_BASE"
        ].isin(
            pilot_tickers_v4
        )

        &

        fca_security_v4[
            "DOCUMENT_MATCH"
        ]

        &

        fca_security_v4[
            "CHILD_CODE_CONSISTENT"
        ]

        &

        fca_security_v4[
            "DOMESTIC_MARKET_EVIDENCE"
        ]

        &

        fca_security_v4[
            "EQUITY_SECURITY_EVIDENCE"
        ]

        &

        fca_security_v4[
            "LISTING_DATE_ELIGIBLE"
        ]

        &

        fca_security_v4[
            "LATEST_FCA_DOCUMENT"
        ]

    ].copy()
)

fca_candidates_v4[
    "EVIDENCE_SOURCE"
] = "CVM_FCA"

fca_candidates_v4[
    "EVIDENCE_URL"
] = fca_candidates_v4[
    "DOCUMENT_LINK"
].combine_first(

    fca_candidates_v4[
        "SOURCE_URL"
    ]
)

fca_candidates_v4[
    "EVIDENCE_REFERENCE_DATE"
] = fca_candidates_v4[
    "REFERENCE_DATE"
]

fca_candidates_v4[
    "EVIDENCE_PUBLICATION_DATE"
] = fca_candidates_v4[
    "RECEIPT_DATE"
]

fca_candidates_v4[
    "EVIDENCE_COLLECTION_DATE"
] = pd.Timestamp.today().normalize()

fca_candidates_v4[
    "SOURCE_IDENTITY_CONFIRMED"
] = True

df_08d1_v4_fca_evidence = (
    fca_candidates_v4[
        EVIDENCE_COLUMNS_V4
    ].copy()
)

print(
    "FCA security records extracted:",
    len(df_08d1_v4_fca_security_raw)
)

print(
    "FCA pilot security evidence:",
    len(df_08d1_v4_fca_evidence)
)


# =============================================================================
# 13. MULTI-SOURCE EVIDENCE CONSOLIDATION
# =============================================================================

section_v4(
    "MULTI-SOURCE SECURITY EVIDENCE CONSOLIDATION"
)

df_08d1_v4_security_evidence = pd.concat(

    [

        df_08d1_v4_b3_evidence,

        df_08d1_v4_fca_evidence
    ],

    ignore_index=True
)

df_08d1_v4_security_evidence[
    "CNPJ_NORMALIZED"
] = df_08d1_v4_security_evidence[
    "CNPJ_NORMALIZED"
].map(
    normalize_cnpj_v4
)

df_08d1_v4_security_evidence[
    "CVM_CODE"
] = normalize_code_v4(

    df_08d1_v4_security_evidence[
        "CVM_CODE"
    ]
)

df_08d1_v4_security_evidence[
    "ISIN"
] = df_08d1_v4_security_evidence[
    "ISIN"
].map(
    normalize_isin_v4
)

df_08d1_v4_security_evidence = (
    df_08d1_v4_security_evidence.merge(

        df_08d1_v4_registry,

        on=COMPANY_KEYS_08D1,

        how="left",

        validate="many_to_one"
    )
)

valid_evidence_v4 = (
    df_08d1_v4_security_evidence.loc[

        df_08d1_v4_security_evidence[
            "REGISTRY_PAIR_MATCH"
        ].eq(True)

        &

        df_08d1_v4_security_evidence[
            "SOURCE_IDENTITY_CONFIRMED"
        ].eq(True)

        &

        df_08d1_v4_security_evidence[
            "TICKER_BASE"
        ].isin(
            pilot_tickers_v4
        )

    ].copy()
)

resolved_records_v4 = []

conflict_records_v4 = []

resolution_audit_v4 = []

for ticker, group in (
    valid_evidence_v4.groupby(
        "TICKER_BASE"
    )
):

    company_pairs = group[
        COMPANY_KEYS_08D1
    ].drop_duplicates()

    valid_isins = sorted(

        group[
            "ISIN"
        ].dropna().unique().tolist()
    )

    company_conflict = (
        len(company_pairs) != 1
    )

    isin_conflict = (
        len(valid_isins) > 1
    )

    if company_conflict or isin_conflict:

        conflict = group.copy()

        conflict[
            "CONFLICT_REASON"
        ] = (

            "MULTIPLE_COMPANY_IDENTITIES"

            if company_conflict

            else "MULTIPLE_NON_NULL_ISINS"
        )

        conflict_records_v4.append(
            conflict
        )

        continue

    # Missing ISIN is complementary evidence,
    # not a conflicting identity.

    preferred = group.copy()

    preferred[
        "HAS_ISIN"
    ] = preferred[
        "ISIN"
    ].notna()

    preferred = preferred.sort_values(

        "HAS_ISIN",

        ascending=False
    )

    selected = preferred.iloc[0]

    sources = sorted(

        group[
            "EVIDENCE_SOURCE"
        ].dropna().unique().tolist()
    )

    urls = sorted({

        str(value)

        for value in group[
            "EVIDENCE_URL"
        ].dropna()

        if str(value).strip()
    })

    resolved_records_v4.append({

        "TICKER_BASE": ticker,

        "TICKER": ticker + ".SA",

        "CNPJ_NORMALIZED":
            selected["CNPJ_NORMALIZED"],

        "CVM_CODE":
            selected["CVM_CODE"],

        "CVM_COMPANY_NAME":
            selected["CVM_COMPANY_NAME"],

        "ISIN": (

            valid_isins[0]

            if valid_isins

            else pd.NA
        ),

        "MAPPING_SOURCE":
            " | ".join(urls),

        "EVIDENCE_SOURCES":
            " | ".join(sources),

        "EVIDENCE_COUNT":
            len(group),

        "SOURCE_COUNT":
            len(sources),

        "REGISTRY_IDENTIFIER_REVIEW":

            bool(
                selected[
                    "REGISTRY_IDENTIFIER_REVIEW"
                ]
            ),

        "MAPPING_STATUS":
            "OFFICIAL_CURRENT_IDENTITY_MATCH",

        "HISTORICAL_IDENTITY_READY":
            False,

        "POINT_IN_TIME_READY":
            False
    })

    resolution_audit_v4.append({

        "TICKER_BASE": ticker,

        "EVIDENCE_RECORDS":
            len(group),

        "UNIQUE_COMPANY_PAIRS":
            len(company_pairs),

        "UNIQUE_NON_NULL_ISINS":
            len(valid_isins),

        "MISSING_ISIN_RECORDS":

            int(
                group[
                    "ISIN"
                ].isna().sum()
            ),

        "RESOLUTION":
            "COMPLEMENTARY_EVIDENCE_CONSOLIDATED"
    })

SECURITY_MASTER_COLUMNS_V4 = [

    "TICKER_BASE",

    "TICKER",

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "CVM_COMPANY_NAME",

    "ISIN",

    "MAPPING_SOURCE",

    "EVIDENCE_SOURCES",

    "EVIDENCE_COUNT",

    "SOURCE_COUNT",

    "REGISTRY_IDENTIFIER_REVIEW",

    "MAPPING_STATUS",

    "HISTORICAL_IDENTITY_READY",

    "POINT_IN_TIME_READY"
]

df_08d1_v4_security_master = pd.DataFrame(

    resolved_records_v4,

    columns=SECURITY_MASTER_COLUMNS_V4
)

df_08d1_v4_security_master[
    "CVM_CODE"
] = normalize_code_v4(

    df_08d1_v4_security_master[
        "CVM_CODE"
    ]
)

if conflict_records_v4:

    df_08d1_v4_real_conflicts = pd.concat(

        conflict_records_v4,

        ignore_index=True
    )

else:

    df_08d1_v4_real_conflicts = pd.DataFrame(

        columns=list(
            valid_evidence_v4.columns
        )

        + ["CONFLICT_REASON"]
    )

df_08d1_v4_resolution_audit = pd.DataFrame(
    resolution_audit_v4
)

print(
    "Evidence records available:",
    len(valid_evidence_v4)
)

print(
    "Resolved security identities:",
    len(df_08d1_v4_security_master)
)

print(
    "Real conflict records:",
    len(df_08d1_v4_real_conflicts)
)

if not df_08d1_v4_resolution_audit.empty:

    print(

        df_08d1_v4_resolution_audit
        .to_string(index=False)
    )


# =============================================================================
# 14. PILOT MAPPING
# =============================================================================

df_08d1_v4_pilot_mapping = (
    df_08d1_v4_pilot.merge(

        df_08d1_v4_security_master.drop(

            columns=["TICKER"],

            errors="ignore"
        ),

        on="TICKER_BASE",

        how="left",

        validate="one_to_one"
    )
)

df_08d1_v4_pilot_mapping[
    "MAPPING_STATUS"
] = df_08d1_v4_pilot_mapping[
    "MAPPING_STATUS"
].fillna(
    "UNRESOLVED"
)

df_08d1_v4_pilot_mapping[
    "OFFICIAL_MATCH"
] = df_08d1_v4_pilot_mapping[
    "MAPPING_STATUS"
].eq(
    "OFFICIAL_CURRENT_IDENTITY_MATCH"
)

section_v4(
    "PILOT MAPPING RESULTS"
)

print(

    df_08d1_v4_pilot_mapping[
        [

            "TICKER",

            "COMPANY",

            "CVM_CODE",

            "ISIN",

            "EVIDENCE_SOURCES",

            "MAPPING_STATUS"
        ]
    ].to_string(
        index=False
    )
)


# =============================================================================
# 15. DFP / ITR CAPITAL COMPOSITION DISCOVERY
# =============================================================================

section_v4(
    "DFP / ITR CAPITAL COMPOSITION DISCOVERY"
)

composition_frames_v4 = []

composition_members_v4 = []

composition_archives_loaded_v4 = 0

if ENABLE_CAPITAL_COMPOSITION_08D1:

    for document_type, year in (
        COMPOSITION_SOURCES_08D1
    ):

        document_lower = (
            document_type.lower()
        )

        url = (

            CVM_BASE_URL_08D1

            + f"/DOC/{document_type}/DADOS/"

            + f"{document_lower}_cia_aberta_{year}.zip"
        )

        try:

            buffer = download_archive_v4(
                url
            )

            with buffer:

                with zipfile.ZipFile(
                    buffer
                ) as archive:

                    composition_archives_loaded_v4 += 1

                    for member in archive.namelist():

                        name = normalize_column_v4(

                            Path(member).name
                        )

                        if not member.lower().endswith(
                            ".csv"
                        ):

                            continue

                        is_composition = (

                            "COMPOSICAO" in name

                            and

                            "CAPITAL" in name
                        )

                        if not is_composition:

                            continue

                        composition_members_v4.append({

                            "DOCUMENT_TYPE":
                                document_type,

                            "YEAR": year,

                            "MEMBER": member,

                            "SOURCE_URL": url
                        })

                        try:

                            dataframe = read_csv_v4(

                                archive,

                                member,

                                "CVM_CAPITAL_COMPOSITION"
                            )

                            dataframe[
                                "DOCUMENT_TYPE"
                            ] = document_type

                            dataframe[
                                "SOURCE_YEAR"
                            ] = year

                            dataframe[
                                "SOURCE_MEMBER"
                            ] = member

                            dataframe[
                                "SOURCE_URL"
                            ] = url

                            composition_frames_v4.append(
                                dataframe
                            )

                        except Exception as error:

                            register_error_v4(

                                "CAPITAL_COMPOSITION_MEMBER",

                                member,

                                error
                            )

        except Exception as error:

            register_error_v4(

                "CAPITAL_COMPOSITION_ARCHIVE",

                url,

                error
            )

session_v4.close()

df_08d1_v4_composition_members = pd.DataFrame(
    composition_members_v4
)

if composition_frames_v4:

    df_08d1_v4_composition_raw = pd.concat(

        composition_frames_v4,

        ignore_index=True
    )

else:

    df_08d1_v4_composition_raw = pd.DataFrame()

print(
    "Capital composition archives loaded:",
    composition_archives_loaded_v4
)

print(
    "Capital composition records extracted:",
    len(df_08d1_v4_composition_raw)
)


# =============================================================================
# 16. CAPITAL COMPOSITION NORMALIZATION
# =============================================================================

section_v4(
    "CAPITAL COMPOSITION NORMALIZATION"
)

COMPOSITION_ALIASES_V4 = {

    "CNPJ_NORMALIZED": [

        "CNPJ_CIA",

        "CNPJ_COMPANHIA"
    ],

    "CVM_CODE": [

        "CD_CVM",

        "CODIGO_CVM"
    ],

    "REFERENCE_DATE": [

        "DT_REFER",

        "DATA_REFERENCIA"
    ],

    "REPORT_VERSION": [

        "VERSAO"
    ],

    "RECEIPT_DATE": [

        "DT_RECEB",

        "DATA_RECEBIMENTO"
    ],

    "COMPOSITION_ISSUED_ON": [

        "QT_ACAO_ORDIN_CAP_INTEGR",

        "QUANTIDADE_ACOES_ORDINARIAS"
    ],

    "COMPOSITION_ISSUED_PN": [

        "QT_ACAO_PREF_CAP_INTEGR",

        "QUANTIDADE_ACOES_PREFERENCIAIS"
    ],

    "COMPOSITION_ISSUED_TOTAL": [

        "QT_ACAO_TOTAL_CAP_INTEGR",

        "QUANTIDADE_TOTAL_ACOES"
    ],

    "TREASURY_ON": [

        "QT_ACAO_ORDIN_TESOURO",

        "QT_ACAO_ORDIN_TESOURARIA",

        "QUANTIDADE_ACOES_ORDINARIAS_TESOURARIA"
    ],

    "TREASURY_PN": [

        "QT_ACAO_PREF_TESOURO",

        "QT_ACAO_PREF_TESOURARIA",

        "QUANTIDADE_ACOES_PREFERENCIAIS_TESOURARIA"
    ],

    "TREASURY_TOTAL": [

        "QT_ACAO_TOTAL_TESOURO",

        "QT_ACAO_TOTAL_TESOURARIA",

        "QUANTIDADE_TOTAL_ACOES_TESOURARIA"
    ]
}

composition_v4 = (
    df_08d1_v4_composition_raw.copy()
)

composition_alias_audit_v4 = []

for target, aliases in (
    COMPOSITION_ALIASES_V4.items()
):

    source_column = resolve_column_v4(

        composition_v4,

        [target] + aliases
    )

    composition_alias_audit_v4.append({

        "TARGET_FIELD": target,

        "SOURCE_FIELD": source_column,

        "AVAILABLE":
            source_column is not None
    })

    composition_v4 = rename_alias_v4(

        composition_v4,

        target,

        aliases
    )

composition_v4 = ensure_columns_v4(

    composition_v4,

    list(COMPOSITION_ALIASES_V4)

    + [

        "DOCUMENT_TYPE",

        "SOURCE_URL",

        "SOURCE_MEMBER",

        "ESCALA_MOEDA"
    ]
)

df_08d1_v4_composition_alias_audit = (
    pd.DataFrame(
        composition_alias_audit_v4
    )
)

print(

    df_08d1_v4_composition_alias_audit
    .to_string(index=False)
)

composition_v4[
    "CNPJ_NORMALIZED"
] = composition_v4[
    "CNPJ_NORMALIZED"
].map(
    normalize_cnpj_v4
)

composition_v4[
    "CVM_CODE"
] = normalize_code_v4(
    composition_v4["CVM_CODE"]
)

composition_v4[
    "REPORT_VERSION"
] = normalize_code_v4(
    composition_v4["REPORT_VERSION"]
)

for column in [

    "REFERENCE_DATE",

    "RECEIPT_DATE"
]:

    composition_v4[column] = (
        normalize_date_v4(
            composition_v4[column]
        )
    )

SHARE_QUANTITY_COLUMNS_V4 = [

    "COMPOSITION_ISSUED_ON",

    "COMPOSITION_ISSUED_PN",

    "COMPOSITION_ISSUED_TOTAL",

    "TREASURY_ON",

    "TREASURY_PN",

    "TREASURY_TOTAL"
]

for column in SHARE_QUANTITY_COLUMNS_V4:

    composition_v4[column] = (
        parse_quantity_v4(
            composition_v4[column]
        )
    )

# Never assume that missing treasury shares are zero.

composition_v4[
    "ISSUED_ARITHMETIC_VALID"
] = (

    composition_v4[
        "COMPOSITION_ISSUED_ON"
    ]

    +

    composition_v4[
        "COMPOSITION_ISSUED_PN"
    ]

).eq(

    composition_v4[
        "COMPOSITION_ISSUED_TOTAL"
    ]

).fillna(False)

composition_v4[
    "TREASURY_ARITHMETIC_VALID"
] = (

    composition_v4[
        "TREASURY_ON"
    ]

    +

    composition_v4[
        "TREASURY_PN"
    ]

).eq(

    composition_v4[
        "TREASURY_TOTAL"
    ]

).fillna(False)

composition_v4[
    "TREASURY_WITHIN_ISSUED"
] = (

    composition_v4[
        "TREASURY_ON"
    ].le(

        composition_v4[
            "COMPOSITION_ISSUED_ON"
        ]
    )

    &

    composition_v4[
        "TREASURY_PN"
    ].le(

        composition_v4[
            "COMPOSITION_ISSUED_PN"
        ]
    )

    &

    composition_v4[
        "TREASURY_TOTAL"
    ].le(

        composition_v4[
            "COMPOSITION_ISSUED_TOTAL"
        ]
    )

).fillna(False)

composition_v4[
    "OUTSTANDING_ON_CANDIDATE"
] = (

    composition_v4[
        "COMPOSITION_ISSUED_ON"
    ]

    -

    composition_v4[
        "TREASURY_ON"
    ]
)

composition_v4[
    "OUTSTANDING_PN_CANDIDATE"
] = (

    composition_v4[
        "COMPOSITION_ISSUED_PN"
    ]

    -

    composition_v4[
        "TREASURY_PN"
    ]
)

composition_v4[
    "OUTSTANDING_TOTAL_CANDIDATE"
] = (

    composition_v4[
        "COMPOSITION_ISSUED_TOTAL"
    ]

    -

    composition_v4[
        "TREASURY_TOTAL"
    ]
)

composition_v4[
    "COMPOSITION_ARITHMETIC_VALID"
] = (

    composition_v4[
        "ISSUED_ARITHMETIC_VALID"
    ]

    &

    composition_v4[
        "TREASURY_ARITHMETIC_VALID"
    ]

    &

    composition_v4[
        "TREASURY_WITHIN_ISSUED"
    ]

    &

    composition_v4[
        "OUTSTANDING_TOTAL_CANDIDATE"
    ].gt(0).fillna(False)
)

composition_v4[
    "REFERENCE_DATE_ELIGIBLE"
] = composition_v4[
    "REFERENCE_DATE"
].le(
    AS_OF_DATE_08D1
)

composition_v4[
    "PUBLICATION_DATE_VERIFIED"
] = (

    composition_v4[
        "RECEIPT_DATE"
    ].notna()

    &

    composition_v4[
        "RECEIPT_DATE"
    ].le(
        AS_OF_DATE_08D1
    )
)

composition_v4 = (
    composition_v4.merge(

        df_08d1_v4_registry[
            COMPANY_KEYS_08D1

            + ["REGISTRY_PAIR_MATCH"]
        ],

        on=COMPANY_KEYS_08D1,

        how="left",

        validate="many_to_one"
    )
)

df_08d1_v4_composition_audit = (
    composition_v4.copy()
)


# =============================================================================
# 17. CAPITAL COMPOSITION LATEST RECORD
# =============================================================================

composition_candidates_v4 = (
    composition_v4.loc[

        composition_v4[
            "COMPOSITION_ARITHMETIC_VALID"
        ]

        &

        composition_v4[
            "REFERENCE_DATE_ELIGIBLE"
        ]

        &

        composition_v4[
            "REGISTRY_PAIR_MATCH"
        ].eq(True)

    ].dropna(

        subset=COMPANY_KEYS_08D1

        + [

            "REFERENCE_DATE",

            "REPORT_VERSION"
        ]

    ).copy()
)

for column in [

    "REFERENCE_DATE",

    "REPORT_VERSION"
]:

    latest = (
        composition_candidates_v4.groupby(

            COMPANY_KEYS_08D1

        )[column].transform("max")
    )

    composition_candidates_v4 = (
        composition_candidates_v4.loc[

            composition_candidates_v4[
                column
            ].eq(latest)

        ].copy()
    )

composition_candidates_v4 = (
    composition_candidates_v4
    .drop_duplicates(

        subset=COMPANY_KEYS_08D1

        + [

            "REFERENCE_DATE",

            "REPORT_VERSION",

            "RECEIPT_DATE"
        ]

        + SHARE_QUANTITY_COLUMNS_V4
    )
)

composition_conflicts_v4 = (
    composition_candidates_v4.duplicated(

        subset=COMPANY_KEYS_08D1,

        keep=False
    )
)

df_08d1_v4_composition_conflicts = (
    composition_candidates_v4.loc[
        composition_conflicts_v4
    ].copy()
)

df_08d1_v4_composition_latest = (
    composition_candidates_v4.loc[
        ~composition_conflicts_v4
    ].copy()
)

df_08d1_v4_composition_latest[
    "COMPOSITION_AGE_DAYS"
] = (

    AS_OF_DATE_08D1

    -

    df_08d1_v4_composition_latest[
        "REFERENCE_DATE"
    ]

).dt.days

df_08d1_v4_composition_latest[
    "RECENT_COMPOSITION"
] = df_08d1_v4_composition_latest[
    "COMPOSITION_AGE_DAYS"
].between(

    0,

    MAX_SHARE_AGE_08D1
)

# Share quantity units must be independently
# verified before enabling market capitalization.

df_08d1_v4_composition_latest[
    "SHARE_QUANTITY_UNIT_VERIFIED"
] = False

df_08d1_v4_composition_latest[
    "OUTSTANDING_SHARES_VERIFIED"
] = False

print(
    "Reconciled composition candidates:",
    len(df_08d1_v4_composition_latest)
)

print(
    "Composition conflicts:",
    len(df_08d1_v4_composition_conflicts)
)


# =============================================================================
# 18. PRESERVE FRE SHARE CAPITAL
# =============================================================================

section_v4(
    "FRE SHARE CAPITAL PRESERVATION"
)

df_08d1_v4_fre_share_panel = (
    v3_share_panel.copy()
)

require_columns_v4(

    df_08d1_v4_fre_share_panel,

    COMPANY_KEYS_08D1

    + [

        "ISSUED_ON",

        "ISSUED_PN",

        "ISSUED_TOTAL"
    ],

    "V3 FRE share panel"
)

FRE_COLUMNS_V4 = (

    COMPANY_KEYS_08D1

    + [

        "ISSUED_ON",

        "ISSUED_PN",

        "ISSUED_TOTAL",

        "CAPITAL_EFFECTIVE_DATE",

        "RECEIPT_DATE",

        "REPORTED_FLOAT_TOTAL",

        "FREE_FLOAT_RATIO_PCT",

        "SINGLE_CLASS_CANDIDATE"
    ]
)

df_08d1_v4_fre_share_panel = (
    ensure_columns_v4(

        df_08d1_v4_fre_share_panel,

        FRE_COLUMNS_V4
    )
)

fre_panel_v4 = (
    df_08d1_v4_fre_share_panel[
        FRE_COLUMNS_V4
    ].copy()
)

fre_panel_v4 = fre_panel_v4.rename(

    columns={

        "RECEIPT_DATE":
            "FRE_RECEIPT_DATE"
    }
)

COMPOSITION_PANEL_COLUMNS_V4 = (

    COMPANY_KEYS_08D1

    + SHARE_QUANTITY_COLUMNS_V4

    + [

        "REFERENCE_DATE",

        "RECEIPT_DATE",

        "OUTSTANDING_ON_CANDIDATE",

        "OUTSTANDING_PN_CANDIDATE",

        "OUTSTANDING_TOTAL_CANDIDATE",

        "COMPOSITION_AGE_DAYS",

        "RECENT_COMPOSITION",

        "PUBLICATION_DATE_VERIFIED",

        "SHARE_QUANTITY_UNIT_VERIFIED",

        "OUTSTANDING_SHARES_VERIFIED",

        "SOURCE_URL"
    ]
)

composition_panel_v4 = (
    df_08d1_v4_composition_latest[
        COMPOSITION_PANEL_COLUMNS_V4
    ].copy()
)

composition_panel_v4 = (
    composition_panel_v4.rename(

        columns={

            "REFERENCE_DATE":
                "COMPOSITION_REFERENCE_DATE",

            "RECEIPT_DATE":
                "COMPOSITION_RECEIPT_DATE",

            "SOURCE_URL":
                "COMPOSITION_SOURCE_URL"
        }
    )
)

df_08d1_v4_share_panel = (
    fre_panel_v4.merge(

        composition_panel_v4,

        on=COMPANY_KEYS_08D1,

        how="outer",

        validate="one_to_one"
    )
)

df_08d1_v4_share_panel[
    "FRE_COMPOSITION_TOTAL_MATCH"
] = (

    df_08d1_v4_share_panel[
        "ISSUED_TOTAL"
    ].notna()

    &

    df_08d1_v4_share_panel[
        "COMPOSITION_ISSUED_TOTAL"
    ].notna()

    &

    df_08d1_v4_share_panel[
        "ISSUED_TOTAL"
    ].eq(

        df_08d1_v4_share_panel[
            "COMPOSITION_ISSUED_TOTAL"
        ]
    ).fillna(False)
)

df_08d1_v4_share_panel[
    "FRE_COMPOSITION_CLASS_MATCH"
] = (

    df_08d1_v4_share_panel[
        "ISSUED_ON"
    ].eq(

        df_08d1_v4_share_panel[
            "COMPOSITION_ISSUED_ON"
        ]
    ).fillna(False)

    &

    df_08d1_v4_share_panel[
        "ISSUED_PN"
    ].eq(

        df_08d1_v4_share_panel[
            "COMPOSITION_ISSUED_PN"
        ]
    ).fillna(False)
)

df_08d1_v4_share_panel[
    "SHARE_RECONCILIATION_STATUS"
] = np.select(

    [

        df_08d1_v4_share_panel[
            "FRE_COMPOSITION_TOTAL_MATCH"
        ].to_numpy(dtype=bool)

        &

        df_08d1_v4_share_panel[
            "FRE_COMPOSITION_CLASS_MATCH"
        ].to_numpy(dtype=bool),

        df_08d1_v4_share_panel[
            "COMPOSITION_ISSUED_TOTAL"
        ].notna().to_numpy(dtype=bool),

        df_08d1_v4_share_panel[
            "ISSUED_TOTAL"
        ].notna().to_numpy(dtype=bool)
    ],

    [

        "FRE_COMPOSITION_QUANTITIES_MATCH",

        "COMPOSITION_REVIEW_REQUIRED",

        "FRE_ONLY"
    ],

    default="NO_SHARE_EVIDENCE"
)

print(
    "Preserved FRE issuers:",
    len(fre_panel_v4)
)

print(
    "Combined share panel:",
    len(df_08d1_v4_share_panel)
)

print(

    "FRE and composition quantity matches:",

    int(

        df_08d1_v4_share_panel[
            "FRE_COMPOSITION_TOTAL_MATCH"
        ].sum()
    )
)


# =============================================================================
# 19. INTEGRATED SECURITY MASTER
# =============================================================================

section_v4(
    "INTEGRATED SECURITY MASTER"
)

df_08d1_v4_integrated_master = (
    df_08d1_v4_pilot_mapping.merge(

        df_08d1_v4_share_panel,

        on=COMPANY_KEYS_08D1,

        how="left",

        validate="many_to_one"
    )
)

df_08d1_v4_integrated_master = (
    df_08d1_v4_integrated_master.merge(

        v3_latest_prices,

        on="TICKER",

        how="left",

        validate="one_to_one"
    )
)

df_08d1_v4_integrated_master[
    "REPORTED_CAPITAL_AVAILABLE"
] = df_08d1_v4_integrated_master[
    "ISSUED_TOTAL"
].notna()

df_08d1_v4_integrated_master[
    "TREASURY_DATA_AVAILABLE"
] = df_08d1_v4_integrated_master[
    "TREASURY_TOTAL"
].notna()

df_08d1_v4_integrated_master[
    "OUTSTANDING_CANDIDATE_AVAILABLE"
] = df_08d1_v4_integrated_master[
    "OUTSTANDING_TOTAL_CANDIDATE"
].notna()

df_08d1_v4_integrated_master[
    "PRICE_AVAILABLE"
] = df_08d1_v4_integrated_master[
    "MARKET_PRICE"
].notna()

df_08d1_v4_integrated_master[
    "CURRENT_BETA_ASSOCIATION_CANDIDATE"
] = df_08d1_v4_integrated_master[
    "OFFICIAL_MATCH"
]

df_08d1_v4_integrated_master[
    "HISTORICAL_BETA_MAPPING_READY"
] = False

df_08d1_v4_integrated_master[
    "MARKET_CAPITALIZATION"
] = np.nan

df_08d1_v4_integrated_master[
    "MARKET_CAP_READY"
] = False

df_08d1_v4_integrated_master[
    "MARKET_WACC_READY"
] = False

df_08d1_v4_integrated_master[
    "FAIR_VALUE_READY"
] = False

df_08d1_v4_integrated_master[
    "POINT_IN_TIME_READY"
] = False

df_08d1_v4_integrated_master[
    "ML_READY"
] = False

df_08d1_v4_integrated_master[
    "INTEGRATION_STATUS"
] = np.select(

    [

        ~df_08d1_v4_integrated_master[
            "OFFICIAL_MATCH"
        ].to_numpy(dtype=bool),

        ~df_08d1_v4_integrated_master[
            "PRICE_AVAILABLE"
        ].to_numpy(dtype=bool),

        ~df_08d1_v4_integrated_master[
            "REPORTED_CAPITAL_AVAILABLE"
        ].to_numpy(dtype=bool),

        ~df_08d1_v4_integrated_master[
            "OUTSTANDING_CANDIDATE_AVAILABLE"
        ].to_numpy(dtype=bool)
    ],

    [

        "ISSUER_MAPPING_PENDING",

        "MARKET_PRICE_PENDING",

        "FRE_CAPITAL_PENDING",

        "OUTSTANDING_SHARES_PENDING"
    ],

    default=(
        "SHARE_UNIT_AND_PUBLICATION_REVIEW"
    )
)

print(

    df_08d1_v4_integrated_master[
        [

            "TICKER",

            "CVM_CODE",

            "ISSUED_TOTAL",

            "TREASURY_TOTAL",

            "OUTSTANDING_TOTAL_CANDIDATE",

            "MARKET_PRICE",

            "INTEGRATION_STATUS"
        ]
    ].to_string(
        index=False
    )
)


# =============================================================================
# 20. DCF POPULATION MAPPING
# =============================================================================

df_08d1_v4_dcf_mapping = pd.DataFrame(

    columns=COMPANY_KEYS_08D1

    + [

        "COMPANY_NAME",

        "TICKER",

        "MAPPING_STATUS"
    ]
)

if financial_original_v4 is not None:

    required = (

        COMPANY_KEYS_08D1

        + ["COMPANY_NAME"]
    )

    if all(

        column in financial_original_v4.columns

        for column in required
    ):

        companies = financial_original_v4[
            required
        ].copy()

        companies[
            "CNPJ_NORMALIZED"
        ] = companies[
            "CNPJ_NORMALIZED"
        ].map(
            normalize_cnpj_v4
        )

        companies[
            "CVM_CODE"
        ] = normalize_code_v4(
            companies["CVM_CODE"]
        )

        companies = (
            companies.drop_duplicates(

                subset=COMPANY_KEYS_08D1
            )
        )

        df_08d1_v4_dcf_mapping = (
            companies.merge(

                df_08d1_v4_security_master[
                    COMPANY_KEYS_08D1

                    + [

                        "TICKER",

                        "MAPPING_STATUS"
                    ]
                ],

                on=COMPANY_KEYS_08D1,

                how="left",

                validate="one_to_many"
            )
        )

        df_08d1_v4_dcf_mapping[
            "MAPPING_STATUS"
        ] = df_08d1_v4_dcf_mapping[
            "MAPPING_STATUS"
        ].fillna(
            "UNRESOLVED"
        )


# =============================================================================
# 21. MAPPING EXPORT CANDIDATES
# =============================================================================

df_08d1_v4_mapping_export = (
    df_08d1_v4_security_master[
        [

            "TICKER",

            "CNPJ_NORMALIZED",

            "CVM_CODE",

            "ISIN",

            "MAPPING_SOURCE",

            "MAPPING_STATUS"
        ]
    ].copy()
)

df_08d1_v4_mapping_export[
    "ACTIVE_08D_MAPPING_READY"
] = False

df_08d1_v4_mapping_export[
    "HISTORICAL_IDENTITY_READY"
] = False

df_08d1_v4_mapping_export[
    "MAPPING_COLLECTION_DATE"
] = pd.Timestamp.today().normalize()


# =============================================================================
# 22. COVERAGE COMPARISON
# =============================================================================

section_v4(
    "V3 VS V4 COVERAGE COMPARISON"
)

pilot_total_v4 = len(
    df_08d1_v4_pilot
)

mapped_v3 = int(

    v3_pilot_mapping[
        "OFFICIAL_MATCH"
    ].sum()
)

mapped_v4 = int(

    df_08d1_v4_pilot_mapping[
        "OFFICIAL_MATCH"
    ].sum()
)

capital_v4 = int(

    df_08d1_v4_integrated_master[
        "REPORTED_CAPITAL_AVAILABLE"
    ].sum()
)

treasury_v4 = int(

    df_08d1_v4_integrated_master[
        "TREASURY_DATA_AVAILABLE"
    ].sum()
)

outstanding_v4 = int(

    df_08d1_v4_integrated_master[
        "OUTSTANDING_CANDIDATE_AVAILABLE"
    ].sum()
)

df_08d1_v4_coverage = pd.DataFrame({

    "COMPONENT": [

        "Pilot securities",

        "Official issuer identities",

        "Unresolved issuer identities",

        "Ticker conflict records",

        "Preserved FRE issuer capital",

        "Preserved FRE free float",

        "Pilot reported capital available",

        "Pilot treasury data available",

        "Pilot outstanding share candidates",

        "Verified outstanding shares",

        "Market capitalization ready",

        "Market WACC ready",

        "Fair value ready"
    ],

    "V3": [

        len(v3_pilot_mapping),

        mapped_v3,

        len(v3_pilot_mapping) - mapped_v3,

        len(v3_ticker_conflicts),

        len(v3_share_structure),

        len(v3_free_float),

        int(

            v3_pilot_mapping[
                "OFFICIAL_MATCH"
            ].sum()
        ),

        0,

        0,

        0,

        0,

        0,

        0
    ],

    "V4": [

        pilot_total_v4,

        mapped_v4,

        pilot_total_v4 - mapped_v4,

        len(df_08d1_v4_real_conflicts),

        len(v3_share_structure),

        len(v3_free_float),

        capital_v4,

        treasury_v4,

        outstanding_v4,

        0,

        0,

        0,

        0
    ]
})

df_08d1_v4_coverage[
    "CHANGE"
] = (

    df_08d1_v4_coverage["V4"]

    -

    df_08d1_v4_coverage["V3"]
)

print(

    df_08d1_v4_coverage
    .to_string(index=False)
)


# =============================================================================
# 23. VALIDATION
# =============================================================================

section_v4(
    "DATA INTEGRITY VALIDATION"
)

add_validation_v4(

    "Pilot universe preserved",

    [

        pilot_total_v4

        ==

        len(v3_pilot_mapping)
    ]
)

add_validation_v4(

    "B3SA3 preserved",

    [
        "B3SA3" in pilot_tickers_v4
    ]
)

add_validation_v4(

    "FRE issuer capital preserved",

    [

        len(v3_share_structure)

        ==

        len(
            df_08d1_v4_fre_share_panel
        )
    ]
)

add_validation_v4(

    "Unique resolved ticker",

    [

        not df_08d1_v4_security_master
        .duplicated(
            subset=["TICKER_BASE"]
        ).any()
    ]
)

add_validation_v4(

    "No conflicting ticker promoted",

    [

        not set(

            df_08d1_v4_security_master[
                "TICKER_BASE"
            ]

        ).intersection(

            set(

                df_08d1_v4_real_conflicts[
                    "TICKER_BASE"
                ]
            )
        )
    ]
)

add_validation_v4(

    "Resolved identity has source evidence",

    df_08d1_v4_security_master[
        "EVIDENCE_COUNT"
    ].gt(0)
)

add_validation_v4(

    "Resolved identity has source URL",

    df_08d1_v4_security_master[
        "MAPPING_SOURCE"
    ].astype("string").str.len().gt(0)
)

add_validation_v4(

    "Capital composition arithmetic",

    df_08d1_v4_composition_latest[
        "COMPOSITION_ARITHMETIC_VALID"
    ]
)

add_validation_v4(

    "Treasury shares within issued capital",

    df_08d1_v4_composition_latest[
        "TREASURY_WITHIN_ISSUED"
    ]
)

add_validation_v4(

    "Outstanding shares positive",

    df_08d1_v4_composition_latest[
        "OUTSTANDING_TOTAL_CANDIDATE"
    ].gt(0)
)

add_validation_v4(

    "Unverified market cap blocked",

    df_08d1_v4_integrated_master[
        "MARKET_CAPITALIZATION"
    ].isna()
)

add_validation_v4(

    "Unverified WACC blocked",

    df_08d1_v4_integrated_master[
        "MARKET_WACC_READY"
    ].eq(False)
)

add_validation_v4(

    "Unverified fair value blocked",

    df_08d1_v4_integrated_master[
        "FAIR_VALUE_READY"
    ].eq(False)
)

add_validation_v4(

    "Historical identity not assumed",

    df_08d1_v4_security_master[
        "HISTORICAL_IDENTITY_READY"
    ].eq(False)
)

df_08d1_v4_validation = pd.DataFrame(
    VALIDATIONS_V4_08D1
)

print(

    df_08d1_v4_validation
    .to_string(index=False)
)


# =============================================================================
# 24. VISUALIZATION - COVERAGE EVOLUTION
# =============================================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

coverage_plot_v4 = pd.DataFrame({

    "Version": [

        "V1.0",

        "V2.0",

        "V3.0",

        "V4.0"
    ],

    "Mapped": [

        0,

        0,

        mapped_v3,

        mapped_v4
    ]
})

coverage_plot_v4[
    "Unresolved"
] = (

    pilot_total_v4

    -

    coverage_plot_v4[
        "Mapped"
    ]
)

coverage_plot_v4.set_index(

    "Version"

)[

    [

        "Mapped",

        "Unresolved"
    ]

].plot(

    kind="bar",

    stacked=True,

    ax=ax
)

ax.set_title(
    "Security Master Mapping Coverage Evolution"
)

ax.set_ylabel(
    "Pilot securities"
)

ax.set_xlabel("")

ax.set_ylim(
    0,
    pilot_total_v4 + 3
)

ax.tick_params(
    axis="x",
    rotation=0
)

ax.grid(
    axis="y",
    alpha=0.25
)

for index, value in enumerate(

    coverage_plot_v4["Mapped"]
):

    ax.text(

        index,

        pilot_total_v4 + 0.4,

        f"{100 * value / pilot_total_v4:.1f}%",

        ha="center"
    )

finish_plot_v4(

    fig,

    244,

    "security_mapping_coverage_evolution"
)


# =============================================================================
# 25. VISUALIZATION - INTEGRATION READINESS
# =============================================================================

readiness_v4 = pd.DataFrame({

    "Identity":

        df_08d1_v4_integrated_master[
            "OFFICIAL_MATCH"
        ].astype(int).to_numpy(),

    "FRE capital":

        df_08d1_v4_integrated_master[
            "REPORTED_CAPITAL_AVAILABLE"
        ].astype(int).to_numpy(),

    "Treasury":

        df_08d1_v4_integrated_master[
            "TREASURY_DATA_AVAILABLE"
        ].astype(int).to_numpy(),

    "Outstanding candidate":

        df_08d1_v4_integrated_master[
            "OUTSTANDING_CANDIDATE_AVAILABLE"
        ].astype(int).to_numpy(),

    "Market price":

        df_08d1_v4_integrated_master[
            "PRICE_AVAILABLE"
        ].astype(int).to_numpy()
})

readiness_v4.index = (
    df_08d1_v4_integrated_master[
        "TICKER"
    ]
)

fig, ax = plt.subplots(
    figsize=(13, 10)
)

ax.imshow(

    readiness_v4.to_numpy(),

    aspect="auto",

    cmap="RdYlGn",

    vmin=0,

    vmax=1
)

ax.set_xticks(
    range(len(readiness_v4.columns))
)

ax.set_xticklabels(

    readiness_v4.columns,

    rotation=20,

    ha="right"
)

ax.set_yticks(
    range(len(readiness_v4))
)

ax.set_yticklabels(
    readiness_v4.index
)

for row in range(
    len(readiness_v4)
):

    for column in range(
        len(readiness_v4.columns)
    ):

        value = readiness_v4.iloc[
            row,
            column
        ]

        ax.text(

            column,

            row,

            "OK" if value else "PENDING",

            ha="center",

            va="center",

            fontsize=8
        )

ax.set_title(
    "Security Master V4 Integration Readiness"
)

finish_plot_v4(

    fig,

    245,

    "security_master_v4_readiness"
)


# =============================================================================
# 26. VISUALIZATION - EVIDENCE SOURCES
# =============================================================================

if not df_08d1_v4_security_master.empty:

    evidence_plot_v4 = (

        df_08d1_v4_security_master[
            "EVIDENCE_SOURCES"
        ].value_counts()
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    evidence_plot_v4.plot(

        kind="barh",

        ax=ax
    )

    ax.set_title(
        "Official Security Identity Evidence Sources"
    )

    ax.set_xlabel(
        "Resolved securities"
    )

    ax.set_ylabel("")

    ax.grid(
        axis="x",
        alpha=0.25
    )

    finish_plot_v4(

        fig,

        246,

        "official_security_evidence_sources"
    )


# =============================================================================
# 27. DIAGNOSTICS
# =============================================================================

df_08d1_v4_schema_inventory = pd.DataFrame(
    SCHEMAS_V4_08D1
)

df_08d1_v4_source_attempts = pd.DataFrame(
    SOURCE_ATTEMPTS_V4_08D1
)

df_08d1_v4_errors = pd.DataFrame(

    ERRORS_V4_08D1,

    columns=[

        "STAGE",

        "SOURCE",

        "ERROR"
    ]
)

section_v4(
    "OFFICIAL SOURCE SCHEMA DIAGNOSTICS"
)

if not df_08d1_v4_schema_inventory.empty:

    print(

        df_08d1_v4_schema_inventory[
            [

                "SOURCE",

                "MEMBER",

                "ROWS",

                "COLUMNS"
            ]
        ].to_string(index=False)
    )

section_v4(
    "EXTRACTION ERRORS"
)

if df_08d1_v4_errors.empty:

    print(
        "No extraction errors recorded"
    )

else:

    print(

        df_08d1_v4_errors
        .to_string(index=False)
    )

section_v4(
    "UNRESOLVED PILOT SECURITIES"
)

df_08d1_v4_unresolved = (
    df_08d1_v4_pilot_mapping.loc[

        ~df_08d1_v4_pilot_mapping[
            "OFFICIAL_MATCH"
        ]

    ].copy()
)

print(

    df_08d1_v4_unresolved[
        [

            "TICKER",

            "COMPANY",

            "MAPPING_STATUS"
        ]
    ].to_string(index=False)
)


# =============================================================================
# 28. REPORT EXPORT
# =============================================================================

REPORT_DATAFRAMES_V4 = {

    "08D1_V4_registry_review.csv":

        df_08d1_v4_registry_review,

    "08D1_V4_fca_members.csv":

        df_08d1_v4_fca_members,

    "08D1_V4_fca_header_conflicts.csv":

        df_08d1_v4_fca_header_conflicts,

    "08D1_V4_fca_security_audit.csv":

        df_08d1_v4_fca_security_audit,

    "08D1_V4_security_evidence.csv":

        df_08d1_v4_security_evidence,

    "08D1_V4_resolution_audit.csv":

        df_08d1_v4_resolution_audit,

    "08D1_V4_security_master.csv":

        df_08d1_v4_security_master,

    "08D1_V4_real_conflicts.csv":

        df_08d1_v4_real_conflicts,

    "08D1_V4_pilot_mapping.csv":

        df_08d1_v4_pilot_mapping,

    "08D1_V4_composition_members.csv":

        df_08d1_v4_composition_members,

    "08D1_V4_composition_alias_audit.csv":

        df_08d1_v4_composition_alias_audit,

    "08D1_V4_composition_latest.csv":

        df_08d1_v4_composition_latest,

    "08D1_V4_composition_conflicts.csv":

        df_08d1_v4_composition_conflicts,

    "08D1_V4_share_panel.csv":

        df_08d1_v4_share_panel,

    "08D1_V4_integrated_master.csv":

        df_08d1_v4_integrated_master,

    "08D1_V4_dcf_mapping.csv":

        df_08d1_v4_dcf_mapping,

    "08D1_V4_mapping_export_candidates.csv":

        df_08d1_v4_mapping_export,

    "08D1_V4_coverage.csv":

        df_08d1_v4_coverage,

    "08D1_V4_validation.csv":

        df_08d1_v4_validation,

    "08D1_V4_schema_inventory.csv":

        df_08d1_v4_schema_inventory,

    "08D1_V4_source_attempts.csv":

        df_08d1_v4_source_attempts,

    "08D1_V4_errors.csv":

        df_08d1_v4_errors,

    "08D1_V4_unresolved.csv":

        df_08d1_v4_unresolved
}

for filename, dataframe in (
    REPORT_DATAFRAMES_V4.items()
):

    save_report_v4(

        dataframe,

        filename
    )


# =============================================================================
# 29. EXPORT V4 DATAFRAMES TO SPYDER
# =============================================================================

ipython_v4 = get_ipython()

if ipython_v4 is not None:

    for name, value in list(
        globals().items()
    ):

        if (

            name.startswith(
                "df_08d1_v4_"
            )

            and

            isinstance(
                value,
                pd.DataFrame
            )
        ):

            ipython_v4.user_ns[
                name
            ] = value


# =============================================================================
# 30. FINAL EXECUTION STATUS
# =============================================================================

section_v4(
    "FINAL EXECUTION STATUS - SCRIPT 08D1 V4.0"
)

print(
    "V3 FRE documents preserved:",
    len(v3_valid_documents)
)

print(
    "V3 issuer capital preserved:",
    len(v3_share_structure)
)

print(
    "V3 free float preserved:",
    len(v3_free_float)
)

print(
    "FCA archives loaded:",
    fca_archives_loaded_v4
)

print(
    "FCA headers extracted:",
    len(df_08d1_v4_fca_headers)
)

print(
    "Valid FCA headers:",
    len(df_08d1_v4_fca_headers_valid)
)

print(
    "FCA security records extracted:",
    len(df_08d1_v4_fca_security_raw)
)

print(
    "FCA pilot evidence:",
    len(df_08d1_v4_fca_evidence)
)

print(
    "Reused B3 evidence:",
    len(df_08d1_v4_b3_evidence)
)

print(
    "V3 ticker conflict records:",
    len(v3_ticker_conflicts)
)

print(
    "V4 real conflict records:",
    len(df_08d1_v4_real_conflicts)
)

print(
    "Pilot securities:",
    pilot_total_v4
)

print(
    "V3 official identities:",
    mapped_v3
)

print(
    "V4 official identities:",
    mapped_v4
)

print(
    "Net identity improvement:",
    mapped_v4 - mapped_v3
)

print(
    "Unresolved pilot securities:",
    pilot_total_v4 - mapped_v4
)

print(

    "Pilot mapping coverage:",

    f"{mapped_v4 / pilot_total_v4:.2%}"

    if pilot_total_v4

    else "NOT_AVAILABLE"
)

print(
    "Capital composition archives:",
    composition_archives_loaded_v4
)

print(
    "Capital composition records:",
    len(df_08d1_v4_composition_raw)
)

print(
    "Reconciled composition candidates:",
    len(df_08d1_v4_composition_latest)
)

print(
    "Pilot capital available:",
    capital_v4
)

print(
    "Pilot treasury data available:",
    treasury_v4
)

print(
    "Pilot outstanding share candidates:",
    outstanding_v4
)

print(
    "Extraction errors:",
    len(df_08d1_v4_errors)
)

print(

    "Validation failures:",

    int(

        df_08d1_v4_validation[
            "FAILED"
        ].sum()
    )
)

print(

    "Validation checks not tested:",

    int(

        df_08d1_v4_validation[
            "STATUS"
        ].eq(
            "NOT_TESTED"
        ).sum()
    )
)

print(
    "Generated plots:",
    len(PLOTS_V4_08D1)
)

print(
    "Reports saved:",
    len(REPORTS_V4_08D1)
)

print(
    "Output files saved:",
    SAVE_OUTPUTS_08D1
)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_08D1:.2f}s"
)

print("FRE re-extracted: NO")

print("B3 queried again: NO")

print("Original V3 DataFrames overwritten: NO")

print("Raw ZIP storage: NO")

print("Synthetic data generated: NO")

print("Active 08D mapping overwritten: NO")

print("Verified outstanding shares: NO")

print("Market capitalization ready: NO")

print("Individual market WACC ready: NO")

print("Fair value per share ready: NO")

print("Historical identity verified: NO")

print("Point-in-time ready: NO")

print("Production ready: NO")

print("=" * 90)

if mapped_v4 < mapped_v3:

    print(
        "STATUS: MAPPING REGRESSION - REVIEW REQUIRED"
    )

elif mapped_v4 < pilot_total_v4:

    print(
        "STATUS: PARTIAL SECURITY MASTER INTEGRATION"
    )

else:

    print(
        "STATUS: PILOT IDENTITY MAPPING COMPLETE - "
        "SHARE GOVERNANCE PENDING"
    )

print("=" * 90)