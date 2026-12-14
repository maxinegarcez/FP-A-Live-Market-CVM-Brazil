# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 13:50:39 2026

@author: maxin
"""

"""
FP&A LIVE MARKET - CVM BRAZIL
08D1 V5.0 - SHARE CAPITAL RECONCILIATION

Official DFP / ITR document reconciliation
Issued and treasury share validation
Outstanding share calculation
Security master integration
Market capitalization eligibility
"""

import io
import re
import time
import zipfile

from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

from IPython import get_ipython


# ============================================================
# 01. CONFIGURATION
# ============================================================

START_TIME_V5 = time.perf_counter()

SAVE_OUTPUTS_08D1 = True

AS_OF_DATE_V5 = pd.Timestamp("2026-12-11")

PROJECT_ROOT_V5 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_V5 = PROJECT_ROOT_V5 / "OUTPUT" / "REPORTS"

PLOTS_DIR_V5 = PROJECT_ROOT_V5 / "OUTPUT" / "PLOTS"

CVM_BASE_V5 = "https://dados.cvm.gov.br/dados/CIA_ABERTA"

SOURCES_V5 = [
    ("DFP", 2025),
    ("ITR", 2026)
]

MAX_ARCHIVE_BYTES_V5 = 150 * 1024 * 1024

MAX_SHARE_AGE_V5 = 120

MAX_PRICE_AGE_V5 = 7

DPI_V5 = 300

COMPANY_KEYS_V5 = [
    "CNPJ_NORMALIZED",
    "CVM_CODE"
]

DOCUMENT_KEYS_V5 = [
    "CNPJ_NORMALIZED",
    "REFERENCE_DATE",
    "REPORT_VERSION",
    "DOCUMENT_TYPE"
]

ERRORS_V5 = []

VALIDATIONS_V5 = []

PLOTS_V5 = []

REPORTS_V5 = []


# ============================================================
# 02. FUNCTIONS
# ============================================================

def section_v5(title):

    print("\n" + "=" * 90)

    print(title)

    print("=" * 90)


def memory_v5(name):

    namespaces = [globals()]

    ip = get_ipython()

    if ip is not None:

        namespaces.append(ip.user_ns)

        if hasattr(ip, "user_global_ns"):

            namespaces.append(ip.user_global_ns)

    for namespace in namespaces:

        if name in namespace:

            value = namespace[name]

            if isinstance(value, pd.DataFrame):

                return value.copy(deep=True)

            return value

    raise NameError(
        f"Required memory source unavailable: {name}"
    )


def require_v5(df, columns, source):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise KeyError(
            f"{source}: missing columns {missing}"
        )


def cnpj_v5(value):

    if pd.isna(value):

        return pd.NA

    text = str(value).strip()

    if text.endswith(".0"):

        text = text[:-2]

    digits = re.sub(r"\D", "", text)

    return digits if len(digits) == 14 else pd.NA


def code_v5(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    return values.where(
        values.gt(0) & values.mod(1).eq(0)
    ).astype("Int64")


def date_v5(series):

    return pd.to_datetime(
        series,
        errors="coerce",
        format="mixed"
    ).dt.normalize()


def validation_v5(name, conditions):

    conditions = pd.Series(
        conditions,
        dtype="boolean"
    ).fillna(False)

    tested = len(conditions)

    passed = int(conditions.sum())

    failed = tested - passed

    VALIDATIONS_V5.append({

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


def finish_plot_v5(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_08D1:

        PLOTS_DIR_V5.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(

            PLOTS_DIR_V5
            / f"{number:03d}_{name}.png",

            dpi=DPI_V5,

            bbox_inches="tight"
        )

    PLOTS_V5.append(number)

    plt.show()

    plt.close(fig)


def save_report_v5(df, name):

    if not SAVE_OUTPUTS_08D1:

        return

    REPORTS_DIR_V5.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(

        REPORTS_DIR_V5 / name,

        index=False,

        encoding="utf-8-sig"
    )

    REPORTS_V5.append(name)


# ============================================================
# 03. EXECUTION HEADER
# ============================================================

section_v5(
    "SCRIPT 08D1 - VERSION 5.0"
)

print("Execution timestamp:", pd.Timestamp.now())

print("Reference date:", AS_OF_DATE_V5.date())

print("Save outputs:", SAVE_OUTPUTS_08D1)

print("V4 memory reuse: ENABLED")

print("FRE re-extraction: DISABLED")

print("FCA re-extraction: DISABLED")

print("B3 repeated queries: DISABLED")

print("Raw ZIP storage: DISABLED")


# ============================================================
# 04. LOAD VALIDATED MEMORY
# ============================================================

section_v5(
    "VALIDATED MEMORY SOURCES"
)

composition_v5 = memory_v5(
    "df_08d1_v4_composition_audit"
)

registry_v5 = memory_v5(
    "df_08d1_v4_registry"
)

pilot_v5 = memory_v5(
    "df_08d1_v4_integrated_master"
)

security_v5 = memory_v5(
    "df_08d1_v4_security_master"
)

fre_v5 = memory_v5(
    "df_08d1_v4_fre_share_panel"
)

coverage_v4 = memory_v5(
    "df_08d1_v4_coverage"
)

require_v5(

    composition_v5,

    DOCUMENT_KEYS_V5 + [

        "COMPOSITION_ISSUED_ON",

        "COMPOSITION_ISSUED_PN",

        "COMPOSITION_ISSUED_TOTAL",

        "TREASURY_ON",

        "TREASURY_PN",

        "TREASURY_TOTAL",

        "COMPOSITION_ARITHMETIC_VALID"
    ],

    "V4 composition audit"
)

require_v5(

    registry_v5,

    COMPANY_KEYS_V5,

    "V4 registry"
)

require_v5(

    pilot_v5,

    COMPANY_KEYS_V5 + [

        "TICKER",

        "OFFICIAL_MATCH",

        "MARKET_PRICE",

        "MARKET_PRICE_DATE"
    ],

    "V4 integrated master"
)

print("Composition records:", len(composition_v5))

print("Registry pairs:", len(registry_v5))

print("Pilot securities:", len(pilot_v5))

print("Official identities:", len(security_v5))

print("Preserved FRE records:", len(fre_v5))


# ============================================================
# 05. OFFICIAL DFP / ITR HEADER EXTRACTION
# ============================================================

section_v5(
    "OFFICIAL DFP / ITR DOCUMENT HEADERS"
)

header_frames_v5 = []

schema_inventory_v5 = []

session_v5 = requests.Session()

session_v5.headers.update({

    "User-Agent":
        "FP&A Market Intelligence Research"
})

for document_type, year in SOURCES_V5:

    document_lower = document_type.lower()

    archive_name = (
        f"{document_lower}_cia_aberta_{year}.zip"
    )

    member_name = (
        f"{document_lower}_cia_aberta_{year}.csv"
    )

    url = (

        CVM_BASE_V5

        + f"/DOC/{document_type}/DADOS/"

        + archive_name
    )

    try:

        with io.BytesIO() as buffer:

            with session_v5.get(

                url,

                stream=True,

                timeout=(10, 90)

            ) as response:

                response.raise_for_status()

                for chunk in response.iter_content(

                    chunk_size=1024 * 1024
                ):

                    if not chunk:

                        continue

                    buffer.write(chunk)

                    if buffer.tell() > MAX_ARCHIVE_BYTES_V5:

                        raise MemoryError(
                            "Archive exceeds configured limit"
                        )

            buffer.seek(0)

            with zipfile.ZipFile(buffer) as archive:

                matches = [

                    member

                    for member in archive.namelist()

                    if Path(member).name.lower()

                    == member_name.lower()
                ]

                if len(matches) != 1:

                    raise ValueError(

                        f"Expected one header member: "

                        f"{member_name}; found {matches}"
                    )

                raw = archive.read(matches[0])

                header = None

                for encoding in [

                    "utf-8-sig",

                    "cp1252",

                    "latin1"
                ]:

                    try:

                        header = pd.read_csv(

                            io.BytesIO(raw),

                            sep=";",

                            encoding=encoding,

                            dtype=str,

                            low_memory=False
                        )

                        break

                    except UnicodeError:

                        continue

                if header is None:

                    raise UnicodeError(
                        "Unable to decode document header"
                    )

                header.columns = (

                    header.columns

                    .str.strip()

                    .str.upper()
                )

                schema_inventory_v5.append({

                    "DOCUMENT_TYPE": document_type,

                    "YEAR": year,

                    "MEMBER": matches[0],

                    "ROWS": len(header),

                    "COLUMNS":
                        " | ".join(header.columns)
                })

                print(

                    matches[0],

                    header.shape,

                    encoding
                )

                require_v5(

                    header,

                    [

                        "CNPJ_CIA",

                        "DT_REFER",

                        "VERSAO",

                        "CD_CVM",

                        "DT_RECEB"
                    ],

                    member_name
                )

                header = header.rename(

                    columns={

                        "CNPJ_CIA":
                            "CNPJ_NORMALIZED",

                        "DT_REFER":
                            "REFERENCE_DATE",

                        "VERSAO":
                            "REPORT_VERSION",

                        "CD_CVM":
                            "CVM_CODE",

                        "DT_RECEB":
                            "RECEIPT_DATE",

                        "ID_DOC":
                            "DOCUMENT_ID",

                        "LINK_DOC":
                            "DOCUMENT_LINK"
                    }
                )

                for col in [

                    "DOCUMENT_ID",

                    "DOCUMENT_LINK"
                ]:

                    if col not in header.columns:

                        header[col] = pd.NA

                header["DOCUMENT_TYPE"] = document_type

                header["SOURCE_URL"] = url

                header_frames_v5.append(

                    header[

                        DOCUMENT_KEYS_V5 + [

                            "CVM_CODE",

                            "RECEIPT_DATE",

                            "DOCUMENT_ID",

                            "DOCUMENT_LINK",

                            "SOURCE_URL"
                        ]
                    ].copy()
                )

    except Exception as error:

        ERRORS_V5.append({

            "STAGE": "DOCUMENT_HEADER",

            "SOURCE": url,

            "ERROR": str(error)
        })

session_v5.close()

df_08d1_v5_header_schema = pd.DataFrame(
    schema_inventory_v5
)

df_08d1_v5_errors = pd.DataFrame(

    ERRORS_V5,

    columns=["STAGE", "SOURCE", "ERROR"]
)

if not header_frames_v5:

    print(df_08d1_v5_errors.to_string(index=False))

    raise RuntimeError(

        "No official headers recovered. "

        "Original V4 data remains unchanged."
    )

df_08d1_v5_headers_raw = pd.concat(

    header_frames_v5,

    ignore_index=True
)


# ============================================================
# 06. HEADER NORMALIZATION
# ============================================================

section_v5(
    "DOCUMENT HEADER NORMALIZATION"
)

headers_v5 = df_08d1_v5_headers_raw.copy()

headers_v5["CNPJ_NORMALIZED"] = (

    headers_v5["CNPJ_NORMALIZED"].map(cnpj_v5)
)

headers_v5["CVM_CODE"] = code_v5(

    headers_v5["CVM_CODE"]
)

headers_v5["REPORT_VERSION"] = code_v5(

    headers_v5["REPORT_VERSION"]
)

headers_v5["REFERENCE_DATE"] = date_v5(

    headers_v5["REFERENCE_DATE"]
)

headers_v5["RECEIPT_DATE"] = date_v5(

    headers_v5["RECEIPT_DATE"]
)

headers_v5 = headers_v5.dropna(

    subset=DOCUMENT_KEYS_V5 + [

        "CVM_CODE",

        "RECEIPT_DATE"
    ]
)

headers_v5 = headers_v5.loc[

    headers_v5["REFERENCE_DATE"].le(AS_OF_DATE_V5)

    &

    headers_v5["RECEIPT_DATE"].le(AS_OF_DATE_V5)

    &

    headers_v5["RECEIPT_DATE"].ge(

        headers_v5["REFERENCE_DATE"]
    )

].copy()

headers_v5 = headers_v5.drop_duplicates()

header_conflicts_v5 = headers_v5.duplicated(

    subset=DOCUMENT_KEYS_V5,

    keep=False
)

df_08d1_v5_header_conflicts = headers_v5.loc[

    header_conflicts_v5

].copy()

df_08d1_v5_headers = headers_v5.loc[

    ~header_conflicts_v5

].copy()

print("Extracted headers:", len(df_08d1_v5_headers_raw))

print("Valid headers:", len(df_08d1_v5_headers))

print("Header conflicts:", len(df_08d1_v5_header_conflicts))


# ============================================================
# 07. RELATIONAL INTEGRATION
# ============================================================

section_v5(
    "COMPOSITION DOCUMENT RECONCILIATION"
)

composition_v5["CNPJ_NORMALIZED"] = (

    composition_v5["CNPJ_NORMALIZED"].map(cnpj_v5)
)

composition_v5["REFERENCE_DATE"] = date_v5(

    composition_v5["REFERENCE_DATE"]
)

composition_v5["REPORT_VERSION"] = code_v5(

    composition_v5["REPORT_VERSION"]
)

composition_v5["DOCUMENT_TYPE"] = (

    composition_v5["DOCUMENT_TYPE"]

    .astype("string")

    .str.strip()

    .str.upper()
)

composition_v5 = composition_v5.drop(

    columns=[

        "CVM_CODE",

        "RECEIPT_DATE",

        "REGISTRY_PAIR_MATCH",

        "PUBLICATION_DATE_VERIFIED",

        "DOCUMENT_ID",

        "DOCUMENT_LINK"
    ],

    errors="ignore"
)

header_lookup_v5 = df_08d1_v5_headers.rename(

    columns={

        "SOURCE_URL":
            "HEADER_SOURCE_URL"
    }
)

df_08d1_v5_composition = composition_v5.merge(

    header_lookup_v5,

    on=DOCUMENT_KEYS_V5,

    how="left",

    validate="many_to_one"
)

df_08d1_v5_composition["DOCUMENT_MATCH"] = (

    df_08d1_v5_composition["CVM_CODE"].notna()

    &

    df_08d1_v5_composition["RECEIPT_DATE"].notna()
)

registry_lookup_v5 = registry_v5[

    COMPANY_KEYS_V5

].drop_duplicates().copy()

registry_lookup_v5["CNPJ_NORMALIZED"] = (

    registry_lookup_v5["CNPJ_NORMALIZED"].map(cnpj_v5)
)

registry_lookup_v5["CVM_CODE"] = code_v5(

    registry_lookup_v5["CVM_CODE"]
)

registry_lookup_v5 = registry_lookup_v5.dropna(

    subset=COMPANY_KEYS_V5

).drop_duplicates()

registry_lookup_v5["REGISTRY_PAIR_MATCH"] = True

df_08d1_v5_composition = (

    df_08d1_v5_composition.merge(

        registry_lookup_v5,

        on=COMPANY_KEYS_V5,

        how="left",

        validate="many_to_one"
    )
)

df_08d1_v5_composition["REGISTRY_PAIR_MATCH"] = (

    df_08d1_v5_composition["REGISTRY_PAIR_MATCH"]

    .eq(True)
)

df_08d1_v5_composition["PUBLICATION_DATE_VERIFIED"] = (

    df_08d1_v5_composition["RECEIPT_DATE"].notna()

    &

    df_08d1_v5_composition["RECEIPT_DATE"].le(

        AS_OF_DATE_V5
    )
)

print(

    "Document matches:",

    int(

        df_08d1_v5_composition["DOCUMENT_MATCH"].sum()
    )
)

print(

    "Registry matches:",

    int(

        df_08d1_v5_composition["REGISTRY_PAIR_MATCH"].sum()
    )
)

print(

    "Publication dates verified:",

    int(

        df_08d1_v5_composition[

            "PUBLICATION_DATE_VERIFIED"

        ].sum()
    )
)


# ============================================================
# 08. OUTSTANDING SHARE CALCULATION
# ============================================================

section_v5(
    "OUTSTANDING SHARE RECONCILIATION"
)

QUANTITY_COLUMNS_V5 = [

    "COMPOSITION_ISSUED_ON",

    "COMPOSITION_ISSUED_PN",

    "COMPOSITION_ISSUED_TOTAL",

    "TREASURY_ON",

    "TREASURY_PN",

    "TREASURY_TOTAL"
]

for column in QUANTITY_COLUMNS_V5:

    df_08d1_v5_composition[column] = pd.to_numeric(

        df_08d1_v5_composition[column],

        errors="coerce"
    )

for share_class in ["ON", "PN", "TOTAL"]:

    df_08d1_v5_composition[

        f"OUTSTANDING_{share_class}"

    ] = (

        df_08d1_v5_composition[

            f"COMPOSITION_ISSUED_{share_class}"
        ]

        -

        df_08d1_v5_composition[

            f"TREASURY_{share_class}"
        ]
    )

df_08d1_v5_composition["OUTSTANDING_ARITHMETIC_VALID"] = (

    (

        df_08d1_v5_composition["OUTSTANDING_ON"]

        +

        df_08d1_v5_composition["OUTSTANDING_PN"]

    ).eq(

        df_08d1_v5_composition["OUTSTANDING_TOTAL"]

    ).fillna(False)

    &

    df_08d1_v5_composition["OUTSTANDING_ON"].ge(0)

    &

    df_08d1_v5_composition["OUTSTANDING_PN"].ge(0)

    &

    df_08d1_v5_composition["OUTSTANDING_TOTAL"].gt(0)
)

df_08d1_v5_composition["RECONCILIATION_ELIGIBLE"] = (

    df_08d1_v5_composition["DOCUMENT_MATCH"]

    &

    df_08d1_v5_composition["REGISTRY_PAIR_MATCH"]

    &

    df_08d1_v5_composition["PUBLICATION_DATE_VERIFIED"]

    &

    df_08d1_v5_composition["COMPOSITION_ARITHMETIC_VALID"]

    &

    df_08d1_v5_composition["OUTSTANDING_ARITHMETIC_VALID"]

).fillna(False)

df_08d1_v5_rejected = df_08d1_v5_composition.loc[

    ~df_08d1_v5_composition["RECONCILIATION_ELIGIBLE"]

].copy()

df_08d1_v5_eligible = df_08d1_v5_composition.loc[

    df_08d1_v5_composition["RECONCILIATION_ELIGIBLE"]

].copy()

print("Eligible records:", len(df_08d1_v5_eligible))

print("Rejected records:", len(df_08d1_v5_rejected))


# ============================================================
# 09. LATEST VALID DOCUMENT PER ISSUER
# ============================================================

section_v5(
    "LATEST ISSUER SHARE STRUCTURE"
)

latest_v5 = df_08d1_v5_eligible.copy()

for column in [

    "REFERENCE_DATE",

    "REPORT_VERSION",

    "RECEIPT_DATE"
]:

    latest_values = latest_v5.groupby(

        COMPANY_KEYS_V5

    )[column].transform("max")

    latest_v5 = latest_v5.loc[

        latest_v5[column].eq(latest_values)

    ].copy()

latest_v5 = latest_v5.drop_duplicates(

    subset=COMPANY_KEYS_V5 + [

        "REFERENCE_DATE",

        "REPORT_VERSION",

        "RECEIPT_DATE"

    ] + QUANTITY_COLUMNS_V5
)

latest_conflicts_v5 = latest_v5.duplicated(

    subset=COMPANY_KEYS_V5,

    keep=False
)

df_08d1_v5_share_conflicts = latest_v5.loc[

    latest_conflicts_v5

].copy()

df_08d1_v5_share_structure = latest_v5.loc[

    ~latest_conflicts_v5

].copy()

df_08d1_v5_share_structure["SHARE_AGE_DAYS"] = (

    AS_OF_DATE_V5

    -

    df_08d1_v5_share_structure["REFERENCE_DATE"]

).dt.days

df_08d1_v5_share_structure["RECENT_SHARE_STRUCTURE"] = (

    df_08d1_v5_share_structure["SHARE_AGE_DAYS"]

    .between(0, MAX_SHARE_AGE_V5)
)

df_08d1_v5_share_structure["SINGLE_ISSUED_CLASS"] = (

    (

        df_08d1_v5_share_structure[

            "COMPOSITION_ISSUED_ON"

        ].gt(0)

        &

        df_08d1_v5_share_structure[

            "COMPOSITION_ISSUED_PN"

        ].eq(0)
    )

    |

    (

        df_08d1_v5_share_structure[

            "COMPOSITION_ISSUED_PN"

        ].gt(0)

        &

        df_08d1_v5_share_structure[

            "COMPOSITION_ISSUED_ON"

        ].eq(0)
    )
)

print(

    "Reconciled issuer structures:",

    len(df_08d1_v5_share_structure)
)

print(

    "Share structure conflicts:",

    len(df_08d1_v5_share_conflicts)
)


# ============================================================
# 10. FRE CROSS-SOURCE VALIDATION
# ============================================================

section_v5(
    "FRE CROSS-SOURCE VALIDATION"
)

fre_columns_v5 = COMPANY_KEYS_V5 + [

    "ISSUED_ON",

    "ISSUED_PN",

    "ISSUED_TOTAL"
]

require_v5(

    fre_v5,

    fre_columns_v5,

    "FRE share panel"
)

fre_lookup_v5 = fre_v5[fre_columns_v5].copy()

fre_lookup_v5["CNPJ_NORMALIZED"] = (

    fre_lookup_v5["CNPJ_NORMALIZED"].map(cnpj_v5)
)

fre_lookup_v5["CVM_CODE"] = code_v5(

    fre_lookup_v5["CVM_CODE"]
)

fre_lookup_v5 = fre_lookup_v5.dropna(

    subset=COMPANY_KEYS_V5

).drop_duplicates()

fre_conflicts_v5 = fre_lookup_v5.duplicated(

    subset=COMPANY_KEYS_V5,

    keep=False
)

df_08d1_v5_fre_conflicts = fre_lookup_v5.loc[

    fre_conflicts_v5

].copy()

fre_lookup_v5 = fre_lookup_v5.loc[

    ~fre_conflicts_v5

].copy()

fre_lookup_v5 = fre_lookup_v5.rename(

    columns={

        "ISSUED_ON": "FRE_ISSUED_ON",

        "ISSUED_PN": "FRE_ISSUED_PN",

        "ISSUED_TOTAL": "FRE_ISSUED_TOTAL"
    }
)

df_08d1_v5_share_structure = (

    df_08d1_v5_share_structure.merge(

        fre_lookup_v5,

        on=COMPANY_KEYS_V5,

        how="left",

        validate="one_to_one"
    )
)

for column in [

    "FRE_ISSUED_ON",

    "FRE_ISSUED_PN",

    "FRE_ISSUED_TOTAL"
]:

    df_08d1_v5_share_structure[column] = pd.to_numeric(

        df_08d1_v5_share_structure[column],

        errors="coerce"
    )

df_08d1_v5_share_structure["FRE_QUANTITIES_MATCH"] = (

    df_08d1_v5_share_structure["FRE_ISSUED_ON"].eq(

        df_08d1_v5_share_structure["COMPOSITION_ISSUED_ON"]
    )

    &

    df_08d1_v5_share_structure["FRE_ISSUED_PN"].eq(

        df_08d1_v5_share_structure["COMPOSITION_ISSUED_PN"]
    )

    &

    df_08d1_v5_share_structure["FRE_ISSUED_TOTAL"].eq(

        df_08d1_v5_share_structure["COMPOSITION_ISSUED_TOTAL"]
    )

).fillna(False)

# Cross-source equality is supporting evidence.
# It is not independent proof of reporting units
# or economic rights.

df_08d1_v5_share_structure[

    "SHARE_QUANTITY_UNIT_VERIFIED"

] = False

df_08d1_v5_share_structure[

    "SHARE_UNIT_STATUS"

] = np.where(

    df_08d1_v5_share_structure[

        "FRE_QUANTITIES_MATCH"

    ],

    "CROSS_SOURCE_QUANTITIES_MATCH",

    "UNIT_OR_REFERENCE_DATE_REVIEW_REQUIRED"
)

print(

    "FRE quantity matches:",

    int(

        df_08d1_v5_share_structure[

            "FRE_QUANTITIES_MATCH"

        ].sum()
    )
)


# ============================================================
# 11. PILOT SECURITY MASTER INTEGRATION
# ============================================================

section_v5(
    "PILOT SECURITY MASTER INTEGRATION"
)

pilot_columns_v5 = [

    "TICKER",

    "CNPJ_NORMALIZED",

    "CVM_CODE",

    "OFFICIAL_MATCH",

    "MARKET_PRICE",

    "MARKET_PRICE_DATE"
]

for optional_column in [

    "COMPANY",

    "SECTOR",

    "ISIN",

    "MAPPING_SOURCE",

    "EVIDENCE_SOURCES"
]:

    if optional_column in pilot_v5.columns:

        pilot_columns_v5.append(optional_column)

pilot_clean_v5 = pilot_v5[pilot_columns_v5].copy()

pilot_clean_v5["CNPJ_NORMALIZED"] = (

    pilot_clean_v5["CNPJ_NORMALIZED"].map(cnpj_v5)
)

pilot_clean_v5["CVM_CODE"] = code_v5(

    pilot_clean_v5["CVM_CODE"]
)

pilot_clean_v5["MARKET_PRICE_DATE"] = date_v5(

    pilot_clean_v5["MARKET_PRICE_DATE"]
)

pilot_clean_v5["MARKET_PRICE"] = pd.to_numeric(

    pilot_clean_v5["MARKET_PRICE"],

    errors="coerce"
)

share_columns_v5 = COMPANY_KEYS_V5 + [

    "REFERENCE_DATE",

    "RECEIPT_DATE",

    "COMPOSITION_ISSUED_ON",

    "COMPOSITION_ISSUED_PN",

    "COMPOSITION_ISSUED_TOTAL",

    "TREASURY_ON",

    "TREASURY_PN",

    "TREASURY_TOTAL",

    "OUTSTANDING_ON",

    "OUTSTANDING_PN",

    "OUTSTANDING_TOTAL",

    "SHARE_AGE_DAYS",

    "RECENT_SHARE_STRUCTURE",

    "SINGLE_ISSUED_CLASS",

    "FRE_QUANTITIES_MATCH",

    "SHARE_QUANTITY_UNIT_VERIFIED",

    "SHARE_UNIT_STATUS",

    "PUBLICATION_DATE_VERIFIED"
]

df_08d1_v5_integrated_master = pilot_clean_v5.merge(

    df_08d1_v5_share_structure[share_columns_v5],

    on=COMPANY_KEYS_V5,

    how="left",

    validate="many_to_one"
)

master_v5 = df_08d1_v5_integrated_master

master_v5["OUTSTANDING_AVAILABLE"] = (

    master_v5["OUTSTANDING_TOTAL"].gt(0).fillna(False)
)

master_v5["PRICE_AGE_DAYS"] = (

    AS_OF_DATE_V5

    -

    master_v5["MARKET_PRICE_DATE"]

).dt.days

master_v5["RECENT_PRICE"] = (

    master_v5["PRICE_AGE_DAYS"]

    .between(0, MAX_PRICE_AGE_V5)

    &

    master_v5["MARKET_PRICE"].gt(0)

).fillna(False)

master_v5["TICKER_SUFFIX"] = (

    master_v5["TICKER"]

    .astype("string")

    .str.replace(r"\.SA$", "", regex=True)

    .str.extract(r"(\d+)$", expand=False)
)

master_v5["TICKER_CLASS_CANDIDATE"] = np.select(

    [

        master_v5["TICKER_SUFFIX"]

        .eq("3").fillna(False).to_numpy(dtype=bool, na_value=False),

        master_v5["TICKER_SUFFIX"]

        .isin(["4", "5", "6", "7", "8"])

        .to_numpy(dtype=bool, na_value=False)
    ],

    [

        "ON",

        "PN"
    ],

    default="REVIEW"
)

master_v5["SINGLE_CLASS_TICKER_MATCH"] = (

    master_v5["SINGLE_ISSUED_CLASS"].eq(True)

    &

    (

        (

            master_v5["TICKER_CLASS_CANDIDATE"].eq("ON")

            &

            master_v5["COMPOSITION_ISSUED_ON"].gt(0)

            &

            master_v5["COMPOSITION_ISSUED_PN"].eq(0)
        )

        |

        (

            master_v5["TICKER_CLASS_CANDIDATE"].eq("PN")

            &

            master_v5["COMPOSITION_ISSUED_PN"].gt(0)

            &

            master_v5["COMPOSITION_ISSUED_ON"].eq(0)
        )
    )

).fillna(False)


# ============================================================
# 12. PRELIMINARY MARKET CAPITALIZATION
# ============================================================

section_v5(
    "MARKET CAPITALIZATION GOVERNANCE"
)

master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"] = (

    master_v5["OFFICIAL_MATCH"].eq(True)

    &

    master_v5["OUTSTANDING_AVAILABLE"]

    &

    master_v5["RECENT_PRICE"]

    &

    master_v5["RECENT_SHARE_STRUCTURE"].eq(True)

    &

    master_v5["SINGLE_CLASS_TICKER_MATCH"]

    &

    master_v5["FRE_QUANTITIES_MATCH"].eq(True)

    &

    master_v5["PUBLICATION_DATE_VERIFIED"].eq(True)

).fillna(False)

master_v5["MARKET_CAP_SCENARIO_BRL"] = (

    master_v5["MARKET_PRICE"]

    *

    master_v5["OUTSTANDING_TOTAL"]

).where(

    master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"]
)

master_v5["MARKET_CAPITALIZATION"] = np.nan

master_v5["MARKET_CAP_READY"] = False

master_v5["MARKET_WACC_READY"] = False

master_v5["FAIR_VALUE_READY"] = False

master_v5["POINT_IN_TIME_READY"] = False

master_v5["ML_READY"] = False

master_v5["MARKET_CAP_STATUS"] = np.select(

    [

        ~master_v5["OFFICIAL_MATCH"]

        .eq(True).to_numpy(dtype=bool, na_value=False),

        ~master_v5["OUTSTANDING_AVAILABLE"]

        .to_numpy(dtype=bool, na_value=False),

        ~master_v5["RECENT_PRICE"]

        .to_numpy(dtype=bool, na_value=False),

        ~master_v5["RECENT_SHARE_STRUCTURE"]

        .eq(True).to_numpy(dtype=bool, na_value=False),

        ~master_v5["SINGLE_CLASS_TICKER_MATCH"]

        .to_numpy(dtype=bool, na_value=False),

        ~master_v5["FRE_QUANTITIES_MATCH"]

        .eq(True).to_numpy(dtype=bool, na_value=False),

        master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"]

        .to_numpy(dtype=bool, na_value=False)
    ],

    [

        "ISSUER_MAPPING_PENDING",

        "OUTSTANDING_SHARES_PENDING",

        "MARKET_PRICE_PENDING",

        "STALE_SHARE_STRUCTURE",

        "SHARE_CLASS_REVIEW_REQUIRED",

        "FRE_QUANTITY_RECONCILIATION_PENDING",

        "PRELIMINARY_SINGLE_CLASS_SCENARIO"
    ],

    default="REVIEW_REQUIRED"
)

df_08d1_v5_integrated_master = master_v5.copy()

print(

    master_v5[

        [

            "TICKER",

            "CVM_CODE",

            "OUTSTANDING_ON",

            "OUTSTANDING_PN",

            "OUTSTANDING_TOTAL",

            "MARKET_PRICE",

            "MARKET_CAP_SCENARIO_BRL",

            "MARKET_CAP_STATUS"
        ]

    ].to_string(index=False)
)


# ============================================================
# 13. COVERAGE
# ============================================================

section_v5(
    "INTEGRATION COVERAGE"
)

pilot_total_v5 = len(master_v5)

mapped_v5 = int(

    master_v5["OFFICIAL_MATCH"].eq(True).sum()
)

outstanding_v5 = int(

    master_v5["OUTSTANDING_AVAILABLE"].sum()
)

scenario_cap_v5 = int(

    master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"].sum()
)

df_08d1_v5_coverage = pd.DataFrame({

    "COMPONENT": [

        "Pilot securities",

        "Official issuer identities",

        "Composition records",

        "Document matches",

        "Registry matches",

        "Verified publication dates",

        "Eligible composition records",

        "Reconciled issuer share structures",

        "Pilot outstanding shares available",

        "Pilot market cap scenarios",

        "Verified market capitalization",

        "Individual market WACC ready",

        "Fair value ready"
    ],

    "RECORDS": [

        pilot_total_v5,

        mapped_v5,

        len(df_08d1_v5_composition),

        int(

            df_08d1_v5_composition["DOCUMENT_MATCH"].sum()
        ),

        int(

            df_08d1_v5_composition["REGISTRY_PAIR_MATCH"].sum()
        ),

        int(

            df_08d1_v5_composition[

                "PUBLICATION_DATE_VERIFIED"

            ].sum()
        ),

        len(df_08d1_v5_eligible),

        len(df_08d1_v5_share_structure),

        outstanding_v5,

        scenario_cap_v5,

        0,

        0,

        0
    ]
})

print(df_08d1_v5_coverage.to_string(index=False))


# ============================================================
# 14. VALIDATION
# ============================================================

section_v5(
    "DATA INTEGRITY VALIDATION"
)

validation_v5(

    "Pilot universe preserved",

    [len(master_v5) == len(pilot_v5)]
)

validation_v5(

    "Official identity coverage preserved",

    [

        mapped_v5

        ==

        int(pilot_v5["OFFICIAL_MATCH"].eq(True).sum())
    ]
)

validation_v5(

    "Composition population preserved",

    [

        len(df_08d1_v5_composition)

        ==

        len(composition_v5)
    ]
)

validation_v5(

    "Unique issuer share structure",

    [

        not df_08d1_v5_share_structure

        .duplicated(subset=COMPANY_KEYS_V5).any()
    ]
)

validation_v5(

    "Official registry pair verified",

    df_08d1_v5_share_structure["REGISTRY_PAIR_MATCH"]
)

validation_v5(

    "Publication date verified",

    df_08d1_v5_share_structure["PUBLICATION_DATE_VERIFIED"]
)

validation_v5(

    "Outstanding shares arithmetic",

    df_08d1_v5_share_structure[

        "OUTSTANDING_ARITHMETIC_VALID"
    ]
)

validation_v5(

    "Outstanding shares positive",

    df_08d1_v5_share_structure["OUTSTANDING_TOTAL"].gt(0)
)

validation_v5(

    "Outstanding shares within issued capital",

    df_08d1_v5_share_structure["OUTSTANDING_TOTAL"].le(

        df_08d1_v5_share_structure[

            "COMPOSITION_ISSUED_TOTAL"
        ]
    )
)

validation_v5(

    "Market cap scenarios positive",

    master_v5.loc[

        master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"],

        "MARKET_CAP_SCENARIO_BRL"

    ].gt(0)
)

validation_v5(

    "Ineligible market cap scenarios blocked",

    master_v5.loc[

        ~master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"],

        "MARKET_CAP_SCENARIO_BRL"

    ].isna()
)

validation_v5(

    "Unverified definitive market cap blocked",

    master_v5["MARKET_CAPITALIZATION"].isna()
)

validation_v5(

    "Unverified WACC blocked",

    master_v5["MARKET_WACC_READY"].eq(False)
)

validation_v5(

    "Unverified fair value blocked",

    master_v5["FAIR_VALUE_READY"].eq(False)
)

df_08d1_v5_validation = pd.DataFrame(

    VALIDATIONS_V5
)

print(

    df_08d1_v5_validation.to_string(index=False)
)


# ============================================================
# 15. PLOT 247 - COMPOSITION RECONCILIATION
# ============================================================

stages_v5 = pd.Series({

    "Extracted":

        len(df_08d1_v5_composition),

    "Document matched":

        int(

            df_08d1_v5_composition["DOCUMENT_MATCH"].sum()
        ),

    "Registry matched":

        int(

            df_08d1_v5_composition["REGISTRY_PAIR_MATCH"].sum()
        ),

    "Eligible":

        len(df_08d1_v5_eligible),

    "Latest issuer records":

        len(df_08d1_v5_share_structure)
})

fig, ax = plt.subplots(figsize=(11, 6))

stages_v5.plot(kind="bar", ax=ax)

ax.set_title(
    "Official Share Capital Reconciliation"
)

ax.set_ylabel("Records")

ax.tick_params(axis="x", rotation=20)

ax.grid(axis="y", alpha=0.25)

for i, value in enumerate(stages_v5):

    ax.text(

        i,

        value,

        f"{value:,}",

        ha="center",

        va="bottom"
    )

finish_plot_v5(

    fig,

    247,

    "share_capital_reconciliation"
)


# ============================================================
# 16. PLOT 248 - PILOT READINESS
# ============================================================

readiness_v5 = pd.DataFrame({

    "Official identity":

        master_v5["OFFICIAL_MATCH"].eq(True)

        .fillna(False).astype(int).to_numpy(),

    "Outstanding shares":

        master_v5["OUTSTANDING_AVAILABLE"]

        .fillna(False).astype(int).to_numpy(),

    "Recent shares":

        master_v5["RECENT_SHARE_STRUCTURE"].eq(True)

        .fillna(False).astype(int).to_numpy(),

    "Recent price":

        master_v5["RECENT_PRICE"]

        .fillna(False).astype(int).to_numpy(),

    "FRE match":

        master_v5["FRE_QUANTITIES_MATCH"].eq(True)

        .fillna(False).astype(int).to_numpy(),

    "Market cap scenario":

        master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"]

        .fillna(False).astype(int).to_numpy()
})

readiness_v5.index = master_v5["TICKER"]

fig, ax = plt.subplots(figsize=(14, 10))

ax.imshow(

    readiness_v5.to_numpy(),

    aspect="auto",

    cmap="RdYlGn",

    vmin=0,

    vmax=1
)

ax.set_xticks(range(len(readiness_v5.columns)))

ax.set_xticklabels(

    readiness_v5.columns,

    rotation=20,

    ha="right"
)

ax.set_yticks(range(len(readiness_v5)))

ax.set_yticklabels(readiness_v5.index)

for row in range(len(readiness_v5)):

    for col in range(len(readiness_v5.columns)):

        ax.text(

            col,

            row,

            "OK"

            if readiness_v5.iloc[row, col]

            else "PENDING",

            ha="center",

            va="center",

            fontsize=8
        )

ax.set_title(
    "Pilot Security Master - Share Capital Readiness"
)

finish_plot_v5(

    fig,

    248,

    "pilot_share_capital_readiness"
)


# ============================================================
# 17. PLOT 249 - TREASURY SHARE RATIOS
# ============================================================

treasury_plot_v5 = master_v5.loc[

    master_v5["OUTSTANDING_AVAILABLE"]

].copy()

if not treasury_plot_v5.empty:

    treasury_plot_v5["TREASURY_RATIO_PCT"] = (

        100

        *

        treasury_plot_v5["TREASURY_TOTAL"]

        /

        treasury_plot_v5["COMPOSITION_ISSUED_TOTAL"]
    )

    treasury_plot_v5 = treasury_plot_v5.sort_values(

        "TREASURY_RATIO_PCT"
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(

        treasury_plot_v5["TICKER"],

        treasury_plot_v5["TREASURY_RATIO_PCT"]
    )

    ax.set_title(
        "Treasury Shares as Percentage of Issued Capital"
    )

    ax.set_xlabel("Treasury shares (%)")

    ax.grid(axis="x", alpha=0.25)

    finish_plot_v5(

        fig,

        249,

        "treasury_share_ratios"
    )


# ============================================================
# 18. PLOT 250 - OUTSTANDING SHARE CLASSES
# ============================================================

share_plot_v5 = master_v5.loc[

    master_v5["OUTSTANDING_AVAILABLE"]

].copy()

if not share_plot_v5.empty:

    share_plot_v5["ON_PCT"] = (

        100

        *

        share_plot_v5["OUTSTANDING_ON"]

        /

        share_plot_v5["OUTSTANDING_TOTAL"]
    )

    share_plot_v5["PN_PCT"] = (

        100

        *

        share_plot_v5["OUTSTANDING_PN"]

        /

        share_plot_v5["OUTSTANDING_TOTAL"]
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(

        share_plot_v5["TICKER"],

        share_plot_v5["ON_PCT"],

        label="Ordinary shares"
    )

    ax.barh(

        share_plot_v5["TICKER"],

        share_plot_v5["PN_PCT"],

        left=share_plot_v5["ON_PCT"],

        label="Preferred shares"
    )

    ax.set_title(
        "Outstanding Share Class Composition"
    )

    ax.set_xlabel("Share composition (%)")

    ax.legend()

    finish_plot_v5(

        fig,

        250,

        "outstanding_share_class_composition"
    )


# ============================================================
# 19. PLOT 251 - MARKET CAP SCENARIOS
# ============================================================

cap_plot_v5 = master_v5.loc[

    master_v5["MARKET_CAP_SCENARIO_ELIGIBLE"]

].copy()

if not cap_plot_v5.empty:

    cap_plot_v5 = cap_plot_v5.sort_values(

        "MARKET_CAP_SCENARIO_BRL"
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(

        cap_plot_v5["TICKER"],

        cap_plot_v5["MARKET_CAP_SCENARIO_BRL"] / 1e9
    )

    ax.set_title(

        "Preliminary Single-Class Market Capitalization"

        "\nScenario - Not Independently Verified"
    )

    ax.set_xlabel("BRL billion")

    ax.grid(axis="x", alpha=0.25)

    finish_plot_v5(

        fig,

        251,

        "preliminary_market_cap_scenarios"
    )


# ============================================================
# 20. REPORTS
# ============================================================

REPORT_DATAFRAMES_V5 = {

    "08D1_V5_header_schema.csv":

        df_08d1_v5_header_schema,

    "08D1_V5_headers.csv":

        df_08d1_v5_headers,

    "08D1_V5_header_conflicts.csv":

        df_08d1_v5_header_conflicts,

    "08D1_V5_composition.csv":

        df_08d1_v5_composition,

    "08D1_V5_rejected.csv":

        df_08d1_v5_rejected,

    "08D1_V5_eligible.csv":

        df_08d1_v5_eligible,

    "08D1_V5_share_conflicts.csv":

        df_08d1_v5_share_conflicts,

    "08D1_V5_fre_conflicts.csv":

        df_08d1_v5_fre_conflicts,

    "08D1_V5_share_structure.csv":

        df_08d1_v5_share_structure,

    "08D1_V5_integrated_master.csv":

        df_08d1_v5_integrated_master,

    "08D1_V5_coverage.csv":

        df_08d1_v5_coverage,

    "08D1_V5_validation.csv":

        df_08d1_v5_validation,

    "08D1_V5_errors.csv":

        df_08d1_v5_errors
}

for filename, dataframe in REPORT_DATAFRAMES_V5.items():

    save_report_v5(dataframe, filename)


# ============================================================
# 21. EXPORT TO SPYDER
# ============================================================

ip_v5 = get_ipython()

if ip_v5 is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_08d1_v5_")

            and

            isinstance(value, pd.DataFrame)
        ):

            ip_v5.user_ns[name] = value


# ============================================================
# 22. FINAL STATUS
# ============================================================

section_v5(
    "FINAL EXECUTION STATUS - 08D1 V5.0"
)

print("Pilot securities:", pilot_total_v5)

print("Official issuer identities:", mapped_v5)

print("Composition records:", len(df_08d1_v5_composition))

print("Official headers:", len(df_08d1_v5_headers))

print(

    "Document matches:",

    int(

        df_08d1_v5_composition["DOCUMENT_MATCH"].sum()
    )
)

print(

    "Registry matches:",

    int(

        df_08d1_v5_composition["REGISTRY_PAIR_MATCH"].sum()
    )
)

print(

    "Verified publication dates:",

    int(

        df_08d1_v5_composition[

            "PUBLICATION_DATE_VERIFIED"

        ].sum()
    )
)

print(

    "Eligible composition records:",

    len(df_08d1_v5_eligible)
)

print(

    "Reconciled issuer share structures:",

    len(df_08d1_v5_share_structure)
)

print(

    "Pilot outstanding shares available:",

    outstanding_v5
)

print(

    "Pilot market cap scenarios:",

    scenario_cap_v5
)

print(

    "Extraction errors:",

    len(df_08d1_v5_errors)
)

print(

    "Validation failures:",

    int(df_08d1_v5_validation["FAILED"].sum())
)

print(

    "Validation checks not tested:",

    int(

        df_08d1_v5_validation["STATUS"]

        .eq("NOT_TESTED").sum()
    )
)

print("Generated plots:", len(PLOTS_V5))

print("Reports saved:", len(REPORTS_V5))

print("Output files saved:", SAVE_OUTPUTS_08D1)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_V5:.2f}s"
)

print("FRE re-extracted: NO")

print("FCA re-extracted: NO")

print("B3 queried again: NO")

print("Original V4 DataFrames overwritten: NO")

print("Raw ZIP storage: NO")

print("Synthetic data generated: NO")

print("Definitive market cap verified: NO")

print("Market WACC ready: NO")

print("Fair value ready: NO")

print("Production ready: NO")

if not df_08d1_v5_errors.empty:

    section_v5("EXTRACTION ERRORS")

    print(df_08d1_v5_errors.to_string(index=False))

print("=" * 90)