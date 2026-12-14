# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 08:34:05 2026

@author: maxin
"""

"""
============================================================
PROJECT: FP&A LIVE MARKET - CVM BRAZIL
SCRIPT: 01 - CVM DATA EXTRACTION

DATA SOURCE:
    Brazilian Securities and Exchange Commission (CVM)

PURPOSE:
    Extract official corporate registration and financial
    statements directly from CVM Open Data.

METHODOLOGY:
    - Real historical data
    - Automated HTTP requests
    - In-memory ZIP processing
    - No synthetic datasets
    - No raw financial files stored locally
============================================================
"""

import io
import gc
import time
import zipfile
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datetime import datetime
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==========================================================
# 01. PROJECT CONFIGURATION
# ==========================================================

PROJECT_NAME = "FP&A Live Market - CVM Brazil"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PLOTS_DIR = PROJECT_ROOT / "OUTPUT" / "PLOTS"
REPORTS_DIR = PROJECT_ROOT / "OUTPUT" / "REPORTS"

START_YEAR = 2021
END_YEAR = datetime.now().year

# Initial pilot: validate one year before full extraction.
PILOT_MODE = True

PILOT_YEAR = END_YEAR - 1

REQUEST_TIMEOUT = (15, 120)

MAX_DOWNLOAD_MB = 250

SHOW_PLOTS = True
SAVE_PLOTS = True

for directory in [PLOTS_DIR, REPORTS_DIR]:

    if not directory.is_dir():

        raise FileNotFoundError(
            f"Project directory not found: {directory}"
        )


# ==========================================================
# 02. CVM OFFICIAL DATA SOURCES
# ==========================================================

CVM_BASE_URL = (
    "https://dados.cvm.gov.br/dados/CIA_ABERTA"
)

CVM_REGISTRY_URL = (
    f"{CVM_BASE_URL}/CAD/DADOS/cad_cia_aberta.csv"
)

CVM_DFP_URL = (
    f"{CVM_BASE_URL}/DOC/DFP/DADOS"
)

CVM_ITR_URL = (
    f"{CVM_BASE_URL}/DOC/ITR/DADOS"
)


# ==========================================================
# 03. HTTP SESSION AND RETRY CONFIGURATION
# ==========================================================

session = requests.Session()

retry_strategy = Retry(
    total=3,
    connect=3,
    read=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

adapter = HTTPAdapter(
    max_retries=retry_strategy
)

session.mount("https://", adapter)

session.headers.update({
    "User-Agent": (
        "FP&A-Live-Market-CVM-Brazil/1.0 "
        "Academic Financial Research"
    ),
    "Accept": "*/*"
})


# ==========================================================
# 04. EXECUTION HEADER
# ==========================================================

print("=" * 90)
print(PROJECT_NAME.upper())
print("SCRIPT 01 - CVM DATA EXTRACTION")
print("=" * 90)

print(f"Execution date : {datetime.now():%Y-%m-%d %H:%M:%S}")
print(f"Start year     : {START_YEAR}")
print(f"End year       : {END_YEAR}")
print(f"Pilot mode     : {PILOT_MODE}")
print(f"Project root   : {PROJECT_ROOT}")
print(f"Plots path     : {PLOTS_DIR}")

if PILOT_MODE:

    YEARS = [PILOT_YEAR]

else:

    YEARS = list(
        range(START_YEAR, END_YEAR + 1)
    )

print(f"Selected years : {YEARS}")


# ==========================================================
# 05. DOWNLOAD FUNCTION - IN MEMORY
# ==========================================================

def download_data(url):

    print(f"\nRequesting: {url}")

    max_bytes = MAX_DOWNLOAD_MB * 1024 * 1024

    buffer = io.BytesIO()

    with session.get(
        url,
        timeout=REQUEST_TIMEOUT,
        stream=True
    ) as response:

        response.raise_for_status()

        content_length = response.headers.get(
            "Content-Length"
        )

        if content_length:

            if int(content_length) > max_bytes:

                raise ValueError(
                    "Download exceeds configured size limit."
                )

        downloaded = 0

        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):

            if chunk:

                downloaded += len(chunk)

                if downloaded > max_bytes:

                    raise ValueError(
                        "Download exceeded memory limit."
                    )

                buffer.write(chunk)

    size_mb = downloaded / (1024 ** 2)

    print("HTTP request completed.")
    print(f"Downloaded size: {size_mb:.2f} MB")

    buffer.seek(0)

    return buffer


# ==========================================================
# 06. CORPORATE REGISTRY EXTRACTION
# ==========================================================

def extract_company_registry():

    print("\n" + "=" * 90)
    print("CVM CORPORATE REGISTRY")
    print("=" * 90)

    content = download_data(
        CVM_REGISTRY_URL
    )

    try:

        registry = pd.read_csv(
            content,
            sep=";",
            encoding="latin1",
            dtype=str,
            low_memory=False
        )

    finally:

        content.close()

    registry.columns = (
        registry.columns
        .str.strip()
        .str.upper()
    )

    required_columns = [
        "CD_CVM",
        "CNPJ_CIA",
        "DENOM_SOCIAL"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in registry.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing registry columns: {missing_columns}"
        )

    print(f"Registry rows    : {len(registry):,}")
    print(f"Registry columns : {len(registry.columns)}")

    print("\nAVAILABLE REGISTRY COLUMNS:")

    for column in registry.columns:

        print(f" - {column}")

    return registry


# ==========================================================
# 07. COMPANY REGISTRY VALIDATION
# ==========================================================

def validate_company_registry(registry):

    print("\n" + "=" * 90)
    print("CORPORATE REGISTRY VALIDATION")
    print("=" * 90)

    print(f"Total records: {len(registry):,}")

    print(
        "Unique CVM codes:",
        registry["CD_CVM"].nunique()
    )

    print(
        "Unique CNPJ:",
        registry["CNPJ_CIA"].nunique()
    )

    print(
        "Missing CVM codes:",
        registry["CD_CVM"].isna().sum()
    )

    print(
        "Missing CNPJ:",
        registry["CNPJ_CIA"].isna().sum()
    )

    print(
        "Duplicate complete rows:",
        registry.duplicated().sum()
    )

    if "SIT" in registry.columns:

        print("\nREGISTRATION STATUS:")

        print(
            registry["SIT"]
            .value_counts(dropna=False)
            .to_string()
        )

    if "SETOR_ATIV" in registry.columns:

        print("\nSECTOR DISTRIBUTION:")

        print(
            registry["SETOR_ATIV"]
            .value_counts()
            .head(20)
            .to_string()
        )

    selected_columns = [
        "CD_CVM",
        "CNPJ_CIA",
        "DENOM_SOCIAL",
        "DENOM_COMERC",
        "SIT",
        "SETOR_ATIV"
    ]

    available_columns = [
        column
        for column in selected_columns
        if column in registry.columns
    ]

    print("\nCORPORATE REGISTRY SAMPLE:")

    print(
        registry[available_columns]
        .head(10)
        .to_string(index=False)
    )


# ==========================================================
# 08. FINANCIAL STATEMENT CONFIGURATION
# ==========================================================

# BPA: Balance Sheet - Assets
# BPP: Balance Sheet - Liabilities and Equity
# DRE: Income Statement
# DFC_MI: Cash Flow - Indirect Method
# DFC_MD: Cash Flow - Direct Method

STATEMENTS = [
    "BPA",
    "BPP",
    "DRE",
    "DFC_MI",
    "DFC_MD"
]

# Consolidated statements are prioritized.
STATEMENT_SCOPE = "con"


# ==========================================================
# 09. FINANCIAL STATEMENTS EXTRACTION
# ==========================================================

def extract_financial_statements(
    document_type,
    year
):

    document_type = document_type.upper()

    if document_type not in ["DFP", "ITR"]:

        raise ValueError(
            "Document type must be DFP or ITR."
        )

    document_lower = document_type.lower()

    base_url = (
        CVM_DFP_URL
        if document_type == "DFP"
        else CVM_ITR_URL
    )

    url = (
        f"{base_url}/"
        f"{document_lower}_cia_aberta_{year}.zip"
    )

    print("\n" + "=" * 90)
    print(f"EXTRACTING {document_type} - {year}")
    print("=" * 90)

    buffer = download_data(url)

    extracted = {}

    try:

        with zipfile.ZipFile(buffer) as archive:

            archive_files = archive.namelist()

            file_map = {
                Path(name).name.lower(): name
                for name in archive_files
            }

            print(
                f"Files inside ZIP: {len(archive_files)}"
            )

            for statement in STATEMENTS:

                expected_file = (
                    f"{document_lower}_cia_aberta_"
                    f"{statement}_{STATEMENT_SCOPE}_"
                    f"{year}.csv"
                )

                member = file_map.get(
                    expected_file.lower()
                )

                if member is None:

                    print(
                        f"[NOT AVAILABLE] {expected_file}"
                    )

                    continue

                print(
                    f"\nReading: {expected_file}"
                )

                with archive.open(member) as file:

                    df = pd.read_csv(
                        file,
                        sep=";",
                        encoding="latin1",
                        dtype={
                            "CNPJ_CIA": str,
                            "CD_CVM": str,
                            "CD_CONTA": str
                        },
                        low_memory=False
                    )

                required = [
                    "CNPJ_CIA",
                    "CD_CVM",
                    "DT_REFER",
                    "CD_CONTA",
                    "VL_CONTA"
                ]

                missing = [
                    column
                    for column in required
                    if column not in df.columns
                ]

                if missing:

                    raise ValueError(
                        f"{statement}: missing columns "
                        f"{missing}"
                    )

                df["SOURCE_DOCUMENT"] = document_type
                df["SOURCE_YEAR"] = year
                df["STATEMENT_TYPE"] = statement
                df["STATEMENT_SCOPE"] = STATEMENT_SCOPE

                extracted[statement] = df

                memory_mb = (
                    df.memory_usage(deep=True).sum()
                    / (1024 ** 2)
                )

                print(f"Rows   : {len(df):,}")
                print(f"Columns: {len(df.columns)}")
                print(f"RAM    : {memory_mb:.2f} MB")

    finally:

        buffer.close()

    return extracted


# ==========================================================
# 10. FINANCIAL DATA VALIDATION
# ==========================================================

def validate_financial_data(
    financial_data,
    document_type,
    year
):

    validation_records = []

    for statement, df in financial_data.items():

        reference_dates = pd.to_datetime(
            df["DT_REFER"],
            errors="coerce"
        )

        account_values = pd.to_numeric(
            df["VL_CONTA"],
            errors="coerce"
        )

        validation_records.append({

            "DOCUMENT": document_type,

            "YEAR": year,

            "STATEMENT": statement,

            "ROWS": len(df),

            "COMPANIES": df["CD_CVM"].nunique(),

            "MISSING_COMPANY_CODES":
                int(df["CD_CVM"].isna().sum()),

            "INVALID_REFERENCE_DATES":
                int(reference_dates.isna().sum()),

            "MISSING_OR_INVALID_VALUES":
                int(account_values.isna().sum()),

            "DUPLICATE_COMPLETE_ROWS":
                int(df.duplicated().sum()),

            "MEMORY_MB": round(
                df.memory_usage(deep=True).sum()
                / (1024 ** 2),
                2
            )

        })

    return validation_records


# ==========================================================
# 11. GRAPHICS CONFIGURATION
# ==========================================================

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams.update({
    "figure.figsize": (13, 7),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12
})


def finalize_plot(fig, filename):

    fig.tight_layout()

    if SAVE_PLOTS:

        output_path = PLOTS_DIR / filename

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"\nPlot saved: {output_path}")

    if SHOW_PLOTS:

        plt.show()

    plt.close(fig)


# ==========================================================
# 12. PLOT 01 - REGISTERED COMPANIES BY SECTOR
# ==========================================================

def plot_sector_distribution(registry):

    if "SETOR_ATIV" not in registry.columns:

        print("Sector column not available.")

        return

    sector_counts = (
        registry["SETOR_ATIV"]
        .dropna()
        .value_counts()
        .head(15)
        .sort_values()
    )

    if sector_counts.empty:

        return

    fig, ax = plt.subplots()

    sector_counts.plot(
        kind="barh",
        ax=ax,
        color="#176B87"
    )

    ax.set_title(
        "CVM Corporate Registry - Sector Distribution"
    )

    ax.set_xlabel(
        "Number of Registration Records"
    )

    ax.set_ylabel("Economic Sector")

    finalize_plot(
        fig,
        "01_cvm_sector_distribution.png"
    )


# ==========================================================
# 13. PLOT 02 - REGISTRATION STATUS
# ==========================================================

def plot_registration_status(registry):

    if "SIT" not in registry.columns:

        return

    status_counts = (
        registry["SIT"]
        .dropna()
        .value_counts()
    )

    if status_counts.empty:

        return

    fig, ax = plt.subplots()

    status_counts.plot(
        kind="bar",
        ax=ax,
        color="#24527A"
    )

    ax.set_title(
        "CVM Corporate Registration Status"
    )

    ax.set_ylabel("Number of Registration Records")
    ax.set_xlabel("Registration Status")

    plt.xticks(
        rotation=35,
        ha="right"
    )

    finalize_plot(
        fig,
        "02_cvm_registration_status.png"
    )


# ==========================================================
# 14. PLOT 03 - FINANCIAL DATA COVERAGE
# ==========================================================

def plot_financial_coverage(summary):

    if summary.empty:

        return

    plot_data = summary.copy()

    plot_data["CATEGORY"] = (

        plot_data["DOCUMENT"]

        + " - "

        + plot_data["YEAR"].astype(str)

        + " - "

        + plot_data["STATEMENT"]

    )

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    sns.barplot(
        data=plot_data,
        x="ROWS",
        y="CATEGORY",
        hue="DOCUMENT",
        dodge=False,
        ax=ax
    )

    ax.set_title(
        "CVM Financial Statements - Data Coverage"
    )

    ax.set_xlabel("Number of Accounting Records")
    ax.set_ylabel("Financial Statement")

    finalize_plot(
        fig,
        "03_cvm_financial_data_coverage.png"
    )


# ==========================================================
# 15. MAIN EXECUTION
# ==========================================================

def main():

    start_time = time.perf_counter()

    registry = extract_company_registry()

    validate_company_registry(registry)

    plot_sector_distribution(registry)

    plot_registration_status(registry)

    validation_records = []

    extraction_errors = []

    financial_data = {}

    for year in YEARS:

        for document_type in ["DFP", "ITR"]:

            try:

                statements = (
                    extract_financial_statements(
                        document_type,
                        year
                    )
                )

                if not statements:

                    raise ValueError(
                        "No financial statements extracted."
                    )

                records = validate_financial_data(
                    statements,
                    document_type,
                    year
                )

                validation_records.extend(
                    records
                )

                if PILOT_MODE:

                    financial_data[
                        (document_type, year)
                    ] = statements

                else:

                    # Prevent accumulation of large
                    # historical datasets in RAM.
                    del statements

                    gc.collect()

            except Exception as error:

                extraction_errors.append({

                    "DOCUMENT": document_type,

                    "YEAR": year,

                    "ERROR": str(error)

                })

                print(
                    f"\n[EXTRACTION ERROR] "
                    f"{document_type} {year}: {error}"
                )

            time.sleep(1)

    summary = pd.DataFrame(
        validation_records
    )

    errors = pd.DataFrame(
        extraction_errors
    )

    print("\n" + "=" * 90)
    print("FINANCIAL DATA EXTRACTION SUMMARY")
    print("=" * 90)

    if not summary.empty:

        print(
            summary.to_string(index=False)
        )

        summary.to_csv(
            REPORTS_DIR / "01_cvm_extraction_summary.csv",
            index=False,
            encoding="utf-8-sig"
        )

        plot_financial_coverage(summary)

        print(
            f"\nTotal accounting records: "
            f"{summary['ROWS'].sum():,}"
        )

    else:

        print(
            "No financial statements available."
        )

    if not errors.empty:

        print("\nEXTRACTION ERRORS:")

        print(
            errors.to_string(index=False)
        )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 90)
    print("FINAL EXECUTION STATUS")
    print("=" * 90)

    print(
        f"Registry records : {len(registry):,}"
    )

    print(
        f"Datasets validated: {len(summary)}"
    )

    print(
        f"Extraction errors : {len(errors)}"
    )

    print(
        f"Execution time    : {elapsed:.2f} seconds"
    )

    print(
        "Raw financial files stored locally: NO"
    )

    if summary.empty:

        print("STATUS: FINANCIAL EXTRACTION FAILED")

    elif not errors.empty:

        print("STATUS: PARTIALLY COMPLETED")

    else:

        print("STATUS: COMPLETED")

    print("=" * 90)

    return (
        registry,
        financial_data,
        summary,
        errors
    )


# ==========================================================
# 16. RUN SCRIPT
# ==========================================================

if __name__ == "__main__":

    try:

        (
            df_cvm_registry,
            cvm_financial_data,
            df_extraction_summary,
            df_extraction_errors

        ) = main()

    finally:

        session.close()