# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 16:15:02 2026

@author: maxin
"""


"""
===============================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 15B - INVESTOR RELATIONS & LIVE FUNDAMENTAL DATA ACQUISITION
===============================================================================
"""

import io
import re
import time
import zipfile
import unicodedata
import importlib.util

from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin, urlparse
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

from IPython import get_ipython
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# =============================================================================
# 01. CONFIGURATION
# =============================================================================

START_TIME_15B = time.time()

SAVE_OUTPUTS_15B = True
SHOW_PLOTS_15B = True

ENABLE_CVM_REFRESH_15B = True
ENABLE_RI_DISCOVERY_15B = True
ENABLE_RI_EXCEL_EXTRACTION_15B = True

ALLOW_SYNTHETIC_DATA_15B = False
ALLOW_DEPENDENCY_INSTALLATION_15B = False

MAX_RI_PAGES_15B = 6
MAX_EXCEL_DOCUMENTS_15B = 3
MAX_DOWNLOAD_BYTES_15B = 250 * 1024 * 1024

TIMEOUT_15B = (10, 90)

AS_OF_DATE_15B = (
    pd.Timestamp.today().normalize()
    - pd.offsets.BDay(1)
)

CURRENT_YEAR_15B = AS_OF_DATE_15B.year
PRIOR_YEAR_15B = CURRENT_YEAR_15B - 1

PROJECT_ROOT_15B = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_15B = PROJECT_ROOT_15B / "OUTPUT" / "REPORTS"
PLOTS_DIR_15B = PROJECT_ROOT_15B / "OUTPUT" / "PLOTS"

REPORTS_DIR_15B.mkdir(parents=True, exist_ok=True)
PLOTS_DIR_15B.mkdir(parents=True, exist_ok=True)

CVM_ROOT_15B = (
    "https://dados.cvm.gov.br/dados/CIA_ABERTA"
)

BANKS_15B = {
    "ITUB3.SA",
    "BBAS3.SA",
    "BBDC3.SA"
}

RI_URLS_15B = {

    "PETR3.SA": "https://www.investidorpetrobras.com.br/",
    "PRIO3.SA": "https://ri.prio3.com.br/",
    "VALE3.SA": "https://vale.com/",
    "GGBR3.SA": "https://ri.gerdau.com/",
    "ITUB3.SA": "https://www.itau.com.br/relacoes-com-investidores/",
    "BBAS3.SA": "https://ri.bb.com.br/",
    "BBDC3.SA": "https://www.bradescori.com.br/",
    "VIVT3.SA": "https://ri.telefonica.com.br/",
    "TIMS3.SA": "https://ri.tim.com.br/",
    "WEGE3.SA": "https://ri.weg.net/",
    "TOTS3.SA": "https://ri.totvs.com/",
    "LWSA3.SA": "https://ri.lwsa.tech/",
    "POSI3.SA": "https://ri.positivotecnologia.com.br/",
    "INTB3.SA": "https://ri.intelbras.com.br/",
    "TUPY3.SA": "https://ri.tupy.com.br/",
    "RAPT3.SA": "https://ri.randoncorp.com/",
    "MYPK3.SA": "https://ri.iochpe.com.br/",
    "B3SA3.SA": "https://ri.b3.com.br/",
    "RENT3.SA": "https://ri.localiza.com/",
    "POMO3.SA": "https://ri.marcopolo.com.br/"

}

errors_15B = []
warnings_15B = []
source_audit_15B = []
ri_documents_15B = []
ri_metrics_15B = []
account_audit_15B = []
validation_15B = []
saved_reports_15B = []
generated_plots_15B = []

print("=" * 100)
print("SCRIPT 15B - LIVE FUNDAMENTAL DATA ACQUISITION")
print("=" * 100)
print("Reference date:", AS_OF_DATE_15B.date())
print("Save outputs:", SAVE_OUTPUTS_15B)


# =============================================================================
# 02. MEMORY AND ENVIRONMENT VALIDATION
# =============================================================================

shell_15B = get_ipython()

namespace_15B = dict(globals())

if shell_15B is not None:

    namespace_15B.update(shell_15B.user_ns)

required_15B = [

    "df_15a_reconciled",
    "df_15a_outlook",
    "df_15a_wacc"

]

missing_15B = [

    name for name in required_15B

    if name not in namespace_15B

]

if missing_15B:

    raise RuntimeError(
        "Missing memory objects: " + ", ".join(missing_15B)
    )

df_15b_universe = namespace_15B[
    "df_15a_reconciled"
].copy(deep=True)

df_15b_previous_outlook = namespace_15B[
    "df_15a_outlook"
].copy(deep=True)

if not df_15b_universe["TICKER"].is_unique:

    raise RuntimeError("Duplicated investment tickers.")

dependency_records_15B = []

for package_15B in [

    "pandas",
    "numpy",
    "requests",
    "openpyxl",
    "bs4",
    "lxml",
    "pypdf",
    "pdfplumber",
    "fitz"

]:

    available_15B = (
        importlib.util.find_spec(package_15B) is not None
    )

    dependency_records_15B.append({

        "PACKAGE": package_15B,
        "AVAILABLE": available_15B,
        "INSTALLATION_ATTEMPTED": False

    })

df_15b_dependencies = pd.DataFrame(
    dependency_records_15B
)


# =============================================================================
# 03. AUXILIARY FUNCTIONS
# =============================================================================

def number_15B(value):

    try:

        result = float(value)

        return result if np.isfinite(result) else np.nan

    except Exception:

        return np.nan


def normalize_15B(value):

    text = unicodedata.normalize(
        "NFKD", str(value).lower().strip()
    )

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return re.sub(r"\s+", " ", text)


def cnpj_15B(value):

    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.endswith(".0"):
        text = text[:-2]

    digits = re.sub(r"\D", "", text)

    return digits.zfill(14) if digits else None


def cvm_15B(value):

    value = number_15B(value)

    return str(int(value)) if np.isfinite(value) else None


def finite_15B(value):

    return np.isfinite(number_15B(value))


def positive_15B(value):

    return finite_15B(value) and number_15B(value) > 0


def session_15B():

    session = requests.Session()

    retry = Retry(

        total=2,
        connect=2,
        read=2,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]

    )

    session.mount(
        "https://",
        HTTPAdapter(max_retries=retry)
    )

    session.headers.update({

        "User-Agent": (
            "FinancialResearch/1.0 "
            "(public corporate financial information)"
        ),

        "Accept": "*/*"

    })

    return session


def download_15B(url):

    with session_15B() as session:

        with session.get(

            url,
            timeout=TIMEOUT_15B,
            stream=True

        ) as response:

            response.raise_for_status()

            buffer = io.BytesIO()

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):

                buffer.write(chunk)

                if buffer.tell() > MAX_DOWNLOAD_BYTES_15B:

                    raise ValueError(
                        "Maximum download size exceeded."
                    )

            return buffer.getvalue(), response.url


def save_report_15B(frame, filename):

    if SAVE_OUTPUTS_15B:

        path = REPORTS_DIR_15B / filename

        frame.to_csv(
            path,
            index=False,
            encoding="utf-8-sig"
        )

        saved_reports_15B.append(str(path))


def finish_plot_15B(fig, filename):

    fig.tight_layout()

    if SAVE_OUTPUTS_15B:

        path = PLOTS_DIR_15B / filename

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        generated_plots_15B.append(str(path))

    if SHOW_PLOTS_15B:
        plt.show()

    plt.close(fig)


def validate_15B(name, condition):

    validation_15B.append({

        "VALIDATION": name,
        "STATUS": "PASSED" if bool(condition) else "FAILED"

    })


# =============================================================================
# 04. ISSUER IDENTIFICATION
# =============================================================================

df_15b_universe["CNPJ_KEY"] = (

    df_15b_universe["CNPJ_NORMALIZED"].apply(cnpj_15B)

)

df_15b_universe["CVM_KEY"] = (

    df_15b_universe["CVM_CODE"].apply(cvm_15B)

)

issuer_pairs_15B = set(

    zip(
        df_15b_universe["CNPJ_KEY"],
        df_15b_universe["CVM_KEY"]
    )

)

issuer_cnpjs_15B = set(
    df_15b_universe["CNPJ_KEY"].dropna()
)


# =============================================================================
# 05. LIVE CVM DATA ACQUISITION
# =============================================================================

STATEMENTS_15B = [

    "BPA",
    "BPP",
    "DRE",
    "DFC_MI",
    "DFC_MD"

]

financial_frames_15B = []
header_frames_15B = []
composition_frames_15B = []

archives_15B = [

    ("DFP", PRIOR_YEAR_15B),
    ("ITR", PRIOR_YEAR_15B),
    ("ITR", CURRENT_YEAR_15B)

]

if ENABLE_CVM_REFRESH_15B:

    for document_15B, year_15B in archives_15B:

        lower_15B = document_15B.lower()

        url_15B = (

            f"{CVM_ROOT_15B}/DOC/{document_15B}/DADOS/"
            f"{lower_15B}_cia_aberta_{year_15B}.zip"

        )

        print(f"[CVM] Downloading {document_15B} {year_15B}")

        try:

            content_15B, final_url_15B = download_15B(
                url_15B
            )

            with zipfile.ZipFile(
                io.BytesIO(content_15B)
            ) as archive_15B:

                for member_15B in archive_15B.namelist():

                    filename_15B = Path(member_15B).name

                    if not filename_15B.lower().endswith(".csv"):
                        continue

                    statement_15B = None

                    for candidate_15B in STATEMENTS_15B:

                        pattern_15B = (
                            f"_{candidate_15B.lower()}_con_"
                        )

                        if pattern_15B in filename_15B.lower():

                            statement_15B = candidate_15B
                            break

                    is_header_15B = (

                        filename_15B.lower()
                        == f"{lower_15B}_cia_aberta_{year_15B}.csv"

                    )

                    is_composition_15B = (

                        "composicao_capital" in
                        filename_15B.lower()

                    )

                    if not (

                        statement_15B
                        or is_header_15B
                        or is_composition_15B

                    ):

                        continue

                    selected_chunks_15B = []

                    with archive_15B.open(member_15B) as file_15B:

                        reader_15B = pd.read_csv(

                            file_15B,
                            sep=";",
                            encoding="latin1",
                            dtype=str,
                            chunksize=100000

                        )

                        for chunk_15B in reader_15B:

                            if "CNPJ_CIA" not in chunk_15B.columns:
                                continue

                            chunk_15B["CNPJ_KEY"] = (

                                chunk_15B["CNPJ_CIA"]
                                .apply(cnpj_15B)

                            )

                            chunk_15B = chunk_15B[

                                chunk_15B["CNPJ_KEY"].isin(
                                    issuer_cnpjs_15B
                                )

                            ].copy()

                            if chunk_15B.empty:
                                continue

                            chunk_15B["DOCUMENT_TYPE"] = document_15B
                            chunk_15B["SOURCE_YEAR"] = year_15B
                            chunk_15B["SOURCE_URL"] = final_url_15B
                            chunk_15B["SOURCE_FILE"] = filename_15B

                            selected_chunks_15B.append(chunk_15B)

                    if not selected_chunks_15B:
                        continue

                    frame_15B = pd.concat(
                        selected_chunks_15B,
                        ignore_index=True
                    )

                    if is_header_15B:

                        header_frames_15B.append(frame_15B)

                    elif is_composition_15B:

                        composition_frames_15B.append(frame_15B)

                    elif statement_15B:

                        frame_15B["STATEMENT_TYPE"] = statement_15B

                        financial_frames_15B.append(frame_15B)

                    source_audit_15B.append({

                        "SOURCE": "CVM",
                        "DOCUMENT": filename_15B,
                        "URL": final_url_15B,
                        "RECORDS": len(frame_15B),
                        "STATUS": "EXTRACTED"

                    })

            del content_15B

        except Exception as exc_15B:

            errors_15B.append({

                "SOURCE": "CVM",
                "URL": url_15B,
                "ERROR": str(exc_15B)

            })

            print("[CVM ERROR]", str(exc_15B))


df_15b_cvm_raw = (

    pd.concat(financial_frames_15B, ignore_index=True, sort=False)

    if financial_frames_15B else pd.DataFrame()

)

df_15b_cvm_headers = (

    pd.concat(header_frames_15B, ignore_index=True, sort=False)

    if header_frames_15B else pd.DataFrame()

)

df_15b_share_composition = (

    pd.concat(composition_frames_15B, ignore_index=True, sort=False)

    if composition_frames_15B else pd.DataFrame()

)

if df_15b_cvm_raw.empty or df_15b_cvm_headers.empty:

    raise RuntimeError(

        "Live CVM financial statements or publication headers "
        "unavailable. Previous results preserved."

    )


# =============================================================================
# 06. PUBLICATION DATE AND MONETARY SCALE VALIDATION
# =============================================================================

required_headers_15B = [

    "CNPJ_KEY",
    "DT_REFER",
    "VERSAO",
    "DT_RECEB",
    "DOCUMENT_TYPE"

]

if not set(required_headers_15B).issubset(
    df_15b_cvm_headers.columns
):

    raise RuntimeError("Unexpected CVM publication header schema.")

headers_15B = df_15b_cvm_headers[
    required_headers_15B
].copy()

headers_15B["DT_REFER"] = pd.to_datetime(
    headers_15B["DT_REFER"], errors="coerce"
)

headers_15B["PUBLICATION_DATE"] = pd.to_datetime(
    headers_15B["DT_RECEB"], errors="coerce"
)

headers_15B["VERSAO"] = pd.to_numeric(
    headers_15B["VERSAO"], errors="coerce"
)

headers_15B = headers_15B[

    headers_15B["PUBLICATION_DATE"].le(AS_OF_DATE_15B)

    &

    headers_15B["PUBLICATION_DATE"].ge(
        headers_15B["DT_REFER"]
    )

].copy()

header_keys_15B = [

    "CNPJ_KEY",
    "DT_REFER",
    "VERSAO",
    "DOCUMENT_TYPE"

]

headers_15B = headers_15B.drop_duplicates(

    header_keys_15B + ["PUBLICATION_DATE"]

)

headers_15B = headers_15B[

    ~headers_15B.duplicated(
        header_keys_15B,
        keep=False
    )

]

df_15b_accounts = df_15b_cvm_raw.copy()

for column_15B in [

    "DT_REFER",
    "DT_INI_EXERC",
    "DT_FIM_EXERC"

]:

    if column_15B not in df_15b_accounts.columns:

        df_15b_accounts[column_15B] = pd.NaT

    df_15b_accounts[column_15B] = pd.to_datetime(

        df_15b_accounts[column_15B],
        errors="coerce"

    )

df_15b_accounts["VERSAO"] = pd.to_numeric(
    df_15b_accounts["VERSAO"],
    errors="coerce"
)

df_15b_accounts["CVM_KEY"] = (
    df_15b_accounts["CD_CVM"].apply(cvm_15B)
)

df_15b_accounts = df_15b_accounts[

    [

        pair_15B in issuer_pairs_15B

        for pair_15B in zip(

            df_15b_accounts["CNPJ_KEY"],
            df_15b_accounts["CVM_KEY"]

        )

    ]

].copy()

df_15b_accounts = df_15b_accounts.merge(

    headers_15B[
        header_keys_15B + ["PUBLICATION_DATE"]
    ],

    on=header_keys_15B,
    how="inner",
    validate="many_to_one"

)

scale_map_15B = {

    "unidade": 1,
    "mil": 1000,
    "milhao": 1000000,
    "milhoes": 1000000

}

df_15b_accounts["SCALE_MULTIPLIER"] = (

    df_15b_accounts["ESCALA_MOEDA"]

    .apply(normalize_15B)

    .map(scale_map_15B)

)

df_15b_accounts["VALUE_BRL"] = (

    pd.to_numeric(
        df_15b_accounts["VL_CONTA"],
        errors="coerce"
    )

    *

    df_15b_accounts["SCALE_MULTIPLIER"]

)

df_15b_accounts["DESCRIPTION_NORMALIZED"] = (

    df_15b_accounts["DS_CONTA"].apply(normalize_15B)

)

df_15b_accounts = df_15b_accounts[

    df_15b_accounts["VALUE_BRL"].notna()

    &

    df_15b_accounts["MOEDA"].apply(
        normalize_15B
    ).isin(["real", "reais", "brl"])

].copy()

filing_keys_15B = [

    "CNPJ_KEY",
    "CVM_KEY",
    "DOCUMENT_TYPE",
    "DT_REFER"

]

latest_versions_15B = (

    df_15b_accounts.groupby(
        filing_keys_15B
    )["VERSAO"].transform("max")

)

df_15b_accounts = df_15b_accounts[

    df_15b_accounts["VERSAO"].eq(latest_versions_15B)

].copy()

print("Validated CVM accounting records:", len(df_15b_accounts))


# =============================================================================
# 07. INVESTOR RELATIONS DOCUMENT DISCOVERY
# =============================================================================

class LinkParser15B(HTMLParser):

    def __init__(self):

        super().__init__()

        self.links = []
        self.current = None

    def handle_starttag(self, tag, attrs):

        if tag.lower() == "a":

            attributes = dict(attrs)

            href = attributes.get("href")

            if href:

                self.current = {

                    "href": href,
                    "text": ""

                }

    def handle_data(self, data):

        if self.current is not None:

            self.current["text"] += data + " "

    def handle_endtag(self, tag):

        if tag.lower() == "a" and self.current is not None:

            self.links.append(self.current)

            self.current = None


RI_KEYWORDS_15B = (

    r"resultado|resultados|fundamento|fundamentos|"
    r"financial|earnings|release|planilha|spreadsheet|"
    r"capital social|share capital|dividendo|dividend|"
    r"demonstracoes|guidance|investidor|investor"

)


def discover_ri_15B(ticker, root):

    documents = []
    visited = set()
    queue = [root]
    local_errors = []

    while queue and len(visited) < MAX_RI_PAGES_15B:

        page = queue.pop(0)

        if page in visited:
            continue

        visited.add(page)

        try:

            content, final_url = download_15B(page)

            parser = LinkParser15B()

            parser.feed(
                content.decode("utf-8", errors="replace")
            )

            for link in parser.links:

                target = urljoin(final_url, link["href"])

                parsed = urlparse(target)

                if parsed.scheme not in ["http", "https"]:
                    continue

                description = normalize_15B(

                    link["text"] + " " + target

                )

                extension = Path(parsed.path).suffix.lower()

                relevant = bool(

                    re.search(RI_KEYWORDS_15B, description)

                )

                if extension in [".pdf", ".xlsx", ".xls", ".csv"]:

                    documents.append({

                        "TICKER": ticker,
                        "RI_ROOT": root,
                        "SOURCE_PAGE": final_url,
                        "DOCUMENT_URL": target,
                        "DOCUMENT_TITLE": link["text"].strip(),
                        "FILE_TYPE": extension,
                        "FINANCIAL_KEYWORD_MATCH": relevant,
                        "DISCOVERY_STATUS": "DISCOVERED"

                    })

                elif (

                    relevant

                    and parsed.netloc == urlparse(final_url).netloc

                    and target not in visited

                    and target not in queue

                    and extension not in [

                        ".jpg", ".png", ".zip", ".mp4", ".svg"

                    ]

                ):

                    queue.append(target)

        except Exception as exc:

            local_errors.append({

                "SOURCE": "INVESTOR_RELATIONS",
                "TICKER": ticker,
                "URL": page,
                "ERROR": str(exc)

            })

    return documents, local_errors, len(visited)


if ENABLE_RI_DISCOVERY_15B:

    with ThreadPoolExecutor(max_workers=4) as executor_15B:

        jobs_15B = {

            ticker_15B: executor_15B.submit(

                discover_ri_15B,
                ticker_15B,
                root_15B

            )

            for ticker_15B, root_15B in RI_URLS_15B.items()

        }

        for ticker_15B, job_15B in jobs_15B.items():

            docs_15B, errs_15B, pages_15B = job_15B.result()

            ri_documents_15B.extend(docs_15B)
            errors_15B.extend(errs_15B)

            print(

                f"[RI] {ticker_15B:12s} | "
                f"Pages: {pages_15B} | "
                f"Documents: {len(docs_15B)}"

            )

ri_columns_15B = [

    "TICKER",
    "RI_ROOT",
    "SOURCE_PAGE",
    "DOCUMENT_URL",
    "DOCUMENT_TITLE",
    "FILE_TYPE",
    "FINANCIAL_KEYWORD_MATCH",
    "DISCOVERY_STATUS"

]

df_15b_ri_documents = pd.DataFrame(

    ri_documents_15B,
    columns=ri_columns_15B

).drop_duplicates(

    ["TICKER", "DOCUMENT_URL"]

)


# =============================================================================
# 08. RI EXCEL FUNDAMENTAL CANDIDATES
# =============================================================================

METRIC_PATTERNS_15B = {

    "CAPEX": r"\bcapex\b|investimentos em imobilizado",

    "DA": r"depreciacao|amortizacao|depreciation",

    "EBITDA": r"\bebitda\b",

    "NET_DEBT": r"divida liquida|net debt",

    "EQUITY": r"patrimonio liquido|shareholders equity",

    "NET_INCOME": r"lucro liquido|net income",

    "SHARES": r"quantidade de acoes|shares outstanding",

    "DIVIDENDS": r"dividendos|dividends",

    "COST_OF_DEBT": r"custo da divida|cost of debt"

}

if ENABLE_RI_EXCEL_EXTRACTION_15B:

    excel_documents_15B = df_15b_ri_documents[

        df_15b_ri_documents["FILE_TYPE"].eq(".xlsx")

        &

        df_15b_ri_documents[
            "FINANCIAL_KEYWORD_MATCH"
        ].eq(True)

    ]

    for ticker_15B, group_15B in excel_documents_15B.groupby(
        "TICKER"
    ):

        for _, document_15B in group_15B.head(
            MAX_EXCEL_DOCUMENTS_15B
        ).iterrows():

            try:

                content_15B, final_url_15B = download_15B(

                    document_15B["DOCUMENT_URL"]

                )

                workbook_15B = pd.ExcelFile(

                    io.BytesIO(content_15B),
                    engine="openpyxl"

                )

                for sheet_15B in workbook_15B.sheet_names[:20]:

                    table_15B = pd.read_excel(

                        workbook_15B,
                        sheet_name=sheet_15B,
                        header=None,
                        nrows=300

                    )

                    for row_index_15B, row_15B in table_15B.iterrows():

                        labels_15B = " ".join(

                            str(value_15B)

                            for value_15B in row_15B.iloc[:4]

                            if isinstance(value_15B, str)

                        )

                        normalized_15B = normalize_15B(labels_15B)

                        for metric_15B, pattern_15B in (
                            METRIC_PATTERNS_15B.items()
                        ):

                            if not re.search(
                                pattern_15B,
                                normalized_15B
                            ):

                                continue

                            ri_metrics_15B.append({

                                "TICKER": ticker_15B,
                                "METRIC": metric_15B,
                                "SOURCE_URL": final_url_15B,
                                "SOURCE_SHEET": sheet_15B,
                                "SOURCE_ROW": row_index_15B + 1,
                                "RAW_LABEL": labels_15B,

                                "RAW_ROW": " | ".join(

                                    str(value_15B)

                                    for value_15B in row_15B

                                    if pd.notna(value_15B)

                                ),

                                "VALIDATION_STATUS":

                                    "PERIOD_AND_UNIT_REVIEW_REQUIRED"

                            })

                workbook_15B.close()

                del content_15B

            except Exception as exc_15B:

                errors_15B.append({

                    "SOURCE": "RI_EXCEL",
                    "TICKER": ticker_15B,
                    "URL": document_15B["DOCUMENT_URL"],
                    "ERROR": str(exc_15B)

                })

df_15b_ri_metric_candidates = pd.DataFrame(

    ri_metrics_15B,

    columns=[

        "TICKER",
        "METRIC",
        "SOURCE_URL",
        "SOURCE_SHEET",
        "SOURCE_ROW",
        "RAW_LABEL",
        "RAW_ROW",
        "VALIDATION_STATUS"

    ]

)


# =============================================================================
# 09. ACCOUNTING METRIC RESOLUTION
# =============================================================================

def unique_account_15B(frame, statement, code):

    subset = frame[

        frame["STATEMENT_TYPE"].eq(statement)

        &

        frame["CD_CONTA"].eq(code)

    ]

    values = subset["VALUE_BRL"].dropna().unique()

    if len(values) != 1:
        return np.nan

    return float(values[0])


def strict_component_15B(frame, metric):

    cash = frame[

        frame["STATEMENT_TYPE"].isin(
            ["DFC_MI", "DFC_MD"]
        )

    ].copy()

    if cash["STATEMENT_TYPE"].eq("DFC_MI").any():

        cash = cash[cash["STATEMENT_TYPE"].eq("DFC_MI")]

    if metric == "DA":

        cash = cash[

            cash["CD_CONTA"].str.startswith("6.01.", na=False)

            &

            cash["DESCRIPTION_NORMALIZED"].str.contains(

                r"depreciacao|amortizacao|exaustao",
                regex=True,
                na=False

            )

        ]

    else:

        cash = cash[

            cash["CD_CONTA"].str.startswith("6.02.", na=False)

            &

            cash["DESCRIPTION_NORMALIZED"].str.contains(

                r"(?:aquisicao|compra|adicao|investimento)"
                r".{0,80}(?:imobilizado|intangiv)",

                regex=True,
                na=False

            )

        ]

    cash = cash[

        ~cash["DESCRIPTION_NORMALIZED"].str.contains(

            r"alienacao|venda|baixa|reversao|impairment|"
            r"combinacao de negocios|arrendamento",

            regex=True,
            na=False

        )

    ].drop_duplicates(

        ["CD_CONTA", "VALUE_BRL"]

    )

    if cash["CD_CONTA"].duplicated().any():

        return np.nan, "CONFLICTING_ACCOUNTS"

    cash = cash.assign(

        DEPTH=cash["CD_CONTA"].str.count(r"\.")

    ).sort_values("DEPTH")

    selected = []

    for _, row in cash.iterrows():

        code = row["CD_CONTA"]

        if any(

            code.startswith(parent["CD_CONTA"] + ".")

            for parent in selected

        ):

            continue

        selected.append(row)

    if not selected:

        return np.nan, "NO_SUPPORTED_COMPONENTS"

    if metric == "DA":

        if len(selected) == 1:

            row = selected[0]

            label = row["DESCRIPTION_NORMALIZED"]

            if (

                "depreciacao" in label

                and "amortizacao" in label

                and row["VALUE_BRL"] >= 0

            ):

                return row["VALUE_BRL"], "COMBINED_DA"

        if len(selected) == 2:

            labels = [

                row["DESCRIPTION_NORMALIZED"]

                for row in selected

            ]

            if (

                sum("depreciacao" in label for label in labels) == 1

                and

                sum("amortizacao" in label for label in labels) == 1

                and

                all(row["VALUE_BRL"] >= 0 for row in selected)

            ):

                return sum(

                    row["VALUE_BRL"] for row in selected

                ), "SEPARATE_DA"

    if metric == "CAPEX":

        if len(selected) == 1:

            row = selected[0]

            label = row["DESCRIPTION_NORMALIZED"]

            if (

                "imobilizado" in label

                and "intangiv" in label

                and row["VALUE_BRL"] <= 0

            ):

                return -row["VALUE_BRL"], "COMBINED_CAPEX"

        if len(selected) == 2:

            labels = [

                row["DESCRIPTION_NORMALIZED"]

                for row in selected

            ]

            if (

                sum("imobilizado" in label for label in labels) == 1

                and

                sum("intangiv" in label for label in labels) == 1

                and

                all(row["VALUE_BRL"] <= 0 for row in selected)

            ):

                return -sum(

                    row["VALUE_BRL"] for row in selected

                ), "PPE_PLUS_INTANGIBLES"

    return np.nan, "COMPLETENESS_REVIEW_REQUIRED"


def period_metrics_15B(frame):

    values = {}

    account_map = {

        "REVENUE": ("DRE", "3.01"),
        "EBIT": ("DRE", "3.05"),
        "NET_INCOME": ("DRE", "3.11"),
        "PARENT_NET_INCOME": ("DRE", "3.11.01"),

        "TOTAL_ASSETS": ("BPA", "1"),
        "TOTAL_EQUITY": ("BPP", "2.03"),

        "CASH": ("BPA", "1.01.01"),
        "RECEIVABLES": ("BPA", "1.01.03"),
        "INVENTORIES": ("BPA", "1.01.04"),
        "SUPPLIERS": ("BPP", "2.01.02"),

        "SHORT_DEBT": ("BPP", "2.01.04"),
        "LONG_DEBT": ("BPP", "2.02.01"),

        "FINANCIAL_EXPENSE": ("DRE", "3.06.02")

    }

    for metric, specification in account_map.items():

        values[metric] = unique_account_15B(

            frame,
            specification[0],
            specification[1]

        )

    # Parent equity requires semantic confirmation.

    equity_rows = frame[

        frame["STATEMENT_TYPE"].eq("BPP")

        &

        frame["DESCRIPTION_NORMALIZED"].str.fullmatch(

            r"patrimonio liquido atribuido aos socios da controladora"
            r"|patrimonio liquido atribuivel aos acionistas da controladora"
            r"|patrimonio liquido da controladora",

            na=False

        )

    ]

    equity_values = equity_rows["VALUE_BRL"].unique()

    values["PARENT_EQUITY"] = (

        float(equity_values[0])

        if len(equity_values) == 1 else np.nan

    )

    # Validate total equity by the accounting identity.

    liabilities = [

        unique_account_15B(frame, "BPP", "2.01"),

        unique_account_15B(frame, "BPP", "2.02")

    ]

    assets = values["TOTAL_ASSETS"]

    equity = values["TOTAL_EQUITY"]

    values["BALANCE_IDENTITY_VALID"] = (

        all(finite_15B(value) for value in [

            assets, equity, *liabilities

        ])

        and

        np.isclose(

            assets,
            equity + sum(liabilities),
            rtol=0.0001,
            atol=1000

        )

    )

    values["DA"], values["DA_STATUS"] = (

        strict_component_15B(frame, "DA")

    )

    values["CAPEX"], values["CAPEX_STATUS"] = (

        strict_component_15B(frame, "CAPEX")

    )

    values["GROSS_DEBT"] = (

        values["SHORT_DEBT"] + values["LONG_DEBT"]

        if all(finite_15B(values[key]) for key in [

            "SHORT_DEBT", "LONG_DEBT"

        ]) else np.nan

    )

    values["NET_DEBT"] = (

        values["GROSS_DEBT"] - values["CASH"]

        if all(finite_15B(values[key]) for key in [

            "GROSS_DEBT", "CASH"

        ]) else np.nan

    )

    values["OPERATING_NWC"] = (

        values["RECEIVABLES"]

        + values["INVENTORIES"]

        - values["SUPPLIERS"]

        if all(finite_15B(values[key]) for key in [

            "RECEIVABLES", "INVENTORIES", "SUPPLIERS"

        ]) else np.nan

    )

    return values


# =============================================================================
# 10. ANNUAL AND LTM RECONSTRUCTION
# =============================================================================

fundamental_records_15B = []

flow_metrics_15B = [

    "REVENUE",
    "EBIT",
    "NET_INCOME",
    "PARENT_NET_INCOME",
    "DA",
    "CAPEX",
    "FINANCIAL_EXPENSE"

]

stock_metrics_15B = [

    "TOTAL_ASSETS",
    "TOTAL_EQUITY",
    "PARENT_EQUITY",
    "CASH",
    "GROSS_DEBT",
    "NET_DEBT",
    "OPERATING_NWC"

]


def select_period_15B(frame, document, reference, start, end):

    subset = frame[

        frame["DOCUMENT_TYPE"].eq(document)

        &

        frame["DT_REFER"].eq(reference)

        &

        frame["DT_FIM_EXERC"].eq(end)

    ].copy()

    balance = subset["STATEMENT_TYPE"].isin(["BPA", "BPP"])

    return subset[

        balance

        |

        subset["DT_INI_EXERC"].eq(start)

    ]


for _, issuer_15B in df_15b_universe.iterrows():

    ticker_15B = issuer_15B["TICKER"]

    accounts_15B = df_15b_accounts[

        df_15b_accounts["CNPJ_KEY"].eq(issuer_15B["CNPJ_KEY"])

        &

        df_15b_accounts["CVM_KEY"].eq(issuer_15B["CVM_KEY"])

    ].copy()

    annual_end_15B = pd.Timestamp(
        f"{PRIOR_YEAR_15B}-12-31"
    )

    annual_start_15B = pd.Timestamp(
        f"{PRIOR_YEAR_15B}-01-01"
    )

    annual_15B = select_period_15B(

        accounts_15B,
        "DFP",
        annual_end_15B,
        annual_start_15B,
        annual_end_15B

    )

    annual_metrics_15B = period_metrics_15B(annual_15B)

    itr_dates_15B = accounts_15B.loc[

        accounts_15B["DOCUMENT_TYPE"].eq("ITR")

        &

        accounts_15B["DT_REFER"].dt.year.eq(CURRENT_YEAR_15B),

        "DT_REFER"

    ].dropna()

    latest_itr_15B = (

        itr_dates_15B.max()

        if not itr_dates_15B.empty else pd.NaT

    )

    record_15B = {

        "TICKER": ticker_15B,
        "CNPJ_KEY": issuer_15B["CNPJ_KEY"],
        "CVM_KEY": issuer_15B["CVM_KEY"],

        "ANNUAL_REFERENCE_DATE": annual_end_15B,
        "LATEST_ITR_REFERENCE_DATE": latest_itr_15B,

        "ANNUAL_BALANCE_VALID":

            annual_metrics_15B["BALANCE_IDENTITY_VALID"]

    }

    for metric_15B in flow_metrics_15B + stock_metrics_15B:

        record_15B[f"FY_{metric_15B}"] = (

            annual_metrics_15B.get(metric_15B, np.nan)

        )

        record_15B[f"LTM_{metric_15B}"] = np.nan

    record_15B["LATEST_BALANCE_VALID"] = False
    record_15B["LTM_REVENUE_GROWTH_PCT"] = np.nan

    if pd.notna(latest_itr_15B):

        current_start_15B = pd.Timestamp(
            f"{CURRENT_YEAR_15B}-01-01"
        )

        prior_end_15B = latest_itr_15B - pd.DateOffset(years=1)

        current_ytd_15B = select_period_15B(

            accounts_15B,
            "ITR",
            latest_itr_15B,
            current_start_15B,
            latest_itr_15B

        )

        # Prefer comparative values from the same current filing.

        prior_ytd_15B = select_period_15B(

            accounts_15B,
            "ITR",
            latest_itr_15B,
            annual_start_15B,
            prior_end_15B

        )

        current_metrics_15B = period_metrics_15B(
            current_ytd_15B
        )

        prior_metrics_15B = period_metrics_15B(
            prior_ytd_15B
        )

        for metric_15B in flow_metrics_15B:

            values_15B = [

                annual_metrics_15B.get(metric_15B),

                current_metrics_15B.get(metric_15B),

                prior_metrics_15B.get(metric_15B)

            ]

            if all(finite_15B(value) for value in values_15B):

                record_15B[f"LTM_{metric_15B}"] = (

                    values_15B[0]

                    + values_15B[1]

                    - values_15B[2]

                )

        for metric_15B in stock_metrics_15B:

            record_15B[f"LTM_{metric_15B}"] = (

                current_metrics_15B.get(metric_15B, np.nan)

            )

        record_15B["LATEST_BALANCE_VALID"] = (

            current_metrics_15B["BALANCE_IDENTITY_VALID"]

        )

        if (

            positive_15B(current_metrics_15B["REVENUE"])

            and positive_15B(prior_metrics_15B["REVENUE"])

        ):

            record_15B["LTM_REVENUE_GROWTH_PCT"] = (

                current_metrics_15B["REVENUE"]

                / prior_metrics_15B["REVENUE"]

                - 1

            ) * 100

        record_15B["LATEST_PUBLICATION_DATE"] = (

            current_ytd_15B["PUBLICATION_DATE"].max()

        )

    else:

        record_15B["LATEST_PUBLICATION_DATE"] = pd.NaT

    fundamental_records_15B.append(record_15B)

    print(

        f"[FUNDAMENTALS] {ticker_15B:12s} | "

        f"ITR: {latest_itr_15B} | "

        f"LTM Revenue: {record_15B['LTM_REVENUE']}"

    )

df_15b_live_fundamentals = pd.DataFrame(
    fundamental_records_15B
)


# =============================================================================
# 11. COHERENT FUNDAMENTAL BASIS SELECTION
# =============================================================================

df_15b_fundamentals = df_15b_universe.merge(

    df_15b_live_fundamentals.drop(

        columns=["CNPJ_KEY", "CVM_KEY"]

    ),

    on="TICKER",
    how="left",
    validate="one_to_one"

)

df_15b_fundamentals["FUNDAMENTAL_BASIS"] = "UNAVAILABLE"

df_15b_fundamentals["FUNDAMENTAL_REFERENCE_DATE"] = pd.NaT

df_15b_fundamentals["FUNDAMENTAL_COMPLETE"] = False

df_15b_fundamentals["MISSING_FUNDAMENTAL_FIELDS"] = ""

df_15b_fundamentals["GROWTH_SOURCE"] = "UNAVAILABLE"

for index_15B, row_15B in df_15b_fundamentals.iterrows():

    ticker_15B = row_15B["TICKER"]

    is_bank_15B = ticker_15B in BANKS_15B

    required_metrics_15B = (

        ["PARENT_EQUITY", "PARENT_NET_INCOME"]

        if is_bank_15B

        else [

            "REVENUE",
            "EBIT",
            "DA",
            "CAPEX",
            "NET_DEBT",
            "GROSS_DEBT",
            "OPERATING_NWC"

        ]

    )

    chosen_basis_15B = None

    for basis_15B in ["LTM", "FY"]:

        balance_flag_15B = (

            "LATEST_BALANCE_VALID"

            if basis_15B == "LTM"

            else "ANNUAL_BALANCE_VALID"

        )

        if not bool(row_15B[balance_flag_15B]):
            continue

        if all(

            finite_15B(row_15B.get(f"{basis_15B}_{metric_15B}"))

            for metric_15B in required_metrics_15B

        ):

            chosen_basis_15B = basis_15B
            break

    if chosen_basis_15B is None:

        missing_fields_15B = [

            metric_15B

            for metric_15B in required_metrics_15B

            if not finite_15B(

                row_15B.get(f"LTM_{metric_15B}")

            )

        ]

        df_15b_fundamentals.loc[

            index_15B,

            "MISSING_FUNDAMENTAL_FIELDS"

        ] = ", ".join(missing_fields_15B)

        continue

    for metric_15B in required_metrics_15B:

        destination_15B = {

            "PARENT_EQUITY": "TOTAL_EQUITY",

            "PARENT_NET_INCOME": "NET_INCOME"

        }.get(metric_15B, metric_15B)

        value_15B = row_15B[
            f"{chosen_basis_15B}_{metric_15B}"
        ]

        df_15b_fundamentals.loc[

            index_15B, destination_15B

        ] = value_15B

        account_audit_15B.append({

            "TICKER": ticker_15B,
            "METRIC": destination_15B,
            "VALUE": value_15B,
            "SOURCE": "CVM",
            "BASIS": chosen_basis_15B

        })

    df_15b_fundamentals.loc[

        index_15B, "FUNDAMENTAL_BASIS"

    ] = chosen_basis_15B

    df_15b_fundamentals.loc[

        index_15B, "FUNDAMENTAL_COMPLETE"

    ] = True

    df_15b_fundamentals.loc[

        index_15B, "FUNDAMENTAL_REFERENCE_DATE"

    ] = (

        row_15B["LATEST_ITR_REFERENCE_DATE"]

        if chosen_basis_15B == "LTM"

        else row_15B["ANNUAL_REFERENCE_DATE"]

    )

    if chosen_basis_15B == "LTM":

        growth_15B = row_15B["LTM_REVENUE_GROWTH_PCT"]

        if finite_15B(growth_15B):

            df_15b_fundamentals.loc[

                index_15B, "REVENUE_GROWTH_PCT"

            ] = growth_15B

            df_15b_fundamentals.loc[

                index_15B, "GROWTH_SOURCE"

            ] = "COMPARABLE_YTD_GROWTH"

    else:

        df_15b_fundamentals.loc[

            index_15B, "GROWTH_SOURCE"

        ] = "SCRIPT_15A_ANNUAL_GROWTH"


# =============================================================================
# 12. SHARE CAPITAL GOVERNANCE
# =============================================================================

# Monetary scale and share quantity scale are distinct concepts.
# No automatic multiplication of share counts without official evidence.

df_15b_fundamentals["SHARE_UNIT_OFFICIALLY_VERIFIED_15B"] = False

df_15b_fundamentals["SHARE_RIGHTS_OFFICIALLY_VERIFIED_15B"] = False

df_15b_fundamentals["SHARE_RECONCILIATION_STATUS"] = (

    "PREVIOUS_SCENARIO_ONLY"

)

df_15b_fundamentals["MARKET_CAP_VALIDATED_15B"] = False


# =============================================================================
# 13. COVERAGE AND VALIDATION
# =============================================================================

coverage_records_15B = []

for _, row_15B in df_15b_fundamentals.iterrows():

    ticker_15B = row_15B["TICKER"]

    coverage_records_15B.append({

        "TICKER": ticker_15B,

        "RI_DOCUMENTS_DISCOVERED": int(

            df_15b_ri_documents["TICKER"].eq(ticker_15B).sum()

        ),

        "RI_METRIC_CANDIDATES": int(

            df_15b_ri_metric_candidates["TICKER"].eq(
                ticker_15B
            ).sum()

        ),

        "CURRENT_ITR_AVAILABLE": pd.notna(

            row_15B["LATEST_ITR_REFERENCE_DATE"]

        ),

        "FUNDAMENTAL_BASIS": row_15B["FUNDAMENTAL_BASIS"],

        "FUNDAMENTAL_COMPLETE": row_15B["FUNDAMENTAL_COMPLETE"],

        "MISSING_FIELDS": row_15B["MISSING_FUNDAMENTAL_FIELDS"]

    })

df_15b_coverage = pd.DataFrame(coverage_records_15B)

df_15b_source_audit = pd.DataFrame(source_audit_15B)

df_15b_account_audit = pd.DataFrame(

    account_audit_15B,

    columns=["TICKER", "METRIC", "VALUE", "SOURCE", "BASIS"]

)

df_15b_errors = pd.DataFrame(

    errors_15B,

    columns=["SOURCE", "TICKER", "URL", "ERROR"]

)

validate_15B(

    "Original investment universe preserved",

    len(df_15b_fundamentals) == len(df_15b_universe)

)

validate_15B(

    "Unique investment tickers",

    df_15b_fundamentals["TICKER"].is_unique

)

validate_15B(

    "Publication dates do not exceed reference date",

    df_15b_accounts["PUBLICATION_DATE"].le(
        AS_OF_DATE_15B
    ).all()

)

validate_15B(

    "Known monetary scales only",

    df_15b_accounts["SCALE_MULTIPLIER"].notna().all()

)

validate_15B(

    "No unsupported RI candidate automatically imported",

    df_15b_ri_metric_candidates[
        "VALIDATION_STATUS"
    ].eq("PERIOD_AND_UNIT_REVIEW_REQUIRED").all()

)

validate_15B(

    "No false share-unit verification",

    not df_15b_fundamentals[
        "SHARE_UNIT_OFFICIALLY_VERIFIED_15B"
    ].any()

)

df_15b_validation = pd.DataFrame(validation_15B)


# =============================================================================
# 14. EXECUTIVE PLOTS
# =============================================================================

chart_15B = df_15b_coverage.sort_values(
    "RI_DOCUMENTS_DISCOVERED"
)

fig, ax = plt.subplots(figsize=(13, 9))

ax.barh(

    chart_15B["TICKER"],

    chart_15B["RI_DOCUMENTS_DISCOVERED"],

    color="#3268A8"

)

ax.set_title("Investor Relations Document Discovery")
ax.set_xlabel("Discovered Financial Documents")
ax.grid(axis="x", alpha=0.25)

finish_plot_15B(

    fig,
    "340_investor_relations_document_discovery.png"

)


fig, ax = plt.subplots(figsize=(10, 6))

basis_counts_15B = (

    df_15b_fundamentals["FUNDAMENTAL_BASIS"]

    .value_counts()

    .reindex(["LTM", "FY", "UNAVAILABLE"], fill_value=0)

)

bars_15B = ax.bar(

    basis_counts_15B.index,

    basis_counts_15B.values,

    color=["#16876B", "#3268A8", "#B83D46"]

)

ax.bar_label(bars_15B)

ax.set_title("Live Fundamental Data Coverage")
ax.set_ylabel("Companies")
ax.set_ylim(0, 22)

finish_plot_15B(

    fig,
    "341_live_fundamental_data_coverage.png"

)


# =============================================================================
# 15. SAVE OUTPUTS
# =============================================================================

reports_15B = {

    "15B_live_fundamentals.csv": df_15b_live_fundamentals,

    "15B_integrated_fundamentals.csv": df_15b_fundamentals,

    "15B_ri_document_inventory.csv": df_15b_ri_documents,

    "15B_ri_metric_candidates.csv": df_15b_ri_metric_candidates,

    "15B_source_audit.csv": df_15b_source_audit,

    "15B_account_audit.csv": df_15b_account_audit,

    "15B_data_coverage.csv": df_15b_coverage,

    "15B_dependencies.csv": df_15b_dependencies,

    "15B_validation.csv": df_15b_validation,

    "15B_execution_errors.csv": df_15b_errors

}

for filename_15B, frame_15B in reports_15B.items():

    save_report_15B(frame_15B, filename_15B)

if shell_15B is not None:

    shell_15B.user_ns.update({

        name: value

        for name, value in list(globals().items())

        if name.startswith("df_15b_")

    })


# =============================================================================
# 16. FINAL STATUS
# =============================================================================

print("\n" + "=" * 100)
print("COMPANY FUNDAMENTAL COVERAGE")
print("=" * 100)

print(df_15b_coverage.to_string(index=False))

print("\n" + "=" * 100)
print("FINAL EXECUTION STATUS - SCRIPT 15B")
print("=" * 100)

print("Investment companies:", len(df_15b_fundamentals))

print("CVM accounting records:", len(df_15b_accounts))

print("RI documents discovered:", len(df_15b_ri_documents))

print("RI metric candidates:", len(df_15b_ri_metric_candidates))

print(

    "Companies with current ITR:",

    df_15b_coverage["CURRENT_ITR_AVAILABLE"].sum()

)

print(

    "Companies with complete LTM basis:",

    df_15b_fundamentals["FUNDAMENTAL_BASIS"].eq("LTM").sum()

)

print(

    "Companies with complete annual basis:",

    df_15b_fundamentals["FUNDAMENTAL_BASIS"].eq("FY").sum()

)

print(

    "Complete fundamental companies:",

    df_15b_fundamentals["FUNDAMENTAL_COMPLETE"].sum()

)

print("Official share units verified: 0")

print("RI candidates automatically accepted: 0")

print("Validation checks:", len(df_15b_validation))

print(

    "Validation failures:",

    df_15b_validation["STATUS"].eq("FAILED").sum()

)

print("Source errors:", len(df_15b_errors))

print("Generated plots:", len(generated_plots_15B))

print("Reports saved:", len(saved_reports_15B))

print("Save outputs:", SAVE_OUTPUTS_15B)

print("Dependency installation: NO")

print("Previous scripts modified: NO")

print(

    "Execution time:",

    round(time.time() - START_TIME_15B, 2),

    "seconds"

)

print("=" * 100)
print("STATUS: LIVE FUNDAMENTAL ACQUISITION COMPLETED")
print("=" * 100)