# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 10:01:26 2026

@author: maxin
"""

# =============================================================================
# FP&A LIVE MARKET - CVM BRAZIL
# SCRIPT 03 - MACROECONOMIC DATA EXTRACTION V4
# =============================================================================

import sys
import time
import importlib
import unicodedata

from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin

# =============================================================================
# 01. PROJECT CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

CONFIG_DIR = PROJECT_ROOT / "CONFIG"
DEPENDENCIES_DIR = CONFIG_DIR / "DEPENDENCIES"
PLOTS_DIR = PROJECT_ROOT / "OUTPUT" / "PLOTS"
REPORTS_DIR = PROJECT_ROOT / "OUTPUT" / "REPORTS"

if not PROJECT_ROOT.is_dir():
    raise FileNotFoundError(PROJECT_ROOT)

if DEPENDENCIES_DIR.exists():
    if str(DEPENDENCIES_DIR) not in sys.path:
        sys.path.append(str(DEPENDENCIES_DIR))

importlib.invalidate_caches()

# =============================================================================
# 02. LIBRARIES
# =============================================================================

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import yfinance as yf

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# =============================================================================
# 03. EXECUTION PARAMETERS
# =============================================================================

EXECUTION_START = time.perf_counter()
COLLECTION_TIMESTAMP = datetime.now()

TODAY = pd.Timestamp.today().normalize()
START_DATE = pd.Timestamp("2021-01-01")
END_DATE = TODAY - pd.offsets.BDay(1)
YAHOO_END_DATE = END_DATE + pd.Timedelta(days=1)

TIMEOUT = 30
DPI = 300
TRADING_DAYS = 252

SAVE_OUTPUTS = False

plt.style.use("seaborn-v0_8-whitegrid")

print("=" * 90)
print("FP&A LIVE MARKET - CVM BRAZIL")
print("SCRIPT 03 - MACROECONOMIC DATA EXTRACTION V4")
print("=" * 90)

print("Execution date :", COLLECTION_TIMESTAMP)
print("Current date   :", TODAY.date())
print("Reference date :", END_DATE.date())
print("Start date     :", START_DATE.date())
print("Save outputs   :", SAVE_OUTPUTS)
print("YFinance       :", yf.__version__)

# =============================================================================
# 04. API CONFIGURATION
# =============================================================================

SGS_BASE = "https://api.bcb.gov.br/dados/serie"

PTAX_BASE = (
    "https://olinda.bcb.gov.br/olinda/servico/"
    "PTAX/versao/v1/odata/"
)

SIDRA_BASE = "https://apisidra.ibge.gov.br/values/"

IPEA_BASE = "https://www.ipeadata.gov.br/api/odata4/"

session = requests.Session()

retry = Retry(
    total=1,
    connect=1,
    read=1,
    status=1,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    raise_on_status=False
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry)
)

# =============================================================================
# 05. DATA CONTAINERS
# =============================================================================

macro_data = {}
macro_metadata = {}
extraction_errors = []
source_attempts = []
source_health = {}
generated_plots = []

ptax_diagnostics = {}
missing_value_diagnostics = []
ipea_catalog = None

# =============================================================================
# 06. GENERAL UTILITIES
# =============================================================================

def normalize_text(value):

    text = unicodedata.normalize("NFKD", str(value))

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return " ".join(text.lower().split())


def get_json(url, params=None):

    response = session.get(
        url,
        params=params,
        timeout=TIMEOUT
    )

    if response.status_code != 200:

        raise RuntimeError(
            f"HTTP {response.status_code} | "
            f"{response.text[:350]}"
        )

    try:

        return response.json()

    except ValueError:

        raise RuntimeError(
            f"Invalid JSON | {response.text[:350]}"
        )


def get_odata(url, params=None):

    records = []
    visited = set()

    while url:

        if url in visited:

            raise RuntimeError(
                "Pagination loop detected"
            )

        visited.add(url)

        payload = get_json(url, params)

        if not isinstance(payload, dict):

            raise ValueError(
                "Unexpected OData response"
            )

        if "value" not in payload:

            raise ValueError(
                "OData value field missing"
            )

        records.extend(payload["value"])

        next_url = payload.get("@odata.nextLink")

        url = (
            urljoin(url, next_url)
            if next_url else None
        )

        params = None

    return pd.DataFrame(records)


def register_error(indicator, source, error):

    extraction_errors.append({

        "INDICATOR": indicator,
        "SOURCE": source,
        "ERROR": str(error)

    })

    print(f"[ERROR] {indicator} | {source}")
    print(str(error)[:500])


def daily_to_annual(series):

    return (
        (1 + series / 100) ** TRADING_DAYS - 1
    ) * 100


def annual_to_daily(series):

    return (
        (1 + series / 100) ** (1 / TRADING_DAYS) - 1
    ) * 100

# =============================================================================
# 07. SERIES VALIDATION
# =============================================================================

def register_series(
    indicator,
    series,
    source,
    source_code,
    frequency,
    unit,
    fallback=False,
    transformation="NONE",
    original_frequency=None
):

    series = pd.Series(series).copy()

    series.index = pd.to_datetime(
        series.index,
        errors="coerce"
    )

    if series.index.tz is not None:

        series.index = series.index.tz_localize(None)

    if series.index.isna().any():

        raise ValueError(
            "Invalid reference dates"
        )

    series.index = series.index.normalize()

    if frequency in ["Monthly", "Rolling Quarter"]:

        series.index = (
            series.index.to_period("M")
            .to_timestamp(how="end")
            .normalize()
        )

    series = pd.to_numeric(
        series,
        errors="coerce"
    )

    series = series.sort_index()

    series = series.loc[
        (series.index >= START_DATE)
        & (series.index <= END_DATE)
    ]

    if series.empty:

        raise ValueError(
            "Empty historical series"
        )

    if series.index.duplicated().any():

        raise ValueError(
            "Duplicate reference dates"
        )

    if series.isna().any():

        raise ValueError(
            "Unresolved missing observations"
        )

    if not np.isfinite(series.to_numpy()).all():

        raise ValueError(
            "Non-finite observations"
        )

    if frequency == "Daily":

        # Standardize market datasets to weekdays.
        # Calendar-day policy rates retain their original
        # frequency in metadata.

        series = series.loc[
            series.index.dayofweek < 5
        ]

        expected = len(
            pd.bdate_range(
                START_DATE,
                END_DATE
            )
        )

        coverage = len(series) / max(expected, 1)

        freshness_days = max(
            len(
                pd.bdate_range(
                    series.index.max(),
                    END_DATE
                )
            ) - 1,
            0
        )

        quality = (
            "PASSED_BASIC_CHECKS"
            if coverage >= 0.85
            and freshness_days <= 5
            else "REVIEW_COVERAGE_OR_FRESHNESS"
        )

    elif frequency in ["Monthly", "Rolling Quarter"]:

        expected = len(
            pd.period_range(
                START_DATE,
                END_DATE,
                freq="M"
            )
        )

        coverage = len(series) / max(expected, 1)

        freshness_days = (
            END_DATE - series.index.max()
        ).days

        quality = (
            "PASSED_BASIC_CHECKS"
            if coverage >= 0.85
            and freshness_days <= 120
            else "REVIEW_COVERAGE_OR_FRESHNESS"
        )

    else:

        expected = len(
            pd.period_range(
                START_DATE,
                END_DATE,
                freq="Q"
            )
        )

        coverage = len(series) / max(expected, 1)

        freshness_days = (
            END_DATE - series.index.max()
        ).days

        quality = (
            "PASSED_BASIC_CHECKS"
            if coverage >= 0.85
            and freshness_days <= 180
            else "REVIEW_COVERAGE_OR_FRESHNESS"
        )

    if series.empty:

        raise ValueError(
            "No valid observations after calendar filtering"
        )

    series.name = indicator

    macro_data[indicator] = series

    macro_metadata[indicator] = {

        "INDICATOR": indicator,
        "SOURCE": source,
        "SOURCE_CODE": source_code,
        "FREQUENCY": frequency,
        "ORIGINAL_FREQUENCY": (
            original_frequency or frequency
        ),
        "UNIT": unit,
        "FALLBACK_USED": fallback,
        "TRANSFORMATION": transformation,
        "COLLECTION_TIMESTAMP": COLLECTION_TIMESTAMP,
        "OBSERVATIONS": len(series),
        "FIRST_DATE": series.index.min(),
        "LAST_DATE": series.index.max(),
        "COVERAGE": coverage,
        "FRESHNESS_DAYS": freshness_days,
        "MIN_VALUE": float(series.min()),
        "MAX_VALUE": float(series.max()),
        "QUALITY_STATUS": quality

    }

    print(f"[SUCCESS] {indicator}")
    print("Source       :", source)
    print("Code         :", source_code)
    print("Observations :", len(series))
    print("First date   :", series.index.min().date())
    print("Last date    :", series.index.max().date())
    print("Coverage     :", f"{coverage:.2%}")
    print("Unit         :", unit)
    print("Quality      :", quality)


def try_source(
    indicator,
    source,
    source_code,
    extractor,
    frequency,
    unit,
    fallback=False,
    transformation="NONE",
    original_frequency=None
):

    try:

        series = extractor()

        register_series(

            indicator=indicator,
            series=series,
            source=source,
            source_code=source_code,
            frequency=frequency,
            unit=unit,
            fallback=fallback,
            transformation=transformation,
            original_frequency=original_frequency

        )

        source_attempts.append({

            "INDICATOR": indicator,
            "SOURCE": source,
            "STATUS": "SUCCESS"

        })

        return True

    except Exception as error:

        register_error(
            indicator,
            source,
            error
        )

        source_attempts.append({

            "INDICATOR": indicator,
            "SOURCE": source,
            "STATUS": "FAILED"

        })

        return False

# =============================================================================
# 08. SOURCE HEALTH CHECK
# =============================================================================

print("\n" + "=" * 90)
print("SOURCE HEALTH CHECK")
print("=" * 90)

try:

    test = get_json(

        f"{SGS_BASE}/bcdata.sgs.432/dados/ultimos/5",

        {"formato": "json"}

    )

    if not isinstance(test, list) or not test:

        raise ValueError(
            "Unexpected SGS response"
        )

    source_health["BCB SGS"] = True

except Exception as error:

    source_health["BCB SGS"] = False

    print(
        "SGS health check:",
        str(error)[:200]
    )

print("BCB SGS:", source_health["BCB SGS"])

try:

    ipea_catalog = get_odata(
        IPEA_BASE + "Metadados"
    )

    if "SERCODIGO" not in ipea_catalog.columns:

        raise ValueError(
            "Invalid IPEADATA catalog"
        )

    source_health["IPEADATA"] = True

    print(
        "IPEADATA metadata records:",
        len(ipea_catalog)
    )

except Exception as error:

    source_health["IPEADATA"] = False

    print(
        "IPEADATA health check:",
        str(error)[:200]
    )

# =============================================================================
# 09. SGS EXTRACTION
# =============================================================================

def extract_sgs(series_code):

    frames = []

    for year in range(
        START_DATE.year,
        END_DATE.year + 1
    ):

        period_start = max(

            START_DATE,

            pd.Timestamp(
                year=year,
                month=1,
                day=1
            )

        )

        period_end = min(

            END_DATE,

            pd.Timestamp(
                year=year,
                month=12,
                day=31
            )

        )

        payload = get_json(

            f"{SGS_BASE}/bcdata.sgs.{series_code}/dados",

            {

                "formato": "json",

                "dataInicial":
                    period_start.strftime("%d/%m/%Y"),

                "dataFinal":
                    period_end.strftime("%d/%m/%Y")

            }

        )

        if payload:

            frames.append(
                pd.DataFrame(payload)
            )

    if not frames:

        raise ValueError(
            "Empty SGS series"
        )

    df = pd.concat(
        frames,
        ignore_index=True
    )

    df["DATE"] = pd.to_datetime(

        df["data"],
        format="%d/%m/%Y",
        errors="coerce"

    )

    df["VALUE"] = pd.to_numeric(

        df["valor"],
        errors="coerce"

    )

    return df.set_index("DATE")["VALUE"]

# =============================================================================
# 10. IPEADATA EXTRACTION - CORRECTED MISSING VALUE PROCESSING
# =============================================================================

def extract_ipea(
    series_code,
    expected_frequency,
    expected_units,
    allow_missing_daily=False
):

    if ipea_catalog is None:

        raise ValueError(
            "IPEADATA catalog unavailable"
        )

    metadata = ipea_catalog.loc[
        ipea_catalog["SERCODIGO"].eq(series_code)
    ]

    if len(metadata) != 1:

        raise ValueError(
            f"Series metadata not uniquely identified: {series_code}"
        )

    metadata = metadata.iloc[0]

    name = metadata.get("SERNOME", "")
    frequency = metadata.get("PERNOME", "")
    unit = metadata.get("UNINOME", "")
    source = metadata.get("FNTNOME", "")

    print("IPEADATA name      :", name)
    print("Original source    :", source)
    print("Original frequency :", frequency)
    print("Original unit      :", unit)

    if normalize_text(frequency) != normalize_text(
        expected_frequency
    ):

        raise ValueError(
            "Unexpected series frequency"
        )

    allowed_units = [

        normalize_text(item)

        for item in expected_units

    ]

    if normalize_text(unit) not in allowed_units:

        raise ValueError(
            f"Unexpected IPEADATA unit: {unit}"
        )

    safe_code = series_code.replace("'", "''")

    df = get_odata(

        IPEA_BASE
        + f"Metadados('{safe_code}')/Valores"

    )

    required = {
        "VALDATA",
        "VALVALOR"
    }

    if not required.issubset(df.columns):

        raise ValueError(
            "Unexpected IPEADATA response"
        )

    df["DATE"] = pd.to_datetime(

        df["VALDATA"].astype(str).str[:10],

        format="%Y-%m-%d",

        errors="coerce"

    )

    df["VALUE"] = pd.to_numeric(

        df["VALVALOR"],

        errors="coerce"

    )

    df = df.loc[

        (df["DATE"] >= START_DATE)

        & (df["DATE"] <= END_DATE)

    ].copy()

    if df.empty:

        raise ValueError(
            "No observations in requested period"
        )

    missing = df.loc[
        df["VALUE"].isna()
    ].copy()

    print("Raw observations:", len(df))
    print("Missing values  :", len(missing))

    if not missing.empty:

        missing["WEEKDAY"] = (
            missing["DATE"].dt.day_name()
        )

        missing["IS_WEEKEND"] = (
            missing["DATE"].dt.dayofweek >= 5
        )

        weekend_missing = int(
            missing["IS_WEEKEND"].sum()
        )

        weekday_missing = (
            len(missing) - weekend_missing
        )

        print("Missing on weekends:", weekend_missing)
        print("Missing on weekdays:", weekday_missing)

        print(
            missing[
                ["DATE", "WEEKDAY", "VALVALOR"]
            ].head(20).to_string(index=False)
        )

        for _, row in missing.iterrows():

            missing_value_diagnostics.append({

                "SOURCE": "IPEADATA",
                "SERIES_CODE": series_code,
                "DATE": row["DATE"],
                "WEEKDAY": row["WEEKDAY"],
                "IS_WEEKEND": row["IS_WEEKEND"],
                "ORIGINAL_VALUE": row["VALVALOR"]

            })

        if not allow_missing_daily:

            raise ValueError(
                "Missing observations require review"
            )

        # Remove missing observations, but do not
        # interpolate or fabricate historical rates.

        df = df.dropna(
            subset=["VALUE"]
        )

        print(
            "Missing observations excluded without imputation."
        )

    df = df.drop_duplicates(
        subset=["DATE", "VALUE"]
    )

    if df["DATE"].duplicated().any():

        raise ValueError(
            "Conflicting IPEADATA observations"
        )

    series = (
        df.set_index("DATE")["VALUE"]
        .sort_index()
    )

    if series.empty:

        raise ValueError(
            "No valid IPEADATA observations"
        )

    print("Valid observations:", len(series))

    return series

# =============================================================================
# 11. SELIC EFFECTIVE RATE
# =============================================================================

print("\n" + "=" * 90)
print("SELIC - EFFECTIVE INTEREST RATE")
print("=" * 90)

selic_success = False

if source_health["IPEADATA"]:

    selic_success = try_source(

        indicator="SELIC_ANNUALIZED",

        source="IPEADATA",

        source_code="GM366_TJOVER366",

        extractor=lambda: extract_ipea(

            "GM366_TJOVER366",

            "Diária",

            ["(% a.a.)"],

            allow_missing_daily=True

        ),

        frequency="Daily",

        unit="% per year"

    )

if (
    not selic_success
    and source_health["BCB SGS"]
):

    selic_success = try_source(

        indicator="SELIC_ANNUALIZED",

        source="BCB SGS",

        source_code=11,

        extractor=lambda: daily_to_annual(
            extract_sgs(11)
        ),

        frequency="Daily",

        unit="% per year",

        fallback=True,

        transformation="DAILY_TO_ANNUAL_252"

    )

if "SELIC_ANNUALIZED" in macro_data:

    try_source(

        indicator="SELIC_DAILY",

        source=macro_metadata[
            "SELIC_ANNUALIZED"
        ]["SOURCE"],

        source_code=macro_metadata[
            "SELIC_ANNUALIZED"
        ]["SOURCE_CODE"],

        extractor=lambda: annual_to_daily(
            macro_data["SELIC_ANNUALIZED"]
        ),

        frequency="Daily",

        unit="% per day",

        transformation="ANNUAL_TO_DAILY_252"

    )

# =============================================================================
# 12. SELIC TARGET, IGPM AND ECONOMIC ACTIVITY
# =============================================================================

print("\n" + "=" * 90)
print("MONETARY AND ECONOMIC INDICATORS")
print("=" * 90)

IPEA_INDICATORS = {

    "SELIC_TARGET": {

        "code": "BM366_TJOVER366",

        "original_frequency": "Diária",

        "original_units": ["(% a.a.)"],

        "frequency": "Daily",

        "unit": "% per year",

        "sgs_code": 432

    },

    "IGPM": {

        "code": "IGP12_IGPMG12",

        "original_frequency": "Mensal",

        "original_units": ["(% a.m.)"],

        "frequency": "Monthly",

        "unit": "% per month",

        "sgs_code": 189

    },

    "IBC_BR": {

        "code": "SGS12_IBCBR12",

        "original_frequency": "Mensal",

        "original_units": ["-"],

        "frequency": "Monthly",

        "unit": "Index (2022=100)",

        "sgs_code": 24364

    },

    "IBC_BR_SEASONALLY_ADJUSTED": {

        "code": "SGS12_IBCBRDESSAZ12",

        "original_frequency": "Mensal",

        "original_units": ["-"],

        "frequency": "Monthly",

        "unit": "Index (2022=100)",

        "sgs_code": None

    }

}

for indicator, config in IPEA_INDICATORS.items():

    print("\nDownloading:", indicator)

    success = False

    if source_health["IPEADATA"]:

        success = try_source(

            indicator=indicator,

            source="IPEADATA",

            source_code=config["code"],

            extractor=lambda c=config: extract_ipea(

                c["code"],

                c["original_frequency"],

                c["original_units"],

                allow_missing_daily=(
                    c["frequency"] == "Daily"
                )

            ),

            frequency=config["frequency"],

            unit=config["unit"],

            original_frequency=(
                "Calendar Daily"
                if indicator == "SELIC_TARGET"
                else config["frequency"]
            )

        )

    if (

        not success

        and source_health["BCB SGS"]

        and config["sgs_code"] is not None

    ):

        try_source(

            indicator=indicator,

            source="BCB SGS",

            source_code=config["sgs_code"],

            extractor=lambda c=config: extract_sgs(
                c["sgs_code"]
            ),

            frequency=config["frequency"],

            unit=config["unit"],

            fallback=True

        )

# =============================================================================
# 13. CDI - DAILY AND ANNUALIZED
# =============================================================================

print("\n" + "=" * 90)
print("CDI - INTERBANK INTEREST RATE")
print("=" * 90)


def extract_cdi_ipea():

    series = extract_ipea(

        "SGS366_CDI366",

        "Diária",

        ["(%)", "%"],

        allow_missing_daily=True

    )

    print("CDI minimum:", series.min())
    print("CDI median :", series.median())
    print("CDI maximum:", series.max())

    # Plausibility check for daily percentage rates.
    # This is not a substitute for official documentation.

    if (series < 0).any():

        raise ValueError(
            "Unexpected negative CDI observations"
        )

    if series.median() >= 0.5:

        raise ValueError(
            "CDI rate basis requires additional review"
        )

    print("Latest CDI daily observations:")
    print(series.tail(5))

    print("Latest CDI annualized observations:")
    print(daily_to_annual(series).tail(5))

    return series


cdi_success = False

if source_health["BCB SGS"]:

    cdi_success = try_source(

        indicator="CDI_DAILY",

        source="BCB SGS",

        source_code=12,

        extractor=lambda: extract_sgs(12),

        frequency="Daily",

        unit="% per day"

    )

if (
    not cdi_success
    and source_health["IPEADATA"]
):

    cdi_success = try_source(

        indicator="CDI_DAILY",

        source="IPEADATA",

        source_code="SGS366_CDI366",

        extractor=extract_cdi_ipea,

        frequency="Daily",

        unit="% per day",

        fallback=True,

        transformation="DAILY_BASIS_INFERRED"

    )

    if cdi_success:

        macro_metadata[
            "CDI_DAILY"
        ]["QUALITY_STATUS"] = (
            "REVIEW_RATE_BASIS"
        )

if "CDI_DAILY" in macro_data:

    try_source(

        indicator="CDI_ANNUALIZED",

        source=macro_metadata[
            "CDI_DAILY"
        ]["SOURCE"],

        source_code=macro_metadata[
            "CDI_DAILY"
        ]["SOURCE_CODE"],

        extractor=lambda: daily_to_annual(
            macro_data["CDI_DAILY"]
        ),

        frequency="Daily",

        unit="% per year",

        transformation="DAILY_TO_ANNUAL_252"

    )

    if (
        macro_metadata["CDI_DAILY"]["QUALITY_STATUS"]
        != "PASSED_BASIC_CHECKS"
    ):

        macro_metadata[
            "CDI_ANNUALIZED"
        ]["QUALITY_STATUS"] = (
            "REVIEW_RATE_BASIS"
        )

# =============================================================================
# 14. SIDRA EXTRACTION
# =============================================================================

def extract_sidra(
    table,
    variable,
    frequency,
    classification=""
):

    url = (

        SIDRA_BASE

        + f"t/{table}/n1/1/v/{variable}/p/all"

        + classification

    )

    payload = get_json(url)

    if not isinstance(payload, list) or len(payload) < 2:

        raise ValueError(
            "Empty SIDRA response"
        )

    header = payload[0]

    df = pd.DataFrame(payload[1:])

    period_columns = [

        key

        for key, value in header.items()

        if key.endswith("C")

        and any(

            term in normalize_text(value)

            for term in [
                "mes",
                "trimestre",
                "periodo"
            ]

        )

    ]

    if len(period_columns) != 1:

        raise ValueError(
            f"Ambiguous SIDRA period columns: {period_columns}"
        )

    codes = df[period_columns[0]].astype(str)

    if frequency == "Quarterly":

        dates = [

            pd.Period(

                year=int(code[:4]),

                quarter=int(code[4:]),

                freq="Q"

            ).end_time.normalize()

            for code in codes

        ]

    else:

        dates = (

            pd.to_datetime(

                codes,

                format="%Y%m",

                errors="coerce"

            )

            + pd.offsets.MonthEnd(0)

        )

    df["DATE"] = dates

    df["VALUE"] = pd.to_numeric(

        df["V"],

        errors="coerce"

    )

    for key, value in header.items():

        if (

            key.endswith("N")

            and "variavel" in normalize_text(value)

        ):

            print(
                "SIDRA variable:",
                df[key].unique().tolist()
            )

    if "MN" in df.columns:

        print(
            "SIDRA unit:",
            df["MN"].unique().tolist()
        )

    return df.set_index("DATE")["VALUE"]

# =============================================================================
# 15. IBGE ECONOMIC INDICATORS
# =============================================================================

print("\n" + "=" * 90)
print("IBGE - ECONOMIC INDICATORS")
print("=" * 90)

IBGE_INDICATORS = {

    "IPCA": {

        "table": 1737,

        "variable": 63,

        "classification": "",

        "frequency": "Monthly",

        "unit": "% per month"

    },

    "GDP_QUARTERLY": {

        "table": 5932,

        "variable": 6561,

        "classification": "/c11255/90707",

        "frequency": "Quarterly",

        "unit": "% year over year"

    },

    "UNEMPLOYMENT": {

        "table": 6381,

        "variable": 4099,

        "classification": "",

        "frequency": "Rolling Quarter",

        "unit": "%"

    },

    "INDUSTRIAL_PRODUCTION": {

        "table": 8888,

        "variable": 12606,

        "classification": "/c544/129314",

        "frequency": "Monthly",

        "unit": "Index (2022=100)"

    }

}

for indicator, config in IBGE_INDICATORS.items():

    success = try_source(

        indicator=indicator,

        source="IBGE SIDRA",

        source_code=(
            f"{config['table']}/{config['variable']}"
        ),

        extractor=lambda c=config: extract_sidra(

            c["table"],

            c["variable"],

            c["frequency"],

            c["classification"]

        ),

        frequency=config["frequency"],

        unit=config["unit"]

    )

    if (

        indicator == "IPCA"

        and not success

        and source_health["BCB SGS"]

    ):

        try_source(

            indicator="IPCA",

            source="BCB SGS",

            source_code=433,

            extractor=lambda: extract_sgs(433),

            frequency="Monthly",

            unit="% per month",

            fallback=True

        )

# =============================================================================
# 16. PTAX CURRENCY CATALOG
# =============================================================================

print("\n" + "=" * 90)
print("BCB PTAX - CURRENCY CATALOG")
print("=" * 90)

PTAX_CURRENCIES = [

    "USD",
    "EUR",
    "GBP",
    "CHF",
    "JPY"

]

available_ptax_currencies = None

try:

    df_ptax_currencies = get_odata(

        PTAX_BASE + "Moedas",

        {"$format": "json"}

    )

    print(
        df_ptax_currencies.to_string(index=False)
    )

    if "simbolo" in df_ptax_currencies.columns:

        available_ptax_currencies = set(

            df_ptax_currencies["simbolo"]

            .astype(str)

            .str.upper()

        )

except Exception as error:

    print(
        "PTAX currency catalog unavailable:",
        str(error)[:300]
    )

# =============================================================================
# 17. PTAX REQUEST
# =============================================================================

def request_ptax(
    currency,
    period_start,
    period_end
):

    if currency == "USD":

        endpoint = (

            "CotacaoDolarPeriodo("

            "dataInicial=@dataInicial,"

            "dataFinalCotacao=@dataFinalCotacao)"

        )

        params = {

            "@dataInicial":
                f"'{period_start.strftime('%m-%d-%Y')}'",

            "@dataFinalCotacao":
                f"'{period_end.strftime('%m-%d-%Y')}'",

            "$format": "json"

        }

    else:

        endpoint = (

            "CotacaoMoedaPeriodo("

            "moeda=@moeda,"

            "dataInicial=@dataInicial,"

            "dataFinalCotacao=@dataFinalCotacao)"

        )

        params = {

            "@moeda": f"'{currency}'",

            "@dataInicial":
                f"'{period_start.strftime('%m-%d-%Y')}'",

            "@dataFinalCotacao":
                f"'{period_end.strftime('%m-%d-%Y')}'",

            "$format": "json"

        }

    return get_odata(

        PTAX_BASE + endpoint,

        params

    )

# =============================================================================
# 18. PTAX HISTORICAL PROCESSING
# =============================================================================

def extract_ptax(currency):

    if (

        available_ptax_currencies is not None

        and currency not in available_ptax_currencies

    ):

        raise ValueError(
            f"{currency} not listed in PTAX catalog"
        )

    frames = []

    months = pd.period_range(

        START_DATE,

        END_DATE,

        freq="M"

    )

    for month in months:

        period_start = max(

            START_DATE,

            month.start_time.normalize()

        )

        period_end = min(

            END_DATE,

            month.end_time.normalize()

        )

        df_month = request_ptax(

            currency,

            period_start,

            period_end

        )

        if not df_month.empty:

            frames.append(df_month)

    if not frames:

        raise ValueError(
            f"No PTAX observations for {currency}"
        )

    df = pd.concat(

        frames,

        ignore_index=True

    )

    print("Raw PTAX records:", len(df))

    required = {

        "dataHoraCotacao",

        "cotacaoVenda"

    }

    if not required.issubset(df.columns):

        raise ValueError(
            "Unexpected PTAX response"
        )

    ptax_diagnostics[currency] = df.copy()

    if "tipoBoletim" in df.columns:

        print("Bulletin types:")

        print(

            df["tipoBoletim"]

            .value_counts(dropna=False)

            .to_string()

        )

        df["BULLETIN"] = (

            df["tipoBoletim"].map(normalize_text)

        )

        df = df.loc[

            df["BULLETIN"].isin({

                "fechamento",

                "fechamento ptax"

            })

        ].copy()

        if df.empty:

            raise ValueError(
                "Official closing bulletin not identified"
            )

    elif currency != "USD":

        raise ValueError(
            "Bulletin type unavailable"
        )

    df["TIMESTAMP"] = pd.to_datetime(

        df["dataHoraCotacao"],

        format="mixed",

        errors="coerce"

    )

    if df["TIMESTAMP"].isna().any():

        raise ValueError(
            "Invalid PTAX timestamps"
        )

    df["DATE"] = df["TIMESTAMP"].dt.normalize()

    df["VALUE"] = pd.to_numeric(

        df["cotacaoVenda"],

        errors="coerce"

    )

    if df["VALUE"].isna().any():

        raise ValueError(
            "Invalid PTAX selling rates"
        )

    if (df["VALUE"] <= 0).any():

        raise ValueError(
            "Non-positive PTAX rates"
        )

    df = df.loc[

        (df["DATE"] >= START_DATE)

        & (df["DATE"] <= END_DATE)

    ].copy()

    before = len(df)

    df = df.drop_duplicates(

        subset=["DATE", "VALUE"]

    )

    print(
        "Identical observations removed:",
        before - len(df)
    )

    if df["DATE"].duplicated().any():

        conflicts = df.loc[
            df["DATE"].duplicated(keep=False)
        ]

        print(
            conflicts.head(20).to_string(index=False)
        )

        raise ValueError(
            "Conflicting PTAX observations"
        )

    series = (

        df.set_index("DATE")["VALUE"]

        .sort_index()

    )

    if series.empty:

        raise ValueError(
            "Empty closing PTAX series"
        )

    print("Latest official PTAX observations:")
    print(series.tail(5))

    return series

# =============================================================================
# 19. OFFICIAL FOREIGN EXCHANGE RATES
# =============================================================================

print("\n" + "=" * 90)
print("FOREIGN EXCHANGE - OFFICIAL DAILY PTAX")
print("=" * 90)

for currency in PTAX_CURRENCIES:

    indicator = f"{currency}_BRL_PTAX"

    print("\nDownloading:", indicator)

    try_source(

        indicator=indicator,

        source="BCB PTAX",

        source_code=currency,

        extractor=lambda c=currency: extract_ptax(c),

        frequency="Daily",

        unit=f"BRL per {currency}"

    )

# =============================================================================
# 20. YAHOO FINANCE MARKET EXTRACTION
# =============================================================================

yf.config.debug.hide_exceptions = False


def extract_yahoo_close(ticker):

    df = yf.Ticker(ticker).history(

        start=START_DATE.strftime("%Y-%m-%d"),

        end=YAHOO_END_DATE.strftime("%Y-%m-%d"),

        interval="1d",

        auto_adjust=False,

        actions=False,

        timeout=TIMEOUT

    )

    if df.empty:

        raise ValueError(
            f"Empty market history: {ticker}"
        )

    if "Close" not in df.columns:

        raise ValueError(
            "Closing price unavailable"
        )

    series = df["Close"].copy()

    series.index = pd.to_datetime(
        series.index
    )

    if series.index.tz is not None:

        series.index = (
            series.index.tz_localize(None)
        )

    series.index = series.index.normalize()

    series = series.sort_index()

    series = series.loc[

        (series.index >= START_DATE)

        & (series.index <= END_DATE)

    ]

    return series

# =============================================================================
# 21. CHINESE YUAN - ALTERNATIVE MARKET SOURCE
# =============================================================================

print("\n" + "=" * 90)
print("CHINESE YUAN - MARKET EXCHANGE RATE")
print("=" * 90)

print(
    "CNY is not listed in the queried PTAX currency catalog."
)

print(
    "Using a separately identified market exchange rate."
)


def extract_positive_yahoo_fx(ticker):

    series = extract_yahoo_close(ticker)

    if series.isna().any():

        raise ValueError(
            "Missing FX observations"
        )

    if (series <= 0).any():

        raise ValueError(
            "Invalid non-positive FX observations"
        )

    return series


cny_success = try_source(

    indicator="CNY_BRL_MARKET",

    source="Yahoo Finance",

    source_code="CNYBRL=X",

    extractor=lambda: extract_positive_yahoo_fx(
        "CNYBRL=X"
    ),

    frequency="Daily",

    unit="BRL per CNY"

)

# Alternative: derive a market cross-rate using
# USD/BRL and USD/CNY from the same market provider.

if not cny_success:

    print(
        "Direct CNY/BRL unavailable. "
        "Attempting USD cross-rate."
    )

    def extract_cny_cross():

        usd_brl = extract_positive_yahoo_fx(
            "BRL=X"
        )

        usd_cny = extract_positive_yahoo_fx(
            "CNY=X"
        )

        aligned = pd.concat(

            [

                usd_brl.rename("USD_BRL"),

                usd_cny.rename("USD_CNY")

            ],

            axis=1,

            join="inner"

        ).dropna()

        if aligned.empty:

            raise ValueError(
                "No overlapping FX observations"
            )

        cross = (

            aligned["USD_BRL"]

            / aligned["USD_CNY"]

        )

        print(
            "Cross-rate formula: USD/BRL divided by USD/CNY"
        )

        print(cross.tail(5))

        return cross

    cny_success = try_source(

        indicator="CNY_BRL_MARKET",

        source="Yahoo Finance - Derived Cross Rate",

        source_code="BRL=X / CNY=X",

        extractor=extract_cny_cross,

        frequency="Daily",

        unit="BRL per CNY",

        fallback=True,

        transformation="USD_BRL_DIVIDED_BY_USD_CNY"

    )

if cny_success:

    macro_metadata[
        "CNY_BRL_MARKET"
    ]["QUALITY_STATUS"] = (
        "REVIEW_MARKET_FX_CONVENTION"
    )

# =============================================================================
# 22. OPTIONAL USD CROSS-SOURCE VALIDATION
# =============================================================================

if source_health["BCB SGS"]:

    try_source(

        indicator="USD_BRL_SGS",

        source="BCB SGS",

        source_code=1,

        extractor=lambda: extract_sgs(1),

        frequency="Daily",

        unit="BRL per USD"

    )

else:

    print(
        "\nUSD SGS cross-validation skipped."
    )

# =============================================================================
# 23. INTERNATIONAL COMMODITIES
# =============================================================================

print("\n" + "=" * 90)
print("INTERNATIONAL COMMODITIES")
print("=" * 90)

COMMODITIES = {

    "BRENT": {

        "ticker": "BZ=F",

        "unit": "USD per barrel"

    },

    "WTI": {

        "ticker": "CL=F",

        "unit": "USD per barrel"

    },

    "GOLD": {

        "ticker": "GC=F",

        "unit": "USD per troy ounce"

    },

    "COPPER": {

        "ticker": "HG=F",

        "unit": "USD per pound"

    }

}

for indicator, config in COMMODITIES.items():

    try_source(

        indicator=indicator,

        source="Yahoo Finance",

        source_code=config["ticker"],

        extractor=lambda c=config: extract_yahoo_close(
            c["ticker"]
        ),

        frequency="Daily",

        unit=config["unit"]

    )

# =============================================================================
# 24. SELIC AND CDI CONSISTENCY CHECK
# =============================================================================

print("\n" + "=" * 90)
print("INTEREST RATE CONSISTENCY CHECK")
print("=" * 90)

rate_indicators = [

    "SELIC_ANNUALIZED",

    "SELIC_TARGET",

    "CDI_ANNUALIZED"

]

available_rates = {

    indicator: macro_data[indicator]

    for indicator in rate_indicators

    if indicator in macro_data

}

if available_rates:

    df_rate_comparison = pd.concat(

        available_rates,

        axis=1

    ).sort_index()

    print(
        df_rate_comparison.tail(10).to_string()
    )

    if {

        "SELIC_ANNUALIZED",

        "CDI_ANNUALIZED"

    }.issubset(df_rate_comparison.columns):

        paired = df_rate_comparison[

            [

                "SELIC_ANNUALIZED",

                "CDI_ANNUALIZED"

            ]

        ].dropna()

        if not paired.empty:

            rate_difference = (

                paired["SELIC_ANNUALIZED"]

                - paired["CDI_ANNUALIZED"]

            ).abs()

            print(

                "Median Selic/CDI difference (pp):",

                round(
                    rate_difference.median(),
                    6
                )

            )

else:

    df_rate_comparison = pd.DataFrame()

# =============================================================================
# 25. DERIVED ECONOMIC INDICATORS
# =============================================================================

derived = {}

for indicator in [

    "SELIC_ANNUALIZED",

    "CDI_ANNUALIZED"

]:

    if indicator in macro_data:

        if (

            macro_metadata[indicator]["QUALITY_STATUS"]

            == "PASSED_BASIC_CHECKS"

        ):

            derived[indicator] = macro_data[indicator]

if "IPCA" in macro_data:

    ipca = macro_data["IPCA"].copy()

    ipca.index = ipca.index.to_period("M")

    full_months = pd.period_range(

        ipca.index.min(),

        ipca.index.max(),

        freq="M"

    )

    ipca = ipca.reindex(full_months)

    ipca_12m = (

        (1 + ipca / 100)

        .rolling(12, min_periods=12)

        .apply(np.prod, raw=True)

        - 1

    ) * 100

    ipca_12m.index = (

        ipca_12m.index

        .to_timestamp(how="end")

        .normalize()

    )

    derived["IPCA_12M"] = ipca_12m

if derived:

    df_macro_derived = pd.concat(

        derived,

        axis=1

    ).sort_index()

else:

    df_macro_derived = pd.DataFrame()

# =============================================================================
# 26. EXPECTED INDICATORS
# =============================================================================

CORE_INDICATORS = [

    "SELIC_DAILY",

    "SELIC_TARGET",

    "CDI_DAILY",

    "IPCA",

    "IGPM",

    "IBC_BR",

    "USD_BRL_PTAX",

    "EUR_BRL_PTAX",

    "GBP_BRL_PTAX",

    "CHF_BRL_PTAX",

    "JPY_BRL_PTAX",

    "CNY_BRL_MARKET",

    "GDP_QUARTERLY",

    "UNEMPLOYMENT",

    "INDUSTRIAL_PRODUCTION",

    "BRENT",

    "WTI",

    "GOLD",

    "COPPER"

]

ADDITIONAL_INDICATORS = [

    "SELIC_ANNUALIZED",

    "CDI_ANNUALIZED",

    "IBC_BR_SEASONALLY_ADJUSTED",

    "USD_BRL_SGS"

]

expected_names = (

    CORE_INDICATORS

    + ADDITIONAL_INDICATORS

)

missing_indicators = [

    indicator

    for indicator in CORE_INDICATORS

    if indicator not in macro_data

]

review_indicators = [

    indicator

    for indicator, metadata in macro_metadata.items()

    if metadata["QUALITY_STATUS"]

    != "PASSED_BASIC_CHECKS"

]

df_macro_coverage = pd.DataFrame({

    "INDICATOR": expected_names,

    "REQUIRED": [

        indicator in CORE_INDICATORS

        for indicator in expected_names

    ],

    "AVAILABLE": [

        indicator in macro_data

        for indicator in expected_names

    ],

    "SOURCE": [

        macro_metadata.get(

            indicator, {}

        ).get("SOURCE", "NOT AVAILABLE")

        for indicator in expected_names

    ],

    "QUALITY_STATUS": [

        macro_metadata.get(

            indicator, {}

        ).get("QUALITY_STATUS", "MISSING")

        for indicator in expected_names

    ]

})

# =============================================================================
# 27. CONSOLIDATED DATA QUALITY
# =============================================================================

df_macro_summary = pd.DataFrame(

    list(macro_metadata.values())

)

df_macro_errors = pd.DataFrame(

    extraction_errors

)

df_source_attempts = pd.DataFrame(

    source_attempts

)

df_missing_value_diagnostics = pd.DataFrame(

    missing_value_diagnostics

)

print("\n" + "=" * 90)
print("MACROECONOMIC DATA QUALITY SUMMARY")
print("=" * 90)

if not df_macro_summary.empty:

    print(

        df_macro_summary[

            [

                "INDICATOR",

                "SOURCE",

                "OBSERVATIONS",

                "FIRST_DATE",

                "LAST_DATE",

                "UNIT",

                "QUALITY_STATUS"

            ]

        ].to_string(index=False)

    )

# =============================================================================
# 28. LONG FORMAT DATASET
# =============================================================================

long_frames = []

for indicator, series in macro_data.items():

    metadata = macro_metadata[indicator]

    frame = series.rename("VALUE").reset_index()

    frame.columns = [

        "REFERENCE_DATE",

        "VALUE"

    ]

    frame["INDICATOR"] = indicator

    frame["SOURCE"] = metadata["SOURCE"]

    frame["SOURCE_CODE"] = metadata["SOURCE_CODE"]

    frame["FREQUENCY"] = metadata["FREQUENCY"]

    frame["UNIT"] = metadata["UNIT"]

    frame["QUALITY_STATUS"] = (
        metadata["QUALITY_STATUS"]
    )

    frame["TRANSFORMATION"] = (
        metadata["TRANSFORMATION"]
    )

    frame["COLLECTION_TIMESTAMP"] = (
        COLLECTION_TIMESTAMP
    )

    frame["PUBLICATION_DATE"] = pd.NaT

    long_frames.append(frame)

if long_frames:

    df_macro_long = pd.concat(

        long_frames,

        ignore_index=True

    )

else:

    df_macro_long = pd.DataFrame()

# =============================================================================
# 29. NATIVE FREQUENCY DATASETS
# =============================================================================

def build_frequency_dataset(
    frequency,
    validated_only=True
):

    selected = {

        indicator: series

        for indicator, series in macro_data.items()

        if (

            macro_metadata[indicator]["FREQUENCY"]

            == frequency

            and (

                not validated_only

                or macro_metadata[indicator]["QUALITY_STATUS"]

                == "PASSED_BASIC_CHECKS"

            )

        )

    }

    if not selected:

        return pd.DataFrame()

    return pd.concat(

        selected,

        axis=1

    ).sort_index()


df_macro_daily = build_frequency_dataset(
    "Daily"
)

df_macro_monthly = build_frequency_dataset(
    "Monthly"
)

df_macro_quarterly = build_frequency_dataset(
    "Quarterly"
)

df_macro_rolling_quarter = build_frequency_dataset(
    "Rolling Quarter"
)

df_macro_daily_all = build_frequency_dataset(

    "Daily",

    validated_only=False

)

# =============================================================================
# 30. PLOT UTILITIES
# =============================================================================

def finish_plot(fig, filename):

    fig.tight_layout()

    if SAVE_OUTPUTS:

        PLOTS_DIR.mkdir(

            parents=True,

            exist_ok=True

        )

        fig.savefig(

            PLOTS_DIR / filename,

            dpi=DPI,

            bbox_inches="tight",

            facecolor="white"

        )

        print("Plot saved:", filename)

    else:

        print("Plot preview:", filename)

    generated_plots.append(filename)

    plt.show()


def plot_indicators(

    indicators,

    title,

    ylabel,

    filename,

    normalize=False,

    include_review=False

):

    available = [

        indicator

        for indicator in indicators

        if (

            indicator in macro_data

            and (

                include_review

                or macro_metadata[indicator]["QUALITY_STATUS"]

                == "PASSED_BASIC_CHECKS"

            )

        )

    ]

    if not available:

        print("Plot skipped:", filename)

        return

    if normalize:

        common_dates = macro_data[
            available[0]
        ].dropna().index

        for indicator in available[1:]:

            common_dates = common_dates.intersection(

                macro_data[indicator].dropna().index

            )

        if common_dates.empty:

            print(
                "Plot skipped: no common reference dates"
            )

            return

        common_start = common_dates.min()

    fig, ax = plt.subplots(

        figsize=(15, 7)

    )

    for indicator in available:

        series = macro_data[indicator].dropna()

        if normalize:

            series = series.loc[
                series.index >= common_start
            ]

            if series.empty or series.iloc[0] == 0:

                continue

            series = (

                series / series.iloc[0]

            ) * 100

        review = (

            macro_metadata[indicator]["QUALITY_STATUS"]

            != "PASSED_BASIC_CHECKS"

        )

        label = (

            indicator + " [PROVISIONAL]"

            if review else indicator

        )

        ax.plot(

            series.index,

            series.values,

            linewidth=1.7,

            linestyle="--" if review else "-",

            label=label

        )

    ax.set_title(

        title,

        fontsize=16,

        fontweight="bold"

    )

    ax.set_xlabel("Reference Date")

    ax.set_ylabel(ylabel)

    ax.legend()

    ax.grid(True, alpha=0.25)

    finish_plot(fig, filename)

# =============================================================================
# 31. PLOT 10 - INTEREST RATES
# =============================================================================

plot_indicators(

    [

        "SELIC_ANNUALIZED",

        "SELIC_TARGET",

        "CDI_ANNUALIZED"

    ],

    "Brazilian Interest Rates",

    "Annualized Interest Rate (%)",

    "10_brazilian_interest_rates.png",

    include_review=True

)

# =============================================================================
# 32. PLOT 11 - INFLATION
# =============================================================================

plot_indicators(

    ["IPCA", "IGPM"],

    "Brazilian Monthly Inflation",

    "Monthly Inflation (%)",

    "11_brazilian_inflation.png"

)

# =============================================================================
# 33. PLOT 12 - ROLLING INFLATION
# =============================================================================

if "IPCA_12M" in df_macro_derived.columns:

    fig, ax = plt.subplots(

        figsize=(15, 7)

    )

    series = df_macro_derived[
        "IPCA_12M"
    ].dropna()

    ax.plot(

        series.index,

        series.values,

        linewidth=2,

        color="darkred"

    )

    ax.set_title(

        "Brazilian Inflation - Rolling 12 Months",

        fontsize=16,

        fontweight="bold"

    )

    ax.set_ylabel(

        "Accumulated Inflation (%)"

    )

    ax.set_xlabel("Reference Date")

    finish_plot(

        fig,

        "12_rolling_12m_inflation.png"

    )

# =============================================================================
# 34. PLOT 13 - FOREIGN EXCHANGE
# =============================================================================

fx_indicators = [

    f"{currency}_BRL_PTAX"

    for currency in PTAX_CURRENCIES

] + ["CNY_BRL_MARKET"]

available_fx = [

    indicator

    for indicator in fx_indicators

    if indicator in macro_data

]

if available_fx:

    fig, axes = plt.subplots(

        len(available_fx),

        1,

        figsize=(15, 3 * len(available_fx)),

        squeeze=False

    )

    for ax, indicator in zip(

        axes.ravel(),

        available_fx

    ):

        series = macro_data[indicator]

        review = (

            macro_metadata[indicator]["QUALITY_STATUS"]

            != "PASSED_BASIC_CHECKS"

        )

        ax.plot(

            series.index,

            series.values,

            linewidth=1.5,

            linestyle="--" if review else "-"

        )

        ax.set_title(

            indicator + " [PROVISIONAL]"

            if review else indicator

        )

        ax.set_ylabel(

            macro_metadata[indicator]["UNIT"]

        )

    fig.suptitle(

        "Foreign Exchange - Official PTAX and Market Rates",

        fontsize=17,

        fontweight="bold"

    )

    finish_plot(

        fig,

        "13_foreign_exchange_rates.png"

    )

# =============================================================================
# 35. PLOT 14 - NORMALIZED FX
# =============================================================================

plot_indicators(

    fx_indicators,

    "Normalized Foreign Exchange Performance",

    "Index - Base 100",

    "14_normalized_fx_performance.png",

    normalize=True,

    include_review=True

)

# =============================================================================
# 36. PLOT 15 - ECONOMIC ACTIVITY
# =============================================================================

plot_indicators(

    [

        "IBC_BR",

        "IBC_BR_SEASONALLY_ADJUSTED"

    ],

    "Brazilian Economic Activity - IBC-Br",

    "Index (2022 = 100)",

    "15_brazilian_economic_activity.png"

)

# =============================================================================
# 37. PLOT 16 - GDP
# =============================================================================

plot_indicators(

    ["GDP_QUARTERLY"],

    "Brazilian GDP Growth - Year over Year",

    "GDP Growth (%)",

    "16_brazilian_gdp_growth.png"

)

# =============================================================================
# 38. PLOT 17 - UNEMPLOYMENT
# =============================================================================

plot_indicators(

    ["UNEMPLOYMENT"],

    "Brazilian Unemployment Rate",

    "Unemployment Rate (%)",

    "17_brazilian_unemployment.png"

)

# =============================================================================
# 39. PLOT 18 - INDUSTRIAL PRODUCTION
# =============================================================================

plot_indicators(

    ["INDUSTRIAL_PRODUCTION"],

    "Brazilian Industrial Production",

    "Index (2022 = 100)",

    "18_industrial_production.png"

)

# =============================================================================
# 40. PLOT 19 - INTERNATIONAL OIL
# =============================================================================

plot_indicators(

    ["BRENT", "WTI"],

    "International Crude Oil Prices",

    "USD per Barrel",

    "19_international_oil_prices.png"

)

# =============================================================================
# 41. PLOT 20 - NORMALIZED COMMODITIES
# =============================================================================

plot_indicators(

    ["BRENT", "WTI", "GOLD", "COPPER"],

    "Normalized International Commodity Performance",

    "Index - Base 100",

    "20_normalized_commodity_performance.png",

    normalize=True

)

# =============================================================================
# 42. PLOT 21 - DATA COVERAGE
# =============================================================================

fig, ax = plt.subplots(

    figsize=(15, 12)

)

colors = []
labels = []

for _, row in df_macro_coverage.iterrows():

    if row["AVAILABLE"]:

        if (

            row["QUALITY_STATUS"]

            == "PASSED_BASIC_CHECKS"

        ):

            colors.append("seagreen")
            labels.append("AVAILABLE")

        else:

            colors.append("darkorange")
            labels.append("REVIEW")

    elif row["REQUIRED"]:

        colors.append("indianred")
        labels.append("MISSING")

    else:

        colors.append("gray")
        labels.append("OPTIONAL")

ax.barh(

    df_macro_coverage["INDICATOR"],

    np.ones(len(df_macro_coverage)),

    color=colors

)

for position, label in enumerate(labels):

    ax.text(

        0.5,

        position,

        label,

        ha="center",

        va="center",

        color="white",

        fontweight="bold"

    )

ax.set_xlim(0, 1)

ax.set_xticks([])

ax.invert_yaxis()

ax.set_title(

    "Macroeconomic Data Source Coverage",

    fontsize=17,

    fontweight="bold"

)

finish_plot(

    fig,

    "21_macroeconomic_data_coverage.png"

)

# =============================================================================
# 43. TECHNICAL BACKLOG
# =============================================================================

BACKLOG_ITEMS = [

    "Validate Embraer ticker and historical continuity.",

    "Replace deprecated yfinance raise_errors parameter in Script 02.",

    "Implement point-in-time financial statement publication dates.",

    "Validate macroeconomic publication dates and revision vintages.",

    "Expand historical CVM coverage beyond pilot extraction.",

    "Implement official Brazilian and international holiday calendars.",

    "Audit missing Selic observations against official business dates.",

    "Confirm IPEADATA CDI rate basis using official documentation.",

    "Validate CNY market quotation conventions and cross-rate timing.",

    "Exclude provisional indicators from model training."

]

if SAVE_OUTPUTS:

    backlog_path = CONFIG_DIR / "TECHNICAL_BACKLOG.txt"

    existing = (

        backlog_path.read_text(encoding="utf-8")

        if backlog_path.exists()

        else ""

    )

    with backlog_path.open(

        "a",

        encoding="utf-8"

    ) as file:

        for item in BACKLOG_ITEMS:

            if item not in existing:

                file.write("\n" + item + "\n")

# =============================================================================
# 44. REPORT EXPORT
# =============================================================================

if SAVE_OUTPUTS:

    REPORTS_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    reports = {

        "03_macro_data_summary.csv":
            df_macro_summary,

        "03_macro_extraction_errors.csv":
            df_macro_errors,

        "03_macro_data_coverage.csv":
            df_macro_coverage,

        "03_macro_source_attempts.csv":
            df_source_attempts,

        "03_macro_missing_value_diagnostics.csv":
            df_missing_value_diagnostics

    }

    for filename, dataframe in reports.items():

        dataframe.to_csv(

            REPORTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"

        )

        print("Report saved:", filename)

# =============================================================================
# 45. FINAL EXECUTION STATUS
# =============================================================================

elapsed = time.perf_counter() - EXECUTION_START

core_available = sum(

    indicator in macro_data

    for indicator in CORE_INDICATORS

)

core_validated = sum(

    indicator in macro_data

    and macro_metadata[indicator]["QUALITY_STATUS"]

    == "PASSED_BASIC_CHECKS"

    for indicator in CORE_INDICATORS

)

coverage_percentage = (

    core_available / len(CORE_INDICATORS)

) * 100

validated_percentage = (

    core_validated / len(CORE_INDICATORS)

) * 100

total_records = sum(

    len(series)

    for series in macro_data.values()

)

print("\n" + "=" * 90)
print("FINAL EXECUTION STATUS - V4")
print("=" * 90)

print(
    "Core indicators requested :",
    len(CORE_INDICATORS)
)

print(
    "Core indicators extracted :",
    core_available
)

print(
    "Core indicators validated :",
    core_validated
)

print(
    "Total series extracted    :",
    len(macro_data)
)

print(
    "Missing core indicators   :",
    len(missing_indicators)
)

print(
    "Extraction coverage       :",
    f"{coverage_percentage:.2f}%"
)

print(
    "Validated coverage        :",
    f"{validated_percentage:.2f}%"
)

print(
    "Total macro records       :",
    f"{total_records:,}"
)

print(
    "Daily validated dataset   :",
    df_macro_daily.shape
)

print(
    "Daily complete dataset    :",
    df_macro_daily_all.shape
)

print(
    "Monthly dataset           :",
    df_macro_monthly.shape
)

print(
    "Quarterly dataset         :",
    df_macro_quarterly.shape
)

print(
    "Rolling quarter dataset   :",
    df_macro_rolling_quarter.shape
)

print(
    "Derived dataset           :",
    df_macro_derived.shape
)

print(
    "Missing values logged     :",
    len(df_missing_value_diagnostics)
)

print(
    "Generated plots           :",
    len(generated_plots)
)

print(
    "Execution time            :",
    f"{elapsed:.2f} seconds"
)

print(
    "Reference date            :",
    END_DATE.date()
)

print(
    "Output files saved        :",
    SAVE_OUTPUTS
)

print(
    "Raw historical files stored locally: NO"
)

if missing_indicators:

    print("\nMISSING CORE INDICATORS:")

    for indicator in missing_indicators:

        print(" -", indicator)

if review_indicators:

    print("\nINDICATORS REQUIRING REVIEW:")

    for indicator in review_indicators:

        print(" -", indicator)

if not df_macro_errors.empty:

    print("\nSOURCE ERRORS:")

    print(

        df_macro_errors.to_string(index=False)

    )

print("\n" + "=" * 90)

if core_validated == len(CORE_INDICATORS):

    print("STATUS: COMPLETED")

elif core_available == len(CORE_INDICATORS):

    print("STATUS: EXTRACTION COMPLETED - VALIDATION PENDING")

else:

    print("STATUS: PARTIALLY COMPLETED")

print("=" * 90)

# =============================================================================
# END OF SCRIPT 03 - V4
# =============================================================================