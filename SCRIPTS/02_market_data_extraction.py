# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 08:45:47 2026

@author: maxin
"""

"""
============================================================
PROJECT: FP&A LIVE MARKET - CVM BRAZIL
SCRIPT: 02 - MARKET DATA EXTRACTION

DATA SOURCE:
    Yahoo Finance

PURPOSE:
    Extract historical Brazilian equity market data.

METHODOLOGY:
    - Real historical market data
    - Automated online extraction
    - In-memory processing
    - Multi-sector pilot universe
    - Adjusted and unadjusted prices
    - Corporate actions
    - Benchmark analysis
    - Data quality validation
    - No raw historical files stored locally
============================================================
"""

# ==========================================================
# 01. STANDARD LIBRARIES
# ==========================================================

import sys
import time
import importlib

from pathlib import Path
from datetime import datetime, timedelta


# ==========================================================
# 02. PROJECT CONFIGURATION
# ==========================================================

PROJECT_NAME = "FP&A Live Market - CVM Brazil"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PLOTS_DIR = PROJECT_ROOT / "OUTPUT" / "PLOTS"

REPORTS_DIR = PROJECT_ROOT / "OUTPUT" / "REPORTS"

DEPENDENCIES_DIR = (
    PROJECT_ROOT / "CONFIG" / "DEPENDENCIES"
)

START_DATE = "2021-01-01"

END_DATE = (
    datetime.now() + timedelta(days=1)
).strftime("%Y-%m-%d")

BENCHMARK = "^BVSP"

SHOW_PLOTS = True

SAVE_PLOTS = True

MINIMUM_OBSERVATIONS = 252

MAX_ATTEMPTS = 3

REQUEST_INTERVAL = 1

for directory in [PLOTS_DIR, REPORTS_DIR]:

    if not directory.is_dir():

        raise FileNotFoundError(
            f"Missing project directory: {directory}"
        )


# ==========================================================
# 03. PROJECT-LOCAL DEPENDENCIES
# ==========================================================

if not DEPENDENCIES_DIR.is_dir():

    raise FileNotFoundError(
        "Project dependencies directory not found. "
        "Install YFinance before running Script 02."
    )

if str(DEPENDENCIES_DIR) not in sys.path:

    sys.path.append(str(DEPENDENCIES_DIR))

importlib.invalidate_caches()


# ==========================================================
# 04. DATA SCIENCE LIBRARIES
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:

    import yfinance as yf

except ImportError as error:

    raise ImportError(
        f"YFinance or a required dependency is missing: "
        f"{error}"
    ) from error


# ==========================================================
# 05. PILOT EQUITY UNIVERSE
# ==========================================================

ASSETS = {

    "PETR4.SA": {
        "COMPANY": "Petrobras",
        "SECTOR": "Oil and Gas"
    },

    "PRIO3.SA": {
        "COMPANY": "PRIO",
        "SECTOR": "Oil and Gas"
    },

    "VALE3.SA": {
        "COMPANY": "Vale",
        "SECTOR": "Mining"
    },

    "GGBR4.SA": {
        "COMPANY": "Gerdau",
        "SECTOR": "Steel"
    },

    "ITUB4.SA": {
        "COMPANY": "Itau Unibanco",
        "SECTOR": "Banking"
    },

    "BBAS3.SA": {
        "COMPANY": "Banco do Brasil",
        "SECTOR": "Banking"
    },

    "BBDC4.SA": {
        "COMPANY": "Bradesco",
        "SECTOR": "Banking"
    },

    "VIVT3.SA": {
        "COMPANY": "Telefonica Brasil",
        "SECTOR": "Telecommunications"
    },

    "TIMS3.SA": {
        "COMPANY": "TIM",
        "SECTOR": "Telecommunications"
    },

    "WEGE3.SA": {
        "COMPANY": "WEG",
        "SECTOR": "Industrial Technology"
    },

    "TOTS3.SA": {
        "COMPANY": "TOTVS",
        "SECTOR": "Software"
    },

    "LWSA3.SA": {
        "COMPANY": "LWSA",
        "SECTOR": "Digital Technology"
    },

    "POSI3.SA": {
        "COMPANY": "Positivo Tecnologia",
        "SECTOR": "Hardware"
    },

    "INTB3.SA": {
        "COMPANY": "Intelbras",
        "SECTOR": "Technology Equipment"
    },

    "TUPY3.SA": {
        "COMPANY": "Tupy",
        "SECTOR": "Automotive Components"
    },

    "RAPT4.SA": {
        "COMPANY": "Randoncorp",
        "SECTOR": "Automotive Industry"
    },

    "MYPK3.SA": {
        "COMPANY": "Iochpe-Maxion",
        "SECTOR": "Automotive Components"
    },

    "EMBR3.SA": {
        "COMPANY": "Embraer",
        "SECTOR": "Aerospace"
    },

    "B3SA3.SA": {
        "COMPANY": "B3",
        "SECTOR": "Financial Infrastructure"
    },

    "RENT3.SA": {
        "COMPANY": "Localiza",
        "SECTOR": "Mobility"
    },

    "POMO4.SA": {
        "COMPANY": "Marcopolo",
        "SECTOR": "Automotive Industry"
    },

    "^BVSP": {
        "COMPANY": "Ibovespa",
        "SECTOR": "Benchmark"
    }

}

TICKERS = list(ASSETS.keys())

df_asset_universe = (
    pd.DataFrame.from_dict(
        ASSETS,
        orient="index"
    )
    .rename_axis("TICKER")
    .reset_index()
)


# ==========================================================
# 06. EXECUTION HEADER
# ==========================================================

print("=" * 90)

print(PROJECT_NAME.upper())

print("SCRIPT 02 - MARKET DATA EXTRACTION")

print("=" * 90)

print(
    f"Execution date : "
    f"{datetime.now():%Y-%m-%d %H:%M:%S}"
)

print(f"YFinance version : {yf.__version__}")

print(f"YFinance path    : {yf.__file__}")

print(f"Start date       : {START_DATE}")

print(f"End date         : {END_DATE}")

print(f"Equity assets    : {len(TICKERS) - 1}")

print(f"Benchmark        : {BENCHMARK}")

print(f"Total instruments: {len(TICKERS)}")

print("\nPILOT ASSET UNIVERSE:\n")

print(
    df_asset_universe.to_string(index=False)
)


# ==========================================================
# 07. MARKET DATA EXTRACTION FUNCTION
# ==========================================================

def extract_market_data(ticker):

    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:

            print(
                f"\nDownloading {ticker} "
                f"- Attempt {attempt}"
            )

            asset = yf.Ticker(ticker)

            df = asset.history(

                start=START_DATE,

                end=END_DATE,

                interval="1d",

                auto_adjust=False,

                actions=True,

                timeout=30,

                raise_errors=True

            )

            if df.empty:

                raise ValueError(
                    "Empty historical dataset."
                )

            df = df.copy()

            df.index = pd.to_datetime(df.index)

            if df.index.tz is not None:

                df.index = df.index.tz_localize(None)

            df.index = df.index.normalize()

            df.index.name = "DATE"

            df = df.sort_index()

            required_columns = [

                "Open",

                "High",

                "Low",

                "Close",

                "Adj Close",

                "Volume"

            ]

            missing_columns = [

                column

                for column in required_columns

                if column not in df.columns

            ]

            if missing_columns:

                raise ValueError(
                    f"Missing columns: {missing_columns}"
                )

            df = df.rename(columns={

                "Open": "OPEN",

                "High": "HIGH",

                "Low": "LOW",

                "Close": "CLOSE",

                "Adj Close": "ADJ_CLOSE",

                "Volume": "VOLUME",

                "Dividends": "DIVIDENDS",

                "Stock Splits": "STOCK_SPLITS"

            })

            df["TICKER"] = ticker

            df["COMPANY"] = ASSETS[ticker]["COMPANY"]

            df["SECTOR"] = ASSETS[ticker]["SECTOR"]

            df["IS_BENCHMARK"] = (
                ticker == BENCHMARK
            )

            print(f"Status       : SUCCESS")

            print(f"Observations : {len(df):,}")

            print(f"First date   : {df.index.min():%Y-%m-%d}")

            print(f"Last date    : {df.index.max():%Y-%m-%d}")

            return df

        except Exception as error:

            last_error = error

            print(f"[ERROR] {ticker}: {error}")

            if attempt < MAX_ATTEMPTS:

                time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Extraction failed for {ticker}: {last_error}"
    )


# ==========================================================
# 08. DATA QUALITY VALIDATION
# ==========================================================

def validate_market_data(ticker, df):

    adjusted_prices = pd.to_numeric(

        df["ADJ_CLOSE"],

        errors="coerce"

    )

    volume = pd.to_numeric(

        df["VOLUME"],

        errors="coerce"

    )

    valid_prices = adjusted_prices.where(

        adjusted_prices > 0

    )

    observations = int(

        valid_prices.notna().sum()

    )

    duplicate_dates = int(

        df.index.duplicated().sum()

    )

    invalid_ohlc = int((

        (df["HIGH"] < df["LOW"])

        | (df["OPEN"] > df["HIGH"])

        | (df["OPEN"] < df["LOW"])

        | (df["CLOSE"] > df["HIGH"])

        | (df["CLOSE"] < df["LOW"])

    ).sum())

    missing_prices = int(

        adjusted_prices.isna().sum()

    )

    nonpositive_prices = int(

        (adjusted_prices <= 0).sum()

    )

    negative_volume = int(

        (volume < 0).sum()

    )

    if (

        observations < MINIMUM_OBSERVATIONS

        or duplicate_dates > 0

        or invalid_ohlc > 0

        or missing_prices > 0

        or nonpositive_prices > 0

        or negative_volume > 0

    ):

        quality_status = "REVIEW"

    else:

        quality_status = "PASSED"

    return {

        "TICKER": ticker,

        "COMPANY": ASSETS[ticker]["COMPANY"],

        "SECTOR": ASSETS[ticker]["SECTOR"],

        "OBSERVATIONS": observations,

        "FIRST_DATE": df.index.min(),

        "LAST_DATE": df.index.max(),

        "MISSING_PRICES": missing_prices,

        "NONPOSITIVE_PRICES": nonpositive_prices,

        "DUPLICATE_DATES": duplicate_dates,

        "INVALID_OHLC": invalid_ohlc,

        "NEGATIVE_VOLUME": negative_volume,

        "QUALITY_STATUS": quality_status

    }


# ==========================================================
# 09. GRAPHICS CONFIGURATION
# ==========================================================

sns.set_theme(

    style="whitegrid",

    context="notebook"

)

plt.rcParams.update({

    "figure.figsize": (15, 8),

    "figure.dpi": 120,

    "savefig.dpi": 300,

    "font.size": 11,

    "axes.titlesize": 16,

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
# 10. PLOT 04 - HISTORICAL STOCK PRICES
# ==========================================================

def plot_historical_prices(prices):

    equity_prices = prices.drop(

        columns=[BENCHMARK],

        errors="ignore"

    )

    if equity_prices.empty:

        return

    fig, ax = plt.subplots()

    equity_prices.plot(

        ax=ax,

        linewidth=1.2,

        colormap="tab20"

    )

    ax.set_title(

        "Brazilian Equities - Historical Adjusted Prices"

    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Adjusted Price (BRL)")

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=8

    )

    finalize_plot(

        fig,

        "04_historical_stock_prices.png"

    )


# ==========================================================
# 11. PLOT 05 - NORMALIZED STOCK PERFORMANCE
# ==========================================================

def plot_normalized_performance(normalized_prices):

    equity_prices = normalized_prices.drop(

        columns=[BENCHMARK],

        errors="ignore"

    )

    if equity_prices.empty:

        return

    fig, ax = plt.subplots()

    equity_prices.plot(

        ax=ax,

        linewidth=1.3,

        colormap="tab20"

    )

    ax.axhline(

        100,

        color="black",

        linestyle="--",

        alpha=0.6

    )

    ax.set_title(

        "Brazilian Equities - Normalized Performance"

    )

    ax.set_ylabel("Base Index = 100")

    ax.set_xlabel("Date")

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=8

    )

    finalize_plot(

        fig,

        "05_normalized_stock_performance.png"

    )


# ==========================================================
# 12. PLOT 06 - CUMULATIVE RETURNS VS IBOVESPA
# ==========================================================

def plot_cumulative_returns(cumulative_returns):

    fig, ax = plt.subplots()

    equities = cumulative_returns.drop(

        columns=[BENCHMARK],

        errors="ignore"

    )

    if not equities.empty:

        equities.mul(100).plot(

            ax=ax,

            linewidth=1,

            alpha=0.65,

            colormap="tab20"

        )

    if BENCHMARK in cumulative_returns.columns:

        cumulative_returns[BENCHMARK].mul(100).plot(

            ax=ax,

            color="black",

            linewidth=3,

            linestyle="--",

            label="IBOVESPA"

        )

    ax.axhline(

        0,

        color="gray",

        linewidth=1

    )

    ax.set_title(

        "Cumulative Returns vs Ibovespa - Common Period"

    )

    ax.set_ylabel("Cumulative Return (%)")

    ax.set_xlabel("Date")

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=8

    )

    finalize_plot(

        fig,

        "06_cumulative_returns_vs_ibovespa.png"

    )


# ==========================================================
# 13. PLOT 07 - TRADING VOLUME
# ==========================================================

def plot_trading_volume(market_data):

    volume_data = {}

    for ticker, df in market_data.items():

        if ticker == BENCHMARK:

            continue

        volume_data[ticker] = (

            df["VOLUME"].where(

                df["VOLUME"] >= 0

            ).mean()

        )

    volume_series = (

        pd.Series(volume_data, dtype=float)

        .dropna()

        .sort_values()

    )

    if volume_series.empty:

        return

    fig, ax = plt.subplots()

    volume_series.div(1_000_000).plot(

        kind="barh",

        ax=ax,

        color="#176B87"

    )

    ax.set_title(

        "Average Daily Trading Volume by Equity"

    )

    ax.set_xlabel("Average Volume (Million Shares)")

    ax.set_ylabel("Ticker")

    finalize_plot(

        fig,

        "07_trading_volume.png"

    )


# ==========================================================
# 14. PLOT 08 - DAILY RETURNS DISTRIBUTION
# ==========================================================

def plot_daily_returns_distribution(returns):

    equity_returns = returns.drop(

        columns=[BENCHMARK],

        errors="ignore"

    )

    if equity_returns.empty:

        return

    plot_data = (

        equity_returns.mul(100)

        .rename_axis("DATE")

        .reset_index()

        .melt(

            id_vars="DATE",

            var_name="TICKER",

            value_name="RETURN"

        )

        .dropna()

    )

    fig, ax = plt.subplots(

        figsize=(15, 10)

    )

    sns.boxplot(

        data=plot_data,

        x="RETURN",

        y="TICKER",

        color="#24527A",

        showfliers=True,

        ax=ax

    )

    ax.axvline(

        0,

        color="black",

        linestyle="--"

    )

    ax.set_title(

        "Daily Equity Returns - Statistical Distribution"

    )

    ax.set_xlabel("Daily Return (%)")

    ax.set_ylabel("Ticker")

    finalize_plot(

        fig,

        "08_daily_returns_distribution.png"

    )


# ==========================================================
# 15. PLOT 09 - MARKET DATA COVERAGE
# ==========================================================

def plot_market_data_coverage(summary):

    if summary.empty:

        return

    plot_data = summary.sort_values(

        "OBSERVATIONS"

    )

    fig, ax = plt.subplots(

        figsize=(14, 9)

    )

    sns.barplot(

        data=plot_data,

        x="OBSERVATIONS",

        y="TICKER",

        hue="QUALITY_STATUS",

        palette={

            "PASSED": "#176B87",

            "REVIEW": "#D97706"

        },

        dodge=False,

        ax=ax

    )

    ax.set_title(

        "Historical Market Data Coverage and Quality"

    )

    ax.set_xlabel("Valid Daily Price Observations")

    ax.set_ylabel("Ticker")

    finalize_plot(

        fig,

        "09_market_data_coverage.png"

    )


# ==========================================================
# 16. MAIN EXECUTION
# ==========================================================

def main():

    start_time = time.perf_counter()

    market_data = {}

    validation_records = []

    extraction_errors = []

    # ------------------------------------------------------
    # MARKET DATA EXTRACTION
    # ------------------------------------------------------

    for ticker in TICKERS:

        try:

            df = extract_market_data(ticker)

            market_data[ticker] = df

            validation_records.append(

                validate_market_data(ticker, df)

            )

        except Exception as error:

            extraction_errors.append({

                "TICKER": ticker,

                "COMPANY": ASSETS[ticker]["COMPANY"],

                "ERROR": str(error)

            })

        time.sleep(REQUEST_INTERVAL)

    if not market_data:

        raise RuntimeError(

            "No market data successfully extracted."

        )

    # ------------------------------------------------------
    # DATA QUALITY SUMMARY
    # ------------------------------------------------------

    summary = pd.DataFrame(validation_records)

    errors = pd.DataFrame(

        extraction_errors,

        columns=["TICKER", "COMPANY", "ERROR"]

    )

    print("\n" + "=" * 90)

    print("MARKET DATA QUALITY SUMMARY")

    print("=" * 90)

    print(

        summary.to_string(index=False)

    )

    # ------------------------------------------------------
    # VALIDATED ASSET SELECTION
    # ------------------------------------------------------

    eligible_tickers = summary.loc[

        summary["QUALITY_STATUS"] == "PASSED",

        "TICKER"

    ].tolist()

    if not eligible_tickers:

        raise RuntimeError(

            "No datasets passed the initial quality checks."

        )

    # ------------------------------------------------------
    # CONSOLIDATED LONG-FORMAT DATASET
    # ------------------------------------------------------

    market_long = pd.concat(

        market_data.values(),

        axis=0

    ).reset_index()

    # ------------------------------------------------------
    # ADJUSTED PRICE MATRIX
    # ------------------------------------------------------

    price_series = {}

    for ticker in eligible_tickers:

        df = market_data[ticker]

        prices = pd.to_numeric(

            df["ADJ_CLOSE"],

            errors="coerce"

        )

        price_series[ticker] = prices.where(

            prices > 0

        )

    adjusted_prices = pd.DataFrame(

        price_series

    ).sort_index()

    # ------------------------------------------------------
    # DAILY SIMPLE RETURNS
    # ------------------------------------------------------

    daily_returns = adjusted_prices.pct_change(

        fill_method=None

    )

    # ------------------------------------------------------
    # DAILY LOGARITHMIC RETURNS
    # ------------------------------------------------------

    log_returns = np.log(

        adjusted_prices

        / adjusted_prices.shift(1)

    )

    # ------------------------------------------------------
    # COMMON COMPARISON PERIOD
    # ------------------------------------------------------

    first_dates = [

        adjusted_prices[ticker].first_valid_index()

        for ticker in adjusted_prices.columns

    ]

    last_dates = [

        adjusted_prices[ticker].last_valid_index()

        for ticker in adjusted_prices.columns

    ]

    common_start = max(first_dates)

    common_end = min(last_dates)

    if common_start >= common_end:

        raise ValueError(

            "No valid common comparison period."

        )

    common_prices = adjusted_prices.loc[

        common_start:common_end

    ].copy()

    common_prices = common_prices.dropna(

        how="any"

    )

    if len(common_prices) < 2:

        raise ValueError(

            "Insufficient common price observations."

        )

    # ------------------------------------------------------
    # NORMALIZED PRICES - BASE 100
    # ------------------------------------------------------

    normalized_prices = (

        common_prices

        / common_prices.iloc[0]

    ) * 100

    # ------------------------------------------------------
    # CUMULATIVE RETURNS
    # ------------------------------------------------------

    cumulative_returns = (

        common_prices

        / common_prices.iloc[0]

    ) - 1

    # ------------------------------------------------------
    # COVERAGE AGAINST BENCHMARK CALENDAR
    # ------------------------------------------------------

    if BENCHMARK in adjusted_prices.columns:

        benchmark_calendar = (

            adjusted_prices[BENCHMARK]

            .dropna()

            .index

        )

        coverage_records = []

        for ticker in eligible_tickers:

            series = adjusted_prices[ticker]

            eligible_calendar = benchmark_calendar[

                (benchmark_calendar >= series.first_valid_index())

                &

                (benchmark_calendar <= series.last_valid_index())

            ]

            expected = len(eligible_calendar)

            observed = int(

                series.reindex(

                    eligible_calendar

                ).notna().sum()

            )

            coverage = (

                observed / expected * 100

                if expected > 0

                else np.nan

            )

            coverage_records.append({

                "TICKER": ticker,

                "EXPECTED_SESSIONS": expected,

                "OBSERVED_SESSIONS": observed,

                "COVERAGE_PCT": coverage

            })

        df_coverage = pd.DataFrame(

            coverage_records

        )

        summary = summary.merge(

            df_coverage,

            on="TICKER",

            how="left"

        )

    else:

        print(

            "[WARNING] Benchmark unavailable. "

            "Benchmark coverage cannot be calculated."

        )

    # ------------------------------------------------------
    # EXPORT VALIDATION REPORTS
    # ------------------------------------------------------

    summary.to_csv(

        REPORTS_DIR / "02_market_data_summary.csv",

        index=False,

        encoding="utf-8-sig"

    )

    errors.to_csv(

        REPORTS_DIR / "02_market_extraction_errors.csv",

        index=False,

        encoding="utf-8-sig"

    )

    # ------------------------------------------------------
    # GENERATE PLOTS
    # ------------------------------------------------------

    plot_historical_prices(

        adjusted_prices

    )

    plot_normalized_performance(

        normalized_prices

    )

    if BENCHMARK in cumulative_returns.columns:

        plot_cumulative_returns(

            cumulative_returns

        )

    else:

        print(

            "[WARNING] Plot 06 skipped: "

            "Ibovespa unavailable."

        )

    plot_trading_volume({

        ticker: market_data[ticker]

        for ticker in eligible_tickers

    })

    plot_daily_returns_distribution(

        daily_returns

    )

    plot_market_data_coverage(

        summary

    )

    # ------------------------------------------------------
    # FINAL EXECUTION SUMMARY
    # ------------------------------------------------------

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 90)

    print("FINAL EXECUTION STATUS")

    print("=" * 90)

    print(f"Requested instruments : {len(TICKERS)}")

    print(f"Extracted instruments : {len(market_data)}")

    print(f"Quality checks passed : {len(eligible_tickers)}")

    print(f"Extraction errors     : {len(errors)}")

    print(f"Total market records  : {len(market_long):,}")

    print(

        f"Common start date     : "

        f"{common_prices.index.min():%Y-%m-%d}"

    )

    print(

        f"Common end date       : "

        f"{common_prices.index.max():%Y-%m-%d}"

    )

    print(f"Execution time        : {elapsed:.2f} seconds")

    print("Raw historical files stored locally: NO")

    if (

        not errors.empty

        or len(eligible_tickers) != len(TICKERS)

    ):

        print("STATUS: PARTIALLY COMPLETED")

    else:

        print("STATUS: COMPLETED")

    print("=" * 90)

    return (

        market_data,

        market_long,

        adjusted_prices,

        daily_returns,

        log_returns,

        normalized_prices,

        cumulative_returns,

        summary,

        errors

    )


# ==========================================================
# 17. RUN SCRIPT
# ==========================================================

if __name__ == "__main__":

    (

        market_data,

        df_market_data,

        df_adjusted_prices,

        df_daily_returns,

        df_log_returns,

        df_normalized_prices,

        df_cumulative_returns,

        df_market_summary,

        df_market_errors

    ) = main()