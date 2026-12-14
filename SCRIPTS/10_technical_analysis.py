# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 14:40:26 2026

@author: maxin
"""

"""
==============================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 10 - TECHNICAL ANALYSIS & MARKET INDICATORS
==============================================================

Trend Analysis
Momentum Indicators
Volatility Indicators
Volume Analysis
Relative Strength
Market Regime Classification
Technical Signals
Drawdown Analysis
Machine Learning Feature Engineering

Data sources:
Existing in-memory market DataFrames.

No additional API requests.
No dependency installation.
No synthetic historical observations.
No modification of original source DataFrames.

==============================================================
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython import get_ipython


# ============================================================
# 01. CONFIGURATION
# ============================================================

START_TIME_10 = time.perf_counter()

SAVE_OUTPUTS_10 = True

PROJECT_ROOT_10 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_10 = PROJECT_ROOT_10 / "OUTPUT" / "REPORTS"

PLOTS_DIR_10 = PROJECT_ROOT_10 / "OUTPUT" / "PLOTS"

START_DATE_10 = pd.Timestamp("2021-01-01")

END_DATE_10 = (
    pd.Timestamp.today().normalize()
    - pd.offsets.BDay(1)
)

BENCHMARK_10 = "^BVSP"

TRADING_DAYS_10 = 252

MIN_OBSERVATIONS_10 = 252

SMA_WINDOWS_10 = [20, 50, 200]

EMA_WINDOWS_10 = [12, 26]

VOLATILITY_WINDOWS_10 = [21, 63, 252]

MOMENTUM_WINDOWS_10 = [5, 21, 63, 126, 252]

RSI_WINDOW_10 = 14

ATR_WINDOW_10 = 14

BOLLINGER_WINDOW_10 = 20

BOLLINGER_STD_10 = 2

VOLUME_WINDOW_10 = 20

RSI_OVERSOLD_10 = 30

RSI_OVERBOUGHT_10 = 70

REGIME_THRESHOLD_10 = 0.02

SELECTED_ASSET_10 = "PETR4.SA"

DPI_10 = 300

ERRORS_10 = []

WARNINGS_10 = []

VALIDATIONS_10 = []

PLOTS_10 = []

SKIPPED_PLOTS_10 = []

REPORTS_10 = []

SOURCE_DIMENSIONS_10 = {}

if SAVE_OUTPUTS_10:

    REPORTS_DIR_10.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOTS_DIR_10.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 02. UTILITY FUNCTIONS
# ============================================================

def section_10(title):

    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def get_memory_10(name):

    namespaces = [globals()]

    ip = get_ipython()

    if ip is not None:

        namespaces.append(ip.user_ns)

        if hasattr(ip, "user_global_ns"):

            namespaces.append(ip.user_global_ns)

    for namespace in namespaces:

        if name in namespace:

            obj = namespace[name]

            if isinstance(obj, pd.DataFrame):

                SOURCE_DIMENSIONS_10[name] = obj.shape

                return obj.copy(deep=True)

            return obj

    raise NameError(
        f"Required memory source unavailable: {name}"
    )


def require_columns_10(df, columns, name):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise KeyError(
            f"{name}: missing columns {missing}"
        )


def numeric_10(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


def normalize_dates_10(series):

    return (
        pd.to_datetime(
            series,
            errors="coerce",
            utc=True
        )
        .dt.tz_convert(None)
        .dt.normalize()
    )


def safe_divide_10(numerator, denominator):

    return numerator.div(
        denominator.where(
            denominator.abs().gt(1e-12)
        )
    )


def validate_10(name, conditions):

    series = pd.Series(
        conditions,
        dtype="boolean"
    ).fillna(False)

    tested = len(series)

    passed = int(series.sum())

    failed = tested - passed

    VALIDATIONS_10.append({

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


def finish_plot_10(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_10:

        fig.savefig(

            PLOTS_DIR_10
            / f"{number:03d}_{name}.png",

            dpi=DPI_10,

            bbox_inches="tight"
        )

    PLOTS_10.append(number)

    plt.show()

    plt.close(fig)


def skip_plot_10(number, reason):

    SKIPPED_PLOTS_10.append({

        "PLOT": number,

        "REASON": reason
    })


def save_report_10(df, filename, index=False):

    if SAVE_OUTPUTS_10:

        df.to_csv(

            REPORTS_DIR_10 / filename,

            index=index,

            encoding="utf-8-sig"
        )

        REPORTS_10.append(filename)


# ============================================================
# 03. WILDER SMOOTHING
# ============================================================

def wilder_smoothing_10(series, window):

    """
    Wilder recursive smoothing with an initial
    simple average and reset after missing values.
    """

    values = series.to_numpy(
        dtype=float,
        na_value=np.nan
    )

    result = np.full(
        len(values),
        np.nan,
        dtype=float
    )

    count = 0

    initial_sum = 0.0

    previous = np.nan

    for i, value in enumerate(values):

        if not np.isfinite(value):

            count = 0

            initial_sum = 0.0

            previous = np.nan

            continue

        if count < window:

            count += 1

            initial_sum += value

            if count == window:

                previous = initial_sum / window

                result[i] = previous

        else:

            previous = (

                previous * (window - 1)
                + value

            ) / window

            result[i] = previous

    return pd.Series(
        result,
        index=series.index
    )


# ============================================================
# 04. EXECUTION HEADER
# ============================================================

section_10(
    "SCRIPT 10 - TECHNICAL ANALYSIS & MARKET INDICATORS"
)

print("Execution timestamp:", pd.Timestamp.now())

print("Start date:", START_DATE_10.date())

print("Requested end date:", END_DATE_10.date())

print("Save outputs:", SAVE_OUTPUTS_10)

print("Additional API requests: DISABLED")

print("Source modification: DISABLED")

print("Synthetic data: DISABLED")


# ============================================================
# 05. MEMORY SOURCE VALIDATION
# ============================================================

section_10(
    "IN-MEMORY SOURCE VALIDATION"
)

source_market_10 = get_memory_10(
    "df_market_data"
)

source_universe_10 = get_memory_10(
    "df_asset_universe"
)

require_columns_10(

    source_market_10,

    [

        "DATE",

        "TICKER",

        "OPEN",

        "HIGH",

        "LOW",

        "CLOSE",

        "ADJ_CLOSE",

        "VOLUME"
    ],

    "df_market_data"
)

require_columns_10(

    source_universe_10,

    [

        "TICKER",

        "COMPANY",

        "SECTOR"
    ],

    "df_asset_universe"
)

for name, dimensions in SOURCE_DIMENSIONS_10.items():

    print(
        f"{name:<30}",
        dimensions,
        "OK"
    )


# ============================================================
# 06. MARKET DATA CLEANING
# ============================================================

section_10(
    "MARKET DATA CLEANING"
)

df_10_market = source_market_10.copy()

df_10_market["DATE"] = normalize_dates_10(

    df_10_market["DATE"]
)

df_10_market["TICKER"] = (

    df_10_market["TICKER"]

    .astype("string")

    .str.strip()
)

ohlcv_columns_10 = [

    "OPEN",

    "HIGH",

    "LOW",

    "CLOSE",

    "ADJ_CLOSE",

    "VOLUME"
]

for column in ohlcv_columns_10:

    df_10_market[column] = numeric_10(

        df_10_market[column]
    )

df_10_market = df_10_market.loc[

    df_10_market["DATE"].between(

        START_DATE_10,

        END_DATE_10
    )

    &

    df_10_market["TICKER"].notna()

].copy()

# Preserve an audit of duplicated records.

duplicate_mask_10 = df_10_market.duplicated(

    subset=["TICKER", "DATE"],

    keep=False
)

df_10_duplicate_records = df_10_market.loc[

    duplicate_mask_10

].copy()

df_10_market = df_10_market.drop_duplicates(

    subset=[

        "TICKER",

        "DATE"

    ] + ohlcv_columns_10
)

# Conflicting duplicate observations are quarantined.

conflict_mask_10 = df_10_market.duplicated(

    subset=["TICKER", "DATE"],

    keep=False
)

df_10_conflicting_records = df_10_market.loc[

    conflict_mask_10

].copy()

df_10_market = df_10_market.loc[

    ~conflict_mask_10

].copy()

df_10_market["VALID_PRICE_RECORD"] = (

    df_10_market[

        ["OPEN", "HIGH", "LOW", "CLOSE", "ADJ_CLOSE"]

    ].gt(0).all(axis=1)

    &

    df_10_market["HIGH"].ge(

        df_10_market["LOW"]
    )

    &

    df_10_market["HIGH"].ge(

        df_10_market["OPEN"]
    )

    &

    df_10_market["HIGH"].ge(

        df_10_market["CLOSE"]
    )

    &

    df_10_market["LOW"].le(

        df_10_market["OPEN"]
    )

    &

    df_10_market["LOW"].le(

        df_10_market["CLOSE"]
    )
)

df_10_rejected_market = df_10_market.loc[

    ~df_10_market["VALID_PRICE_RECORD"]

].copy()

df_10_market = df_10_market.loc[

    df_10_market["VALID_PRICE_RECORD"]

].copy()

df_10_market["VOLUME"] = (

    df_10_market["VOLUME"]

    .where(df_10_market["VOLUME"].ge(0))
)

df_10_market = df_10_market.sort_values(

    ["TICKER", "DATE"]
)

print("Valid market records:", len(df_10_market))

print(

    "Rejected price records:",

    len(df_10_rejected_market)
)

print(

    "Conflicting duplicate records:",

    len(df_10_conflicting_records)
)


# ============================================================
# 07. ADJUSTED OHLC CONSTRUCTION
# ============================================================

section_10(
    "ADJUSTED OHLC CONSTRUCTION"
)

# Apply the same adjustment factor to all OHLC prices.
# This prevents mixing adjusted closing prices with
# unadjusted high and low prices.

df_10_market["ADJUSTMENT_FACTOR"] = (

    df_10_market["ADJ_CLOSE"]

    / df_10_market["CLOSE"]
)

for column in ["OPEN", "HIGH", "LOW"]:

    df_10_market[f"ADJ_{column}"] = (

        df_10_market[column]

        * df_10_market["ADJUSTMENT_FACTOR"]
    )

df_10_market["ADJUSTED_PRICE_STATUS"] = (

    "VENDOR_ADJUSTED_OHLC"
)

# Reported volume is not automatically adjusted.
# Corporate-action consistency requires separate audit.

df_10_market["VOLUME_STATUS"] = (

    "VENDOR_REPORTED_VOLUME"
)

print(

    "Adjusted OHLC records:",

    len(df_10_market)
)


# ============================================================
# 08. BENCHMARK AND ASSET UNIVERSE
# ============================================================

section_10(
    "BENCHMARK AND ASSET UNIVERSE"
)

benchmark_data_10 = (

    df_10_market.loc[

        df_10_market["TICKER"].eq(BENCHMARK_10)

    ]

    .set_index("DATE")

    .sort_index()
)

if benchmark_data_10.empty:

    raise RuntimeError(
        "Ibovespa benchmark unavailable"
    )

benchmark_prices_10 = (

    benchmark_data_10["ADJ_CLOSE"]

    .astype(float)
)

benchmark_returns_10 = (

    benchmark_prices_10.pct_change(

        fill_method=None
    )
)

benchmark_calendar_10 = benchmark_prices_10.index

market_reference_date_10 = (

    benchmark_calendar_10.max()
)

df_10_asset_master = source_universe_10[

    ["TICKER", "COMPANY", "SECTOR"]

].drop_duplicates().copy()

if df_10_asset_master["TICKER"].duplicated().any():

    raise ValueError(
        "Conflicting asset universe metadata"
    )

asset_counts_10 = (

    df_10_market.groupby("TICKER")

    ["ADJ_CLOSE"]

    .count()
)

eligible_assets_10 = [

    ticker

    for ticker, count in asset_counts_10.items()

    if (

        ticker != BENCHMARK_10

        and count >= MIN_OBSERVATIONS_10
    )
]

if not eligible_assets_10:

    raise RuntimeError(
        "No eligible assets"
    )

df_10_asset_master = df_10_asset_master.loc[

    df_10_asset_master["TICKER"].isin(

        eligible_assets_10
    )

].copy()

sector_map_10 = (

    df_10_asset_master.set_index("TICKER")

    ["SECTOR"].to_dict()
)

company_map_10 = (

    df_10_asset_master.set_index("TICKER")

    ["COMPANY"].to_dict()
)

print("Eligible assets:", len(eligible_assets_10))

print("Benchmark:", BENCHMARK_10)

print(

    "Market reference date:",

    market_reference_date_10.date()
)

print(

    "Benchmark trading sessions:",

    len(benchmark_calendar_10)
)


# ============================================================
# 09. RSI CALCULATION
# ============================================================

def calculate_rsi_10(price, window=14):

    delta = price.diff()

    gains = delta.clip(lower=0)

    losses = -delta.clip(upper=0)

    avg_gain = wilder_smoothing_10(

        gains,

        window
    )

    avg_loss = wilder_smoothing_10(

        losses,

        window
    )

    rs = safe_divide_10(

        avg_gain,

        avg_loss
    )

    rsi = 100 - (

        100 / (1 + rs)
    )

    rsi = rsi.mask(

        avg_loss.eq(0)

        & avg_gain.gt(0),

        100
    )

    rsi = rsi.mask(

        avg_gain.eq(0)

        & avg_loss.gt(0),

        0
    )

    rsi = rsi.mask(

        avg_gain.eq(0)

        & avg_loss.eq(0),

        50
    )

    return rsi


# ============================================================
# 10. DRAWDOWN DURATION
# ============================================================

def drawdown_duration_10(drawdown):

    duration = []

    current_duration = 0

    for value in drawdown:

        if pd.isna(value):

            duration.append(np.nan)

            current_duration = 0

        elif value < -1e-10:

            current_duration += 1

            duration.append(current_duration)

        else:

            current_duration = 0

            duration.append(0)

    return pd.Series(

        duration,

        index=drawdown.index,

        dtype=float
    )


# ============================================================
# 11. CROSSOVER EVENTS
# ============================================================

def crossover_up_10(first, second):

    valid = (

        first.notna()

        & second.notna()

        & first.shift(1).notna()

        & second.shift(1).notna()
    )

    result = (

        first.gt(second)

        & first.shift(1).le(second.shift(1))
    )

    return result.astype("boolean").where(valid)


def crossover_down_10(first, second):

    valid = (

        first.notna()

        & second.notna()

        & first.shift(1).notna()

        & second.shift(1).notna()
    )

    result = (

        first.lt(second)

        & first.shift(1).ge(second.shift(1))
    )

    return result.astype("boolean").where(valid)


# ============================================================
# 12. TECHNICAL INDICATOR ENGINE
# ============================================================

section_10(
    "TECHNICAL INDICATOR ENGINE"
)

def technical_engine_10(data, ticker):

    frame = data.copy()

    frame = frame.set_index("DATE").sort_index()

    frame = frame.reindex(
        benchmark_calendar_10
    )

    frame.index.name = "DATE"

    frame["TICKER"] = ticker

    frame["COMPANY"] = company_map_10.get(

        ticker,

        ticker
    )

    frame["SECTOR"] = sector_map_10.get(

        ticker,

        "UNCLASSIFIED"
    )

    price = frame["ADJ_CLOSE"].astype(float)

    high = frame["ADJ_HIGH"].astype(float)

    low = frame["ADJ_LOW"].astype(float)

    volume = frame["VOLUME"].astype(float)

    # --------------------------------------------------------
    # RETURNS
    # --------------------------------------------------------

    frame["DAILY_RETURN"] = price.pct_change(

        fill_method=None
    )

    frame["DAILY_RETURN_PCT"] = (

        frame["DAILY_RETURN"] * 100
    )

    frame["LOG_RETURN"] = np.log(price).diff()

    valid_prices = price.dropna()

    first_price = (

        valid_prices.iloc[0]

        if not valid_prices.empty

        else np.nan
    )

    frame["NORMALIZED_PRICE"] = (

        price / first_price * 100
    )

    frame["CUMULATIVE_RETURN_PCT"] = (

        (price / first_price - 1) * 100
    )

    # --------------------------------------------------------
    # SIMPLE MOVING AVERAGES
    # --------------------------------------------------------

    for window in SMA_WINDOWS_10:

        frame[f"SMA_{window}"] = (

            price.rolling(

                window,

                min_periods=window

            ).mean()
        )

        frame[f"PRICE_TO_SMA_{window}_PCT"] = (

            (

                safe_divide_10(

                    price,

                    frame[f"SMA_{window}"]
                )

                - 1

            ) * 100
        )

    # --------------------------------------------------------
    # EXPONENTIAL MOVING AVERAGES
    # --------------------------------------------------------

    # Reset recursive indicators after missing price records.

    price_segments = price.isna().cumsum()

    for window in EMA_WINDOWS_10:

        frame[f"EMA_{window}"] = (

            price.groupby(price_segments)

            .transform(

                lambda series: series.ewm(

                    span=window,

                    adjust=False,

                    min_periods=window

                ).mean()
            )

            .where(price.notna())
        )

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    frame["RSI_14"] = calculate_rsi_10(

        price,

        RSI_WINDOW_10
    )

    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    frame["MACD"] = (

        frame["EMA_12"]

        - frame["EMA_26"]
    )

    macd_segments = frame["MACD"].isna().cumsum()

    frame["MACD_SIGNAL"] = (

        frame["MACD"]

        .groupby(macd_segments)

        .transform(

            lambda series: series.ewm(

                span=9,

                adjust=False,

                min_periods=9

            ).mean()
        )

        .where(frame["MACD"].notna())
    )

    frame["MACD_HISTOGRAM"] = (

        frame["MACD"]

        - frame["MACD_SIGNAL"]
    )

    frame["MACD_NORMALIZED_PCT"] = (

        safe_divide_10(

            frame["MACD"],

            price

        ) * 100
    )

    # --------------------------------------------------------
    # MOMENTUM AND RATE OF CHANGE
    # --------------------------------------------------------

    for window in MOMENTUM_WINDOWS_10:

        frame[f"ROC_{window}_PCT"] = (

            price.pct_change(

                periods=window,

                fill_method=None

            ) * 100
        )

    # --------------------------------------------------------
    # BOLLINGER BANDS
    # --------------------------------------------------------

    frame["BB_MIDDLE"] = price.rolling(

        BOLLINGER_WINDOW_10,

        min_periods=BOLLINGER_WINDOW_10

    ).mean()

    frame["BB_STD"] = price.rolling(

        BOLLINGER_WINDOW_10,

        min_periods=BOLLINGER_WINDOW_10

    ).std(ddof=0)

    frame["BB_UPPER"] = (

        frame["BB_MIDDLE"]

        + BOLLINGER_STD_10 * frame["BB_STD"]
    )

    frame["BB_LOWER"] = (

        frame["BB_MIDDLE"]

        - BOLLINGER_STD_10 * frame["BB_STD"]
    )

    frame["BB_WIDTH_PCT"] = (

        safe_divide_10(

            frame["BB_UPPER"] - frame["BB_LOWER"],

            frame["BB_MIDDLE"]

        ) * 100
    )

    frame["BB_PERCENT_B"] = safe_divide_10(

        price - frame["BB_LOWER"],

        frame["BB_UPPER"] - frame["BB_LOWER"]
    )

    # --------------------------------------------------------
    # TRUE RANGE AND ATR
    # --------------------------------------------------------

    previous_close = price.shift(1)

    true_range_components = pd.concat(

        [

            high - low,

            (high - previous_close).abs(),

            (low - previous_close).abs()
        ],

        axis=1
    )

    frame["TRUE_RANGE"] = (

        true_range_components.max(axis=1)

        .where(

            high.notna()

            & low.notna()

            & previous_close.notna()
        )
    )

    frame["ATR_14"] = wilder_smoothing_10(

        frame["TRUE_RANGE"],

        ATR_WINDOW_10
    )

    frame["ATR_14_PCT"] = (

        safe_divide_10(

            frame["ATR_14"],

            price

        ) * 100
    )

    # --------------------------------------------------------
    # HISTORICAL VOLATILITY
    # --------------------------------------------------------

    for window in VOLATILITY_WINDOWS_10:

        frame[f"VOLATILITY_{window}_ANN_PCT"] = (

            frame["DAILY_RETURN"]

            .rolling(

                window,

                min_periods=window

            )

            .std(ddof=1)

            * np.sqrt(TRADING_DAYS_10)

            * 100
        )

    # --------------------------------------------------------
    # VOLUME INDICATORS
    # --------------------------------------------------------

    frame["VOLUME_SMA_20"] = volume.rolling(

        VOLUME_WINDOW_10,

        min_periods=VOLUME_WINDOW_10

    ).mean()

    # Relative volume uses the previous 20 sessions,
    # excluding the current session from its denominator.

    prior_average_volume = (

        volume.shift(1)

        .rolling(

            VOLUME_WINDOW_10,

            min_periods=VOLUME_WINDOW_10

        ).mean()
    )

    frame["RELATIVE_VOLUME_20"] = safe_divide_10(

        volume,

        prior_average_volume
    )

    signed_volume = (

        np.sign(price.diff()) * volume
    )

    # OBV resets after gaps rather than treating missing
    # volume or prices as zero.

    obv_segments = signed_volume.isna().cumsum()

    frame["OBV"] = (

        signed_volume.groupby(obv_segments)

        .cumsum()

        .where(signed_volume.notna())
    )

    frame["OBV_CHANGE_20"] = (

        frame["OBV"].diff(20)

        .where(

            obv_segments.eq(
                obv_segments.shift(20)
            )
        )
    )

    frame["TURNOVER_BRL_PROXY"] = (

        frame["CLOSE"] * volume
    )

    # --------------------------------------------------------
    # BENCHMARK RELATIVE PERFORMANCE
    # --------------------------------------------------------

    benchmark = benchmark_prices_10.reindex(

        frame.index
    )

    frame["BENCHMARK_RETURN"] = (

        benchmark_returns_10.reindex(frame.index)
    )

    frame["ACTIVE_RETURN_PCT"] = (

        frame["DAILY_RETURN"]

        - frame["BENCHMARK_RETURN"]

    ) * 100

    common = pd.concat(

        [

            price.rename("ASSET"),

            benchmark.rename("BENCHMARK")
        ],

        axis=1

    ).dropna()

    if not common.empty:

        first_asset = common["ASSET"].iloc[0]

        first_benchmark = common["BENCHMARK"].iloc[0]

        frame["RELATIVE_STRENGTH_INDEX"] = (

            safe_divide_10(

                price / first_asset,

                benchmark / first_benchmark

            ) * 100
        )

    else:

        frame["RELATIVE_STRENGTH_INDEX"] = np.nan

    for window in [21, 63, 252]:

        frame[f"RELATIVE_RETURN_{window}_PCT"] = (

            (

                price.pct_change(

                    window,

                    fill_method=None
                )

                -

                benchmark.pct_change(

                    window,

                    fill_method=None
                )

            ) * 100
        )

    # --------------------------------------------------------
    # DRAWDOWN
    # --------------------------------------------------------

    frame["RUNNING_PEAK"] = price.cummax()

    frame["DRAWDOWN_PCT"] = (

        (

            safe_divide_10(

                price,

                frame["RUNNING_PEAK"]
            )

            - 1

        ) * 100
    )

    frame["DRAWDOWN_DURATION_SESSIONS"] = (

        drawdown_duration_10(

            frame["DRAWDOWN_PCT"]
        )
    )

    frame["ROLLING_MAX_DRAWDOWN_252_PCT"] = (

        price.rolling(

            252,

            min_periods=252

        ).apply(

            lambda values: np.min(

                values / np.maximum.accumulate(values)

                - 1
            ),

            raw=True

        ) * 100
    )

    # --------------------------------------------------------
    # ROLLING MARKET BETA
    # --------------------------------------------------------

    for window in [63, 126, 252]:

        covariance = (

            frame["DAILY_RETURN"]

            .rolling(

                window,

                min_periods=window
            )

            .cov(frame["BENCHMARK_RETURN"])
        )

        benchmark_variance = (

            frame["BENCHMARK_RETURN"]

            .rolling(

                window,

                min_periods=window
            )

            .var()
        )

        frame[f"MARKET_BETA_{window}"] = (

            safe_divide_10(

                covariance,

                benchmark_variance
            )
        )

        frame[f"MARKET_CORRELATION_{window}"] = (

            frame["DAILY_RETURN"]

            .rolling(

                window,

                min_periods=window
            )

            .corr(frame["BENCHMARK_RETURN"])
        )

    # --------------------------------------------------------
    # MARKET REGIME
    # --------------------------------------------------------

    regime_ready = (

        price.notna()

        & frame["SMA_50"].notna()

        & frame["SMA_200"].notna()
    )

    bullish = (

        regime_ready

        & price.gt(

            frame["SMA_200"]

            * (1 + REGIME_THRESHOLD_10)
        )

        & frame["SMA_50"].gt(

            frame["SMA_200"]
        )
    )

    bearish = (

        regime_ready

        & price.lt(

            frame["SMA_200"]

            * (1 - REGIME_THRESHOLD_10)
        )

        & frame["SMA_50"].lt(

            frame["SMA_200"]
        )
    )

    frame["MARKET_REGIME"] = np.select(

        [

            bullish.to_numpy(

                dtype=bool,

                na_value=False
            ),

            bearish.to_numpy(

                dtype=bool,

                na_value=False
            ),

            regime_ready.to_numpy(

                dtype=bool,

                na_value=False
            )
        ],

        [

            "BULLISH",

            "BEARISH",

            "SIDEWAYS"
        ],

        default="INSUFFICIENT_HISTORY"
    )

    # --------------------------------------------------------
    # TECHNICAL EVENTS
    # --------------------------------------------------------

    frame["GOLDEN_CROSS"] = crossover_up_10(

        frame["SMA_50"],

        frame["SMA_200"]
    )

    frame["DEATH_CROSS"] = crossover_down_10(

        frame["SMA_50"],

        frame["SMA_200"]
    )

    frame["MACD_BULLISH_CROSS"] = crossover_up_10(

        frame["MACD"],

        frame["MACD_SIGNAL"]
    )

    frame["MACD_BEARISH_CROSS"] = crossover_down_10(

        frame["MACD"],

        frame["MACD_SIGNAL"]
    )

    frame["RSI_OVERSOLD"] = (

        frame["RSI_14"]

        .lt(RSI_OVERSOLD_10)

        .astype("boolean")

        .where(frame["RSI_14"].notna())
    )

    frame["RSI_OVERBOUGHT"] = (

        frame["RSI_14"]

        .gt(RSI_OVERBOUGHT_10)

        .astype("boolean")

        .where(frame["RSI_14"].notna())
    )

    frame["BB_UPPER_BREAKOUT"] = (

        price.gt(frame["BB_UPPER"])

        .astype("boolean")

        .where(

            price.notna()

            & frame["BB_UPPER"].notna()
        )
    )

    frame["BB_LOWER_BREAKOUT"] = (

        price.lt(frame["BB_LOWER"])

        .astype("boolean")

        .where(

            price.notna()

            & frame["BB_LOWER"].notna()
        )
    )

    # --------------------------------------------------------
    # EXPLORATORY DIVERGENCE SCREEN
    # --------------------------------------------------------

    # Trailing 20-session price and RSI changes.
    # This is not a confirmed pivot-based divergence.

    price_change_20 = price.pct_change(

        20,

        fill_method=None
    )

    rsi_change_20 = frame["RSI_14"].diff(20)

    divergence_ready = (

        price_change_20.notna()

        & rsi_change_20.notna()
    )

    frame["BULLISH_DIVERGENCE_CANDIDATE"] = (

        price_change_20.lt(0)

        & rsi_change_20.gt(0)

    ).astype("boolean").where(divergence_ready)

    frame["BEARISH_DIVERGENCE_CANDIDATE"] = (

        price_change_20.gt(0)

        & rsi_change_20.lt(0)

    ).astype("boolean").where(divergence_ready)

    # --------------------------------------------------------
    # TECHNICAL SCORE
    # --------------------------------------------------------

    # Transparent heuristic score.
    # Not a probability, recommendation or trained model.

    trend_component = np.sign(

        price - frame["SMA_200"]
    )

    momentum_component = np.sign(

        frame["MACD_HISTOGRAM"]
    )

    relative_component = np.sign(

        frame["RELATIVE_RETURN_63_PCT"]
    )

    medium_trend_component = np.sign(

        frame["SMA_50"] - frame["SMA_200"]
    )

    score_components = pd.concat(

        [

            trend_component,

            momentum_component,

            relative_component,

            medium_trend_component
        ],

        axis=1
    )

    frame["TECHNICAL_SCORE"] = (

        score_components.sum(

            axis=1,

            min_count=4
        )
    )

    frame["TECHNICAL_SCORE_NORMALIZED"] = (

        (

            frame["TECHNICAL_SCORE"] + 4

        ) / 8 * 100
    )

    frame["FEATURE_TIMING"] = (

        "AVAILABLE_AFTER_SESSION_CLOSE"
    )

    frame["POINT_IN_TIME_READY"] = False

    frame["INVESTMENT_SIGNAL_VALIDATED"] = False

    return frame.reset_index()


# ============================================================
# 13. EXECUTE TECHNICAL ENGINE
# ============================================================

technical_frames_10 = []

for ticker in eligible_assets_10:

    try:

        asset_data = df_10_market.loc[

            df_10_market["TICKER"].eq(ticker)

        ].copy()

        technical_data = technical_engine_10(

            asset_data,

            ticker
        )

        technical_frames_10.append(

            technical_data
        )

        print(

            f"{ticker:<15}",

            f"{len(technical_data):>6} sessions",

            "OK"
        )

    except Exception as error:

        ERRORS_10.append({

            "TICKER": ticker,

            "STAGE": "TECHNICAL_ENGINE",

            "ERROR": str(error)
        })

        print(ticker, "ERROR:", error)

if not technical_frames_10:

    raise RuntimeError(
        "No technical indicators calculated"
    )

df_10_technical = pd.concat(

    technical_frames_10,

    ignore_index=True
)

df_10_technical = df_10_technical.replace(

    [np.inf, -np.inf],

    np.nan
)

df_10_technical = df_10_technical.sort_values(

    ["TICKER", "DATE"]
).reset_index(drop=True)

df_10_technical_observed = df_10_technical.loc[

    df_10_technical["ADJ_CLOSE"].notna()

].copy()

print(

    "Technical panel:",

    df_10_technical.shape
)

print(

    "Observed asset sessions:",

    len(df_10_technical_observed)
)


# ============================================================
# 14. PERFORMANCE AND RECOVERY ANALYSIS
# ============================================================

section_10(
    "PERFORMANCE AND DRAWDOWN ANALYSIS"
)

performance_records_10 = []

for ticker, group in (

    df_10_technical_observed.groupby("TICKER")
):

    group = group.sort_values("DATE")

    prices = group["ADJ_CLOSE"].astype(float)

    returns = group["DAILY_RETURN"].dropna()

    drawdown = group["DRAWDOWN_PCT"]

    first_price = prices.iloc[0]

    last_price = prices.iloc[-1]

    total_return = (

        last_price / first_price - 1
    )

    elapsed_years = (

        (

            group["DATE"].iloc[-1]

            - group["DATE"].iloc[0]

        ).days / 365.25
    )

    cagr = (

        (

            last_price / first_price

        ) ** (1 / elapsed_years) - 1

        if elapsed_years > 0

        else np.nan
    )

    annualized_volatility = (

        returns.std(ddof=1)

        * np.sqrt(TRADING_DAYS_10)

        if len(returns) >= 2

        else np.nan
    )

    max_drawdown = drawdown.min()

    trough_position = int(

        np.nanargmin(

            drawdown.to_numpy(dtype=float)
        )
    )

    trough_date = group["DATE"].iloc[

        trough_position
    ]

    historical_prices = prices.iloc[

        :trough_position + 1
    ]

    peak_position = int(

        np.argmax(historical_prices.to_numpy())
    )

    peak_date = group["DATE"].iloc[

        peak_position
    ]

    peak_price = prices.iloc[peak_position]

    recovery_candidates = group.iloc[

        trough_position + 1:

    ].loc[

        lambda data: data["ADJ_CLOSE"].ge(

            peak_price
        )
    ]

    if max_drawdown >= -1e-10:

        recovery_date = pd.NaT

        recovery_days = 0

        recovery_status = "NO_DRAWDOWN"

    elif recovery_candidates.empty:

        recovery_date = pd.NaT

        recovery_days = np.nan

        recovery_status = "NOT_RECOVERED"

    else:

        recovery_date = (

            recovery_candidates["DATE"].iloc[0]
        )

        recovery_days = (

            recovery_date - trough_date

        ).days

        recovery_status = "RECOVERED"

    calmar_proxy = (

        cagr / abs(max_drawdown / 100)

        if pd.notna(cagr)

        and max_drawdown < -1e-10

        else np.nan
    )

    performance_records_10.append({

        "TICKER": ticker,

        "COMPANY": company_map_10.get(ticker),

        "SECTOR": sector_map_10.get(ticker),

        "START_DATE": group["DATE"].iloc[0],

        "END_DATE": group["DATE"].iloc[-1],

        "OBSERVATIONS": len(group),

        "VALID_RETURN_OBSERVATIONS": len(returns),

        "FIRST_ADJUSTED_PRICE": first_price,

        "LAST_ADJUSTED_PRICE": last_price,

        "CUMULATIVE_RETURN_PCT":

            total_return * 100,

        "CAGR_PCT": cagr * 100,

        "ANNUALIZED_VOLATILITY_PCT":

            annualized_volatility * 100,

        "MAX_DRAWDOWN_PCT": max_drawdown,

        "MAX_DRAWDOWN_PEAK_DATE": peak_date,

        "MAX_DRAWDOWN_TROUGH_DATE": trough_date,

        "RECOVERY_DATE": recovery_date,

        "RECOVERY_CALENDAR_DAYS": recovery_days,

        "RECOVERY_STATUS": recovery_status,

        "CURRENT_DRAWDOWN_PCT":

            drawdown.iloc[-1],

        "LONGEST_OBSERVED_DRAWDOWN_SESSIONS":

            group["DRAWDOWN_DURATION_SESSIONS"].max(),

        "CALMAR_RATIO_PROXY": calmar_proxy,

        "POSITIVE_RETURN_SESSIONS_PCT":

            returns.gt(0).mean() * 100,

        "PERFORMANCE_STATUS":

            "HISTORICAL_DESCRIPTIVE"
    })

df_10_performance = pd.DataFrame(

    performance_records_10
)

print(

    df_10_performance[

        [

            "TICKER",

            "CUMULATIVE_RETURN_PCT",

            "CAGR_PCT",

            "ANNUALIZED_VOLATILITY_PCT",

            "MAX_DRAWDOWN_PCT"
        ]

    ].round(2).to_string(index=False)
)


# ============================================================
# 15. LATEST TECHNICAL SNAPSHOT
# ============================================================

section_10(
    "LATEST TECHNICAL SNAPSHOT"
)

df_10_latest = (

    df_10_technical_observed

    .sort_values("DATE")

    .drop_duplicates(

        subset=["TICKER"],

        keep="last"
    )

    .copy()
)

df_10_latest["PRICE_AGE_DAYS"] = (

    market_reference_date_10

    - df_10_latest["DATE"]

).dt.days

df_10_latest["LATEST_PRICE_STATUS"] = np.where(

    df_10_latest["PRICE_AGE_DAYS"].eq(0),

    "CURRENT_REFERENCE_SESSION",

    "STALE_REFERENCE_SESSION"
)

snapshot_columns_10 = [

    "DATE",

    "TICKER",

    "COMPANY",

    "SECTOR",

    "CLOSE",

    "ADJ_CLOSE",

    "RSI_14",

    "MACD_NORMALIZED_PCT",

    "ROC_21_PCT",

    "ROC_63_PCT",

    "PRICE_TO_SMA_200_PCT",

    "VOLATILITY_21_ANN_PCT",

    "ATR_14_PCT",

    "BB_PERCENT_B",

    "RELATIVE_VOLUME_20",

    "RELATIVE_RETURN_63_PCT",

    "MARKET_BETA_252",

    "DRAWDOWN_PCT",

    "MARKET_REGIME",

    "TECHNICAL_SCORE_NORMALIZED",

    "PRICE_AGE_DAYS",

    "LATEST_PRICE_STATUS"
]

df_10_snapshot = df_10_latest[

    snapshot_columns_10

].copy()

print(

    df_10_snapshot[

        [

            "TICKER",

            "RSI_14",

            "ROC_63_PCT",

            "MARKET_REGIME",

            "TECHNICAL_SCORE_NORMALIZED"
        ]

    ].round(2).to_string(index=False)
)


# ============================================================
# 16. TECHNICAL EVENT INVENTORY
# ============================================================

section_10(
    "TECHNICAL EVENT INVENTORY"
)

event_columns_10 = [

    "GOLDEN_CROSS",

    "DEATH_CROSS",

    "MACD_BULLISH_CROSS",

    "MACD_BEARISH_CROSS",

    "RSI_OVERSOLD",

    "RSI_OVERBOUGHT",

    "BB_UPPER_BREAKOUT",

    "BB_LOWER_BREAKOUT",

    "BULLISH_DIVERGENCE_CANDIDATE",

    "BEARISH_DIVERGENCE_CANDIDATE"
]

event_frames_10 = []

for event in event_columns_10:

    mask = (

        df_10_technical_observed[event]

        .fillna(False)
    )

    events = df_10_technical_observed.loc[

        mask,

        [

            "DATE",

            "TICKER",

            "COMPANY",

            "SECTOR",

            "ADJ_CLOSE",

            "MARKET_REGIME"
        ]

    ].copy()

    events["EVENT"] = event

    events["EVENT_TIMING"] = (

        "AFTER_SESSION_CLOSE"
    )

    events["EARLIEST_EXECUTION"] = (

        "NEXT_AVAILABLE_SESSION"
    )

    events["BACKTEST_VALIDATED"] = False

    event_frames_10.append(events)

df_10_events = pd.concat(

    event_frames_10,

    ignore_index=True
)

df_10_event_summary = (

    df_10_events.groupby(

        ["TICKER", "EVENT"],

        as_index=False

    ).size()

    .rename(

        columns={"size": "EVENT_COUNT"}
    )
)

print(

    df_10_events.groupby("EVENT")

    .size()

    .to_string()
)


# ============================================================
# 17. SECTOR TECHNICAL SUMMARY
# ============================================================

section_10(
    "SECTOR TECHNICAL SUMMARY"
)

current_snapshot_10 = df_10_snapshot.loc[

    df_10_snapshot["PRICE_AGE_DAYS"].eq(0)

].copy()

df_10_sector_summary = (

    current_snapshot_10.groupby(

        "SECTOR",

        dropna=False,

        as_index=False

    ).agg(

        PILOT_ASSETS=("TICKER", "nunique"),

        MEDIAN_RSI=("RSI_14", "median"),

        MEDIAN_MOMENTUM_63_PCT=(

            "ROC_63_PCT",

            "median"
        ),

        MEDIAN_VOLATILITY_21_PCT=(

            "VOLATILITY_21_ANN_PCT",

            "median"
        ),

        MEDIAN_DRAWDOWN_PCT=(

            "DRAWDOWN_PCT",

            "median"
        ),

        MEDIAN_RELATIVE_RETURN_63_PCT=(

            "RELATIVE_RETURN_63_PCT",

            "median"
        ),

        MEDIAN_TECHNICAL_SCORE=(

            "TECHNICAL_SCORE_NORMALIZED",

            "median"
        )
    )
)

df_10_sector_summary["REPRESENTATION_STATUS"] = (

    np.where(

        df_10_sector_summary["PILOT_ASSETS"].eq(1),

        "SINGLE_ASSET_PROXY",

        "PILOT_SAMPLE_MEDIAN"
    )
)

df_10_regime_summary = (

    current_snapshot_10.groupby(

        ["SECTOR", "MARKET_REGIME"],

        dropna=False

    ).size()

    .unstack(fill_value=0)
)

print(

    df_10_sector_summary.round(2)

    .to_string(index=False)
)


# ============================================================
# 18. MACHINE LEARNING FEATURE ENGINEERING
# ============================================================

section_10(
    "TECHNICAL FEATURE ENGINEERING"
)

# Price-level indicators are excluded from the core
# cross-asset feature set where scale normalization
# is preferable.

FEATURE_COLUMNS_10 = [

    "DAILY_RETURN_PCT",

    "LOG_RETURN",

    "PRICE_TO_SMA_20_PCT",

    "PRICE_TO_SMA_50_PCT",

    "PRICE_TO_SMA_200_PCT",

    "RSI_14",

    "MACD_NORMALIZED_PCT",

    "ROC_5_PCT",

    "ROC_21_PCT",

    "ROC_63_PCT",

    "ROC_126_PCT",

    "ROC_252_PCT",

    "BB_WIDTH_PCT",

    "BB_PERCENT_B",

    "ATR_14_PCT",

    "VOLATILITY_21_ANN_PCT",

    "VOLATILITY_63_ANN_PCT",

    "VOLATILITY_252_ANN_PCT",

    "RELATIVE_VOLUME_20",

    "ACTIVE_RETURN_PCT",

    "RELATIVE_RETURN_21_PCT",

    "RELATIVE_RETURN_63_PCT",

    "RELATIVE_RETURN_252_PCT",

    "DRAWDOWN_PCT",

    "DRAWDOWN_DURATION_SESSIONS",

    "ROLLING_MAX_DRAWDOWN_252_PCT",

    "MARKET_BETA_63",

    "MARKET_BETA_126",

    "MARKET_BETA_252",

    "MARKET_CORRELATION_63",

    "MARKET_CORRELATION_126",

    "MARKET_CORRELATION_252",

    "TECHNICAL_SCORE_NORMALIZED"
]

feature_frames_10 = []

for ticker, group in df_10_technical.groupby(

    "TICKER"
):

    group = group.sort_values("DATE").copy()

    features = group[

        ["DATE", "TICKER", "COMPANY", "SECTOR"]

    ].copy()

    features["FEATURE_SOURCE_DATE"] = (

        group["DATE"].shift(1)
    )

    # Shift all indicators by one benchmark session.
    # The feature row for date t contains only values
    # calculated using observations through t-1.

    for column in FEATURE_COLUMNS_10:

        features[f"{column}_LAG1"] = (

            group[column].shift(1)
        )

    features["MARKET_REGIME_LAG1"] = (

        group["MARKET_REGIME"].shift(1)
    )

    features["FEATURE_TIMING_VALID"] = (

        features["FEATURE_SOURCE_DATE"].lt(

            features["DATE"]
        )
    )

    features["OBSERVED_ASSET_SESSION"] = (

        group["ADJ_CLOSE"].notna()
    )

    features["PRIOR_ASSET_SESSION_OBSERVED"] = (

        group["ADJ_CLOSE"].shift(1).notna()
    )

    lagged_columns = [

        f"{column}_LAG1"

        for column in FEATURE_COLUMNS_10
    ]

    features["FEATURE_COMPLETENESS_PCT"] = (

        features[lagged_columns]

        .notna()

        .mean(axis=1)

        * 100
    )

    features["TECHNICAL_FEATURES_COMPLETE"] = (

        features[lagged_columns]

        .notna()

        .all(axis=1)

        & features["FEATURE_TIMING_VALID"]

        & features["PRIOR_ASSET_SESSION_OBSERVED"]
    )

    # Historical adjusted prices can be revised
    # after subsequent corporate actions.

    features["POINT_IN_TIME_READY"] = False

    features["ML_READY"] = False

    feature_frames_10.append(features)

df_10_features = pd.concat(

    feature_frames_10,

    ignore_index=True
)

df_10_feature_coverage = pd.DataFrame([

    {

        "FEATURE": column,

        "AVAILABLE_OBSERVATIONS":

            df_10_features[column].count(),

        "COVERAGE_PCT":

            df_10_features[column].notna().mean() * 100
    }

    for column in df_10_features.columns

    if column.endswith("_LAG1")

    and column != "MARKET_REGIME_LAG1"
])

print(

    "Feature panel:",

    df_10_features.shape
)

print(

    "Numeric technical features:",

    len(FEATURE_COLUMNS_10)
)

print(

    "Complete technical feature rows:",

    int(

        df_10_features[

            "TECHNICAL_FEATURES_COMPLETE"

        ].sum()
    )
)


# ============================================================
# 19. TEMPORAL CONSISTENCY AUDIT
# ============================================================

section_10(
    "TEMPORAL CONSISTENCY AUDIT"
)

# Recalculate indicators on a truncated historical
# sample and compare them against the original
# calculations at the same historical cutoff.

prefix_audit_records_10 = []

audit_columns_10 = [

    "SMA_20",

    "SMA_50",

    "SMA_200",

    "EMA_12",

    "EMA_26",

    "RSI_14",

    "MACD",

    "MACD_SIGNAL",

    "ATR_14",

    "BB_UPPER",

    "BB_LOWER",

    "VOLATILITY_63_ANN_PCT",

    "ROC_63_PCT",

    "RELATIVE_VOLUME_20",

    "MARKET_BETA_126",

    "TECHNICAL_SCORE_NORMALIZED"
]

audit_assets_10 = eligible_assets_10[:3]

for ticker in audit_assets_10:

    original = df_10_technical.loc[

        df_10_technical["TICKER"].eq(ticker)

        & df_10_technical["ADJ_CLOSE"].notna()

    ].sort_values("DATE")

    if len(original) < 400:

        continue

    cutoff_position = int(

        len(original) * 0.70
    )

    cutoff_date = original["DATE"].iloc[

        cutoff_position
    ]

    truncated_source = df_10_market.loc[

        df_10_market["TICKER"].eq(ticker)

        & df_10_market["DATE"].le(cutoff_date)

    ].copy()

    recalculated = technical_engine_10(

        truncated_source,

        ticker
    )

    original_row = original.loc[

        original["DATE"].eq(cutoff_date)

    ].iloc[0]

    recalculated_row = recalculated.loc[

        recalculated["DATE"].eq(cutoff_date)

    ].iloc[0]

    for column in audit_columns_10:

        original_value = original_row[column]

        recalculated_value = recalculated_row[column]

        if (

            pd.isna(original_value)

            and pd.isna(recalculated_value)
        ):

            status = "NOT_TESTED"

        elif (

            pd.notna(original_value)

            and pd.notna(recalculated_value)

            and np.isclose(

                original_value,

                recalculated_value,

                rtol=1e-8,

                atol=1e-10
            )
        ):

            status = "PASSED"

        else:

            status = "FAILED"

        prefix_audit_records_10.append({

            "TICKER": ticker,

            "CUTOFF_DATE": cutoff_date,

            "INDICATOR": column,

            "ORIGINAL_VALUE": original_value,

            "TRUNCATED_VALUE": recalculated_value,

            "STATUS": status
        })

df_10_temporal_audit = pd.DataFrame(

    prefix_audit_records_10,

    columns=[

        "TICKER",

        "CUTOFF_DATE",

        "INDICATOR",

        "ORIGINAL_VALUE",

        "TRUNCATED_VALUE",

        "STATUS"
    ]
)

print(

    df_10_temporal_audit.groupby("STATUS")

    .size()

    .to_string()
)


# ============================================================
# 20. VALIDATION
# ============================================================

section_10(
    "DATA INTEGRITY VALIDATION"
)

validate_10(

    "Unique market observations",

    [

        not df_10_market.duplicated(

            ["TICKER", "DATE"]

        ).any()
    ]
)

validate_10(

    "Unique technical observations",

    [

        not df_10_technical.duplicated(

            ["TICKER", "DATE"]

        ).any()
    ]
)

validate_10(

    "Positive adjusted prices",

    df_10_technical_observed["ADJ_CLOSE"].gt(0)
)

validate_10(

    "Positive adjustment factors",

    df_10_market["ADJUSTMENT_FACTOR"].gt(0)
)

validate_10(

    "Adjusted high greater than low",

    df_10_market["ADJ_HIGH"].ge(

        df_10_market["ADJ_LOW"]
    )
)

validate_10(

    "RSI within zero and one hundred",

    df_10_technical["RSI_14"]

    .dropna()

    .between(-1e-8, 100.00000001)
)

validate_10(

    "ATR nonnegative",

    df_10_technical["ATR_14"]

    .dropna()

    .ge(0)
)

bb_valid_10 = df_10_technical.dropna(

    subset=[

        "BB_UPPER",

        "BB_MIDDLE",

        "BB_LOWER"
    ]
)

validate_10(

    "Bollinger band ordering",

    bb_valid_10["BB_UPPER"].ge(

        bb_valid_10["BB_MIDDLE"]
    )

    &

    bb_valid_10["BB_MIDDLE"].ge(

        bb_valid_10["BB_LOWER"]
    )
)

validate_10(

    "Drawdown nonpositive",

    df_10_technical["DRAWDOWN_PCT"]

    .dropna()

    .le(1e-8)
)

validate_10(

    "Drawdown lower bound",

    df_10_technical["DRAWDOWN_PCT"]

    .dropna()

    .ge(-100.00000001)
)

validate_10(

    "Historical volatility nonnegative",

    df_10_technical["VOLATILITY_21_ANN_PCT"]

    .dropna()

    .ge(0)
)

validate_10(

    "Technical score bounds",

    df_10_technical["TECHNICAL_SCORE_NORMALIZED"]

    .dropna()

    .between(0, 100)
)

validate_10(

    "Market correlation bounds",

    df_10_technical["MARKET_CORRELATION_252"]

    .dropna()

    .between(-1.000001, 1.000001)
)

validate_10(

    "Relative volume nonnegative",

    df_10_technical["RELATIVE_VOLUME_20"]

    .dropna()

    .ge(0)
)

validate_10(

    "Lagged feature source precedes observation",

    df_10_features.loc[

        df_10_features["FEATURE_SOURCE_DATE"].notna(),

        "FEATURE_TIMING_VALID"
    ]
)

validate_10(

    "Unique feature observations",

    [

        not df_10_features.duplicated(

            ["TICKER", "DATE"]

        ).any()
    ]
)

validate_10(

    "Historical prefix consistency",

    df_10_temporal_audit.loc[

        df_10_temporal_audit["STATUS"]

        .ne("NOT_TESTED"),

        "STATUS"

    ].eq("PASSED")
)

validate_10(

    "Unverified point-in-time readiness blocked",

    df_10_features["POINT_IN_TIME_READY"].eq(False)
)

validate_10(

    "Unvalidated machine learning readiness blocked",

    df_10_features["ML_READY"].eq(False)
)

validate_10(

    "No infinite technical values",

    [

        not np.isinf(

            df_10_technical.select_dtypes(

                include=[np.number]

            ).to_numpy(

                dtype=float,

                na_value=np.nan
            )

        ).any()
    ]
)

df_10_validation = pd.DataFrame(

    VALIDATIONS_10
)

print(

    df_10_validation.to_string(index=False)
)


# ============================================================
# 21. DATA GOVERNANCE
# ============================================================

df_10_readiness = pd.DataFrame([

    {

        "COMPONENT": "Technical indicators",

        "STATUS": "AVAILABLE"
    },

    {

        "COMPONENT": "Historical adjusted OHLC",

        "STATUS": "VENDOR_ADJUSTED"
    },

    {

        "COMPONENT": "Volume corporate-action audit",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Technical feature lagging",

        "STATUS": "IMPLEMENTED"
    },

    {

        "COMPONENT": "Historical prefix audit",

        "STATUS": (

            "PASSED"

            if (

                df_10_temporal_audit["STATUS"]

                .eq("PASSED").any()

                and not df_10_temporal_audit["STATUS"]

                .eq("FAILED").any()
            )

            else "REVIEW_REQUIRED"
        )
    },

    {

        "COMPONENT": "Point-in-time data vintage",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Survivorship bias control",

        "STATUS": "PENDING"
    },

    {

        "COMPONENT": "Technical signal backtesting",

        "STATUS": "PENDING_SCRIPT_14"
    },

    {

        "COMPONENT": "Machine learning validation",

        "STATUS": "PENDING_SCRIPT_13"
    },

    {

        "COMPONENT": "Investment recommendations",

        "STATUS": "BLOCKED"
    }
])


# ============================================================
# 22. VISUALIZATION UTILITIES
# ============================================================

section_10(
    "TECHNICAL VISUAL ANALYTICS"
)

if SELECTED_ASSET_10 not in (

    df_10_technical_observed["TICKER"].unique()
):

    SELECTED_ASSET_10 = (

        df_10_technical_observed["TICKER"].iloc[0]
    )

selected_10 = (

    df_10_technical_observed.loc[

        df_10_technical_observed["TICKER"]

        .eq(SELECTED_ASSET_10)

    ]

    .sort_values("DATE")

    .set_index("DATE")

    .tail(252)
)

selected_company_10 = company_map_10.get(

    SELECTED_ASSET_10,

    SELECTED_ASSET_10
)


def heatmap_10(

    matrix,

    title,

    number,

    filename,

    vmin=None,

    vmax=None,

    cmap="RdBu_r"
):

    if matrix.empty or not matrix.notna().any().any():

        skip_plot_10(

            number,

            "No eligible observations"
        )

        return

    matrix = matrix.astype(float)

    fig, ax = plt.subplots(

        figsize=(

            max(10, len(matrix.columns) * 1.5),

            max(6, len(matrix.index) * 0.42)
        )
    )

    image = ax.imshow(

        np.ma.masked_invalid(

            matrix.to_numpy()
        ),

        aspect="auto",

        cmap=cmap,

        vmin=vmin,

        vmax=vmax
    )

    ax.set_xticks(

        range(len(matrix.columns))
    )

    ax.set_xticklabels(

        matrix.columns,

        rotation=35,

        ha="right"
    )

    ax.set_yticks(

        range(len(matrix.index))
    )

    ax.set_yticklabels(matrix.index)

    for row in range(len(matrix.index)):

        for column in range(len(matrix.columns)):

            value = matrix.iloc[row, column]

            if pd.notna(value):

                ax.text(

                    column,

                    row,

                    f"{value:.1f}",

                    ha="center",

                    va="center",

                    fontsize=8
                )

    ax.set_title(title)

    fig.colorbar(

        image,

        ax=ax,

        shrink=0.8
    )

    finish_plot_10(

        fig,

        number,

        filename
    )


# ============================================================
# 23. PLOT 280 - TECHNICAL DASHBOARD
# ============================================================

fig, axes = plt.subplots(

    4,

    1,

    figsize=(15, 13),

    sharex=True,

    gridspec_kw={

        "height_ratios": [3, 1, 1, 1]
    }
)

axes[0].plot(

    selected_10.index,

    selected_10["ADJ_CLOSE"],

    label="Adjusted Close",

    color="black",

    linewidth=1.5
)

for window in SMA_WINDOWS_10:

    axes[0].plot(

        selected_10.index,

        selected_10[f"SMA_{window}"],

        label=f"SMA {window}",

        linewidth=1.1
    )

axes[0].fill_between(

    selected_10.index,

    selected_10["BB_LOWER"].to_numpy(dtype=float),

    selected_10["BB_UPPER"].to_numpy(dtype=float),

    alpha=0.12,

    label="Bollinger Bands"
)

axes[0].set_ylabel("Adjusted price (BRL)")

axes[0].legend(loc="upper left")

axes[0].set_title(

    f"{selected_company_10} - Technical Dashboard"
)

axes[1].plot(

    selected_10.index,

    selected_10["RSI_14"],

    color="purple"
)

axes[1].axhline(

    70,

    linestyle="--",

    color="red"
)

axes[1].axhline(

    30,

    linestyle="--",

    color="green"
)

axes[1].set_ylim(0, 100)

axes[1].set_ylabel("RSI 14")

axes[2].plot(

    selected_10.index,

    selected_10["MACD"],

    label="MACD"
)

axes[2].plot(

    selected_10.index,

    selected_10["MACD_SIGNAL"],

    label="Signal"
)

axes[2].bar(

    selected_10.index,

    selected_10["MACD_HISTOGRAM"],

    alpha=0.4
)

axes[2].set_ylabel("MACD")

axes[2].legend()

axes[3].bar(

    selected_10.index,

    selected_10["VOLUME"],

    alpha=0.5
)

axes[3].plot(

    selected_10.index,

    selected_10["VOLUME_SMA_20"],

    label="Volume SMA 20"
)

axes[3].set_ylabel("Reported volume")

axes[3].legend()

for ax in axes:

    ax.grid(alpha=0.2)

finish_plot_10(

    fig,

    280,

    "selected_asset_technical_dashboard"
)


# ============================================================
# 24. PLOT 281 - NORMALIZED PERFORMANCE
# ============================================================

# Common-start comparison avoids comparing different
# investment horizons.

price_panel_10 = (

    df_10_technical.pivot(

        index="DATE",

        columns="TICKER",

        values="ADJ_CLOSE"
    )
)

price_panel_10[BENCHMARK_10] = (

    benchmark_prices_10
)

common_prices_10 = price_panel_10.dropna()

if not common_prices_10.empty:

    common_start_10 = common_prices_10.index[0]

    normalized_panel_10 = (

        price_panel_10.loc[common_start_10:]

        .div(common_prices_10.iloc[0])

        * 100
    )

    fig, ax = plt.subplots(figsize=(15, 9))

    for ticker in normalized_panel_10.columns:

        if ticker == BENCHMARK_10:

            ax.plot(

                normalized_panel_10.index,

                normalized_panel_10[ticker],

                color="black",

                linewidth=2.8,

                label="Ibovespa"
            )

        else:

            ax.plot(

                normalized_panel_10.index,

                normalized_panel_10[ticker],

                linewidth=1,

                alpha=0.75,

                label=ticker
            )

    ax.set_title(

        "Normalized Asset Performance - Common Start"
    )

    ax.set_ylabel("Base 100")

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=8
    )

    ax.grid(alpha=0.2)

    finish_plot_10(

        fig,

        281,

        "normalized_market_performance"
    )

else:

    skip_plot_10(

        281,

        "No common start date"
    )


# ============================================================
# 25. PLOT 282 - MOMENTUM HEATMAP
# ============================================================

momentum_matrix_10 = (

    df_10_latest.set_index("TICKER")[

        [

            "ROC_5_PCT",

            "ROC_21_PCT",

            "ROC_63_PCT",

            "ROC_126_PCT",

            "ROC_252_PCT"
        ]
    ]
)

momentum_matrix_10.columns = [

    "5D", "21D", "63D", "126D", "252D"
]

heatmap_10(

    momentum_matrix_10,

    "Cross-Asset Momentum Returns (%)",

    282,

    "cross_asset_momentum_heatmap"
)


# ============================================================
# 26. PLOT 283 - RSI COMPARISON
# ============================================================

rsi_plot_10 = df_10_latest.dropna(

    subset=["RSI_14"]

).sort_values("RSI_14")

if not rsi_plot_10.empty:

    fig, ax = plt.subplots(figsize=(11, 8))

    colors = np.select(

        [

            rsi_plot_10["RSI_14"].lt(30),

            rsi_plot_10["RSI_14"].gt(70)
        ],

        [

            "seagreen",

            "firebrick"
        ],

        default="steelblue"
    )

    ax.barh(

        rsi_plot_10["TICKER"],

        rsi_plot_10["RSI_14"],

        color=colors
    )

    ax.axvline(

        30,

        color="green",

        linestyle="--"
    )

    ax.axvline(

        70,

        color="red",

        linestyle="--"
    )

    ax.set_xlim(0, 100)

    ax.set_title(

        "Relative Strength Index - Latest Observations"
    )

    ax.set_xlabel("RSI 14")

    finish_plot_10(

        fig,

        283,

        "latest_rsi_comparison"
    )

else:

    skip_plot_10(283, "RSI unavailable")


# ============================================================
# 27. PLOT 284 - RISK RETURN MAP
# ============================================================

risk_return_10 = df_10_performance.dropna(

    subset=[

        "CAGR_PCT",

        "ANNUALIZED_VOLATILITY_PCT"
    ]
)

if not risk_return_10.empty:

    fig, ax = plt.subplots(figsize=(13, 9))

    for sector, group in risk_return_10.groupby(

        "SECTOR",

        dropna=False
    ):

        ax.scatter(

            group["ANNUALIZED_VOLATILITY_PCT"],

            group["CAGR_PCT"],

            s=65,

            alpha=0.8,

            label=str(sector)
        )

        for _, row in group.iterrows():

            ax.annotate(

                row["TICKER"],

                (

                    row["ANNUALIZED_VOLATILITY_PCT"],

                    row["CAGR_PCT"]
                ),

                xytext=(4, 4),

                textcoords="offset points",

                fontsize=8
            )

    ax.axhline(

        0,

        color="black",

        linewidth=0.8
    )

    ax.set_xlabel("Annualized volatility (%)")

    ax.set_ylabel("Historical CAGR (%)")

    ax.set_title(

        "Historical Risk-Return Map - Pilot Assets"
    )

    ax.legend(

        loc="upper left",

        bbox_to_anchor=(1.01, 1),

        fontsize=8
    )

    ax.grid(alpha=0.2)

    finish_plot_10(

        fig,

        284,

        "historical_risk_return_map"
    )

else:

    skip_plot_10(284, "Performance unavailable")


# ============================================================
# 28. PLOT 285 - MAXIMUM DRAWDOWN
# ============================================================

drawdown_plot_10 = (

    df_10_performance.sort_values(

        "MAX_DRAWDOWN_PCT"
    )
)

fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(

    drawdown_plot_10["TICKER"],

    drawdown_plot_10["MAX_DRAWDOWN_PCT"],

    color="firebrick",

    alpha=0.8
)

ax.set_title(

    "Historical Maximum Drawdown by Asset"
)

ax.set_xlabel("Maximum drawdown (%)")

ax.grid(axis="x", alpha=0.25)

finish_plot_10(

    fig,

    285,

    "maximum_drawdown_comparison"
)


# ============================================================
# 29. PLOT 286 - VOLATILITY HEATMAP
# ============================================================

volatility_matrix_10 = (

    df_10_latest.set_index("TICKER")[

        [

            "VOLATILITY_21_ANN_PCT",

            "VOLATILITY_63_ANN_PCT",

            "VOLATILITY_252_ANN_PCT"
        ]
    ]
)

volatility_matrix_10.columns = [

    "21D",

    "63D",

    "252D"
]

heatmap_10(

    volatility_matrix_10,

    "Annualized Historical Volatility (%)",

    286,

    "historical_volatility_heatmap",

    vmin=0,

    cmap="YlOrRd"
)


# ============================================================
# 30. PLOT 287 - RELATIVE PERFORMANCE
# ============================================================

relative_matrix_10 = (

    df_10_latest.set_index("TICKER")[

        [

            "RELATIVE_RETURN_21_PCT",

            "RELATIVE_RETURN_63_PCT",

            "RELATIVE_RETURN_252_PCT"
        ]
    ]
)

relative_matrix_10.columns = [

    "21D",

    "63D",

    "252D"
]

heatmap_10(

    relative_matrix_10,

    "Performance Relative to Ibovespa (Percentage Points)",

    287,

    "relative_performance_ibovespa"
)


# ============================================================
# 31. PLOT 288 - MARKET REGIME
# ============================================================

if not df_10_regime_summary.empty:

    regime_plot_10 = df_10_regime_summary.copy()

    regime_colors_10 = {

        "BULLISH": "seagreen",

        "BEARISH": "firebrick",

        "SIDEWAYS": "slategray",

        "INSUFFICIENT_HISTORY": "lightgray"
    }

    fig, ax = plt.subplots(figsize=(12, 8))

    regime_plot_10.plot(

        kind="barh",

        stacked=True,

        ax=ax,

        color=[

            regime_colors_10.get(

                col,

                "gray"
            )

            for col in regime_plot_10.columns
        ]
    )

    ax.set_title(

        "Latest Market Regime by Pilot Sector"
    )

    ax.set_xlabel("Number of assets")

    ax.legend(title="Market regime")

    finish_plot_10(

        fig,

        288,

        "sector_market_regimes"
    )

else:

    skip_plot_10(288, "Sector regimes unavailable")


# ============================================================
# 32. PLOT 289 - TECHNICAL SCORE
# ============================================================

score_plot_10 = current_snapshot_10.dropna(

    subset=["TECHNICAL_SCORE_NORMALIZED"]

).sort_values(

    "TECHNICAL_SCORE_NORMALIZED"
)

if not score_plot_10.empty:

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(

        score_plot_10["TICKER"],

        score_plot_10["TECHNICAL_SCORE_NORMALIZED"]
    )

    ax.axvline(

        50,

        color="black",

        linestyle="--",

        label="Neutral reference"
    )

    ax.set_xlim(0, 100)

    ax.set_title(

        "Technical Condition Score - Exploratory Heuristic"
    )

    ax.set_xlabel("Technical score (0-100)")

    ax.legend()

    finish_plot_10(

        fig,

        289,

        "technical_condition_score"
    )

else:

    skip_plot_10(289, "Technical scores unavailable")


# ============================================================
# 33. PLOT 290 - SECTOR MOMENTUM AND VOLATILITY
# ============================================================

sector_plot_10 = df_10_sector_summary.dropna(

    subset=[

        "MEDIAN_MOMENTUM_63_PCT",

        "MEDIAN_VOLATILITY_21_PCT"
    ]
)

if not sector_plot_10.empty:

    fig, ax = plt.subplots(figsize=(13, 8))

    ax.scatter(

        sector_plot_10["MEDIAN_VOLATILITY_21_PCT"],

        sector_plot_10["MEDIAN_MOMENTUM_63_PCT"],

        s=sector_plot_10["PILOT_ASSETS"] * 90,

        alpha=0.75
    )

    for _, row in sector_plot_10.iterrows():

        ax.annotate(

            str(row["SECTOR"]),

            (

                row["MEDIAN_VOLATILITY_21_PCT"],

                row["MEDIAN_MOMENTUM_63_PCT"]
            ),

            xytext=(5, 5),

            textcoords="offset points",

            fontsize=9
        )

    ax.axhline(

        0,

        color="black",

        linestyle="--"
    )

    ax.set_title(

        "Pilot Sector Momentum versus Volatility"
    )

    ax.set_xlabel(

        "Median annualized 21-day volatility (%)"
    )

    ax.set_ylabel(

        "Median 63-day return (%)"
    )

    ax.grid(alpha=0.2)

    finish_plot_10(

        fig,

        290,

        "sector_momentum_volatility"
    )

else:

    skip_plot_10(290, "Sector indicators unavailable")


# ============================================================
# 34. PLOT 291 - FEATURE COVERAGE
# ============================================================

coverage_plot_10 = (

    df_10_feature_coverage.sort_values(

        "COVERAGE_PCT"
    )
)

fig, ax = plt.subplots(figsize=(12, 13))

ax.barh(

    coverage_plot_10["FEATURE"],

    coverage_plot_10["COVERAGE_PCT"]
)

ax.set_xlim(0, 100)

ax.set_title(

    "Technical Feature Availability for Future Modeling"
)

ax.set_xlabel("Available observations (%)")

ax.grid(axis="x", alpha=0.2)

finish_plot_10(

    fig,

    291,

    "technical_feature_coverage"
)


# ============================================================
# 35. REPORT GENERATION
# ============================================================

section_10(
    "REPORT GENERATION"
)

df_10_errors = pd.DataFrame(

    ERRORS_10,

    columns=[

        "TICKER",

        "STAGE",

        "ERROR"
    ]
)

df_10_warnings = pd.DataFrame(

    WARNINGS_10,

    columns=[

        "TICKER",

        "STAGE",

        "WARNING"
    ]
)

df_10_skipped_plots = pd.DataFrame(

    SKIPPED_PLOTS_10,

    columns=[

        "PLOT",

        "REASON"
    ]
)

REPORT_DATAFRAMES_10 = {

    "10_technical_indicators.csv":

        df_10_technical,

    "10_technical_snapshot.csv":

        df_10_snapshot,

    "10_asset_performance.csv":

        df_10_performance,

    "10_technical_events.csv":

        df_10_events,

    "10_technical_event_summary.csv":

        df_10_event_summary,

    "10_sector_technical_summary.csv":

        df_10_sector_summary,

    "10_technical_features.csv":

        df_10_features,

    "10_feature_coverage.csv":

        df_10_feature_coverage,

    "10_temporal_audit.csv":

        df_10_temporal_audit,

    "10_validation.csv":

        df_10_validation,

    "10_readiness.csv":

        df_10_readiness,

    "10_errors.csv":

        df_10_errors,

    "10_warnings.csv":

        df_10_warnings,

    "10_rejected_market_records.csv":

        df_10_rejected_market,

    "10_conflicting_market_records.csv":

        df_10_conflicting_records,

    "10_skipped_plots.csv":

        df_10_skipped_plots
}

for filename, dataframe in REPORT_DATAFRAMES_10.items():

    save_report_10(

        dataframe,

        filename
    )

save_report_10(

    df_10_regime_summary,

    "10_sector_regime_summary.csv",

    index=True
)


# ============================================================
# 36. EXPORT TO SPYDER
# ============================================================

ip_10 = get_ipython()

if ip_10 is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_10_")

            and isinstance(value, pd.DataFrame)
        ):

            ip_10.user_ns[name] = value

    ip_10.user_ns["FEATURE_COLUMNS_10"] = (

        FEATURE_COLUMNS_10.copy()
    )


# ============================================================
# 37. FINAL EXECUTION STATUS
# ============================================================

section_10(
    "FINAL EXECUTION STATUS - SCRIPT 10"
)

print(

    "Eligible assets:",

    len(eligible_assets_10)
)

print(

    "Successfully processed assets:",

    df_10_technical["TICKER"].nunique()
)

print(

    "Pilot sectors:",

    df_10_asset_master["SECTOR"].nunique()
)

print(

    "Market reference date:",

    market_reference_date_10.date()
)

print(

    "Valid market records:",

    len(df_10_market)
)

print(

    "Technical indicator panel:",

    df_10_technical.shape
)

print(

    "Observed asset sessions:",

    len(df_10_technical_observed)
)

print(

    "Performance records:",

    len(df_10_performance)
)

print(

    "Technical event records:",

    len(df_10_events)
)

print(

    "Technical feature panel:",

    df_10_features.shape
)

print(

    "Numeric technical features:",

    len(FEATURE_COLUMNS_10)
)

print(

    "Complete technical feature rows:",

    int(

        df_10_features[

            "TECHNICAL_FEATURES_COMPLETE"

        ].sum()
    )
)

print(

    "Temporal audit observations:",

    len(df_10_temporal_audit)
)

print(

    "Temporal audit failures:",

    int(

        df_10_temporal_audit["STATUS"]

        .eq("FAILED").sum()
    )
)

print(

    "Validation failures:",

    int(df_10_validation["FAILED"].sum())
)

print(

    "Validation checks not tested:",

    int(

        df_10_validation["STATUS"]

        .eq("NOT_TESTED").sum()
    )
)

print(

    "Technical engine errors:",

    len(df_10_errors)
)

print(

    "Generated plots:",

    len(PLOTS_10)
)

print(

    "Skipped plots:",

    len(SKIPPED_PLOTS_10)
)

print(

    "Reports saved:",

    len(REPORTS_10)
)

print(

    "Output files saved:",

    SAVE_OUTPUTS_10
)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_10:.2f}s"
)

print("Additional API requests: NO")

print("Original source modification: NO")

print("Synthetic historical data: NO")

print("Technical feature lagging: IMPLEMENTED")

print("Point-in-time ready: NO")

print("Machine learning ready: NO")

print("Backtesting completed: NO")

print("Investment recommendation ready: NO")

if not df_10_errors.empty:

    section_10(
        "TECHNICAL ENGINE ERRORS"
    )

    print(

        df_10_errors.to_string(index=False)
    )

if not df_10_skipped_plots.empty:

    section_10(
        "SKIPPED PLOTS"
    )

    print(

        df_10_skipped_plots.to_string(index=False)
    )

print("=" * 95)

if (

    df_10_validation["FAILED"].sum() == 0

    and df_10_errors.empty

    and df_10_technical["TICKER"].nunique()

    == len(eligible_assets_10)

):

    print(

        "STATUS: TECHNICAL ANALYSIS COMPLETED"
    )

else:

    print(

        "STATUS: TECHNICAL ANALYSIS REVIEW REQUIRED"
    )

print("=" * 95)