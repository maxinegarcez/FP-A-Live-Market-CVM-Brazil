# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 15:20:14 2026

@author: maxin
"""


"""
=====================================================================
FP&A LIVE MARKET - CVM BRAZIL
SCRIPT 14 - MODEL VALIDATION & BACKTESTING
=====================================================================

MODEL RISK MANAGEMENT AND PREDICTIVE VALIDATION

- Purged walk-forward validation
- Expanding and rolling training windows
- Regression and classification challengers
- Training-only feature selection
- Nested temporal model selection
- Probability calibration
- Classification threshold optimization
- Baseline skill scores
- Block bootstrap confidence intervals
- Multiple-testing adjustment
- Economic strategy backtesting
- Transaction cost sensitivity
- Model acceptance gates
- Consolidated executive visual analytics

No additional API requests.
No dependency installation.
No fundamental valuation integration.

=====================================================================
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.dummy import (
    DummyRegressor,
    DummyClassifier
)

from sklearn.linear_model import (
    Ridge,
    LogisticRegression
)

from sklearn.tree import (
    DecisionTreeRegressor,
    DecisionTreeClassifier
)

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

from sklearn.calibration import calibration_curve

from xgboost import (
    XGBRegressor,
    XGBClassifier
)

from IPython import get_ipython


# =====================================================================
# 01. CONFIGURATION
# =====================================================================

START_TIME_14 = time.perf_counter()

SAVE_OUTPUTS_14 = True

PROJECT_ROOT_14 = Path(
    r"C:\MAXINE GARCEZ 2025\DATA\HD Documentos"
    r"\USP ESALQ MBA Data Science & Analytics"
    r"\TCC\FP&A_Live_Market_CVM_Brazil"
)

REPORTS_DIR_14 = PROJECT_ROOT_14 / "OUTPUT" / "REPORTS"
PLOTS_DIR_14 = PROJECT_ROOT_14 / "OUTPUT" / "PLOTS"

REPORTS_DIR_14.mkdir(parents=True, exist_ok=True)
PLOTS_DIR_14.mkdir(parents=True, exist_ok=True)

RANDOM_STATE_14 = 42

TRADING_DAYS_14 = 252

N_JOBS_14 = 2
N_ESTIMATORS_14 = 60

HORIZONS_14 = {
    "SHORT_TERM": 21,
    "MEDIUM_TERM": 63,
    "LONG_TERM": 252
}

TRAINING_WINDOWS_14 = [
    "EXPANDING",
    "ROLLING"
]

ROLLING_TRAIN_SESSIONS_14 = 504

INITIAL_TRAIN_SESSIONS_14 = 504

OUTER_TEST_SESSIONS_14 = 126

INNER_VALIDATION_SESSIONS_14 = 126

MIN_TRAIN_DATES_14 = 252
MIN_VALIDATION_DATES_14 = 60
MIN_TEST_DATES_14 = 60

MIN_FEATURE_COVERAGE_14 = 0.80
MIN_ROW_COVERAGE_14 = 0.80

MIN_FEATURES_14 = 5
MAX_FEATURES_14 = 25

MIN_CLASS_COUNT_14 = 10

THRESHOLDS_14 = np.arange(
    0.30,
    0.71,
    0.05
)

BOOTSTRAP_ITERATIONS_14 = 1000

MIN_FOLDS_FOR_ACCEPTANCE_14 = 3

MIN_BASELINE_IMPROVEMENT_14 = 0.02

MIN_POSITIVE_FOLD_RATIO_14 = 0.60

SIGNIFICANCE_LEVEL_14 = 0.05

TRANSACTION_COST_BPS_14 = [
    0,
    5,
    10,
    25,
    50
]

BASE_TRANSACTION_COST_BPS_14 = 10

INITIAL_CAPITAL_14 = 100000.0

DPI_14 = 300

VALIDATIONS_14 = []
ERRORS_14 = []
WARNINGS_14 = []
REPORTS_14 = []
PLOTS_14 = []
SKIPPED_PLOTS_14 = []

rng_14 = np.random.default_rng(
    RANDOM_STATE_14
)


# =====================================================================
# 02. UTILITIES
# =====================================================================

def section_14(title):

    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def get_memory_14(name):

    namespaces = [globals()]

    ip = get_ipython()

    if ip is not None:

        namespaces.append(ip.user_ns)

        if hasattr(ip, "user_global_ns"):

            namespaces.append(ip.user_global_ns)

    for namespace in namespaces:

        if name in namespace:

            return namespace[name]

    raise NameError(
        f"Required memory object unavailable: {name}"
    )


def require_columns_14(df, columns, name):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise KeyError(
            f"{name}: missing columns {missing}"
        )


def save_report_14(df, filename):

    if SAVE_OUTPUTS_14:

        df.to_csv(
            REPORTS_DIR_14 / filename,
            index=False,
            encoding="utf-8-sig"
        )

        REPORTS_14.append(filename)


def finish_plot_14(fig, number, name):

    fig.tight_layout()

    if SAVE_OUTPUTS_14:

        fig.savefig(
            PLOTS_DIR_14 / f"{number:03d}_{name}.png",
            dpi=DPI_14,
            bbox_inches="tight"
        )

    PLOTS_14.append(number)

    plt.show()
    plt.close(fig)


def skip_plot_14(number, reason):

    SKIPPED_PLOTS_14.append({
        "PLOT": number,
        "REASON": reason
    })


def validate_14(name, conditions):

    series = pd.Series(
        conditions,
        dtype="boolean"
    ).fillna(False)

    tested = len(series)
    passed = int(series.sum())
    failed = tested - passed

    VALIDATIONS_14.append({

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


def normalize_date_14(series):

    return pd.to_datetime(
        series,
        errors="coerce",
        utc=True
    ).dt.tz_convert(None).dt.normalize()


def class_available_14(y):

    counts = pd.Series(y).value_counts()

    return (
        len(counts) == 2
        and counts.min() >= MIN_CLASS_COUNT_14
    )


def probability_14(model, X):

    classes = list(
        model.named_steps["model"].classes_
    )

    return model.predict_proba(X)[
        :, classes.index(1)
    ]


def skill_score_14(model_loss, baseline_loss):

    if baseline_loss <= 1e-12:

        return np.nan

    return 1 - model_loss / baseline_loss


def bh_adjustment_14(pvalues):

    values = np.asarray(
        pvalues,
        dtype=float
    )

    result = np.full(
        len(values),
        np.nan
    )

    valid = np.isfinite(values)

    p = values[valid]

    if len(p) == 0:

        return result

    order = np.argsort(p)

    ranked = p[order]

    adjusted = (
        ranked * len(ranked)
        / np.arange(1, len(ranked) + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    restored = np.empty(len(p))

    restored[order] = adjusted

    result[valid] = restored

    return result


# =====================================================================
# 03. EXECUTION HEADER
# =====================================================================

section_14(
    "SCRIPT 14 - MODEL VALIDATION & BACKTESTING"
)

print("Execution timestamp:", pd.Timestamp.now())
print("Project root:", PROJECT_ROOT_14)
print("Save outputs:", SAVE_OUTPUTS_14)
print("Training windows:", TRAINING_WINDOWS_14)
print("Parallel jobs:", N_JOBS_14)

print("Additional API requests: DISABLED")
print("Dependency installation: DISABLED")


# =====================================================================
# 04. MEMORY SOURCES
# =====================================================================

section_14(
    "IN-MEMORY SOURCE VALIDATION"
)

source_ml_14 = get_memory_14(
    "df_13_ml_panel"
)

source_market_14 = get_memory_14(
    "df_13_market"
)

source_assets_14 = get_memory_14(
    "df_13_asset_master"
)

source_comparison_14 = get_memory_14(
    "df_13_baseline_comparison"
)

source_groups_14 = get_memory_14(
    "df_13_model_groups"
)

source_features_14 = get_memory_14(
    "FEATURE_COLUMNS_13"
)

source_split_14 = get_memory_14(
    "df_13_split_design"
)

require_columns_14(
    source_ml_14,
    [
        "DATE",
        "TICKER",
        "COMPANY",
        "SECTOR",
        "HORIZON",
        "TARGET_RETURN",
        "TARGET_CLASS",
        "TARGET_END_DATE",
        "TARGET_AVAILABLE",
        "FEATURE_TIMING_VALID_13"
    ],
    "df_13_ml_panel"
)

require_columns_14(
    source_market_14,
    [
        "DATE",
        "TICKER",
        "ADJ_CLOSE",
        "DAILY_RETURN",
        "BENCHMARK_RETURN"
    ],
    "df_13_market"
)

require_columns_14(
    source_split_14,
    [
        "HORIZON",
        "TEST_START"
    ],
    "df_13_split_design"
)

FEATURE_COLUMNS_14 = [

    col for col in source_features_14

    if col in source_ml_14.columns

    and not any(

        forbidden in col.upper()

        for forbidden in [
            "TARGET",
            "FUTURE",
            "FORWARD",
            "LABEL",
            "PREDICTED"
        ]
    )
]

panel_columns_14 = list(dict.fromkeys(

    [
        "DATE",
        "TICKER",
        "COMPANY",
        "SECTOR",
        "HORIZON",
        "TARGET_RETURN",
        "TARGET_CLASS",
        "TARGET_END_DATE",
        "TARGET_AVAILABLE",
        "FEATURE_TIMING_VALID_13"
    ]

    + FEATURE_COLUMNS_14
))

df_14_panel = source_ml_14[
    panel_columns_14
].copy()

df_14_panel["DATE"] = normalize_date_14(
    df_14_panel["DATE"]
)

df_14_panel["TARGET_END_DATE"] = normalize_date_14(
    df_14_panel["TARGET_END_DATE"]
)

df_14_panel = df_14_panel.loc[

    df_14_panel["TARGET_AVAILABLE"].eq(True)

    & df_14_panel["FEATURE_TIMING_VALID_13"].eq(True)

    & df_14_panel["TARGET_END_DATE"].gt(
        df_14_panel["DATE"]
    )

    & df_14_panel["TARGET_RETURN"].gt(-1)

].copy()

df_14_panel[FEATURE_COLUMNS_14] = (

    df_14_panel[FEATURE_COLUMNS_14]

    .replace([np.inf, -np.inf], np.nan)
)

df_14_panel = df_14_panel.sort_values(
    ["DATE", "TICKER", "HORIZON"]
)

if df_14_panel.duplicated(
    ["DATE", "TICKER", "HORIZON"]
).any():

    raise ValueError(
        "Duplicated modeling observations"
    )

df_14_market = source_market_14[
    [
        "DATE",
        "TICKER",
        "ADJ_CLOSE",
        "DAILY_RETURN",
        "BENCHMARK_RETURN"
    ]
].copy()

df_14_market["DATE"] = normalize_date_14(
    df_14_market["DATE"]
)

df_14_asset_master = source_assets_14[
    ["TICKER", "COMPANY", "SECTOR"]
].drop_duplicates().copy()

calendar_14 = pd.DatetimeIndex(
    sorted(df_14_market["DATE"].dropna().unique())
)

calendar_positions_14 = {

    date: position

    for position, date in enumerate(calendar_14)
}

original_test_start_14 = {

    row["HORIZON"]: pd.Timestamp(row["TEST_START"])

    for _, row in source_split_14.iterrows()
}

print("Modeling panel:", df_14_panel.shape)
print("Candidate features:", len(FEATURE_COLUMNS_14))
print("Assets:", len(df_14_asset_master))
print("Market sessions:", len(calendar_14))


# =====================================================================
# 05. MODELING GROUPS
# =====================================================================

section_14(
    "MODEL VALIDATION UNIVERSE"
)

groups_14 = [{

    "GROUP_ID": "GLOBAL",
    "GROUP_TYPE": "GLOBAL",
    "SECTOR": "ALL_SECTORS",
    "TICKERS": df_14_asset_master["TICKER"].tolist()
}]

for sector, group in df_14_asset_master.groupby("SECTOR"):

    tickers = group["TICKER"].tolist()

    if len(tickers) >= 2:

        groups_14.append({

            "GROUP_ID": f"SECTOR::{sector}",
            "GROUP_TYPE": "SECTOR",
            "SECTOR": sector,
            "TICKERS": tickers
        })

    else:

        groups_14.append({

            "GROUP_ID": f"ASSET::{tickers[0]}",
            "GROUP_TYPE": "ASSET_SPECIFIC",
            "SECTOR": sector,
            "TICKERS": tickers
        })

df_14_model_groups = pd.DataFrame([{

    "GROUP_ID": group["GROUP_ID"],
    "GROUP_TYPE": group["GROUP_TYPE"],
    "SECTOR": group["SECTOR"],
    "ASSETS": len(group["TICKERS"]),
    "TICKERS": ", ".join(group["TICKERS"])

} for group in groups_14])

print(df_14_model_groups.to_string(index=False))


# =====================================================================
# 06. MODEL FACTORIES
# =====================================================================

def candidate_models_14(problem):

    if problem == "REGRESSION":

        return {

            "BASELINE": DummyRegressor(
                strategy="median"
            ),

            "RIDGE_ALPHA_10": Ridge(
                alpha=10.0
            ),

            "RIDGE_ALPHA_100": Ridge(
                alpha=100.0
            ),

            "DECISION_TREE": DecisionTreeRegressor(
                max_depth=3,
                min_samples_leaf=40,
                random_state=RANDOM_STATE_14
            ),

            "RANDOM_FOREST": RandomForestRegressor(
                n_estimators=N_ESTIMATORS_14,
                max_depth=4,
                min_samples_leaf=30,
                max_features=0.70,
                n_jobs=N_JOBS_14,
                random_state=RANDOM_STATE_14
            ),

            "GRADIENT_BOOSTING": GradientBoostingRegressor(
                n_estimators=N_ESTIMATORS_14,
                max_depth=2,
                learning_rate=0.03,
                min_samples_leaf=30,
                random_state=RANDOM_STATE_14
            ),

            "XGBOOST": XGBRegressor(
                objective="reg:squarederror",
                n_estimators=N_ESTIMATORS_14,
                max_depth=2,
                learning_rate=0.03,
                reg_lambda=10,
                subsample=0.80,
                colsample_bytree=0.80,
                tree_method="hist",
                n_jobs=N_JOBS_14,
                random_state=RANDOM_STATE_14,
                verbosity=0
            )
        }

    return {

        "BASELINE": DummyClassifier(
            strategy="prior"
        ),

        "LOGISTIC_C_001": LogisticRegression(
            C=0.01,
            max_iter=1000,
            random_state=RANDOM_STATE_14
        ),

        "LOGISTIC_C_010": LogisticRegression(
            C=0.10,
            max_iter=1000,
            random_state=RANDOM_STATE_14
        ),

        "DECISION_TREE": DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=40,
            random_state=RANDOM_STATE_14
        ),

        "RANDOM_FOREST": RandomForestClassifier(
            n_estimators=N_ESTIMATORS_14,
            max_depth=4,
            min_samples_leaf=30,
            max_features=0.70,
            n_jobs=N_JOBS_14,
            random_state=RANDOM_STATE_14
        ),

        "GRADIENT_BOOSTING": GradientBoostingClassifier(
            n_estimators=N_ESTIMATORS_14,
            max_depth=2,
            learning_rate=0.03,
            min_samples_leaf=30,
            random_state=RANDOM_STATE_14
        ),

        "XGBOOST": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=N_ESTIMATORS_14,
            max_depth=2,
            learning_rate=0.03,
            reg_lambda=10,
            subsample=0.80,
            colsample_bytree=0.80,
            tree_method="hist",
            n_jobs=N_JOBS_14,
            random_state=RANDOM_STATE_14,
            verbosity=0
        )
    }


def pipeline_14(estimator):

    return Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            estimator
        )
    ])


# =====================================================================
# 07. TRAINING-ONLY FEATURE SELECTION
# =====================================================================

def select_features_14(train, problem):

    target_col = (

        "TARGET_RETURN"

        if problem == "REGRESSION"

        else "TARGET_CLASS"
    )

    candidates = [

        col for col in FEATURE_COLUMNS_14

        if train[col].notna().mean()
        >= MIN_FEATURE_COVERAGE_14

        and train[col].nunique(dropna=True) > 1
    ]

    scores = []

    for col in candidates:

        subset = train[
            [col, target_col]
        ].dropna()

        if len(subset) < 60:

            continue

        if subset[target_col].nunique() < 2:

            continue

        correlation = spearmanr(
            subset[col],
            subset[target_col]
        ).statistic

        if np.isfinite(correlation):

            scores.append(
                (col, abs(correlation))
            )

    scores.sort(
        key=lambda item: item[1],
        reverse=True
    )

    selected = []

    # Remove highly redundant features using training data only.

    for col, score in scores:

        redundant = False

        for previous in selected:

            correlation = train[
                [col, previous]
            ].corr(method="spearman").iloc[0, 1]

            if (
                np.isfinite(correlation)
                and abs(correlation) > 0.95
            ):

                redundant = True
                break

        if not redundant:

            selected.append(col)

        if len(selected) >= MAX_FEATURES_14:

            break

    return selected


def filter_rows_14(data, features):

    if not features:

        return data.iloc[0:0].copy()

    return data.loc[

        data[features].notna()

        .mean(axis=1)

        .ge(MIN_ROW_COVERAGE_14)

    ].copy()


# =====================================================================
# 08. EVALUATION FUNCTIONS
# =====================================================================

def regression_metrics_14(y, prediction):

    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    correlation = np.nan

    if (
        np.std(y) > 1e-12
        and np.std(prediction) > 1e-12
    ):

        correlation = spearmanr(
            y,
            prediction
        ).statistic

    return {

        "MAE": mean_absolute_error(y, prediction),

        "RMSE": np.sqrt(
            mean_squared_error(y, prediction)
        ),

        "R2": r2_score(y, prediction),

        "DIRECTIONAL_ACCURACY": np.mean(
            (y > 0) == (prediction > 0)
        ),

        "SPEARMAN_CORRELATION": correlation
    }


def classification_metrics_14(
    y,
    probability,
    threshold=0.50
):

    y = np.asarray(y, dtype=int)

    probability = np.clip(
        np.asarray(probability, dtype=float),
        0,
        1
    )

    predicted = (
        probability >= threshold
    ).astype(int)

    both_classes = len(np.unique(y)) == 2

    tn, fp, fn, tp = confusion_matrix(
        y,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {

        "BRIER_SCORE": brier_score_loss(
            y,
            probability
        ),

        "ACCURACY": accuracy_score(
            y,
            predicted
        ),

        "BALANCED_ACCURACY": (

            balanced_accuracy_score(
                y,
                predicted
            )

            if both_classes else np.nan
        ),

        "PRECISION": precision_score(
            y,
            predicted,
            zero_division=0
        ),

        "RECALL": recall_score(
            y,
            predicted,
            zero_division=0
        ),

        "F1_SCORE": f1_score(
            y,
            predicted,
            zero_division=0
        ),

        "ROC_AUC": (

            roc_auc_score(y, probability)

            if both_classes else np.nan
        ),

        "PR_AUC": (

            average_precision_score(y, probability)

            if both_classes else np.nan
        ),

        "TRUE_NEGATIVES": tn,
        "FALSE_POSITIVES": fp,
        "FALSE_NEGATIVES": fn,
        "TRUE_POSITIVES": tp,

        "SPECIFICITY": (

            tn / (tn + fp)

            if tn + fp > 0 else np.nan
        ),

        "THRESHOLD": threshold
    }


# =====================================================================
# 09. PROBABILITY CALIBRATION
# =====================================================================

def logit_14(probability):

    p = np.clip(
        np.asarray(probability, dtype=float),
        1e-6,
        1 - 1e-6
    )

    return np.log(
        p / (1 - p)
    ).reshape(-1, 1)


def fit_calibrator_14(probability, y):

    if not class_available_14(y):

        return None

    if np.std(probability) < 1e-10:

        return None

    calibrator = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=RANDOM_STATE_14
    )

    calibrator.fit(
        logit_14(probability),
        y
    )

    return calibrator


def apply_calibrator_14(calibrator, probability):

    if calibrator is None:

        return probability

    return calibrator.predict_proba(
        logit_14(probability)
    )[:, 1]


def optimize_threshold_14(y, probability):

    records = []

    if len(np.unique(y)) < 2:

        return 0.50, records

    for threshold in THRESHOLDS_14:

        predicted = (
            probability >= threshold
        ).astype(int)

        score = balanced_accuracy_score(
            y,
            predicted
        )

        records.append({

            "THRESHOLD": float(threshold),
            "BALANCED_ACCURACY": score
        })

    best = max(

        records,

        key=lambda item: (

            item["BALANCED_ACCURACY"],

            -abs(item["THRESHOLD"] - 0.50)
        )
    )

    return best["THRESHOLD"], records


# =====================================================================
# 10. WALK-FORWARD DESIGN
# =====================================================================

section_14(
    "PURGED WALK-FORWARD SAMPLE DESIGN"
)

fold_definitions_14 = []

for horizon_name, horizon in HORIZONS_14.items():

    labeled_dates = pd.DatetimeIndex(

        sorted(

            df_14_panel.loc[

                df_14_panel["HORIZON"].eq(
                    horizon_name
                ),

                "DATE"

            ].unique()
        )
    )

    fold_number = 0

    first_test_position = (

        INITIAL_TRAIN_SESSIONS_14

        + INNER_VALIDATION_SESSIONS_14

        + 2 * horizon
    )

    for position in range(

        first_test_position,

        len(labeled_dates),

        OUTER_TEST_SESSIONS_14
    ):

        test_dates = labeled_dates[

            position:

            position + OUTER_TEST_SESSIONS_14
        ]

        if len(test_dates) < MIN_TEST_DATES_14:

            continue

        test_start = test_dates[0]
        test_end = test_dates[-1]

        validation_end_position = position - horizon

        validation_start_position = (

            validation_end_position

            - INNER_VALIDATION_SESSIONS_14
        )

        if validation_start_position < 1:

            continue

        validation_start = labeled_dates[
            validation_start_position
        ]

        validation_end = labeled_dates[
            validation_end_position - 1
        ]

        fold_number += 1

        original_start = original_test_start_14.get(
            horizon_name,
            pd.NaT
        )

        previously_seen = (

            pd.notna(original_start)

            and test_end >= original_start
        )

        fold_definitions_14.append({

            "HORIZON": horizon_name,

            "HORIZON_SESSIONS": horizon,

            "FOLD": fold_number,

            "VALIDATION_START": validation_start,

            "VALIDATION_END": validation_end,

            "TEST_START": test_start,

            "TEST_END": test_end,

            "TEST_DATES": len(test_dates),

            "OVERLAPS_SCRIPT_13_HOLDOUT": previously_seen,

            "INDEPENDENT_PROSPECTIVE_TEST": False
        })

df_14_fold_design = pd.DataFrame(
    fold_definitions_14
)

if df_14_fold_design.empty:

    raise RuntimeError(
        "No feasible walk-forward folds"
    )

print(
    df_14_fold_design.to_string(index=False)
)


# =====================================================================
# 11. WALK-FORWARD MODEL ENGINE
# =====================================================================

section_14(
    "WALK-FORWARD CHALLENGER ENGINE"
)

metric_records_14 = []
candidate_records_14 = []
prediction_records_14 = []
sample_records_14 = []
feature_records_14 = []
threshold_records_14 = []
importance_records_14 = []
eligibility_records_14 = []

total_experiments_14 = (

    len(groups_14)

    * len(fold_definitions_14)

    * len(TRAINING_WINDOWS_14)
)

experiment_counter_14 = 0

for group in groups_14:

    group_id = group["GROUP_ID"]

    group_data = df_14_panel.loc[

        df_14_panel["TICKER"].isin(
            group["TICKERS"]
        )
    ]

    for fold in fold_definitions_14:

        horizon_name = fold["HORIZON"]

        horizon = fold["HORIZON_SESSIONS"]

        fold_number = fold["FOLD"]

        data = group_data.loc[

            group_data["HORIZON"].eq(
                horizon_name
            )
        ]

        validation_start = fold["VALIDATION_START"]
        validation_end = fold["VALIDATION_END"]

        test_start = fold["TEST_START"]
        test_end = fold["TEST_END"]

        for window_type in TRAINING_WINDOWS_14:

            experiment_counter_14 += 1

            experiment_id = (

                f"{group_id}::{horizon_name}"

                f"::{window_type}::FOLD_{fold_number}"
            )

            print(

                f"\n[{experiment_counter_14}/"

                f"{total_experiments_14}]",

                experiment_id
            )

            train = data.loc[

                data["DATE"].lt(validation_start)

                & data["TARGET_END_DATE"].lt(
                    validation_start
                )

            ].copy()

            if window_type == "ROLLING":

                available_dates = sorted(
                    train["DATE"].unique()
                )

                selected_dates = available_dates[
                    -ROLLING_TRAIN_SESSIONS_14:
                ]

                train = train.loc[
                    train["DATE"].isin(selected_dates)
                ].copy()

            validation = data.loc[

                data["DATE"].between(
                    validation_start,
                    validation_end
                )

                & data["TARGET_END_DATE"].lt(
                    test_start
                )

            ].copy()

            test = data.loc[

                data["DATE"].between(
                    test_start,
                    test_end
                )

            ].copy()

            # Separate model selection from calibration
            # and threshold tuning inside validation.

            validation_dates = pd.DatetimeIndex(
                sorted(validation["DATE"].unique())
            )

            if len(validation_dates) < MIN_VALIDATION_DATES_14:

                eligibility_records_14.append({

                    "EXPERIMENT_ID": experiment_id,
                    "STATUS": "SKIPPED",
                    "REASON": "Insufficient validation dates"
                })

                continue

            calibration_start = validation_dates[
                len(validation_dates) // 2
            ]

            selection = validation.loc[

                validation["DATE"].lt(calibration_start)

                & validation["TARGET_END_DATE"].lt(
                    calibration_start
                )

            ].copy()

            calibration = validation.loc[

                validation["DATE"].ge(
                    calibration_start
                )

            ].copy()

            # If a second purged validation partition
            # is unavailable, retain model selection
            # but disable calibration and threshold tuning.

            calibration_available = (

                selection["DATE"].nunique() >= 30

                and calibration["DATE"].nunique() >= 30
            )

            if not calibration_available:

                selection = validation.copy()

                calibration = validation.iloc[0:0].copy()

            for problem in [
                "REGRESSION",
                "CLASSIFICATION"
            ]:

                features = select_features_14(
                    train,
                    problem
                )

                train_model = filter_rows_14(
                    train,
                    features
                )

                selection_model = filter_rows_14(
                    selection,
                    features
                )

                calibration_model = filter_rows_14(
                    calibration,
                    features
                )

                test_model = filter_rows_14(
                    test,
                    features
                )

                eligible = (

                    len(features) >= MIN_FEATURES_14

                    and train_model["DATE"].nunique()
                    >= MIN_TRAIN_DATES_14

                    and selection_model["DATE"].nunique()
                    >= 30

                    and test_model["DATE"].nunique()
                    >= MIN_TEST_DATES_14
                )

                target_col = (

                    "TARGET_RETURN"

                    if problem == "REGRESSION"

                    else "TARGET_CLASS"
                )

                if problem == "CLASSIFICATION":

                    eligible = (

                        eligible

                        and class_available_14(
                            train_model[target_col]
                        )

                        and class_available_14(
                            selection_model[target_col]
                        )
                    )

                eligibility_records_14.append({

                    "EXPERIMENT_ID": experiment_id,

                    "PROBLEM": problem,

                    "HORIZON": horizon_name,

                    "WINDOW_TYPE": window_type,

                    "FOLD": fold_number,

                    "TRAIN_DATES":
                        train_model["DATE"].nunique(),

                    "SELECTION_DATES":
                        selection_model["DATE"].nunique(),

                    "CALIBRATION_DATES":
                        calibration_model["DATE"].nunique(),

                    "TEST_DATES":
                        test_model["DATE"].nunique(),

                    "FEATURES": len(features),

                    "STATUS":
                        "ELIGIBLE" if eligible else "SKIPPED",

                    "REASON": (

                        "Requirements satisfied"

                        if eligible

                        else "Insufficient sample or features"
                    )
                })

                if not eligible:

                    continue

                X_train = train_model[features]

                y_train = train_model[target_col]

                X_selection = selection_model[features]

                y_selection = selection_model[target_col]

                X_test = test_model[features]

                y_test = test_model[target_col]

                if problem == "CLASSIFICATION":

                    y_train = y_train.astype(int)
                    y_selection = y_selection.astype(int)
                    y_test = y_test.astype(int)

                candidates = candidate_models_14(
                    problem
                )

                fitted_candidates = {}

                for model_name, estimator in candidates.items():

                    try:

                        model = pipeline_14(
                            estimator
                        )

                        model.fit(
                            X_train,
                            y_train
                        )

                        if problem == "REGRESSION":

                            prediction = model.predict(
                                X_selection
                            )

                            loss = mean_absolute_error(
                                y_selection,
                                prediction
                            )

                        else:

                            prediction = probability_14(
                                model,
                                X_selection
                            )

                            loss = brier_score_loss(
                                y_selection,
                                prediction
                            )

                        fitted_candidates[model_name] = {

                            "MODEL": model,

                            "SELECTION_LOSS": loss
                        }

                        candidate_records_14.append({

                            "EXPERIMENT_ID": experiment_id,

                            "GROUP_ID": group_id,

                            "GROUP_TYPE": group["GROUP_TYPE"],

                            "SECTOR": group["SECTOR"],

                            "HORIZON": horizon_name,

                            "WINDOW_TYPE": window_type,

                            "FOLD": fold_number,

                            "PROBLEM": problem,

                            "MODEL": model_name,

                            "SELECTION_LOSS": loss,

                            "SELECTION_METRIC": (

                                "MAE"

                                if problem == "REGRESSION"

                                else "BRIER_SCORE"
                            )
                        })

                    except Exception as exc:

                        ERRORS_14.append({

                            "EXPERIMENT_ID": experiment_id,

                            "PROBLEM": problem,

                            "MODEL": model_name,

                            "STAGE": "MODEL_SELECTION",

                            "ERROR": str(exc)
                        })

                if "BASELINE" not in fitted_candidates:

                    continue

                winner_name = min(

                    fitted_candidates,

                    key=lambda name:

                        fitted_candidates[name][
                            "SELECTION_LOSS"
                        ]
                )

                winner = fitted_candidates[
                    winner_name
                ]["MODEL"]

                baseline = fitted_candidates[
                    "BASELINE"
                ]["MODEL"]

                calibrator = None
                threshold = 0.50

                if problem == "REGRESSION":

                    model_prediction = winner.predict(
                        X_test
                    )

                    baseline_prediction = baseline.predict(
                        X_test
                    )

                    raw_prediction = model_prediction.copy()

                    model_metrics = regression_metrics_14(
                        y_test,
                        model_prediction
                    )

                    baseline_metrics = regression_metrics_14(
                        y_test,
                        baseline_prediction
                    )

                    loss_metric = "MAE"

                else:

                    raw_prediction = probability_14(
                        winner,
                        X_test
                    )

                    baseline_prediction = probability_14(
                        baseline,
                        X_test
                    )

                    if (

                        winner_name != "BASELINE"

                        and calibration_available

                        and not calibration_model.empty

                        and class_available_14(
                            calibration_model[target_col]
                        )
                    ):

                        X_cal = calibration_model[
                            features
                        ]

                        y_cal = calibration_model[
                            target_col
                        ].astype(int)

                        raw_cal = probability_14(
                            winner,
                            X_cal
                        )

                        # Further chronological split:
                        # calibration fitting and threshold selection.

                        cal_dates = pd.DatetimeIndex(

                            sorted(
                                calibration_model["DATE"].unique()
                            )
                        )

                        if len(cal_dates) >= 40:

                            threshold_start = cal_dates[
                                len(cal_dates) // 2
                            ]

                            calibration_fit_mask = (

                                calibration_model["DATE"]
                                .lt(threshold_start)

                                & calibration_model["TARGET_END_DATE"]
                                .lt(threshold_start)
                            )

                            threshold_mask = (

                                calibration_model["DATE"]
                                .ge(threshold_start)
                            )

                            if (

                                calibration_fit_mask.sum() >= 30

                                and threshold_mask.sum() >= 30

                                and class_available_14(
                                    y_cal.loc[calibration_fit_mask]
                                )
                            ):

                                calibrator = fit_calibrator_14(

                                    raw_cal[
                                        calibration_fit_mask.to_numpy()
                                    ],

                                    y_cal.loc[
                                        calibration_fit_mask
                                    ]
                                )

                                threshold_probability = (

                                    apply_calibrator_14(

                                        calibrator,

                                        raw_cal[
                                            threshold_mask.to_numpy()
                                        ]
                                    )
                                )

                                threshold, records = (

                                    optimize_threshold_14(

                                        y_cal.loc[threshold_mask],

                                        threshold_probability
                                    )
                                )

                                for record in records:

                                    threshold_records_14.append({

                                        "EXPERIMENT_ID": experiment_id,

                                        "MODEL": winner_name,

                                        **record
                                    })

                    model_prediction = apply_calibrator_14(
                        calibrator,
                        raw_prediction
                    )

                    model_metrics = classification_metrics_14(

                        y_test,

                        model_prediction,

                        threshold
                    )

                    baseline_metrics = classification_metrics_14(

                        y_test,

                        baseline_prediction,

                        0.50
                    )

                    loss_metric = "BRIER_SCORE"

                model_loss = model_metrics[loss_metric]

                baseline_loss = baseline_metrics[loss_metric]

                skill = skill_score_14(
                    model_loss,
                    baseline_loss
                )

                metric_records_14.append({

                    "EXPERIMENT_ID": experiment_id,

                    "GROUP_ID": group_id,

                    "GROUP_TYPE": group["GROUP_TYPE"],

                    "SECTOR": group["SECTOR"],

                    "HORIZON": horizon_name,

                    "HORIZON_SESSIONS": horizon,

                    "WINDOW_TYPE": window_type,

                    "FOLD": fold_number,

                    "PROBLEM": problem,

                    "SELECTED_MODEL": winner_name,

                    "OBSERVATIONS": len(test_model),

                    "UNIQUE_DATES":
                        test_model["DATE"].nunique(),

                    "TEST_START":
                        test_model["DATE"].min(),

                    "TEST_END":
                        test_model["DATE"].max(),

                    "MODEL_LOSS": model_loss,

                    "BASELINE_LOSS": baseline_loss,

                    "SKILL_SCORE": skill,

                    "SKILL_SCORE_PCT": skill * 100,

                    "BEATS_BASELINE": skill > 0,

                    "CALIBRATION_APPLIED":
                        calibrator is not None,

                    "THRESHOLD": threshold,

                    "INDEPENDENT_PROSPECTIVE_TEST": False,

                    **model_metrics
                })

                frame = test_model[

                    [
                        "DATE",
                        "TICKER",
                        "COMPANY",
                        "SECTOR",
                        "TARGET_END_DATE",
                        "TARGET_RETURN",
                        "TARGET_CLASS"
                    ]

                ].copy()

                frame["EXPERIMENT_ID"] = experiment_id

                frame["GROUP_ID"] = group_id

                frame["GROUP_TYPE"] = group["GROUP_TYPE"]

                frame["HORIZON"] = horizon_name

                frame["HORIZON_SESSIONS"] = horizon

                frame["WINDOW_TYPE"] = window_type

                frame["FOLD"] = fold_number

                frame["PROBLEM"] = problem

                frame["MODEL"] = winner_name

                frame["PREDICTION"] = model_prediction

                frame["RAW_PREDICTION"] = raw_prediction

                frame["BASELINE_PREDICTION"] = baseline_prediction

                frame["THRESHOLD"] = threshold

                frame["TRAIN_MAX_TARGET_DATE"] = (

                    train_model["TARGET_END_DATE"].max()
                )

                frame["SELECTION_MAX_TARGET_DATE"] = (

                    selection_model["TARGET_END_DATE"].max()
                )

                frame["CALIBRATION_MAX_TARGET_DATE"] = (

                    calibration_model["TARGET_END_DATE"].max()
                )

                frame["PRODUCTION_READY"] = False

                prediction_records_14.append(frame)

                sample_records_14.append({

                    "EXPERIMENT_ID": experiment_id,

                    "PROBLEM": problem,

                    "TRAIN_MAX_TARGET_DATE":

                        train_model["TARGET_END_DATE"].max(),

                    "SELECTION_START":

                        selection_model["DATE"].min(),

                    "SELECTION_MAX_TARGET_DATE":

                        selection_model["TARGET_END_DATE"].max(),

                    "CALIBRATION_START":

                        calibration_model["DATE"].min(),

                    "CALIBRATION_MAX_TARGET_DATE":

                        calibration_model["TARGET_END_DATE"].max(),

                    "TEST_START":

                        test_model["DATE"].min()
                })

                for feature in features:

                    feature_records_14.append({

                        "EXPERIMENT_ID": experiment_id,

                        "GROUP_ID": group_id,

                        "HORIZON": horizon_name,

                        "PROBLEM": problem,

                        "FEATURE": feature,

                        "SELECTION_SAMPLE": "TRAIN_ONLY"
                    })

                estimator = winner.named_steps[
                    "model"
                ]

                if hasattr(
                    estimator,
                    "feature_importances_"
                ):

                    importance = np.asarray(
                        estimator.feature_importances_
                    ).ravel()

                    importance_method = "NATIVE_TREE"

                elif hasattr(estimator, "coef_"):

                    importance = np.abs(
                        np.asarray(estimator.coef_)
                    ).ravel()

                    importance_method = "STANDARDIZED_COEFFICIENT"

                else:

                    importance = np.array([])

                    importance_method = "UNAVAILABLE"

                if (

                    len(importance) == len(features)

                    and importance.sum() > 0
                ):

                    importance = importance / importance.sum()

                    for feature, value in zip(
                        features,
                        importance
                    ):

                        importance_records_14.append({

                            "EXPERIMENT_ID": experiment_id,

                            "GROUP_ID": group_id,

                            "HORIZON": horizon_name,

                            "PROBLEM": problem,

                            "MODEL": winner_name,

                            "FEATURE": feature,

                            "IMPORTANCE": value,

                            "METHOD": importance_method
                        })

                print(

                    f"  {problem:<15}",

                    f"{winner_name:<22}",

                    f"Skill={skill * 100:8.2f}%"
                )


# =====================================================================
# 12. RESULT CONSOLIDATION
# =====================================================================

section_14(
    "WALK-FORWARD RESULT CONSOLIDATION"
)

df_14_fold_metrics = pd.DataFrame(
    metric_records_14
)

df_14_candidate_metrics = pd.DataFrame(
    candidate_records_14
)

df_14_sample_audit = pd.DataFrame(
    sample_records_14
)

df_14_selected_features = pd.DataFrame(
    feature_records_14
)

df_14_threshold_audit = pd.DataFrame(
    threshold_records_14
)

df_14_feature_importance = pd.DataFrame(
    importance_records_14
)

df_14_eligibility = pd.DataFrame(
    eligibility_records_14
)

if not prediction_records_14:

    raise RuntimeError(
        "No eligible walk-forward predictions"
    )

df_14_predictions = pd.concat(
    prediction_records_14,
    ignore_index=True
)

summary_keys_14 = [

    "GROUP_ID",

    "GROUP_TYPE",

    "SECTOR",

    "HORIZON",

    "HORIZON_SESSIONS",

    "WINDOW_TYPE",

    "PROBLEM"
]

df_14_stability = (

    df_14_fold_metrics.groupby(

        summary_keys_14,

        as_index=False

    ).agg(

        FOLDS=("FOLD", "nunique"),

        OBSERVATIONS=("OBSERVATIONS", "sum"),

        MEAN_SKILL_SCORE=("SKILL_SCORE", "mean"),

        MEDIAN_SKILL_SCORE=("SKILL_SCORE", "median"),

        MIN_SKILL_SCORE=("SKILL_SCORE", "min"),

        MAX_SKILL_SCORE=("SKILL_SCORE", "max"),

        STD_SKILL_SCORE=("SKILL_SCORE", "std"),

        POSITIVE_FOLD_RATIO=("BEATS_BASELINE", "mean"),

        MEAN_MODEL_LOSS=("MODEL_LOSS", "mean"),

        MEAN_BASELINE_LOSS=("BASELINE_LOSS", "mean")
    )
)

df_14_stability["MEAN_SKILL_SCORE_PCT"] = (

    df_14_stability["MEAN_SKILL_SCORE"] * 100
)

df_14_stability["POSITIVE_FOLD_PCT"] = (

    df_14_stability["POSITIVE_FOLD_RATIO"] * 100
)

print(

    df_14_stability.sort_values(

        "MEAN_SKILL_SCORE",

        ascending=False

    ).head(20).round(4).to_string(index=False)
)


# =====================================================================
# 13. BLOCK BOOTSTRAP
# =====================================================================

section_14(
    "DEPENDENCE-AWARE BLOCK BOOTSTRAP"
)

def block_bootstrap_14(
    values,
    block_length,
    iterations
):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n < block_length * 4:

        return {

            "MEAN_LOSS_ADVANTAGE": np.nan,

            "CI_LOWER": np.nan,

            "CI_UPPER": np.nan,

            "BOOTSTRAP_PVALUE": np.nan,

            "BOOTSTRAP_STATUS":
                "INSUFFICIENT_EFFECTIVE_SAMPLE"
        }

    means = np.empty(iterations)

    blocks_required = int(
        np.ceil(n / block_length)
    )

    for iteration in range(iterations):

        starts = rng_14.integers(

            0,

            n - block_length + 1,

            size=blocks_required
        )

        indices = np.concatenate([

            np.arange(
                start,
                start + block_length
            )

            for start in starts

        ])[:n]

        means[iteration] = values[indices].mean()

    observed_mean = values.mean()

    centered_means = means - observed_mean

    pvalue = (

        1 + np.sum(
            centered_means >= observed_mean
        )

    ) / (iterations + 1)

    return {

        "MEAN_LOSS_ADVANTAGE": observed_mean,

        "CI_LOWER": np.quantile(means, 0.025),

        "CI_UPPER": np.quantile(means, 0.975),

        "BOOTSTRAP_PVALUE": pvalue,

        "BOOTSTRAP_STATUS": "EXPLORATORY"
    }


bootstrap_records_14 = []

for keys, group in df_14_predictions.groupby(

    [
        "GROUP_ID",
        "HORIZON",
        "HORIZON_SESSIONS",
        "WINDOW_TYPE",
        "PROBLEM"
    ]
):

    group_id, horizon_name, horizon, window_type, problem = keys

    group = group.copy()

    if problem == "REGRESSION":

        group["MODEL_LOSS"] = np.abs(

            group["TARGET_RETURN"]

            - group["PREDICTION"]
        )

        group["BASELINE_LOSS"] = np.abs(

            group["TARGET_RETURN"]

            - group["BASELINE_PREDICTION"]
        )

    else:

        group["MODEL_LOSS"] = (

            group["TARGET_CLASS"]

            - group["PREDICTION"]

        ) ** 2

        group["BASELINE_LOSS"] = (

            group["TARGET_CLASS"]

            - group["BASELINE_PREDICTION"]

        ) ** 2

    group["LOSS_ADVANTAGE"] = (

        group["BASELINE_LOSS"]

        - group["MODEL_LOSS"]
    )

    # Aggregate across assets by date before resampling.
    # This preserves contemporaneous cross-asset dependence.

    daily_advantage = (

        group.groupby("DATE")["LOSS_ADVANTAGE"]

        .mean()

        .sort_index()
    )

    # Do not silently compress missing market sessions.

    positions = [

        calendar_positions_14.get(date, -1)

        for date in daily_advantage.index
    ]

    contiguous = (

        len(positions) > 1

        and min(positions) >= 0

        and np.all(
            np.diff(positions) == 1
        )
    )

    if contiguous:

        result = block_bootstrap_14(

            daily_advantage.to_numpy(),

            max(21, int(horizon)),

            BOOTSTRAP_ITERATIONS_14
        )

    else:

        result = {

            "MEAN_LOSS_ADVANTAGE": np.nan,

            "CI_LOWER": np.nan,

            "CI_UPPER": np.nan,

            "BOOTSTRAP_PVALUE": np.nan,

            "BOOTSTRAP_STATUS":
                "NONCONTIGUOUS_EVALUATION_DATES"
        }

    bootstrap_records_14.append({

        "GROUP_ID": group_id,

        "HORIZON": horizon_name,

        "HORIZON_SESSIONS": horizon,

        "WINDOW_TYPE": window_type,

        "PROBLEM": problem,

        "UNIQUE_DATES": len(daily_advantage),

        "BLOCK_LENGTH": max(21, int(horizon)),

        **result
    })

df_14_bootstrap = pd.DataFrame(
    bootstrap_records_14
)

df_14_bootstrap["FDR_ADJUSTED_PVALUE"] = (

    bh_adjustment_14(

        df_14_bootstrap["BOOTSTRAP_PVALUE"]
    )
)

print(

    df_14_bootstrap.sort_values(

        "FDR_ADJUSTED_PVALUE"

    ).head(15).round(5).to_string(index=False)
)


# =====================================================================
# 14. CALIBRATION ANALYTICS
# =====================================================================

section_14(
    "PROBABILITY CALIBRATION ANALYTICS"
)

calibration_records_14 = []

classification_14 = df_14_predictions.loc[

    df_14_predictions["PROBLEM"].eq(
        "CLASSIFICATION"
    )
]

for keys, group in classification_14.groupby(

    [
        "GROUP_ID",
        "HORIZON",
        "WINDOW_TYPE"
    ]
):

    group_id, horizon_name, window_type = keys

    actual = group["TARGET_CLASS"].astype(int)

    raw = group["RAW_PREDICTION"]

    calibrated = group["PREDICTION"]

    baseline = group["BASELINE_PREDICTION"]

    calibration_records_14.append({

        "GROUP_ID": group_id,

        "HORIZON": horizon_name,

        "WINDOW_TYPE": window_type,

        "OBSERVATIONS": len(group),

        "RAW_BRIER_SCORE": brier_score_loss(
            actual,
            raw
        ),

        "CALIBRATED_BRIER_SCORE": brier_score_loss(
            actual,
            calibrated
        ),

        "BASELINE_BRIER_SCORE": brier_score_loss(
            actual,
            baseline
        ),

        "CALIBRATION_IMPROVEMENT": (

            brier_score_loss(actual, raw)

            - brier_score_loss(actual, calibrated)
        )
    })

df_14_calibration = pd.DataFrame(
    calibration_records_14
)


# =====================================================================
# 15. ECONOMIC BACKTESTING
# =====================================================================

section_14(
    "NON-OVERLAPPING ECONOMIC STRATEGY BACKTEST"
)

# Strategies are evaluated at non-overlapping forecast origins.
#
# A classification signal invests in the asset when its
# probability exceeds the threshold selected before testing.
#
# A regression signal invests when predicted return is positive.
#
# Otherwise, the allocation remains in zero-return cash.
#
# This deliberately excludes Selic remuneration, taxes,
# slippage, liquidity constraints and market impact.
#
# Adjusted-close returns approximate total returns.

price_panel_14 = df_14_market.pivot(

    index="DATE",

    columns="TICKER",

    values="ADJ_CLOSE"
).sort_index()

benchmark_conflicts_14 = (

    df_14_market.groupby("DATE")["BENCHMARK_RETURN"]

    .nunique(dropna=True)

    .gt(1)
)

if benchmark_conflicts_14.any():

    raise ValueError(
        "Conflicting benchmark returns"
    )

benchmark_returns_14 = (

    df_14_market.groupby("DATE")["BENCHMARK_RETURN"]

    .first()

    .reindex(calendar_14)
)

economic_records_14 = []

for keys, group in df_14_predictions.groupby(

    [
        "GROUP_ID",
        "GROUP_TYPE",
        "HORIZON",
        "HORIZON_SESSIONS",
        "WINDOW_TYPE",
        "PROBLEM"
    ]
):

    (
        group_id,
        group_type,
        horizon_name,
        horizon,
        window_type,
        problem
    ) = keys

    group = group.sort_values(
        ["DATE", "TICKER"]
    )

    expected_tickers = next(

        item["TICKERS"]

        for item in groups_14

        if item["GROUP_ID"] == group_id
    )

    available_dates = sorted(
        group["DATE"].unique()
    )

    if not available_dates:

        continue

    origin = pd.Timestamp(
        available_dates[0]
    )

    origin_position = calendar_positions_14.get(
        origin
    )

    if origin_position is None:

        continue

    # Fixed schedule avoids selecting favorable
    # forecast dates retrospectively.

    scheduled_dates = calendar_14[

        origin_position::int(horizon)
    ]

    for date in scheduled_dates:

        period = group.loc[
            group["DATE"].eq(date)
        ].copy()

        if period.empty:

            continue

        if set(period["TICKER"]) != set(expected_tickers):

            continue

        if period["TARGET_END_DATE"].nunique() != 1:

            continue

        end_date = period["TARGET_END_DATE"].iloc[0]

        if end_date not in calendar_positions_14:

            continue

        start_position = calendar_positions_14[date]

        end_position = calendar_positions_14[end_date]

        if end_position - start_position != horizon:

            continue

        benchmark_period = benchmark_returns_14.iloc[

            start_position + 1:

            end_position + 1
        ]

        if benchmark_period.isna().any():

            continue

        benchmark_return = (

            (1 + benchmark_period).prod() - 1
        )

        if problem == "CLASSIFICATION":

            signals = (

                period["PREDICTION"]

                >= period["THRESHOLD"]
            ).astype(float)

            baseline_signals = (

                period["BASELINE_PREDICTION"] >= 0.50

            ).astype(float)

        else:

            signals = (

                period["PREDICTION"] > 0

            ).astype(float)

            baseline_signals = (

                period["BASELINE_PREDICTION"] > 0

            ).astype(float)

        # Each asset receives an equal capital sleeve.
        # Uninvested sleeves remain in cash.

        strategy_return = (

            signals * period["TARGET_RETURN"]
        ).mean()

        baseline_return = (

            baseline_signals * period["TARGET_RETURN"]
        ).mean()

        buy_hold_return = period["TARGET_RETURN"].mean()

        exposure = signals.mean()

        baseline_exposure = baseline_signals.mean()

        for cost_bps in TRANSACTION_COST_BPS_14:

            cost_rate = cost_bps / 10000

            # Conservative round-trip approximation:
            # every invested sleeve is entered and exited
            # during each forecast holding period.

            strategy_net = np.mean(

                signals

                * (

                    (1 - cost_rate)

                    * (1 + period["TARGET_RETURN"])

                    * (1 - cost_rate)

                    - 1
                )
            )

            baseline_net = np.mean(

                baseline_signals

                * (

                    (1 - cost_rate)

                    * (1 + period["TARGET_RETURN"])

                    * (1 - cost_rate)

                    - 1
                )
            )

            economic_records_14.append({

                "GROUP_ID": group_id,

                "GROUP_TYPE": group_type,

                "HORIZON": horizon_name,

                "HORIZON_SESSIONS": horizon,

                "WINDOW_TYPE": window_type,

                "PROBLEM": problem,

                "DATE": date,

                "END_DATE": end_date,

                "FOLD": period["FOLD"].iloc[0],

                "MODEL": period["MODEL"].iloc[0],

                "ASSETS": len(period),

                "EXPOSURE_PCT": exposure * 100,

                "BASELINE_EXPOSURE_PCT":

                    baseline_exposure * 100,

                "TRANSACTION_COST_BPS": cost_bps,

                "STRATEGY_GROSS_RETURN": strategy_return,

                "STRATEGY_NET_RETURN": strategy_net,

                "BASELINE_NET_RETURN": baseline_net,

                "EQUAL_WEIGHT_ASSET_RETURN": buy_hold_return,

                "IBOVESPA_RETURN": benchmark_return,

                "CASH_RETURN": 0.0,

                "PRODUCTION_READY": False
            })

df_14_economic_returns = pd.DataFrame(
    economic_records_14
)


# =====================================================================
# 16. ECONOMIC PERFORMANCE METRICS
# =====================================================================

def economic_metrics_14(returns, horizon):

    returns = np.asarray(
        returns,
        dtype=float
    )

    if len(returns) == 0:

        return {}

    wealth = np.concatenate([

        [1.0],

        np.cumprod(1 + returns)
    ])

    peak = np.maximum.accumulate(
        wealth
    )

    drawdown = wealth / peak - 1

    periods_per_year = (

        TRADING_DAYS_14 / horizon
    )

    volatility = (

        np.std(returns, ddof=1)

        * np.sqrt(periods_per_year)

        if len(returns) > 1 else np.nan
    )

    annual_return = (

        wealth[-1] ** (

            periods_per_year / len(returns)

        ) - 1
    )

    sharpe_zero_cash = (

        np.mean(returns)

        * periods_per_year

        / volatility

        if np.isfinite(volatility)

        and volatility > 1e-12

        else np.nan
    )

    return {

        "PERIODS": len(returns),

        "FINAL_CAPITAL_BRL":

            wealth[-1] * INITIAL_CAPITAL_14,

        "CUMULATIVE_RETURN_PCT":

            (wealth[-1] - 1) * 100,

        "ANNUALIZED_RETURN_PCT":

            annual_return * 100,

        "ANNUALIZED_VOLATILITY_PCT":

            volatility * 100,

        "MAX_PERIOD_END_DRAWDOWN_PCT":

            drawdown.min() * 100,

        "ZERO_CASH_SHARPE_PROXY":

            sharpe_zero_cash,

        "POSITIVE_PERIODS_PCT":

            np.mean(returns > 0) * 100
    }


economic_summary_records_14 = []

if not df_14_economic_returns.empty:

    for keys, group in df_14_economic_returns.groupby(

        [
            "GROUP_ID",
            "GROUP_TYPE",
            "HORIZON",
            "HORIZON_SESSIONS",
            "WINDOW_TYPE",
            "PROBLEM",
            "TRANSACTION_COST_BPS"
        ]
    ):

        (
            group_id,
            group_type,
            horizon_name,
            horizon,
            window_type,
            problem,
            cost_bps
        ) = keys

        group = group.sort_values("DATE")

        contiguous = (

            len(group) > 1

            and np.all(

                group["DATE"].iloc[1:].to_numpy()

                ==

                group["END_DATE"].iloc[:-1].to_numpy()
            )
        )

        for strategy, column in [

            (
                "ML_STRATEGY",
                "STRATEGY_NET_RETURN"
            ),

            (
                "BASELINE_STRATEGY",
                "BASELINE_NET_RETURN"
            ),

            (
                "EQUAL_WEIGHT_REFERENCE",
                "EQUAL_WEIGHT_ASSET_RETURN"
            ),

            (
                "IBOVESPA_REFERENCE",
                "IBOVESPA_RETURN"
            )
        ]:

            metrics = economic_metrics_14(

                group[column],

                horizon
            )

            # Annualized statistics are not valid
            # as continuous investment results if
            # scheduled holding periods are missing.

            if not contiguous:

                metrics["ANNUALIZED_RETURN_PCT"] = np.nan

                metrics["ANNUALIZED_VOLATILITY_PCT"] = np.nan

                metrics["ZERO_CASH_SHARPE_PROXY"] = np.nan

            economic_summary_records_14.append({

                "GROUP_ID": group_id,

                "GROUP_TYPE": group_type,

                "HORIZON": horizon_name,

                "HORIZON_SESSIONS": horizon,

                "WINDOW_TYPE": window_type,

                "PROBLEM": problem,

                "TRANSACTION_COST_BPS": cost_bps,

                "STRATEGY": strategy,

                "START_DATE": group["DATE"].min(),

                "END_DATE": group["END_DATE"].max(),

                "CONTIGUOUS_HOLDING_PERIODS": contiguous,

                "CASH_REMUNERATION_INCLUDED": False,

                "PRODUCTION_READY": False,

                **metrics
            })

df_14_economic_performance = pd.DataFrame(
    economic_summary_records_14
)


# =====================================================================
# 17. ECONOMIC BASELINE COMPARISON
# =====================================================================

economic_comparison_records_14 = []

if not df_14_economic_performance.empty:

    base_cost_data = df_14_economic_performance.loc[

        df_14_economic_performance[
            "TRANSACTION_COST_BPS"
        ].eq(BASE_TRANSACTION_COST_BPS_14)
    ]

    for keys, group in base_cost_data.groupby(

        [
            "GROUP_ID",
            "HORIZON",
            "WINDOW_TYPE",
            "PROBLEM"
        ]
    ):

        group_id, horizon_name, window_type, problem = keys

        indexed = group.set_index("STRATEGY")

        required = {

            "ML_STRATEGY",

            "BASELINE_STRATEGY",

            "EQUAL_WEIGHT_REFERENCE",

            "IBOVESPA_REFERENCE"
        }

        if not required.issubset(indexed.index):

            continue

        ml_return = indexed.loc[

            "ML_STRATEGY",

            "CUMULATIVE_RETURN_PCT"
        ]

        baseline_return = indexed.loc[

            "BASELINE_STRATEGY",

            "CUMULATIVE_RETURN_PCT"
        ]

        equal_weight_return = indexed.loc[

            "EQUAL_WEIGHT_REFERENCE",

            "CUMULATIVE_RETURN_PCT"
        ]

        benchmark_return = indexed.loc[

            "IBOVESPA_REFERENCE",

            "CUMULATIVE_RETURN_PCT"
        ]

        economic_comparison_records_14.append({

            "GROUP_ID": group_id,

            "HORIZON": horizon_name,

            "WINDOW_TYPE": window_type,

            "PROBLEM": problem,

            "ML_RETURN_PCT": ml_return,

            "BASELINE_RETURN_PCT": baseline_return,

            "EQUAL_WEIGHT_RETURN_PCT": equal_weight_return,

            "IBOVESPA_RETURN_PCT": benchmark_return,

            "ML_MINUS_BASELINE_PP":

                ml_return - baseline_return,

            "ML_MINUS_IBOVESPA_PP":

                ml_return - benchmark_return,

            "ML_MINUS_EQUAL_WEIGHT_PP":

                ml_return - equal_weight_return,

            "PERIODS":

                indexed.loc["ML_STRATEGY", "PERIODS"],

            "CONTIGUOUS_HOLDING_PERIODS":

                indexed.loc[
                    "ML_STRATEGY",
                    "CONTIGUOUS_HOLDING_PERIODS"
                ]
        })

df_14_economic_comparison = pd.DataFrame(
    economic_comparison_records_14
)


# =====================================================================
# 18. MODEL ACCEPTANCE GATES
# =====================================================================

section_14(
    "MODEL RISK MANAGEMENT - ACCEPTANCE GATES"
)

merge_keys_14 = [

    "GROUP_ID",

    "HORIZON",

    "HORIZON_SESSIONS",

    "WINDOW_TYPE",

    "PROBLEM"
]

df_14_acceptance = df_14_stability.merge(

    df_14_bootstrap,

    on=merge_keys_14,

    how="left",

    validate="one_to_one"
)

if not df_14_economic_comparison.empty:

    df_14_acceptance = df_14_acceptance.merge(

        df_14_economic_comparison,

        on=[
            "GROUP_ID",
            "HORIZON",
            "WINDOW_TYPE",
            "PROBLEM"
        ],

        how="left",

        validate="one_to_one"
    )

else:

    df_14_acceptance["ML_MINUS_BASELINE_PP"] = np.nan

    df_14_acceptance["ML_MINUS_IBOVESPA_PP"] = np.nan

    df_14_acceptance["PERIODS"] = 0

    df_14_acceptance[
        "CONTIGUOUS_HOLDING_PERIODS"
    ] = False

df_14_acceptance["FOLD_GATE"] = (

    df_14_acceptance["FOLDS"]

    .ge(MIN_FOLDS_FOR_ACCEPTANCE_14)
)

df_14_acceptance["SKILL_GATE"] = (

    df_14_acceptance["MEAN_SKILL_SCORE"]

    .ge(MIN_BASELINE_IMPROVEMENT_14)
)

df_14_acceptance["STABILITY_GATE"] = (

    df_14_acceptance["POSITIVE_FOLD_RATIO"]

    .ge(MIN_POSITIVE_FOLD_RATIO_14)
)

df_14_acceptance["CONFIDENCE_INTERVAL_GATE"] = (

    df_14_acceptance["CI_LOWER"].gt(0)
)

df_14_acceptance["MULTIPLE_TESTING_GATE"] = (

    df_14_acceptance["FDR_ADJUSTED_PVALUE"]

    .lt(SIGNIFICANCE_LEVEL_14)
)

df_14_acceptance["ECONOMIC_GATE"] = (

    df_14_acceptance["ML_MINUS_BASELINE_PP"].gt(0)

    & df_14_acceptance["PERIODS"].ge(10)

    & df_14_acceptance[
        "CONTIGUOUS_HOLDING_PERIODS"
    ].eq(True)
)

gate_columns_14 = [

    "FOLD_GATE",

    "SKILL_GATE",

    "STABILITY_GATE",

    "CONFIDENCE_INTERVAL_GATE",

    "MULTIPLE_TESTING_GATE",

    "ECONOMIC_GATE"
]

df_14_acceptance["RESEARCH_GATES_PASSED"] = (

    df_14_acceptance[gate_columns_14]

    .sum(axis=1)
)

df_14_acceptance["RESEARCH_CANDIDATE"] = (

    df_14_acceptance[gate_columns_14]

    .all(axis=1)
)

# Historical data has already been inspected in Script 13.
# Therefore, no result is an independent prospective test.

df_14_acceptance[
    "INDEPENDENT_PROSPECTIVE_TEST"
] = False

df_14_acceptance[
    "POINT_IN_TIME_DATA_AUDIT_COMPLETE"
] = False

df_14_acceptance["PRODUCTION_READY"] = False

df_14_acceptance["ACCEPTANCE_STATUS"] = np.where(

    df_14_acceptance["RESEARCH_CANDIDATE"],

    "RESEARCH_CANDIDATE_ONLY",

    "NOT_ACCEPTED"
)

df_14_acceptance = df_14_acceptance.sort_values(

    [
        "RESEARCH_GATES_PASSED",
        "MEAN_SKILL_SCORE"
    ],

    ascending=False
)

print(

    df_14_acceptance[

        [
            "GROUP_ID",
            "HORIZON",
            "WINDOW_TYPE",
            "PROBLEM",
            "FOLDS",
            "MEAN_SKILL_SCORE_PCT",
            "POSITIVE_FOLD_PCT",
            "RESEARCH_GATES_PASSED",
            "ACCEPTANCE_STATUS"
        ]

    ].head(30).round(3).to_string(index=False)
)


# =====================================================================
# 19. MODEL LEADERBOARD
# =====================================================================

section_14(
    "MACHINE LEARNING MODEL LEADERBOARD"
)

df_14_leaderboard = (

    df_14_fold_metrics.groupby(

        [
            "SELECTED_MODEL",
            "PROBLEM",
            "HORIZON"
        ],

        as_index=False

    ).agg(

        SELECTION_COUNT=("SELECTED_MODEL", "size"),

        MEAN_SKILL_SCORE_PCT=("SKILL_SCORE_PCT", "mean"),

        MEDIAN_SKILL_SCORE_PCT=("SKILL_SCORE_PCT", "median"),

        BASELINE_WIN_RATE=("BEATS_BASELINE", "mean")
    )
)

df_14_leaderboard["BASELINE_WIN_RATE_PCT"] = (

    df_14_leaderboard["BASELINE_WIN_RATE"] * 100
)

df_14_leaderboard = df_14_leaderboard.sort_values(

    "MEAN_SKILL_SCORE_PCT",

    ascending=False
)

df_14_model_selection_frequency = (

    df_14_fold_metrics.groupby(

        [
            "GROUP_ID",
            "GROUP_TYPE",
            "SECTOR",
            "HORIZON",
            "WINDOW_TYPE",
            "PROBLEM",
            "SELECTED_MODEL"
        ],

        as_index=False

    ).size().rename(

        columns={"size": "SELECTION_COUNT"}
    )
)

print(

    df_14_leaderboard.round(4).to_string(index=False)
)


# =====================================================================
# 20. VALIDATION ENGINE
# =====================================================================

section_14(
    "MODEL VALIDATION AUDIT"
)

validate_14(

    "Unique source observations",

    [

        not df_14_panel.duplicated(

            ["DATE", "TICKER", "HORIZON"]

        ).any()
    ]
)

validate_14(

    "Training targets mature before model selection",

    df_14_sample_audit["TRAIN_MAX_TARGET_DATE"]

    .lt(df_14_sample_audit["SELECTION_START"])
)

validate_14(

    "Model selection targets mature before test",

    df_14_sample_audit["SELECTION_MAX_TARGET_DATE"]

    .lt(df_14_sample_audit["TEST_START"])
)

calibration_audit = df_14_sample_audit.loc[

    df_14_sample_audit[
        "CALIBRATION_START"
    ].notna()
]

validate_14(

    "Selection targets mature before calibration",

    calibration_audit["SELECTION_MAX_TARGET_DATE"]

    .lt(calibration_audit["CALIBRATION_START"])
)

validate_14(

    "Calibration targets mature before test",

    calibration_audit["CALIBRATION_MAX_TARGET_DATE"]

    .lt(calibration_audit["TEST_START"])
)

validate_14(

    "Predictions follow training target availability",

    df_14_predictions["TRAIN_MAX_TARGET_DATE"]

    .lt(df_14_predictions["DATE"])
)

validate_14(

    "Predictions follow selection target availability",

    df_14_predictions["SELECTION_MAX_TARGET_DATE"]

    .lt(df_14_predictions["DATE"])
)

validate_14(

    "Training-only feature selection",

    df_14_selected_features["SELECTION_SAMPLE"]

    .eq("TRAIN_ONLY")
)

validate_14(

    "Finite predictions",

    np.isfinite(
        df_14_predictions["PREDICTION"]
    )
)

class_predictions = df_14_predictions.loc[

    df_14_predictions["PROBLEM"]

    .eq("CLASSIFICATION")
]

validate_14(

    "Classification probabilities valid",

    class_predictions["PREDICTION"].between(0, 1)
)

reg_predictions = df_14_predictions.loc[

    df_14_predictions["PROBLEM"]

    .eq("REGRESSION")
]

validate_14(

    "Regression predictions respect total-loss boundary",

    reg_predictions["PREDICTION"].ge(-1)
)

validate_14(

    "No duplicate walk-forward predictions",

    [

        not df_14_predictions.duplicated(

            [
                "GROUP_ID",
                "HORIZON",
                "WINDOW_TYPE",
                "PROBLEM",
                "DATE",
                "TICKER"
            ]

        ).any()
    ]
)

validate_14(

    "Bootstrap adjusted p-values valid",

    df_14_bootstrap["FDR_ADJUSTED_PVALUE"]

    .dropna().between(0, 1)
)

if not df_14_economic_returns.empty:

    validate_14(

        "Transaction costs do not increase strategy return",

        df_14_economic_returns["STRATEGY_NET_RETURN"]

        .le(

            df_14_economic_returns[
                "STRATEGY_GROSS_RETURN"
            ] + 1e-12
        )
    )

    validate_14(

        "Economic strategy exposure within bounds",

        df_14_economic_returns[
            "EXPOSURE_PCT"
        ].between(0, 100)
    )

    overlap_checks_14 = []

    for _, group in df_14_economic_returns.groupby(

        [
            "GROUP_ID",
            "HORIZON",
            "WINDOW_TYPE",
            "PROBLEM",
            "TRANSACTION_COST_BPS"
        ]
    ):

        group = group.sort_values("DATE")

        if len(group) > 1:

            overlap_checks_14.extend(

                group["DATE"].iloc[1:].to_numpy()

                >=

                group["END_DATE"].iloc[:-1].to_numpy()
            )

    validate_14(

        "Non-overlapping economic holding periods",

        overlap_checks_14
    )

validate_14(

    "Production readiness blocked",

    df_14_acceptance["PRODUCTION_READY"]

    .eq(False)
)

validate_14(

    "Historical reuse explicitly disclosed",

    df_14_acceptance[
        "INDEPENDENT_PROSPECTIVE_TEST"
    ].eq(False)
)

df_14_validation = pd.DataFrame(
    VALIDATIONS_14
)

print(
    df_14_validation.to_string(index=False)
)


# =====================================================================
# 21. GOVERNANCE AND READINESS
# =====================================================================

df_14_readiness = pd.DataFrame([

    (
        "Walk-forward validation",
        "IMPLEMENTED"
    ),

    (
        "Expanding training window",
        "IMPLEMENTED"
    ),

    (
        "Rolling training window",
        "IMPLEMENTED"
    ),

    (
        "Purged temporal selection",
        "IMPLEMENTED"
    ),

    (
        "Regularization and limited hyperparameter search",
        "IMPLEMENTED"
    ),

    (
        "Training-only feature screening",
        "IMPLEMENTED"
    ),

    (
        "Probability calibration",
        "CONDITIONAL_ON_SAMPLE_AVAILABILITY"
    ),

    (
        "Threshold optimization",
        "CONDITIONAL_ON_SAMPLE_AVAILABILITY"
    ),

    (
        "Block bootstrap",
        "EXPLORATORY_DEPENDENCE_ADJUSTMENT"
    ),

    (
        "Multiple testing adjustment",
        "IMPLEMENTED_EXPLORATORY_FDR"
    ),

    (
        "Economic backtesting",
        "SIMPLIFIED_NON_OVERLAPPING_PERIODS"
    ),

    (
        "Transaction costs",
        "SCENARIO_APPROXIMATION"
    ),

    (
        "Cash remuneration",
        "NOT_INCLUDED"
    ),

    (
        "Taxes and market impact",
        "NOT_INCLUDED"
    ),

    (
        "Daily intraperiod drawdown",
        "NOT_INCLUDED"
    ),

    (
        "Permutation importance",
        "PENDING_DEPENDENCE_AWARE_IMPLEMENTATION"
    ),

    (
        "Independent prospective validation",
        "PENDING_NEW_UNSEEN_MARKET_DATA"
    ),

    (
        "Historical market data vintage audit",
        "PENDING"
    ),

    (
        "Survivorship bias control",
        "PENDING"
    ),

    (
        "Macroeconomic publication-sensitive features",
        "EXCLUDED"
    ),

    (
        "Fundamental valuation integration",
        "PENDING_SCRIPT_15"
    ),

    (
        "Production investment recommendation",
        "BLOCKED"
    )

], columns=["COMPONENT", "STATUS"])


# =====================================================================
# 22. PLOT 316 - MODEL LEADERBOARD
# =====================================================================

section_14(
    "EXECUTIVE VISUAL ANALYTICS"
)

leaderboard_plot = (

    df_14_leaderboard.groupby(

        ["SELECTED_MODEL", "PROBLEM"],

        as_index=False

    )["SELECTION_COUNT"].sum()
)

if not leaderboard_plot.empty:

    matrix = leaderboard_plot.pivot(

        index="SELECTED_MODEL",

        columns="PROBLEM",

        values="SELECTION_COUNT"

    ).fillna(0)

    fig, ax = plt.subplots(
        figsize=(13, 8)
    )

    matrix.sort_index().plot.barh(ax=ax)

    ax.set_title(
        "Machine Learning Model Leaderboard"
        "\nWalk-Forward Selection Frequency"
    )

    ax.set_xlabel(
        "Number of Model Selections"
    )

    ax.set_ylabel("")

    ax.grid(axis="x", alpha=0.2)

    finish_plot_14(
        fig,
        316,
        "machine_learning_model_leaderboard"
    )

else:

    skip_plot_14(
        316,
        "Leaderboard unavailable"
    )


# =====================================================================
# 23. PLOT 317 - SECTOR AND HORIZON PERFORMANCE
# =====================================================================

sector_plot = df_14_stability.loc[

    df_14_stability["WINDOW_TYPE"].eq("EXPANDING")

    & df_14_stability["GROUP_TYPE"].eq("SECTOR")
].copy()

if not sector_plot.empty:

    sector_plot["COLUMN"] = (

        sector_plot["PROBLEM"]

        + " | "

        + sector_plot["HORIZON"]
    )

    matrix = sector_plot.pivot(

        index="SECTOR",

        columns="COLUMN",

        values="MEAN_SKILL_SCORE_PCT"
    )

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    image = ax.imshow(

        np.ma.masked_invalid(
            matrix.to_numpy()
        ),

        aspect="auto",

        cmap="RdYlGn"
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

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            value = matrix.iloc[i, j]

            if pd.notna(value):

                ax.text(
                    j,
                    i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center"
                )

    ax.set_title(

        "Sector Predictive Performance"

        "\nMean Walk-Forward Skill Score (%)"
    )

    fig.colorbar(
        image,
        ax=ax,
        shrink=0.8
    )

    finish_plot_14(
        fig,
        317,
        "sector_horizon_model_performance"
    )

else:

    skip_plot_14(
        317,
        "Sector performance unavailable"
    )


# =====================================================================
# 24. PLOT 318 - BASELINE VS CHALLENGERS
# =====================================================================

challenger_plot = df_14_stability.loc[

    df_14_stability["WINDOW_TYPE"].eq("EXPANDING")

].copy()

if not challenger_plot.empty:

    challenger_plot["LABEL"] = (

        challenger_plot["GROUP_ID"]

        + " | "

        + challenger_plot["HORIZON"]

        + " | "

        + challenger_plot["PROBLEM"]
    )

    challenger_plot = (

        challenger_plot.nlargest(

            20,

            "MEAN_SKILL_SCORE_PCT"

        ).sort_values("MEAN_SKILL_SCORE_PCT")
    )

    fig, ax = plt.subplots(
        figsize=(15, 11)
    )

    values = challenger_plot[
        "MEAN_SKILL_SCORE_PCT"
    ]

    ax.barh(

        challenger_plot["LABEL"],

        values,

        color=[

            "seagreen" if value > 0 else "firebrick"

            for value in values
        ]
    )

    ax.axvline(
        0,
        color="black"
    )

    ax.set_title(
        "Baseline vs. Challenger Models"
        "\nTop 20 Historical Research Results"
    )

    ax.set_xlabel(
        "Mean Out-of-Sample Skill Score (%)"
    )

    ax.grid(axis="x", alpha=0.2)

    finish_plot_14(
        fig,
        318,
        "baseline_vs_challenger_models"
    )

else:

    skip_plot_14(
        318,
        "Challenger results unavailable"
    )


# =====================================================================
# 25. PLOT 319 - WALK-FORWARD STABILITY
# =====================================================================

global_folds = df_14_fold_metrics.loc[

    df_14_fold_metrics["GROUP_TYPE"].eq("GLOBAL")
]

if not global_folds.empty:

    fig, axes = plt.subplots(

        2,
        1,
        figsize=(15, 11)
    )

    for ax, problem in zip(

        axes,

        ["REGRESSION", "CLASSIFICATION"]
    ):

        subset = global_folds.loc[

            global_folds["PROBLEM"].eq(problem)
        ]

        for keys, group in subset.groupby(

            ["HORIZON", "WINDOW_TYPE"]
        ):

            horizon_name, window_type = keys

            group = group.sort_values("TEST_START")

            ax.plot(

                group["TEST_START"],

                group["SKILL_SCORE_PCT"],

                marker="o",

                label=f"{horizon_name} | {window_type}"
            )

        ax.axhline(
            0,
            color="black",
            linestyle="--"
        )

        ax.set_title(problem.title())

        ax.set_ylabel("Skill Score (%)")

        ax.grid(alpha=0.2)

        if not subset.empty:

            ax.legend(fontsize=8)

    fig.suptitle(
        "Global Model Walk-Forward Stability"
    )

    finish_plot_14(
        fig,
        319,
        "walk_forward_performance_stability"
    )

else:

    skip_plot_14(
        319,
        "Global walk-forward results unavailable"
    )


# =====================================================================
# 26. PLOT 320 - PROBABILITY CALIBRATION
# =====================================================================

calibration_plot = classification_14.loc[

    classification_14["GROUP_TYPE"].eq("GLOBAL")

    & classification_14["WINDOW_TYPE"].eq("EXPANDING")
]

if not calibration_plot.empty:

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    for horizon_name, group in calibration_plot.groupby(
        "HORIZON"
    ):

        actual = group["TARGET_CLASS"].astype(int)

        if actual.nunique() < 2:

            continue

        for column, label in [

            ("RAW_PREDICTION", "Raw"),

            ("PREDICTION", "Final")
        ]:

            observed, predicted = calibration_curve(

                actual,

                group[column],

                n_bins=8,

                strategy="quantile"
            )

            ax.plot(

                predicted,

                observed,

                marker="o",

                label=f"{horizon_name} | {label}"
            )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        color="black",

        label="Perfect Calibration"
    )

    ax.set_title(
        "Out-of-Sample Probability Calibration"
    )

    ax.set_xlabel(
        "Mean Predicted Probability"
    )

    ax.set_ylabel(
        "Observed Positive Return Frequency"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    finish_plot_14(
        fig,
        320,
        "probability_calibration_curves"
    )

else:

    skip_plot_14(
        320,
        "Calibration predictions unavailable"
    )


# =====================================================================
# 27. PLOT 321 - FEATURE IMPORTANCE
# =====================================================================

if not df_14_feature_importance.empty:

    fig, axes = plt.subplots(

        1,
        2,
        figsize=(18, 9)
    )

    for ax, problem in zip(

        axes,

        ["REGRESSION", "CLASSIFICATION"]
    ):

        subset = df_14_feature_importance.loc[

            df_14_feature_importance["PROBLEM"].eq(problem)
        ]

        if subset.empty:

            ax.set_title(
                f"{problem}: unavailable"
            )

            continue

        importance = (

            subset.groupby("FEATURE")["IMPORTANCE"]

            .mean()

            .nlargest(15)

            .sort_values()
        )

        ax.barh(

            importance.index,

            importance.values * 100
        )

        ax.set_title(problem.title())

        ax.set_xlabel(
            "Mean Normalized Importance (%)"
        )

        ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "Exploratory Feature Importance Ranking"
    )

    finish_plot_14(
        fig,
        321,
        "feature_importance_ranking"
    )

else:

    skip_plot_14(
        321,
        "Feature importance unavailable"
    )


# =====================================================================
# 28. PLOT 322 - ECONOMIC BACKTEST
# =====================================================================

if not df_14_economic_returns.empty:

    economic_plot = df_14_economic_returns.loc[

        df_14_economic_returns["GROUP_TYPE"].eq("GLOBAL")

        & df_14_economic_returns["WINDOW_TYPE"].eq(
            "EXPANDING"
        )

        & df_14_economic_returns["PROBLEM"].eq(
            "CLASSIFICATION"
        )

        & df_14_economic_returns["HORIZON"].eq(
            "SHORT_TERM"
        )

        & df_14_economic_returns[
            "TRANSACTION_COST_BPS"
        ].eq(BASE_TRANSACTION_COST_BPS_14)

    ].sort_values("DATE")

else:

    economic_plot = pd.DataFrame()

if not economic_plot.empty:

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    for column, label in [

        (
            "STRATEGY_NET_RETURN",
            "ML Strategy - Net"
        ),

        (
            "BASELINE_NET_RETURN",
            "Baseline Strategy - Net"
        ),

        (
            "EQUAL_WEIGHT_ASSET_RETURN",
            "Equal Weight Reference - Gross"
        ),

        (
            "IBOVESPA_RETURN",
            "Ibovespa Reference - Gross"
        )
    ]:

        wealth = (

            (1 + economic_plot[column])

            .cumprod()

            * INITIAL_CAPITAL_14
        )

        dates = [

            economic_plot["DATE"].iloc[0]

        ] + economic_plot["END_DATE"].tolist()

        values = [

            INITIAL_CAPITAL_14

        ] + wealth.tolist()

        ax.plot(

            dates,

            values,

            linewidth=2,

            marker="o",

            label=label
        )

    ax.set_title(

        "Economic Backtesting vs. Ibovespa"

        "\nGlobal Short-Term Classification"
    )

    ax.set_ylabel(
        "Hypothetical Capital (BRL)"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    finish_plot_14(
        fig,
        322,
        "economic_backtesting_vs_ibovespa"
    )

else:

    skip_plot_14(
        322,
        "Eligible economic strategy unavailable"
    )


# =====================================================================
# 29. PLOT 323 - RISK-ADJUSTED PERFORMANCE
# =====================================================================

if not df_14_economic_performance.empty:

    risk_plot = df_14_economic_performance.loc[

        df_14_economic_performance["STRATEGY"].eq(
            "ML_STRATEGY"
        )

        & df_14_economic_performance[
            "TRANSACTION_COST_BPS"
        ].eq(BASE_TRANSACTION_COST_BPS_14)

        & df_14_economic_performance[
            "WINDOW_TYPE"
        ].eq("EXPANDING")

        & df_14_economic_performance[
            "HORIZON"
        ].eq("SHORT_TERM")

    ].dropna(

        subset=[
            "ANNUALIZED_RETURN_PCT",
            "ANNUALIZED_VOLATILITY_PCT"
        ]
    )

else:

    risk_plot = pd.DataFrame()

if not risk_plot.empty:

    fig, ax = plt.subplots(
        figsize=(14, 9)
    )

    for problem, group in risk_plot.groupby(
        "PROBLEM"
    ):

        ax.scatter(

            group["ANNUALIZED_VOLATILITY_PCT"],

            group["ANNUALIZED_RETURN_PCT"],

            s=70,

            alpha=0.7,

            label=problem
        )

        for _, row in group.iterrows():

            ax.annotate(

                row["GROUP_ID"].split("::")[-1],

                (
                    row["ANNUALIZED_VOLATILITY_PCT"],

                    row["ANNUALIZED_RETURN_PCT"]
                ),

                fontsize=8,

                xytext=(4, 4),

                textcoords="offset points"
            )

    ax.set_title(

        "Risk-Adjusted Predictive Strategy Performance"

        "\nShort-Term Historical Backtest"
    )

    ax.set_xlabel(
        "Annualized Holding-Period Volatility (%)"
    )

    ax.set_ylabel(
        "Annualized Net Return (%)"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    finish_plot_14(
        fig,
        323,
        "risk_adjusted_strategy_performance"
    )

else:

    skip_plot_14(
        323,
        "Continuous economic performance unavailable"
    )


# =====================================================================
# 30. PLOT 324 - MODEL ACCEPTANCE DASHBOARD
# =====================================================================

gate_plot = df_14_acceptance[

    gate_columns_14

].sum().sort_values()

fig, axes = plt.subplots(

    1,
    2,
    figsize=(17, 7)
)

axes[0].barh(

    gate_plot.index,

    gate_plot.values
)

axes[0].set_title(
    "Model Research Acceptance Gates"
)

axes[0].set_xlabel(
    "Configurations Passing Gate"
)

axes[0].grid(
    axis="x",
    alpha=0.2
)

status_counts = df_14_acceptance[
    "ACCEPTANCE_STATUS"
].value_counts()

axes[1].bar(

    status_counts.index,

    status_counts.values
)

axes[1].set_title(
    "Model Acceptance Status"
)

axes[1].tick_params(
    axis="x",
    rotation=20
)

axes[1].set_ylabel(
    "Model Configurations"
)

fig.suptitle(

    "Model Risk Management Dashboard"

    "\nProduction Approval Remains Blocked"
)

finish_plot_14(
    fig,
    324,
    "model_acceptance_dashboard"
)


# =====================================================================
# 31. REPORT GENERATION
# =====================================================================

section_14(
    "REPORT GENERATION"
)

df_14_errors = pd.DataFrame(

    ERRORS_14,

    columns=[
        "EXPERIMENT_ID",
        "PROBLEM",
        "MODEL",
        "STAGE",
        "ERROR"
    ]
)

df_14_warnings = pd.DataFrame(
    WARNINGS_14
)

df_14_skipped_plots = pd.DataFrame(

    SKIPPED_PLOTS_14,

    columns=["PLOT", "REASON"]
)

REPORT_DATAFRAMES_14 = {

    "14_model_groups.csv":
        df_14_model_groups,

    "14_fold_design.csv":
        df_14_fold_design,

    "14_model_eligibility.csv":
        df_14_eligibility,

    "14_fold_metrics.csv":
        df_14_fold_metrics,

    "14_candidate_metrics.csv":
        df_14_candidate_metrics,

    "14_walk_forward_predictions.csv":
        df_14_predictions,

    "14_sample_audit.csv":
        df_14_sample_audit,

    "14_selected_features.csv":
        df_14_selected_features,

    "14_threshold_audit.csv":
        df_14_threshold_audit,

    "14_feature_importance.csv":
        df_14_feature_importance,

    "14_model_stability.csv":
        df_14_stability,

    "14_block_bootstrap.csv":
        df_14_bootstrap,

    "14_probability_calibration.csv":
        df_14_calibration,

    "14_economic_returns.csv":
        df_14_economic_returns,

    "14_economic_performance.csv":
        df_14_economic_performance,

    "14_economic_comparison.csv":
        df_14_economic_comparison,

    "14_model_acceptance.csv":
        df_14_acceptance,

    "14_model_leaderboard.csv":
        df_14_leaderboard,

    "14_model_selection_frequency.csv":
        df_14_model_selection_frequency,

    "14_validation.csv":
        df_14_validation,

    "14_readiness.csv":
        df_14_readiness,

    "14_errors.csv":
        df_14_errors,

    "14_warnings.csv":
        df_14_warnings,

    "14_skipped_plots.csv":
        df_14_skipped_plots
}

for filename, dataframe in REPORT_DATAFRAMES_14.items():

    save_report_14(
        dataframe,
        filename
    )


# =====================================================================
# 32. EXPORT TO SPYDER
# =====================================================================

ip_14 = get_ipython()

if ip_14 is not None:

    for name, value in list(globals().items()):

        if (

            name.startswith("df_14_")

            and isinstance(value, pd.DataFrame)
        ):

            ip_14.user_ns[name] = value


# =====================================================================
# 33. FINAL EXECUTION STATUS
# =====================================================================

section_14(
    "FINAL EXECUTION STATUS - SCRIPT 14"
)

print(
    "Market assets:",
    len(df_14_asset_master)
)

print(
    "Model groups:",
    len(groups_14)
)

print(
    "Candidate features:",
    len(FEATURE_COLUMNS_14)
)

print(
    "Walk-forward folds designed:",
    len(df_14_fold_design)
)

print(
    "Training windows:",
    len(TRAINING_WINDOWS_14)
)

print(
    "Candidate model evaluations:",
    len(df_14_candidate_metrics)
)

print(
    "Selected fold models:",
    len(df_14_fold_metrics)
)

print(
    "Walk-forward prediction records:",
    len(df_14_predictions)
)

print(
    "Fold models beating baseline:",
    df_14_fold_metrics["BEATS_BASELINE"].sum()
)

print(
    "Model configurations evaluated:",
    len(df_14_acceptance)
)

print(
    "Research candidates:",
    df_14_acceptance["RESEARCH_CANDIDATE"].sum()
)

print(
    "Production-approved models:",
    df_14_acceptance["PRODUCTION_READY"].sum()
)

print(
    "Economic backtest records:",
    len(df_14_economic_returns)
)

print(
    "Validation checks:",
    len(df_14_validation)
)

print(
    "Validation failures:",
    int(df_14_validation["FAILED"].sum())
)

print(
    "Validation checks not tested:",
    df_14_validation["STATUS"].eq("NOT_TESTED").sum()
)

print(
    "Model errors:",
    len(df_14_errors)
)

print(
    "Generated plots:",
    len(PLOTS_14)
)

print(
    "Skipped plots:",
    len(SKIPPED_PLOTS_14)
)

print(
    "Reports saved:",
    len(REPORTS_14)
)

print(
    "Save outputs:",
    SAVE_OUTPUTS_14
)

print(

    "Execution time:",

    f"{time.perf_counter() - START_TIME_14:.2f}s"
)

print("\nHORIZON COVERAGE")

print(

    df_14_fold_metrics.groupby(

        [
            "HORIZON",
            "WINDOW_TYPE",
            "PROBLEM"
        ]

    ).size().rename(

        "COMPLETED_MODEL_EVALUATIONS"

    ).to_string()
)

print("\nMODEL LEADERBOARD")

print(

    df_14_leaderboard.head(20)

    .round(4)

    .to_string(index=False)
)

print("\nMODEL ACCEPTANCE SUMMARY")

print(

    df_14_acceptance[

        [
            "GROUP_ID",
            "HORIZON",
            "WINDOW_TYPE",
            "PROBLEM",
            "FOLDS",
            "MEAN_SKILL_SCORE_PCT",
            "POSITIVE_FOLD_PCT",
            "RESEARCH_GATES_PASSED",
            "ACCEPTANCE_STATUS"
        ]

    ].head(25).round(4).to_string(index=False)
)

print("\nAdditional API requests: NO")
print("Dependency installation: NO")
print("Walk-forward validation: YES")
print("Purged temporal validation: YES")
print("Independent prospective validation: NO")
print("Economic backtesting: EXPLORATORY")
print("Fundamental valuation integration: NO")
print("Production investment recommendation: NO")
print("2031 investment outlook: PENDING SCRIPT 15")

print("=" * 95)

if (

    df_14_validation["FAILED"].sum() == 0

    and len(df_14_errors) == 0
):

    print(
        "STATUS: HISTORICAL MODEL VALIDATION COMPLETED"
    )

else:

    print(
        "STATUS: MODEL VALIDATION REVIEW REQUIRED"
    )

print("=" * 95)