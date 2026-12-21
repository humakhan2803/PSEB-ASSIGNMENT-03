"""
DeliveryIQ - Model Training
Compares model configurations using a stratified 60/20/20 split.
Tunes the warning cutoff on validation data and evaluates once on test data.
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import SAFE_FEATURES, TARGET_COL, add_domain_features, build_pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.50]


def get_metrics(y_true, probabilities, threshold):
    """Calculate classification metrics at a chosen probability cutoff."""

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "Threshold": threshold,
        "Precision": round(
            precision_score(y_true, predictions, zero_division=0), 3
        ),
        "Recall": round(
            recall_score(y_true, predictions, zero_division=0), 3
        ),
        "F1": round(f1_score(y_true, predictions, zero_division=0), 3),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def print_error_analysis(X_test, y_test, probabilities, threshold):
    """Print the individual test orders the model got wrong."""

    errors = X_test.copy()
    errors["actual"] = y_test
    errors["prob_late"] = probabilities.round(3)
    errors["pred"] = (probabilities >= threshold).astype(int)

    false_positives = errors[(errors["actual"] == 0) & (errors["pred"] == 1)]
    false_negatives = errors[(errors["actual"] == 1) & (errors["pred"] == 0)]

    print("\n=== Error analysis: false positives (false alarms) ===")
    print(false_positives.to_string() if len(false_positives) else "None")

    print("\n=== Error analysis: false negatives (missed late orders) ===")
    print(false_negatives.to_string() if len(false_negatives) else "None")


def print_subgroup_check(X_test, y_test, probabilities, threshold):
    """Print recall and false-alarm rate for weather and peak-hour groups."""

    preds = (probabilities >= threshold).astype(int)
    y_arr = y_test.to_numpy()
    rows = []

    for col in ["is_rainy", "is_peak_hour"]:
        for value in [0, 1]:
            mask = (X_test[col] == value).to_numpy()
            if mask.sum() == 0:
                continue

            tn, fp, fn, tp = confusion_matrix(
                y_arr[mask], preds[mask], labels=[0, 1]
            ).ravel()

            rows.append({
                "group": f"{col}={value}",
                "orders": int(mask.sum()),
                "late_orders": int(tp + fn),
                "recall": round(tp / (tp + fn), 2) if (tp + fn) else None,
                "false_alarm_rate": round(fp / (fp + tn), 2) if (fp + tn) else None,
            })

    print("\n=== Subgroup check (test set) ===")
    print(pd.DataFrame(rows).to_string(index=False))


def train_and_save() -> pd.DataFrame:
    """Compare models, tune cutoff on validation, and evaluate on test."""

    orders = add_domain_features(pd.read_csv(DATA_PATH))

    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]

    # Stratified 60 / 20 / 20 split (done BEFORE fitting any transformer).
    X_pool, X_test, y_pool, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_pool,
        y_pool,
        test_size=0.25,
        random_state=42,
        stratify=y_pool,
    )

    candidates = [
        ("DummyClassifier", "Dummy", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", "LogisticRegression", LogisticRegression(max_iter=1000)),
        ("DecisionTree(depth=2)", "DecisionTree", DecisionTreeClassifier(max_depth=2, random_state=42)),
        ("DecisionTree(depth=3)", "DecisionTree", DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("RandomForest(depth=3)", "RandomForest", RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)),
        ("RandomForest(depth=5)", "RandomForest", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)),
        ("RandomForest(depth=None)", "RandomForest", RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)),
    ]

    all_results = []
    family_results = {}
    best_name = ""
    best_f1 = -1.0
    best_pipe = None

    # Model selection uses validation F1 at the default 0.50 cutoff.
    for config_name, family, clf in candidates:
        pipe = build_pipeline(clf)
        pipe.fit(X_train, y_train)

        val_preds = pipe.predict(X_val)

        result = {
            "Model": config_name,
            "Val Precision": round(
                precision_score(y_val, val_preds, zero_division=0), 2
            ),
            "Val Recall": round(
                recall_score(y_val, val_preds, zero_division=0), 2
            ),
            "Val F1": round(
                f1_score(y_val, val_preds, zero_division=0), 2
            ),
        }
        all_results.append(result)

        if (
            family not in family_results
            or result["Val F1"] > family_results[family]["Val F1"]
        ):
            family_results[family] = result

        if family != "Dummy" and result["Val F1"] > best_f1:
            best_f1 = result["Val F1"]
            best_name = config_name
            best_pipe = pipe

    if best_pipe is None:
        raise RuntimeError("No candidate model was successfully trained.")

    # Keep exactly four scoreboard rows for starter-test compatibility.
    scoreboard = pd.DataFrame(
        [
            family_results["Dummy"],
            family_results["LogisticRegression"],
            family_results["DecisionTree"],
            family_results["RandomForest"],
        ]
    )

    print("\n=== All seven configurations (same validation split) ===")
    print(pd.DataFrame(all_results).to_string(index=False))

    print("\n=== DeliveryIQ Validation Scoreboard (best per model family) ===")
    print(scoreboard.to_string(index=False))
    print(f"\nSelected model: {best_name}")

    # Tune warning cutoff using validation probabilities only.
    val_probabilities = best_pipe.predict_proba(X_val)[:, 1]

    threshold_results = pd.DataFrame(
        [
            get_metrics(y_val, val_probabilities, threshold)
            for threshold in THRESHOLDS
        ]
    )

    print("\n=== Validation Threshold Analysis ===")
    print(threshold_results.to_string(index=False))

    print(
        "\nDistinct predicted probabilities on validation: "
        f"{sorted(set(val_probabilities.round(3)))}"
    )

    # Prefer higher recall when F1 scores are tied.
    best_threshold_row = max(
        threshold_results.to_dict("records"),
        key=lambda row: (row["F1"], row["Recall"], row["Precision"]),
    )
    selected_threshold = best_threshold_row["Threshold"]

    print(f"\nSelected warning cutoff: {selected_threshold:.2f}")
    print("Cutoff selection uses validation data only.")

    # Final evaluation: test set is used once, after model and cutoff selection.
    test_probabilities = best_pipe.predict_proba(X_test)[:, 1]
    test_result = get_metrics(
        y_test, test_probabilities, selected_threshold
    )

    print("\n=== Final Held-Out Test Results ===")
    print(f"Model: {best_name}")
    print(f"Threshold: {selected_threshold:.2f}")
    print(f"Precision: {test_result['Precision']:.3f}")
    print(f"Recall: {test_result['Recall']:.3f}")
    print(f"F1: {test_result['F1']:.3f}")

    print("\n=== Test Confusion Matrix ===")
    print("                 Predicted On-Time  Predicted Late")
    print(f"Actual On-Time        {test_result['TN']:>5}              {test_result['FP']:>5}")
    print(f"Actual Late           {test_result['FN']:>5}              {test_result['TP']:>5}")

    print("\nConfusion matrix values:")
    print(f"TN (correctly predicted on-time): {test_result['TN']}")
    print(f"FP (false late warning):          {test_result['FP']}")
    print(f"FN (missed late order):           {test_result['FN']}")
    print(f"TP (correctly detected late):     {test_result['TP']}")

    # Specific mistakes and subgroup check (diagnostics only; nothing is tuned here).
    print_error_analysis(X_test, y_test, test_probabilities, selected_threshold)
    print_subgroup_check(X_test, y_test, test_probabilities, selected_threshold)

    # Save the selected model pipeline.
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)

    print(f"\nSaved winning model -> {ARTIFACT_PATH}")
    print("Training and evaluation completed.")

    return scoreboard


if __name__ == "__main__":
    train_and_save()
