"""
DeliveryIQ - Batch and Single-Order Prediction

Validates checkout orders with Pydantic, predicts late-delivery
probability, and logs rejected batch rows for operations monitoring.
"""

from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from pipeline import DEFAULT_THRESHOLD, SAFE_FEATURES, add_domain_features


ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"
REJECTED_LOG_PATH = ROOT / "artifacts" / "rejected_orders.csv"


class OrderInput(BaseModel):
    """Validate checkout information before model prediction."""

    distance_km: float = Field(..., gt=0, le=50)
    item_count: int = Field(..., ge=1, le=50)
    estimated_prep_mins: float = Field(..., ge=1, le=120)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


REQUIRED_COLUMNS = list(OrderInput.model_fields.keys())


def format_rejection_reason(err: ValidationError) -> str:
    """Return a short 'field: message' reason for the first validation error."""
    first = err.errors()[0]
    field = ".".join(str(part) for part in first["loc"]) or "order"
    return f"{field}: {first['msg']}"


def score_order(
    raw_order: dict,
    threshold: float = DEFAULT_THRESHOLD,
    model=None,
) -> dict:
    """Validate one order and return its late probability and warning."""

    # Validation happens BEFORE any call to predict_proba.
    valid = OrderInput(**raw_order)

    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)

    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))

    prob_late = float(
        pipe.predict_proba(row_df[SAFE_FEATURES])[0, 1]
    )

    return {
        "prob_late": round(prob_late, 3),
        "warn_late": prob_late >= threshold,
    }


def score_csv(csv_path, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Score valid CSV rows and log invalid rows without stopping the batch."""

    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            "Model artifact not found. Run train.py first."
        )

    pipe = joblib.load(ARTIFACT_PATH)
    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError("The uploaded CSV has no rows.")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "CSV is missing required column(s): " + ", ".join(missing)
        )

    source_file = (
        csv_path.name if hasattr(csv_path, "name") else Path(csv_path).name
    )

    results = []
    rejected_records = []

    for idx, row in df.iterrows():
        raw_order = row.to_dict()

        try:
            scored = score_order(
                raw_order,
                threshold=threshold,
                model=pipe,
            )

            results.append({
                **raw_order,
                **scored,
                "status": "OK",
            })

        except ValidationError as err:
            rejection_reason = format_rejection_reason(err)

            results.append({
                **raw_order,
                "prob_late": None,
                "warn_late": False,
                "status": f"REJECTED: {rejection_reason}",
            })

            # Keep a separate monitoring record for every rejected row.
            rejected_records.append({
                "logged_at": datetime.now(timezone.utc).isoformat(),
                "source_file": source_file,
                "source_row": idx + 2,  # +2: header row + 1-based numbering
                "raw_input": json.dumps(raw_order, default=str),
                "rejection_reason": rejection_reason,
            })

    # Append rejected rows to the log without deleting earlier records.
    if rejected_records:
        REJECTED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        write_header = not REJECTED_LOG_PATH.exists()

        pd.DataFrame(rejected_records).to_csv(
            REJECTED_LOG_PATH,
            mode="a",
            header=write_header,
            index=False,
        )

        print(
            f"\nLogged {len(rejected_records)} rejected row(s) to: "
            f"{REJECTED_LOG_PATH}"
        )

    return pd.DataFrame(results)


if __name__ == "__main__":
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python train.py` first.")

    scored_df = score_csv(
        NEW_ORDERS_PATH,
        threshold=DEFAULT_THRESHOLD,
    )

    print("\n=== Batch Inference Results ===")
    print(scored_df.to_string(index=False))
