
"""
DeliveryIQ - Streamlit Late-Delivery Warning App

Features:
1. Single-order prediction
2. Batch CSV upload and prediction
3. Rejected-row reporting and logging
4. Prediction results download
5. Model Card display
"""

from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import pandas as pd
import streamlit as st

from pydantic import ValidationError
from predict import (
    ARTIFACT_PATH,
    REJECTED_LOG_PATH,
    score_order,
    DEFAULT_THRESHOLD,
)


ROOT = Path(__file__).resolve().parent
MODEL_CARD_PATH = ROOT / "MODEL_CARD.md"

REQUIRED_COLUMNS = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="DeliveryIQ",
    page_icon="��",
    layout="wide",
)

st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")

st.caption(
    "Predict late-delivery risk using checkout-time information. "
    "This is a decision-support warning, not a guaranteed delivery estimate."
)


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

if not ARTIFACT_PATH.exists():
    st.error(
        "Model artifact not found. Run python train.py before starting the app."
    )
    st.stop()


@st.cache_resource
def load_model():
    """Load the saved model pipeline once."""
    return joblib.load(ARTIFACT_PATH)


try:
    model = load_model()
except Exception as err:
    st.error(f"Could not load model: {err}")
    st.stop()


# --------------------------------------------------
# Prediction threshold
# --------------------------------------------------

st.divider()

threshold = st.slider(
    "Warning probability cutoff",
    min_value=0.10,
    max_value=0.90,
    value=DEFAULT_THRESHOLD,
    step=0.05,
    help="Selected using validation-set threshold analysis.",
)


# --------------------------------------------------
# Single-order prediction
# --------------------------------------------------

st.header("1. Single Order Prediction")

st.write(
    "Enter checkout information to estimate late-delivery risk."
)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    distance_km = st.number_input(
        "Distance (km)",
        min_value=0.5,
        max_value=30.0,
        value=6.5,
        step=0.5,
    )

with col2:
    item_count = st.number_input(
        "Number of items",
        min_value=1,
        max_value=20,
        value=3,
        step=1,
    )

with col3:
    estimated_prep_mins = st.number_input(
        "Estimated prep (min)",
        min_value=2,
        max_value=60,
        value=11,
        step=1,
    )

with col4:
    is_rainy = st.selectbox(
        "Rainy weather?",
        [0, 1],
    )

with col5:
    is_peak_hour = st.selectbox(
        "Peak hour?",
        [0, 1],
    )


if st.button("Predict Single Order", type="primary"):

    try:
        result = score_order(
            {
                "distance_km": distance_km,
                "item_count": item_count,
                "estimated_prep_mins": estimated_prep_mins,
                "is_rainy": is_rainy,
                "is_peak_hour": is_peak_hour,
            },
            threshold=threshold,
            model=model,
        )

        metric1, metric2 = st.columns(2)

        metric1.metric(
            "Predicted Late Probability",
            f"{result['prob_late']:.1%}",
        )

        if result["warn_late"]:

            metric2.metric(
                "Decision",
                "HIGH LATE RISK",
            )

            st.warning(
                "This order has a high predicted late-delivery risk."
            )

        else:

            metric2.metric(
                "Decision",
                "NO WARNING",
            )

            st.success(
                "The predicted late-delivery probability is below the cutoff."
            )

    except Exception as err:
        st.error(f"Could not score this order: {err}")


# --------------------------------------------------
# Batch CSV prediction
# --------------------------------------------------

st.divider()

st.header("2. Batch CSV Prediction")

st.write(
    "Upload a CSV containing multiple checkout orders. "
    "The app will score valid rows and identify rejected rows."
)

st.caption(
    "Required columns: distance_km, item_count, "
    "estimated_prep_mins, is_rainy, is_peak_hour."
)

uploaded_file = st.file_uploader(
    "Upload orders CSV",
    type=["csv"],
    help="Upload a CSV with the five required checkout feature columns.",
)


if uploaded_file is not None:

    if st.button("Score Uploaded CSV", type="primary"):

        try:
            uploaded_file.seek(0)
            input_df = pd.read_csv(uploaded_file)

            missing_columns = [
                col for col in REQUIRED_COLUMNS
                if col not in input_df.columns
            ]

            if missing_columns:
                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )
                st.stop()

            if input_df.empty:
                st.error("The uploaded CSV contains no data rows.")
                st.stop()

            results = []
            rejected_records = []

            # Score each row and collect rejected rows for logging.
            for idx, row in input_df.iterrows():

                raw_order = {
                    col: row[col]
                    for col in REQUIRED_COLUMNS
                }

                try:
                    prediction = score_order(
                        raw_order,
                        threshold=threshold,
                        model=model,
                    )

                    results.append({
                        **row.to_dict(),
                        **prediction,
                        "status": "OK",
                    })

                except (ValidationError, ValueError, TypeError) as err:

                    if isinstance(err, ValidationError):
                        rejection_reason = err.errors()[0]["msg"]
                    else:
                        rejection_reason = str(err)

                    results.append({
                        **row.to_dict(),
                        "prob_late": None,
                        "warn_late": False,
                        "status": f"REJECTED: {rejection_reason}",
                    })

                    rejected_records.append({
                        "logged_at": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "source_file": uploaded_file.name,
                        "source_row": idx + 2,
                        "raw_input": json.dumps(
                            raw_order,
                            default=str,
                        ),
                        "rejection_reason": rejection_reason,
                    })

            batch_results = pd.DataFrame(results)

            # Log rejected rows to the same file used by predict.py.
            if rejected_records:

                try:
                    REJECTED_LOG_PATH.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    rejected_df = pd.DataFrame(rejected_records)

                    rejected_df.to_csv(
                        REJECTED_LOG_PATH,
                        mode="a",
                        header=not REJECTED_LOG_PATH.exists(),
                        index=False,
                    )

                    st.info(
                        f"{len(rejected_records)} rejected row(s) "
                        f"logged to {REJECTED_LOG_PATH}"
                    )

                except OSError as log_error:
                    st.warning(
                        "Predictions completed, but rejected rows "
                        f"could not be saved to the log: {log_error}"
                    )

            # Summary metrics.
            valid_mask = batch_results["status"] == "OK"
            rejected_mask = ~valid_mask

            valid_count = int(valid_mask.sum())
            rejected_count = int(rejected_mask.sum())

            warning_count = int(
                batch_results.loc[
                    valid_mask, "warn_late"
                ].sum()
            )

            total_count = len(batch_results)

            st.success("Batch prediction completed!")

            m1, m2, m3, m4 = st.columns(4)

            m1.metric("Total Orders", total_count)
            m2.metric("Successfully Scored", valid_count)
            m3.metric("Rejected Orders", rejected_count)
            m4.metric("Late Warnings", warning_count)

            # Complete results.
            st.subheader("Batch Prediction Results")

            st.dataframe(
                batch_results,
                width="stretch",
                hide_index=True,
            )

            # Rejected rows.
            if rejected_count > 0:

                st.warning(
                    f"{rejected_count} invalid row(s) were rejected."
                )

                st.subheader("Rejected Orders")

                st.dataframe(
                    batch_results.loc[rejected_mask],
                    width="stretch",
                    hide_index=True,
                )

            else:

                st.success(
                    "All uploaded orders passed validation."
                )

            # Download results.
            csv_output = batch_results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction Results",
                data=csv_output,
                file_name="deliveryiq_predictions.csv",
                mime="text/csv",
            )

        except Exception as err:
            st.error(f"Batch processing failed: {err}")


# --------------------------------------------------
# Model Card
# --------------------------------------------------

st.divider()

st.header("3. Model Card")

if MODEL_CARD_PATH.exists():

    with st.expander(
        "View Model Card and Model Limitations"
    ):

        model_card_text = MODEL_CARD_PATH.read_text(
            encoding="utf-8"
        )

        st.markdown(model_card_text)

else:
    st.warning(
        "MODEL_CARD.md was not found. "
        "Please create the Model Card in the project folder."
    )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "DeliveryIQ | QuickBite | Educational ML project | "
    "Predictions should be reviewed before operational decisions."
)
