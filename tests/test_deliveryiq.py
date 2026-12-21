
"""Unit tests for DeliveryIQ."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

STARTER_DIR = Path(__file__).resolve().parent.parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import predict
import train


def test_train_and_fresh_predict():
    scoreboard = train.train_and_save()

    assert train.ARTIFACT_PATH.exists()
    assert len(scoreboard) == 4

    result = predict.score_order(
        {
            "distance_km": 6.8,
            "item_count": 3,
            "estimated_prep_mins": 11,
            "is_rainy": 1,
            "is_peak_hour": 1,
        },
        threshold=0.35,
    )

    assert 0 <= result["prob_late"] <= 1


def test_invalid_order_rejected():
    with pytest.raises(ValidationError):
        predict.score_order(
            {
                "distance_km": -5,
                "item_count": 2,
                "estimated_prep_mins": 10,
                "is_rainy": 0,
                "is_peak_hour": 0,
            }
        )


def test_valid_boundary_values_accepted():
    order = predict.OrderInput(
        distance_km=50,
        item_count=50,
        estimated_prep_mins=120,
        is_rainy=1,
        is_peak_hour=1,
    )

    assert order.distance_km == 50
    assert order.item_count == 50
    assert order.estimated_prep_mins == 120


def test_batch_csv_scores_valid_rows(tmp_path):
    train.train_and_save()

    csv_file = tmp_path / "valid_orders.csv"
    csv_file.write_text(
        "distance_km,item_count,estimated_prep_mins,is_rainy,is_peak_hour\n"
        "6.5,3,11,0,1\n"
        "8,4,15,1,0\n",
        encoding="utf-8",
    )

    results = predict.score_csv(csv_file)

    assert len(results) == 2
    assert (results["status"] == "OK").all()


def test_batch_csv_logs_rejected_rows(tmp_path, monkeypatch):
    train.train_and_save()

    csv_file = tmp_path / "mixed_orders.csv"
    csv_file.write_text(
        "distance_km,item_count,estimated_prep_mins,is_rainy,is_peak_hour\n"
        "6.5,3,11,0,1\n"
        "-5,2,10,0,0\n",
        encoding="utf-8",
    )

    log_file = tmp_path / "rejected_orders.csv"
    monkeypatch.setattr(predict, "REJECTED_LOG_PATH", log_file)

    results = predict.score_csv(csv_file)

    assert len(results) == 2
    assert (results["status"] == "OK").sum() == 1
    assert results["status"].str.startswith("REJECTED").sum() == 1

    assert log_file.exists()

    logged_rows = pd.read_csv(log_file)

    assert len(logged_rows) == 1
    assert "rejection_reason" in logged_rows.columns
    assert "source_file" in logged_rows.columns
