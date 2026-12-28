import numpy as np
import pandas as pd
import pytest

from olistsales.data import haversine_km, read_raw, zip_centroids


def test_haversine_known_distance():
    # São Paulo – Rio de Janeiro kuş uçuşu ~360 km
    d = haversine_km(-23.55, -46.63, -22.90, -43.20)
    assert 340 < d < 380
    assert haversine_km(0, 0, 0, 0) == 0


def test_missing_raw_data_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        read_raw(tmp_path)


def test_zip_centroids_drop_points_outside_brazil(tables):
    c = zip_centroids(tables["geolocation"])
    assert c["lat"].between(-34, 5.5).all()
    assert c.loc["01000", "lat"] == pytest.approx(-23.55, abs=0.05)


def test_orders_one_row_per_order(orders, tables):
    assert orders["order_id"].is_unique
    assert len(orders) == len(tables["orders"])


def test_gmv_equals_items_and_matches_payment(orders):
    d = orders.dropna(subset=["payment_value"])
    assert np.allclose(d["gmv"], d["payment_value"], atol=0.02)


def test_latest_review_wins_for_duplicates(orders):
    assert orders.loc[orders["order_id"] == "o0", "review_score"].iat[0] == 1


def test_delivery_metrics_only_for_delivered(orders):
    assert orders.loc[orders["delivered"] == 0, "delivery_days"].isna().all()
    d = orders[orders["delivered"] == 1]
    assert (d["delivery_days"] > 0).all()
    assert set(d["late"].unique()) <= {0.0, 1.0}
    assert ((d["delay_days"] > 0) == (d["late"] == 1)).all()


def test_category_translation_and_unknown(items):
    assert "Sağlık ve güzellik" in set(items["category"])
    assert "Bilinmiyor" in set(items["category"])


def test_distance_zero_for_same_zip(orders):
    same = orders[orders["customer_zip_code_prefix"] == orders["seller_zip_code_prefix"]]
    assert (same["distance_km"] == 0).all()
    assert pd.api.types.is_float_dtype(orders["distance_km"])
