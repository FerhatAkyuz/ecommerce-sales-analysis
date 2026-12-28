"""Testler için Olist şemasıyla birebir aynı, küçük sentetik ham veri.

Gerçek veri (~125 MB) repoda olmadığı için birim testleri bu sahte tablolarla çalışır; gerçek veriyle
yapılan testler `tests/test_real_data.py` içinde ve veri indirilmemişse atlanır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olistsales.config import FILES, RAW_DIR
from olistsales.data import build_items, build_orders, read_raw

STATES = {"SP": (-23.55, -46.63, "01000"), "RJ": (-22.90, -43.20, "20000"), "MG": (-19.92, -43.94, "30000"),
          "BA": (-12.97, -38.50, "40000"), "RS": (-30.03, -51.23, "90000")}


def make_raw(path, n_orders: int = 600, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    st = list(STATES)
    geo = pd.DataFrame([{"geolocation_zip_code_prefix": z, "geolocation_lat": la + rng.normal(0, .01),
                         "geolocation_lng": lo + rng.normal(0, .01), "geolocation_city": "x", "geolocation_state": s}
                        for s, (la, lo, z) in STATES.items() for _ in range(3)])
    geo.loc[len(geo)] = ["01000", 40.0, 10.0, "hata", "SP"]            # Brezilya dışı hatalı nokta
    sellers = pd.DataFrame({"seller_id": [f"s{i}" for i in range(12)],
                            "seller_zip_code_prefix": [STATES[st[i % 5]][2] for i in range(12)],
                            "seller_city": "x", "seller_state": [st[i % 5] for i in range(12)]})
    products = pd.DataFrame({"product_id": [f"p{i}" for i in range(40)],
                             "product_category_name": [["beleza_saude", "esporte_lazer", "informatica_acessorios", None][i % 4] for i in range(40)],
                             "product_name_lenght": 40.0, "product_description_lenght": 300.0, "product_photos_qty": 1.0,
                             "product_weight_g": rng.integers(100, 5000, 40).astype(float), "product_length_cm": 20.0,
                             "product_height_cm": 10.0, "product_width_cm": 15.0})
    trans = pd.DataFrame({"product_category_name": ["beleza_saude", "esporte_lazer", "informatica_acessorios"],
                          "product_category_name_english": ["health_beauty", "sports_leisure", "computers_accessories"]})
    purchase = pd.Timestamp("2017-01-02") + pd.to_timedelta(rng.uniform(0, 600, n_orders), unit="D")
    cust_state = rng.choice(st, n_orders)
    unique = [f"u{i}" for i in rng.integers(0, int(n_orders * 0.9), n_orders)]
    customers = pd.DataFrame({"customer_id": [f"c{i}" for i in range(n_orders)], "customer_unique_id": unique,
                              "customer_zip_code_prefix": [STATES[s][2] for s in cust_state], "customer_city": "x",
                              "customer_state": cust_state})
    promised = rng.integers(10, 30, n_orders)
    actual = rng.gamma(4, 3, n_orders)
    status = np.where(rng.random(n_orders) < 0.95, "delivered", "canceled")
    delivered = purchase + pd.to_timedelta(actual, unit="D")
    orders = pd.DataFrame({"order_id": [f"o{i}" for i in range(n_orders)], "customer_id": customers["customer_id"],
                           "order_status": status, "order_purchase_timestamp": purchase,
                           "order_approved_at": purchase + pd.Timedelta(hours=1),
                           "order_delivered_carrier_date": purchase + pd.Timedelta(days=2),
                           "order_delivered_customer_date": pd.Series(delivered).where(status == "delivered"),
                           "order_estimated_delivery_date": (purchase + pd.to_timedelta(promised, unit="D")).normalize()})
    rows = []
    for i in range(n_orders):
        for j in range(1 + int(rng.random() < 0.12)):
            rows.append({"order_id": f"o{i}", "order_item_id": j + 1, "product_id": f"p{rng.integers(0, 40)}",
                         "seller_id": f"s{rng.integers(0, 12)}", "shipping_limit_date": purchase[i],
                         "price": round(float(rng.lognormal(4.3, 0.8)), 2), "freight_value": round(float(rng.uniform(8, 40)), 2)})
    items = pd.DataFrame(rows)
    tot = items.groupby("order_id")[["price", "freight_value"]].sum().sum(axis=1)
    payments = pd.DataFrame({"order_id": tot.index, "payment_sequential": 1,
                             "payment_type": rng.choice(["credit_card", "boleto"], len(tot), p=[0.8, 0.2]),
                             "payment_installments": rng.integers(1, 10, len(tot)), "payment_value": tot.values})
    late = pd.Series(delivered).dt.normalize().to_numpy() > orders["order_estimated_delivery_date"].to_numpy()
    score = np.where(late, rng.choice([1, 2, 3], n_orders), rng.choice([4, 5, 5, 3], n_orders))
    reviews = pd.DataFrame({"review_id": [f"r{i}" for i in range(n_orders)], "order_id": orders["order_id"],
                            "review_score": score, "review_comment_title": None, "review_comment_message": None,
                            "review_creation_date": purchase + pd.Timedelta(days=20),
                            "review_answer_timestamp": purchase + pd.Timedelta(days=21)})
    reviews.loc[len(reviews)] = ["rdup", "o0", 1, None, None, purchase[0] + pd.Timedelta(days=30),
                                 purchase[0] + pd.Timedelta(days=31)]   # yinelenen yorum: sonuncusu geçerli olmalı
    tables = {"customers": customers, "geolocation": geo, "order_items": items, "order_payments": payments,
              "order_reviews": reviews, "orders": orders, "products": products, "sellers": sellers,
              "product_category_name_translation": trans}
    for name in FILES:
        key = name.replace("olist_", "").replace("_dataset.csv", "").replace(".csv", "")
        tables[key].to_csv(path / name, index=False)


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    p = tmp_path_factory.mktemp("raw")
    make_raw(p)
    return p


@pytest.fixture(scope="session")
def tables(raw_dir):
    return read_raw(raw_dir)


@pytest.fixture(scope="session")
def items(tables):
    return build_items(tables)


@pytest.fixture(scope="session")
def orders(tables, items):
    return build_orders(tables, items)


def real_data_available() -> bool:
    return all((RAW_DIR / n).exists() for n in FILES)
