"""Ham Olist tablolarını indirme, doğrulama, temizleme ve analiz tablolarına dönüştürme.

Çıktılar:
  * ``orders``: sipariş başına bir satır (müşteri, tutar, ödeme, teslimat süreleri, yorum puanı, mesafe)
  * ``items``: sipariş kalemi başına bir satır (ürün, kategori, satıcı, fiyat, kargo)
"""
from __future__ import annotations

import hashlib
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CATEGORY_TR, FILES, MIRROR, PROCESSED, RAW_DIR, STATE_REGION

TS_COLS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
           "order_delivered_customer_date", "order_estimated_delivery_date"]


# ----------------------------------------------------------------------------- indirme
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw: Path = RAW_DIR, force: bool = False) -> list[Path]:
    raw.mkdir(parents=True, exist_ok=True)
    out = []
    for name, digest in FILES.items():
        p = raw / name
        if force or not p.exists() or sha256(p) != digest:
            print(f"↓ {name}")
            urllib.request.urlretrieve(MIRROR.format(name=name), p)
        if sha256(p) != digest:
            raise ValueError(f"{name}: SHA-256 uyuşmuyor, dosya bozuk ya da değişmiş")
        out.append(p)
    return out


def read_raw(raw: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    missing = [n for n in FILES if not (raw / n).exists()]
    if missing:
        raise FileNotFoundError(f"Ham veri eksik ({', '.join(missing)}). Önce: python -m olistsales download")
    name = lambda n: n.replace("olist_", "").replace("_dataset.csv", "").replace(".csv", "")  # noqa: E731
    t = {name(n): pd.read_csv(raw / n, dtype={"customer_zip_code_prefix": str, "seller_zip_code_prefix": str,
                                               "geolocation_zip_code_prefix": str}) for n in FILES}
    # pandas sürümleri ve dosyalar arasında zaman çözünürlüğü (ns/us) farklı çıkabildiği için hepsi ns'ye sabitlenir
    ts = lambda s: pd.to_datetime(s, format="mixed").astype("datetime64[ns]")  # noqa: E731
    for c in TS_COLS:
        t["orders"][c] = ts(t["orders"][c])
    t["order_reviews"]["review_creation_date"] = ts(t["order_reviews"]["review_creation_date"])
    t["order_reviews"]["review_answer_timestamp"] = ts(t["order_reviews"]["review_answer_timestamp"])
    return t


# ----------------------------------------------------------------------------- yardımcılar
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def zip_centroids(geo: pd.DataFrame) -> pd.DataFrame:
    """Posta kodu öneki başına medyan koordinat. Brezilya sınırları dışındaki hatalı noktalar atılır."""
    g = geo[geo["geolocation_lat"].between(-34, 5.5) & geo["geolocation_lng"].between(-74, -34)]
    return g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median() \
            .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})


def category_names(products: pd.DataFrame, translation: pd.DataFrame) -> pd.DataFrame:
    p = products.merge(translation, on="product_category_name", how="left", validate="many_to_one")
    en = p["product_category_name_english"].fillna(p["product_category_name"]).fillna("unknown")
    p["category_en"] = en
    p["category"] = en.map(CATEGORY_TR).fillna(en.str.replace("_", " ").str.capitalize())
    p.loc[en == "unknown", "category"] = "Bilinmiyor"
    p["volume_cm3"] = p["product_length_cm"] * p["product_height_cm"] * p["product_width_cm"]
    return p


# ----------------------------------------------------------------------------- dönüşüm
def build_items(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    prod = category_names(t["products"], t["product_category_name_translation"])
    it = (t["order_items"]
          .merge(prod[["product_id", "category", "category_en", "product_weight_g", "volume_cm3", "product_photos_qty"]],
                 on="product_id", how="left", validate="many_to_one")
          .merge(t["sellers"], on="seller_id", how="left", validate="many_to_one"))
    return it


def build_orders(t: dict[str, pd.DataFrame], items: pd.DataFrame) -> pd.DataFrame:
    o = t["orders"].merge(t["customers"], on="customer_id", how="left", validate="one_to_one")

    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "size"), n_sellers=("seller_id", "nunique"), n_products=("product_id", "nunique"),
        price=("price", "sum"), freight=("freight_value", "sum"), weight_g=("product_weight_g", "sum"))
    # Ana kategori ve satıcı: siparişte en yüksek tutarlı kalem
    top = items.sort_values(["order_id", "price"], ascending=[True, False]).drop_duplicates("order_id")
    top = top.set_index("order_id")[["category", "seller_id", "seller_zip_code_prefix", "seller_state"]]
    o = o.merge(agg, on="order_id", how="left").merge(top, on="order_id", how="left")

    pay = t["order_payments"]
    pay_agg = pay.groupby("order_id").agg(payment_value=("payment_value", "sum"), installments=("payment_installments", "max"),
                                          n_payments=("payment_sequential", "size"))
    main_pay = pay.sort_values(["order_id", "payment_value"], ascending=[True, False]).drop_duplicates("order_id") \
                  .set_index("order_id")["payment_type"].rename("payment_type")
    o = o.merge(pay_agg, on="order_id", how="left").merge(main_pay, on="order_id", how="left")

    # Bazı siparişlerin birden çok yorumu var: en son yanıtlanan geçerli sayılır
    rev = t["order_reviews"].sort_values("review_answer_timestamp").drop_duplicates("order_id", keep="last")
    rev = rev.assign(has_comment=rev["review_comment_message"].notna().astype(int))
    o = o.merge(rev[["order_id", "review_score", "review_creation_date", "has_comment"]], on="order_id", how="left")

    cent = zip_centroids(t["geolocation"])
    c = cent.reindex(o["customer_zip_code_prefix"]).to_numpy()
    s = cent.reindex(o["seller_zip_code_prefix"]).to_numpy()
    o["distance_km"] = haversine_km(c[:, 0], c[:, 1], s[:, 0], s[:, 1])

    ts = o["order_purchase_timestamp"]
    o["date"] = ts.dt.normalize()
    o["month"] = ts.dt.to_period("M").dt.to_timestamp()
    o["week"] = ts.dt.to_period("W-SUN").dt.start_time
    o["weekday"] = ts.dt.dayofweek
    o["hour"] = ts.dt.hour
    o["region"] = o["customer_state"].map(STATE_REGION)
    o["same_state"] = (o["customer_state"] == o["seller_state"]).astype("Int64")
    o["gmv"] = o["price"] + o["freight"]
    o["freight_share"] = o["freight"] / o["gmv"]

    delivered = o["order_status"].eq("delivered") & o["order_delivered_customer_date"].notna()
    days = lambda a, b: (o[a] - o[b]).dt.total_seconds() / 86400  # noqa: E731
    o["delivered"] = delivered.astype(int)
    o["delivery_days"] = days("order_delivered_customer_date", "order_purchase_timestamp").where(delivered)
    o["promised_days"] = days("order_estimated_delivery_date", "order_purchase_timestamp")
    o["approval_hours"] = days("order_approved_at", "order_purchase_timestamp") * 24
    o["handling_days"] = days("order_delivered_carrier_date", "order_purchase_timestamp").where(delivered)
    o["transit_days"] = days("order_delivered_customer_date", "order_delivered_carrier_date").where(delivered)
    # Tahmini teslim tarihi gün olarak verildiği için, o günün sonuna kadar gelen sipariş zamanında sayılır
    o["delay_days"] = (o["order_delivered_customer_date"].dt.normalize()
                       - o["order_estimated_delivery_date"].dt.normalize()).dt.days.where(delivered)
    o["late"] = (o["delay_days"] > 0).astype(float).where(delivered)
    o["bad_review"] = (o["review_score"] <= 2).astype(float).where(o["review_score"].notna())
    return o


def clean_report(t: dict[str, pd.DataFrame], orders: pd.DataFrame) -> dict:
    """Veri kalitesi denetimi: README'deki 'veri temizliği' tablosu buradan gelir."""
    o = t["orders"]
    d = orders[orders["delivered"] == 1]
    return {
        "orders": len(o), "customers_unique": int(t["customers"]["customer_unique_id"].nunique()),
        "items": len(t["order_items"]), "reviews": len(t["order_reviews"]), "payments": len(t["order_payments"]),
        "categories": len(t["product_category_name_translation"]), "sellers": len(t["sellers"]), "products": len(t["products"]),
        "status_counts": o["order_status"].value_counts().to_dict(),
        "orders_without_items": int(orders["n_items"].isna().sum()),
        "orders_without_payment": int(orders["payment_value"].isna().sum()),
        "orders_without_review": int(orders["review_score"].isna().sum()),
        "duplicate_reviews": int(t["order_reviews"]["order_id"].duplicated().sum()),
        "products_without_category": int(t["products"]["product_category_name"].isna().sum()),
        "delivered_before_purchase": int((d["delivery_days"] < 0).sum()),
        "delivered_missing_date": int((o["order_status"].eq("delivered") & o["order_delivered_customer_date"].isna()).sum()),
        "missing_distance": int(orders["distance_km"].isna().sum()),
        "payment_mismatch_gt_1brl": int(((orders["payment_value"] - orders["gmv"]).abs() > 1).sum()),
        "geo_rows": len(t["geolocation"]),
        "geo_outside_brazil": int((~(t["geolocation"]["geolocation_lat"].between(-34, 5.5)
                                     & t["geolocation"]["geolocation_lng"].between(-74, -34))).sum()),
    }


def load(raw: Path = RAW_DIR, cache: Path = PROCESSED, refresh: bool = False) -> dict:
    """Tüm analiz tablolarını döndürür; ilk çağrıdan sonra data/processed/ altından önbellekten okur."""
    # Önbellek pandas sürümüne bağlı: farklı sürümün pickle'ı okunamayabilir
    p = cache / f"olist_pandas{pd.__version__.split('.')[0]}.pkl"
    if p.exists() and not refresh:
        with open(p, "rb") as f:
            return pickle.load(f)
    t = read_raw(raw)
    items = build_items(t)
    orders = build_orders(t, items)
    out = {"orders": orders, "items": items.merge(orders[["order_id", "order_status", "date", "month", "customer_unique_id",
                                                          "customer_state", "review_score", "late"]], on="order_id"),
           "quality": clean_report(t, orders)}
    cache.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out
