"""Tanımlayıcı analizler: KPI'lar, trendler, kategori, coğrafya, teslimat, müşteri ve satıcı."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BLACK_FRIDAY, END, START

VALID = ["delivered", "shipped", "invoiced", "processing", "approved", "created"]   # iptal ve 'unavailable' hariç


def window(orders: pd.DataFrame) -> pd.DataFrame:
    """Analiz penceresi (Ocak 2017 – Ağustos 2018) ve geçerli (iptal edilmemiş) siparişler."""
    o = orders[orders["date"].between(START, END) & orders["order_status"].isin(VALID)]
    return o[o["n_items"].notna()]


# ----------------------------------------------------------------------------- KPI ve trend
def kpis(o: pd.DataFrame) -> dict:
    d = o[o["delivered"] == 1]
    cust = o.groupby("customer_unique_id")["order_id"].nunique()
    h17 = o[o["date"].between("2017-01-01", "2017-08-31")]["gmv"].sum()
    h18 = o[o["date"].between("2018-01-01", "2018-08-31")]["gmv"].sum()
    return {
        "gmv": float(o["gmv"].sum()), "orders": int(len(o)), "customers": int(len(cust)),
        "aov": float(o["gmv"].mean()), "aov_median": float(o["gmv"].median()),
        "items_per_order": float(o["n_items"].mean()), "freight_share": float(o["freight"].sum() / o["gmv"].sum()),
        "repeat_rate": float((cust > 1).mean()), "yoy_jan_aug": float(h18 / h17 - 1),
        "review_mean": float(o["review_score"].mean()), "bad_review_rate": float(o["bad_review"].mean()),
        "late_rate": float(d["late"].mean()), "delivery_median": float(d["delivery_days"].median()),
        "promised_median": float(d["promised_days"].median()),
        "early_median": float(-d["delay_days"].median()),
        "sellers": int(o["seller_id"].nunique()), "states": int(o["customer_state"].nunique()),
    }


def monthly(o: pd.DataFrame) -> pd.DataFrame:
    m = o.groupby("month").agg(orders=("order_id", "size"), gmv=("gmv", "sum"), aov=("gmv", "mean"),
                               customers=("customer_unique_id", "nunique"), review=("review_score", "mean"),
                               late=("late", "mean")).reset_index()
    m["gmv_ma3"] = m["gmv"].rolling(3, min_periods=1).mean()
    m["yoy"] = m["gmv"] / m["gmv"].shift(12) - 1
    return m


def daily(o: pd.DataFrame) -> pd.DataFrame:
    d = o.groupby("date").agg(orders=("order_id", "size"), gmv=("gmv", "sum"))
    d = d.reindex(pd.date_range(START, END, freq="D"), fill_value=0).rename_axis("date").reset_index()
    d["ma28"] = d["orders"].rolling(28, center=True, min_periods=7).median()
    return d


def heatmap_week_hour(o: pd.DataFrame) -> pd.DataFrame:
    weeks = o["date"].dt.to_period("W").nunique()
    return o.pivot_table(index="weekday", columns="hour", values="order_id", aggfunc="count").fillna(0) / weeks


# ----------------------------------------------------------------------------- kategori
def categories(items: pd.DataFrame) -> pd.DataFrame:
    it = items[items["date"].between(START, END) & items["order_status"].isin(VALID)]
    g = it.groupby("category").agg(revenue=("price", "sum"), items=("order_item_id", "size"),
                                   orders=("order_id", "nunique"), price_median=("price", "median"),
                                   freight=("freight_value", "sum"), review=("review_score", "mean"),
                                   late=("late", "mean"))
    a = it[it["date"].between("2017-01-01", "2017-08-31")].groupby("category")["price"].sum()
    b = it[it["date"].between("2018-01-01", "2018-08-31")].groupby("category")["price"].sum()
    g["rev_2017"] = a
    g["rev_2018"] = b
    g["growth"] = b / a - 1
    g["freight_share"] = g["freight"] / (g["freight"] + g["revenue"])
    g = g.sort_values("revenue", ascending=False)
    g["share"] = g["revenue"] / g["revenue"].sum()
    g["cum_share"] = g["share"].cumsum()
    return g.reset_index()


# ----------------------------------------------------------------------------- coğrafya
def states(o: pd.DataFrame) -> pd.DataFrame:
    d = o[o["delivered"] == 1]
    g = o.groupby("customer_state").agg(orders=("order_id", "size"), gmv=("gmv", "sum"), aov=("gmv", "mean"),
                                        freight_share=("freight_share", "mean"), review=("review_score", "mean"))
    g["delivery_median"] = d.groupby("customer_state")["delivery_days"].median()
    g["late"] = d.groupby("customer_state")["late"].mean()
    g["distance_median"] = d.groupby("customer_state")["distance_km"].median()
    g["share"] = g["gmv"] / g["gmv"].sum()
    return g.reset_index().rename(columns={"customer_state": "state"})


# ----------------------------------------------------------------------------- teslimat
DELAY_BINS = [-np.inf, -15, -10, -5, 0, 3, 7, 14, np.inf]
DELAY_LABELS = ["15+ gün erken", "10–15 erken", "5–10 erken", "0–5 erken", "1–3 gün geç", "4–7 geç", "8–14 geç", "15+ geç"]


def delay_response(o: pd.DataFrame) -> pd.DataFrame:
    d = o[(o["delivered"] == 1) & o["review_score"].notna()].copy()
    d["bin"] = pd.cut(d["delay_days"], DELAY_BINS, labels=DELAY_LABELS)
    g = d.groupby("bin", observed=True).agg(n=("order_id", "size"), score=("review_score", "mean"),
                                            bad=("bad_review", "mean"), sd=("review_score", "std"))
    g["se"] = g["sd"] / np.sqrt(g["n"])
    g["bad_se"] = np.sqrt(g["bad"] * (1 - g["bad"]) / g["n"])
    dist = d.groupby(["bin", "review_score"], observed=True).size().unstack(fill_value=0)
    dist = dist.div(dist.sum(axis=1), axis=0)
    return g.reset_index(), dist


def distance_profile(o: pd.DataFrame) -> pd.DataFrame:
    d = o[(o["delivered"] == 1) & o["distance_km"].notna()].copy()
    bins = [0, 50, 100, 250, 500, 1000, 1500, 2000, 3000, 4000]
    d["bin"] = pd.cut(d["distance_km"], bins, include_lowest=True)
    g = d.groupby("bin", observed=True).agg(n=("order_id", "size"), days=("delivery_days", "median"),
                                            q25=("delivery_days", lambda x: x.quantile(0.25)),
                                            q75=("delivery_days", lambda x: x.quantile(0.75)),
                                            freight_share=("freight_share", "median"),
                                            promised=("promised_days", "median"), late=("late", "mean"))
    g["mid"] = [b.mid for b in g.index]
    return g.reset_index()


def delivery_stages(o: pd.DataFrame) -> pd.DataFrame:
    d = o[(o["delivered"] == 1) & (o["handling_days"] >= 0) & (o["transit_days"] >= 0)]
    return d.groupby("late").agg(approval=("approval_hours", lambda x: x.median() / 24),
                                 handling=("handling_days", "median"), transit=("transit_days", "median"),
                                 total=("delivery_days", "median"), promised=("promised_days", "median"))


# ----------------------------------------------------------------------------- müşteri
def cohorts(o: pd.DataFrame, max_age: int = 12) -> pd.DataFrame:
    first = o.groupby("customer_unique_id")["month"].min().rename("cohort")
    x = o[["customer_unique_id", "month"]].drop_duplicates().join(first, on="customer_unique_id")
    x["age"] = (x["month"].dt.year - x["cohort"].dt.year) * 12 + (x["month"].dt.month - x["cohort"].dt.month)
    t = x.pivot_table(index="cohort", columns="age", values="customer_unique_id", aggfunc="nunique").fillna(0)
    size = t[0]
    ret = t.div(size, axis=0).loc[:, 1:max_age]
    # Gözlem penceresini aşan hücreler (henüz gelmemiş aylar) boş bırakılır
    last = o["month"].max()
    for c in ret.index:
        horizon = (last.year - c.year) * 12 + (last.month - c.month)
        ret.loc[c, ret.columns > horizon] = np.nan
    ret.insert(0, "size", size)
    return ret


def rfm(o: pd.DataFrame) -> pd.DataFrame:
    ref = o["date"].max() + pd.Timedelta(days=1)
    g = o.groupby("customer_unique_id").agg(recency=("date", lambda x: (ref - x.max()).days),
                                           frequency=("order_id", "nunique"), monetary=("gmv", "sum"))
    g["R"] = pd.qcut(g["recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    g["M"] = pd.qcut(g["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    g["F"] = np.where(g["frequency"] >= 2, 5, 1)       # %97 tek sipariş: F ikili kullanılır

    def seg(r):
        if r.F == 5 and r.R >= 3:
            return "Sadık"
        if r.F == 5:
            return "Kaybedilmekte olan sadık"
        if r.R >= 4 and r.M >= 4:
            return "Yeni ve değerli"
        if r.R >= 4:
            return "Yeni"
        if r.M >= 4:
            return "Uykudaki değerli"
        if r.R <= 2:
            return "Kayıp"
        return "Ara grup"
    g["segment"] = g.apply(seg, axis=1)
    return g.reset_index()


def segment_summary(r: pd.DataFrame) -> pd.DataFrame:
    s = r.groupby("segment").agg(customers=("customer_unique_id", "size"), revenue=("monetary", "sum"),
                                 recency=("recency", "median"), monetary=("monetary", "median"))
    s["cust_share"] = s["customers"] / s["customers"].sum()
    s["rev_share"] = s["revenue"] / s["revenue"].sum()
    return s.sort_values("revenue", ascending=False).reset_index()


# ----------------------------------------------------------------------------- satıcı
def lorenz(values: pd.Series) -> tuple[np.ndarray, np.ndarray, float]:
    v = np.sort(values.to_numpy(float))
    cum = np.concatenate([[0], np.cumsum(v) / v.sum()])
    x = np.linspace(0, 1, len(cum))
    gini = 1 - 2 * np.trapezoid(cum, x) if hasattr(np, "trapezoid") else 1 - 2 * np.trapz(cum, x)
    return x, cum, float(gini)


def sellers(items: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    it = items[items["date"].between(START, END) & items["order_status"].isin(VALID)]
    g = it.groupby("seller_id").agg(revenue=("price", "sum"), orders=("order_id", "nunique"), state=("seller_state", "first"))
    o = orders[orders["delivered"] == 1].groupby("seller_id").agg(late=("late", "mean"), review=("review_score", "mean"),
                                                                    delivered=("order_id", "size"))
    return g.join(o).reset_index()


# ----------------------------------------------------------------------------- ödeme
def installments(o: pd.DataFrame) -> pd.DataFrame:
    c = o[o["payment_type"] == "credit_card"].copy()
    c["inst"] = c["installments"].clip(1, 10).astype(int)
    return c.groupby("inst").agg(n=("order_id", "size"), basket=("gmv", "median"),
                                 q25=("gmv", lambda x: x.quantile(0.25)), q75=("gmv", lambda x: x.quantile(0.75))).reset_index()


def black_friday_window(o: pd.DataFrame) -> pd.DataFrame:
    bf = pd.Timestamp(BLACK_FRIDAY)
    d = daily(o).set_index("date")
    return d.loc[bf - pd.Timedelta(days=35): bf + pd.Timedelta(days=14)].reset_index()
