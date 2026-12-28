"""Sipariş anında gecikme riski modeli.

Soru: sipariş verildiği anda bilinen bilgilerle, siparişin vaat edilen tarihten sonra teslim edileceğini
önceden tahmin edebilir miyiz? Riskli siparişler için kargo firması değiştirilebilir ya da müşteri önceden
bilgilendirilebilir (H1–H2: gecikme kötü yorumun en büyük nedeni).

Sızıntıya karşı önlemler:
  * Yalnızca sipariş anında bilinen özellikler kullanılır (teslim tarihleri, yorum vb. kullanılmaz).
  * Satıcının geçmiş gecikme oranı, yalnızca tahmini teslim tarihi mevcut siparişten önce dolmuş
    siparişlerden hesaplanır (o tarihte siparişin geç kalıp kalmadığı bellidir).
  * Zaman bazlı ayrım: eğitim Ocak 2017 – Mart 2018, test Nisan – Temmuz 2018.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import SEED

TRAIN = ("2017-01-01", "2018-03-31")
TEST = ("2018-04-01", "2018-07-31")
NUMERIC = ["log_distance", "promised_days", "same_state", "log_price", "log_freight", "log_weight", "n_items",
           "n_sellers", "seller_hist_n", "seller_hist_late", "weekday", "hour"]
# Ay bilerek kullanılmıyor: gecikme dalgaları (Kasım 2017, Şubat–Mart 2018) tek seferlik şoklar; tek yıllık
# veriden öğrenilen "mevsimsellik" geleceğe taşınamaz.
CATEGORICAL = ["customer_state", "seller_state"]
LABELS = {"log_distance": "Mesafe", "promised_days": "Vaat edilen süre", "same_state": "Aynı eyalet",
          "log_price": "Ürün tutarı", "log_freight": "Kargo ücreti", "log_weight": "Ağırlık", "n_items": "Kalem sayısı",
          "n_sellers": "Satıcı sayısı", "seller_hist_n": "Satıcının geçmiş sipariş sayısı",
          "seller_hist_late": "Satıcının geçmiş gecikme oranı", "purchase_month": "Ay", "weekday": "Haftanın günü",
          "hour": "Saat", "customer_state": "Müşteri eyaleti", "seller_state": "Satıcı eyaleti"}


def seller_history(o: pd.DataFrame) -> pd.DataFrame:
    """Her sipariş için satıcının o ana kadar 'sonucu belli olmuş' siparişlerindeki gecikme oranı."""
    ev = o.loc[o["delivered"] == 1, ["seller_id", "order_estimated_delivery_date", "late"]].dropna(subset=["seller_id"])
    ev = ev.sort_values("order_estimated_delivery_date")
    ev["cum_n"] = ev.groupby("seller_id").cumcount() + 1
    ev["cum_late"] = ev.groupby("seller_id")["late"].cumsum()
    q = o[["order_id", "seller_id", "order_purchase_timestamp"]].dropna(subset=["seller_id"]).sort_values("order_purchase_timestamp")
    m = pd.merge_asof(q, ev[["seller_id", "order_estimated_delivery_date", "cum_n", "cum_late"]],
                      left_on="order_purchase_timestamp", right_on="order_estimated_delivery_date", by="seller_id",
                      allow_exact_matches=False)
    m["seller_hist_n"] = m["cum_n"].fillna(0)
    prior = ev["late"].mean()
    # Küçük örneklemleri genel ortalamaya doğru çeken (Bayesçi) düzeltme: 10 sözde gözlem
    m["seller_hist_late"] = (m["cum_late"].fillna(0) + 10 * prior) / (m["seller_hist_n"] + 10)
    return m[["order_id", "seller_hist_n", "seller_hist_late"]]


def features(o: pd.DataFrame) -> pd.DataFrame:
    d = o[(o["delivered"] == 1) & o["distance_km"].notna()].merge(seller_history(o), on="order_id", how="left")
    d["log_distance"] = np.log1p(d["distance_km"])
    d["log_price"] = np.log1p(d["price"])
    d["log_freight"] = np.log1p(d["freight"])
    d["log_weight"] = np.log1p(d["weight_g"].fillna(d["weight_g"].median()))
    d["same_state"] = d["same_state"].astype(float)
    d["purchase_month"] = d["order_purchase_timestamp"].dt.month
    d["target"] = d["late"].astype(int)
    return d


def evaluate(name: str, y: np.ndarray, s: np.ndarray, is_prob: bool = True) -> dict:
    fpr, tpr, _ = roc_curve(y, s)
    pr, rc, _ = precision_recall_curve(y, s)
    k = int(len(s) * 0.1)
    top = np.argsort(-s)[:k]
    out = {"name": name, "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
           "precision_top10": y[top].mean(), "recall_top10": y[top].sum() / y.sum(),
           "lift_top10": y[top].mean() / y.mean(), "roc": (fpr, tpr), "pr": (rc, pr)}
    if is_prob:
        out["brier"] = brier_score_loss(y, s)
        out["calibration"] = calibration_curve(y, s, n_bins=10, strategy="quantile")
    else:
        out["brier"] = None
        out["calibration"] = (np.array([]), np.array([]))
    return out


def run(orders: pd.DataFrame) -> dict:
    d = features(orders)
    tr = d[d["date"].between(*TRAIN)]
    te = d[d["date"].between(*TEST)]
    cols = NUMERIC + CATEGORICAL
    ytr, yte = tr["target"].to_numpy(), te["target"].to_numpy()

    # Referans: müşteri eyaletinin eğitim dönemindeki gecikme oranı (basit kural)
    state_rate = tr.groupby("customer_state")["target"].mean()
    base = te["customer_state"].map(state_rate).fillna(ytr.mean()).to_numpy()

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=20), CATEGORICAL),
                             ("num", StandardScaler(), NUMERIC)])
    logit = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=0.5))]).fit(tr[cols], ytr)
    hgb = Pipeline([("pre", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                                     min_frequency=20), CATEGORICAL)],
                                              remainder="passthrough")),
                    ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                                                           l2_regularization=1.0, early_stopping=True,
                                                           validation_fraction=0.15, random_state=SEED))]).fit(tr[cols], ytr)
    p_logit = logit.predict_proba(te[cols])[:, 1]
    p_hgb = hgb.predict_proba(te[cols])[:, 1]
    reports = [evaluate("Referans: eyaletin geçmiş gecikme oranı", yte, base),
               evaluate("Lojistik regresyon", yte, p_logit),
               evaluate("Gradyan artırma (HistGB)", yte, p_hgb)]
    sample = te.sample(min(len(te), 8000), random_state=SEED)
    best_model = logit if max(reports[1:], key=lambda r: r["pr_auc"])["name"].startswith("Lojistik") else hgb
    imp = permutation_importance(best_model, sample[cols], sample["target"], scoring="average_precision", n_repeats=5,
                                 random_state=SEED, n_jobs=1)
    importance = pd.DataFrame({"feature": cols, "mean": imp.importances_mean, "std": imp.importances_std})
    importance["label"] = importance["feature"].map(LABELS)
    importance = importance.sort_values("mean", ascending=False).reset_index(drop=True)

    # İş etkisi: en riskli %10'a proaktif müdahale edilseydi kaç gecikme önceden yakalanırdı?
    best = max(reports[1:], key=lambda r: r["pr_auc"])
    te = te.assign(risk=p_logit if best["name"].startswith("Lojistik") else p_hgb)
    decile = pd.qcut(te["risk"].rank(method="first"), 10, labels=range(1, 11))
    deciles = te.groupby(decile, observed=True).agg(late=("target", "mean"), n=("target", "size"),
                                                    review=("review_score", "mean")).reset_index(names="decile")
    coefs = pd.Series(logit.named_steps["clf"].coef_[0], index=logit.named_steps["pre"].get_feature_names_out())
    return {"logit_coefs": coefs, "n_train": len(tr), "n_test": len(te), "rate_train": float(ytr.mean()), "rate_test": float(yte.mean()),
            "reports": reports, "importance": importance, "deciles": deciles, "best": best["name"], "test": te}
