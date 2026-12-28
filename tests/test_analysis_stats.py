import numpy as np
import pandas as pd
import pytest

from olistsales import analysis as A
from olistsales import stats as S
from olistsales.model import seller_history


def test_window_excludes_canceled(orders):
    w = A.window(orders)
    assert not w["order_status"].isin(["canceled", "unavailable"]).any()
    assert w["date"].between("2017-01-01", "2018-08-31").all()


def test_kpis_consistent(orders):
    w = A.window(orders)
    k = A.kpis(w)
    assert k["orders"] == len(w)
    assert k["gmv"] == pytest.approx(w["gmv"].sum())
    assert 0 <= k["repeat_rate"] < 1
    assert k["aov"] == pytest.approx(k["gmv"] / k["orders"])


def test_categories_shares_sum_to_one(orders, items):
    it = items.merge(orders[["order_id", "order_status", "date", "month", "review_score", "late"]], on="order_id")
    c = A.categories(it)
    assert c["share"].sum() == pytest.approx(1)
    assert c["cum_share"].is_monotonic_increasing


def test_cohort_rates_are_proportions_and_future_is_blank(orders):
    w = A.window(orders)
    c = A.cohorts(w)
    assert (c["size"] > 0).all()
    vals = c.drop(columns="size").to_numpy().ravel()
    vals = vals[~np.isnan(vals)]
    assert ((vals >= 0) & (vals <= 1)).all()
    assert np.isnan(c.loc[c.index.max()].drop("size")).all()        # son kohortun geleceği henüz gözlenmedi


def test_rfm_every_customer_has_segment(orders):
    r = A.rfm(A.window(orders))
    assert r["segment"].notna().all()
    assert r["customer_unique_id"].is_unique


def test_lorenz_and_gini():
    x, cum, g = A.lorenz(pd.Series([1, 1, 1, 1]))
    assert g == pytest.approx(0, abs=1e-9)
    _, _, g2 = A.lorenz(pd.Series([0, 0, 0, 10]))
    assert g2 > 0.7
    assert cum[0] == 0 and cum[-1] == pytest.approx(1)


def test_holm_adjustment():
    adj = S.holm([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.06)
    assert all(a >= p for a, p in zip(adj, [0.01, 0.04, 0.03]))


def test_cliffs_delta_bounds():
    assert S.cliffs_delta_from_u(0, 10, 10) == -1
    assert S.cliffs_delta_from_u(100, 10, 10) == 1
    assert S.delta_label(0.5) == "büyük"


def test_h1_detects_planted_effect(orders):
    # Sentetik veride geciken siparişlere bilerek düşük puan verildi
    r = S.h1_late_reviews(A.window(orders))
    assert r.effect < -0.5
    assert r.extra["bad_late"] > r.extra["bad_on_time"]


def test_seller_history_uses_only_past(orders):
    """Satıcı geçmişi, mevcut siparişin tahmini teslim tarihinden önce sonuçlanmış siparişlerden gelmeli."""
    h = seller_history(orders).merge(orders[["order_id", "seller_id", "order_purchase_timestamp"]], on="order_id")
    first = h.sort_values("order_purchase_timestamp").groupby("seller_id").head(1)
    assert (first["seller_hist_n"] == 0).all()
    assert h["seller_hist_late"].between(0, 1).all()


def test_delay_response_bins_cover_all(orders):
    g, dist = A.delay_response(A.window(orders))
    assert np.allclose(dist.sum(axis=1), 1)
    assert g["n"].sum() == A.window(orders).query("delivered == 1").review_score.notna().sum()
