"""Gerçek Olist verisiyle yapılan testler: bulgular README'de yazılanlarla tutarlı mı?

Veri indirilmemişse atlanır (`python -m olistsales download`). CI'da ayrı bir işte çalışır.
"""
import warnings

import pytest
from conftest import real_data_available

pytestmark = pytest.mark.skipif(not real_data_available(), reason="gerçek veri yok: python -m olistsales download")


@pytest.fixture(scope="module")
def real():
    from olistsales import analysis as A
    from olistsales.data import load
    d = load()
    return A.window(d["orders"]), d


def test_raw_files_have_expected_shape(real):
    q = real[1]["quality"]
    assert q["orders"] == 99_441
    assert q["items"] == 112_650
    assert q["customers_unique"] == 96_096


def test_headline_kpis(real):
    from olistsales import analysis as A
    k = A.kpis(real[0])
    assert 1.3 < k["yoy_jan_aug"] < 1.5
    assert 0.02 < k["repeat_rate"] < 0.04
    assert 0.05 < k["late_rate"] < 0.09


def test_hypotheses_hold(real):
    from olistsales import analysis as A
    from olistsales import stats as S
    o = real[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = {r.id: r for r in S.run_all(o, A.daily(o))}
    assert res["H1"].effect < -0.5                              # büyük etki
    assert res["H2"].effect_ci[0] > 0.4                         # satıcı içinde de ≥ 40 puan
    assert res["H3"].effect_ci[0] > 2
    assert 0.15 < res["H4"].effect < 0.25
    assert res["H5"].effect_ci[0] > 5
    assert res["H7"].effect_ci[0] > 2
    assert all(r.p_holm < 0.001 for r in res.values())


def test_risk_model_beats_state_rule(real):
    from olistsales import model as M
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = M.run(real[0])
    base, *models = r["reports"]
    assert max(m["pr_auc"] for m in models) > 1.5 * base["pr_auc"]
    assert max(m["lift_top10"] for m in models) > 2.5
