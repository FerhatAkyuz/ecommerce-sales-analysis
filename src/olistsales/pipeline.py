"""Uçtan uca akış: ham veri → analiz tabloları → istatistik → model → grafikler → rapor."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import model as M
from . import stats as S
from . import viz as V
from .config import FIGURES, REPORTS
from .data import load

SCHEMA_COUNTS_KEYS = {"customers": "customers_unique", "orders": "orders", "order_items": "items", "sellers": "sellers",
                      "products": "products", "geolocation": "geo_rows"}


def compute(data: dict | None = None) -> dict:
    data = data or load()
    o = A.window(data["orders"])
    it = data["items"]
    d = A.daily(o)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tests = S.run_all(o, d)
        model = M.run(o)
    q = data["quality"]
    counts = {k: q[v] for k, v in SCHEMA_COUNTS_KEYS.items()}
    counts["customers"] = q["orders"]            # customers tablosu sipariş başına bir müşteri kimliği taşır
    counts.update({"order_reviews": q["reviews"], "order_payments": q["payments"], "category_translation": q["categories"]})
    sel = A.sellers(it, o)
    return {"orders": o, "items": it, "daily": d, "kpis": A.kpis(o), "monthly": A.monthly(o), "categories": A.categories(it),
            "states": A.states(o), "delay": A.delay_response(o), "distance": A.distance_profile(o),
            "stages": A.delivery_stages(o), "cohorts": A.cohorts(o), "rfm": A.rfm(o), "sellers": sel,
            "lorenz": A.lorenz(sel["revenue"]), "installments": A.installments(o),
            "payment_mix": o["payment_type"].value_counts(normalize=True), "heat": A.heatmap_week_hour(o),
            "bf": A.black_friday_window(o), "tests": tests, "model": model, "quality": q, "counts": counts}


def figures(r: dict, out: Path = FIGURES) -> list[Path]:
    V.setup_style()
    t = {x.id: x for x in r["tests"]}
    g, dist = r["delay"]
    seg = A.segment_summary(r["rfm"])
    jobs = [
        ("00_ozet", lambda: V.summary_card(r["kpis"], t)),
        ("01_veri_modeli", lambda: V.schema_diagram(r["counts"])),
        ("02_aylik_trend", lambda: V.monthly_trend(r["monthly"], r["kpis"])),
        ("03_black_friday_ve_haftalik_ritim", lambda: V.time_patterns(r["bf"], r["heat"], t["H5"].effect)),
        ("04_kategoriler", lambda: V.categories(r["categories"])),
        ("05_eyalet_haritasi", lambda: V.state_map(r["states"])),
        ("06_gecikme_ve_memnuniyet", lambda: V.delay_satisfaction(g, dist, t["H1"], t["H2"])),
        ("07_gecikmenin_anatomisi", lambda: V.delay_anatomy(r["stages"], r["orders"], r["kpis"])),
        ("08_gecikme_dalgalari", lambda: V.late_waves(r["monthly"])),
        ("09_mesafe_ve_rio", lambda: V.distance(r["distance"], t["H4"], t["H7"])),
        ("10_musteriler", lambda: V.customers(r["cohorts"], seg, r["kpis"])),
        ("11_saticilar", lambda: V.sellers(r["sellers"], r["lorenz"])),
        ("12_odeme", lambda: V.payments(r["installments"], r["payment_mix"], t["H6"])),
        ("13_gecikme_risk_modeli", lambda: V.risk_model(r["model"])),
    ]
    return [V.save(fn(), name, out) for name, fn in jobs]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    return o


def results_json(r: dict) -> dict:
    mo = r["model"]
    m = r["monthly"].copy()
    m["month"] = m["month"].dt.strftime("%Y-%m")
    return _clean({
        "kpis": r["kpis"], "quality": r["quality"],
        "monthly": m[["month", "orders", "gmv", "aov", "review", "late"]].to_dict("records"),
        "categories_top15": r["categories"].head(15)[["category", "revenue", "share", "growth", "review", "late"]].to_dict("records"),
        "states": r["states"][["state", "orders", "share", "delivery_median", "late", "review"]].to_dict("records"),
        "delay_response": r["delay"][0][["bin", "n", "score", "bad"]].astype({"bin": str}).to_dict("records"),
        "segments": A.segment_summary(r["rfm"]).to_dict("records"),
        "seller_gini": r["lorenz"][2],
        "tests": [x.to_dict() for x in r["tests"]],
        "model": {"n_train": mo["n_train"], "n_test": mo["n_test"], "rate_train": mo["rate_train"], "rate_test": mo["rate_test"],
                  "best": mo["best"],
                  "reports": [{k: v for k, v in rep.items() if k not in ("roc", "pr", "calibration")} for rep in mo["reports"]],
                  "importance": mo["importance"][["feature", "label", "mean", "std"]].to_dict("records"),
                  "deciles": mo["deciles"].astype({"decile": int}).to_dict("records")},
    })


def run(with_figures: bool = True) -> dict:
    r = compute()
    REPORTS.mkdir(parents=True, exist_ok=True)
    res = results_json(r)
    (REPORTS / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    r["categories"].to_csv(REPORTS / "kategori_ozeti.csv", index=False)
    r["states"].to_csv(REPORTS / "eyalet_ozeti.csv", index=False)
    r["monthly"].to_csv(REPORTS / "aylik_kpi.csv", index=False)
    from .report import write_report
    write_report(res)
    if with_figures:
        figures(r)
    return res
