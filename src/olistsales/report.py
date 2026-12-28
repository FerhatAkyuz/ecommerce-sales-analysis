"""results.json'dan okunabilir Markdown rapor (reports/rapor.md)."""
from __future__ import annotations

from .config import REPORTS
from .fmt import tr_num, tr_pct


def _p(p: float) -> str:
    return "< 0,001" if p < 0.001 else tr_num(p, 3)


def _money(v: float) -> str:
    return f"R$ {tr_num(v, 0)}"


def write_report(res: dict) -> str:
    k, q = res["kpis"], res["quality"]
    L = ["# Olist E-Ticaret Satış Analizi — Sonuç Raporu", "",
         "> `python -m olistsales run` ile otomatik üretilir. Pencere: Ocak 2017 – Ağustos 2018, iptal edilmemiş siparişler.", "",
         "## 1. Temel göstergeler", "", "| Gösterge | Değer |", "|---|---:|",
         f"| Ciro (ürün + kargo) | {_money(k['gmv'])} |", f"| Sipariş | {tr_num(k['orders'])} |",
         f"| Tekil müşteri | {tr_num(k['customers'])} |", f"| Satıcı | {tr_num(k['sellers'])} |",
         f"| Ortalama sepet / medyan | {_money(k['aov'])} / {_money(k['aov_median'])} |",
         f"| Sipariş başına kalem | {tr_num(k['items_per_order'], 2)} |", f"| Kargonun ciro içindeki payı | {tr_pct(k['freight_share'], 1)} |",
         f"| 2018 Oca–Ağu büyümesi (yıllık) | {tr_pct(k['yoy_jan_aug'], 1)} |", f"| Tekrar alışveriş oranı | {tr_pct(k['repeat_rate'], 2)} |",
         f"| Ortalama yorum puanı | {tr_num(k['review_mean'], 2)} |", f"| Kötü yorum (1–2★) oranı | {tr_pct(k['bad_review_rate'], 1)} |",
         f"| Geç teslim oranı | {tr_pct(k['late_rate'], 1)} |",
         f"| Medyan teslim / vaat edilen süre | {tr_num(k['delivery_median'], 1)} / {tr_num(k['promised_median'], 1)} gün |", "",
         "## 2. Veri kalitesi", "", "| Kontrol | Sonuç |", "|---|---:|"]
    checks = [("Sipariş (ham)", q["orders"]), ("Kalemi olmayan sipariş", q["orders_without_items"]),
              ("Ödemesi olmayan sipariş", q["orders_without_payment"]), ("Yorumu olmayan sipariş", q["orders_without_review"]),
              ("Birden fazla yorumu olan sipariş (son yorum alındı)", q["duplicate_reviews"]),
              ("Kategorisi boş ürün", q["products_without_category"]),
              ("'Teslim edildi' ama teslim tarihi boş", q["delivered_missing_date"]),
              ("Koordinatı bulunamayan sipariş (mesafe yok)", q["missing_distance"]),
              ("Ödeme ile kalem toplamı 1 R$'dan fazla farklı", q["payment_mismatch_gt_1brl"]),
              ("Brezilya dışına düşen konum kaydı (atıldı)", q["geo_outside_brazil"])]
    L += [f"| {a} | {tr_num(b)} |" for a, b in checks]
    L += ["", "## 3. Hipotez testleri", "", "| # | Hipotez | Test | Etki | %95 GA | p (Holm) |", "|---|---|---|---|---|---|"]
    for t in res["tests"]:
        ci = f"{tr_num(t['effect_ci'][0], 3)} – {tr_num(t['effect_ci'][1], 3)}" if t["effect_ci"] else "—"
        L.append(f"| {t['id']} | {t['hypothesis']} | {t['test']} | {t['effect_name']} = {tr_num(t['effect'], 3)} | {ci} | {_p(t['p_holm'])} |")
    L += [""] + [f"**{t['id']}.** {t['interpretation']}\n" for t in res["tests"]]
    m = res["model"]
    L += ["## 4. Gecikme risk modeli", "",
          f"Eğitim {tr_num(m['n_train'])} sipariş (gecikme {tr_pct(m['rate_train'], 1)}), test {tr_num(m['n_test'])} sipariş "
          f"(gecikme {tr_pct(m['rate_test'], 1)}).", "",
          "| Model | ROC-AUC | PR-AUC | Brier | En riskli %10: kesinlik | yakalanan gecikme | kaldıraç |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in m["reports"]:
        b = tr_num(r["brier"], 3) if r.get("brier") is not None else "—"
        L.append(f"| {r['name']} | {tr_num(r['roc_auc'], 3)} | {tr_num(r['pr_auc'], 3)} | {b} | {tr_pct(r['precision_top10'], 1)} | "
                 f"{tr_pct(r['recall_top10'], 1)} | {tr_num(r['lift_top10'], 2)}× |")
    L += ["", "Permütasyon önemi (PR-AUC kaybı):", ""]
    L += [f"- {i['label']}: {tr_num(i['mean'], 4)} ± {tr_num(i['std'], 4)}" for i in m["importance"]]
    L += ["", "## 5. En büyük 15 kategori", "", "| Kategori | Ciro | Pay | Büyüme | Puan | Gecikme |", "|---|---:|---:|---:|---:|---:|"]
    for c in res["categories_top15"]:
        L.append(f"| {c['category']} | {_money(c['revenue'])} | {tr_pct(c['share'], 1)} | {tr_pct(c['growth'], 0)} | "
                 f"{tr_num(c['review'], 2)} | {tr_pct(c['late'], 1)} |")
    text = "\n".join(L) + "\n"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "rapor.md").write_text(text, encoding="utf-8")
    return text
