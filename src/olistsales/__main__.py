"""Komut satırı: python -m olistsales {download,run,summary}"""
from __future__ import annotations

import argparse
import json
import sys

from .config import REPORTS
from .fmt import tr_num, tr_pct


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="olistsales", description="Olist e-ticaret satış, teslimat ve müşteri analizi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="ham Olist CSV'lerini indir ve SHA-256 ile doğrula (~125 MB)")
    d.add_argument("--force", action="store_true")
    r = sub.add_parser("run", help="tüm analiz: KPI'lar, testler, model, grafikler, rapor")
    r.add_argument("--no-figures", action="store_true")
    sub.add_parser("summary", help="son çalıştırmanın özetini yazdır")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        from .data import download
        paths = download(force=a.force)
        print(f"✓ {len(paths)} dosya hazır ve doğrulandı")
    elif a.cmd == "run":
        from .pipeline import run
        run(with_figures=not a.no_figures)
        print(f"✓ rapor: {REPORTS / 'rapor.md'}")
        _summary()
    else:
        _summary()
    return 0


def _summary() -> None:
    p = REPORTS / "results.json"
    if not p.exists():
        print("Önce 'python -m olistsales run' çalıştırın.", file=sys.stderr)
        return
    res = json.loads(p.read_text(encoding="utf-8"))
    k = res["kpis"]
    print(f"\nCiro R$ {tr_num(k['gmv'] / 1e6, 2)} mn · {tr_num(k['orders'])} sipariş · ortalama sepet R$ {tr_num(k['aov'], 0)} · "
          f"yıllık büyüme {tr_pct(k['yoy_jan_aug'], 0)} · geç teslim {tr_pct(k['late_rate'], 1)}")
    for t in res["tests"]:
        print(f"  {t['id']}  {t['effect_name']} = {tr_num(t['effect'], 3):>8}   {t['hypothesis']}")
    best = max(res["model"]["reports"], key=lambda r: r["pr_auc"])
    print(f"  Gecikme risk modeli: PR-AUC {tr_num(best['pr_auc'], 3)}, en riskli %10 kaldıraç {tr_num(best['lift_top10'], 1)}× ({best['name']})")


if __name__ == "__main__":
    raise SystemExit(main())
