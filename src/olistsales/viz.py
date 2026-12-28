"""Yayın kalitesinde grafikler: başlık bulguyu söyler, alt başlık yöntemi, altta kaynak notu."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.ticker import FuncFormatter

from .config import BLACK_FRIDAY, FIGURES, STATE_REGION, TILE
from .fmt import tr_num, tr_pct

INK, MUTED, FAINT, GRID = "#16191D", "#6B7280", "#9CA3AF", "#E7E9EE"
BLUE, RED, TEAL, AMBER, VIOLET, SLATE, GREEN = "#2563EB", "#E11D48", "#0D9488", "#F59E0B", "#7C3AED", "#64748B", "#16A34A"
REGION_COLORS = {"Güneydoğu": BLUE, "Güney": TEAL, "Orta-Batı": AMBER, "Kuzeydoğu": RED, "Kuzey": VIOLET}
SOURCE = "Kaynak: Olist Brazilian E-Commerce Public Dataset (Kaggle, CC BY-NC-SA 4.0) · Ocak 2017 – Ağustos 2018, iptal edilmemiş siparişler"
DPI = 200
MONTHS_TR = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
DAYS_TR = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]


def setup_style() -> None:
    fams = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Inter", "Fira Sans", "DejaVu Sans") if f in fams), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": family, "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 10, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.7, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "text.color": INK,
    })


def frame(fig, title: str, subtitle: str, top: float = 0.83, source: str = SOURCE) -> None:
    fig.text(0.045, 0.965, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.045, 0.905, subtitle, fontsize=11, color=MUTED, va="top")
    fig.text(0.045, 0.022, source, fontsize=8.5, color=FAINT, va="bottom")
    fig.subplots_adjust(top=top)


def save(fig, name: str, out: Path = FIGURES) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def tr_axis(ax, axis="both", digits=1):
    f = FuncFormatter(lambda v, _: tr_num(v, digits if abs(v - round(v)) > 1e-9 else 0).replace("-", "−"))
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(f)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(f)


def pct_axis(ax, axis="y", digits=0):
    f = FuncFormatter(lambda v, _: f"%{tr_num(v * 100, digits)}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def money(v: float) -> str:
    if abs(v) >= 1e6:
        return f"R$ {tr_num(v / 1e6, 1)} mn"
    if abs(v) >= 1e3:
        return f"R$ {tr_num(v / 1e3, 0)} bin"
    return f"R$ {tr_num(v, 0)}"


def month_axis(ax, months: pd.Series):
    ticks = [m for m in months if m.month in (1, 4, 7, 10)]
    ax.set_xticks(ticks, [f"{MONTHS_TR[m.month - 1]}\n{m.year}" if m.month == 1 else MONTHS_TR[m.month - 1] for m in ticks])


# ============================================================================ 00 özet
def summary_card(k: dict, tests: dict) -> plt.Figure:
    fig = plt.figure(figsize=(12, 4.6))
    fig.text(0.045, 0.9, "Olist E-Ticaret Satış Analizi", fontsize=24, fontweight="bold", va="top")
    fig.text(0.045, 0.74, f"{tr_num(k['orders'])} sipariş · {tr_num(k['customers'])} müşteri · {tr_num(k['sellers'])} satıcı · "
             f"{money(k['gmv'])} ciro · Brezilya, Ocak 2017 – Ağustos 2018", fontsize=12.5, color=MUTED, va="top")
    h1 = tests["H1"].extra
    tiles = [
        (f"+%{tr_num(k['yoy_jan_aug'] * 100)}", "2018'in ilk 8 ayında\nciro büyümesi (yıllık)"),
        (f"{tr_num(tests['H5'].effect, 1)}×", "Black Friday günü sipariş\nsayısı (olağan cumaya göre)"),
        (f"{tr_num(h1['mean_on_time'], 1)} → {tr_num(h1['mean_late'], 1)}", "Teslimat gecikince\nortalama yorum puanı"),
        (tr_pct(k["repeat_rate"], 1), "İkinci kez alışveriş\nyapan müşteri oranı"),
    ]
    colors = [BLUE, AMBER, RED, TEAL]
    w, gap = 0.215, 0.0133
    for i, (big, small) in enumerate(tiles):
        x = 0.045 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.1), w, 0.46, boxstyle="round,pad=0,rounding_size=0.015",
                                          transform=fig.transFigure, facecolor="#F5F6F8", edgecolor="none"))
        fig.patches.append(mpl.patches.Rectangle((x, 0.1), 0.004, 0.46, transform=fig.transFigure, facecolor=colors[i]))
        fig.text(x + 0.022, 0.49, big, fontsize=27, fontweight="bold", color=colors[i], va="top")
        fig.text(x + 0.022, 0.32, small, fontsize=10, color=MUTED, va="top", linespacing=1.45)
    return fig


# ============================================================================ 01 veri modeli
SCHEMA = {  # ad: (x, y_üst, renk, [(sütun, tür)])
    "customers": (3, 58, TEAL, [("customer_id", "pk"), ("customer_unique_id", ""), ("zip_code_prefix", "fk"), ("city / state", "")]),
    "orders": (25, 58, BLUE, [("order_id", "pk"), ("customer_id", "fk"), ("order_status", ""), ("purchase_timestamp", ""),
                              ("delivered_customer_date", ""), ("estimated_delivery_date", "")]),
    "order_reviews": (3, 36, RED, [("review_id", "pk"), ("order_id", "fk"), ("review_score", ""), ("comment_message", "")]),
    "order_payments": (25, 30, AMBER, [("order_id", "fk"), ("payment_sequential", ""), ("payment_type", ""),
                                       ("installments", ""), ("payment_value", "")]),
    "order_items": (47, 58, VIOLET, [("order_id", "fk"), ("order_item_id", ""), ("product_id", "fk"), ("seller_id", "fk"),
                                     ("price", ""), ("freight_value", "")]),
    "products": (69, 58, SLATE, [("product_id", "pk"), ("category_name", "fk"), ("weight_g", ""), ("length / height / width", "")]),
    "category_translation": (69, 34, SLATE, [("category_name", "pk"), ("category_name_english", "")]),
    "sellers": (47, 30, TEAL, [("seller_id", "pk"), ("zip_code_prefix", "fk"), ("city / state", "")]),
    "geolocation": (3, 20, FAINT, [("zip_code_prefix", ""), ("lat", ""), ("lng", "")]),
}
SCHEMA_LINKS = [("orders", "customer_id", "customers", "customer_id"), ("order_reviews", "order_id", "orders", "order_id"),
                ("order_payments", "order_id", "orders", "order_id"), ("order_items", "order_id", "orders", "order_id"),
                ("order_items", "product_id", "products", "product_id"), ("order_items", "seller_id", "sellers", "seller_id"),
                ("products", "category_name", "category_translation", "category_name"),
                ("customers", "zip_code_prefix", "geolocation", "zip_code_prefix"),
                ("sellers", "zip_code_prefix", "geolocation", "zip_code_prefix")]
BW, HH, RH = 17, 2.3, 1.6


def _y(t, c):
    x, top, _, cols = SCHEMA[t]
    return top - HH - RH * ([n for n, _ in cols].index(c) + 0.5)


def schema_diagram(counts: dict) -> plt.Figure:
    fig = plt.figure(figsize=(16, 9.6))
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.8])
    ax.set_xlim(0, 89)
    ax.set_ylim(4, 60)
    ax.axis("off")
    for name, (x, top, color, cols) in SCHEMA.items():
        h = HH + RH * len(cols)
        ax.add_patch(FancyBboxPatch((x, top - h), BW, h, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor="white", edgecolor=color, lw=1.4, zorder=3))
        ax.add_patch(FancyBboxPatch((x, top - HH), BW, HH, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=color, edgecolor=color, lw=1.4, zorder=4))
        ax.text(x + 0.7, top - HH / 2, name, color="white", fontsize=10.5, fontweight="bold", va="center", zorder=5)
        ax.text(x + BW - 0.7, top - HH / 2, tr_num(counts.get(name, 0)), color="white", fontsize=8.5, va="center",
                ha="right", zorder=5)
        for i, (c, kind) in enumerate(cols):
            y = top - HH - RH * (i + 0.5)
            ax.text(x + 0.7, y, c, fontsize=9, color=INK if kind == "pk" else (color if kind == "fk" else MUTED),
                    fontweight="bold" if kind == "pk" else "normal", style="italic" if kind == "fk" else "normal",
                    va="center", zorder=5)
            if kind:
                ax.text(x + BW - 0.7, y, kind.upper(), fontsize=7.5, color=FAINT, ha="right", va="center", zorder=5)
    for child, cc, parent, pc in SCHEMA_LINKS:
        cx, px = SCHEMA[child][0], SCHEMA[parent][0]
        y1, y2 = _y(child, cc), _y(parent, pc)
        if parent == "geolocation" and child == "sellers":
            x1 = cx + BW / 2
            y1 = SCHEMA[child][1] - HH - RH * len(SCHEMA[child][3])
            x2 = px + BW
            c1, c2 = (x1, y2 - 1), (x2 + 12, y2)
        elif cx == px:
            x1 = x2 = cx
            c1, c2 = (cx - 2.2, y1), (px - 2.2, y2)
        elif px > cx:
            x1, x2 = cx + BW, px
            c1, c2 = ((x1 + x2) / 2, y1), ((x1 + x2) / 2, y2)
        else:
            x1, x2 = cx, px + BW
            c1, c2 = ((x1 + x2) / 2, y1), ((x1 + x2) / 2, y2)
        path = MPath([(x1, y1), c1, c2, (x2, y2)], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ax.add_patch(PathPatch(path, fill=False, edgecolor="#94A3B8", lw=1.1, zorder=1,
                               ls="--" if parent == "geolocation" else "-"))
        ax.plot([x1], [y1], "o", ms=4, color=SLATE, zorder=6)
    ax.text(88, 5.5, "● çok tarafı · kalın: birincil anahtar · italik: yabancı anahtar · kesikli: posta kodu öneki üzerinden "
            "(çoka-çok, koordinatlar medyanla tekilleştirildi)", fontsize=9, color=MUTED, ha="right")
    fig.text(0.03, 0.965, "Veri modeli: 9 tablo, sipariş merkezli yıldız şema", fontsize=19, fontweight="bold", va="top")
    fig.text(0.03, 0.918, "Kutuların sağ üstünde satır sayısı · analiz için hepsi sipariş başına tek satırlık bir tabloda birleştirildi "
             "(validate= ile kontrollü merge)", fontsize=11, color=MUTED, va="top")
    return fig


# ============================================================================ 02 trend
def monthly_trend(m: pd.DataFrame, k: dict) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    x = m["month"]
    colors = [AMBER if d.month == 11 and d.year == 2017 else (BLUE if d.year == 2018 else "#93C5FD") for d in x]
    ax.bar(x, m["gmv"] / 1e6, width=24, color=colors)
    ax.plot(x, m["gmv_ma3"] / 1e6, color=INK, lw=1.6, label="3 aylık hareketli ortalama")
    bf = m[m["month"] == "2017-11-01"].iloc[0]
    ax.text(bf["month"], bf["gmv"] / 1e6 + 0.025, f"Black Friday\n{money(bf['gmv'])}", ha="center", fontsize=9.5,
            color=AMBER, fontweight="semibold")
    ax.text(pd.Timestamp("2017-04-01"), 0.95, "2017", fontsize=13, color="#93C5FD", fontweight="bold", ha="center")
    ax.text(pd.Timestamp("2018-04-15"), 1.3, "2018", fontsize=13, color=BLUE, fontweight="bold", ha="center")
    ax.set_ylabel("Aylık ciro (milyon R$)")
    ax.set_ylim(0, 1.42)
    ax.legend(loc="upper left")
    tr_axis(ax, "y")
    ax.grid(axis="x", visible=False)
    ax2.plot(x, m["aov"], color=TEAL, lw=2.2, marker="o", ms=4)
    ax2.set_ylabel("Ortalama sepet (R$)")
    ax2.set_ylim(130, 185)
    ax2.axhline(m["aov"].mean(), color=FAINT, ls="--", lw=1)
    ax2.text(x.iloc[-1], 133, f"20 aylık ortalama R$ {tr_num(m['aov'].mean(), 0)} (kesikli çizgi)", fontsize=9, color=MUTED, ha="right")
    ax2.grid(axis="x", visible=False)
    month_axis(ax2, x)
    frame(fig, f"Ciro 2018'in ilk 8 ayında %{tr_num(k['yoy_jan_aug'] * 100)} büyüdü; büyümeyi sepet değil sipariş sayısı taşıdı",
          "Aylık brüt satış (ürün + kargo) · ortalama sepet tutarı 20 ay boyunca R$ 145–175 bandında kaldı · 2018'de ciro yatay seyrediyor",
          top=0.84)
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.1)
    return fig


# ============================================================================ 03 Black Friday + zaman
def time_patterns(bfw: pd.DataFrame, heat: pd.DataFrame, ratio: float) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.18})
    bf = pd.Timestamp(BLACK_FRIDAY)
    c = [AMBER if d == bf else (BLUE if d.dayofweek == 4 else "#BFDBFE") for d in bfw["date"]]
    ax.bar(bfw["date"], bfw["orders"], color=c, width=0.8)
    v = bfw.loc[bfw["date"] == bf, "orders"].iat[0]
    ax.text(bf + pd.Timedelta(days=1.2), v * 0.97, f"24 Kasım\n{tr_num(v)} sipariş\n{tr_num(ratio, 1)}× olağan cuma",
            fontsize=9.5, color=AMBER, fontweight="semibold", va="top")
    ax.set_title("Black Friday çevresinde günlük sipariş")
    ax.set_xticks([bf - pd.Timedelta(days=28), bf - pd.Timedelta(days=14), bf, bf + pd.Timedelta(days=14)],
                  ["27 Eki", "10 Kas", "24 Kas", "8 Ara"])
    ax.grid(axis="x", visible=False)
    tr_axis(ax, "y")
    ax.text(0.02, 0.97, "koyu mavi: diğer cumalar", transform=ax.transAxes, fontsize=9, color=MUTED, va="top")
    im = ax2.imshow(heat.to_numpy(), aspect="auto", cmap=LinearSegmentedColormap.from_list("b", ["#F8FAFC", "#93C5FD", BLUE, "#1E3A8A"]))
    ax2.set_yticks(range(7), DAYS_TR, color=INK)
    ax2.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax2.grid(False)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.set_title("Haftalık ritim: gün × saat başına ortalama sipariş")
    cb = fig.colorbar(im, ax=ax2, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, colors=MUTED)
    peak = np.unravel_index(np.argmax(heat.to_numpy()), heat.shape)
    ax2.add_patch(mpl.patches.Rectangle((peak[1] - 0.5, peak[0] - 0.5), 1, 1, fill=False, ec=AMBER, lw=2))
    frame(fig, f"Black Friday: tek günde olağan bir haftalık sipariş ({tr_num(ratio, 1)} kat)",
          "Solda: 24 Kasım 2017 ± 5 hafta · Sağda: siparişler hafta içi 10:00–22:00 arasında yoğunlaşıyor, en sakin gün cumartesi",
          top=0.8)
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.12)
    return fig


# ============================================================================ 04 kategoriler
def categories(cat: pd.DataFrame) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.42})
    top = cat.head(15).iloc[::-1]
    ax.barh(top["category"], top["revenue"] / 1e6, color=BLUE, height=0.65)
    for i, (r, s) in enumerate(zip(top["revenue"], top["share"])):
        ax.text(r / 1e6 + 0.02, i, f"{tr_pct(s, 1)}", va="center", fontsize=9, color=MUTED)
    ax.set_xlabel("Ürün cirosu (milyon R$)")
    ax.set_title("En büyük 15 kategori ve ciro payı")
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="y", visible=False)
    tr_axis(ax, "x")
    n80 = int((cat["cum_share"] < 0.8).sum() + 1)
    ax.text(0.98, 0.02, f"{len(cat)} kategoriden ilk {n80}'i\ncironun %80'i", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9.5, color=BLUE, fontweight="semibold")
    c = cat[(cat["rev_2017"] > 40_000)].copy()
    sizes = 40 + 900 * c["revenue"] / c["revenue"].max()
    col = np.where(c["growth"] > cat.loc[cat["rev_2017"] > 40_000, "growth"].median(), TEAL, SLATE)
    ax2.scatter(c["rev_2018"] / 1e3, c["growth"], s=sizes, c=col, alpha=0.55, lw=0.8, edgecolor="white")
    label = c.nlargest(9, "revenue")
    label = pd.concat([label, c.nlargest(2, "growth"), c.nsmallest(2, "growth")]).drop_duplicates("category")
    xmax = c["rev_2018"].max() / 1e3
    for _, r in label.iterrows():
        right = r["rev_2018"] / 1e3 > xmax * 0.45 and r["category"] != "Ev tekstili"
        off = (22, -4) if r["category"] == "Ev tekstili" else (-10 if right else 8, 8)
        ax2.annotate(r["category"], (r["rev_2018"] / 1e3, r["growth"]), xytext=off,
                     textcoords="offset points", fontsize=8.5, color=INK, ha="right" if right else "left")
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("2018 Ocak–Ağustos cirosu (bin R$, log)")
    ax2.set_ylabel("Büyüme, 2017 aynı döneme göre")
    pct_axis(ax2)
    ax2.set_xticks([50, 100, 200, 400, 800])
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: tr_num(v, 0)))
    ax2.set_xlim(45, xmax * 1.35)
    ax2.set_title("Hangi kategoriler büyüyor?")
    frame(fig, "Satışlar dağınık değil: 74 kategorinin 18'i cironun %80'ini getiriyor",
          "Solda: Ocak 2017 – Ağustos 2018 ürün cirosu (kargo hariç) · Sağda: balon büyüklüğü toplam ciro; yeşil: medyanın üstünde büyüyenler",
          top=0.82)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.12)
    return fig


# ============================================================================ 05 eyalet karo haritası
def _tiles(ax, values: dict, cmap, fmt, title: str, vmin=None, vmax=None):
    v = np.array(list(values.values()))
    vmin = np.nanmin(v) if vmin is None else vmin
    vmax = np.nanmax(v) if vmax is None else vmax
    norm = mpl.colors.Normalize(vmin, vmax)
    for st, (cx, cy) in TILE.items():
        val = values.get(st, np.nan)
        color = cmap(norm(val)) if np.isfinite(val) else "#EEE"
        ax.add_patch(FancyBboxPatch((cx + 0.04, -cy + 0.04), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=color, edgecolor="white", lw=1.5))
        dark = norm(val) > 0.55 if np.isfinite(val) else False
        ax.text(cx + 0.5, -cy + 0.64, st, ha="center", va="center", fontsize=9.5, fontweight="bold",
                color="white" if dark else INK)
        ax.text(cx + 0.5, -cy + 0.3, fmt(val), ha="center", va="center", fontsize=8, color="white" if dark else MUTED)
    ax.set_xlim(-0.1, 8.1)
    ax.set_ylim(-7.1, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, fontweight="semibold")


def state_map(st: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.9), gridspec_kw={"wspace": 0.06})
    s = st.set_index("state")
    _tiles(axes[0], s["share"].to_dict(), LinearSegmentedColormap.from_list("b", ["#EFF6FF", "#60A5FA", "#1E3A8A"]),
           lambda v: tr_pct(v, 1), "Ciro payı", vmin=0, vmax=0.12)
    _tiles(axes[1], s["delivery_median"].to_dict(), LinearSegmentedColormap.from_list("t", ["#F0FDFA", "#5EEAD4", "#115E59"]),
           lambda v: f"{tr_num(v, 0)} gün", "Medyan teslim süresi")
    _tiles(axes[2], s["late"].to_dict(), LinearSegmentedColormap.from_list("r", ["#FFF1F2", "#FDA4AF", "#9F1239"]),
           lambda v: tr_pct(v, 0), "Geç teslim oranı")
    sp = s.loc["SP"]
    frame(fig, f"Satışların %{tr_num(sp['share'] * 100)}'i São Paulo'da; kuzeye gidildikçe teslim süresi {tr_num(sp['delivery_median'], 0)} günden 25 güne çıkıyor",
          "Her kare bir eyalet (yaklaşık coğrafi konum) · Rio de Janeiro (RJ), São Paulo ve Minas Gerais'e göre 2–3 kat sık gecikiyor (bkz. H7)",
          top=0.84)
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.06)
    return fig


# ============================================================================ 06 gecikme → memnuniyet
def delay_satisfaction(g: pd.DataFrame, dist: pd.DataFrame, h1, h2) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    x = np.arange(len(g))
    late = np.array([lbl.endswith("geç") for lbl in g["bin"].astype(str)])
    ax.axvspan(3.5, len(g) - 0.5, color="#FFF1F2", zorder=0)
    ax.text(3.6, 4.85, "vaat edilen tarihten sonra", fontsize=9, color=RED)
    ax.text(3.4, 4.85, "zamanında ", fontsize=9, color=TEAL, ha="right")
    ax.errorbar(x, g["score"], yerr=1.96 * g["se"], color=INK, lw=2.4, marker="o", ms=7, capsize=3,
                mfc="white", mec=INK, mew=2)
    for i, (s, n) in enumerate(zip(g["score"], g["n"])):
        ax.text(i, s - 0.22 if late[i] else s + 0.13, tr_num(s, 2), ha="center", fontsize=9.5, fontweight="bold",
                color=RED if late[i] else TEAL)
        ax.text(i, 0.85, f"n={tr_num(n)}", ha="center", fontsize=7.5, color=FAINT, rotation=0)
    ax.set_xticks(x, [lbl.replace(" gün", "\ngün").replace(" erken", "\nerken").replace(" geç", "\ngeç") for lbl in g["bin"].astype(str)],
                  fontsize=8.5)
    ax.set_ylim(0.7, 5.05)
    ax.set_ylabel("Ortalama yorum puanı (1–5)")
    ax.set_title("Teslim tarihine göre ortalama puan (%95 GA)")
    ax.grid(axis="x", visible=False)
    tr_axis(ax, "y")
    colors = ["#9F1239", "#FB7185", "#CBD5E1", "#5EEAD4", "#0F766E"]
    bottom = np.zeros(len(dist))
    for sc, c in zip([1, 2, 3, 4, 5], colors):
        vals = dist[sc].to_numpy()
        ax2.barh(range(len(dist)), vals, left=bottom, color=c, height=0.72, label=f"{sc}★")
        for i, (b, v) in enumerate(zip(bottom, vals)):
            if v > 0.09:
                ax2.text(b + v / 2, i, tr_pct(v), ha="center", va="center", fontsize=8,
                         color="white" if sc in (1, 5) else INK)
        bottom += vals
    ax2.set_yticks(range(len(dist)), dist.index.astype(str), fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    pct_axis(ax2, "x")
    ax2.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.45, -0.07), fontsize=9, handlelength=1, columnspacing=1)
    ax2.set_title("Puan dağılımı")
    ax2.grid(False)
    frame(fig, f"Gecikme memnuniyetin bir numaralı düşmanı: 1 yıldızlı yorumların payı %{tr_num(dist.iloc[0, 0] * 100)} → %{tr_num(dist.iloc[-2, 0] * 100)}",
          f"Aynı satıcının siparişleri karşılaştırıldığında bile gecikme kötü yorum olasılığını {tr_num(h2.effect * 100, 0)} puan artırıyor "
          f"(satıcı sabit etkili model, H2) · erken teslimat puanı artırmıyor",
          top=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.16)
    return fig


# ============================================================================ 07 gecikmenin anatomisi
def delay_anatomy(stages: pd.DataFrame, o: pd.DataFrame, k: dict) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.25})
    parts = [("handling", "Satıcı: hazırlık ve kargoya teslim", AMBER), ("transit", "Kargo: yolda geçen süre", BLUE)]
    for row, late in enumerate([0.0, 1.0]):
        left = 0
        r = stages.loc[late]
        for key, name, c in parts:
            ax.barh(row, r[key], left=left, color=c, height=0.5, label=name if row == 0 else None)
            small = r[key] < 3
            ax.text(left + r[key] / 2, row + (0.36 if small else 0), f"{tr_num(r[key], 1)} gün", ha="center", va="center",
                    color=c if small else "white", fontsize=10, fontweight="semibold")
            left += r[key]
        ax.plot([r["promised"]] * 2, [row - 0.35, row + 0.35], color=INK, lw=2)
        ax.text(r["promised"], row + 0.42, f"vaat: {tr_num(r['promised'], 0)} gün", ha="center", fontsize=9, color=INK)
    ax.set_yticks([0, 1], ["Zamanında\ngelenler", "Geç\ngelenler"], color=INK)
    ax.set_xlabel("Medyan gün (sipariş anından itibaren)")
    ax.set_ylim(-0.6, 1.75)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncols=2, fontsize=9)
    ax.set_title("Süre nerede kayboluyor?")
    ax.grid(axis="y", visible=False)
    d = o[(o["delivered"] == 1)]
    ax2.hist(d["delivery_days"].clip(upper=60), bins=np.arange(0, 61, 1), color=BLUE, alpha=0.75, label="Gerçekleşen")
    ax2.hist(d["promised_days"].clip(upper=60), bins=np.arange(0, 61, 1), color=FAINT, alpha=0.6, label="Vaat edilen")
    ax2.axvline(k["delivery_median"], color=BLUE, lw=1.5)
    ax2.axvline(k["promised_median"], color=SLATE, lw=1.5)
    ax2.text(k["delivery_median"] + 0.6, ax2.get_ylim()[1] * 0.93, f"medyan\n{tr_num(k['delivery_median'], 0)} gün", color=BLUE, fontsize=9)
    ax2.text(k["promised_median"] + 0.6, ax2.get_ylim()[1] * 0.93, f"medyan\n{tr_num(k['promised_median'], 0)} gün", color=SLATE, fontsize=9)
    ax2.set_xlabel("Gün (60+ en sağda)")
    ax2.set_ylabel("Sipariş")
    ax2.legend(loc="center right")
    ax2.set_title("Vaat edilen ve gerçekleşen teslim süresi")
    ax2.grid(axis="x", visible=False)
    tr_axis(ax2, "y")
    frame(fig, "Geciken siparişlerde sorun satıcıda değil kargoda: yolda geçen süre 7 günden 26 güne çıkıyor",
          f"Satıcının hazırlık süresi 2,1 → 3,5 gün · Olist teslim tarihini temkinli veriyor: siparişlerin medyanı vaatten {tr_num(k['early_median'], 0)} gün önce geliyor",
          top=0.8)
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.14)
    return fig


# ============================================================================ 08 gecikme dalgaları
def late_waves(m: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5.8))
    x = m["month"]
    ax.bar(x, m["late"], width=24, color=[RED if v > 0.1 else "#FDA4AF" for v in m["late"]])
    for xi, v in zip(x, m["late"]):
        if v > 0.1:
            ax.text(xi, v + 0.004, tr_pct(v, 0), ha="center", fontsize=9.5, fontweight="bold", color=RED)
    ax.set_ylabel("Geç teslim oranı")
    pct_axis(ax)
    ax.set_ylim(0, 0.24)
    ax.grid(axis="x", visible=False)
    ax2 = ax.twinx()
    ax2.plot(x, m["review"], color=INK, lw=2.2, marker="o", ms=5, label="Ortalama yorum puanı (sağ eksen)")
    ax2.set_ylim(3.4, 4.6)
    ax2.set_ylabel("Ortalama puan", color=INK)
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    tr_axis(ax2, "y")
    ax2.legend(loc="upper right")
    ax.annotate("Black Friday\nyoğunluğu", xy=(pd.Timestamp("2017-11-01"), 0.125), xytext=(pd.Timestamp("2017-06-01"), 0.205),
                fontsize=9.5, color=MUTED, arrowprops={"arrowstyle": "-", "color": FAINT})
    ax.annotate("Şubat–Mart 2018\ngecikme dalgası", xy=(pd.Timestamp("2018-02-15"), 0.19), xytext=(pd.Timestamp("2017-12-01"), 0.215),
                fontsize=9.5, color=MUTED, arrowprops={"arrowstyle": "-", "color": FAINT})
    month_axis(ax, x)
    r = np.corrcoef(m["late"], m["review"])[0, 1]
    frame(fig, "Gecikme dalgaları puanı aynı ay aşağı çekiyor",
          f"Aylık geç teslim oranı (çubuk) ve ortalama puan (çizgi) · korelasyon r = {tr_num(r, 2).replace('-', '−')} · "
          "gecikmeler sistem geneli, dönemsel şoklarla geliyor",
          top=0.83)
    fig.subplots_adjust(left=0.08, right=0.92, bottom=0.12)
    return fig


# ============================================================================ 09 mesafe
def distance(prof: pd.DataFrame, h4, h7) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"wspace": 0.3})
    x = np.arange(len(prof))
    ax.fill_between(x, prof["q25"], prof["q75"], color=BLUE, alpha=0.15, lw=0, label="çeyrekler arası aralık")
    ax.plot(x, prof["days"], color=BLUE, lw=2.5, marker="o", label="medyan teslim süresi")
    ax.plot(x, prof["promised"], color=SLATE, lw=1.5, ls="--", label="medyan vaat edilen süre")
    labels = [f"{int(b.left) if b.left > 0 else 0}–{int(b.right)}" for b in prof["bin"]]
    ax.set_xticks(x, labels, rotation=30, fontsize=8.5)
    ax.set_xlabel("Satıcı–müşteri mesafesi (km)")
    ax.set_ylabel("Gün")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"Mesafe ×2 → teslim süresi +%{tr_num((2 ** h4.effect - 1) * 100, 0)}")
    ax.grid(axis="x", visible=False)
    ax3 = ax.twinx()
    ax3.plot(x, prof["freight_share"], color=AMBER, lw=1.8, marker="s", ms=4)
    ax3.set_ylim(0, 0.35)
    pct_axis(ax3)
    ax3.grid(False)
    ax3.spines["right"].set_visible(True)
    ax3.text(x[-1], prof["freight_share"].iloc[-1] - 0.035, "kargo payı\n(sağ eksen)", color=AMBER, fontsize=8.5, ha="right")
    near = pd.Series(h7.extra["near_by_state"]).sort_values()
    names = {"PR": "Paraná", "MG": "Minas Gerais", "SC": "Santa Catarina", "ES": "Espírito Santo", "RJ": "Rio de Janeiro"}
    ax2.barh([names.get(s, s) for s in near.index], near.values, color=[RED if s == "RJ" else FAINT for s in near.index], height=0.6)
    for i, v in enumerate(near.values):
        ax2.text(v + 0.003, i, tr_pct(v, 1), va="center", fontsize=9.5, fontweight="bold" if near.index[i] == "RJ" else "normal")
    pct_axis(ax2, "x")
    ax2.set_xlim(0, near.max() * 1.25)
    ax2.set_title("250–1000 km mesafedeki siparişlerde gecikme")
    ax2.tick_params(axis="y", colors=INK)
    ax2.grid(axis="y", visible=False)
    frame(fig, f"Uzaklık süreyi uzatıyor; ama Rio'daki gecikmeyi açıklamıyor (odds {tr_num(h7.effect, 1)}×)",
          "Solda: posta kodu merkezleri arası kuş uçuşu mesafe · Sağda: aynı mesafe bandındaki eyaletler; RJ'nin farkı mesafeyle açıklanmıyor (H7)",
          top=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.2)
    return fig


# ============================================================================ 10 müşteriler
def customers(coh: pd.DataFrame, seg: pd.DataFrame, k: dict) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.35})
    c = coh.loc[: "2018-03-01"]
    mat = c.drop(columns="size").to_numpy()
    ax.imshow(mat, aspect="auto", cmap=LinearSegmentedColormap.from_list("t", ["#F8FAFC", "#5EEAD4", "#115E59"]),
                   vmin=0, vmax=0.008)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, tr_num(mat[i, j] * 100, 1), ha="center", va="center", fontsize=6.8,
                        color="white" if mat[i, j] > 0.0055 else MUTED)
    ax.set_yticks(range(len(c)), [f"{MONTHS_TR[d.month - 1]} {d.year}  ({tr_num(n)})" for d, n in zip(c.index, c["size"])], fontsize=8)
    ax.set_xticks(range(mat.shape[1]), range(1, mat.shape[1] + 1), fontsize=8.5)
    ax.set_xlabel("İlk alışverişten sonraki ay")
    ax.set_title("Kohortların geri dönüş oranı (%)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    s = seg.sort_values("rev_share")
    y = np.arange(len(s))
    ax2.barh(y + 0.18, s["cust_share"], height=0.36, color=FAINT, label="Müşteri payı")
    ax2.barh(y - 0.18, s["rev_share"], height=0.36, color=BLUE, label="Ciro payı")
    for i, (a, b) in enumerate(zip(s["cust_share"], s["rev_share"])):
        ax2.text(a + 0.005, i + 0.18, tr_pct(a), va="center", fontsize=8.5, color=MUTED)
        ax2.text(b + 0.005, i - 0.18, tr_pct(b), va="center", fontsize=8.5, color=BLUE, fontweight="semibold")
    ax2.set_yticks(y, s["segment"], color=INK)
    pct_axis(ax2, "x")
    ax2.set_xlim(0, 0.47)
    ax2.legend(loc="lower right")
    ax2.set_title("RFM segmentleri")
    ax2.grid(axis="y", visible=False)
    frame(fig, f"Her 100 müşteriden {tr_num((1 - k['repeat_rate']) * 100, 0)}'si bir daha gelmiyor: büyüme tamamen yeni müşteriden",
          "Solda: kohortların sonraki aylarda geri dönüş oranı (çoğunlukla %0,5'in altı) · Sağda: yenilik ve harcamaya göre RFM segmentleri",
          top=0.81)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.12)
    return fig


# ============================================================================ 11 satıcılar
def sellers(sel: pd.DataFrame, lor: tuple) -> plt.Figure:
    x, cum, gini = lor
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"wspace": 0.28})
    ax.plot([0, 1], [0, 1], color=FAINT, ls="--", lw=1)
    ax.fill_between(x, cum, x, color=VIOLET, alpha=0.12)
    ax.plot(x, cum, color=VIOLET, lw=2.5)
    i90 = np.searchsorted(x, 0.9)
    ax.plot([0.9, 0.9], [0, cum[i90]], color=VIOLET, lw=1, ls=":")
    ax.annotate(f"en büyük %10 satıcı\ncironun %{tr_num((1 - cum[i90]) * 100)}'i", xy=(0.9, cum[i90]), xytext=(0.42, 0.62),
                fontsize=9.5, color=VIOLET, fontweight="semibold", arrowprops={"arrowstyle": "-", "color": VIOLET})
    ax.text(0.05, 0.9, f"Gini = {tr_num(gini, 2)}", fontsize=12, fontweight="bold", color=VIOLET)
    ax.set_xlabel("Satıcılar (küçükten büyüğe, kümülatif)")
    ax.set_ylabel("Ciro (kümülatif)")
    pct_axis(ax)
    pct_axis(ax, "x")
    ax.set_title("Satıcı cirosunun yoğunlaşması (Lorenz eğrisi)")
    s = sel[sel["delivered"] >= 30].copy()
    s["bin"] = pd.cut(s["late"], [-0.01, 0.02, 0.05, 0.08, 0.12, 0.2, 1])
    g = s.groupby("bin", observed=True).agg(review=("review", "mean"), n=("seller_id", "size"), x=("late", "mean"))
    ax2.scatter(s["late"], s["review"], s=np.clip(s["delivered"] / 4, 8, 180), color=VIOLET, alpha=0.25, lw=0)
    ax2.plot(g["x"], g["review"], color=INK, lw=2.2, marker="o")
    rho = s[["late", "review"]].corr(method="spearman").iat[0, 1]
    ax2.text(0.97, 0.95, f"Spearman ρ = {tr_num(rho, 2).replace('-', '−')}\n{tr_num(len(s))} satıcı (≥30 teslimat)", transform=ax2.transAxes,
             ha="right", va="top", fontsize=10, fontweight="semibold")
    pct_axis(ax2, "x")
    ax2.set_xlim(-0.01, 0.4)
    ax2.set_ylim(2.8, 5)
    tr_axis(ax2, "y")
    ax2.set_xlabel("Satıcının geç teslim oranı")
    ax2.set_ylabel("Satıcının ortalama puanı")
    ax2.set_title("Geciktiren satıcı puan kaybediyor")
    frame(fig, "Pazaryeri birkaç yüz satıcının sırtında: en büyük %10 cironun üçte ikisini yapıyor",
          "Solda: Ocak 2017 – Ağustos 2018 satıcı başına ürün cirosu · Sağda: nokta büyüklüğü teslimat sayısı, siyah çizgi gruplu ortalama",
          top=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.14)
    return fig


# ============================================================================ 12 ödeme
def payments(inst: pd.DataFrame, mix: pd.Series, h6) -> plt.Figure:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.7), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.3})
    ax.vlines(inst["inst"], inst["q25"], inst["q75"], color=AMBER, alpha=0.35, lw=10)
    ax.plot(inst["inst"], inst["basket"], color=AMBER, lw=0, marker="o", ms=9, mfc="white", mew=2.2)
    for i, b in zip(inst["inst"], inst["basket"]):
        ax.text(i + 0.18, b, f"R$ {tr_num(b, 0)}", va="center", fontsize=8.5)
    ax.set_xticks(inst["inst"], [str(i) if i < 10 else "10+" for i in inst["inst"]])
    ax.set_xlabel("Taksit sayısı (kredi kartı)")
    ax.set_ylabel("Sepet tutarı (R$) · nokta medyan, bant çeyrekler")
    ax.set_title(f"Sepet büyüdükçe taksit artıyor (ρ = {tr_num(h6.effect, 2)})")
    ax.grid(axis="x", visible=False)
    ax.set_xlim(0.5, 10.9)
    names = {"credit_card": "Kredi kartı", "boleto": "Boleto (banka fişi)", "voucher": "Hediye çeki", "debit_card": "Banka kartı"}
    m = mix.sort_values()
    ax2.barh([names.get(i, i) for i in m.index], m.values, color=[AMBER if i == "credit_card" else FAINT for i in m.index], height=0.6)
    for i, v in enumerate(m.values):
        ax2.text(v + 0.01, i, tr_pct(v, 1), va="center", fontsize=10, fontweight="semibold")
    pct_axis(ax2, "x")
    ax2.set_xlim(0, 0.95)
    ax2.tick_params(axis="y", colors=INK)
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Ödeme yöntemi (sipariş payı)")
    frame(fig, f"Brezilya taksitle alışveriş yapıyor: kredi kartında tek çekim yalnızca %{tr_num(h6.extra['single_share'] * 100)}",
          "Faizsiz taksit (parcelado sem juros) yaygın · Boleto, kartı olmayan müşteriler için banka fişiyle ödeme · 8 ve 10 taksit kampanya seçenekleri",
          top=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.14)
    return fig


# ============================================================================ 13 model
def risk_model(res: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1, 1.15]})
    colors = [FAINT, BLUE, VIOLET]
    for rep, c in zip(res["reports"], colors):
        short = rep["name"].split(":")[0].replace(" (HistGB)", "")
        fpr, tpr = rep["roc"]
        axes[0].plot(fpr, tpr, color=c, lw=2.2, label=f"{short} · {tr_num(rep['roc_auc'], 3)}")
        rc, pr = rep["pr"]
        axes[1].plot(rc, pr, color=c, lw=2.2, label=f"{short} · {tr_num(rep['pr_auc'], 3)}")
    axes[0].plot([0, 1], [0, 1], color=FAINT, ls="--", lw=1)
    axes[0].set(xlabel="Yanlış pozitif oranı", ylabel="Duyarlılık", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_title("ROC (AUC)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[1].axhline(res["rate_test"], color=FAINT, ls="--", lw=1)
    axes[1].text(0.03, res["rate_test"] - 0.006, f"rastgele: {tr_num(res['rate_test'], 3)}", ha="left", va="top", fontsize=8.5, color=MUTED)
    axes[1].set(xlabel="Duyarlılık", ylabel="Kesinlik", xlim=(0, 1), ylim=(0, 0.4))
    axes[1].set_title("Kesinlik–duyarlılık (AUC)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    tr_axis(axes[0])
    tr_axis(axes[1], "x")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr_num(v, 2)))
    dec = res["deciles"]
    axes[2].bar(dec["decile"].astype(int), dec["late"], color=[RED if d == 10 else "#FDA4AF" for d in dec["decile"].astype(int)])
    axes[2].axhline(res["rate_test"], color=INK, lw=1, ls="--")
    axes[2].text(0.6, res["rate_test"] + 0.003, "ortalama", fontsize=8.5, color=MUTED)
    top = dec["late"].iloc[-1]
    axes[2].text(10, top + 0.003, tr_pct(top, 1), ha="center", fontsize=9.5, fontweight="bold", color=RED)
    axes[2].set_xticks(range(1, 11))
    axes[2].set_xlabel("Risk dilimi (1 = en düşük, 10 = en yüksek)")
    axes[2].set_ylabel("Gerçekleşen gecikme oranı")
    pct_axis(axes[2])
    axes[2].set_title("Risk dilimlerine göre gecikme")
    axes[2].grid(axis="x", visible=False)
    best = [r for r in res["reports"] if r["name"] == res["best"]][0]
    frame(fig, f"Sipariş anında gecikme riski: en riskli %10'luk dilim gecikmelerin %{tr_num(best['recall_top10'] * 100)}'ini yakalıyor",
          f"Eğitim Ocak 2017 – Mart 2018, test Nisan – Temmuz 2018 · en riskli dilimde gecikme ortalamanın {tr_num(best['lift_top10'], 1)} katı · "
          "basit eyalet kuralına göre belirgin kazanç",
          top=0.78)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.14)
    return fig


def region_of(state: str) -> str:
    return STATE_REGION.get(state, "")
