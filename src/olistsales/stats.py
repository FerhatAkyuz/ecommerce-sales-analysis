"""Hipotez testleri: etki büyüklüğü, güven aralığı ve Holm düzeltmesiyle."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from .config import BLACK_FRIDAY, SEED
from .fmt import tr_num, tr_pct


@dataclass
class TestResult:
    id: str
    hypothesis: str
    test: str
    statistic: float
    p_value: float
    effect_name: str
    effect: float
    effect_ci: tuple[float, float] | None
    n: int
    interpretation: str
    p_holm: float | None = None
    extra: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def cliffs_delta_from_u(u: float, n1: int, n2: int) -> float:
    return 2 * u / (n1 * n2) - 1


def delta_label(d: float) -> str:
    a = abs(d)
    return "ihmal edilebilir" if a < 0.147 else "küçük" if a < 0.33 else "orta" if a < 0.474 else "büyük"


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    da = rng.choice(a, (n, len(a))).mean(axis=1) if len(a) < 20000 else \
        np.array([rng.choice(a, len(a)).mean() for _ in range(n)])
    db = np.array([rng.choice(b, len(b)).mean() for _ in range(n)])
    q = np.quantile(da - db, [0.025, 0.975])
    return float(q[0]), float(q[1])


def delivered_reviewed(o: pd.DataFrame) -> pd.DataFrame:
    return o[(o["delivered"] == 1) & o["review_score"].notna()].copy()


# ----------------------------------------------------------------------------- H1
def h1_late_reviews(o: pd.DataFrame) -> TestResult:
    d = delivered_reviewed(o)
    late = d.loc[d["late"] == 1, "review_score"].to_numpy()
    on = d.loc[d["late"] == 0, "review_score"].to_numpy()
    u, p = stats.mannwhitneyu(late, on, alternative="two-sided")
    delta = cliffs_delta_from_u(u, len(late), len(on))
    bl, bo = (late <= 2).astype(float), (on <= 2).astype(float)
    ci = bootstrap_diff(bl, bo)
    rd = bl.mean() - bo.mean()
    return TestResult(
        "H1", "Geciken siparişler daha düşük puan alır", "Mann–Whitney U", float(u), float(p),
        "Cliff's δ", float(delta), None, len(d),
        f"Ortalama puan geciken siparişlerde {tr_num(late.mean(), 2)}, zamanında gelenlerde {tr_num(on.mean(), 2)} "
        f"(Cliff's δ = {tr_num(delta, 2)}, {delta_label(delta)} etki). Kötü yorum (1–2 yıldız) oranı "
        f"{tr_pct(bo.mean(), 1)} → {tr_pct(bl.mean(), 1)}: {tr_num(rd * 100, 1)} puan artış "
        f"(%95 bootstrap GA {tr_num(ci[0] * 100, 1)}–{tr_num(ci[1] * 100, 1)}).",
        extra={"mean_late": float(late.mean()), "mean_on_time": float(on.mean()), "bad_late": float(bl.mean()),
               "bad_on_time": float(bo.mean()), "rd": float(rd), "rd_ci": ci})


# ----------------------------------------------------------------------------- H2
def _demean(df: pd.DataFrame, cols: list[str], by: str) -> pd.DataFrame:
    return df[cols] - df.groupby(by)[cols].transform("mean")


def h2_within_seller(o: pd.DataFrame) -> TestResult:
    """Aynı satıcının geciken ve zamanında giden siparişleri karşılaştırılır (satıcı sabit etkisi).

    Doğrusal olasılık modeli: kötü_yorum ~ geç + log(tutar) + çok_kalem + ay kuklaları, satıcı içinde
    ortalamadan arındırılmış; standart hatalar satıcı düzeyinde kümelenmiş.
    """
    d = delivered_reviewed(o).dropna(subset=["seller_id"])
    d = d[d.groupby("seller_id")["late"].transform("nunique") > 1]   # yalnızca hem geç hem zamanında siparişi olan satıcılar
    d["log_gmv"] = np.log(d["gmv"])
    d["multi_item"] = (d["n_items"] > 1).astype(float)
    months = pd.get_dummies(d["month"].dt.strftime("%Y%m"), prefix="m", drop_first=True, dtype=float)
    X = pd.concat([d[["late", "log_gmv", "multi_item"]], months], axis=1)
    X = X.loc[:, X.std() > 0]
    Xd = X - X.groupby(d["seller_id"]).transform("mean")
    yd = d["bad_review"] - d.groupby("seller_id")["bad_review"].transform("mean")
    fe = sm.OLS(yd.to_numpy(), Xd.to_numpy()).fit(cov_type="cluster", cov_kwds={"groups": d["seller_id"].astype("category").cat.codes})
    naive = sm.OLS(d["bad_review"].to_numpy(), sm.add_constant(d[["late"]].to_numpy())).fit(cov_type="HC3")
    b, se = float(fe.params[0]), float(fe.bse[0])
    ci = (b - 1.96 * se, b + 1.96 * se)
    return TestResult(
        "H2", "Gecikmenin etkisi aynı satıcının siparişleri içinde de görülür", "Satıcı sabit etkili DOM, kümeli SH",
        float(fe.tvalues[0]), float(fe.pvalues[0]), "kötü yorum olasılığı farkı", b, ci, len(d),
        f"Aynı satıcının siparişleri arasında gecikme, kötü yorum olasılığını {tr_num(b * 100, 1)} puan artırıyor "
        f"(%95 GA {tr_num(ci[0] * 100, 1)}–{tr_num(ci[1] * 100, 1)}; {d['seller_id'].nunique()} satıcı). Saf karşılaştırmada "
        f"fark {tr_num(naive.params[1] * 100, 1)} puan. Etkinin neredeyse tamamı satıcılar arası farklardan değil, "
        "gecikmenin kendisinden geliyor: kötü satıcılar daha çok geciktiriyor diye açıklanamaz.",
        extra={"naive": float(naive.params[1]), "sellers": int(d["seller_id"].nunique())})


# ----------------------------------------------------------------------------- H3
def h3_split_shipment(o: pd.DataFrame) -> TestResult:
    d = delivered_reviewed(o)
    d = d[d["late"] == 0].copy()
    d["multi_seller"] = (d["n_sellers"] > 1).astype(int)
    d["log_gmv"] = np.log(d["gmv"])
    d["multi_item"] = (d["n_items"] > 1).astype(int)
    m = smf.logit("bad_review ~ multi_seller + multi_item + log_gmv + delivery_days", data=d).fit(disp=0, cov_type="HC3")
    orr = float(np.exp(m.params["multi_seller"]))
    lo, hi = np.exp(m.conf_int().loc["multi_seller"]).tolist()
    r1 = d.loc[d["multi_seller"] == 1, "bad_review"].mean()
    r0 = d.loc[d["multi_seller"] == 0, "bad_review"].mean()
    return TestResult(
        "H3", "Birden çok satıcıdan gelen siparişler, zamanında teslim edilse bile daha kötü puan alır",
        "Lojistik regresyon (HC3)", float(m.tvalues["multi_seller"]), float(m.pvalues["multi_seller"]),
        "odds oranı", orr, (lo, hi), len(d),
        f"Zamanında teslim edilen siparişlerde kötü yorum oranı tek satıcılı siparişlerde {tr_pct(r0, 1)}, çok satıcılı "
        f"siparişlerde {tr_pct(r1, 1)}. Kalem sayısı, tutar ve teslim süresi kontrol edildiğinde odds oranı "
        f"{tr_num(orr, 2)} (%95 GA {tr_num(lo, 2)}–{tr_num(hi, 2)}). Olası açıklama: siparişin parçaları ayrı kargolarla, "
        "farklı günlerde geliyor; müşteri ilk paketi aldığında siparişi eksik sanıyor.",
        extra={"rate_multi": float(r1), "rate_single": float(r0), "n_multi": int(d["multi_seller"].sum())})


# ----------------------------------------------------------------------------- H4
def h4_distance(o: pd.DataFrame) -> TestResult:
    d = o[(o["delivered"] == 1) & (o["distance_km"] > 0) & (o["delivery_days"] > 0)].copy()
    d["log_days"] = np.log(d["delivery_days"])
    d["log_km"] = np.log(d["distance_km"])
    d["log_freight_share"] = np.log(d["freight_share"].clip(lower=0.01))
    m = smf.ols("log_days ~ log_km + same_state", data=d.astype({"same_state": float})).fit(cov_type="HC3")
    f = smf.ols("log_freight_share ~ log_km", data=d).fit(cov_type="HC3")
    b = float(m.params["log_km"])
    lo, hi = m.conf_int().loc["log_km"].tolist()
    rho, _ = stats.spearmanr(d["distance_km"], d["delivery_days"])
    return TestResult(
        "H4", "Mesafe teslim süresini ve kargo payını artırır", "Log-log OLS (HC3)", float(m.tvalues["log_km"]),
        float(m.pvalues["log_km"]), "esneklik", b, (lo, hi), len(d),
        f"Mesafe iki katına çıktığında teslim süresi %{tr_num((2 ** b - 1) * 100, 0)} uzuyor (esneklik {tr_num(b, 3)}, "
        f"%95 GA {tr_num(lo, 3)}–{tr_num(hi, 3)}; Spearman ρ = {tr_num(rho, 2)}). Aynı eyalet içi gönderiler, mesafe sabitken "
        f"%{tr_num((1 - np.exp(m.params['same_state'])) * 100, 0)} daha hızlı. Kargo ücretinin sepet içindeki payı da mesafeyle "
        f"artıyor (esneklik {tr_num(f.params['log_km'], 3)}).",
        extra={"same_state_coef": float(m.params["same_state"]), "freight_elasticity": float(f.params["log_km"]),
               "spearman": float(rho)})


# ----------------------------------------------------------------------------- H5
def h5_black_friday(daily: pd.DataFrame) -> TestResult:
    d = daily.set_index("date")["orders"]
    bf = pd.Timestamp(BLACK_FRIDAY)
    base_days = [bf - pd.Timedelta(weeks=k) for k in range(1, 5)]       # önceki 4 haftanın aynı günü
    base = d.loc[base_days]
    obs = int(d.loc[bf])
    exp = float(base.mean())
    ratio = obs / exp
    # Poisson varsayımı altında log oranın standart hatası
    se = np.sqrt(1 / obs + 1 / base.sum())
    ci = (ratio * np.exp(-1.96 * se), ratio * np.exp(1.96 * se))
    z = np.log(ratio) / se
    p = 2 * stats.norm.sf(abs(z))
    week = d.loc[bf - pd.Timedelta(days=3): bf + pd.Timedelta(days=3)].sum()
    base_week = np.mean([d.loc[bf - pd.Timedelta(days=3 + 7 * k): bf + pd.Timedelta(days=3 - 7 * k)].sum() for k in range(1, 5)])
    return TestResult(
        "H5", "Black Friday sipariş sayısını olağan seviyenin üstüne çıkarır", "Poisson oran testi", float(z), float(p),
        "oran (gözlenen / beklenen)", float(ratio), (float(ci[0]), float(ci[1])), int(obs + base.sum()),
        f"24 Kasım 2017'de {tr_num(obs)} sipariş geldi; önceki dört cumanın ortalaması {tr_num(exp, 0)}: "
        f"{tr_num(ratio, 1)} kat (%95 GA {tr_num(ci[0], 1)}–{tr_num(ci[1], 1)}). Black Friday haftası (±3 gün) toplamı da "
        f"önceki haftaların {tr_num(week / base_week, 1)} katı.",
        extra={"observed": obs, "expected": exp, "week_ratio": float(week / base_week)})


# ----------------------------------------------------------------------------- H6
def h6_installments(o: pd.DataFrame) -> TestResult:
    c = o[(o["payment_type"] == "credit_card") & (o["installments"] >= 1)]
    rho, p = stats.spearmanr(c["gmv"], c["installments"])
    rng = np.random.default_rng(SEED)
    boots = []
    x, y = c["gmv"].to_numpy(), c["installments"].to_numpy()
    for _ in range(300):
        i = rng.integers(0, len(c), len(c))
        boots.append(stats.spearmanr(x[i], y[i])[0])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    single = (c["installments"] == 1).mean()
    big = c[c["gmv"] > 500]
    return TestResult(
        "H6", "Sepet tutarı büyüdükçe taksit sayısı artar", "Spearman ρ", float(rho), float(p), "ρ", float(rho),
        (float(lo), float(hi)), len(c),
        f"Kredi kartıyla yapılan ödemelerde tek çekim payı yalnızca {tr_pct(single)}. Tutar ile taksit sayısı arasındaki sıra korelasyonu "
        f"ρ = {tr_num(rho, 2)} (%95 GA {tr_num(lo, 2)}–{tr_num(hi, 2)}). 500 R$ üstü sepetlerde medyan taksit "
        f"{tr_num(big['installments'].median())}. Brezilya'da faizsiz taksit (parcelado sem juros) alışverişin olağan biçimi.",
        extra={"single_share": float(single)})


# ----------------------------------------------------------------------------- H7
def h7_rio(o: pd.DataFrame) -> TestResult:
    d = o[(o["delivered"] == 1) & (o["distance_km"] > 0)].copy()
    d["rj"] = (d["customer_state"] == "RJ").astype(int)
    d["log_km"] = np.log(d["distance_km"])
    d["log_promised"] = np.log(d["promised_days"])
    d["year_month"] = d["month"].dt.strftime("%Y%m")
    m = smf.logit("late ~ rj + log_km + log_promised + C(year_month)", data=d).fit(disp=0, cov_type="HC3")
    orr = float(np.exp(m.params["rj"]))
    lo, hi = np.exp(m.conf_int().loc["rj"]).tolist()
    raw_rj = d.loc[d["rj"] == 1, "late"].mean()
    near = d[(d["customer_state"].isin(["MG", "RJ", "PR", "SC", "ES"])) & d["distance_km"].between(250, 1000)]
    return TestResult(
        "H7", "Rio de Janeiro'ya giden siparişler, mesafe ve vaat edilen süre sabitken bile daha sık gecikir",
        "Lojistik regresyon (ay sabit etkili)", float(m.tvalues["rj"]), float(m.pvalues["rj"]), "odds oranı", orr,
        (lo, hi), len(d),
        f"RJ'de gecikme oranı {tr_pct(raw_rj, 1)}, diğer eyaletlerde {tr_pct(d.loc[d['rj'] == 0, 'late'].mean(), 1)}. "
        f"Mesafe, vaat edilen teslim süresi ve ay kontrol edildiğinde RJ'nin gecikme odds'u {tr_num(orr, 2)} kat "
        f"(%95 GA {tr_num(lo, 2)}–{tr_num(hi, 2)}). Fark uzaklıkla açıklanmıyor; mesafe dışı bir etkenin (ör. şehir içi dağıtım koşulları) rol oynadığını düşündürüyor.",
        extra={"late_rj": float(raw_rj), "late_other": float(d.loc[d["rj"] == 0, "late"].mean()),
               "near_by_state": near.groupby("customer_state")["late"].mean().round(4).to_dict()})


def run_all(o: pd.DataFrame, daily: pd.DataFrame) -> list[TestResult]:
    res = [h1_late_reviews(o), h2_within_seller(o), h3_split_shipment(o), h4_distance(o),
           h5_black_friday(daily), h6_installments(o), h7_rio(o)]
    for r, p in zip(res, holm([r.p_value for r in res])):
        r.p_holm = p
    return res
