# Olist E-Ticaret Satış Analizi — Sonuç Raporu

> `python -m olistsales run` ile otomatik üretilir. Pencere: Ocak 2017 – Ağustos 2018, iptal edilmemiş siparişler.

## 1. Temel göstergeler

| Gösterge | Değer |
|---|---:|
| Ciro (ürün + kargo) | R$ 15.683.707 |
| Sipariş | 97.905 |
| Tekil müşteri | 94.703 |
| Satıcı | 3.020 |
| Ortalama sepet / medyan | R$ 160 / R$ 105 |
| Sipariş başına kalem | 1,14 |
| Kargonun ciro içindeki payı | %14,2 |
| 2018 Oca–Ağu büyümesi (yıllık) | %140,4 |
| Tekrar alışveriş oranı | %3,03 |
| Ortalama yorum puanı | 4,12 |
| Kötü yorum (1–2★) oranı | %13,8 |
| Geç teslim oranı | %6,8 |
| Medyan teslim / vaat edilen süre | 10,2 / 23,2 gün |

## 2. Veri kalitesi

| Kontrol | Sonuç |
|---|---:|
| Sipariş (ham) | 99.441 |
| Kalemi olmayan sipariş | 775 |
| Ödemesi olmayan sipariş | 1 |
| Yorumu olmayan sipariş | 768 |
| Birden fazla yorumu olan sipariş (son yorum alındı) | 551 |
| Kategorisi boş ürün | 610 |
| 'Teslim edildi' ama teslim tarihi boş | 8 |
| Koordinatı bulunamayan sipariş (mesafe yok) | 1.265 |
| Ödeme ile kalem toplamı 1 R$'dan fazla farklı | 249 |
| Brezilya dışına düşen konum kaydı (atıldı) | 42 |

## 3. Hipotez testleri

| # | Hipotez | Test | Etki | %95 GA | p (Holm) |
|---|---|---|---|---|---|
| H1 | Geciken siparişler daha düşük puan alır | Mann–Whitney U | Cliff's δ = -0,638 | — | < 0,001 |
| H2 | Gecikmenin etkisi aynı satıcının siparişleri içinde de görülür | Satıcı sabit etkili DOM, kümeli SH | kötü yorum olasılığı farkı = 0,520 | 0,506 – 0,534 | < 0,001 |
| H3 | Birden çok satıcıdan gelen siparişler, zamanında teslim edilse bile daha kötü puan alır | Lojistik regresyon (HC3) | odds oranı = 3,663 | 3,230 – 4,154 | < 0,001 |
| H4 | Mesafe teslim süresini ve kargo payını artırır | Log-log OLS (HC3) | esneklik = 0,206 | 0,202 – 0,210 | < 0,001 |
| H5 | Black Friday sipariş sayısını olağan seviyenin üstüne çıkarır | Poisson oran testi | oran (gözlenen / beklenen) = 7,510 | 6,814 – 8,279 | < 0,001 |
| H6 | Sepet tutarı büyüdükçe taksit sayısı artar | Spearman ρ | ρ = 0,460 | 0,454 – 0,466 | < 0,001 |
| H7 | Rio de Janeiro'ya giden siparişler, mesafe ve vaat edilen süre sabitken bile daha sık gecikir | Lojistik regresyon (ay sabit etkili) | odds oranı = 2,647 | 2,482 – 2,822 | < 0,001 |

**H1.** Ortalama puan geciken siparişlerde 2,27, zamanında gelenlerde 4,29 (Cliff's δ = -0,64, büyük etki). Kötü yorum (1–2 yıldız) oranı %9,2 → %62,4: 53,2 puan artış (%95 bootstrap GA 51,9–54,4).

**H2.** Aynı satıcının siparişleri arasında gecikme, kötü yorum olasılığını 52,0 puan artırıyor (%95 GA 50,6–53,4; 1201 satıcı). Saf karşılaştırmada fark 53,0 puan. Etkinin neredeyse tamamı satıcılar arası farklardan değil, gecikmenin kendisinden geliyor: kötü satıcılar daha çok geciktiriyor diye açıklanamaz.

**H3.** Zamanında teslim edilen siparişlerde kötü yorum oranı tek satıcılı siparişlerde %8,7, çok satıcılı siparişlerde %46,9. Kalem sayısı, tutar ve teslim süresi kontrol edildiğinde odds oranı 3,66 (%95 GA 3,23–4,15). Olası açıklama: siparişin parçaları ayrı kargolarla, farklı günlerde geliyor; müşteri ilk paketi aldığında siparişi eksik sanıyor.

**H4.** Mesafe iki katına çıktığında teslim süresi %15 uzuyor (esneklik 0,206, %95 GA 0,202–0,210; Spearman ρ = 0,54). Aynı eyalet içi gönderiler, mesafe sabitken %23 daha hızlı. Kargo ücretinin sepet içindeki payı da mesafeyle artıyor (esneklik 0,094).

**H5.** 24 Kasım 2017'de 1.166 sipariş geldi; önceki dört cumanın ortalaması 155: 7,5 kat (%95 GA 6,8–8,3). Black Friday haftası (±3 gün) toplamı da önceki haftaların 2,8 katı.

**H6.** Kredi kartıyla yapılan ödemelerde tek çekim payı yalnızca %32. Tutar ile taksit sayısı arasındaki sıra korelasyonu ρ = 0,46 (%95 GA 0,45–0,47). 500 R$ üstü sepetlerde medyan taksit 8. Brezilya'da faizsiz taksit (parcelado sem juros) alışverişin olağan biçimi.

**H7.** RJ'de gecikme oranı %12,1, diğer eyaletlerde %6,0. Mesafe, vaat edilen teslim süresi ve ay kontrol edildiğinde RJ'nin gecikme odds'u 2,65 kat (%95 GA 2,48–2,82). Fark uzaklıkla açıklanmıyor; mesafe dışı bir etkenin (ör. şehir içi dağıtım koşulları) rol oynadığını düşündürüyor.

## 4. Gecikme risk modeli

Eğitim 63.723 sipariş (gecikme %8,0), test 25.680 sipariş (gecikme %4,0).

| Model | ROC-AUC | PR-AUC | Brier | En riskli %10: kesinlik | yakalanan gecikme | kaldıraç |
|---|---:|---:|---:|---:|---:|---:|
| Referans: eyaletin geçmiş gecikme oranı | 0,618 | 0,060 | 0,040 | %5,8 | %14,7 | 1,47× |
| Lojistik regresyon | 0,732 | 0,110 | 0,046 | %12,0 | %30,2 | 3,02× |
| Gradyan artırma (HistGB) | 0,726 | 0,101 | 0,046 | %12,7 | %32,0 | 3,20× |

Permütasyon önemi (PR-AUC kaybı):

- Vaat edilen süre: 0,0413 ± 0,0027
- Müşteri eyaleti: 0,0205 ± 0,0038
- Satıcının geçmiş gecikme oranı: 0,0192 ± 0,0011
- Mesafe: 0,0166 ± 0,0033
- Kargo ücreti: 0,0105 ± 0,0042
- Aynı eyalet: 0,0060 ± 0,0039
- Satıcı eyaleti: 0,0041 ± 0,0021
- Kalem sayısı: 0,0036 ± 0,0008
- Satıcı sayısı: 0,0017 ± 0,0015
- Ağırlık: 0,0012 ± 0,0006
- Ürün tutarı: 0,0003 ± 0,0007
- Saat: 0,0000 ± 0,0000
- Haftanın günü: -0,0003 ± 0,0004
- Satıcının geçmiş sipariş sayısı: -0,0082 ± 0,0018

## 5. En büyük 15 kategori

| Kategori | Ciro | Pay | Büyüme | Puan | Gecikme |
|---|---:|---:|---:|---:|---:|
| Sağlık ve güzellik | R$ 1.251.146 | %9,3 | %211 | 4,15 | %7,6 |
| Saat ve hediyelik | R$ 1.194.825 | %8,9 | %243 | 4,03 | %7,2 |
| Ev tekstili | R$ 1.035.485 | %7,7 | %107 | 3,90 | %7,0 |
| Spor ve eğlence | R$ 977.729 | %7,3 | %136 | 4,12 | %6,3 |
| Bilgisayar aksesuarı | R$ 902.923 | %6,7 | %129 | 3,95 | %6,5 |
| Mobilya ve dekor | R$ 721.584 | %5,4 | %114 | 3,92 | %7,1 |
| Ev gereçleri | R$ 625.539 | %4,7 | %203 | 4,07 | %5,0 |
| İlginç ürünler | R$ 619.724 | %4,6 | %9 | 4,16 | %5,8 |
| Otomotiv | R$ 585.177 | %4,4 | %170 | 4,08 | %7,0 |
| Bahçe aletleri | R$ 479.650 | %3,6 | %49 | 4,06 | %6,6 |
| Oyuncak | R$ 475.702 | %3,5 | %42 | 4,18 | %6,4 |
| Bebek | R$ 408.941 | %3,0 | %264 | 4,03 | %7,7 |
| Parfüm | R$ 391.770 | %2,9 | %43 | 4,18 | %6,6 |
| Telefon | R$ 322.082 | %2,4 | %196 | 3,95 | %7,0 |
| Ofis mobilyası | R$ 272.280 | %2,0 | %86 | 3,50 | %8,0 |
