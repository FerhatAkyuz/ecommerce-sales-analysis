# 🛒 E-Ticaret Satış Analizi: Olist (Brezilya)

[![CI](https://github.com/FerhatAkyuz/ecommerce-sales-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/FerhatAkyuz/ecommerce-sales-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-3776AB)
![Veri](https://img.shields.io/badge/veri-99%20bin%20sipari%C5%9F%20·%209%20tablo-0D9488)
![Testler](https://img.shields.io/badge/testler-26-success)
![Lisans](https://img.shields.io/badge/lisans-MIT-lightgrey)

Brezilya'nın en büyük pazaryeri entegratörlerinden **Olist**'in gerçek, anonimleştirilmiş verisi: 2016–2018 arasında
**99 bin sipariş, 96 bin müşteri, 3 bin satıcı, 33 bin ürün**. Proje satış KPI'larından başlayıp şu soruya gidiyor:
*Bu pazaryerinde müşteriyi ne mutlu ediyor, ne kaçırıyor, ve bunu önceden görebilir miyiz?*

![Özet](figures/00_ozet.png)

---

## İçindekiler

1. [Amaç ve araştırma soruları](#1-amaç-ve-araştırma-soruları)
2. [Veri ve veri modeli](#2-veri-ve-veri-modeli)
3. [Veri temizliği](#3-veri-temizliği)
4. [Satış: trend, mevsimsellik, kategori, coğrafya](#4-satış-trend-mevsimsellik-kategori-coğrafya)
5. [Teslimat ve müşteri memnuniyeti](#5-teslimat-ve-müşteri-memnuniyeti)
6. [Müşteriler, satıcılar ve ödeme](#6-müşteriler-satıcılar-ve-ödeme)
7. [Hipotez testleri: özet tablo](#7-hipotez-testleri-özet-tablo)
8. [Sipariş anında gecikme risk modeli](#8-sipariş-anında-gecikme-risk-modeli)
9. [İş önerileri](#9-iş-önerileri)
10. [Sınırlılıklar](#10-sınırlılıklar)
11. [Kurulum ve kullanım](#11-kurulum-ve-kullanım)
12. [Proje yapısı](#12-proje-yapısı)

---

## 1. Amaç ve araştırma soruları

Bir e-ticaret yöneticisinin masasındaki soruları sırayla ele alıyoruz. Önce **ne oluyor** (KPI'lar, trend, kategori, bölge),
sonra **neden oluyor** (istatistiksel testler), en son da **önceden görülebilir mi** (tahmin modeli).

| # | Soru | Yöntem |
|---|---|---|
| — | Ciro nasıl büyüyor? Hangi kategori ve eyaletler taşıyor? | KPI, Pareto, büyüme matrisi, karo harita |
| H1 | Geç teslimat yorum puanını düşürüyor mu, ne kadar? | Mann–Whitney U, Cliff's δ, bootstrap GA |
| H2 | Bu etki "kötü satıcılar hem geciktiriyor hem kötü hizmet veriyor" diye açıklanabilir mi? | Satıcı sabit etkili model, kümeli SH |
| H3 | Birden çok satıcıdan gelen siparişler, zamanında gelse bile daha mı kötü puan alıyor? | Lojistik regresyon (HC3) |
| H4 | Mesafe teslim süresini ve kargo payını ne kadar artırıyor? | Log-log regresyon, esneklik |
| H5 | Black Friday siparişleri ne kadar artırıyor? | Poisson oran testi |
| H6 | Sepet büyüdükçe taksit artıyor mu? | Spearman ρ, bootstrap GA |
| H7 | Rio de Janeiro'daki yüksek gecikme mesafeyle açıklanabilir mi? | Lojistik regresyon (ay sabit etkili) |
| — | Bir siparişin gecikeceği, sipariş verildiği anda tahmin edilebilir mi? | Lojistik regresyon, gradyan artırma, zaman bazlı doğrulama |

Yedi testin p değerleri çoklu karşılaştırma için **Holm** yöntemiyle düzeltildi. Her sonuç p değeriyle değil, **etki büyüklüğü
ve güven aralığıyla** raporlanıyor: 95 bin siparişte neredeyse her fark "anlamlı" çıkar; önemli olan farkın ne kadar büyük olduğu.

---

## 2. Veri ve veri modeli

Kaynak: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle, **CC BY-NC-SA 4.0**).
Lisans ticari olmayan kullanımla sınırlı olduğu için ham dosyalar repoya konmadı. `python -m olistsales download` komutu 9 CSV'yi
(~125 MB) herkese açık bir GitHub aynasından indirir ve her dosyayı **SHA-256** özetiyle orijinal Kaggle dosyasına karşı doğrular.

![Veri modeli](figures/01_veri_modeli.png)

Analiz için 9 tablo [`data.py`](src/olistsales/data.py) içinde iki tabloya indiriliyor:

- **`orders`**: sipariş başına bir satır, 48 sütun. Tutar, ödeme yöntemi, taksit, teslim süreleri (onay → kargo → müşteri),
  vaat edilen tarihe göre sapma, yorum puanı ve satıcı–müşteri mesafesi burada.
- **`items`**: sipariş kalemi başına bir satır. Ürün, Türkçeleştirilmiş kategori, satıcı, fiyat ve kargo ücreti.

**Tuzak: dikkatsiz birleştirme ciroyu %27 şişiriyor.** Bir siparişin birden çok ödemesi ve birden çok kalemi olabiliyor.
`orders × payments × items` doğrudan birleştirildiğinde 99 bin sipariş 117 bin satıra çıkıyor ve ciro **R$ 16,0 mn yerine
R$ 20,3 mn** görünüyor. Bu yüzden her tablo önce sipariş düzeyine toplanıyor, her `merge` de `validate="one_to_one"`
veya `"many_to_one"` ile denetleniyor: ilişki beklenenden farklıysa kod hata veriyor
([defterde adım adım](notebooks/01_kesifsel_analiz.ipynb)).

**Mesafe:** Konum tablosunda 1 milyon satır var ama posta kodu öneki tekil değil (bir önekte onlarca nokta). Önce Brezilya
sınırları dışına düşen 42 hatalı nokta atılıyor, sonra her önek için medyan koordinat alınıyor. Satıcı ile müşteri arasındaki
mesafe bu iki nokta arasında **haversine** (kuş uçuşu) formülüyle hesaplanıyor.

**Analiz penceresi:** 2016 sonundaki deneme siparişleri (bazı aylarda 1–4 sipariş) ve Eylül 2018 sonrası yarım veri trendleri
bozduğu için analizler **Ocak 2017 – Ağustos 2018** dönemindeki iptal edilmemiş **97.905 sipariş** üzerinde yapılıyor.

---

## 3. Veri temizliği

| Kontrol | Sayı | Karar |
|---|---:|---|
| Kalemi olmayan sipariş | 775 | Çoğu iptal veya "unavailable": ciro analizinden çıkarıldı |
| Birden fazla yorumu olan sipariş | 551 | En son yanıtlanan yorum geçerli sayıldı |
| Yorumu olmayan sipariş | 768 | Puan analizlerinde dışarıda |
| Kategorisi boş ürün | 610 | "Bilinmiyor" kategorisi |
| "Teslim edildi" ama teslim tarihi boş | 8 | Teslim süresi hesaplanmadı |
| Koordinatı bulunamayan sipariş | 1.265 | Mesafe gerektiren analizlerden çıkarıldı |
| Ödeme ≠ ürün + kargo (> 1 R$ fark) | 249 | Ciro ürün + kargodan hesaplandı (faizli taksit farkı) |
| Brezilya dışına düşen konum kaydı | 42 | Atıldı |

**Geç teslim tanımı:** Olist vaat edilen tarihi saat olmadan, yalnızca gün olarak veriyor. Bu yüzden o günün sonuna kadar
gelen sipariş zamanında sayıldı (iki tarih de güne yuvarlanıp karşılaştırıldı). Bu tanımla geç teslim oranı **%6,8**.

---

## 4. Satış: trend, mevsimsellik, kategori, coğrafya

### 4.1 Büyüme sepetten değil sipariş sayısından

![Aylık trend](figures/02_aylik_trend.png)

| Gösterge | Değer |
|---|---:|
| Toplam ciro (ürün + kargo) | **R$ 15,7 milyon** |
| Sipariş / tekil müşteri | 97.905 / 94.703 |
| Ortalama sepet (medyan) | R$ 160 (R$ 105) |
| Sipariş başına kalem | 1,14 |
| Kargonun ciro içindeki payı | %14,2 |
| 2018 Ocak–Ağustos büyümesi (yıllık) | **+%140** |

Ortalama sepet 20 ay boyunca R$ 145–175 bandında kaldı; büyümenin tamamı sipariş sayısından geldi. 2017'de her ay büyüyen
ciro, 2018'de ayda R$ 1,0–1,15 milyon civarında yatay seyretti. Bu, büyümenin yavaşladığına işaret ediyor.

### 4.2 Black Friday ve haftalık ritim

![Black Friday](figures/03_black_friday_ve_haftalik_ritim.png)

**H5 · Poisson oran testi.** 24 Kasım 2017'de **1.166 sipariş** geldi. Önceki dört cumanın ortalaması 155: **7,5 kat**
(%95 GA 6,8–8,3). Kasım ayı cirosu R$ 1,17 milyonla 2017'nin zirvesi oldu. Haftalık ritimde siparişler hafta içi 10:00–22:00
arasında yoğunlaşıyor; pazartesi ve salı en yoğun, cumartesi en sakin gün.

### 4.3 Kategoriler

![Kategoriler](figures/04_kategoriler.png)

74 kategorinin **18'i cironun %80'ini** getiriyor. İlk beş kategori Sağlık ve güzellik (%9,3), Saat ve hediyelik (%8,9),
Ev tekstili (%7,7), Spor ve eğlence (%7,3) ve Bilgisayar aksesuarı (%6,7). Büyük kategorilerin çoğu bir yılda iki katın
üzerine çıktı. Bebek (+%264) ve Saat ve hediyelik (+%243) en hızlı büyüyenler. İlginç ürünler (cool stuff) ise yalnızca +%9 ile
yerinde sayıyor.

### 4.4 Coğrafya

![Eyalet haritası](figures/05_eyalet_haritasi.png)

Satışların **%37'si São Paulo'da**; SP, RJ ve MG birlikte cironun %63'ünü yapıyor. Satıcıların da çoğu SP'de olduğu için
SP'de medyan teslim süresi **7 gün**, kuzeydeki Amazonas, Roraima ve Amapá'da **24–26 gün**. Haritadaki en dikkat çekici
nokta Rio de Janeiro: SP'ye yakın olmasına rağmen gecikme oranı %12 (bkz. H7).

---

## 5. Teslimat ve müşteri memnuniyeti

Projenin ana bulgusu bu bölümde.

### 5.1 Gecikme memnuniyetin bir numaralı düşmanı

![Gecikme ve memnuniyet](figures/06_gecikme_ve_memnuniyet.png)

**H1 · Mann–Whitney U.** Ortalama puan zamanında gelen siparişlerde **4,29**, geç gelenlerde **2,27**. Cliff's δ = −0,64:
"büyük" etki sınırının (0,474) çok üstünde. Kötü yorum (1–2 yıldız) oranı **%9,2'den %62,4'e** çıkıyor; fark 53,2 puan
(%95 bootstrap GA 51,9–54,4).

Grafikteki doz-yanıt ilişkisi iki şey söylüyor:

1. **Erken teslimat pek ödüllendirilmiyor.** 15 günden fazla erken gelen siparişle 0–5 gün erken gelen arasındaki fark küçük (4,32 ve 4,12).
2. **Vaat edilen tarih bir eşik.** 1–3 günlük gecikme bile puanı 4,1'den 3,3'e düşürüyor. Bir haftayı geçen gecikmelerde
   yorumların %70'i tek yıldız.

### 5.2 Kötü satıcı mı, gecikme mi?

**H2 · Satıcı sabit etkili model.** Bir itiraz şu olabilir: kötü satıcılar hem geciktiriyor hem de ürünü kötü paketliyor,
yanlış ürün gönderiyor; düşük puanın asıl nedeni satıcı. Bunu test etmek için **aynı satıcının** geciken ve zamanında giden
siparişleri karşılaştırıldı. Model, her satıcının kendi ortalamasından sapmaları kullanıyor (satıcı içi tahminci); standart
hatalar satıcı düzeyinde kümelendi, ay etkileri ve sepet tutarı kontrol edildi.

| Karşılaştırma | Gecikmenin kötü yorum olasılığına etkisi |
|---|---:|
| Saf (tüm siparişler) | +53,0 puan |
| **Aynı satıcının siparişleri içinde** (1.201 satıcı) | **+52,0 puan** [50,6; 53,4] |

Etki neredeyse hiç küçülmüyor. Düşük puanı satıcının kalitesi değil, **gecikmenin kendisi** belirliyor.

### 5.3 Süre nerede kayboluyor?

![Gecikmenin anatomisi](figures/07_gecikmenin_anatomisi.png)

Teslim süresi iki aşamaya ayrıldı: satıcının hazırlayıp kargoya vermesi ve kargonun yolda geçirdiği süre.

| Medyan gün | Satıcı (hazırlık) | Kargo (yolda) | Toplam | Vaat edilen |
|---|---:|---:|---:|---:|
| Zamanında gelenler | 2,1 | 7,0 | 9,8 | 23 |
| Geç gelenler | 3,5 | **26,2** | 31,2 | 22 |

Geciken siparişlerde satıcının hazırlık süresi yalnızca 1,4 gün uzuyor, yolda geçen süre ise **4 kat**. Sorun büyük ölçüde
kargo aşamasında. Bir de ilginç bir tasarım tercihi var: Olist teslim tarihini çok temkinli veriyor. Siparişlerin medyanı
vaat edilen tarihten **12 gün önce** geliyor. Bu tampon sayesinde gecikme oranı düşük kalıyor; ama müşteriye 23 gün demek
satışı kaçırıyor olabilir (bu veriyle test edilemiyor).

### 5.4 Gecikme dalgaları

![Gecikme dalgaları](figures/08_gecikme_dalgalari.png)

Gecikmeler zamana eşit dağılmıyor. Kasım 2017'de Black Friday yoğunluğuyla **%12'ye**, Şubat–Mart 2018'de **%14–19'a**
çıkıyor. Diğer aylarda %3–5 civarında. Aylık ortalama puan bu dalgaları neredeyse birebir izliyor (**r = −0,87**). Bu,
gecikmenin tek tek siparişlerden çok **sistem geneli** şoklarla geldiğini gösteriyor. Aşağıdaki tahmin modelinin neden sınırlı
kaldığını da bu açıklıyor.

### 5.5 Mesafe ve Rio de Janeiro

![Mesafe ve Rio](figures/09_mesafe_ve_rio.png)

**H4 · Log-log regresyon (HC3).** Mesafe iki katına çıktığında teslim süresi **%15** uzuyor (esneklik 0,206; %95 GA
0,202–0,210). Aynı eyalet içindeki gönderiler, mesafe sabitken %23 daha hızlı. Kargo ücretinin sepet içindeki payı da mesafeyle
artıyor: 50 km'de %15, 2.000 km'nin üzerinde %25.

**H7 · Rio anomalisi.** RJ'de gecikme oranı %12,1, diğer eyaletlerde %6,0. Mesafe, vaat edilen süre ve ay kontrol edildiğinde
de RJ'nin gecikme odds'u **2,65 kat** (%95 GA 2,48–2,82). Benzer mesafedeki (250–1000 km) siparişlerde gecikme RJ'de %13,1,
Minas Gerais'te %4,7, Paraná'da %4,1. Fark uzaklıkla açıklanmıyor; mesafe dışı bir etken rol oynuyor (veri nedenini
söylemiyor, şehir içi dağıtım koşulları olası bir açıklama).

### 5.6 Bölünmüş siparişler

**H3 · Lojistik regresyon.** Birden çok satıcıdan ürün içeren siparişlerde (1.246 adet), **zamanında teslim edilmiş olsa bile**
kötü yorum oranı %46,9; tek satıcılı siparişlerde %8,7. Kalem sayısı, tutar ve teslim süresi kontrol edildiğinde odds oranı
**3,66** (%95 GA 3,23–4,15). Olası açıklama: siparişin parçaları ayrı kargolarla, farklı günlerde geliyor ve müşteri ilk paketi
aldığında siparişi eksik sanıyor. Bu gruptaki siparişler azınlıkta ama etki çok büyük.

---

## 6. Müşteriler, satıcılar ve ödeme

### 6.1 Müşteriler: büyüme tamamen yeni müşteriden

![Müşteriler](figures/10_musteriler.png)

Tekil müşterilerin yalnızca **%3,0'ı** ikinci kez alışveriş yaptı. Kohort tablosunda her ay gelen müşterilerin sonraki
aylarda geri dönüş oranı çoğunlukla **%0,5'in altında**. RFM segmentasyonunda sıklık neredeyse hep 1 olduğu için yenilik
(R) ve harcama (M) beşli dilimlere ayrıldı, sıklık ikili kullanıldı:

| Segment | Müşteri payı | Ciro payı | Tanım |
|---|---:|---:|---|
| Uykudaki değerli | %22 | **%40** | Uzun süredir gelmemiş, yüksek harcamalı |
| Yeni ve değerli | %16 | %28 | Yakın zamanda gelmiş, yüksek harcamalı |
| Kayıp | %24 | %11 | Uzun süredir gelmemiş, düşük harcamalı |
| Yeni | %23 | %10 | Yakın zamanda gelmiş, düşük harcamalı |
| Ara grup | %12 | %5 | Orta yenilik, düşük harcama |
| Sadık | %2 | %4 | İki veya daha fazla sipariş, yakın zamanda |
| Kaybedilmekte olan sadık | %1 | %2 | İki veya daha fazla sipariş, uzun süredir yok |

Cironun %40'ı bir kez yüksek tutarlı alışveriş yapıp geri dönmemiş müşterilerden geliyor. Yeniden kazanım kampanyası için
en değerli hedef kitle bu grup.

### 6.2 Satıcılar: yoğunlaşma ve kalite

![Satıcılar](figures/11_saticilar.png)

Satıcı cirosunun Gini katsayısı **0,79**: en büyük %10 satıcı cironun **%67'sini** yapıyor. Satıcı düzeyinde (en az 30
teslimatı olan 619 satıcı) geç teslim oranı ile ortalama puan arasında güçlü negatif ilişki var (Spearman ρ = −0,50).
Gecikmeyi %2'nin altında tutan satıcıların ortalama puanı 4,36; %15'in üzerindekilerin 3,70.

### 6.3 Ödeme: taksit kültürü

![Ödeme](figures/12_odeme.png)

Siparişlerin %75,5'i kredi kartıyla ödeniyor, %19,9'u boleto (banka fişi) ile. **H6:** Kredi kartı ödemelerinde tek çekim
payı yalnızca **%32**. Sepet tutarı ile taksit sayısı arasındaki sıra korelasyonu ρ = **0,46** (%95 GA 0,45–0,47). Tek
çekimde medyan sepet R$ 72, 10 taksitte R$ 237. 8 ve 10 taksitteki sıçrama, bu seçeneklerin kampanyalarda sunulmasıyla
uyumlu. 500 R$ üzerindeki sepetlerde medyan taksit sayısı 8.

---

## 7. Hipotez testleri: özet tablo

| # | Hipotez | Test | Etki | %95 GA | p (Holm) | Sonuç |
|---|---|---|---|---|---|---|
| H1 | Geç teslim puanı düşürür | Mann–Whitney U | Cliff's δ = −0,64 | kötü yorum +53,2 puan [51,9; 54,4] | < 0,001 | ✅ Büyük etki |
| H2 | Etki satıcı içinde de var | Satıcı sabit etkili DOM | +52,0 puan | [50,6; 53,4] | < 0,001 | ✅ Satıcıdan bağımsız |
| H3 | Çok satıcılı sipariş daha kötü puan alır | Lojistik (HC3) | OR = 3,66 | [3,23; 4,15] | < 0,001 | ✅ |
| H4 | Mesafe süreyi uzatır | Log-log OLS (HC3) | esneklik 0,206 | [0,202; 0,210] | < 0,001 | ✅ ×2 mesafe → +%15 süre |
| H5 | Black Friday siparişi artırır | Poisson oran testi | 7,5× | [6,8; 8,3] | < 0,001 | ✅ |
| H6 | Sepet büyüdükçe taksit artar | Spearman | ρ = 0,46 | [0,45; 0,47] | < 0,001 | ✅ Orta |
| H7 | RJ'nin gecikmesi mesafeyle açıklanmaz | Lojistik (ay sabit etkili) | OR = 2,65 | [2,48; 2,82] | < 0,001 | ✅ |

Testlerin tam yorumları [`reports/rapor.md`](reports/rapor.md) dosyasında, makine tarafından okunabilir hâli
[`reports/results.json`](reports/results.json) dosyasında.

---

## 8. Sipariş anında gecikme risk modeli

**Soru:** H1–H2'ye göre gecikme kötü yorumun en büyük nedeni. Sipariş verildiği anda riskli siparişleri tespit edebilirsek
kargo firması değiştirilebilir, satıcıya öncelik verilebilir ya da müşteri önceden bilgilendirilebilir.

**Sızıntıya karşı önlemler**

- Yalnızca sipariş anında bilinen özellikler kullanıldı: mesafe, vaat edilen süre, eyaletler, tutar, kargo ücreti, ağırlık,
  kalem ve satıcı sayısı, gün ve saat. Teslim tarihleri ve yorumlar kullanılmadı.
- **Satıcının geçmiş gecikme oranı**, yalnızca tahmini teslim tarihi mevcut siparişten önce dolmuş siparişlerden hesaplandı
  (`merge_asof`). O tarihte bir siparişin geç kalıp kalmadığı zaten belli. Az siparişi olan satıcılar için oran, 10 sözde
  gözlemle genel ortalamaya doğru çekildi.
- **Zaman bazlı ayrım:** eğitim Ocak 2017 – Mart 2018 (63.723 sipariş), test Nisan – Temmuz 2018 (25.680 sipariş).
- **Ay bilerek kullanılmadı:** Gecikme dalgaları tek seferlik şoklar. Tek yıllık veriden öğrenilen "mevsimsellik" geleceğe taşınamaz.

![Risk modeli](figures/13_gecikme_risk_modeli.png)

| Model | ROC-AUC | PR-AUC | En riskli %10: gecikme oranı | yakalanan gecikme | kaldıraç |
|---|---:|---:|---:|---:|---:|
| Referans: eyaletin geçmiş gecikme oranı | 0,618 | 0,060 | %5,8 | %14,7 | 1,5× |
| **Lojistik regresyon** | **0,732** | **0,110** | **%12,0** | **%30,2** | **3,0×** |
| Gradyan artırma (HistGB) | 0,726 | 0,101 | %12,7 | %32,0 | 3,2× |

Test döneminde ortalama gecikme oranı %4,0. Modelin en riskli %10 dediği siparişlerde gecikme oranı **%12**, en düşük
riskli %10'da ise %0,3. Gecikmelerin %30'u, siparişlerin yalnızca %10'una bakılarak önceden yakalanabiliyor. En önemli
sinyaller vaat edilen süre (kısa vaat = sıkışık zaman çizelgesi), müşteri eyaleti, satıcının geçmiş gecikme oranı ve mesafe.

**Dürüst değerlendirme:** PR-AUC 0,11 mutlak olarak düşük. Gecikmelerin büyük kısmı tek tek siparişlerin özelliklerinden değil,
dönemsel sistem şoklarından geliyor (5.4). Eğitim dönemindeki gecikme oranı %8,0, test döneminde %4,0 olduğu için modelin
olasılıkları da test döneminde gerçekleşenin üstünde kalıyor. Model **sıralama için** kullanılmalı ("hangi siparişlere önce
bakalım?"); mutlak olasılık gerekiyorsa son birkaç haftanın verisiyle yeniden kalibre edilmeli. Lojistik regresyonun gradyan
artırmayla aynı başarıyı göstermesi, sinyalin büyük ölçüde doğrusal ve basit olduğuna işaret ediyor.

---

## 9. İş önerileri

Bulgulardan çıkan ve veriyle desteklenen dört öneri:

1. **Gecikmeyi KPI'ların en üstüne koyun.** 1–3 günlük gecikme bile puanı 4,1'den 3,3'e düşürüyor ve bu satıcıdan bağımsız (H1–H2).
   Erken teslimat puan getirmediği için hedef "daha hızlı" değil, "vaat edileni asla kaçırmamak" olmalı.
2. **Kargo aşamasını izleyin, satıcıyı değil.** Geciken siparişlerde fark büyük ölçüde yolda geçen sürede (7 → 26 gün).
   Şubat–Mart 2018 gibi dalgalarda kargo firması kapasitesi ve Rio de Janeiro dağıtımı (H7) ilk bakılacak yerler.
3. **Bölünmüş siparişleri birlikte gönderin ya da müşteriyi bilgilendirin.** Çok satıcılı siparişler zamanında gelse bile
   4 kat daha fazla kötü yorum alıyor (H3). "Siparişiniz 2 paket halinde gelecek" bildirimi ucuz bir deney olur.
4. **Uykudaki değerli müşterilere yeniden kazanım kampanyası yapın.** Cironun %40'ını getiren bu grup bir kez alışveriş
   yapıp geri dönmedi; tekrar alışveriş oranı yalnızca %3.

---

## 10. Sınırlılıklar

- **Gözlemsel veri.** H2 satıcıya özgü kalıcı farkları kontrol ediyor; ama aynı satıcının geciken siparişleri başka açılardan
  da farklı olabilir (ör. stokta olmayan ürün). Yine de etkinin büyüklüğü ve doz-yanıt ilişkisi güçlü bir nedensellik işareti.
- **Yorumun zamanlaması.** Veri setinin açıklamasına göre memnuniyet anketi ürün teslim edildiğinde ya da tahmini teslim tarihi
  geldiğinde gönderiliyor. Geciken siparişlerde müşteri anketi ürün henüz gelmeden alıyor olabilir. Bu durum düşük puanların bir kısmının "ürün gelmedi" tepkisi olduğu anlamına geliyor;
  bulgunun yönünü değiştirmiyor, ama ölçtüğümüz şeyin "ürün memnuniyeti" değil "teslimat deneyimi" olduğunu gösteriyor.
- **Mesafe kuş uçuşu.** Gerçek kargo rotası değil; posta kodu önekinin medyan koordinatı kullanıldı.
- **Veri Olist pazaryeri kanalını temsil ediyor**, Brezilya e-ticaretinin tamamını değil. Ürün adları ve yorum metinleri
  kaynakta anonimleştirildiği için metin analizi yapılmadı.
- Veri Ekim 2018'de kesiliyor. Ağustos 2018 siparişlerinin bir kısmının teslim ve yorum bilgisi eksik olabilir; bu yüzden model
  testi Temmuz 2018'de bitiyor.

---

## 11. Kurulum ve kullanım

```bash
git clone https://github.com/FerhatAkyuz/ecommerce-sales-analysis.git
cd ecommerce-sales-analysis
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -e .

python -m olistsales download      # 9 CSV (~125 MB) indirilir, SHA-256 ile doğrulanır → data/raw/
python -m olistsales run           # KPI'lar, 7 test, model, 14 grafik, rapor (~30 sn)
python -m olistsales summary       # son çalıştırmanın özeti
pytest                             # 26 test (veri indirilmemişse gerçek veri testleri atlanır)
```

**Testler iki katmanlı.** Birim testleri, Olist şemasıyla birebir aynı ama küçük bir sentetik veri üzerinde çalışıyor:
yinelenen yorum, Brezilya dışı koordinat, iptal edilmiş sipariş gibi kenar durumlar bilerek ekli. `test_real_data.py` ise
gerçek veriyle README'deki ana bulguların hâlâ geçerli olduğunu doğruluyor. CI'da birim testleri Python 3.10–3.12'de çalışıyor;
ayrı bir iş gerçek veriyi indirip uçtan uca analizi ve tüm testleri koşuyor.

---

## 12. Proje yapısı

```
ecommerce-sales-analysis/
├── src/olistsales/
│   ├── config.py        # yollar, veri kaynağı + SHA-256 özetleri, eyalet/bölge/kategori sözlükleri
│   ├── data.py          # indirme, doğrulama, temizlik, sipariş ve kalem tabloları
│   ├── analysis.py      # KPI, trend, kategori, eyalet, teslimat, kohort, RFM, satıcı, ödeme
│   ├── stats.py         # H1–H7, satıcı sabit etkili model, Holm düzeltmesi
│   ├── model.py         # sızıntısız özellikler, gecikme risk modeli
│   ├── viz.py           # 14 grafik (veri modeli şeması ve eyalet karo haritası dahil)
│   ├── pipeline.py      # uçtan uca akış
│   ├── report.py        # reports/rapor.md
│   └── __main__.py      # CLI: download / run / summary
├── notebooks/01_kesifsel_analiz.ipynb
├── figures/             # 14 grafik (2400 px)
├── reports/             # rapor.md, results.json, aylık KPI, kategori ve eyalet özetleri
├── tests/               # sentetik veri üreticisi, birim testleri, gerçek veri testleri
└── .github/workflows/ci.yml
```

---

Veri: Olist, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Kod: MIT Lisansı · Ferhat Akyüz
