"""Yollar, veri kaynağı, analiz penceresi ve sabitler."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"

# Kaggle "Brazilian E-Commerce Public Dataset by Olist" (CC BY-NC-SA 4.0). Lisans yeniden dağıtımı
# ticari olmayan kullanımla sınırladığı için ham CSV'ler repoya konmaz; `python -m olistsales download`
# dosyaları herkese açık bir GitHub aynasından indirir ve SHA-256 ile doğrular.
MIRROR = ("https://raw.githubusercontent.com/pywithmohit/olist-brazilian-ecommerce/"
          "920e1d5201e5111254b3759dc1c5a6d6ecc43a03/data/{name}")
FILES = {
    "olist_customers_dataset.csv": "983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2",
    "olist_geolocation_dataset.csv": "b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6",
    "olist_order_items_dataset.csv": "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
    "olist_order_payments_dataset.csv": "4f713964f2815dbbaa40b9488268c55aac3627bfce5aa96cf58d1f3616de3cc0",
    "olist_order_reviews_dataset.csv": "81336b6e5183133b632a3d9ed899428e33430987fa540926a6daa8b4a2157598",
    "olist_orders_dataset.csv": "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    "olist_products_dataset.csv": "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc",
    "olist_sellers_dataset.csv": "1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e",
    "product_category_name_translation.csv": "9da093e114e517534d7a6903b253b0d24a582830b99ea9e8ef48a90b79d60967",
}

# Sitenin tam faaliyet gösterdiği dönem: 2016 sonundaki deneme siparişleri ve Eylül 2018 sonrası
# yarım kalmış kayıtlar trend analizlerinde dışarıda bırakılır.
START = "2017-01-01"
END = "2018-08-31"
BLACK_FRIDAY = "2017-11-24"
SEED = 2018

STATE_NAMES = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
    "DF": "Distrito Federal", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul", "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
    "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina", "SP": "São Paulo",
    "SE": "Sergipe", "TO": "Tocantins",
}
REGION = {  # IBGE büyük bölgeleri
    "Kuzey": ["AC", "AP", "AM", "PA", "RO", "RR", "TO"],
    "Kuzeydoğu": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Orta-Batı": ["DF", "GO", "MT", "MS"],
    "Güneydoğu": ["ES", "MG", "RJ", "SP"],
    "Güney": ["PR", "RS", "SC"],
}
STATE_REGION = {s: r for r, ss in REGION.items() for s in ss}
# Brezilya eyaletlerinin karo (tile-grid) harita yerleşimi: (sütun, satır)
TILE = {
    "RR": (2, 0), "AP": (4, 0),
    "AM": (1, 1), "PA": (3, 1), "MA": (5, 1), "CE": (6, 1), "RN": (7, 1),
    "AC": (0, 2), "RO": (1, 2), "TO": (4, 2), "PI": (5, 2), "PB": (7, 2),
    "MT": (2, 3), "GO": (3, 3), "DF": (4, 3), "BA": (5, 3), "PE": (6, 3), "AL": (7, 3),
    "MS": (2, 4), "MG": (4, 4), "ES": (5, 4), "SE": (6, 4),
    "PR": (3, 5), "SP": (4, 5), "RJ": (5, 5),
    "SC": (3, 6),
    "RS": (3, 7),
}

CATEGORY_TR = {
    "health_beauty": "Sağlık ve güzellik", "watches_gifts": "Saat ve hediyelik", "bed_bath_table": "Ev tekstili",
    "sports_leisure": "Spor ve eğlence", "computers_accessories": "Bilgisayar aksesuarı", "furniture_decor": "Mobilya ve dekor",
    "cool_stuff": "İlginç ürünler", "housewares": "Ev gereçleri", "auto": "Otomotiv", "garden_tools": "Bahçe aletleri",
    "toys": "Oyuncak", "baby": "Bebek", "perfumery": "Parfüm", "telephony": "Telefon", "office_furniture": "Ofis mobilyası",
    "stationery": "Kırtasiye", "computers": "Bilgisayar", "pet_shop": "Evcil hayvan", "musical_instruments": "Müzik aleti",
    "small_appliances": "Küçük ev aletleri", "consoles_games": "Konsol ve oyun", "electronics": "Elektronik",
    "fashion_bags_accessories": "Çanta ve aksesuar", "construction_tools_construction": "Yapı malzemesi",
    "luggage_accessories": "Bavul ve seyahat", "home_appliances": "Beyaz eşya", "home_appliances_2": "Beyaz eşya 2",
    "air_conditioning": "Klima", "kitchen_dining_laundry_garden_furniture": "Mutfak ve bahçe mobilyası",
    "agro_industry_and_commerce": "Tarım ve sanayi", "food": "Gıda", "drinks": "İçecek", "books_general_interest": "Kitap",
    "home_construction": "Ev yapımı", "industry_commerce_and_business": "Sanayi ve ticaret",
}
