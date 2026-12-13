"""Hibrit SVM modeli (model/hibrit_v6.joblib) için davranış testleri.

Doğruluk skoru, modelin hangi durumlarda yanıldığını göstermez. Bu testler
modelin belirli kurallara uyup uymadığını kontrol eder:

- Açık olumlu ve olumsuz cümleleri doğru sınıflandırmalı.
- Olumsuzlama ("hiç ... değil") duyguyu tersine çevirmeli.
- Biçim değişiklikleri (boşluk, büyük harf, bağlantı, kullanıcı adı)
  tahmini değiştirmemeli.

`xfail` ile işaretli testler bilinen sınırlılıklardır: bugün başarısız
oldukları biliniyor. `strict=True` sayesinde bir gün geçmeye başlarlarsa
test bunu haber verir ve işaret kaldırılmalıdır.
"""

from pathlib import Path

import joblib
import pytest

from main import temizle

MODEL_YOLU = Path(__file__).resolve().parent.parent / "model" / "hibrit_v6.joblib"

OLUMLU = [
    "Ürün harika, çok memnun kaldım",
    "Kargo çok hızlı geldi, teşekkürler",
    "Bu filmi çok sevdim",
    "Kesinlikle tavsiye ederim",
    "Fiyatına göre gayet kaliteli",
    "Telefonun kamerası mükemmel",
    "Satıcı çok ilgiliydi",
    "Tam beklediğim gibi geldi",
    "Bayıldım, tekrar alırım",
    "Çok şık ve kullanışlı",
]

OLUMSUZ = [
    "Ürün berbat, kesinlikle almayın",
    "Param boşa gitti",
    "Hiç memnun kalmadım",
    "Bir haftada bozuldu",
    "Çok kalitesiz bir ürün",
    "Rezalet bir hizmet",
    "İade etmek istiyorum, çok kötü",
    "Beklediğim gibi değildi",
    "Satıcı hiç ilgilenmedi",
]

OLUMSUZLAMA_CIFTLERI = [
    ("Ürün güzel", "Ürün hiç güzel değil"),
    ("Kargo hızlıydı", "Kargo hiç hızlı değildi"),
    ("Çok memnun kaldım", "Hiç memnun kalmadım"),
    ("Tavsiye ederim", "Tavsiye etmem"),
    ("Kaliteli bir ürün", "Kalitesiz bir ürün"),
]

TUM_CUMLELER = OLUMLU + OLUMSUZ


def turkce_buyuk(metin):
    """Python'un upper() fonksiyonu 'i' harfini 'I' yapar; Türkçe'de 'İ' olmalı."""
    return metin.replace("i", "İ").replace("ı", "I").upper()


@pytest.fixture(scope="module")
def tahmin():
    model = joblib.load(MODEL_YOLU)
    return lambda metin: model.predict([temizle(metin)])[0]


@pytest.mark.parametrize("cumle", OLUMLU)
def test_acik_olumlu_cumleler(tahmin, cumle):
    assert tahmin(cumle) == "Olumlu"


@pytest.mark.parametrize("cumle", OLUMSUZ)
def test_acik_olumsuz_cumleler(tahmin, cumle):
    assert tahmin(cumle) == "Olumsuz"


@pytest.mark.parametrize("olumlu, olumsuz", OLUMSUZLAMA_CIFTLERI)
def test_olumsuzlama_duyguyu_cevirir(tahmin, olumlu, olumsuz):
    assert tahmin(olumlu) == "Olumlu"
    assert tahmin(olumsuz) == "Olumsuz"


DEGISIKLIKLER = {
    "fazla_bosluk": lambda s: "  " + s.replace(" ", "   ") + "  ",
    "turkce_buyuk_harf": turkce_buyuk,
    "baglanti_eklendi": lambda s: s + " https://ornek.com/urun",
    "kullanici_adi_eklendi": lambda s: "@ahmet " + s,
}


@pytest.mark.parametrize("degisiklik", DEGISIKLIKLER)
@pytest.mark.parametrize("cumle", TUM_CUMLELER)
def test_bicim_degisikligi_tahmini_degistirmez(tahmin, cumle, degisiklik):
    assert tahmin(DEGISIKLIKLER[degisiklik](cumle)) == tahmin(cumle)


@pytest.mark.parametrize("cumle", TUM_CUMLELER)
def test_noktadan_once_bosluk_tahmini_degistirmez(tahmin, cumle):
    # İlk modelde "güzel ." ile "güzel." farklı tahmin alıyordu (noktalama sızıntısı).
    assert tahmin(cumle + " .") == tahmin(cumle + ".")


@pytest.mark.xfail(
    strict=True,
    reason="Bilinen sınırlılık: eğitimdeki nötr cümlelerin çoğu noktayla bittiği "
    "için sona nokta eklemek bazı tahminleri Nötr'e çeviriyor.",
)
def test_sona_nokta_eklemek_tahmini_degistirmez(tahmin):
    degisen = [c for c in TUM_CUMLELER if tahmin(c + ".") != tahmin(c)]
    assert degisen == []


@pytest.mark.xfail(
    strict=True,
    reason="Bilinen sınırlılık: nötr eğitim verisi çoğunlukla Vikipedi'den geldiği "
    "için kısa günlük nötr cümleler tanınmıyor.",
)
def test_kisa_gunluk_notr_cumleler(tahmin):
    cumleler = ["Otobüs on dakika sonra kalkıyor", "Ders pazartesi başlıyor"]
    assert [tahmin(c) for c in cumleler] == ["Nötr", "Nötr"]
