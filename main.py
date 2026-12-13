"""Türkçe Duygu Analizi

Türkçe cümlelerin duygusunu (Olumlu / Olumsuz / Nötr) TF-IDF ve
makine öğrenmesi modelleriyle tahmin eder.

Kullanım:
    python main.py                       # data/train.csv ve data/test.csv varsa onları kullanır
    python main.py --ornek 50000         # eğitimde 50.000 cümle kullan (hızlı deneme)
    python main.py --kelime              # kelime ve kelime ikilisi özelliklerini de ekle
"""

import argparse
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Ekran olmadan grafik kaydedebilmek için
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
DATA_KLASORU = Path("data")
CIKTI_KLASORU = Path("sonuclar")
MODEL_KLASORU = Path("model")
ORNEK_DOSYA = DATA_KLASORU / "ornek_cumleler.csv"
GERCEK_HAYAT_DOSYASI = DATA_KLASORU / "gercek_hayat_testi.csv"
ETIKETLER = {"Positive": "Olumlu", "Negative": "Olumsuz", "Notr": "Nötr"}


def turkce_kucult(metin):
    """Türkçe'ye uygun küçük harfe çevirir.

    Python'un lower() fonksiyonu 'I' harfini 'i' yapar, oysa Türkçe'de
    'I' -> 'ı' ve 'İ' -> 'i' olmalıdır. Önce bunları elle düzeltiriz.
    """
    return metin.replace("İ", "i").replace("I", "ı").lower()

def temizle(metin):
    """Türkçe metinleri temizler ve noktalama biçimini standartlaştırır."""

    # Türkçeye uygun küçük harf dönüşümü
    metin = turkce_kucult(str(metin))

    # İnternet bağlantılarını temizle
    metin = re.sub(r"https?://\S+|www\.\S+", " ", metin)

    # Kullanıcı adlarını temizle
    metin = re.sub(r"@\w+", " ", metin)

    # Noktalama işaretlerinden önceki gereksiz boşlukları kaldır
    metin = re.sub(r"\s+([.,!?;:])", r"\1", metin)

    # Gereksiz boşlukları temizle
    metin = re.sub(r"\s+", " ", metin).strip()

    return metin

def csv_oku(yol):
    df = pd.read_csv(yol, encoding="utf-8", on_bad_lines="warn")

    # Eksik verileri temizle
    df = df.dropna(subset=["text", "label"]).copy()

    # Etiketleri Türkçeye çevir
    df["label"] = df["label"].str.strip().map(lambda e: ETIKETLER.get(e, e))

    # Metinleri temizle
    df["temiz"] = df["text"].map(temizle)

    # Boş metinleri kaldır
    df = df[df["temiz"].str.len() > 0]

    # Çelişkili etiketleri tespit et
    celiskili = df.groupby("temiz")["label"].nunique()
    celiskili = celiskili[celiskili > 1].index

    print(f"Çelişkili metin sayısı: {len(celiskili)}")

    # Çelişkili metinleri kaldır
    df = df[~df["temiz"].isin(celiskili)]

    # Tekrarlanan metinleri kaldır
    df = df.drop_duplicates(subset="temiz")

    return df.reset_index(drop=True)

def veriyi_yukle(ornek_sayisi):
    """Eğitim ve test verisini döndürür; gerçek veri yoksa örnek dosyaya düşer."""
    train_yolu, test_yolu = DATA_KLASORU / "train.csv", DATA_KLASORU / "test.csv"
    if train_yolu.exists():
        train = csv_oku(train_yolu)
        test = csv_oku(test_yolu) if test_yolu.exists() else None
        ornek_mi = False
    else:
        print("UYARI: data/train.csv bulunamadı, küçük ÖRNEK dosya kullanılıyor.")
        print("       Sonuçlar gerçekçi olmaz. README'deki adımlarla veriyi indir.\n")
        train, test, ornek_mi = csv_oku(ORNEK_DOSYA), None, True

    if test is None:  # Ayrı test dosyası yoksa eğitimden %20 ayır
        train, test = train_test_split(
            train, test_size=0.2, stratify=train["label"], random_state=RANDOM_STATE
        )
            # Eğitim ve test verileri arasındaki veri sızıntısını önle
    ortak_metinler = set(train["temiz"]) & set(test["temiz"])

    print("\n=== Veri Sızıntısı Kontrolü ===")
    print(f"Ortak metin sayısı: {len(ortak_metinler)}")

    # Ortak metinleri eğitim verisinden çıkar
    train = train[~train["temiz"].isin(ortak_metinler)].copy()

    # Gerçek hayat testindeki metinleri eğitimden çıkar
    if GERCEK_HAYAT_DOSYASI.exists():
        gercek = csv_oku(GERCEK_HAYAT_DOSYASI)

        ortak_gercek = set(train["temiz"]) & set(gercek["temiz"])

        print(f"Gerçek hayat testiyle ortak metin: {len(ortak_gercek)}")

        train = train[~train["temiz"].isin(ortak_gercek)].copy()

    # Eğitim ve test kümelerinin ayrık olduğunu doğrula
    if not set(train["temiz"]).isdisjoint(test["temiz"]):
        raise ValueError("Veri sızıntısı tespit edildi!")

    print("Veri sızıntısı kontrolü tamamlandı.")
    print(f"Temizlenmiş eğitim verisi: {len(train)}")

    if ornek_sayisi and len(train) > ornek_sayisi:
        train, _ = train_test_split(
            train, train_size=ornek_sayisi, stratify=train["label"],
            random_state=RANDOM_STATE,
        )
    return train.reset_index(drop=True), test.reset_index(drop=True), ornek_mi


def veriyi_incele(train, test):
    print("=== Veri Seti ===")
    print(f"Eğitim: {len(train)} cümle, test: {len(test)} cümle")
    print("Eğitim sınıf dağılımı:")
    print(train["label"].value_counts().to_string())
    if "dataset" in train:
        print("Kaynaklara göre dağılım:")
        print(train["dataset"].value_counts().to_string())
    print(f"Ortalama uzunluk: {train['temiz'].str.len().mean():.0f} karakter\n")


def ozellik_cikarici(kelime=False):
    """TF-IDF özellik çıkarıcısını döndürür.

    Türkçe eklemeli bir dil olduğu için temel olarak karakter n-gramları
    (2-5 harflik parçalar) kullanıyoruz: "güzeldi", "güzelmiş" gibi farklı
    ekli biçimler aynı kökü paylaştıkları için birbirine yaklaşır.

    kelime=True ise bunlara kelime ve kelime ikilisi (örn. "fena değil")
    özellikleri de eklenir. Böylece model iki kelimelik kalıpları da görür.
    """
    karakter = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
        min_df=2, max_features=300_000,
    )
    if not kelime:
        return karakter
    kelimeler = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
        min_df=2, max_features=200_000,
    )
    return FeatureUnion([("karakter", karakter), ("kelime", kelimeler)])


def modelleri_kur(kelime=False):
    """Aynı TF-IDF özellikleriyle 3 farklı sınıflandırıcı."""
    return {
        "Naive Bayes": make_pipeline(ozellik_cikarici(kelime), ComplementNB()),
        "Lojistik Regresyon": make_pipeline(
            ozellik_cikarici(kelime), LogisticRegression(max_iter=200, class_weight="balanced")
        ),
        "Lineer SVM": make_pipeline(
            ozellik_cikarici(kelime), LinearSVC(class_weight="balanced")
        ),
    }


def modelleri_karsilastir(modeller, train, cv_ornek):
    """Hız için eğitimin bir alt kümesinde 3 katlı çapraz doğrulama yapar."""
    if len(train) > cv_ornek:
        alt, _ = train_test_split(
            train, train_size=cv_ornek, stratify=train["label"], random_state=RANDOM_STATE
        )
    else:
        alt = train
    print(f"=== Çapraz Doğrulama (3 kat, makro F1, {len(alt)} cümle) ===")
    sonuc = {}
    for ad, model in modeller.items():
        skor = cross_val_score(model, alt["temiz"], alt["label"], cv=3, scoring="f1_macro")
        sonuc[ad] = skor.mean()
        print(f"{ad:20s} F1: {skor.mean():.3f}  (std: {skor.std():.3f})")
    print()
    return sonuc


def degerlendir(ad, model, train, test):
    model.fit(train["temiz"], train["label"])
    tahmin = model.predict(test["temiz"])
    print(f"=== Test Sonucu: {ad} ===")
    print(f"Makro F1: {f1_score(test['label'], tahmin, average='macro'):.3f}")
    print(classification_report(test["label"], tahmin, zero_division=0))

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        test["label"], tahmin, ax=ax, cmap="Purples", normalize="true",
        values_format=".2f",
    )
    ax.set_title(f"Karışıklık Matrisi - {ad}")
    fig.tight_layout()
    fig.savefig(CIKTI_KLASORU / "karisiklik_matrisi.png", dpi=150)
    plt.close(fig)

    if "dataset" in test:
        dogru = pd.Series(tahmin == test["label"].values, index=test.index)
        kaynak = dogru.groupby(test["dataset"]).agg(["mean", "size"])
        print("=== Kaynağa göre doğruluk ===")
        print(kaynak.rename(columns={"mean": "doğruluk", "size": "cümle"}).round(3).to_string())
        print()
    return model


def en_etkili_ifadeleri_ciz(train, n=12):
    """Lojistik regresyonda her duyguyu en çok işaret eden karakter parçalarını çizer."""
    model = make_pipeline(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 1), min_df=2),
        LogisticRegression(max_iter=200),
    )
    model.fit(train["temiz"], train["label"])
    kelimeler = model[0].get_feature_names_out()
    siniflar = model[1].classes_
    katsayi = model[1].coef_

    fig, eksenler = plt.subplots(1, len(siniflar), figsize=(4.5 * len(siniflar), 5))
    for ax, sinif, k in zip(eksenler, siniflar, katsayi):
        en_iyi = pd.Series(k, index=kelimeler).nlargest(n).sort_values()
        en_iyi.plot.barh(ax=ax, color="#7b4fa3")
        ax.set_title(f"{sinif}")
    fig.suptitle("Her duyguyu en çok işaret eden kelimeler")
    fig.tight_layout()
    fig.savefig(CIKTI_KLASORU / "etkili_kelimeler.png", dpi=150)
    plt.close(fig)


def gercek_hayat_testi(model):
    """Kısa, günlük cümlelerden oluşan küçük bir test setiyle ölçer.

    Büyük test setindeki cümleler uzun ve çoğu Vikipedi'den ya da ürün
    yorumlarından geliyor. Bu set, modelin günlük konuşma diline ne kadar
    genellenebildiğini görmek için elle hazırlandı.
    """
    if not GERCEK_HAYAT_DOSYASI.exists():
        return
    df = pd.read_csv(GERCEK_HAYAT_DOSYASI, encoding="utf-8")
    df["label"] = df["label"].map(lambda e: ETIKETLER.get(e, e))
    df["tahmin"] = model.predict(df["text"].map(temizle))
    df["dogru"] = df["label"] == df["tahmin"]

    print(f"=== Gerçek Hayat Testi ({len(df)} kısa cümle) ===")
    print(f"Doğruluk: {df['dogru'].mean():.3f}  ({df['dogru'].sum()}/{len(df)})")
    print(f"Makro F1: {f1_score(df['label'], df['tahmin'], average='macro'):.3f}")
    print("Sınıflara göre doğruluk:")
    print(df.groupby("label")["dogru"].mean().round(2).to_string())
    yanlislar = df[~df["dogru"]]
    if len(yanlislar):
        print("Yanlış bilinen cümleler:")
        for _, r in yanlislar.iterrows():
            print(f"  [{r['label']:7s} -> {r['tahmin']:7s}] {r['text']}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Türkçe duygu analizi")
    parser.add_argument("--ornek", type=int, default=100_000,
                        help="Eğitimde kullanılacak en fazla cümle sayısı (0 = hepsi)")
    parser.add_argument("--cv-ornek", type=int, default=20_000,
                        help="Çapraz doğrulamada kullanılacak cümle sayısı")
    parser.add_argument("--kelime", action="store_true",
                        help="Karakter özelliklerine kelime ve kelime ikilisi özelliklerini ekle")
    args = parser.parse_args()

    CIKTI_KLASORU.mkdir(exist_ok=True)
    MODEL_KLASORU.mkdir(exist_ok=True)

    train, test, _ = veriyi_yukle(args.ornek)
    veriyi_incele(train, test)

    modeller = modelleri_kur(args.kelime)
    print(f"Özellikler: karakter{' + kelime' if args.kelime else ''}\n")
    cv = modelleri_karsilastir(modeller, train, args.cv_ornek)
    en_iyi = max(cv, key=cv.get)
    model = degerlendir(en_iyi, modeller[en_iyi], train, test)
    en_etkili_ifadeleri_ciz(train)
    gercek_hayat_testi(model)

    joblib.dump(model, MODEL_KLASORU / "duygu_modeli.joblib", compress=3)
    print(f"\nGrafikler '{CIKTI_KLASORU}', model '{MODEL_KLASORU}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
