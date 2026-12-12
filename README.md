# Türkçe Duygu Analizi

**[Canlı demo](https://apb3elsuatecbisvea9rrw.streamlit.app)**: uygulamayı tarayıcıdan dene.

Türkçe cümlelerin duygusunu **Olumlu**, **Olumsuz** veya **Nötr** olarak tahmin eden bir makine öğrenmesi projesi.

## Neler yapıyor?

- Türkçe'ye uygun ön işleme: `I/İ` harflerini doğru küçültür, bağlantıları ve @kullanıcı ifadelerini temizler
- Türkçe eklemeli bir dil olduğu için kelime yerine **karakter n-gramlarıyla** (2-5 harf) TF-IDF çıkarır
- 3 modeli karşılaştırır: **Naive Bayes**, **Lojistik Regresyon**, **Lineer SVM** (makro F1 ile)
- En iyi modeli ayrı test verisinde değerlendirir, **kaynağa göre doğruluğu** da gösterir
- Karışıklık matrisi ve her duyguyu en çok işaret eden kelimelerin grafiğini kaydeder

## Veri seti

[Turkish Sentiment Analysis Dataset](https://www.kaggle.com/datasets/winvoker/turkishsentimentanalysisdataset) (winvoker, Kaggle, CC BY-SA). Yaklaşık 490 bin etiketli cümle içerir. `text`, `label` (Positive / Negative / Notr) ve `dataset` (cümlenin kaynağı) sütunları vardır.

**Not:** Nötr cümleler Vikipedi'den, olumlu ve olumsuz cümleler ürün yorumları ve tweetlerden gelir. Nötr sınıf farklı bir yazı türünden geldiği için modelin nötrü ayırması kolaydır. Bu yüzden nötr sınıftaki başarı, gerçek hayattaki nötr yorumlarda aynı olmayabilir.

### Veriyi indirme

1. Kaggle'daki veri setinin sayfasından zip'i indir ve ayıkla.
2. `train.csv` ve `test.csv` dosyalarını `data/` klasörüne koy.

Veri bulunamazsa program, `data/ornek_cumleler.csv` içindeki 60 cümlelik küçük örnekle çalışır. Bu örnek sadece kodu denemek içindir. Büyük veri dosyaları `.gitignore` ile repodan dışarıda tutulur.

## Sonuçlar

`python main.py --ornek 30000` ile elde edildi: 30.000 cümleyle eğitim (olumlu 16.059, nötr 10.487, olumsuz 3.454), 48.948 cümlelik ayrı test verisinde değerlendirme. Lojistik Regresyon ve Lineer SVM'de az örneği olan sınıfı güçlendirmek için `class_weight="balanced"` kullanıldı.

| Model | Çapraz doğrulama makro F1 (3 kat) |
|---|---|
| Naive Bayes | 0.699 |
| Lojistik Regresyon | 0.873 |
| **Lineer SVM** | **0.887** |

Lineer SVM, test verisinde **%94 doğruluk** ve **0.899 makro F1** verdi:

| Sınıf | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| Nötr | 0.99 | 1.00 | 0.99 |
| Olumlu | 0.94 | 0.95 | 0.95 |
| Olumsuz | 0.77 | 0.74 | 0.76 |

Kaynağa göre doğruluk:

| Kaynak | Doğruluk | Cümle |
|---|---|---|
| wiki | 0.997 | 17.049 |
| urun_yorumlari | 0.937 | 23.485 |
| HUMIR | 0.875 | 6.414 |
| magaza_yorumlari | 0.797 | 861 |
| tweet-pn | 0.688 | 1.096 |
| random | 0.465 | 43 |

`class_weight="balanced"` öncesinde olumsuz sınıf için kesinlik 0.83, duyarlılık 0.69, F1 0.75 idi. Ayar duyarlılığı artırdı, kesinliği düşürdü; makro F1 (0.899) değişmedi.

![Karışıklık matrisi](sonuclar/karisiklik_matrisi.png)
![Etkili kelimeler](sonuclar/etkili_kelimeler.png)

## Sınırlılıklar

- **Nötr sınıf aslında "Vikipedi stili" öğreniyor.** Veri setinde nötr cümleler Vikipedi'den, olumlu ve olumsuzlar yorum sitelerinden geliyor. Model nötrü gerçekten "duygu yok" diye değil, resmi ve uzun ansiklopedi diline bakarak ayırıyor. Nötr sınıftaki 0.99 F1 ve wiki kaynağındaki 0.997 doğruluk bu yüzden şişkin. Ayar öncesi denemede "Ankara Türkiye'nin başkentidir" gibi kısa bir bilgi cümlesini model nötr yerine olumlu tahmin etti. Ayardan sonra aynı cümleyi doğru tahmin etti, ancak tek bir örnek sorunun çözüldüğünü göstermez.
- **Olumsuz sınıf en zayıf halka.** Eğitimde en az örneği olan sınıf olduğu için F1 değeri 0.76'da kaldı, olumsuz cümlelerin yaklaşık dörtte biri kaçıyor.
- **Tweetler ve mağaza yorumları** kısa ve gürültülü olduğu için ürün yorumlarına göre daha zayıf sonuç veriyor.
- **Karışık duygulu cümleler** ("kargo geç geldi ama ürün güzel") tek etiketle tam temsil edilemiyor.
- Hız için eğitimde verinin küçük bir kısmı (30.000 cümle) kullanıldı. `--ornek 0` ile tüm veriyle eğitmek sonuçları değiştirebilir.

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python main.py                  # eğitimde en fazla 100.000 cümle kullanır
python main.py --ornek 30000    # daha hızlı deneme
python main.py --ornek 0        # tüm veriyi kullan (yavaş)
```

Grafikler `sonuclar/`, eğitilen model `model/` klasörüne kaydedilir (`.joblib` dosyası).

## Web arayüzü (Streamlit)

Eğitilmiş modeli tarayıcıdan denemek için:

```bash
streamlit run app.py
```

Açılan sayfada bir cümle yaz ya da örnek butonlarından birini seç. Model duyguyu tahmin eder ve her sınıf için skorunu gösterir (skorlar olasılık değildir). Arayüz, `model/duygu_modeli.joblib` dosyasını kullanır. Bu dosya repoda hazırdır; kendin yeniden eğitmek istersen `python main.py` komutunu çalıştır.

## Klasör yapısı

```
turkce-duygu-analizi/
├── main.py
├── app.py
├── requirements.txt
├── data/
│   └── ornek_cumleler.csv
├── sonuclar/
└── model/
    └── duygu_modeli.joblib
```

## Geliştirme fikirleri

- Hiperparametre ayarı (`GridSearchCV`)
- Türkçe için hazır modellerle (örn. BERTurk) karşılaştırmak
