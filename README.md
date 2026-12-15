# Türkçe Duygu Analizi

[![Testler](https://github.com/meysa0/turkce-duygu-analizi/actions/workflows/testler.yml/badge.svg)](https://github.com/meysa0/turkce-duygu-analizi/actions/workflows/testler.yml)

Türkçe yorumları **olumlu**, **olumsuz** veya **nötr** olarak sınıflandıran Streamlit uygulaması. Tek bir cümleyi inceleyebilir, CSV veya Excel dosyası yükleyebilir ve modellerin hangi yorumlarda farklı karar verdiğini görebilirsiniz.

[Hugging Face modeli](https://huggingface.co/meysa0/berturk-turkce-duygu-analizi) · [Canlı demo](https://apb3elsuatecbisvea9rrw.streamlit.app) · [Kurulum](#kurulum) · [Deney sonuçları](#deney-sonuçları) · [BERTurk eğitimi](berturk/README.md) · [Testler](#testler)

> Hızlı bir deneme için **Hibrit SVM** seçin. **Karşılaştır** seçeneği iki modelin kararlarını yan yana gösterir. İlk BERTurk isteğinde yaklaşık 443 MB ağırlık indirilir.

## Bir boşluk tahmini değiştirir mi?

İlk deneyde model, “Ürün çok güzel.” cümlesini **olumlu**, “Ürün çok güzel .” biçimini ise **nötr** olarak sınıflandırdı. Eğitim örnekleminde nötr cümlelerin %98,92’si boşluk ve noktayla bitiyordu. Olumlu cümlelerde bu oran %0,67, olumsuzlarda %0,46 idi.

Aynı 45 cümleyi iki noktalama biçimiyle sınadığımızda **42 tahmin değişti**. Noktalama işaretlerinden önceki boşlukları temizleyip modeli yeniden eğittikten sonra iki biçim de aynı girdiye dönüştü ve değişen tahmin sayısı sıfıra indi. Bununla birlikte noktasız cümlelerin sonuna nokta eklemek 10 tahmini değiştirdi. Bu deney, biçimsel ipuçlarının sonuçları nasıl etkileyebildiğini gösteriyor.

## Deney sonuçları

Hibrit SVM ve BERTurk aynı 30.240 eğitim örneğini kullandı. Aşağıda doğruluk ve makro F1 birlikte veriliyor. Makro F1, üç sınıfın F1 puanlarına eşit ağırlık verir.

| Değerlendirme seti | Cümle | SVM doğruluk | BERTurk doğruluk | SVM makro F1 | BERTurk makro F1 |
|---|---:|---:|---:|---:|---:|
| Ana test | 48.920 | %93,97 | **%96,03** | 0,9032 | **0,9319** |
| Günlük dil | 45 | %77,78 | **%91,11** | 0,7654 | **0,9117** |
| Sentetik değerlendirme | 60 | %71,67 | **%86,67** | 0,7181 | **0,8688** |
| Kullanıcı örnekleri | 10 | %50,00 | %50,00 | **0,3758** | 0,2778 |

![Dört değerlendirme setinde Hibrit SVM ile BERTurk doğrulukları](sonuclar/model_karsilastirma.png)

BERTurk ana testte 46.979, SVM 45.971 doğru tahmin üretti. **Kullanıcı örneklerinde iki model de 5/10 doğru tahmin yaptı.** BERTurk bu gruptaki üç nötr cümleyi de olumlu sınıflandırdı. Küçük gruplardaki sonuçlar tek bir cümleyle bile belirgin biçimde değişebilir.

### Veri ve değerlendirme yöntemi

- **Kaynak** — [winvoker Türkçe duygu analizi veri seti](https://www.kaggle.com/datasets/winvoker/turkishsentimentanalysisdataset). Girdi alanları `text`, `label` ve `dataset`. Etiketler `Positive`, `Negative` ve `Notr`.
- **Temizlik** — Bağlantılar ve kullanıcı adları kaldırılır. Boşluklar standartlaştırılır. Aynı temizlenmiş metne farklı etiketler verilen kayıtlar çıkarılır, tekrarlar tekilleştirilir. Ana testte ve 45 cümlelik günlük dil setinde yer alan metinler eğitimden çıkarılır. Benzer anlamlı cümleler bu kontrolden geçebilir.
- **Eğitim** — Tabakalı örneklemle seçilen 30.000 kayıt, [240 sentetik örnekle](data/gunluk_turkce_240.csv) birleştirilir. Her duygu için 80 ek örnek vardır. Önceki 60 ve 120 satırlık dosyalar ayrı deney sürümleridir ve toplama dahil edilmez.
- **Hibrit SVM** — Türkçeye uygun küçük harf dönüşümü, karakter (2–5) ve kelime (1–2) n-gramları, TF-IDF ve sınıf ağırlıklı LinearSVC kullanılır. Eğitimden ayrılan 6.000 cümlede `C = 0.25, 1, 4` karşılaştırıldı. En yüksek doğrulama makro F1 değeri 0,9057 ile `C = 0.25` ayarında elde edildi.
- **BERTurk** — Büyük ve küçük harf ayrımı korunur. Son dört kodlayıcı bloğu, havuzlama katmanı ve sınıflandırıcı iki tur eğitildi. Uzun metinler özel tokenlar dahil 96 tokenla sınırlıdır. [Eğitim ayrıntıları](berturk/README.md) ve [karışıklık matrisleri](berturk/sonuc.json) depoda yer alır.

### Sonuçları yorumlarken

Nötr örneklerin büyük bölümü Vikipedi kaynaklıdır. Günlük dilde nötr bir mesaj, ansiklopedi cümlesinden farklı görünebilir. Ayrıca “Kargo gecikti ama ürün harika” gibi bir yorumda tek etiket iki farklı görüşü tam olarak yansıtamaz.

Günlük dil seti geliştirme sırasında tekrar kullanıldı. 60 cümlelik [değerlendirme seti](degerlendirme/README.md) sentetiktir. Puanlar ilk etiket anahtarıyla hesaplandı. İnceleme dosyasındaki 6 etiket kullanıcıdan, 54 etiket aynı anahtardan geldi. Bu nedenle setin tamamı için bağımsız insan doğrulaması yapılmadı. Birbirinden farklı testlerin puanları ayrı raporlanır.

## Gerçek TikTok yorumları testi

Modeller, glutensiz yemek içerikleri paylaşan bir TikTok hesabındaki ([@glutenfreerumeysa](https://www.tiktok.com/@glutenfreerumeysa)) 15 videonun altına yazılmış gerçek yorumlarla da sınandı. Boş, yalnızca emoji ya da yalnızca kullanıcı etiketi içeren yorumlar çıkarıldıktan sonra **102 yorum** kaldı: 57 olumlu, 34 nötr ve 11 olumsuz. Etiketler tek kişi tarafından, model tahminleri görülmeden belirlendi. Yorumlar başka kişilere ait olduğu için ham metinler depoya eklenmedi.

| Model | Doğruluk | Makro F1 | Nötr F1 | Olumlu F1 | Olumsuz F1 |
|---|---:|---:|---:|---:|---:|
| Hibrit SVM | %60,78 | **0,5572** | **0,292** | 0,713 | **0,667** |
| BERTurk | %60,78 | 0,4384 | 0,056 | **0,777** | 0,483 |
| Her yoruma “olumlu” diyen taban çizgisi | %55,88 | 0,2390 | 0 | 0,717 | 0 |

- **Nötr sınıfı en zor sınıf oldu.** Gerçek yorumlardaki nötr mesajların çoğu soru ya da istekti. BERTurk 34 nötr yorumdan yalnızca 1’ini, Hibrit SVM 7’sini doğru sınıflandırdı. Eğitimdeki nötr örneklerin büyük bölümü Vikipedi cümlesi olduğu için modeller soru biçimindeki günlük mesajları çoğunlukla olumlu sandı.
- **Sıralama tersine döndü.** Ana testte önde olan BERTurk, bu sette makro F1’de Hibrit SVM’nin gerisinde kaldı.
- **İki model de taban çizgisini yalnızca 4,9 puan geçti.** Ana testteki yüksek başarı, gerçek sosyal medya yorumlarına aynı ölçüde taşınmadı.

Örneklem küçük ve sınıflar dengesiz olduğu için bu sonuçlar kesin bir sıralama değil, yön gösteren bir bulgudur. BERTurk tahminleri [canlı demodaki](https://apb3elsuatecbisvea9rrw.streamlit.app) modelle (revizyon `7fb0525`) alındı.

## Kurulum

Yerel deneylerde Python 3.13 ve scikit-learn 1.10.0 kullanıldı. Aşağıdaki PowerShell komutlarını proje klasöründe çalıştırın. Zaten kurulu bir ortamınız varsa son komut yeterlidir.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Windows’ta kurulumu tamamladıktan sonra [baslat.cmd](baslat.cmd) dosyasını da kullanabilirsiniz.

**Model seçimi.** Uygulama varsa `model/hibrit_v6.joblib` dosyasını, aksi hâlde `model/duygu_modeli.joblib` dosyasını açar. V6 ağırlıkları bu depodadır. BERTurk için geçerli bir yerel yapılandırma varsa o kullanılır. Diğer kurulumlarda uygulama yayımlanan modeli Hugging Face üzerinden indirir ve önbellekte tutar. Metinler uygulama sunucusunda işlenir. Hugging Face erişilemediğinde Hibrit SVM tek başına kullanılabilir.

| Sekme | Kullanım |
|---|---|
| Tek cümle | Metni yazın, modeli seçin ve **Tahmin et** düğmesine basın. Sınıf skorları olasılık değildir. |
| Toplu analiz | CSV veya XLSX yükleyin, metin sütununu seçin. İlk sayfa, en çok 5.000 veri satırı ve 10 MB desteklenir. Boş kalan satırlar işaretlenir. |
| Performans | Yukarıdaki deneylerin sabit sonuçlarını inceleyin. Yüklediğiniz dosya bu değerleri değiştirmez. |

Toplu analizde duygu dağılımını ve sık geçen kelimeleri görebilir, farklı tahminleri filtreleyebilirsiniz. Excel raporunda özet ve tüm satırların tahminleri ayrı sayfalardadır.

## Testler

`tests/` klasöründeki testler her push'ta GitHub Actions ile otomatik çalışır.

- **Ön işleme:** Türkçe küçük harf dönüşümü, bağlantı ve kullanıcı adı temizliği, noktalama öncesi boşluklar.
- **Model davranışı:** Açık olumlu ve olumsuz cümleler, olumsuzlama ("güzel" → "hiç güzel değil") ve biçim değişikliklerine (boşluk, büyük harf, bağlantı, kullanıcı adı) karşı tutarlılık.
- **Bilinen sınırlılıklar** `xfail` ile işaretlidir: sona nokta eklemek bazı tahminleri hâlâ Nötr'e çeviriyor ve kısa günlük nötr cümleler tanınmıyor. Bu testler bir gün geçmeye başlarsa uyarı verir.

```bash
pip install -r requirements-test.txt
python -m pytest
```

## Deneyleri yeniden çalıştırma

Kaggle arşivindeki `train.csv` ve `test.csv` dosyalarını `data/` klasörüne yerleştirin. Büyük veri dosyaları Git dışında tutulur. Komutları proje kökünden çalıştırın.

| Komut | Amaç |
|---|---|
| `python deney_120.py` | Ek 120 örneğin etkisini ölçer. |
| `python deney_hibrit.py` | Karakter ve hibrit özellikleri aynı eğitim setinde karşılaştırır. |
| `python deney_240.py` | V6 için C değerini doğrulama setinde seçer ve test sonuçlarını yazdırır. |
| `python v6_egit.py` | Hibrit modeli kaydeder. Mevcut V6 dosyasının üzerine yazmaz. |
| `python degerlendirme/karsilastir.py` | V5 ve V6 için 60 cümlelik değerlendirme raporlarını yeniler. |

Bu tabloda `python` etkin sanal ortamın yorumlayıcısıdır. Windows’ta doğrudan `.venv\Scripts\python.exe` kullanılabilir.

> **Başlangıç modeli için uyarı**
> `python main.py --ornek 30000` Naive Bayes, lojistik regresyon ve doğrusal SVM modellerini karşılaştırarak seçilen modeli `model/duygu_modeli.joblib` üzerine yazar. Eğitim dosyası yoksa 60 satırlık örnek veri kullanılır. Kayıtlı modeli korumak için önce yedek alın. Arayüzü açmak için eğitim gerekmez.
