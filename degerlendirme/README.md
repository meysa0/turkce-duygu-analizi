# Günlük Türkçe değerlendirmesi

Bu klasördeki 60 örnek sadece değerlendirme içindir. Eğitim dosyalarına eklemeyin. Cümleler ve ilk etiketler yapay zekâ tarafından oluşturuldu. Gerçek kullanıcı verisini temsil ettiği doğrulanmadı.

## Etiket kontrolü

Önce inceleme.csv dosyasındaki etiket sütununa her cümle için Olumlu, Olumsuz, Nötr veya Belirsiz yazın. Kararsız kaldığınız cümleleri işaretleyin. Daha sonra anahtar.csv ile id üzerinden karşılaştırın. Positive olumlu, Negative olumsuz, Notr nötr anlamına gelir. İnceleme dosyası model puanlarını otomatik değiştirmez. Etiket değişirse eski ve yeni sonuçları ayrı sürümlerde saklayın.

## Yöntem

Ulaşım, alışveriş, teknoloji, ev ve sosyal yaşam için her duygudan dörder örnek seçildi. Her sınıfta 10 cümle noktayla, 2 cümle soru işaretiyle biter. 8 cümlede son işaret yoktur. İlk kontrolde ana eğitim, ana test ve yedi küçük CSV ile küçük harf dönüşümü ve noktalama temizliği sonrası aynı metin bulunmadı. Benzer anlamlı metinler bulunabilir.

Proje kökünde sanal ortam açıkken aşağıdaki komut iki modeli yeniden eğitir. Model dosyasını değiştirmez. Bu klasördeki ozet.csv, tahminler.csv ve matris.png sonuçlarını yeniler.

    python degerlendirme/karsilastir.py

Her iki model de aynı 30.000 temel örneği ve karakter ile kelime TF-IDF kullanan LinearSVC modelini kullanır. V5 için 120 ek örnek ve C=1, V6 için 240 ek örnek ve C=0.25 kullanıldı. İki unsur birlikte değiştiği için fark tek bir nedene bağlanamaz. Sonuçlar main.py ve yerel veri sürümüne bağlıdır.

## İlk sonuçlar

V5 42/60, V6 43/60 doğru tahmin yaptı. İki model de 40 örneği doğru, 15 örneği yanlış sınıflandırdı. Üç örnekte yalnızca V6, iki örnekte yalnızca V5 doğruydu. Bir örneklik net fark genel üstünlük kanıtı değildir. Özet tablosundaki sınıf sütunları 20 üzerinden doğru tahmin sayılarını verir. Matriste satır beklenen sınıfı, sütun tahmini gösterir.

Bu setten hareketle modeli değiştirirseniz seti geliştirme verisi sayın. Nihai başarıyı ayrıca toplanmış, insan etiketli veride ölçün.
