"""Proje ana klasöründen çalıştırın. Model dosyalarına yazmaz."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path.cwd()))
from main import veriyi_yukle, csv_oku, modelleri_kur, GERCEK_HAYAT_DOSYASI

train, test, ornek = veriyi_yukle(30000)
gunluk = csv_oku(GERCEK_HAYAT_DOSYASI)
ek = csv_oku(Path("data/gunluk_turkce_120.csv"))
assert not ornek and len(train) == 30000 and len(gunluk) == 45
assert len(ek) == 120 and ek.label.value_counts().to_dict() == {"Olumlu":40,"Olumsuz":40,"Nötr":40}
assert set(ek.temiz).isdisjoint(train.temiz)
birlikte = pd.concat([train, ek], ignore_index=True)
for veri in (test, gunluk):
    assert set(birlikte.temiz).isdisjoint(veri.temiz)

for ad, veri in [("Temel", train), ("Ek verili", birlikte)]:
    model = modelleri_kur()["Lineer SVM"]
    model[-1].set_params(random_state=42)
    model.fit(veri.temiz, veri.label)
    for isim, grup in [("Günlük", gunluk), ("Ana test", test)]:
        tahmin = model.predict(grup.temiz)
        dogru = grup.label == tahmin
        print(ad, isim, int(dogru.sum()), len(grup), f"Doğruluk %{dogru.mean()*100:.3f}",
              f"Makro F1 {f1_score(grup.label, tahmin, average='macro'):.5f}")
        if isim == "Günlük":
            print(dogru.groupby(grup.label).sum())
            gunluk[ad] = tahmin
        else:
            print(dogru.groupby(grup.dataset).mean())
print("Tahmini değişen günlük cümleler")
print(gunluk.loc[gunluk["Temel"] != gunluk["Ek verili"], ["text","label","Temel","Ek verili"]].to_string(index=False))
