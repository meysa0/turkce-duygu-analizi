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


from main import temizle, ETIKETLER
aday = pd.read_csv("data/dogal_dil_adaylari.csv")
aday = aday[(aday.etiket_onayi == "onaylandı") & (aday.eslesen_dosyalar == "yok")].copy()
aday["temiz"] = aday.text.map(temizle)
aday["label"] = aday.onerilen_etiket.map(ETIKETLER)
assert len(aday)==10 and aday.label.notna().all()
for grup in (birlikte, test, gunluk):
    assert set(aday.temiz).isdisjoint(grup.temiz)
for ad, hibrit in [("Karakter",False),("Hibrit",True)]:
    model=modelleri_kur(kelime=hibrit)["Lineer SVM"]
    model[-1].set_params(random_state=42)
    model.fit(birlikte.temiz,birlikte.label)
    for isim, grup in [("Günlük",gunluk),("Doğal",aday),("Ana test",test)]:
        grup[ad]=model.predict(grup.temiz)
        dogru=grup.label==grup[ad]
        print(ad,isim,int(dogru.sum()),len(grup),f"Makro F1 {f1_score(grup.label,grup[ad],average='macro'):.5f}")
        if isim=="Ana test":
            print(dogru.groupby(grup.dataset).mean())
        else:
            print(dogru.groupby(grup.label).sum())
print(gunluk.loc[gunluk.Karakter!=gunluk.Hibrit,["text","label","Karakter","Hibrit"]].to_string(index=False))
print(aday[["text","label","Karakter","Hibrit"]].to_string(index=False))
