"""Proje ana klasöründen çalıştırın. Model dosyalarına yazmaz."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path.cwd()))
from main import veriyi_yukle, csv_oku, modelleri_kur, GERCEK_HAYAT_DOSYASI

train, test, ornek = veriyi_yukle(30000)
gunluk = csv_oku(GERCEK_HAYAT_DOSYASI)
ek = csv_oku(Path("data/gunluk_turkce_240.csv"))
assert not ornek and len(train) == 30000 and len(gunluk) == 45
assert len(ek) == 240 and ek.label.value_counts().to_dict() == {"Olumlu":80,"Olumsuz":80,"Nötr":80}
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

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from main import ozellik_cikarici

# Gerçek veriden ayrılan kısım yalnızca C seçimi için kullanılır.
alt, kontrol = train_test_split(train, test_size=6000, random_state=42, stratify=train.label)
alt = pd.concat([alt, ek], ignore_index=True)
tfidf = ozellik_cikarici(kelime=True)
x = tfidf.fit_transform(alt.temiz)
xv = tfidf.transform(kontrol.temiz)
def svm(c):
    return LinearSVC(C=c, class_weight="balanced", random_state=42)
skorlar = {}
for c in [0.25, 1., 4.]:
    tahmin = svm(c).fit(x, alt.label).predict(xv)
    skorlar[c] = f1_score(kontrol.label, tahmin, average="macro")
    print(f"Doğrulama C={c} F1={skorlar[c]:.6f}")
en_iyi = max(skorlar, key=skorlar.get)
print("Seçilen C", en_iyi)
del x, xv, tfidf
tfidf = ozellik_cikarici(kelime=True)
x = tfidf.fit_transform(birlikte.temiz)
modeller = {c:svm(c).fit(x,birlikte.label) for c in sorted({1., en_iyi})}
for ad, grup in [("Günlük",gunluk),("Doğal",aday),("Ana test",test)]:
    xt = tfidf.transform(grup.temiz)
    for c, model in modeller.items():
        pred=model.predict(xt)
        dogru=pred==grup.label
        print(ad, "C", c, int(dogru.sum()), len(grup), "F1",round(f1_score(grup.label,pred,average="macro"),6))
        print(dogru.groupby(grup.dataset if ad=="Ana test" else grup.label).agg(["sum","size"]))
        if ad!="Ana test":
            grup[str(c)] = pred
    if ad!="Ana test":
        print(grup.loc[grup[str(en_iyi)]!=grup.label,["text","label",str(en_iyi)]].to_string(index=False))
