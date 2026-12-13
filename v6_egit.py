"""V6 modelini ayrı bir dosyaya kaydet."""
from pathlib import Path
import pandas as pd
import joblib
from main import veriyi_yukle, csv_oku, modelleri_kur

if __name__ == "__main__":
    train, test, sample = veriyi_yukle(30000)
    ek = csv_oku(Path("data/gunluk_turkce_240.csv"))
    grup = pd.concat([train, ek], ignore_index=True)
    assert not sample and len(grup)==30240 and set(grup.temiz).isdisjoint(test.temiz)
    model = modelleri_kur(kelime=True)["Lineer SVM"]
    model[-1].set_params(C=0.25, random_state=42)
    model.fit(grup.temiz, grup.label)
    print("Doğru tahmin", (model.predict(test.temiz)==test.label).sum())
    with Path("model/hibrit_v6.joblib").open("xb") as f:
        joblib.dump(model, f, compress=3)
