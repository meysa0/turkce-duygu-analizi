"""Türkçe Duygu Analizi - Streamlit arayüzü

Önce modeli eğit:   python main.py --ornek 30000
Sonra çalıştır:     streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from main import temizle

MODEL_YOLU = Path(__file__).parent / "model" / "duygu_modeli.joblib"
SIMGE = {"Olumlu": "😊", "Olumsuz": "😞", "Nötr": "😐"}
ORNEKLER = {
    "Olumlu örnek": "Ürün harika, çok memnun kaldım, tavsiye ederim",
    "Olumsuz örnek": "Berbat bir deneyimdi, kesinlikle almayın",
    "Nötr örnek": "Şehir, deniz seviyesinden yaklaşık iki yüz metre yüksektedir",
}


@st.cache_resource(show_spinner="Model yükleniyor...")
def modeli_yukle():
    return joblib.load(MODEL_YOLU)


def skorlari_hesapla(model, metin):
    """Her sınıf için model skorunu döndürür (olasılık değil, göreli güç)."""
    x = [temizle(metin)]
    if hasattr(model, "decision_function"):
        skor = model.decision_function(x)[0]
    else:
        skor = model.predict_proba(x)[0]
    return pd.Series(skor, index=model.classes_)


st.set_page_config(page_title="Türkçe Duygu Analizi", page_icon="💬")
st.title("💬 Türkçe Duygu Analizi")
st.write("Bir Türkçe cümle yaz, model duygusunu tahmin etsin: olumlu, olumsuz ya da nötr.")

if not MODEL_YOLU.exists():
    st.error("Eğitilmiş model bulunamadı. Önce `python main.py --ornek 30000` komutunu çalıştır.")
    st.stop()

model = modeli_yukle()

if "cumle" not in st.session_state:
    st.session_state["cumle"] = ""
sutunlar = st.columns(len(ORNEKLER))
for sutun, (ad, metin) in zip(sutunlar, ORNEKLER.items()):
    if sutun.button(ad):
        st.session_state["cumle"] = metin

cumle = st.text_area("Cümle", key="cumle", height=120, placeholder="Cümleyi buraya yaz...")

if st.button("Tahmin et", type="primary"):
    if not cumle.strip():
        st.info("Önce bir cümle yaz.")
    else:
        skorlar = skorlari_hesapla(model, cumle)
        etiket = skorlar.idxmax()
        mesaj = f"{SIMGE.get(etiket, '')} {etiket}"
        {"Olumlu": st.success, "Olumsuz": st.error}.get(etiket, st.info)(mesaj)
        st.bar_chart(skorlar)
        st.caption("Çubuklar modelin her sınıf için verdiği skoru gösterir (olasılık değildir). En yüksek olan seçilir.")

st.divider()
st.caption(
    "Not: Model, nötr sınıfı büyük ölçüde Vikipedi tarzı resmi cümlelerden öğrendi. "
    "Kısa bilgi cümlelerinde ve karışık duygulu cümlelerde yanılabilir."
)
