"""Türkçe duygu analizi • streamlit run app.py"""
from pathlib import Path
import hashlib
from subprocess import TimeoutExpired
import joblib
import pandas as pd
import streamlit as st
import altair as alt
from main import temizle
from analiz_araclari import bert_var, bert, oku, excel, ozet, LABELS

ROOT=Path(__file__).resolve().parent
SVM=ROOT/"model/hibrit_v6.joblib"
AD="Hibrit SVM"
if not SVM.exists():
    SVM=ROOT/"model/duygu_modeli.joblib"
    AD="SVM"
BERT="BERTurk"
IKI="Karşılaştır"

ORNEK=["İyi ki bu kitabı almışım.","Kutu masanın üzerinde.","Yemek soğuk geldi."]
st.set_page_config(page_title="Türkçe Duygu Analizi",page_icon="💬",layout="centered")

@st.cache_resource
def yukle(yol, zaman):
    return joblib.load(yol)

def analiz(metinler, modeller):
    veri=[temizle(t) for t in metinler]
    satirlar=[i for i,t in enumerate(veri) if t]
    if not satirlar:
        raise ValueError("Bağlantı ve kullanıcı adları dışında en az bir metin gerekli.")
    if any(len(t)>30000 for t in metinler):
        raise ValueError("Metin başına en fazla 30.000 karakter kullan.")
    sonuc=pd.DataFrame({"Sıra":range(1,len(veri)+1),"Metin":metinler})
    skorlar={}
    for m in modeller:
        if m==BERT:
            skor=bert([metinler[i] for i in satirlar])
        else:
            model=yukle(str(SVM),SVM.stat().st_mtime_ns)
            fn=model.decision_function if hasattr(model,"decision_function") else model.predict_proba
            skor=pd.DataFrame(fn([veri[i] for i in satirlar]),columns=model.classes_)[LABELS]
        skorlar[m]=skor
        sonuc[m]="Atlandı"
        sonuc.loc[satirlar,m]=skor.idxmax(axis=1).tolist()
    if len(modeller)==2:
        sonuc["Karşılaştırma"]="Atlandı"
        sonuc.loc[satirlar,"Karşılaştırma"]=["Aynı" if sonuc.at[i,AD]==sonuc.at[i,BERT] else "Farklı" for i in satirlar]
    return sonuc,skorlar

def calistir(metinler,modeller):
    try:
        with st.spinner("Metinler inceleniyor…"):
            return analiz(metinler,modeller)
    except TimeoutExpired:
        st.error('İşlem süre sınırını aştı. Daha küçük bir dosya dene.')
        st.stop()
    except (ValueError,RuntimeError,TimeoutError,OSError) as e:
        st.error(str(e))
        st.stop()

from collections import Counter
import re


RENK=["#17AC88","#8896AF","#ED725D"]
st.html("""
<style>
.stApp {--vurgu:#7564E5;--cizgi:rgba(145,147,182,.25);background-image:radial-gradient(ellipse at 50% 0%,rgba(121,102,229,.08),transparent 55%);}
.stMainBlockContainer{max-width:940px;padding:3.7rem 1.35rem 2rem;}
[data-testid=stHeader]{background:transparent;height:2.75rem}
[data-testid=stToolbar]{background:transparent}
[data-testid=stMainBlockContainer] [data-testid=stVerticalBlock]{gap:.78rem}
.marka{display:flex;gap:13px;align-items:center;margin-bottom:6px}
.marka strong{font-size:clamp(21px,4.1vw,32px);line-height:1.15;letter-spacing:-.9px}
.ses{background:linear-gradient(140deg,#9885ff,#5540c4);border-radius:14px;width:46px;height:46px;display:flex;align-items:center;justify-content:center;gap:3px;box-shadow:0 4px 16px #7564e536}
.ses i{width:3px;border-radius:6px;background:white}
.stRadio [role=radiogroup]{display:flex;gap:5px;background:rgba(133,131,174,.09);border:1px solid var(--cizgi);padding:4px;border-radius:14px;flex-wrap:nowrap}
.stRadio label[data-testid=stRadioOption]{flex:1;justify-content:center;margin:0!important;padding:7px 2px;border-radius:10px;cursor:pointer}
.stRadio label[data-testid=stRadioOption]>div:first-of-type>div:first-child:not([data-testid]){display:none}
.stRadio label[data-testid=stRadioOption] p{font-size:14px;font-weight:550}
.stRadio label[data-testid=stRadioOption]:has(:checked){background:#6454cf;color:white}
.stRadio label[data-testid=stRadioOption]:focus-within{outline:2px solid #9586ee}
.stTabs [data-baseweb=tab-list]{gap:22px}
.stTabs [data-baseweb=tab][aria-selected=true]{color:inherit;font-weight:650}
.stTabs [data-baseweb=tab-highlight]{background:#8676ee}
.stTabs [role=tabpanel]{padding-top:12px}
.stButton button,.stDownloadButton button{border-radius:10px;border-color:var(--cizgi)}
.stButton button[kind=primary]{color:white;background:#6454cf;border-color:#6454cf;font-weight:600}
.stButton button[kind=primary]:hover{background:#5141be}
.stTextArea [data-baseweb=textarea]{border-radius:14px;border-color:var(--cizgi)}
.stTextArea textarea{font-size:17px;padding:15px}
[data-testid=stMetric]{border:1px solid var(--cizgi);border-radius:14px;padding:14px 18px}
.resultgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(126px,1fr));gap:12px}
.pred{padding:15px 18px;border:1px solid var(--cizgi);border-radius:14px}
.pred b{display:block;margin-top:4px;font-size:22px}
.pred small{font-weight:600}
.pred i{display:inline-block;height:10px;width:10px;border-radius:50%;margin-right:8px}
@media(max-width:680px){.stMainBlockContainer{padding:3.25rem 1rem 1rem}.ses{height:36px;width:36px;border-radius:11px}.stRadio label[data-testid=stRadioOption] p{font-size:13px}.stRadio label[data-testid=stRadioOption]{padding:5px 0}.stButton button p{font-size:13px}}
.stRadio [role=radiogroup]{width:100%}
.stRadio [role=radiogroup]>div{display:flex;width:100%;gap:4px}
.stRadio label[data-testid=stRadioOption]{min-width:0;align-items:center}
.stRadio label[data-testid=stRadioOption]:has(:checked) *{color:#fff!important}
.stTabs [role=tab][aria-selected=true] p{color:inherit;font-weight:700}
.stRadio label[data-testid=stRadioOption]>div:first-of-type{justify-content:center;width:100%}
.stTabs [role=tablist] [data-baseweb=tab-highlight]{background:#8976ef}
</style>
<div class="marka"><div class="ses" aria-hidden="true"><i style="height:9px"></i><i style="height:20px"></i><i style="height:27px"></i><i style="height:16px"></i><i style="height:9px"></i></div>
<strong role="heading" aria-level="1">Türkçe Duygu Analizi</strong></div>
""")
secenek=[AD] if SVM.is_file() else []
if bert_var():
    secenek.append(BERT)
if len(secenek)==2:
    secenek.append(IKI)
if not secenek:
    st.error("Kullanılabilir model bulunamadı.")
    st.stop()
secim=st.radio("Model",secenek,width="stretch",index=0,horizontal=True,label_visibility="collapsed")
modeller=[AD,BERT] if secim==IKI else [secim]
tek,toplu,basari=st.tabs(["Tek cümle","Toplu analiz","Performans"])

def ornek_sec(t):
    st.session_state.cumle=t
    st.session_state.pop("tek_sonuc",None)

def renk():
    return alt.Color("Duygu:N",scale=alt.Scale(domain=LABELS,range=RENK),
                     legend=alt.Legend(orient="bottom",title=None))

with tek:
    cumle=st.text_area("Cümle",key="cumle",height=104,label_visibility="collapsed",
                       placeholder="Duygusunu merak ettiğin cümleyi yaz…")
    with st.container(horizontal=True,vertical_alignment="center",gap="xsmall"):
        tahmin=st.button("Tahmin et",type="primary",icon=":material/arrow_forward:")
        for etiket,ornek in zip(LABELS,ORNEK):
            st.button(etiket,on_click=ornek_sec,args=(ornek,),help=f"Örnek metni kullan • {ornek}")
    anahtar=(secim,cumle)
    if tahmin:
        st.session_state.tek_sonuc=(anahtar,calistir([cumle],modeller))
    if st.session_state.get("tek_sonuc",(None,))[0]==anahtar:
        sonuc,skorlar=st.session_state.tek_sonuc[1]
        kartlar=[]
        for m in modeller:
            etiket=sonuc.at[0,m]
            renk_kodu=RENK[LABELS.index(etiket)]
            kartlar.append(f'<div class="pred"><small>{m}</small><b><i style="background:{renk_kodu}"></i>{etiket}</b></div>')
        st.html('<div class="resultgrid">'+"".join(kartlar)+'</div>')
        if len(modeller)==2 and sonuc.at[0,AD]!=sonuc.at[0,BERT]:
            st.caption("Modeller farklı tahminlerde bulundu. Karışık duygular için cümlenin bölümlerini ayrı ayrı dene.")
        with st.expander("Sınıf skorlarını incele"):
            for m in modeller:
                st.write(m)
                tablo=pd.DataFrame({"Duygu":LABELS,"Skor":skorlar[m].iloc[0].values})
                st.altair_chart(alt.Chart(tablo).mark_bar().encode(
                    y=alt.Y("Duygu:N",sort=LABELS,title=None),x="Skor:Q",
                    color=renk().legend(None),tooltip=["Duygu",alt.Tooltip("Skor:Q",format=".3f")]).properties(height=100),width="stretch")
            st.caption("En yüksek skor seçilir. Skorlar olasılık değildir. Farklı modellerin skorları doğrudan karşılaştırılamaz.")
    else:
        st.caption("Örnekleri denemek için Olumlu, Nötr veya Olumsuz düğmelerinden birini seç.")
    if BERT in modeller:
        st.caption("BERTurk ilk 96 tokenı işler. İlk yükleme zaman alabilir. [Model kartı](https://huggingface.co/meysa0/berturk-turkce-duygu-analizi)")

def grafikler(sonuc,modeller):
    uzun=ozet(sonuc,modeller).melt("Duygu",var_name="Model",value_name="Sayı")
    st.subheader("Duygu dağılımı")
    tur=st.selectbox("Grafik",["Sütun","Halka"],label_visibility="collapsed")
    if tur=="Sütun":
        grafik=alt.Chart(uzun).mark_bar(cornerRadiusTopLeft=5,cornerRadiusTopRight=5).encode(
            x=alt.X("Model:N",title=None,axis=alt.Axis(labelAngle=0)),xOffset="Duygu:N",
            y=alt.Y("Sayı:Q",axis=alt.Axis(tickMinStep=1)),color=renk(),tooltip=["Model","Duygu","Sayı"])
        st.altair_chart(grafik.properties(height=195),width="stretch")
    else:
        for col,m in zip(st.columns(len(modeller)),modeller):
            col.write(m)
            col.altair_chart(alt.Chart(uzun[uzun.Model==m]).mark_arc(innerRadius=54,outerRadius=86).encode(
                theta="Sayı:Q",color=renk(),tooltip=["Duygu","Sayı"]).properties(height=184),width="stretch")
    with st.expander("En sık kullanılan kelimeler"):
        dur={"bir","bu","ve","ile","ama","için","çok","da","de","ben","şu","gibi","daha","var","olan","ise","olarak","kadar"}
        kelimeler=Counter(w for t in sonuc.loc[sonuc[modeller[0]]!="Atlandı","Metin"]
                          for w in re.findall(r"[a-zçğıöşü]{3,}",temizle(t)) if w not in dur)
        if kelimeler:
            tablo=pd.DataFrame(kelimeler.most_common(10),columns=["Kelime","Adet"])
            st.altair_chart(alt.Chart(tablo).mark_bar(color="#8676ee",cornerRadiusEnd=4).encode(
                y=alt.Y("Kelime:N",sort="-x",title=None),x=alt.X("Adet:Q",axis=alt.Axis(tickMinStep=1)),
                tooltip=["Kelime","Adet"]).properties(height=26*len(tablo)),width="stretch")
            st.caption("Bazı yaygın sözcükler ve üç harften kısa kelimeler hariç tutulur. Ekli biçimler ayrı sayılır.")
        else:
            st.caption("Sayılabilecek kelime bulunamadı.")



with toplu:
    st.caption("CSV veya Excel (.xlsx) • İlk sayfa • En fazla 5.000 satır ve 10 MB")
    st.download_button("Örnek CSV indir",("metin\n"+"\n".join(ORNEK)).encode("utf-8-sig"),"ornek.csv","text/csv")
    f=st.file_uploader("Dosya seç",type=["csv","xlsx"])
    if f is not None:
        data=f.getvalue()
        try:
            df=oku(data,f.name)
        except Exception as e:
            st.error(str(e) if type(e)==ValueError else "Dosya okunamadı. Başlıkları ve dosya biçimini kontrol et.")
            st.stop()
        hedef=next((i for i,c in enumerate(df.columns) if c.lower() in {"text","metin","yorum","cümle"}),0)
        sutun=st.selectbox("Metin sütunu",df.columns,index=hedef)
        st.caption(f"{len(df)} satır • İlk üç kayıt")
        st.dataframe(df[[sutun]].head(3),hide_index=True)
        key=(hashlib.sha256(data).hexdigest(),sutun,secim)
        if st.button("Dosyayı analiz et",type="primary"):
            sonuc,_=calistir(df[sutun].astype(str).tolist(),modeller)
            st.session_state.rapor=(key,sonuc)
        if st.session_state.get("rapor",(None,))[0]==key:
            sonuc=st.session_state.rapor[1]
            sayi=int((sonuc[modeller[0]]!="Atlandı").sum())
            cols=st.columns(3 if len(modeller)==2 else 2)
            cols[0].metric("Analiz edilen",sayi)
            cols[1].metric("Atlanan",len(df)-sayi)
            if len(modeller)==2:
                cols[2].metric("Farklı tahmin",int((sonuc["Karşılaştırma"]=="Farklı").sum()))
            if sayi<len(df):
                st.caption("Temizleme sonrası boş kalan metinler dağılıma dahil edilmedi.")
            grafikler(sonuc,modeller)
            goster=sonuc
            if len(modeller)==2 and st.checkbox("Yalnızca farklı tahminleri göster"):
                goster=sonuc[sonuc["Karşılaştırma"]=="Farklı"]
            st.dataframe(goster,hide_index=True)
            st.download_button("Tüm sonuçları Excel olarak indir",excel(sonuc,modeller),
                "duygu_raporu.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.session_state.pop("rapor",None)

with basari:
    st.subheader("Model karşılaştırması")
    st.caption("Sabit deney sonuçları • 30.240 eğitim örneği • Doğru tahmin oranı")
    tablolar=["Ana test","Günlük dil","Sentetik","Kullanıcı"]
    adet=[48920,45,60,10]
    d=pd.DataFrame({"Veri seti":tablolar,"Cümle":adet,"Hibrit SVM":[45971,35,43,5],"BERTurk":[46979,41,52,5]})
    v=d.melt(["Veri seti","Cümle"],var_name="Model",value_name="Doğru")
    v["Doğruluk"]=v["Doğru"]/v["Cümle"]
    st.altair_chart(alt.Chart(v).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Veri seti:N",sort=tablolar,title=None),yOffset="Model:N",
        x=alt.X("Doğruluk:Q",title=None,axis=alt.Axis(format=".0%"),scale=alt.Scale(domain=[0,1])),
        color=alt.Color("Model:N",scale=alt.Scale(domain=["Hibrit SVM","BERTurk"],range=["#8676ee","#17AC88"]),legend=alt.Legend(orient="bottom",title=None)),
        tooltip=["Model","Doğru","Cümle",alt.Tooltip("Doğruluk:Q",format=".2%")]).properties(height=240),width="stretch")
    st.caption("Aşağıdaki sayılar doğru tahmin adetleridir.")
    st.dataframe(d,hide_index=True)
    st.caption("Küçük setlerin sonuçları genel performansı temsil etmeyebilir. 60 cümlelik set yapay zekâ ile oluşturuldu.")
