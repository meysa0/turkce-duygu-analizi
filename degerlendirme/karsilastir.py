"""Proje kökünde python degerlendirme/karsilastir.py ile çalıştırılır."""
from pathlib import Path
import sys, re, os
import pandas as pd
from sklearn.metrics import f1_score, ConfusionMatrixDisplay
D = Path(__file__).resolve().parent
os.chdir(D.parent)
sys.path.insert(0,str(D.parent))
from main import temizle, csv_oku, veriyi_yukle, modelleri_kur, ETIKETLER
import matplotlib.pyplot as plt

def anahtar(t):
    return re.sub(r'[^\w]+', ' ', temizle(t)).strip()

def calistir():
    df = pd.read_csv(D/'anahtar.csv')
    assert len(df)==df.id.nunique()==df.text.map(anahtar).nunique()==60
    assert df.label.value_counts().to_dict()=={'Positive':20,'Negative':20,'Notr':20}
    assert (pd.crosstab(df.konu,df.label)==4).all().all()
    df.label=df.label.map(ETIKETLER)
    df['temiz']=df.text.map(temizle)
    train,test,ornek=veriyi_yukle(30000)
    assert not ornek and len(train)==30000
    yeni=set(df.text.map(anahtar))
    assert yeni.isdisjoint(test.text.map(anahtar))
    ozet=[]
    etiketler=['Olumlu','Nötr','Olumsuz']
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    for ax,(ad,n,c) in zip(axes,[('V5',120,1.),('V6',240,0.25)]):
        ek=csv_oku(Path(f'data/gunluk_turkce_{n}.csv'))
        egitim=pd.concat([train,ek],ignore_index=True)
        assert len(egitim)==30000+n and yeni.isdisjoint(egitim.text.map(anahtar))
        model=modelleri_kur(kelime=True)['Lineer SVM']
        model[-1].set_params(C=c,random_state=42)
        model.fit(egitim.temiz,egitim.label)
        df[ad]=model.predict(df.temiz)
        dogru=df[ad]==df.label
        f1=f1_score(df.label,df[ad],average='macro')
        sonuc=dict(model=ad,egitim=len(egitim),C=c,dogru=int(dogru.sum()),toplam=len(df),dogruluk=dogru.mean(),makro_F1=f1)
        sonuc.update(dogru.groupby(df.label).sum().to_dict())
        ozet.append(sonuc)
        print(sonuc)
        ConfusionMatrixDisplay.from_predictions(df.label,df[ad],labels=etiketler,ax=ax,colorbar=False,cmap='Blues',im_kw={'vmin':0,'vmax':20})
        ax.set(xlabel='Tahmin',ylabel='Beklenen etiket',title=f'{ad}   •   {dogru.sum()}/60 doğru   •   Makro F1 {f1:.3f}')
    fig.suptitle('Günlük Türkçe  |  60 sentetik cümle',fontsize=16)
    fig.savefig(D/'matris.png',dpi=160)
    plt.close(fig)
    pd.DataFrame(ozet).to_csv(D/'ozet.csv',index=False,encoding='utf-8-sig')
    df.drop(columns='temiz').to_csv(D/'tahminler.csv',index=False,encoding='utf-8-sig')
    print(pd.crosstab(df.V5==df.label,df.V6==df.label))
if __name__=='__main__':
    calistir()
