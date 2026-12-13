"""Proje ortamında çalıştırılır. Ara veriyi yalnızca yerel çalışma klasörüne yazar."""
import sys, os, re, json
from pathlib import Path
import pandas as pd
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
os.chdir(root)
sys.path.insert(0,str(root))
from main import veriyi_yukle, csv_oku, GERCEK_HAYAT_DOSYASI, ETIKETLER, temizle

train,test,sample=veriyi_yukle(30000)
extra=csv_oku(Path("data/gunluk_turkce_240.csv"))
train=pd.concat([train,extra],ignore_index=True)
assert not sample and len(train)==30240 and len(test)==48920
daily=csv_oku(GERCEK_HAYAT_DOSYASI)
human=pd.read_csv("data/dogal_dil_adaylari.csv")
human=human[(human.etiket_onayi=="onaylandı") & (human.eslesen_dosyalar=="yok")].copy()
human["label"]=human.onerilen_etiket.map(ETIKETLER)
human["temiz"]=human.text.map(temizle)
fresh=csv_oku(Path("degerlendirme/anahtar.csv"))
assert (len(daily),len(human),len(fresh))==(45,10,60)
def norm(text):
    text=re.sub(r'https?://\S+|www\.\S+|@\w+', ' ',text,flags=re.I)
    return re.sub(r'\s+', ' ',re.sub(r'\s+([.,!?;:])',r'\1',text)).strip()
seen=set(train.temiz)
with out.open("w",encoding="utf8") as f:
    for name,g in [('egitim',train),('gunluk',daily),('dogal',human),('yeni',fresh),('ana',test)]:
        if name!='egitim':
            assert seen.isdisjoint(g.temiz)
        print(name,len(g))
        for t,l in zip(g.text,g.label):
            assert l in ETIKETLER.values()
            f.write(json.dumps([name,norm(t),l],ensure_ascii=False)+'\n')
