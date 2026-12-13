"""Kaydedilmiş modeli tek cümlede dene."""
from pathlib import Path
import re,sys,torch
from transformers import BertTokenizerFast,BertForSequenceClassification
base=Path(__file__).resolve().parent/'model'
tok=BertTokenizerFast.from_pretrained(str(base),local_files_only=True)
model=BertForSequenceClassification.from_pretrained(str(base),local_files_only=True,use_safetensors=True).eval()
def tahmin(metin):
    metin=re.sub(r'https?://\S+|www\.\S+|@\w+', ' ',metin,flags=re.I)
    metin=re.sub(r'\s+', ' ',re.sub(r'\s+([.,!?;:])',r'\1',metin)).strip()
    if not metin:
        return "Lütfen bir cümle yaz."
    with torch.inference_mode():
        skor=model(**tok(metin,return_tensors="pt",max_length=96,truncation=True)).logits
    return model.config.id2label[skor.argmax().item()]
if __name__=='__main__':
    print(tahmin(' '.join(sys.argv[1:]) or input('Cümle > ')))
