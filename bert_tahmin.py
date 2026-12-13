import json
import re
import sys
import os
from threading import Lock
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast

def temizle(t):
    t = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", t, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"\s+([.,!?;:])", r"\1", t)).strip()


MODEL_ID = "meysa0/berturk-turkce-duygu-analizi"
REVISION = "7fb05258519e5c0d536a3b201991c57996b62360"
kilit = Lock()


def yukle(konum, **ayarlar):
    tok = BertTokenizerFast.from_pretrained(konum, **ayarlar)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    model = BertForSequenceClassification.from_pretrained(
        konum, use_safetensors=True, **ayarlar
    ).eval().to(device)
    return tok, model


@lru_cache(maxsize=1)
def _indir():
    return yukle(MODEL_ID, revision=REVISION, token=False)


def hub_modeli():
    with kilit:
        return _indir()


def tahmin(metin, tok, model):
    sonuc = []
    with kilit, torch.inference_mode():
        for i in range(0, len(metin), 16):
            x = tok([temizle(t) for t in metin[i:i+16]], padding=True,
                    truncation=True, max_length=96, return_tensors="pt").to(model.device)
            sonuc.extend(model(**x).logits.cpu().tolist())
    return [model.config.id2label[i] for i in range(3)], sonuc


if __name__ == "__main__":
    kaynak = yukle(sys.argv[1], local_files_only=True)
    json.dump(tahmin(json.load(sys.stdin), *kaynak), sys.stdout)
