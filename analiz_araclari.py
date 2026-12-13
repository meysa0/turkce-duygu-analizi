from io import BytesIO
from pathlib import Path
import json
import csv
import subprocess
import os
import zipfile
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

ROOT = Path(__file__).resolve().parent
LABELS = ["Olumlu", "Nötr", "Olumsuz"]
CONFIG = ROOT / "bert_yerel.json"

def yerel_bert():
    if not CONFIG.exists():
        return False
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    return Path(cfg["python"]).is_file() and (Path(cfg["model"])/"model.safetensors").is_file()

def bert_var():
    from importlib.util import find_spec
    return yerel_bert() or all(find_spec(m) is not None for m in ("torch", "transformers"))

def bert(metin):
    if not yerel_bert():
        from bert_tahmin import tahmin, hub_modeli
        try:
            labels, scores = tahmin(metin, *hub_modeli())
        except Exception as exc:
            raise RuntimeError("BERTurk yüklenemedi. Bağlantıyı kontrol et veya Hibrit SVM seç.") from exc
        return pd.DataFrame(scores, columns=labels)[LABELS]
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    run = subprocess.run([cfg["python"], str(ROOT/"bert_tahmin.py"), cfg["model"]],
        input=json.dumps(metin), capture_output=True, timeout=600, encoding="utf-8",
        env={**os.environ,"PYTHONUTF8":"1","HF_HUB_OFFLINE":"1"})
    if run.returncode:
        raise RuntimeError("BERTurk başlatılamadı. Yerel Python ortamını ve modeli kontrol et.")
    labels, scores = json.loads(run.stdout)
    return pd.DataFrame(scores,columns=labels)[LABELS]

def oku(data, name):
    if len(data)>10*1024**2:
        raise ValueError("En fazla 10 MB dosya yükleyebilirsin.")
    if name.lower().endswith(".xlsx"):
        with zipfile.ZipFile(BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist())>60*1024**2:
                raise ValueError("Excel dosyası açıldığında 60 MB sınırını aşıyor.")
        df=pd.read_excel(BytesIO(data),engine="openpyxl",dtype=str,keep_default_na=False,nrows=5001)
    else:
        try:
            text=data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text=data.decode("cp1254")
        header=text.splitlines()[0] if text else ""
        try:
            sep=csv.Sniffer().sniff(header,delimiters=",;\t").delimiter
        except csv.Error:
            sep=","
        from io import StringIO
        df=pd.read_csv(StringIO(text),sep=sep,dtype=str,keep_default_na=False,nrows=5001,
                       skip_blank_lines=False,index_col=False)
    if df.empty or len(df)>5000:
        raise ValueError("İlk satır sütun adlarını içermeli. 1–5.000 veri satırı kullan.")
    df.columns=df.columns.map(str)
    return df.fillna("")

def ozet(df, modeller):
    return pd.DataFrame({m:df[m].value_counts().reindex(LABELS,fill_value=0)
                         for m in modeller}).rename_axis("Duygu").reset_index()

def excel(df, modeller):
    kitap=Workbook()
    kitap.remove(kitap.active)
    for ad,tablo in [("Özet",ozet(df,modeller)),("Tahminler",df)]:
        sh=kitap.create_sheet(ad)
        for row in [list(tablo.columns),*tablo.values.tolist()]:
            sh.append([ILLEGAL_CHARACTERS_RE.sub("",v) if isinstance(v,str) else v for v in row])
        for row in sh.iter_rows():
            for cell in row:
                if isinstance(cell.value,str):
                    cell.data_type="s"
                if cell.row==1:
                    cell.font=Font(color="FFFFFF",bold=True)
                    cell.fill=PatternFill("solid",fgColor="253653")
                    sh.column_dimensions[cell.column_letter].width=68 if cell.value=="Metin" else 21
        sh.freeze_panes="A2"
        sh.auto_filter.ref=sh.dimensions
    buf=BytesIO()
    kitap.save(buf)
    return buf.getvalue()
