# BERTurk eğitimi ve Streamlit bağlantısı

[Proje özeti](../README.md) · [Dört test setinin sonuçları](sonuc.json)

Bu deney [dbmdz/bert-base-turkish-cased](https://huggingface.co/dbmdz/bert-base-turkish-cased/tree/b6e1de16c983e0f2c70664591ea3f22810072608) modelini üç sınıflı Türkçe duygu analizi için uyarlar. Depo, eğitim kodunu ve ölçümleri içerir. Temel ağırlıklar aşağıdaki adımda indirilir. Duygu sınıflandırıcısını eğitim üretir.

## Deney düzeni

- V6 ile aynı 30.000 temel kayıt ve 240 sentetik örnek kullanılır. Küçük harfe dönüştürme uygulanmaz.
- İlk sekiz kodlayıcı bloğu ve gömme katmanı sabittir. Son dört blok, havuzlama katmanı ve sınıflandırıcı iki tur eğitilir.
- AdamW öğrenme oranı gövde için 0,00004, sınıflandırıcı için 0,0002’dir. Grup büyüklüğü 32, sabit tohum 42, azami dizi uzunluğu 96 tokendır. Kayıp hesabı sınıf sıklığının ters kareköküne göre ağırlıklandırılır.
- Testler iki turun sonunda yapılır. Matrislerin satırları beklenen, sütunları tahmin edilen etiketlerdir. Sıralama her matriste `etiketler` alanında verilir.

## Yeniden eğitim

Windows PowerShell’de proje kökünden çalışın. Ana uygulama ortamı ve Kaggle dosyaları hazır olmalıdır. Eğitim komutu CUDA destekli GPU gerektirir. Aşağıdaki sürümler yerel deneyde kullanıldı. Çıktı klasörünü mevcut bir modeli koruyacak şekilde seçin.

```powershell
$calisma = Join-Path (Split-Path (Get-Location).Path -Parent) "berturk-deney"
New-Item -ItemType Directory -Force $calisma | Out-Null
py -3.13 -m venv "$calisma\venv"
$py = Join-Path $calisma "venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install transformers==4.57.3 numpy==2.3.5
& .\.venv\Scripts\python.exe berturk/veri.py . "$calisma\veri.jsonl"
& $py -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('dbmdz/bert-base-turkish-cased',revision='b6e1de16c983e0f2c70664591ea3f22810072608',allow_patterns=['config.json','model.safetensors','vocab.txt','tokenizer_config.json'],local_dir=sys.argv[1])" "$calisma\temel"
& $py berturk/egit.py "$calisma\veri.jsonl" "$calisma\temel" "$calisma\sonuc"
```

Eğitim, `sonuc/model` altına ağırlıkları ve tokenizer dosyalarını, `sonuc/sonuc.json` içine ölçümleri yazar. Ara dosya eğitim ve test metinleri içerir. Bu dosyayı depoya eklemeyin.

## Yayımlanan modeli çalıştırma

[İnce ayarlı model](https://huggingface.co/meysa0/berturk-turkce-duygu-analizi) herkese açıktır. Uygulama, yerel ayar yoksa `7fb05258519e5c0d536a3b201991c57996b62360` sürümünü ilk BERTurk isteğinde indirir. Tekrar eğitim veya hesap anahtarı gerekmez.

## İsteğe bağlı yerel model

Proje kökündeki yerel `bert_yerel.json` dosyası Python yorumlayıcısının ve eğitilmiş model klasörünün mutlak yollarını tutar. İlk kurulumda aynı PowerShell oturumunda aşağıdaki komutu çalıştırın.

```powershell
if (!(Test-Path bert_yerel.json)) {
    @{python=$py; model=(Join-Path $calisma "sonuc\model")} | ConvertTo-Json | Set-Content bert_yerel.json -Encoding UTF8
}
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Önceden yapılandırılmış bir kurulumda yeni modeli kullanmak için mevcut JSON içindeki yolları güncelleyin. Streamlit, [bert_tahmin.py](../bert_tahmin.py) aracılığıyla bu ortamı çağırır. Tahmin için CUDA olmadığında CPU kullanılır. Bağımsız [tahmin.py](tahmin.py) betiği ise model klasörünü kendi yanında arar.
