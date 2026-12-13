"""Ön işleme fonksiyonu (temizle) için birim testleri."""

from main import temizle, turkce_kucult


def test_turkce_kucuk_harf():
    assert turkce_kucult("IŞIK İSTANBUL") == "ışık istanbul"


def test_baglanti_ve_kullanici_adi_silinir():
    assert temizle("@ahmet bak https://ornek.com/x www.site.com güzel") == "bak güzel"


def test_noktalama_oncesi_bosluk_silinir():
    # Nötr cümlelerin çoğu " ." ile bittiği için bu boşluk modele ipucu veriyordu.
    assert temizle("Ürün çok güzel .") == temizle("Ürün çok güzel.")


def test_fazla_bosluklar_tek_bosluga_iner():
    assert temizle("  Ürün    çok   güzel  ") == "ürün çok güzel"
