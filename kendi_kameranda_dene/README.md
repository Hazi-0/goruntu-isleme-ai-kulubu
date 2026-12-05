# Kendi Kameranda Dene

Bu klasördeki iki demo, bilgisayarının kamerasıyla **canlı** çalışıyor. Çıktı dosyası üretmiyorlar; sonucu doğrudan ekranda görüyorsun.

| Bölüm | Ne yapıyor? | İlgili ders |
|---|---|---|
| [1 · Yüz tespiti (Haar Cascade)](1_yuz_tespiti_haar/) | Kameradaki yüzleri (istersen gözleri de) yeşil kutuya alır | [03 · Klasik görüntü işleme](../dersler/03_klasik_goruntu_isleme/) |
| [2 · Renk analizi](2_renk_analizi/) | Kameradaki kırmızı, yeşil ve mavi bölgeleri bulup kutu içine alır | [01 · Görüntü temelleri](../dersler/01_goruntu_temelleri/) (renk uzayları) |

## Çalıştırma (Anaconda Prompt)

```bat
conda activate cv
cd %USERPROFILE%\Documents\goruntu-isleme-ai-kulubu
python kendi_kameranda_dene\1_yuz_tespiti_haar\yuz_tespiti.py
python kendi_kameranda_dene\2_renk_analizi\renk_analizi.py
```

`demo.bat` menüsünde de **K1** ve **K2** olarak var.

- Çıkmak için kamera penceresi seçiliyken **q** (ya da ESC) tuşuna bas.
- Birden fazla kameran varsa `--kamera 1` ile diğerini seç.
- "Kamera açılamadı" hatası alırsan Zoom, Teams gibi kamerayı kullanan uygulamaları kapat. Windows'ta *Ayarlar → Gizlilik → Kamera* altında masaüstü uygulamalarının kameraya erişimine izin verildiğinden emin ol.
