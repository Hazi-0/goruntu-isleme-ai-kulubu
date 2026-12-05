# Nasıl Çalıştırılır? (Windows + Anaconda, adım adım)

Bu rehber hiç kurulum yapmamış birinin, repodaki her dersi kendi bilgisayarında çalıştırıp aynı çıktıları alması için yazıldı.

## 0. Bir kez yapılacaklar

1. **Git** kurulu değilse: <https://git-scm.com/download/win> (kurulumda her şeyi varsayılan bırak).
2. **Anaconda** zaten kurulu. Başlat menüsünden **Anaconda Prompt**'u aç. Aşağıdaki bütün komutlar bu pencereye yazılacak.

## 1. Repoyu indir

```bat
cd %USERPROFILE%\Documents
git clone https://github.com/Hazi-0/goruntu_-sleme_ai_kulubu
cd goruntu_-sleme_ai_kulubu
```

> Repoyu daha önce indirdiysen güncellemek için: `git pull`

## 2. Python ortamını kur (~5-10 dk, bir kez)

```bat
conda create -n cv python=3.11 -y
conda activate cv
pip install -r requirements.txt
```

Her yeni Anaconda Prompt penceresinde önce `cd %USERPROFILE%\Documents\goruntu_-sleme_ai_kulubu` ve `conda activate cv` yazman yeterli.

Kontrol: `python -c "import cv2, torch, ultralytics; print(cv2.__version__)"` → `4.x` yazmalı.

## 3. Dersleri sırayla çalıştır

> **Kısa yol:** repo klasöründeki `demo.bat` dosyasına çift tıkla. Ortamı kendisi etkinleştirir, numaralı menüden dersi seçersin, bitince çıktı klasörünü açar.

Her komut, o dersin klasöründeki `ciktilar\` klasörüne görselleri yazar. Klasörü açmak için: `start dersler\01_goruntu_temelleri\ciktilar`

| # | Komut | Süre | Ekranda göreceğin | Oluşan dosyalar |
|---|---|---|---|---|
| 01 | `python dersler\01_goruntu_temelleri\goruntu_temelleri.py` | 3 sn | `Şekil (H, W, C): (512, 512, 3)` ve `Gidiş-dönüş maks fark: 0` | `kanallar.png`, `renk_uzaylari.png`, `interpolasyon.png` |
| 02 | `python dersler\02_konvolusyon_ve_filtreler\konvolusyon_filtreler.py` | 5 sn | `Sıfırdan conv2d vs cv2.filter2D maks fark: 0.0` | `filtreler.png`, `gurultu_giderme.png` |
| 03 | `python dersler\03_klasik_goruntu_isleme\klasik_cv.py` | 5 sn | `Hough ile bulunan bozuk para: 24`, `Bulunan yüz: 1` | `para_sayma.png`, `renk_segmentasyonu.png`, `yuz_tespiti.png`, `orb_eslesme.png` |
| 04 | `python dersler\04_ilk_cnn\ilk_cnn.py` | 2-5 dk | Her epoch'ta doğruluk; sonda ~`test doğruluğu 0.87` | `egitim_egrisi.png`, `karisiklik_matrisi.png`, `gradcam.png`, … ve `kucuk_cnn.pt` |
| 05 | `python dersler\05_transfer_learning\transfer_learning.py` | 15-25 dk | 18 satır sonuç, sonda iki tablo | `etiket_sayisi_vs_dogruluk.png`, `ogrenme_egrileri.png`, `sonuclar.md` |
| G | `python projeler\gimbal_takip_simulasyonu\gimbal_takip_sim.py` | 20 sn | `PID   ort. takip hatası: 11.4px` | `takip.gif`, `takip_hatasi.png` |

- Ders 04 ilk çalıştırmada Fashion-MNIST'i (~30 MB) internetten indirir.
- **Ders 05, Ders 04'ün kaydettiği modeli kullanır**: önce 04'ü çalıştır.

## 4. YOLO (Ders 06): iki bölüm

Ders iki bölümden oluşuyor: **A** modeli sıfırdan eğitir, **B** COCO'da önceden eğitilmiş modelden başlar (transfer learning).

```bat
python dersler\06_nesne_tespiti_yolo\veri_uret.py

rem Bölüm A: sıfırdan
python dersler\06_nesne_tespiti_yolo\egit.py --mod sifirdan --epochs 10
python dersler\06_nesne_tespiti_yolo\tahmin_et.py --mod sifirdan

rem Bölüm B: COCO'dan transfer learning (internet gerekir)
python dersler\06_nesne_tespiti_yolo\egit.py --mod coco
python dersler\06_nesne_tespiti_yolo\tahmin_et.py --mod coco
python dersler\06_nesne_tespiti_yolo\karsilastir.py
```

| Adım | Ne yapar? | Süre |
|---|---|---|
| `veri_uret.py` | `data\sentetik_tespit\` altına 1.400 görüntü + etiket üretir | 30 sn |
| `egit.py --mod ...` | YOLOv8n'i eğitir. Ekranda her epoch için `mAP50` sütununu izle | İşlemcide epoch başına ~1 dk |
| `tahmin_et.py --mod ...` | Eğitilen modelle tespit görselleri, tablo ve GIF üretir | 30 sn |
| `karsilastir.py` | A ve B'yi epoch epoch yan yana koyar | birkaç sn |

- Hızlı deneme için `--epochs 10` yeterli. Repodaki sonuçlar `--epochs 40` (varsayılan) ile alındı (~45 dk).
- Ekran kartın (NVIDIA) varsa `--device 0` ekle, dakikalar içinde biter.
- Çıktılar: A için `dersler\06_nesne_tespiti_yolo\a_sifirdan\ciktilar\`, B için `dersler\06_nesne_tespiti_yolo\b_transfer_coco\ciktilar\`. Eğitimin tüm grafikleri: `dersler\06_nesne_tespiti_yolo\calismalar\`.
- `demo.bat` menüsünde 7-8 Bölüm A'yı, 9 Bölüm B'yi çalıştırır.

## 5. Sık karşılaşılan sorunlar

| Hata | Çözüm |
|---|---|
| `'conda' is not recognized` | Normal CMD yerine **Anaconda Prompt** kullan |
| `module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5 kurulmuş: `pip uninstall -y opencv-python opencv-python-headless` sonra `pip install "opencv-python<5"` |
| `FileNotFoundError: ... kucuk_cnn.pt` | Ders 05'ten önce Ders 04'ü çalıştır |
| `best.pt` bulunamadı | `tahmin_et.py`'den önce `egit.py`'nin bitmesini bekle |
| Türkçe karakterler bozuk görünüyor | Anaconda Prompt'ta önce `chcp 65001` yaz |
| Çok yavaş | Ders 05'te `adim=400` değerini, YOLO'da `--epochs`'u düşür |
