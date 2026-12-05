# Nasıl Çalıştırılır? (Windows + Anaconda, adım adım)

Bu rehber hiç kurulum yapmamış birinin, repodaki her dersi kendi bilgisayarında çalıştırıp aynı çıktıları alması için yazıldı.

## 0. Bir kez yapılacaklar

1. **Git** kurulu değilse: <https://git-scm.com/download/win> (kurulumda her şeyi varsayılan bırak).
2. **Anaconda** zaten kurulu. Başlat menüsünden **Anaconda Prompt**'u aç. Aşağıdaki bütün komutlar bu pencereye yazılacak.

## 1. Repoyu indir

```bat
cd %USERPROFILE%\Documents
git clone https://github.com/Hazi-0/goruntu-isleme-ai-kulubu
cd goruntu-isleme-ai-kulubu
```

> Repoyu daha önce indirdiysen güncellemek için: `git pull`
>
> **Not:** Repo eskiden `goruntu_-sleme_ai_kulubu` adını taşıyordu. Daha önce o adla indirdiysen klasörün eski adıyla kalır ve sorunsuz çalışır; aşağıdaki komutlarda klasör adını kendi klasörünün adıyla değiştirmen yeterli.

## 2. Python ortamını kur (~5-10 dk, bir kez)

```bat
conda create -n cv python=3.11 -y
conda activate cv
pip install -r requirements.txt
```

Her yeni Anaconda Prompt penceresinde önce `cd %USERPROFILE%\Documents\goruntu-isleme-ai-kulubu` ve `conda activate cv` yazman yeterli.

Kontrol: `python -c "import cv2, torch, ultralytics; print(cv2.__version__)"` → `4.x` yazmalı.

## 3. Dersleri sırayla çalıştır

> **Kısa yol:** Komut yazmak istemiyorsan [`demo.bat` ile tek tıkla çalıştır](#demobat-ile-tek-tıkla-çalıştırma) bölümüne bak.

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

## demo.bat ile tek tıkla çalıştırma

**`demo.bat` nedir?** Repo klasöründe duran küçük bir Windows dosyası. İçinde, normalde Anaconda Prompt'a elle yazdığın komutlar (`conda activate cv`, `cd ...`, `python ...`) hazır olarak yazılı. Çift tıklayınca bu komutları senin yerine çalıştırıyor. Sunumda demoları hızlıca açmak için ideal.

> **Önce bir kez kurulum gerekli:** `cv` ortamı oluşturulmuş ve `pip install -r requirements.txt` yapılmış olmalı (yukarıdaki 1. ve 2. adım). Kurulum yoksa `demo.bat` bunu fark edip ne yapman gerektiğini ekrana yazar.

**Adım adım:**
1. **Dosya Gezgini**'ni aç ve `Belgeler\goruntu-isleme-ai-kulubu` klasörüne git.
2. Klasördeki **`demo.bat`** dosyasına **çift tıkla**. (Dosya uzantıları gizliyse adı sadece `demo` görünür; türü "Windows Toplu İş Dosyası" yazar.)
3. Siyah bir komut penceresi açılır. Dosya önce Anaconda'yı bulup `cv` ortamını **kendisi etkinleştirir**, sonra şu menüyü gösterir:

   ```
   ==============================================
      GÖRÜNTÜ İŞLEME - AR-GE AI KULÜBÜ DEMOLARI
   ==============================================

     1. Görüntü temelleri            (3 sn)
     2. Konvolüsyon ve filtreler     (5 sn)
     3. Klasik görüntü işleme        (5 sn)
     ...
     K1. Yüz tespiti (Haar Cascade)
     K2. Renk analizi (kırmızı / yeşil / mavi)
     0. Çıkış

   Seçiminiz:
   ```
4. Çalıştırmak istediğin demonun **numarasını yaz** (ör. `3` ya da `K2`) ve **Enter**'a bas. Script çalışırken ekranda ne yaptığını yazar.
5. Bitince o dersin **`ciktilar` klasörü kendiliğinden açılır**; görselleri oradan gösterebilirsin. (K1 ve K2 kamera penceresi açar; `q` ile kapatınca menüye dönersin.)
6. Komut penceresinde **Enter**'a basınca menüye dönersin. Çıkmak için **`0`** yaz ve Enter'a bas (ya da pencereyi kapat).

**Sık sorunlar:**
- *Pencere açılıp hemen kapanıyor:* Anaconda Prompt'u açıp `cd %USERPROFILE%\Documents\goruntu-isleme-ai-kulubu` ve `demo.bat` yaz; hata mesajını görürsün.
- *"cv ortamı bulunamadı" yazıyor:* Kurulum adımları (1-2) yapılmamış ya da Anaconda farklı bir klasöre kurulmuş. Anaconda Prompt'tan `conda activate cv` sonra `demo.bat` yazarak da başlatabilirsin.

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

## 5. Kendi kameranda dene (canlı)

```bat
python kendi_kameranda_dene\1_yuz_tespiti_haar\yuz_tespiti.py
python kendi_kameranda_dene\2_renk_analizi\renk_analizi.py
```

Kamera penceresi açılır; kapatmak için pencere seçiliyken **q** tuşuna bas. Dosya üretmezler. `demo.bat` menüsünde **K1** ve **K2**.

## 6. Sık karşılaşılan sorunlar

| Hata | Çözüm |
|---|---|
| `'conda' is not recognized` | Normal CMD yerine **Anaconda Prompt** kullan |
| `module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5 kurulmuş: `pip uninstall -y opencv-python opencv-python-headless` sonra `pip install "opencv-python<5"` |
| `FileNotFoundError: ... kucuk_cnn.pt` | Ders 05'ten önce Ders 04'ü çalıştır |
| `best.pt` bulunamadı | `tahmin_et.py`'den önce `egit.py`'nin bitmesini bekle |
| Türkçe karakterler bozuk görünüyor | Anaconda Prompt'ta önce `chcp 65001` yaz |
| Çok yavaş | Ders 05'te `adim=400` değerini, YOLO'da `--epochs`'u düşür |
| `Kamera 0 açılamadı` | Zoom / Teams gibi kamerayı kullanan uygulamaları kapat; *Ayarlar → Gizlilik → Kamera*'dan masaüstü uygulamalarına izin ver; başka kamera için `--kamera 1` |
| `The function is not implemented ... cvShowImage` | OpenCV'nin pencere açamayan sürümü (headless) kurulmuş: `pip uninstall -y opencv-python-headless` sonra `pip install --force-reinstall "opencv-python<5"` |
