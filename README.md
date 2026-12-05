<h1 align="center">Görüntü İşleme · AR-GE AI Kulübü</h1>

<p align="center">
Pikselden YOLO'ya: çalıştırılabilir dersler, gerçek çıktılar, canlı kamera demoları ve bir gerçek hayat projesi.<br>
<img src="projeler/gimbal_takip_simulasyonu/ciktilar/takip.gif" width="480" alt="Gimbal takip simülasyonu (temsili İHA görüntüsü)"><br><sub>Simülasyon: temsili İHA görüntüsünde araç takibi (gerçek çekim değil)</sub>
</p>

> [!TIP]
> **Hızlı demo** (Windows, Anaconda Prompt; kurulum yapılmışsa):
> ```bat
> conda activate cv
> cd %USERPROFILE%\Documents\goruntu-isleme-ai-kulubu
> python dersler\03_klasik_goruntu_isleme\klasik_cv.py
> ```
>
> **Komut yazmadan: `demo.bat`**
> 1. Dosya Gezgini'nde repo klasörünü (`Belgeler\goruntu-isleme-ai-kulubu`) aç.
> 2. **`demo.bat`** dosyasına çift tıkla. Siyah bir pencere açılır; `cv` ortamını kendisi etkinleştirir ve numaralı bir menü gösterir.
> 3. Demonun numarasını yaz (ör. `3` ya da `K2`) ve Enter'a bas.
> 4. Bitince çıktı klasörü kendiliğinden açılır. Enter ile menüye dönersin, `0` ile çıkarsın.
>
> Bunun için bir kez kurulum (`cv` ortamı + `pip install -r requirements.txt`) yapılmış olmalı. Ayrıntılar: [NASIL_CALISTIRILIR.md](NASIL_CALISTIRILIR.md#demobat-ile-tek-tıkla-çalıştırma)

Bu repo, kulübün görüntü işleme ekibi için hazırlandı. Her ders tek bir Python scripti; çalıştırınca kendi klasöründeki `ciktilar/` altına görselleri ve sonuç tablolarını üretiyor. **Buradaki bütün görseller bu scriptlerle üretildi.**

**Nereden başlamalı?** Dersleri 01'den 06'ya sırayla oku. Her dersin klasöründe bir **README** (ne yaptık, sonuçlar) ve bir **Soru-Cevap** sayfası (akla takılabilecek sorular, sade örneklerle) var. Hiç yapay zekâ bilmiyorsan bile 01'den başlarsan takip edebilirsin.

Kaynaklar: [AI Engineering from Scratch · Image Fundamentals](https://aiengineeringfromscratch.com/learn/computer-vision/image-fundamentals) ve [DavidLandup0/dl4cv](https://github.com/DavidLandup0/dl4cv) (dl4cv Keras kullanıyor; buradaki dersler aynı konuların PyTorch / OpenCV / Ultralytics karşılığı).

## Dersler

| # | Ders | Kaynak | Öne çıkan sonuç | Süre (CPU) |
|---|---|---|---|---|
| 01 | [Görüntü temelleri](dersler/01_goruntu_temelleri/) | Image Fundamentals | Görüntü = 512×512×3 tensör; ön işleme gidiş-dönüş farkı **0** | 3 sn |
| 02 | [Konvolüsyon ve filtreler](dersler/02_konvolusyon_ve_filtreler/) | dl4cv 03 | Sıfırdan `conv2d` = OpenCV (fark **0,0**) | 5 sn |
| 03 | [Klasik görüntü işleme](dersler/03_klasik_goruntu_isleme/) | Image Fundamentals, dl4cv 07 | Para sayma: eşikleme 21 → Hough **24/24** | 5 sn |
| 04 | [İlk CNN](dersler/04_ilk_cnn/) | dl4cv 04 | Fashion-MNIST **%87,2**, 94K parametre, Grad-CAM | 2-3 dk |
| 05 | [Transfer learning](dersler/05_transfer_learning/) | dl4cv 06 | 100 görüntüyle ince ayar **%90,6** (sıfırdan %76,7) | 15-20 dk |
| 06 | [Nesne tespiti · YOLOv8](dersler/06_nesne_tespiti_yolo/) | dl4cv 10-11 | A: sıfırdan, 40 epoch → mAP@0.5 **0,964** · B: COCO'dan transfer, **3 epoch → 0,960** | ~45 dk (A) |

| 01 · Renk uzayları | 02 · Filtreler | 03 · Para sayma |
|---|---|---|
| <img src="dersler/01_goruntu_temelleri/ciktilar/renk_uzaylari.png" width="280"> | <img src="dersler/02_konvolusyon_ve_filtreler/ciktilar/filtreler.png" width="280"> | <img src="dersler/03_klasik_goruntu_isleme/ciktilar/para_sayma.png" width="280"> |
| **04 · Grad-CAM** | **05 · Transfer learning** | **06 · YOLOv8** |
| <img src="dersler/04_ilk_cnn/ciktilar/gradcam.png" width="280"> | <img src="dersler/05_transfer_learning/ciktilar/etiket_sayisi_vs_dogruluk.png" width="280"> | <img src="dersler/06_nesne_tespiti_yolo/a_sifirdan/ciktilar/video_tespit.gif" width="280"> |

## Kendi kameranda dene

Bilgisayarının kamerasıyla canlı çalışan iki demo ([`kendi_kameranda_dene/`](kendi_kameranda_dene/)):

| Demo | Ne yapıyor? |
|---|---|
| [Yüz tespiti (Haar Cascade)](kendi_kameranda_dene/1_yuz_tespiti_haar/) | Kameradaki yüzleri (istersen gözleri de) kutu içine alır |
| [Renk analizi](kendi_kameranda_dene/2_renk_analizi/) | Kameradaki kırmızı, yeşil ve mavi nesneleri bulup kutu içine alır |

## Projeler: gerçek hayatta nerede kullanılıyor?

Derslerde öğrendiklerimizin gerçek bir projede nasıl kullanıldığına örnek olarak, hâlâ geliştirdiğim **hedef takip eden gimbal** projesinin ([ai-target-tracking-gimbal](https://github.com/Hazi-0/ai-target-tracking-gimbal)) Python simülasyonunu ekledim. Gerçek sistem ESP32-CAM + STM32 + servolarla çalışıyor; buradaki ise donanımsız, tamamen Python'da çalışan ikizi.

| Proje | Ne yapıyor? | Sonuç |
|---|---|---|
| [Gimbal takip simülasyonu](projeler/gimbal_takip_simulasyonu/) | Temsili bir İHA görüntüsünde yoldaki aracı bulur, görüntü merkezine olan hatayı CRC-8'li UART paketiyle gönderir, pan/tilt PID ile kamerayı çevirip hedefi ortada tutar | Takip hatası P: 29 px → **PID: 11 px**; CRC bozuk paketlerin **8/8**'ini yakaladı |

## Kurulum ve çalıştırma

> **Windows + Anaconda için adım adım rehber: [NASIL_CALISTIRILIR.md](NASIL_CALISTIRILIR.md)** (beklenen çıktılar ve sık hatalar dahil)

```bash
git clone https://github.com/Hazi-0/goruntu-isleme-ai-kulubu
cd goruntu-isleme-ai-kulubu
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate  (veya: conda create -n cv python=3.11)
pip install -r requirements.txt

python dersler/01_goruntu_temelleri/goruntu_temelleri.py
python dersler/02_konvolusyon_ve_filtreler/konvolusyon_filtreler.py
python dersler/03_klasik_goruntu_isleme/klasik_cv.py
python dersler/04_ilk_cnn/ilk_cnn.py
python dersler/05_transfer_learning/transfer_learning.py      # 04'ün ağırlıklarını kullanır
python dersler/06_nesne_tespiti_yolo/veri_uret.py
python dersler/06_nesne_tespiti_yolo/egit.py --mod sifirdan  # A: sıfırdan (GPU varsa: --device 0)
python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod sifirdan
python dersler/06_nesne_tespiti_yolo/egit.py --mod coco      # B: COCO'dan transfer learning
python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod coco
python dersler/06_nesne_tespiti_yolo/karsilastir.py
python projeler/gimbal_takip_simulasyonu/gimbal_takip_sim.py
```

Veri setleri (`data/`) ve model ağırlıkları (`*.pt`) git'e eklenmez; scriptler indirir veya üretir.

## Repo yapısı

```
├── dersler/
│   ├── 01_goruntu_temelleri/        README.md · SORU_CEVAP.md · goruntu_temelleri.py · ciktilar/
│   ├── 02_konvolusyon_ve_filtreler/
│   ├── 03_klasik_goruntu_isleme/
│   ├── 04_ilk_cnn/
│   ├── 05_transfer_learning/
│   └── 06_nesne_tespiti_yolo/       veri_uret.py · egit.py · tahmin_et.py · karsilastir.py
│       ├── a_sifirdan/              sıfırdan eğitim çıktıları
│       └── b_transfer_coco/         COCO'dan transfer learning çıktıları
├── kendi_kameranda_dene/            canlı kamera demoları (yüz tespiti, renk analizi)
├── projeler/
│   └── gimbal_takip_simulasyonu/
├── data/                            (git dışı) veri setleri
├── NASIL_CALISTIRILIR.md            Windows + Anaconda adım adım rehber
├── demo.bat                         çift tıkla, menüden demo seç
└── requirements.txt
```

## dl4cv'de neredeyiz?

| dl4cv dersi | Konu | Durum |
|---|---|---|
| 03 | CNN rehberi | ✅ [02](dersler/02_konvolusyon_ve_filtreler/) |
| 04 | İlk CNN | ✅ [04](dersler/04_ilk_cnn/) |
| 05 | Overfitting | Kısmen (veri artırma, dropout [04](dersler/04_ilk_cnn/)'te) |
| 06 | Transfer learning | ✅ [05](dersler/05_transfer_learning/) |
| 07 | Meme kanseri sınıflandırma | Kısmen (klasik patoloji segmentasyonu [03](dersler/03_klasik_goruntu_isleme/)'te) |
| 08 | İleri mimariler (ResNet, EfficientNet…) | Sırada |
| 10–11 | Nesne tespiti, YOLO | ✅ [06](dersler/06_nesne_tespiti_yolo/) |
| 13 | DeepLabV3+ segmentasyon | Sırada |

