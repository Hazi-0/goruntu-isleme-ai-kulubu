# Görüntü İşleme — AR-GE AI Kulübü

Takım sunumu için hazırlanan, **çalıştırılabilir** görüntü işleme / bilgisayarlı görü demoları.
Her script `outputs/` klasörüne sunumda kullanılan görselleri üretir. İnternet gerektiren tek şey
Fashion-MNIST veri setinin ilk indirilmesidir (demo 04).

Kaynaklar:
- [AI Engineering from Scratch — Image Fundamentals](https://aiengineeringfromscratch.com/learn/computer-vision/image-fundamentals)
- [DavidLandup0/dl4cv — Practical Deep Learning for Computer Vision](https://github.com/DavidLandup0/dl4cv)

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Demolar

| Script | Ne gösteriyor? | Süre | Ana çıktı |
|---|---|---|---|
| `demos/01_goruntu_temelleri.py` | Görüntü = sayı tensörü; RGB kanalları, gri/HSV/YCbCr, RGB↔BGR hatası, interpolasyon, HWC→CHW + ImageNet normalizasyonu | ~3 sn | `01_*.png` |
| `demos/02_konvolusyon_filtreler.py` | Sıfırdan konvolüsyon (OpenCV ile birebir aynı sonuç), bulanıklaştırma, keskinleştirme, Sobel, Canny, median ile gürültü giderme | ~5 sn | `02_*.png` |
| `demos/03_klasik_cv.py` | Derin öğrenmesiz CV: Hough ile para sayma (24/24), HED renk uzayıyla patoloji segmentasyonu, Haar Cascade yüz tespiti, ORB eşleme | ~5 sn | `03_*.png` |
| `demos/04_ilk_cnn.py` | PyTorch ile küçük CNN (94K parametre), Fashion-MNIST'te 4 epoch'ta ~%87 test doğruluğu; karışıklık matrisi, öğrenilen filtreler, öznitelik haritaları, Grad-CAM | ~2-3 dk (CPU) | `04_*.png` |
| `demos/05_hedef_takip_gimbal_sim.py` | Hedef tespit + CRC-8'li UART paketi + pan/tilt PID ile gimbal takip simülasyonu (ai-target-tracking-gimbal projesine köprü) | ~20 sn | `05_takip.gif`, `05_takip_hatasi.png` |

```bash
python demos/01_goruntu_temelleri.py
python demos/02_konvolusyon_filtreler.py
python demos/03_klasik_cv.py
python demos/04_ilk_cnn.py
python demos/05_hedef_takip_gimbal_sim.py
```

## Bizim ölçtüğümüz sonuçlar

- Sıfırdan yazılan `conv2d` ile `cv2.filter2D` arasındaki maksimum fark: **0.0**
- ImageNet standardize → geri dönüş maksimum piksel farkı: **0**
- Para sayma: naif eşikleme **21** bileşen (yapışık paralar birleşiyor) → Hough çemberleri **24/24**
- Küçük CNN, Fashion-MNIST: epoch 1 → 4 test doğruluğu **%73.5 → %87.2**
- Gimbal simülasyonu ortalama takip hatası: sadece P **36 px**, PID **12 px**; %3 bit hatası enjekte edilen hatta CRC-8 **8 bozuk paketi** yakaladı

dl4cv'deki defterler TensorFlow/Keras kullanıyor; buradaki demolar aynı kavramların PyTorch/OpenCV karşılıkları.
