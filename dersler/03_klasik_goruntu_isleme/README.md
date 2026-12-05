# 03 · Klasik Görüntü İşleme (yapay zekâsız)

> **Kaynak:** Image Fundamentals (renk uzayları) + dl4cv *Lesson 07* (tıbbi görüntüye giriş)
> **Kod:** [`klasik_cv.py`](klasik_cv.py) · **Süre:** ~5 sn

Derin öğrenmeye geçmeden önce: eşikleme, morfoloji, Hough dönüşümü, renk uzayı segmentasyonu, Haar Cascade ve ORB ile neler yapılabilir?

```bash
python dersler/03_klasik_goruntu_isleme/klasik_cv.py
```

## Sonuçlar

### Bozuk para sayma: yöntem seçimi her şeydir
| Yöntem | Bulunan | Gerçek |
|---|---|---|
| Adaptif eşikleme + morfoloji + bağlantılı bileşenler | 21 (yapışık paralar birleşti) | 24 |
| **Hough çember dönüşümü** (şekil bilgisi) | **24** | 24 |

![Para sayma](ciktilar/para_sayma.png)

### Patoloji görüntüsünde boya ayrıştırma
RGB → **HED** (Hematoksilen-Eozin-DAB) dönüşümüyle kahverengi DAB boyası ayrı bir kanala ayrıldı, Otsu eşiklemesiyle boyalı doku işaretlendi (alanın ~%44'ü).

![Renk segmentasyonu](ciktilar/renk_segmentasyonu.png)

### Yüz tespiti ve öznitelik eşleme
| Haar Cascade (Viola-Jones, 2001) | ORB eşleme (25° döndürülmüş, %70 küçültülmüş) |
|---|---|
| ![Yüz](ciktilar/yuz_tespiti.png) | ![ORB](ciktilar/orb_eslesme.png) |

## Akılda kalsın
- Problemin geometrisini bilmek (paralar yuvarlak) çoğu zaman daha büyük modelden değerlidir.
- Doğru renk uzayı, segmentasyonu tek bir eşiklemeye indirebilir.
- ORB gibi öznitelik eşleyiciler drone'larda harita çıkarma ve görsel odometrinin temelidir.

## Kendin dene
1. Kendi masandaki paraların fotoğrafını çek, Hough parametrelerini (`param2`, `minRadius`) ona göre ayarla.
2. HED yerine HSV ile aynı segmentasyonu dene; hangisi daha temiz?

> Not: `CascadeClassifier` OpenCV 5.x'te kaldırıldı; `requirements.txt` bu yüzden `opencv-python<5` ister.
