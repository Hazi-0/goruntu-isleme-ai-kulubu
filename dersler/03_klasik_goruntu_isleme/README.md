# 03 · Klasik Görüntü İşleme (yapay zekâsız)

> **Kaynak:** Image Fundamentals (renk uzayları) + dl4cv *Lesson 07* (tıbbi görüntüye giriş)
> **Kod:** [`klasik_cv.py`](klasik_cv.py) · **Süre:** ~5 sn

> Kafana takılan sorular için: **[Soru-Cevap](SORU_CEVAP.md)** (yapay zekâ var mı, 21 mi 24 mü, ORB nedir…)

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

## Terimler

| Terim | Anlamı |
|---|---|
| **Eşikleme** | Her pikseli bir sınırdan açık ya da koyu olmasına göre beyaz/siyah yapmak. *Adaptif* eşikleme bu sınırı bölge bölge ayrı seçer. |
| **Otsu** | Eşik değerini, açık ve koyu pikselleri en iyi ayıracak şekilde otomatik seçen yöntem. |
| **Morfoloji** | Beyaz bölgeleri büyütme/küçültme işlemleri. Gürültüyü silmek, delikleri kapatmak için kullanılır. |
| **Bağlantılı bileşenler** | Birbirine değen beyaz piksel gruplarını tek tek sayma. Yapışık iki para tek grup sayılır. |
| **Hough dönüşümü** | Görüntüde belirli bir şekli (çizgi, çember) oylamayla arayan yöntem. |
| **HED** | Patoloji boyalarına (Hematoksilen, Eozin, DAB) göre ayrılmış renk uzayı. |
| **Haar Cascade** | Açık-koyu desenlere bakarak yüz bulan, 2001'den kalma hızlı klasik yöntem. Canlı denemesi: [Kendi kameranda dene](../../kendi_kameranda_dene/1_yuz_tespiti_haar/). |
| **ORB** | Resimdeki köşe gibi belirgin noktaları bulup başka bir resimdekilerle eşleştiren yöntem. Döndürme ve ölçeklemeye dayanıklı. |

## Akılda kalsın
- Problemin geometrisini bilmek (paralar yuvarlak) çoğu zaman daha büyük modelden değerlidir.
- Doğru renk uzayı, segmentasyonu tek bir eşiklemeye indirebilir.
- ORB gibi öznitelik eşleyiciler drone'larda harita çıkarma ve görsel odometrinin temelidir.

> Not: `CascadeClassifier` OpenCV 5.x'te kaldırıldı; `requirements.txt` bu yüzden `opencv-python<5` ister.

---

**Sıradaki ders:** [04 · İlk CNN](../04_ilk_cnn/) · [Ana sayfa](../../README.md)
