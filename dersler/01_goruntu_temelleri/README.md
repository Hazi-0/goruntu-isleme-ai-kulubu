# 01 · Görüntü Temelleri

> **Kaynak:** [AI Engineering from Scratch · Image Fundamentals](https://aiengineeringfromscratch.com/learn/computer-vision/image-fundamentals)
> **Kod:** [`goruntu_temelleri.py`](goruntu_temelleri.py) · **Süre:** ~3 sn

> Kafana takılan sorular için: **[Soru-Cevap](SORU_CEVAP.md)** (bilgisayar resmi nasıl görür, BGR/RGB, CHW, standardize…)

Bilgisayar bir görüntüyü "resim" olarak değil, **sayı tablosu (tensör)** olarak görür. Bu derste bir fotoğrafı açıp kanallarına ayırıyor, farklı renk uzaylarına çeviriyor ve modele vermeden önceki ön işleme adımlarını deniyoruz.

```bash
python dersler/01_goruntu_temelleri/goruntu_temelleri.py
```

## Sonuçlar

**Bir görüntü = 512 × 512 × 3 sayı** (yükseklik × genişlik × kanal), her biri 0–255 arası `uint8`.

![Kanallar](ciktilar/kanallar.png)

**Renk uzayları.** Gri ton `0.299R + 0.587G + 0.114B` ile hesaplanır. HSV rengi parlaklıktan ayırır, YCbCr JPEG'in temelidir. En sağdaki mavi yüz bir **sessiz hata**: OpenCV görüntüyü BGR okur, RGB bekleyen koda doğrudan verilirse program hata vermez ama sonuç bozulur.

![Renk uzayları](ciktilar/renk_uzaylari.png)

**Yeniden boyutlandırma.** 25 piksele küçültüp 200'e büyüttük: nearest kareli, bilinear yumuşak, bicubic biraz daha net. Segmentasyon maskelerinde her zaman *nearest* kullanılır, yoksa sınıf numaraları karışır.

![İnterpolasyon](ciktilar/interpolasyon.png)

| Ölçüm | Sonuç |
|---|---|
| HWC → CHW + ImageNet standardizasyonu → geri dönüş, maksimum piksel farkı | **0** |
| Standardize edilmiş değer aralığı | -2,12 … 2,64 |

## Terimler

| Terim | Anlamı |
|---|---|
| **Piksel** | Görüntünün en küçük noktası. Renkli resimde her piksel 3 sayıdan oluşur. |
| **Kanal** | Renk katmanı: kırmızı (R), yeşil (G), mavi (B). Gri resimde tek kanal vardır. |
| **Tensör** | Çok boyutlu sayı tablosu. Bir renkli resim = yükseklik × genişlik × kanal boyutlu bir tensör. |
| **`uint8`** | 0-255 arası tam sayı. Resim dosyaları pikselleri böyle saklar. |
| **HWC / CHW** | Boyutların sırası: Yükseklik-Genişlik-Kanal (OpenCV) ya da Kanal-Yükseklik-Genişlik (PyTorch). |
| **Renk uzayı** | Rengi sayılarla ifade etme biçimi: RGB, HSV (ton-doygunluk-parlaklık), YCbCr... |
| **İnterpolasyon** | Resmi büyütüp küçültürken aradaki piksellerin değerini tahmin etme yöntemi. |
| **Standardizasyon** | Sayıları ortalaması 0, yayılımı 1 civarında olacak şekilde ölçeklemek. Model böyle daha kolay öğrenir. |

## Akılda kalsın
- OpenCV/PIL **HWC**, PyTorch **CHW** ister.
- Üç ön işleme aşaması: `uint8 [0,255]` → `float [0,1]` → standardize (`(x - ortalama) / sapma`).
- En sık hatalar hata mesajı vermez: yanlış kanal sırası, unutulan normalizasyon, yanlış dtype.

---

**Sıradaki ders:** [02 · Konvolüsyon ve Filtreler](../02_konvolusyon_ve_filtreler/) · [Ana sayfa](../../README.md)
