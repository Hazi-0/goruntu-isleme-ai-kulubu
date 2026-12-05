# 02 · Konvolüsyon ve Filtreler

> **Kaynak:** dl4cv · *Lesson 03 – Guide to Convolutional Neural Networks*
> **Kod:** [`konvolusyon_filtreler.py`](konvolusyon_filtreler.py) · **Süre:** ~5 sn

> Kafana takılan sorular için: **[Soru-Cevap](SORU_CEVAP.md)** (çekirdek nedir, pooling, interpolasyon, median neden kazandı…) · **Videolar:** [3Blue1Brown · Konvolüsyon](https://www.youtube.com/watch?v=KuXjwB4LzSA), [Computerphile · Sobel](https://www.youtube.com/watch?v=uihBwtPIBxM)

Konvolüsyon, küçük bir sayı penceresinin (çekirdek) görüntü üzerinde kayarak her noktada **çarp ve topla** yapmasıdır. CNN'lerin temel yapı taşı budur.

```bash
python dersler/02_konvolusyon_ve_filtreler/konvolusyon_filtreler.py
```

## Sonuçlar

10 satırlık kendi `conv2d` fonksiyonumuz ile OpenCV'nin `filter2D` sonucu arasındaki fark: **0,0**. Arkada sihir yok.

![Filtreler](ciktilar/filtreler.png)

| Çekirdek | Ne yapar? |
|---|---|
| Kutu 5×5 (hepsi 1/25) | Ortalama alır, bulanıklaştırır |
| Keskinleştirme (merkez 5, komşular -1) | Merkezi öne çıkarır |
| Sobel X / Y | Sağ-sol / üst-alt farkını alır, dikey / yatay kenarları bulur |
| Canny | Gradyan + inceltme + histerezis: temiz kenar çizgileri |

**Gürültü giderme.** Görüntünün %8'ine tuz-biber gürültüsü ekledik. Gaussian gürültüyü yayıyor, **median** ortanca değeri seçtiği için noktaları neredeyse tamamen siliyor.

![Gürültü giderme](ciktilar/gurultu_giderme.png)

## Terimler

| Terim | Anlamı |
|---|---|
| **Çekirdek (kernel / filtre)** | Görüntü üzerinde kayan küçük sayı tablosu (ör. 3×3). İçindeki sayılar filtrenin ne yapacağını belirler. |
| **Konvolüsyon** | Çekirdeği her piksele koyup, altındaki değerlerle çarpıp toplamak. |
| **Kenar** | Parlaklığın aniden değiştiği yer: bir nesnenin sınırı. |
| **Gradyan** | Parlaklığın ne kadar hızlı ve hangi yönde değiştiği. Kenar bulucular bunu ölçer. |
| **Canny** | Gradyanı bulup kenarları tek piksele incelten ve zayıf/güçlü kenarları iki eşikle (histerezis) ayıklayan klasik kenar bulucu. |
| **Tuz-biber gürültüsü** | Görüntüde rastgele beyaz ve siyah noktalar. |
| **Median filtre** | Komşu piksellerin ortancasını alır; aşırı uçtaki noktaları (gürültüyü) yok sayar. |

## Akılda kalsın
- Klasik görüntü işlemede çekirdeği **biz seçeriz**; CNN'de çekirdekleri **veri öğretir** (bkz. [04 · İlk CNN](../04_ilk_cnn/)).
- Gürültünün türüne göre filtre seç: Gauss gürültüsü → Gaussian, tuz-biber → median.

---

**Sıradaki ders:** [03 · Klasik Görüntü İşleme](../03_klasik_goruntu_isleme/) · [Ana sayfa](../../README.md)
