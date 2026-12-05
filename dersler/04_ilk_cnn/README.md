# 04 · İlk CNN'imiz

> **Kaynak:** dl4cv · *Lesson 04 – Building Your First Convolutional Neural Network* (Keras → PyTorch)
> **Kod:** [`ilk_cnn.py`](ilk_cnn.py) · **Süre:** CPU'da ~2-3 dk

> **Okumadan önce: [Soru-Cevap](SORU_CEVAP.md)** — train/test, overfitting, veri artırma, model gömleği nasıl tanıyor, filtredeki 9 sayı ne demek… · **Videolar:** [3Blue1Brown · Konvolüsyon](https://www.youtube.com/watch?v=KuXjwB4LzSA), [Computerphile · Sobel](https://www.youtube.com/watch?v=uihBwtPIBxM), [CNN nasıl çalışır?](https://www.youtube.com/watch?v=QzY57FaENXg)

Fashion-MNIST (70.000 küçük kıyafet görüntüsü, 10 sınıf) üzerinde küçük bir CNN eğitiyor, sonra modelin **ne öğrendiğini** ve **nerede yanıldığını** inceliyoruz.

```bash
python dersler/04_ilk_cnn/ilk_cnn.py
```

## Model
`28×28 giriş → Conv32+BN+ReLU+Pool → Conv64+BN+ReLU+Pool → Conv128+BN+ReLU → Global ortalama → Dropout → 10 sınıf`
Veri artırma (yatay çevirme, küçük kaydırma/döndürme), AdamW, OneCycle öğrenme oranı.

### Model satırındaki terimler

| Terim | Anlamı |
|---|---|
| **Conv32** | 32 tane öğrenilebilir 3×3 filtre içeren konvolüsyon katmanı. |
| **BN (Batch Normalization)** | Katmanın çıktısını ölçekleyip eğitimi daha kararlı ve hızlı yapar. |
| **ReLU** | Negatif değerleri sıfırlar; modelin karmaşık şekilleri öğrenebilmesini sağlar. |
| **Pool (max pooling)** | Her 2×2 bölgeden en büyük değeri alıp resmi yarıya küçültür (28 → 14 → 7). |
| **Global ortalama** | Her öznitelik haritasının ortalamasını alıp tek sayıya indirir. |
| **Dropout** | Eğitimde her adımda nöronların bir kısmını (%30) rastgele kapatır; ezberlemeyi azaltır. |
| **Veri artırma** | Eğitim resimlerini her turda biraz çevirip kaydırarak modele "farklı" göstermek. |
| **AdamW** | Ağırlıkları nasıl güncelleyeceğimizi belirleyen optimizasyon yöntemi. |
| **OneCycle** | Öğrenme hızını önce artırıp sonra yavaşça azaltan plan. |
| **Epoch** | Bütün eğitim resimlerinin modele bir kez gösterilmesi. |

Bunların hepsi [Soru-Cevap](SORU_CEVAP.md) sayfasında örneklerle anlatılıyor.

## Sonuçlar

| Ölçüm | Sonuç |
|---|---|
| Test doğruluğu (10.000 görüntü) | **%87,2** |
| Parametre sayısı | 94.410 |
| Eğitim | 4 epoch, CPU'da ~2 dk |
| En zayıf sınıf | Gömlek, %56 (tişört ile 183, mont ile 139 kez karıştı) |

| Eğitim eğrisi | Karışıklık matrisi |
|---|---|
| ![Eğitim](ciktilar/egitim_egrisi.png) | ![CM](ciktilar/karisiklik_matrisi.png) |

**Model ne öğrendi?** İlk katmanın 32 filtresi, [02 · Konvolüsyon](../02_konvolusyon_ve_filtreler/) dersindeki Sobel'e benzeyen yönlü kenar bulucular olarak kendiliğinden ortaya çıktı.

| Öğrenilen filtreler | Öznitelik haritaları |
|---|---|
| ![Filtreler](ciktilar/filtreler.png) | ![Öznitelik](ciktilar/oznitelik_haritalari.png) |

**Grad-CAM:** model kararı verirken nereye bakıyor? (kırmızı = önemli)

![Grad-CAM](ciktilar/gradcam.png)

![Tahminler](ciktilar/tahminler.png)

## Akılda kalsın
- Test doğruluğunun eğitimden yüksek olması normal: eğitimde dropout ve veri artırma modeli bilerek zorlaştırır.
- "Model kurmak çoğunlukla neden yanıldığını anlamaktır." Gömlek hatası model değil **veri çözünürlüğü** problemi.
- Eğitilen ağırlıklar `ciktilar/kucuk_cnn.pt` olarak kaydedilir ve [05 · Transfer Learning](../05_transfer_learning/) dersinde kullanılır.

---

**Sıradaki ders:** [05 · Transfer Learning](../05_transfer_learning/) · [Ana sayfa](../../README.md)
