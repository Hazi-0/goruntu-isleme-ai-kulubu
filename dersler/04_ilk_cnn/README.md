# 04 · İlk CNN'imiz

> **Kaynak:** dl4cv · *Lesson 04 – Building Your First Convolutional Neural Network* (Keras → PyTorch)
> **Kod:** [`ilk_cnn.py`](ilk_cnn.py) · **Süre:** CPU'da ~2-3 dk

Fashion-MNIST (70.000 küçük kıyafet görüntüsü, 10 sınıf) üzerinde küçük bir CNN eğitiyor, sonra modelin **ne öğrendiğini** ve **nerede yanıldığını** inceliyoruz.

```bash
python dersler/04_ilk_cnn/ilk_cnn.py
```

## Model
`28×28 giriş → Conv32+BN+ReLU+Pool → Conv64+BN+ReLU+Pool → Conv128+BN+ReLU → Global ortalama → Dropout → 10 sınıf`
Veri artırma (yatay çevirme, küçük kaydırma/döndürme), AdamW, OneCycle öğrenme oranı.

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

## Kendin dene
1. Epoch sayısını 10'a çıkar; doğruluk nereye kadar yükseliyor?
2. Veri artırmayı kapat (`train_tf`'den RandomAffine'i sil): overfitting başlıyor mu?
