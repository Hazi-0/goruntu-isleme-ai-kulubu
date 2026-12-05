# 05 · Transfer Learning

> **Kaynak:** dl4cv · *Lesson 06 – Transfer Learning* (Keras → PyTorch)
> **Kod:** [`transfer_learning.py`](transfer_learning.py) · **Süre:** CPU'da ~15-20 dk · **Ön koşul:** [04 · İlk CNN](../04_ilk_cnn/) çalıştırılmış olmalı

**Fikir:** Bir modelin büyük bir veri setinde öğrendiği öznitelikleri (kenarlar, dokular, şekiller), **çok az etiketli** yeni bir göreve taşımak. Gerçek hayatta neredeyse her proje böyle başlar: kimse 60.000 görüntü etiketlemek istemez.

```bash
python dersler/05_transfer_learning/transfer_learning.py
```

## Deney düzeni

Bulut ortamımızda hazır ImageNet ağırlıkları indirilemediği için ön eğitimi kendimiz yaptık ve iki senaryo kurduk:

| Deney | Kaynak (çok veri) | Hedef (az veri) |
|---|---|---|
| **Yakın alan** | Fashion-MNIST: tişört, pantolon, kazak, elbise, mont | Fashion-MNIST: sandalet, gömlek, spor ayakkabı, çanta, bot |
| **Uzak alan** | Fashion-MNIST'in 10 sınıfı (Ders 04 modeli) | MNIST el yazısı rakamlar |

Hedef görevde sınıf başına yalnızca **5, 20 veya 100** etiketli görüntü var. Üç strateji yarışıyor (hepsi 400 adım):

| Strateji | Ne yapılıyor? |
|---|---|
| Sıfırdan | Rastgele ağırlıklarla başla |
| Öznitelik çıkarıcı | Kaynak modelin gövdesini **dondur**, sadece yeni son katmanı eğit |
| İnce ayar (fine-tune) | Kaynak ağırlıklardan başla, gövdeyi **küçük** (3e-4), kafayı **büyük** (3e-3) öğrenme oranıyla eğit |

## Sonuçlar

![Etiket sayısı vs doğruluk](ciktilar/etiket_sayisi_vs_dogruluk.png)

| Yakın alan | Sıfırdan | Dondurulmuş | **İnce ayar** |
|---|---|---|---|
| 5 / sınıf (25 görüntü) | %73,8 | %73,2 | **%78,8** |
| 20 / sınıf (100 görüntü) | %76,7 | %78,6 | **%90,6** |
| 100 / sınıf (500 görüntü) | **%93,2** | %79,8 | %92,3 |

| Uzak alan | Sıfırdan | Dondurulmuş | **İnce ayar** |
|---|---|---|---|
| 5 / sınıf (50 görüntü) | %66,2 | %49,1 | **%74,3** |
| 20 / sınıf (200 görüntü) | **%89,1** | %56,4 | %87,3 |
| 100 / sınıf (1000 görüntü) | **%95,3** | %62,6 | %94,4 |

![Öğrenme eğrileri](ciktilar/ogrenme_egrileri.png)

## Ne öğrendik?
1. **Transfer learning en çok veri azken işe yarıyor.** Yakın alanda 100 görüntüyle ince ayar %90,6'ya çıktı; sıfırdan eğitim aynı veriyle %76,7'de kaldı.
2. **Veri çoğaldıkça sıfırdan eğitim yetişiyor.** 100 etiket/sınıfta fark kapandı.
3. **Gövdeyi dondurmak ancak alanlar benzerse işe yarar.** Kıyafet özniteliklerini rakamlara dondurulmuş taşıyınca doğruluk %49–63'te kaldı; ince ayar ise yine kazandı ya da başa baş gitti.
4. **Neredeyse her durumda en güvenli seçim: ince ayar** (gövdeye düşük öğrenme oranı).

> Az veriyle eğitilen modellerin sonucu, seçilen 5-20 görüntüye göre birkaç puan oynar. Kesin karşılaştırma için farklı `seed` değerleriyle tekrar edip ortalama alın.

## Kendi bilgisayarında gerçek ImageNet modeliyle
İnternet erişimin varsa aynı fikri hazır bir ResNet ile kendi görüntü klasörün üzerinde deneyebilirsin:

```python
import torchvision
m = torchvision.models.resnet18(weights="IMAGENET1K_V1")   # ImageNet'te eğitilmiş gövde
m.fc = torch.nn.Linear(m.fc.in_features, SINIF_SAYISI)      # yeni kafa
# gövde için lr=1e-4, m.fc için lr=1e-3 ile eğit (ince ayar)
```

Bu, [sunumdaki Öneri 3'ün](../../sunum/) (elektronik kart hata tespiti) başlangıç noktası.

## Kendin dene
1. `adim=400` değerini 1000'e çıkar: sıfırdan eğitim ile ince ayar arasındaki fark nasıl değişiyor?
2. Dondurulmuş gövdede sadece **son** konvolüsyon katmanını çöz (`c3`, `b3`); sonuç nereye oturuyor?
