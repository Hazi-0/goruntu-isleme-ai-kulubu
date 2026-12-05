# 05 · Transfer Learning

> **Kaynak:** dl4cv · *Lesson 06 – Transfer Learning* (Keras → PyTorch)
> **Kod:** [`transfer_learning.py`](transfer_learning.py) · **Süre:** CPU'da ~15-20 dk · **Ön koşul:** [04 · İlk CNN](../04_ilk_cnn/) çalıştırılmış olmalı
>
> Kafana takılan sorular için: **[Soru-Cevap](SORU_CEVAP.md)**

```bash
python dersler/05_transfer_learning/transfer_learning.py
```

## 1. Hangi soruna çözüm arıyoruz?

Ders 04'te modeli **60.000 etiketli resimle** eğittik. Gerçek bir projede bu kadar veri neredeyse hiç olmaz. Kendi kameranla kendi hedefini tanıtmak istediğini düşün: elinde belki **100 tane** fotoğraf vardır ve her birini elle etiketlemek bile saatler sürer.

Sıfırdan eğitilen bir model 100 resimle iyi öğrenemez. Çünkü önce "kenar nedir, köşe nedir, doku nedir" gibi en temel şeyleri öğrenmesi gerekir, ve 100 resim buna yetmez.

## 2. Fikir: öğrenilmiş bilgiyi yeniden kullanmak

Ders 04'teki modelin katmanlarını hatırla ([Soru-Cevap 4. soru](../04_ilk_cnn/SORU_CEVAP.md)):
- **İlk katmanlar** kenar, köşe, çizgi gibi **genel** şeyler öğrendi. Bunlar sadece kıyafetler için değil, neredeyse her görüntü için işe yarar.
- **Son katman** ("kafa") bu bilgileri "tişört, pantolon, ..." gibi **o göreve özel** sınıflara çeviriyor.

**Transfer learning:** Genel bilgiyi öğrenmiş gövdeyi alıp sadece kafayı yeni göreve göre değiştiriyoruz. Böylece model temelleri tekrar öğrenmek zorunda kalmıyor; az veriyle sadece yeni görevin farkını öğreniyor.

Gündelik hayattan bir örnek: gitar çalmayı bilen biri bağlamayı çok daha çabuk öğrenir, çünkü nota, ritim ve parmak hâkimiyeti zaten vardır. Sıfırdan başlayan biri bunların hepsini öğrenmek zorundadır.

```
Ders 04 modeli:   [Gövde: kenar → doku → şekil] → [Kafa: 10 kıyafet sınıfı]
Yeni görev:       [Aynı gövde (ağırlıklarıyla)] → [YENİ kafa: yeni sınıflar]   ← sadece az veriyle eğit
```

## 3. Kaynak görev ve hedef görev ne demek?

- **Kaynak görev:** Modelin önceden, **bol veriyle** eğitildiği görev. Genel bilgiyi buradan alıyoruz.
- **Hedef görev:** Asıl çözmek istediğimiz, **az verisi olan** yeni görev.

Gerçek projelerde kaynak model genelde milyonlarca fotoğrafla (ImageNet) önceden eğitilmiş hazır bir modeldir. Biz aynı fikri küçük ölçekte, kendi eğittiğimiz modellerle gösterdik.

## 4. Deneyi nasıl kurduk, neden böyle kurduk?

Cevaplamak istediğimiz soru: **"Önceden öğrenilmiş bilgi, az veriyle yeni bir görevi öğrenmeyi gerçekten kolaylaştırıyor mu? Ne zaman, ne kadar?"**

Bunun için iki deney kurduk:

| Deney | Neyi test ediyor? | Kaynak görev (bol veri) | Hedef görev (az veri) |
|---|---|---|---|
| **Yakın alan** | Benzer bir göreve aktarınca ne kadar işe yarıyor? | Fashion-MNIST'in 5 sınıfı: tişört, pantolon, kazak, elbise, mont | Fashion-MNIST'in diğer 5 sınıfı: sandalet, gömlek, spor ayakkabı, çanta, bot |
| **Uzak alan** | Çok farklı bir göreve aktarınca da işe yarıyor mu? | Ders 04'te eğittiğimiz model (10 kıyafet sınıfı) | MNIST el yazısı rakamlar (0–9) |

**Yakın alanda neden Ders 04 modelini kullanmadık?** Çünkü o model sandalet, çanta ve botu zaten görmüştü; hedef görevi önceden bilen bir modelle test etmek kopya çekmek olurdu. Bu yüzden ilk 5 sınıfta ayrı bir kaynak model eğittik; bu model hedef sınıflardan **hiçbirini görmedi**.

**Neden sınıf başına 5, 20 ve 100 resim?** Transfer learning'in faydası veri miktarına bağlı. Bunu görmek için hedef görevi üç farklı "veri zenginliğinde" denedik. Örneğin yakın alanda 20/sınıf = toplam **100 resim**.

Her durumda üç yöntemi yarıştırdık:

| Yöntem | Ne yapılıyor? | Neyi temsil ediyor? |
|---|---|---|
| **Sıfırdan** | Rastgele ağırlıklarla başla, her şeyi az veriden öğren | Transfer learning **kullanmasaydık** ne olurdu (karşılaştırma noktası) |
| **Dondurulmuş gövde** | Kaynak modelin gövdesini olduğu gibi kullan, **sadece yeni kafayı** eğit | "Eski bilgi hiç değiştirilmeden yeterli mi?" |
| **İnce ayar (fine-tune)** | Kaynak modelin ağırlıklarından başla, gövdeyi **çok yavaş**, kafayı **hızlı** eğit | "Eski bilgiyi koru ama yeni göreve biraz uyarla" |

**Karşılaştırma adil olsun diye** üç yöntemde de mimari, eğitim adımı (400), veri artırma ve test seti aynı. Tek fark, modelin nereden başladığı ve hangi kısmının eğitildiği.

## 5. Sonuçlar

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

Öğrenme eğrileri (sınıf başına 5 resim), eğitim sırasında doğruluğun nasıl değiştiğini gösteriyor:
- **Yakın alanda** ince ayar daha **50. adımda %78'e** ulaşıyor ve sonuna kadar orada sabit kalıyor; model temelleri zaten bildiği için çok hızlı uyum sağlıyor. Sıfırdan başlayan model ise %60 ile %80 arasında zikzak çiziyor.
- **Uzak alanda** ince ayar düzgün şekilde yükseliyor. Sıfırdan model yine iniş çıkışlı: bazı adımlarda iyi, bazılarında kötü.

Yani çok az veriyle sıfırdan eğitim **kararsız**; hangi adımda durduğuna göre sonuç 15-20 puan değişebiliyor. Transfer learning hem daha **hızlı** hem daha **güvenilir** sonuç veriyor.

## 6. Bu sonuçlar ne anlama geliyor?

1. **Veri azken transfer learning çok büyük fark yaratıyor.** Yakın alanda sadece 100 resimle ince ayar **%90,6**'ya çıktı; sıfırdan eğitim aynı 100 resimle **%76,7**'de kaldı. Sıfırdan modelin bu seviyeye gelmesi için yaklaşık **5 kat daha fazla** veri (500 resim) gerekti.
2. **Veri çoğaldıkça fark kapanıyor.** Sınıf başına 100 resimde sıfırdan eğitim yetişti, hatta biraz geçti. Transfer learning'in asıl gücü **veri az olduğunda** ortaya çıkıyor; gerçek projelerin çoğu da tam bu durumda.
3. **Gövdeyi dondurmak, sadece görevler benzerse işe yarıyor.** Kıyafetlerden öğrenilen özellikler değiştirilmeden rakamlara uygulanınca doğruluk %49–63'te kaldı. Kıyafet ile rakam çok farklı şeyler; eski bilginin biraz uyarlanması gerekiyor.
4. **En güvenli seçim ince ayar.** Hem yakın hem uzak alanda, veri az olduğunda en iyi sonucu verdi; veri çoğaldığında da sıfırdan eğitimle başa baş gitti.

> Az veriyle eğitilen modellerin sonucu, seçilen birkaç resme göre birkaç puan oynar. Kesin karşılaştırma için farklı `seed` değerleriyle tekrar edip ortalama almak gerekir.

## 7. Gerçek projelerde bu neyi kolaylaştırıyor?

| | Sıfırdan eğitim | Transfer learning |
|---|---|---|
| Gereken etiketli veri | Binlerce, on binlerce | Yüzlerce, hatta onlarca |
| Etiketleme emeği | Günler, haftalar | Saatler |
| Eğitim süresi | Uzun (Ders 04: 60.000 resim × 4 tur) | Kısa (burada 400 adım, az veri) |
| Az veriyle doğruluk | Düşük | Yüksek |

Bu yüzden gerçek hayatta neredeyse hiçbir görüntü projesi sıfırdan başlamaz:
- **Gimbal projesindeki FOMO modeli** ([ai-target-tracking-gimbal](https://github.com/Hazi-0/ai-target-tracking-gimbal)) de böyle çalışıyor: Edge Impulse, önceden eğitilmiş bir MobileNetV2 gövdesinin üstüne hedefin için yeni bir kafa eğitiyor. Bu sayede birkaç yüz kendi fotoğrafınla bir model elde edebiliyorsun.
- **[06 · YOLO](../06_nesne_tespiti_yolo/)** dersinde aynı karşılaştırmayı bir nesne tespit modeliyle yapıyoruz: Bölüm A modeli sıfırdan, Bölüm B ise COCO'da önceden eğitilmiş ağırlıklardan başlatıyor.
- Az veriyle yapılacak her proje (elektronik kart hata tespiti, belirli bir nesneyi tanıma vb.) için başlangıç noktası budur.

---

**Sıradaki ders:** [06 · Nesne Tespiti (YOLO)](../06_nesne_tespiti_yolo/) · [Ana sayfa](../../README.md)
