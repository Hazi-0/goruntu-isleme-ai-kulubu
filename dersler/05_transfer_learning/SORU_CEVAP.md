# 05 · Transfer Learning: Soru-Cevap

Bu sayfa, dersi okurken herkesin aklına takılabilecek soruları sade bir dille cevaplıyor. Dersin kendisi: [README](README.md).

## Bu derste tam olarak ne yaptık?

1. **Kaynak modeli hazırladık:** Bol veriyle eğitilmiş bir model aldık. Uzak alan deneyinde bu, Ders 04'te eğitip kaydettiğimiz model (`kucuk_cnn.pt`). Yakın alan deneyinde ise kıyafetlerin sadece 5 sınıfında ayrıca eğittiğimiz bir model.
2. **Hedef görevi seçtik:** Modelin hiç görmediği yeni sınıflar (sandalet, çanta, bot... ya da el yazısı rakamlar).
3. **Veriyi bilerek azalttık:** Hedef görevde sınıf başına sadece 5, 20 veya 100 resim kullandık.
4. **Üç yöntemi yarıştırdık:** Sıfırdan eğitim, gövdeyi dondurup sadece kafayı eğitme ve ince ayar. Üçü de aynı adım sayısıyla, aynı resimlerle eğitildi.
5. **Hepsini aynı test setinde ölçtük** ve sonuçları grafiklere döktük.

## 1. Transfer learning tek cümleyle nedir?

Bir görevde öğrenilmiş bilgiyi, başka bir görevi **daha az veriyle ve daha hızlı** öğrenmek için yeniden kullanmak.

## 2. Modelin hangi kısmı "taşınıyor"?

Model iki parçadan oluşuyor:
- **Gövde:** Konvolüsyon katmanları. Kenar, köşe, doku, şekil gibi **genel** özellikleri çıkarıyor. 94.410 sayının neredeyse hepsi burada.
- **Kafa:** En sondaki tek katman. Gövdenin bulduğu özellikleri "bu bir tişört" gibi **göreve özel** bir karara çeviriyor.

Taşınan şey **gövde**. Kafa yeni görevde işe yaramaz (eski kafa "tişört, pantolon" der, bize "sandalet, bot" lazım), bu yüzden atılıp yerine yenisi konuyor.

## 3. Ders 04'teki model kıyafet tanıyordu. Rakamları tanımaya nasıl yardım edebilir?

Çünkü gövdenin ilk katmanları kıyafete özel şeyler değil, **her görüntüde bulunan** temel parçaları öğrendi: dik kenar, yatay kenar, eğri, köşe. Bir "7" rakamı da bir yatay çizgi ile bir eğik çizgiden oluşuyor. Model bu parçaları tanımayı zaten bildiği için, sadece "bu parçalar yan yana gelince 7 olur" kısmını öğrenmesi yetiyor.

Ama uzak alan sonuçlarında gördüğümüz gibi, görevler çok farklı olduğunda gövdeyi olduğu gibi kullanmak yetmiyor; biraz uyarlamak (ince ayar) gerekiyor.

## 4. Dondurmak ile ince ayar arasındaki fark ne?

- **Dondurmak:** Gövdedeki sayılar **hiç değişmiyor**. Sadece yeni kafa eğitiliyor. Hızlı ve basit, ama gövde yeni göreve hiç uyum sağlayamıyor.
- **İnce ayar:** Gövdedeki sayılar da değişiyor ama **çok yavaş** (öğrenme oranı kafanınkinden 10 kat küçük). Böylece eski bilgi korunuyor, sadece yeni göreve göre biraz düzeltiliyor.

Örnek: Bir aşçı yeni bir restorana geçiyor. "Dondurmak", aşçıya hiçbir yeni şey öğretmeden sadece menüyü değiştirmek gibi. "İnce ayar" ise aşçının yeteneklerini koruyup yeni mutfağın tariflerine biraz alıştırmak gibi.

## 5. Gövdeyi neden yavaş eğitiyoruz? Hızlı eğitsek ne olur?

Gövdedeki sayılar 60.000 resimle uzun uzun öğrenildi. Az veriyle hızlıca değiştirirsek, model bu değerli bilgiyi birkaç resme uydurmak için **bozabilir** (buna "unutma" denir). Yavaş eğitmek, eski bilgiyi korurken küçük düzeltmelere izin veriyor.

## 6. Yakın alan deneyinde neden doğrudan Ders 04 modelini kullanmadık?

Ders 04 modeli Fashion-MNIST'in 10 sınıfının **hepsini** görmüştü; sandalet, çanta ve bot da dahil. Hedef görevi zaten bilen bir modelle test etmek kopya çekmek olurdu ve transfer learning'in gerçek etkisini ölçemezdik. Bu yüzden sadece ilk 5 sınıfta (tişört, pantolon, kazak, elbise, mont) ayrı bir kaynak model eğittik; bu model hedef sınıfları **hiç görmedi**.

Uzak alanda ise sorun yok: Ders 04 modeli hiç rakam görmedi.

## 7. Neden bu kadar az veriyle (5, 20, 100) denedik?

Çünkü transfer learning'in çözdüğü sorun tam olarak bu: **veri azlığı**. Gerçek projelerde elinde genelde az etiketli resim olur. Üç farklı miktarla deneyerek "faydası veri arttıkça nasıl değişiyor?" sorusunu da cevaplamış olduk: veri azken fark büyük, veri çoğaldıkça kapanıyor.

## 8. Veri çoğalınca sıfırdan eğitim yetişti, hatta geçti. O zaman transfer learning'e ne gerek var?

İki sebep var:
- **Gerçek hayatta veri neredeyse her zaman az.** Sınıf başına yüzlerce, binlerce etiketli resim toplamak zaman ve emek ister. Transfer learning bu emeği büyük ölçüde azaltıyor: yakın alanda 100 resimle elde edilen sonuca sıfırdan eğitim ancak 500 resimle ulaştı.
- **Bizim kaynak modelimiz çok küçük.** Gerçek projelerde kaynak model milyonlarca resimle eğitilmiş, çok daha güçlü bir modeldir. O durumda transfer learning'in avantajı veri çoğaldığında da devam eder.

## 9. Sonuçlardaki küçük farklara güvenebilir miyim?

Hayır, birkaç puanlık farklara fazla anlam yüklememek gerekiyor. Sadece 25-50 resimle eğitim yapınca, **hangi** 25 resmin seçildiği sonucu birkaç puan değiştirebilir. Güvenilir sonuçlar büyük farklar: örneğin 100 resimde %90,6'ya karşı %76,7. Daha kesin bir karşılaştırma için deney farklı `seed` değerleriyle tekrarlanıp ortalama alınmalı.

## 10. Bu gerçek bir projede nasıl kullanılır?

Adımlar hep aynı:
1. Büyük bir veri setinde önceden eğitilmiş hazır bir model al (genelde ImageNet'te eğitilmiş ResNet, MobileNet gibi).
2. Son katmanı (kafayı) kendi sınıf sayına göre yenisiyle değiştir.
3. Kendi az sayıdaki resminle ince ayar yap.

Edge Impulse'taki **FOMO** modeli (gimbal projesinde kullanılan model) de bu şekilde çalışıyor: önceden eğitilmiş bir MobileNetV2 gövdesinin üstüne hedef için yeni bir kafa eğitiliyor.
