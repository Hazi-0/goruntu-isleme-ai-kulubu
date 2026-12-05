# 06 · Nesne Tespiti (YOLO): Soru-Cevap

Bu sayfa, dersi okurken herkesin aklına takılabilecek soruları sade bir dille cevaplıyor. Dersin kendisi: [README](README.md).

## Bu derste tam olarak ne yaptık?

1. **Veri ürettik:** Bilgisayara 1.400 resim çizdirdik (1.200 eğitim + 200 doğrulama). Her resimde 1-4 tane drone, nişan tahtası veya araç var; kutuları da otomatik yazıldı.
2. **Modeli iki şekilde kurduk:** (A) YOLOv8n mimarisini rastgele ağırlıklarla, sıfırdan; (B) COCO'da önceden eğitilmiş YOLOv8n'den, transfer learning ile.
3. **Eğittik:** A'yı 40 epoch (bulut sunucusunda ~45 dk), B'yi 3 epoch (dizüstü bilgisayarda ~22 dk). Her epoch sonunda doğrulama resimleriyle sınadık.
4. **Ölçtük ve karşılaştırdık:** Precision, recall, mAP ve kare başına süreyi hesapladık; iki yolu epoch epoch yan yana koyduk.
5. **Videoda denedik:** Hareket eden nesnelerden oluşan yeni kareler üretip modelin bunları kare kare bulmasını GIF olarak kaydettik.

## 1. Sınıflandırma modeli resimdeki nesneyi zaten tanıyordu. Tespit neden ayrı bir iş?

Sınıflandırma modeli resme bakıp **tek bir cevap** veriyor: "gömlek". Resimde üç nesne varsa ne olacağını, nesnenin nerede durduğunu söylemiyor. Tespit modeli ise **her nesne için ayrı ayrı** sınıf, kutu ve güven veriyor. Kamera, drone, güvenlik sistemi gibi işlerde asıl lazım olan "nerede" bilgisi.

## 2. Model resimdeki her yere ayrı ayrı mı bakıyor?

Hayır, ve YOLO'yu hızlı yapan da bu. Eski yöntemler resmi küçük pencerelerle tek tek tarıyor, her pencere için modeli yeniden çalıştırıyordu. YOLO resmi **bir kez** modelden geçiriyor; ızgaradaki **bütün hücrelerin** tahminleri aynı anda, tek hesapta çıkıyor.

## 3. Izgaradaki bir hücre, kendinden büyük bir nesneyi nasıl bulabiliyor?

Hücre sadece kendi küçük karesine bakmıyor. Konvolüsyon ve pooling katmanları üst üste bindikçe her hücrenin "gördüğü alan" büyüyor (Ders 04'te 28→14→7 küçülmeyi hatırla). Derindeki bir hücre aslında resmin büyük bir bölümünü görüyor. Hücrenin görevi sadece **merkezi kendi içine düşen** nesneyi bildirmek; kutu ise hücreden çok daha büyük olabilir.

## 4. Aynı nesne için birden fazla kutu çıkarsa ne oluyor?

Bu çok sık oluyor: komşu hücreler aynı nesneyi birlikte fark ediyor. **NMS** adımı devreye giriyor:
1. Kutuları güven skoruna göre sırala.
2. En güvenli kutuyu tut.
3. Onunla çok örtüşen (IoU yüksek) diğer kutuları sil.
4. Kalanlarla tekrarla.

Sonuçta her nesne için tek kutu kalıyor.

## 5. IoU 0,5 ne demek, neden 0,5?

IoU, iki kutunun ne kadar örtüştüğünü ölçüyor: ortak alan ÷ iki kutunun birleşiminin alanı. 0,5 demek, tahmin edilen kutu ile gerçek kutunun yarı yarıya örtüşmesi. "Nesneyi doğru yerde bulmuş sayılır" için yaygın kabul gören bir eşik. Daha sıkı bir ölçüm isteyince mAP@0.5:0.95 kullanılıyor; orada kutunun neredeyse birebir oturması gerekiyor.

## 6. Precision ve recall arasındaki fark ne? İkisi birden neden lazım?

- **Precision:** "Buldum dediklerimin kaçı doğru?" Yanlış alarmları ölçüyor.
- **Recall:** "Gerçekte olanların kaçını buldum?" Kaçırılanları ölçüyor.

Biri tek başına yanıltıcı olabilir. Hiçbir şey demeyen bir model hiç yanlış alarm vermez ama her şeyi kaçırır. Her yere kutu çizen model hiçbir şeyi kaçırmaz ama sürekli yanlış alarm verir. İyi bir model ikisinde de yüksek olmalı; mAP bu dengeyi tek sayıda topluyor.

## 7. Güven eşiğini değiştirirsem ne olur?

- **Eşiği yükseltirsen** (örneğin 0,35 → 0,6): yanlış alarmlar azalır (precision artar), ama emin olmadığı gerçek nesneleri de atar (recall düşer).
- **Eşiği düşürürsen:** daha çok nesne bulur ama yanlış alarmlar artar.

Hangisinin daha önemli olduğu projeye bağlı. Güvenlik sisteminde bir şeyi kaçırmamak önemlidir; otomatik bir aksiyon tetikleyen sistemde yanlış alarm daha pahalıdır.

## 8. Train, validation ve test arasındaki fark ne? Biz hangisini kullandık?

- **Train (1.200 resim):** Model bunlardan öğreniyor.
- **Validation (200 resim):** Her epoch sonunda model bunlarla sınanıyor. Model bunlardan öğrenmiyor, ama biz "eğitim iyi gidiyor mu, en iyi model hangisi?" kararını bunlara bakarak veriyoruz.
- **Test:** Hiçbir karara karışmamış, en sonda bir kez bakılan veri.

Bu derste ayrı bir test seti yok; tablodaki sonuçlar doğrulama setinden. Doğrulama setine bakarak "en iyi epoch'u" seçtiğimiz için sonuç biraz iyimser olabilir. Gerçek projede ayrı bir test seti şart.

## 9. Bu derste transfer learning yaptık mı?

**İkisini de yaptık; ders bu yüzden iki bölüm.**
- **[Bölüm A](a_sifirdan/):** Model rastgele ağırlıklarla, **sıfırdan** eğitildi. İlk eğitim hazır ağırlık dosyasının indirilemediği bir ortamda yapıldığı için ders bununla başladı.
- **[Bölüm B](b_transfer_coco/):** COCO veri setinde önceden eğitilmiş `yolov8n.pt` alındı ve bizim 3 sınıfımız için **ince ayar** yapıldı. Bu, [Ders 05](../05_transfer_learning/)'teki ince ayarın birebir aynısı. Sonuç: 3 epoch'ta mAP@0.5 = 0,960; sıfırdan model aynı epoch'ta 0,303'teydi ve bu seviyeye ancak 40 epoch'ta (0,964) geldi.

Gerçek hayatta YOLO neredeyse hep B yoluyla kullanılır. A'yı yapmanın faydası, modelin temelden nasıl öğrendiğini görmek ve B'nin ne kadar kazandırdığını ölçebilmek.

## 10. Sıfırdan ve transfer arasındaki karşılaştırma nasıl adil oluyor?

İki eğitimde **her şey aynı**: aynı 1.200 resim, aynı mimari, aynı çözünürlük, aynı eğitim planı (40 epoch'luk), aynı batch, aynı seed. Değişen tek şey modelin başlangıç ağırlıkları. B 3. epoch'ta durdurulduğu için iki modeli **aynı epoch'ta (3.)** karşılaştırdık; A'nın her epoch'taki sonuçları kayıtlı olduğu için bu mümkün. `karsilastir.py` iki eğitimin her epoch'taki sonuçlarını yan yana koyuyor.

## 11. Bölüm B neden sadece 3 epoch eğitildi? Neden daha uzun sürdü?

B, hazır ağırlıkları indirebilmek için bir dizüstü bilgisayarda çalıştırıldı. O bilgisayarda GPU yok ve işlemci, A'nın eğitildiği bulut sunucusundan çok daha yavaş: epoch başına ~1 dakika yerine **6-8 dakika** sürdü. 40 epoch 4-5 saat sürecekti, bu yüzden 3. epoch'ta durdurduk ve A ile **aynı epoch'ta** karşılaştırdık.

Hazır ağırlıklarla başlamak eğitimi yavaşlatmaz: iki model de aynı YOLOv8n, aynı boyut ve aynı hesap. Süre farkı tamamen bilgisayardan. Aynı sebeple B'nin kare başına tahmin süresi de (130 ms) A'nınkinden (18 ms) uzun ölçüldü.

## 12. Bölüm A neden 40 epoch? Daha az ya da daha çok olsa ne olurdu?

Sıfırdan başlayan model ilk 2 epoch'ta hiçbir şey bulamadı, çünkü önce kenar ve şekil gibi temelleri öğrenmesi gerekiyordu. mAP 7. epoch'ta 0,84'e, 20. epoch'ta 0,94'e çıktı, ~30. epoch'tan sonra neredeyse durdu.
- **Daha az (10 epoch):** Daha hızlı biter ama küçük ve üst üste binen nesnelerde daha zayıf kalır.
- **Daha çok (100 epoch):** Bu basit veride çok az kazandırır; uzun sürer ve model eğitim resimlerini ezberlemeye başlayabilir.
- **Hazır ağırlıklarla:** Temeller zaten bilindiği için çok daha az epoch yeterli olur.

## 13. Sentetik veri neden kullandık? Gerçek veri daha iyi olmaz mıydı?

Gerçek veri her zaman daha iyidir, ama:
- Gerçek resimlerde her nesnenin kutusunu **elle** çizmek gerekir; binlerce resim için günler sürer.
- Sentetik veride etiketler **otomatik** ve **hatasız**, nesne sayısı, boyutu ve zorluğu tamamen bizim kontrolümüzde.

Bu yüzden yöntemi öğrenmek ve bütün akışı uçtan uca çalıştırmak için iyi bir başlangıç. Gerçek bir proje için gerçek görüntüler toplanıp etiketlenmeli.

## 14. Sonuçlar neden bu kadar yüksek? Gerçekte de böyle mi olur?

**Hayır.** Nesnelerimiz düz renkli, keskin hatlı ve arka plandan kolayca ayrılıyor. Gerçek kamerada ışık değişir, nesneler küçük, bulanık ve kısmen kapalı olur. Aynı model gerçek görüntülerde belirgin şekilde daha düşük skor alır. Buradaki 0,96 mAP, "yöntem çalışıyor" demek; "gerçek dünyada %96 başarılı" demek değil.

## 15. Kare başına 18 ms iyi mi? (Bölüm A, bulut sunucusu)

Evet. 18 ms ≈ saniyede 55 kare. Sıradan kameralar saniyede 30 kare verir; yani model sıradan bir bilgisayarın işlemcisinde bile kameradan hızlı. Daha büyük resimler (640×640) ya da daha büyük modeller (YOLOv8s, m...) daha yavaş ama daha doğru olur; GPU ile hepsi çok daha hızlı çalışır.
