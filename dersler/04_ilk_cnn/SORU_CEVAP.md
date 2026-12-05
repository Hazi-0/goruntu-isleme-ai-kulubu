# 04 · İlk CNN: Soru-Cevap

Bu sayfa, dersi okurken herkesin aklına takılabilecek soruları sade bir dille cevaplıyor. Önce dersin kısa özeti, sonra sorular.

## Bu derste tam olarak ne yaptık?

1. **Veriyi indirdik:** Fashion-MNIST, 28×28 piksellik gri kıyafet resimleri, 10 sınıf (tişört, pantolon, kazak, elbise, mont, sandalet, gömlek, spor ayakkabı, çanta, bot).
2. **İkiye ayırdık:** 60.000 resim **eğitim (train)**, 10.000 resim **test**. Test resimlerine eğitim boyunca hiç dokunmadık.
3. **Boş bir model kurduk:** 3 konvolüsyon katmanı (32, 64 ve 128 filtre), aralarda havuzlama (pooling), en sonda 10 sınıflık bir çıkış. Bütün sayıları rastgele başladı; bu haliyle model %10 civarı tutturur, yani yazı tura atmaktan farksız.
4. **Eğittik:** 60.000 resmi 4 tur (epoch) gösterdik. Her resimde model tahmin etti, hatası ölçüldü ve içindeki bütün sayılar azıcık düzeltildi.
5. **Test ettik:** Hiç görmediği 10.000 resimde **%87,2** doğru bildi.
6. **Modelin içine baktık:** Öğrendiği filtreleri, katman çıktılarını ve Grad-CAM ile resmin neresine baktığını çizdik. Hangi sınıfları karıştırdığını karışıklık matrisiyle bulduk (en çok gömleği).

---

## 1. Train ve test ne demek? Neden ayırıyoruz?

Modeli bir öğrenci gibi düşün:

| | Benzetme | Bizim derste |
|---|---|---|
| **Eğitim (train)** | Ders kitabı: öğrenci buradan çalışır | 60.000 resim |
| **Doğrulama (validation)** | Deneme sınavı: çalışırken "ne durumdayım?" diye bakılır | Bu derste kullanmadık; genelde eğitim verisinin %10-20'si ayrılır ve "artık gelişmiyor, durdur" kararı (early stopping) buna bakarak verilir |
| **Test** | Final sınavı: sorular önceden hiç görülmez | 10.000 resim |

Test resimleri eğitim sırasında **hiç** kullanılmaz, veri artırma bile uygulanmaz. Yoksa model soruları önceden görmüş olur ve %87 gerçek başarıyı göstermez.

## 2. Overfitting (aşırı öğrenme) nedir?

**Ezberlemek.** Öğrenci kitaptaki soruların cevaplarını ezberler ama konuyu anlamaz. Kitaptan sorarsan hepsini bilir, yeni bir soru sorarsan bilemez.

Grafikte şöyle görünür: **eğitim doğruluğu yükselmeye devam ederken test doğruluğu düşmeye başlar.**

Çareleri:
- **Veri artırma (augmentation):** aynı resmi biraz değiştirip göstermek (aşağıda).
- **Dropout:** eğitimde her adımda bazı nöronları rastgele kapatmak; model tek bir ipucuna güvenemez. Bizim modelde %30.
- **Early stopping:** test değil doğrulama doğruluğu düşmeye başlayınca eğitimi durdurmak.
- **Daha çok veri:** en iyi çare, ama en pahalısı.

## 3. Veri artırma tam olarak neye uygulanıyor?

Sadece **60.000 eğitim resmine**, ve her tur (epoch) **anında, rastgele**. Diskte yeni resim oluşmaz. Bizim derste her resim:
- %50 ihtimalle yatay çevriliyor,
- ±8° döndürülüyor ve %8'e kadar kaydırılıyor.

4 turda model 60.000 × 4 = **240.000 farklı görünüm** görmüş oluyor. Ama bunlar gerçekten yeni resim kadar değerli değil; aynı tişörtün biraz yamuk hali hâlâ aynı tişört. Faydası şu: model "tişört biraz dönükse de tişörttür" diye **dönme, kayma ve ışık değişimine karşı dayanıklı** olmayı öğreniyor.

## 4. Model bir gömleği nasıl tanıyor?

Katman katman, basitten karmaşığa:

1. **1. katman:** 32 küçük 3×3 filtre resmin üzerinde kayıyor. Bazıları kenar buluyor (dikey, yatay, çapraz), bazıları bulanıklaştırıyor. → [`ciktilar/filtreler.png`](ciktilar/filtreler.png)
2. **Havuzlama (pooling):** her 2×2 bölgeden en güçlü değeri alıp resmi yarıya küçültüyor (28 → 14 → 7). Önemli bilgi kalıyor, hesap azalıyor.
3. **Derin katmanlar:** kenarları birleştirip daha büyük parçaları tanıyor: yaka, düğme dizisi, kol, taban.
4. **Son katman:** her sınıf için bir puan veriyor, örneğin *Gömlek %78, Tişört %15, Mont %5…* En yüksek puan tahmin oluyor.

**Ders 03'ten farkı:** orada kuralları biz yazdık ("yuvarlaksa paradır"). Burada kuralları (filtreleri) model **kendisi keşfediyor**. Modelin resmin neresine baktığını [`ciktilar/gradcam.png`](ciktilar/gradcam.png) gösteriyor.

## 5. Model hazır mı geliyor, yoksa biz mi kuruyoruz? Neyi biz yazıyoruz, neyi model öğreniyor?

İki ayrı parça var:

| | Ne? | Kim yazdı? |
|---|---|---|
| **Mimari** | Kaç katman, her katmanda kaç filtre, hangi sırayla. Boş bir **kalıp**. | **Biz** yazdık (`KucukCNN` sınıfı, ~15 satır) |
| **Ağırlıklar** | Filtrelerin içindeki sayılar (toplam 94.410 sayı) | Kimse: **rastgele başladı**, eğitimde **öğrenildi** |

PyTorch bize sadece **lego parçalarını** (Conv2d, MaxPool, Linear…) ve **türev hesabını** (hangi sayıyı ne kadar değiştirmeli) hazır veriyor.

Benzetme: bisikletin kadrosunu biz kurduk (mimari), ama bisiklete binmeyi denerken düşe kalka öğrendi (ağırlıklar).

Başkasının **eğittiği** ağırlıkları alıp kullanmak da mümkün; buna transfer learning denir → [05 · Transfer Learning](../05_transfer_learning/).

## 6. Bir filtrenin içinde kaç sayı var ve eğitim adım adım nasıl ilerliyor?

**a) Her 3×3 filtrede 9 sayı var ve 9'u da ayrı ayrı öğreniliyor.** (Artı bir tane "bias" sayısı.) Eğitimin başında rastgele bir filtre:

```
[ 0.12  -0.40   0.33 ]
[-0.05   0.21  -0.18 ]
[ 0.27  -0.09   0.02 ]
```

Eğitim ilerledikçe kendiliğinden Sobel'e benzeyebilir:

```
[ -1   0   1 ]
[ -2   0   2 ]
[ -1   0   1 ]
```

(Daha derin katmanlarda bir filtre önceki katmanın 32 kanalının hepsine bakar, yani 3×3×32 = 288 sayı taşır.)

**b) Eğitim ayrı aşamalardan oluşmuyor.** Filtreler önce uygulanıp sonra ayrıca eğitilmiyor; her adımda şu dördü birlikte oluyor:

1. **İleri geçiş (forward):** resim modelden geçer, tahmin çıkar.
2. **Kayıp (loss):** tahmin ne kadar yanlış, tek bir sayıyla ölçülür.
3. **Geri geçiş (backward):** her sayının hataya ne kadar katkı yaptığı hesaplanır ve **bütün sayılar azıcık** düzeltilir.
4. Sıradaki resim gruba geçilir.

> **Özet:** tahmin et → hatayı ölç → sayıları azıcık düzelt → tekrarla. Bunu 4 turda ~1.900 kez (128'lik gruplarla) yaptık.

## 7. Filtredeki 9 sayı tam olarak ne anlama geliyor?

Her sayı, altına denk gelen pikselle **çarpılır**, 9 çarpım **toplanır**, sonuç yeni resmin o noktasındaki değer olur.

- **Pozitif** sayı: o pikseli artırır (önemli, "bunu istiyorum").
- **Negatif** sayı: o pikseli azaltır ("bunun tersini istiyorum").
- **0:** o piksel umursanmaz.
- **Büyüklük:** ne kadar önemli olduğu.

Sobel X filtresiyle iki örnek:

| Resim parçası | Hesap | Sonuç | Anlamı |
|---|---|---|---|
| Düz duvar, her yer 100 | (-1-2-1)·100 + (1+2+1)·100 | **0** | Kenar yok |
| Solu siyah (0), sağı beyaz (255) | (-1-2-1)·0 + (1+2+1)·255 | **1020** | Güçlü dikey kenar |

Başka örnekler:
- **Bulanıklaştırma:** 9 sayının hepsi 1/9 → komşuların ortalaması.
- **Yatay kenar:** aynı Sobel'in 90° döndürülmüşü (üst satır negatif, alt satır pozitif).

Bu çarp-topla işlemini kendimiz yazıp OpenCV ile karşılaştırdık → [02 · Konvolüsyon](../02_konvolusyon_ve_filtreler/).

## Videolar

- [3Blue1Brown · But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) — konvolüsyonun görsel anlatımı
- [Computerphile · Finding the Edges (Sobel Operator)](https://www.youtube.com/watch?v=uihBwtPIBxM) — 7. sorudaki Sobel filtresi
- [CNN nasıl çalışır?](https://www.youtube.com/watch?v=QzY57FaENXg) — katmanların birlikte nasıl çalıştığı
