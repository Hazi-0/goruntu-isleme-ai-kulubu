# 02 · Konvolüsyon ve Filtreler: Soru-Cevap

## Bu derste ne yaptık?
1. Konvolüsyonu 10 satırla **kendimiz** yazdık.
2. OpenCV'nin hazır fonksiyonuyla karşılaştırdık: fark **0,0**.
3. Bulanıklaştırma, keskinleştirme, Sobel ve Canny filtrelerini denedik.
4. Gürültülü bir resmi Gaussian ve median filtreyle temizleyip karşılaştırdık.

## Çekirdek (kernel) nedir?
Küçük bir sayı penceresi, mesela 3×3 = 9 sayı. Bir **büyüteç** gibi resmin üzerinde sol üstten sağ alta kayar. Her durakta altındaki 9 pikseli kendi 9 sayısıyla çarpar ve toplar; çıkan sayı yeni resmin o noktası olur. Sayıları değiştirirsen büyütecin "gördüğü şey" değişir: ortalama alırsa bulanıklaştırır, sağ ile solun farkını alırsa kenar bulur. Sayıların anlamı için: [04 · Soru-Cevap, 7. soru](../04_ilk_cnn/SORU_CEVAP.md#7-filtredeki-9-sayı-tam-olarak-ne-anlama-geliyor).

## Kendi yazdığımız konvolüsyon ile OpenCV'ninki neden aynı çıktı?
Çünkü ikisi de aynı çarp-topla işlemini yapıyor; OpenCV sadece çok daha hızlı yapıyor. Maksimum fark **0,0** çıktı. İşin arkasında sihir yok.

## Pooling (havuzlama) nedir?
Resmi küçültmenin akıllıca bir yolu: her 2×2'lik bölgeden **en büyük** değeri alır. Resim yarıya iner ama "burada güçlü bir kenar var" bilgisi kaybolmaz. CNN'lerde katmanların arasında kullanılır (bkz. Ders 04: 28 → 14 → 7).

## İnterpolasyon nedir? (Ders 01'deki yeniden boyutlandırma)
Resmi büyütürken **olmayan yeni pikselleri tahmin etmek**. Diyelim ki yan yana iki piksel var, biri 100, biri 200, ve aralarına yeni bir piksel lazım:

| Yöntem | Yeni piksel | Sonuç |
|---|---|---|
| Nearest (en yakın) | 100 veya 200, hangisi yakınsa | Keskin ama kareli |
| Bilinear (doğrusal) | **150** (aradaki ortalama) | Yumuşak |
| Bicubic | 4×4 komşuya bakan daha akıllı bir eğri | Daha net |

## Gürültüde neden median kazandı?
Tuz-biber gürültüsü tek tek bembeyaz ya da simsiyah noktalardır. Gaussian bu noktaların değerini komşulara **yayar** (gri lekeler). Median ise 9 komşuyu sıralayıp **ortancayı** seçer; tek bir aşırı değer ortaya hiç çıkamaz, nokta tamamen silinir.

## Videolar
- [3Blue1Brown · But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA)
- [Computerphile · Finding the Edges (Sobel Operator)](https://www.youtube.com/watch?v=uihBwtPIBxM)
