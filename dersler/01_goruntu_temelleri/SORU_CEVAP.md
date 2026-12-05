# 01 · Görüntü Temelleri: Soru-Cevap

## Bu derste ne yaptık?
1. Bir astronot fotoğrafını açıp bilgisayarın onu nasıl sakladığına baktık.
2. Renk kanallarına ayırdık, farklı renk uzaylarına çevirdik.
3. Küçültüp büyüterek yeniden boyutlandırma yöntemlerini karşılaştırdık.
4. Modelin istediği biçime (CHW, standardize) çevirip geri aldık; hiçbir bilgi kaybolmadığını ölçtük.

## Bilgisayar bir resmi nasıl görüyor?
Sayı tablosu olarak. Bizim fotoğraf **512 × 512 × 3** sayı: 512 satır, 512 sütun ve her nokta için 3 renk (kırmızı, yeşil, mavi). Her sayı **0 (karanlık) ile 255 (en parlak)** arası. Toplam ~786.000 sayı.

## BGR / RGB karışıklığı nedir?
OpenCV renkleri **B-G-R** sırasıyla (mavi önce), diğer kütüphaneler **R-G-B** sırasıyla tutar. Karıştırırsan program hata vermez, ama kırmızı ile mavi yer değiştirir: astronotun yüzü mavi olur ([`renk_uzaylari.png`](ciktilar/renk_uzaylari.png), en sağ). Model de sessizce kötüleşir. Buna "sessiz hata" diyoruz.

## HWC ve CHW ne demek?
Sayıların hangi sırayla dizildiği. **HWC** (yükseklik, genişlik, kanal): OpenCV ve resim dosyaları. **CHW** (kanal önce): PyTorch. Önce bütün kırmızılar, sonra bütün yeşiller, sonra bütün maviler gelir. Modele vermeden önce `transpose` ile çeviriyoruz.

## Standardize etmek ne demek, neden yapıyoruz?
Sayıları önce 0-1 arasına çekiyoruz (255'e bölerek), sonra her kanaldan ortalamayı çıkarıp sapmaya bölüyoruz. Sonuç kabaca -2 ile +2 arası oluyor. Model, sayılar sıfır etrafında ve benzer ölçekteyken çok daha kolay öğreniyor. Hazır modeller (ImageNet) bu işlemi bekler; unutulursa yine sessiz hata olur.

## "Gidiş-dönüş farkı 0" ne demek?
Resmi standardize edip CHW'ye çevirdik, sonra tersini yapıp geri aldık. Orijinalle aradaki en büyük piksel farkı **0** çıktı: dönüşümü doğru yazarsak hiçbir bilgi kaybolmuyor.

## Videolar
- [3Blue1Brown · But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) — sonraki derse hazırlık
