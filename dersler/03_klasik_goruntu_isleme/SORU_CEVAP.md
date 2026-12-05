# 03 · Klasik Görüntü İşleme: Soru-Cevap

## Bu derste ne yaptık?
1. Bozuk paraları önce eşiklemeyle (21 buldu), sonra Hough çember yöntemiyle saydık (**24/24**).
2. Patoloji resminde renk uzayını değiştirip boyalı dokuyu ayırdık.
3. Haar Cascade ile yüz bulduk.
4. ORB ile döndürülmüş ve küçültülmüş bir resimde aynı noktaları eşleştirdik.

## Burada yapay zekâ var mı?
**Hayır.** Bu dersteki bütün kuralları **biz yazdık**: "şu parlaklıktan açıksa nesnedir", "yuvarlaksa paradır". Hiçbir şey veriden öğrenilmedi. Ders 04'teki CNN ise kuralları (filtreleri) kendisi keşfediyor; fark tam olarak bu.

## Eşikleme neden 21 buldu, Hough neden 24?
Eşikleme sadece **parlaklığa** bakar: birbirine değen iki parayı tek beyaz leke olarak görür ve bir sayar. Hough ise **şekle** bakar: kenarlardan "burada şu yarıçapta bir çember var" diye oylama yapar, yapışık paralar da ayrı çemberler olarak çıkar. Ders: problemi tanırsan (paralar yuvarlak) doğru aracı seçersin.

## Renk uzayı değiştirmek segmentasyonda neden işe yaradı?
RGB'de kahverengi boya, kırmızı, yeşil ve mavinin karışımı olarak üç kanala dağılmış durumda. HED uzayı ise patoloji boyalarını (hematoksilen, eozin, DAB) **ayrı kanallara** ayırıyor. Kahverengi boya tek bir kanalda toplanınca, ayırmak için tek bir eşik yetiyor.

## ORB nedir?
İki adımlı bir yöntem:
1. **Anahtar noktalar:** resimde köşe gibi "kolay tanınan" noktaları bulur.
2. **Parmak izi:** her noktanın çevresini kısa bir 0/1 dizisiyle özetler.

İki resimde parmak izleri benzeyen noktalar **eşleştirilir**. Resim döndürülse veya küçültülse bile parmak izi büyük ölçüde aynı kalır. Çok hızlıdır; drone'larda harita çıkarma ve konum bulmada kullanılır.

## Haar Cascade hâlâ kullanılıyor mu?
Evet, özellikle çok zayıf cihazlarda. 2001'den kalma, binlerce basit açık-koyu dikdörtgen testini art arda uygular. Derin öğrenme modelleri daha doğru ama çok daha ağır.

## Videolar
- [Computerphile · Finding the Edges (Sobel Operator)](https://www.youtube.com/watch?v=uihBwtPIBxM) — eşikleme ve Hough'un dayandığı kenar bulma
