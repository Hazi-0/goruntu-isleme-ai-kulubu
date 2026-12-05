# 06 · Bölüm B: COCO'dan transfer learning

> [← Dersin ana sayfası](../README.md) · Diğer bölüm: [A · Sıfırdan](../a_sifirdan/)

Bu bölümde model boş başlamıyor. Ultralytics'in **COCO veri setinde önceden eğitilmiş** `yolov8n.pt` modelini alıyoruz. COCO'da 80 sınıf (insan, araba, bisiklet, kuş...) ve 118.000 eğitim resmi var; model kenarları, şekilleri ve "nesne neye benzer" bilgisini oradan zaten öğrenmiş.

Yaptığımız şey, [Ders 05](../../05_transfer_learning/)'teki **ince ayarın** birebir aynısı:
1. Hazır modelin **gövdesini** (öznitelik çıkaran katmanlar) olduğu gibi al.
2. COCO'nun 80 sınıflık **kafasını** at, yerine bizim 3 sınıflık (`drone`, `hedef`, `arac`) kafayı koy. Ultralytics bunu veri setindeki sınıf sayısına bakıp kendisi yapıyor.
3. Bütün modeli bizim 1.200 sentetik resmimizle eğit.

**Adil karşılaştırma için** her şey [Bölüm A](../a_sifirdan/) ile aynı: aynı veri, aynı mimari, 320×320, 40 epoch, batch 32, aynı seed. Tek fark başlangıç ağırlıkları.

```bash
python dersler/06_nesne_tespiti_yolo/veri_uret.py           # veri yoksa
python dersler/06_nesne_tespiti_yolo/egit.py --mod coco      # yolov8n.pt'yi indirir (internet gerekir)
python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod coco
python dersler/06_nesne_tespiti_yolo/karsilastir.py
```

## Sonuçlar

*Bu bölümün çıktıları, eğitim tamamlanınca [`ciktilar/`](ciktilar/) klasörüne eklenecek.*
