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

## Bu eğitim nasıl yapıldı? (dürüst not)

- **Nerede:** Bu bölüm, hazır ağırlıkları indirebilmek için kendi dizüstü bilgisayarımda çalıştırıldı: Intel Core i7-1355U işlemci, **ekran kartı (GPU) yok**, ultralytics 8.4.227.
- **Kaç epoch:** Eğitim 40 epoch olarak başlatıldı, ama işlemcide her epoch **6-8 dakika** sürdü (40 epoch ≈ 4-5 saat). Bu yüzden **3. epoch'un sonunda durdurduk** ve o ana kadar kaydedilen en iyi modeli kullandık. Toplam eğitim süresi ~22 dakika.
- **Karşılaştırma nasıl adil oldu:** B'yi, A'nın (sıfırdan) **3. epoch'taki** haliyle karşılaştırdık. A'nın her epoch'taki sonuçları kayıtlı olduğu için ölçümler oradan geldi. Aynı resimler üzerindeki tahmin görselleri için de A'yı ayrıca 3 epoch eğittik. A'nın tam (40 epoch) sonuçları da [Bölüm A](../a_sifirdan/)'da duruyor.
- **Eğitim yarıda kesildiği için:** Model, 40 epoch'luk planın en başında durdu. YOLO ilk 3 epoch'u ısınma (warmup) olarak kullanır, öğrenme oranı henüz düşürülmemiştir ve mozaik açıktır. Yani B buradaki sonuçlara, **eğitimin "ısınma" aşamasında** ulaştı.

### Bu eğitim neden Bölüm A'dan çok daha uzun sürdü?

Model aynı: ikisi de YOLOv8n, ikisinde de 3,0 milyon parametre, aynı resim boyutu ve batch. Hazır ağırlıklarla başlamak, epoch başına yapılan hesabı **değiştirmez**. Farkın sebebi bilgisayar:

| | Bölüm A | Bölüm B |
|---|---|---|
| Nerede eğitildi | Bulut sunucusu (çok çekirdekli sunucu işlemcisi) | Dizüstü (i7-1355U, az güç harcayan bir dizüstü işlemcisi) |
| Epoch başına süre | ~68 sn | ~380-480 sn |
| Kare başına tahmin süresi | 18 ms | 130 ms |

Ayrıca B eğitilirken aynı bilgisayarda başka testler de çalıştı, bu da süreyi biraz uzattı. Aynı bilgisayarda çalıştırılsalar iki modelin epoch başına süresi ve tahmin hızı aynı olurdu. Tam 40 epoch'luk B eğitimi için NVIDIA GPU'lu bir bilgisayarda:

```bash
python dersler/06_nesne_tespiti_yolo/egit.py --mod coco --device 0
```

## Sonuçlar: aynı epoch'ta (3) karşılaştırma

![Karşılaştırma](ciktilar/karsilastirma.png)

| Epoch | A · Sıfırdan mAP@0.5 | B · COCO'dan transfer mAP@0.5 |
|---|---|---|
| 1 | 0,000 | **0,944** |
| 2 | 0,000 | **0,964** |
| 3 | 0,303 | **0,960** |

| | A · Sıfırdan, 3. epoch | **B · COCO'dan transfer, 3. epoch** | A · Sıfırdan, 40. epoch (tam eğitim) |
|---|---|---|---|
| mAP@0.5 | 0,303 | **0,960** | 0,964 |
| mAP@0.5:0.95 | 0,133 | **0,825** | 0,851 |
| Precision | 0,359 | **0,970** | 0,990 |
| Recall | 0,340 | **0,925** | 0,920 |

| | A · Sıfırdan | B · COCO'dan transfer |
|---|---|---|
| mAP@0.5 ≥ 0,90 olduğu ilk epoch | 12 | **1** |
| mAP@0.5 ≥ 0,95 olduğu ilk epoch | 27 | **2** |

**Aynı doğrulama resimleri, ikisi de 3 epoch sonra:**

| A · Sıfırdan, 3 epoch | B · COCO'dan transfer, 3 epoch |
|---|---|
| ![A 3 epoch](../a_sifirdan/ciktilar/tahminler_3_epoch.png) | ![B 3 epoch](ciktilar/tahminler.png) |

> A'nın 3 epoch'luk tahmin görseli için sıfırdan eğitimi aynı ayarlarla yeniden başlatıp 3. epoch'ta durdurduk. Bu tekrarda 3. epoch'taki mAP@0.5 0,33 çıktı (ilk eğitimde 0,30); aradaki küçük fark eğitimdeki rastgelelikten.

### Bu sonuçlar ne anlama geliyor?

1. **Transfer learning'in gücü burada çok net:** COCO'dan başlayan model **daha 1. epoch'ta** mAP@0.5 = 0,94'e ulaştı. Sıfırdan başlayan model 1. epoch'ta hiçbir şey bulamıyordu (0,00) ve 0,90'a ancak **12. epoch'ta** gelebildi.
2. **3 epoch'luk B, 40 epoch'luk A'ya neredeyse eşit:** mAP@0.5 0,960'a karşı 0,964. Yani aynı başarıya **yaklaşık 13 kat daha az epoch** ile ulaştı.
3. **Görsellerdeki fark:** 3 epoch'ta sıfırdan model sadece birkaç nişan tahtasını bulabiliyor ve araçları, drone'ları "hedef" sanıyor. Transfer modeli ise neredeyse her nesneyi doğru sınıf ve yüksek güvenle buluyor.
4. **Neden bu kadar hızlı?** COCO modeli kenar, şekil ve "nesne neye benzer" bilgisini 118.000 resimden zaten öğrenmişti. Bize sadece "bu şekillere drone, hedef, araç denir" kısmını öğretmek kaldı. [Ders 05](../../05_transfer_learning/)'teki ince ayarın aynısı, bu sefer gerçek bir tespit modelinde.

### Sınıf bazında (B, 3. epoch, 200 doğrulama resmi)

| Sınıf | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| drone | 0,985 | 0,961 | 0,973 | 0,861 |
| hedef | 0,958 | 0,962 | 0,966 | 0,849 |
| arac | 0,969 | 0,853 | 0,942 | 0,765 |
| **Tümü** | **0,970** | **0,925** | **0,960** | **0,825** |

| Karışıklık matrisi (normalize) | Precision-Recall eğrisi |
|---|---|
| ![CM](ciktilar/karisiklik_matrisi.png) | ![PR](ciktilar/pr_egrisi.png) |

Video karelerinde tespit:

![Video tespit](ciktilar/video_tespit.gif)

> Karışıklık matrisi ve PR eğrisi, eğitim yarıda kesildiği için YOLO tarafından otomatik çizilmedi; en iyi modelle ayrı bir doğrulama çalıştırılarak üretildi.
