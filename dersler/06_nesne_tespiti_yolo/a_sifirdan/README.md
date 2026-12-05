# 06 · Bölüm A: YOLOv8n'i sıfırdan eğitmek

> [← Dersin ana sayfası](../README.md) · Diğer bölüm: [B · COCO'dan transfer learning](../b_transfer_coco/)
>
> Bu bölüm bulut sunucusunda, işlemcide (GPU yok) eğitildi: epoch başına ~68 sn, 40 epoch toplam ~45 dk.

Bu bölümde model **hiçbir şey bilmeden**, rastgele ağırlıklarla (`yolov8n.yaml`) başladı ve her şeyi bizim 1.200 sentetik resmimizden öğrendi.

```bash
python dersler/06_nesne_tespiti_yolo/egit.py --mod sifirdan
python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod sifirdan
```

## 40 epoch'luk eğitim: ne oldu?

Her epoch'ta:
1. 1.200 eğitim resmi karıştırılıp 32'şerli gruplara bölünüyor → **38 adım**.
2. Her adımda model 32 resimde tahmin yapıyor, tahminler etiketlerle karşılaştırılıp **hata (loss)** hesaplanıyor, sayılar biraz düzeltiliyor. Hata üç parçadan oluşuyor: kutunun yeri ne kadar yanlış, sınıf ne kadar yanlış, kutunun kenarları ne kadar yanlış.
3. Epoch bitince model **200 doğrulama resminde** sınanıyor; precision, recall ve mAP hesaplanıyor.
4. O ana kadarki en iyi model `best.pt` olarak kaydediliyor.

Her epoch CPU'da ~68 saniye sürdü; 40 epoch toplam **~45 dakika**.

| Epoch | Eğitim hatası (kutu) | Precision | Recall | mAP@0.5 | Ne oluyor? |
|---|---|---|---|---|---|
| 1 | 4,00 | 0 | 0 | 0 | Rastgele ağırlıklar; model hiçbir şey bulamıyor |
| 3 | 2,22 | 0,36 | 0,34 | 0,30 | İlk nesneleri bulmaya başladı |
| 5 | 1,81 | 0,61 | 0,56 | 0,59 | Şekilleri ayırt etmeyi öğreniyor |
| 7 | 1,49 | 0,86 | 0,74 | 0,84 | Hızlı yükseliş |
| 10 | 1,31 | 0,90 | 0,77 | 0,89 | Kolay kısım bitti |
| 20 | 0,96 | 0,95 | 0,89 | 0,94 | Yavaş ilerleme: küçük ve üst üste binen nesneler |
| 30 | 0,81 | 0,97 | 0,91 | 0,96 | |
| 40 | 0,58 | **0,99** | **0,92** | **0,96** | Eğri düzleşti |

![Eğitim eğrileri](ciktilar/egitim_egrileri.png)

- **Neden 40 epoch?** Sıfırdan başlayan model önce temelleri (kenar, şekil) öğrenmek zorunda; ilk 2 epoch'ta hiçbir şey bulamadı. Eğri ~30. epoch'tan sonra düzleşiyor; 40, "artık belirgin bir kazanç yok" dediğimiz nokta. Hazır ağırlıklarla ([Bölüm B](../b_transfer_coco/)) başlansaydı çok daha az epoch yeterdi.
- **Son 10 epoch'ta hata neden birden düştü?** YOLO son 10 epoch'ta mozaiği kapatıyor ve modeli normal, tek parça resimlerle bitiriyor. Resimler kolaylaştığı için eğitim hatası düşüyor.
- **Hızlı deneme:** Sadece akışı görmek istersen `--epochs 10` ile ~12 dakikada bitirebilirsin. Bizim 40 epoch'luk eğitimde 10. epoch'taki mAP@0.5 0,89'du; 10 epoch'luk bir eğitimin de kabaca bu seviyede kalması beklenir (ayrıca denemedik).

## Sonuçlar

YOLOv8n (3,0 milyon parametre), sıfırdan, 320×320 çözünürlükte, 40 epoch. 200 doğrulama resminde:

| Sınıf | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| drone | 0,994 | 0,935 | 0,974 | 0,886 |
| hedef | 0,989 | 0,949 | 0,972 | 0,884 |
| arac | 0,988 | 0,877 | 0,946 | 0,783 |
| **Tümü** | **0,990** | **0,921** | **0,964** | **0,851** |

CPU'da görüntü başına medyan çıkarım süresi: **18 ms (~55 FPS)**.

**Hiç görmediği doğrulama resimlerinde tespitler** (sayılar güven skoru):

![Tahminler](ciktilar/tahminler.png)

| Karışıklık matrisi (normalize) | Precision-Recall eğrisi |
|---|---|
| ![CM](ciktilar/karisiklik_matrisi.png) | ![PR](ciktilar/pr_egrisi.png) |

Ne anlama geliyor?
- **Precision 0,99:** Model "buldum" dediğinde neredeyse hep haklı.
- **Recall 0,92:** Nesnelerin ~%8'ini kaçırıyor. En zayıf sınıf `arac` (0,877): küçük ve üst üste binen araçları kaçırıyor.
- İkinci satırın ilk görselinde astronot yamasını 0,46 güvenle "hedef" sanması tipik bir **yanlış alarm**. Halka şeklindeki her şey nişan tahtasına benziyor. Güven eşiğini yükseltmek bunu eler, ama bu sefer bazı gerçek nesneler de kaçar.


## 3 epoch'ta durdurulsaydı?

Bölüm B ile aynı epoch'ta karşılaştırabilmek için aynı eğitimi yeniden başlatıp 3. epoch'ta durdurduk. Aynı doğrulama resimlerinde, 3 epoch'luk sıfırdan model sadece birkaç nişan tahtasını bulabiliyor ve diğer nesneleri de "hedef" sanıyor (mAP@0.5 ≈ 0,3):

![3 epoch](ciktilar/tahminler_3_epoch.png)

Aynı 3 epoch'ta COCO'dan başlayan modelin sonucu için: [Bölüm B](../b_transfer_coco/).
