# 06 · Nesne Tespiti: YOLOv8

> **Kaynak:** dl4cv · *Lesson 10 – Object Detection* ve *Lesson 11 – YOLOv5* (burada güncel sürüm YOLOv8, Ultralytics)
> **Kod:** [`veri_uret.py`](veri_uret.py) · [`egit.py`](egit.py) · [`tahmin_et.py`](tahmin_et.py) · **Süre:** CPU'da ~35-45 dk, GPU'da birkaç dakika

Sınıflandırma "resimde ne var?" sorusunu cevaplar; **tespit** ise "ne var ve **nerede**?" sorusunu. YOLO (*You Only Look Once*) görüntüyü tek seferde bir ızgaraya bölüp her hücre için kutu, nesne olma olasılığı ve sınıf tahmin eder. Bu yüzden gerçek zamanlı çalışır ve drone, gimbal gibi sistemlerin standart seçimidir.

![Video tespit](ciktilar/video_tespit.gif)

## Çalıştırma

```bash
python dersler/06_nesne_tespiti_yolo/veri_uret.py     # data/sentetik_tespit: 1.200 eğitim + 200 doğrulama
python dersler/06_nesne_tespiti_yolo/egit.py          # YOLOv8n'i sıfırdan 40 epoch eğitir (GPU: --device 0)
python dersler/06_nesne_tespiti_yolo/tahmin_et.py     # ciktilar/ altına görseller, tablolar, GIF
```

## Veri seti: sentetik drone / hedef / araç

Gerçek bir veri seti indirmek yerine, kontrolü tamamen bizde olan bir veri seti **ürettik** ([`veri_uret.py`](veri_uret.py)): rastgele arka plan kesitleri üzerine rastgele boyut, açı ve renkte üç sınıf nesne çiziliyor, bazen bulanıklık ve gürültü ekleniyor. Etiketler **YOLO formatında** (`sınıf x_merkez y_merkez genişlik yükseklik`, hepsi 0-1 arası) otomatik yazılıyor.

| Sınıf | Görünüm |
|---|---|
| `drone` | X gövde + 4 pervane |
| `hedef` | İç içe renkli halkalar (nişan tahtası) |
| `arac` | Gövde + kabin + 2 tekerlek |

YOLO eğitim sırasında görüntüleri **mozaik** halinde birleştirip artırır (4 görüntü tek karede):

![Eğitim mozaiği](ciktilar/egitim_mozaik.jpg)

## Sonuçlar

YOLOv8n (3,0 milyon parametre), **hazır ağırlık olmadan, sıfırdan**, 320×320 çözünürlükte, 40 epoch.

| Sınıf | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| drone | 0,994 | 0,935 | 0,974 | 0,886 |
| hedef | 0,989 | 0,949 | 0,972 | 0,884 |
| arac | 0,988 | 0,877 | 0,946 | 0,783 |
| **Tümü** | **0,990** | **0,921** | **0,964** | **0,851** |

CPU'da görüntü başına medyan çıkarım süresi: **18 ms (~55 FPS)**.

![Eğitim eğrileri](ciktilar/egitim_egrileri.png)

**Hiç görmediği doğrulama görüntülerinde tespitler** (sayılar güven skoru):

![Tahminler](ciktilar/tahminler.png)

| Karışıklık matrisi (normalize) | Precision-Recall eğrisi |
|---|---|
| ![CM](ciktilar/karisiklik_matrisi.png) | ![PR](ciktilar/pr_egrisi.png) |

## Ne öğrendik?
- **Metrikler:** *Precision* = bulduklarının ne kadarı doğru; *Recall* = gerçek nesnelerin ne kadarını buldu; *mAP@0.5* = kutu en az %50 örtüşürse doğru sayılınca ortalama başarı; *mAP@0.5:0.95* daha sıkı kutu ister.
- **Araç sınıfı en zayıf** (recall 0,877): küçük ve üst üste binen araçlarda kaçırmalar var. İkinci satırın ilk görselinde astronot yamasını 0,46 güvenle "hedef" sanması da tipik bir yanlış pozitif; güven eşiğini yükseltmek bunu eler.
- **Sıfırdan eğitim mümkün ama yavaş:** ilk epoch'ta mAP 0'dı, 7. epoch'ta 0,7'ye, 40. epoch'ta 0,96'ya çıktı. COCO ağırlıklarıyla (`--hazir`) aynı seviyeye çok daha hızlı ulaşılır (bkz. [05 · Transfer Learning](../05_transfer_learning/)).
- **Sentetik veri bir başlangıçtır:** gerçek kamerada ışık, bulanıklık ve arka plan çok daha zordur. Gerçek proje için kendi görüntülerimizi toplayıp etiketlememiz gerekecek (sunumdaki Öneri 1 ve 2).

## Gimbal projesine bağlantı
[Gimbal takip simülasyonundaki](../../projeler/gimbal_takip_simulasyonu/) `detect()` fonksiyonu şu an renk tabanlı. Bu modelin çıktısındaki kutunun merkezi `(x, y)`, güveni de `güven` alanı olarak aynı CRC'li pakete konabilir. ESP32-CAM için YOLO yerine daha hafif **FOMO** kullanılacak; YOLO ise dizüstü veya Jetson tarafında referans model olur.

## Kendin dene
1. `veri_uret.py`'ye dördüncü bir sınıf ekle (ör. `kus`) ve yeniden eğit.
2. `--imgsz 160` ile eğit: hız ne kadar artıyor, mAP ne kadar düşüyor? (ESP32 için önemli soru)
3. İnternet erişimin varsa `--hazir` ile COCO ağırlıklarından başla ve epoch başına mAP'i karşılaştır.
