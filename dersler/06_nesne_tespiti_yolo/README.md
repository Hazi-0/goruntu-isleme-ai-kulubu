# 06 · Nesne Tespiti: YOLOv8

> **Kaynak:** dl4cv · *Lesson 10 – Object Detection* ve *Lesson 11 – YOLOv5* (burada güncel sürüm YOLOv8, Ultralytics)
> **Kod:** [`veri_uret.py`](veri_uret.py) · [`egit.py`](egit.py) · [`tahmin_et.py`](tahmin_et.py) · [`karsilastir.py`](karsilastir.py) · **Süre:** her bölüm CPU'da ~45 dk, GPU'da birkaç dakika
>
> Kafana takılan sorular için: **[Soru-Cevap](SORU_CEVAP.md)**

![Video tespit](a_sifirdan/ciktilar/video_tespit.gif)

*Bölüm A'daki (sıfırdan eğitilen) modelin, hiç görmediği hareketli karelerdeki tespitleri.*

## 1. Şimdiye kadar yaptığımızdan farkı ne?

Ders 04 ve 05'te **sınıflandırma** yaptık: modele bir resim verdik, o da tek bir cevap verdi, örneğin "bu bir gömlek". Bu yaklaşımın üç sınırı var:
- Resimde **tek bir nesne** olduğunu varsayıyor.
- Nesnenin resmin **neresinde** olduğunu söylemiyor.
- Her resme **tek tek, durağan** (statik) bir fotoğraf olarak bakıyoruz.

Gerçek dünyada ise kamera sürekli görüntü akıtıyor ve bir karede birden fazla şey olabiliyor: iki araç, bir drone, bir hedef... Bize "ne var?" değil, **"ne var, kaç tane var ve her biri nerede?"** sorusunun cevabı lazım. Buna **nesne tespiti** (object detection) denir.

| | Sınıflandırma (Ders 04-05) | Nesne tespiti (bu ders) |
|---|---|---|
| Soru | Resimde ne var? | Ne var, kaç tane, **nerede**? |
| Çıktı | Tek etiket: "gömlek" | Her nesne için: kutu + sınıf + güven skoru |
| Nesne sayısı | 1 | 0, 1, 5, 20... |
| Tipik kullanım | Tek fotoğraf | Video akışı, canlı kamera |

## 2. YOLO nasıl çalışıyor? Adım adım

YOLO, *You Only Look Once* ("sadece bir kez bak") demek. Adı, en önemli özelliğinden geliyor: resme **tek bir kez** bakıp bütün nesneleri **aynı anda** buluyor.

![Sentetik örnek](ciktilar/sentetik_ornek.png)

1. **Resim modele girer.** Bizim derste 320×320 piksel.
2. **Gövde öznitelikleri çıkarır.** Ders 04'teki gibi konvolüsyon katmanları kenar, köşe, şekil gibi özellikleri buluyor. Burada yeni bir şey yok, aynı mantık.
3. **Resim ızgaraya bölünür.** Yukarıdaki üçüncü görselde 10×10'luk ızgara var. Her hücre kendi bölgesinden **sorumlu**. Bir nesnenin merkezi hangi hücreye düşüyorsa (renkli kareler), o nesneyi o hücre bulmakla görevli.
   YOLOv8 aslında aynı anda üç ızgara kullanıyor: küçük nesneler için ince (40×40), orta (20×20) ve büyük nesneler için kaba (10×10).
4. **Her hücre tahmin yapar.** Her hücre şunları söylüyor:
   - **Kutu:** "Burada bir nesne varsa, kutusu şu kadar sağa, şu kadar aşağıya, şu genişlikte ve yükseklikte."
   - **Sınıf skorları:** "Bu nesne %95 drone, %3 hedef, %2 araç."
5. **Güveni düşük tahminler atılır.** Çoğu hücre boş bir yere bakıyor, skorları düşük. Bir eşiğin (bizde 0,35) altındaki tahminler siliniyor.
6. **Tekrarlanan kutular temizlenir (NMS).** Aynı drone'u yan yana birkaç hücre birden bulabilir; ortaya üst üste binmiş 3-4 kutu çıkar. NMS bunların içinden **en güvenli olanı** tutup, onunla çok örtüşen diğerlerini siliyor. Sonuçta her nesne için **tek kutu** kalıyor.
7. **Çıktı:** Her nesne için `[sınıf, güven, x1, y1, x2, y2]`.

Bütün bu adımlar **tek bir ileri geçişte** (forward pass) oluyor. Model resmi parça parça taramıyor, her şeyi bir kerede hesaplıyor. Hızının sırrı bu.

## 3. Terimler

| Terim | Anlamı |
|---|---|
| **Sınırlayıcı kutu (bounding box)** | Nesneyi saran dikdörtgen. Sol-üst ve sağ-alt köşe ya da merkez + genişlik + yükseklik ile tanımlanır. |
| **Sınıf (class)** | Nesnenin türü. Bizde 3 sınıf var: `drone`, `hedef`, `arac`. |
| **Güven skoru (confidence)** | Modelin "burada gerçekten bu nesne var" konusunda ne kadar emin olduğu (0-1). Görsellerdeki kutuların yanındaki sayılar. |
| **Etiket (label)** | Eğitim için her resimdeki doğru cevap: hangi nesne, kutusu nerede. YOLO'da her resmin yanında aynı adlı bir `.txt` dosyası olur. |
| **YOLO etiket formatı** | Her satır bir nesne: `sınıf x_merkez y_merkez genişlik yükseklik`. Hepsi resim boyutuna bölünmüş, yani 0-1 arası. |
| **IoU (Intersection over Union)** | İki kutunun ne kadar örtüştüğü: ortak alan ÷ toplam alan. 1 = birebir aynı, 0 = hiç değmiyor. Tahmin kutusu ile gerçek kutu arasındaki IoU 0,5'in üstündeyse tahmin "doğru yerde" sayılır. |
| **NMS (Non-Maximum Suppression)** | Aynı nesne için çıkan fazla kutuları silen adım (yukarıda 6. adım). |
| **Precision (kesinlik)** | Modelin "buldum" dediklerinin ne kadarı gerçekten doğru. Düşükse çok yanlış alarm veriyor. |
| **Recall (duyarlılık)** | Gerçekte var olan nesnelerin ne kadarını bulabildi. Düşükse nesneleri kaçırıyor. |
| **mAP@0.5** | Tespitin genel başarı notu (0-1). IoU ≥ 0,5 olunca "doğru" sayıp, bütün güven eşiklerinde ve bütün sınıflarda precision-recall dengesinin ortalaması. |
| **mAP@0.5:0.95** | Aynı not, ama kutunun çok daha **sıkı** oturmasını istiyor (IoU 0,5'ten 0,95'e kadar). Daha zor, bu yüzden hep daha düşük çıkar. |
| **Epoch** | Eğitim setindeki bütün resimlerin modele bir kez gösterilmesi. |
| **Batch** | Tek adımda birlikte gösterilen resim sayısı. Bizde 32. |
| **Çıkarım (inference)** | Eğitilmiş modelin yeni bir resim üzerinde tahmin yapması. |
| **ms/kare ve FPS** | Bir kare için çıkarımın kaç milisaniye sürdüğü, ve buna göre saniyede kaç kare işlenebildiği. 18 ms/kare ≈ 1000 ÷ 18 ≈ **55 FPS**. |

### Train, validation ve test: bu derste nasıl kullandık?

| Bölüm | Bu derste | Ne için? | Benzetme |
|---|---|---|---|
| **Train (eğitim)** | 1.200 sentetik resim | Model bunlardan öğreniyor, sayılarını bunlara göre düzeltiyor. | Ders kitabı |
| **Validation (doğrulama)** | 200 sentetik resim | Her epoch sonunda model bunlarla **sınanıyor**. Model bunlardan öğrenmiyor; ama biz "kaç epoch yeter, eğitim iyi gidiyor mu?" kararını bunlara bakarak veriyoruz. | Deneme sınavı |
| **Test** | Ayrı bir test seti yok | Hiçbir karara karışmamış, en son bir kez bakılan veri. | Final sınavı |

Bu derste **ayrı bir test seti ayırmadık**. Sonuçlar tablosundaki sayılar 200 doğrulama resminden geliyor; yukarıdaki GIF'teki video kareleri ise modelin hiç görmediği yeni kareler. Gerçek bir projede doğrulama setine bakarak ayar yapıldığı için, son ölçüm **hiç dokunulmamış ayrı bir test setinde** yapılmalı.

## 4. Neden gerçek zamanlı sistemlerde (drone gibi) YOLO kullanılıyor?

- **Hızlı:** Tek geçişte bütün nesneleri bulduğu için bizim küçük modelimiz sıradan bir CPU'da bile kare başına **18 ms** sürüyor (~55 FPS). Kameralar genelde 30 FPS görüntü verir; model kameradan hızlı.
- **Birden fazla nesne:** Bir karede kaç nesne olursa olsun süre değişmiyor.
- **Konum bilgisi:** Kutunun merkezi, nesnenin görüntüdeki yerini veriyor. Bir drone ya da kamera sistemi "hedef ekranın solunda, sola dön" kararını bununla verebiliyor.
- **Küçük cihazlarda çalışabiliyor:** YOLOv8n ("nano") sadece 3 milyon parametre. Jetson, Raspberry Pi gibi drone'a takılabilecek küçük bilgisayarlarda çalışabiliyor.
- **Hız/doğruluk seçeneği:** Aynı ailede n, s, m, l, x boyutları var. Cihazın gücüne göre seçiliyor.

Eski yöntemler resmi küçük pencerelerle tek tek tarayıp her pencereyi ayrı ayrı sınıflandırıyordu. Bu, bir kare için yüzlerce, binlerce kez model çalıştırmak demekti; canlı video için çok yavaştı.

## 5. Veri setini nasıl ürettik? (sentetik veri)

Tespit modeli eğitmek için binlerce resimde her nesnenin etrafına **elle kutu çizmek** gerekir. Bu çok zaman alır. Biz bunun yerine resimleri ve etiketlerini **bilgisayara ürettirdik** ([`veri_uret.py`](veri_uret.py)). Böylece etiketler hem otomatik hem de %100 doğru oldu.

Her resim için adımlar:
1. **Arka plan seç:** Hazır örnek fotoğraflardan (astronot, kedi, kahve, çakıl, tuğla, çimen...) rastgele bir parça kesip 320×320 yap. Rastgele aynala, parlaklığını değiştir.
2. **1-4 nesne çiz:** Her biri rastgele sınıf, boyut (28-110 piksel), renk, konum ve açıda.

   | Sınıf | Nasıl çiziliyor? |
   |---|---|
   | `drone` | X şeklinde gövde + 4 pervane halkası |
   | `hedef` | İç içe renkli halkalar (nişan tahtası) |
   | `arac` | Gövde + kabin + 2 tekerlek |

3. **Kutuyu hesapla:** Nesneyi çizerken bir de maske çiziyoruz; maskenin en sol, en sağ, en üst ve en alt noktası kutuyu veriyor.
4. **Zorlaştır:** %40 ihtimalle bulanıklık, %40 ihtimalle gürültü ekle. Gerçek kameradaki bozulmaları biraz taklit etmek için.
5. **Kaydet:** Resmi `.jpg`, etiketi aynı adlı `.txt` olarak yaz.

Toplam **1.200 eğitim + 200 doğrulama** resmi üretildi. Yukarıdaki görseldeki resmin etiket dosyası ([`ciktilar/sentetik_ornek_etiket.txt`](ciktilar/sentetik_ornek_etiket.txt)):

```
2 0.670 0.669 0.241 0.244     ← araç:  merkez (%67, %67), boyut %24 × %24
1 0.237 0.847 0.181 0.181     ← hedef: merkez (%24, %85), boyut %18 × %18
0 0.798 0.158 0.297 0.297     ← drone: merkez (%80, %16), boyut %30 × %30
```

Eğitim sırasında YOLO kendisi de veri artırma yapıyor. En önemlisi **mozaik**: 4 resmi tek karede birleştiriyor. Böylece model nesneleri farklı boyut ve konumlarda görüyor:

![Eğitim mozaiği](ciktilar/egitim_mozaik.jpg)

## 6. Dersin iki bölümü: sıfırdan ve transfer learning

Aynı veri, aynı model mimarisi (YOLOv8n), aynı ayarlar (320×320, 40 epoch, batch 32) ile modeli **iki farklı başlangıç noktasından** eğitiyoruz. Tek fark, modelin içindeki sayıların nereden başladığı:

| | [**A · Sıfırdan**](a_sifirdan/) | [**B · COCO'dan transfer learning**](b_transfer_coco/) |
|---|---|---|
| Başlangıç | `yolov8n.yaml`: sadece mimari, **rastgele** ağırlıklar | `yolov8n.pt`: COCO'da **önceden eğitilmiş** ağırlıklar |
| Model önceden ne biliyor? | Hiçbir şey | 80 sınıf (insan, araba, kuş...), 118.000 resimden öğrenilmiş kenar, şekil, nesne bilgisi |
| Ders 05'teki karşılığı | "Sıfırdan" | "İnce ayar" |
| Çıktılar | [`a_sifirdan/ciktilar/`](a_sifirdan/ciktilar/) | [`b_transfer_coco/ciktilar/`](b_transfer_coco/ciktilar/) |

**Neden ikisini birden yapıyoruz?** Ders 05'te transfer learning'in faydasını küçük bir modelle gördük. Burada aynı soruyu gerçek bir tespit modeliyle soruyoruz: **Hazır bilgiyle başlamak, aynı sürede ne kadar daha iyi bir model veriyor?** Gerçek projelerde YOLO neredeyse hep B yoluyla kullanılır; A ise modelin temelden nasıl öğrendiğini görmek için.

### Sonuç: aynı epoch'ta karşılaştırma

![Karşılaştırma](b_transfer_coco/ciktilar/karsilastirma.png)

| | A · Sıfırdan, 3. epoch | **B · COCO'dan transfer, 3. epoch** | A · Sıfırdan, 40. epoch |
|---|---|---|---|
| mAP@0.5 | 0,303 | **0,960** | 0,964 |
| mAP@0.5:0.95 | 0,133 | **0,825** | 0,851 |
| mAP@0.5 ≥ 0,90 olduğu ilk epoch | 12 | **1** | |

COCO'dan başlayan model **3 epoch'ta**, sıfırdan modelin **40 epoch'ta** ulaştığı seviyeye neredeyse geldi. Ayrıntılar ve aynı resimlerdeki tahmin görselleri: [Bölüm B](b_transfer_coco/).

> **Neden B sadece 3 epoch?** A bulut sunucusunda eğitildi (epoch başına ~1 dk). B'nin hazır ağırlıkları indirmesi gerektiği için kendi dizüstü bilgisayarımda çalıştırıldı. Orada GPU yok ve işlemci daha yavaş; epoch başına 6-8 dakika sürdü, yani 40 epoch 4-5 saat sürecekti. Bu yüzden B'yi 3. epoch'ta durdurup A ile **aynı epoch'ta** karşılaştırdık. Model aynı olduğu için aradaki süre farkı tamamen bilgisayardan kaynaklanıyor. GPU'lu bir bilgisayarda tam sürüm: `python dersler/06_nesne_tespiti_yolo/egit.py --mod coco --device 0`

Karşılaştırma tablosunu üreten script: [`karsilastir.py`](karsilastir.py) → [`b_transfer_coco/ciktilar/karsilastirma.md`](b_transfer_coco/ciktilar/karsilastirma.md).

## 7. Çalıştırma

```bash
python dersler/06_nesne_tespiti_yolo/veri_uret.py                   # ortak veri: 1.200 eğitim + 200 doğrulama

# Bölüm A: sıfırdan
python dersler/06_nesne_tespiti_yolo/egit.py --mod sifirdan
python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod sifirdan    # -> a_sifirdan/ciktilar/

# Bölüm B: COCO'dan transfer learning (internet gerekir, yolov8n.pt otomatik iner)
python dersler/06_nesne_tespiti_yolo/egit.py --mod coco
python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod coco        # -> b_transfer_coco/ciktilar/
python dersler/06_nesne_tespiti_yolo/karsilastir.py                 # A ve B yan yana
```

GPU varsa `egit.py`'ye `--device 0` ekle.

> **Dürüst not: Bu sonuçlar gerçekte beklenecek sonuçlardan çok daha iyi görünüyor. Verimiz sentetik ve basit: nesneler düz renkli, keskin hatlı ve arka plandan kolayca ayrılıyor. Gerçek bir İHA kamerasında ışık değişir, nesneler küçük, bulanık ve kısmen kapalı olur, arka plan çok daha karmaşıktır. Aynı model gerçek görüntülerde belirgin şekilde daha düşük skor alır. Gerçek bir proje için sonraki adım, gerçek görüntüler toplayıp etiketlemek ve hazır (COCO) ağırlıklardan ince ayar yapmaktır.**

---

**Canlı denemek istersen:** [Kendi kameranda dene](../../kendi_kameranda_dene/) · [Ana sayfa](../../README.md)
