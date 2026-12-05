# Gimbal Takip Simülasyonu

> **Gerçek hayatta nerede kullanılır?** Bu klasör, derslerde öğrendiklerimizin gerçek bir projede nasıl kullanıldığını gösteren örnek: geliştirmekte olduğum **hedef takip eden gimbal** projesi.
>
> **Gerçek proje:** [Hazi-0/ai-target-tracking-gimbal](https://github.com/Hazi-0/ai-target-tracking-gimbal) (hâlâ geliştiriliyor) · **Kod:** [`gimbal_takip_sim.py`](gimbal_takip_sim.py) · **Süre:** ~20 sn

## Bu nedir, ne değildir?

- **Gerçek proje** bir donanım projesi: ESP32-CAM kamera, STM32 mikrodenetleyici (FreeRTOS), iki servo motorlu (pan/tilt) bir gimbal. Kamera hedefi bulur, gimbal kamerayı hedefe doğru çevirir. Bu sistem **hâlâ geliştirme aşamasında**; donanım tarafı üzerinde çalışmaya devam ediyorum.
- **Bu klasördeki kod** o sistemin **tamamen Python ile yazılmış bir simülasyonu**. Kamera, gimbal, motorlar ve kablo bağlantısı bilgisayarda taklit ediliyor; hiçbir donanım gerekmiyor.
- Simülasyonun amacı: kartlar ve motorlar elimde olmadan **algoritmayı** (tespit → haberleşme → PID kontrol) test edebilmek ve ayarlarını bulmak.

## Fikir tek cümlede

**Kamera hedefi görür → model hedefin yerini bulur → hedef görüntünün ortasından ne kadar uzakta, hesaplanır → PID bu farkı kapatacak kadar gimbalı çevirir → hedef hep görüntünün ortasında kalır.**

```
Kamera (160×120) → Tespit (x, y, güven) → CRC-8'li paket → [%3 bit hatası] → Paket çözme → Pan/Tilt PID → Gimbal hareketi
   ESP32-CAM          ESP32-CAM           UART kablosu                          STM32              STM32          servolar
```

## GIF'te ne görüyorsun?

![Takip](ciktilar/takip.gif)

> **Not:** Bu görüntü **gerçek bir İHA çekimi değil**. Arazi (tarlalar, yol, ağaçlar, binalar, dere) bilgisayarda üretildi; yukarıdan bakan bir İHA kamerasının göreceği sahneyi **temsil ediyor**. GIF'in altındaki yazı da bunu belirtiyor.

Adım adım:

1. **Arka plan:** yukarıdan bakan bir İHA kamerasının gördüğü arazi. Yolda **kırmızı bir araç** gidiyor; takip edilecek hedef bu.
2. **Kamera görüntüsü:** GIF'in kendisi, gimbalın o an baktığı yer. Gerçek ESP32-CAM gibi düşük çözünürlüklü (160×120) bir görüntü; GIF'te okunsun diye büyütüldü.
3. **Yeşil artı (nişangâh):** görüntünün tam ortası. Amaç hedefi hep burada tutmak.
4. **Sarı kutu:** tespit adımının "hedef burada" dediği yer. Sarı çizgi, ortadan hedefe olan **hatayı** gösteriyor. PID'in düzeltmeye çalıştığı şey bu çizginin uzunluğu.
5. **Sol üstteki yazılar:** `HEDEF KİLİTLİ` = hedef bulundu ve paket sağlam geldi. Paket bozulursa ya da hedef görünmezse `HEDEF ARANIYOR` yazar ve gimbal o kare yerinde bekler. Altında kare numarası ve hata (piksel) var.
6. **Sağ üstteki mini harita:** bütün arazi. Yeşil çerçeve kameranın o an baktığı yeri, kırmızı nokta aracı gösteriyor. Araç hareket ettikçe çerçevenin onu nasıl izlediğini buradan görebilirsin.
7. **Kare 150 civarı:** araç aniden yan yola kırıyor (ani manevra). Kutu bir an merkezden uzaklaşıyor, PID birkaç karede tekrar ortalıyor.

## Kodun içinde ne oluyor?

| Gerçek sistemdeki parça | Simülasyondaki karşılığı |
|---|---|
| ESP32-CAM'in gördüğü görüntü | Araziden kesilen 160×120'lik pencere |
| Hedef tespiti (gerçekte Edge Impulse FOMO modeli) | Renk maskesiyle kırmızı aracın merkezini bulma (`detect()`) |
| ESP32 → STM32 UART haberleşmesi | CRC-8'li paket oluşturma ve çözme; hatta rastgele bit bozulması |
| STM32'deki pan/tilt PID | Python'daki `PID` sınıfı |
| Servo motorlar | Pencerenin arazi üzerinde kaydırılması |

```bash
python projeler/gimbal_takip_simulasyonu/gimbal_takip_sim.py
```

## Sonuçlar

| Ölçüm | Sadece P | PID |
|---|---|---|
| Ortalama takip hatası | 29 px | **11 px** |
| Maksimum takip hatası (ani manevra dahil) | 68 px | **24 px** |

![Takip hatası](ciktilar/takip_hatasi.png)

- **Sadece P** kontrolcü hedefin hep biraz arkasından geliyor; PID'deki **I** (integral) bu sürekli gecikmeyi kapatıyor, ani manevradan sonra da daha hızlı toparlıyor.
- Hatta %3 olasılıkla tek bit bozuldu; CRC-8 bozuk paketlerin **8'ini de** yakaladı, hiçbiri yanlış motor komutuna dönüşmedi.
- Örnek paket: `AA 55 | 01 | 07 | 50 00 3C 00 E5 2A 00 | 74` → preamble, tip (0x01 hedef var, 0x02 hedef yok), uzunluk, x/y (int16), güven (uint8), kare sayacı (uint16), CRC-8 (poly 0x07).

## Protokol taslağındaki açık sorulara cevaplar
| Soru (`docs/protocol.md`) | Simülasyondaki seçim |
|---|---|
| CRC-8 mi CRC-16 mı? | 12 baytlık pakette CRC-8 tüm tek bit hatalarını yakalıyor; hat çok gürültülüyse CRC-16 |
| Koordinatların ölçeği ve tipi | Piksel, `int16` (negatif değer = hedef yok) |
| Hedef bulunamadığında? | Tip `0x02` paketi; gimbal yerinde kalır |

## Simülasyon ile gerçek arasındaki farklar
- Gerçek kamerada bulanıklık, titreşim, ışık değişimi ve gecikme var; burada yok ya da çok az.
- Gerçek servolar anında dönmez, ataleti vardır; burada gimbal komutu hemen uygular.
- Tespit burada renk ile yapılıyor; gerçekte bir yapay zekâ modeli (FOMO) kullanılıyor.

Bu yüzden simülasyonda bulunan PID ayarları gerçek sistem için **iyi bir başlangıç noktası**, ama donanım üzerinde yeniden ince ayar gerekecek.

## Sonraki adım
`detect()` fonksiyonu şimdilik renk tabanlı. [06 · Nesne Tespiti](../../dersler/06_nesne_tespiti_yolo/) dersindeki YOLO modeli ya da Edge Impulse FOMO modeli ile değiştirilince sistemin geri kalanı aynen çalışır.
