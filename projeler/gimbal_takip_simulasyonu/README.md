# Gimbal Takip Simülasyonu

> **Bağlantılı proje:** [Hazi-0/ai-target-tracking-gimbal](https://github.com/Hazi-0/ai-target-tracking-gimbal)
> **Kod:** [`gimbal_takip_sim.py`](gimbal_takip_sim.py) · **Süre:** ~20 sn

Gerçek sistemde ESP32-CAM hedefi bulur, konumu CRC'li UART paketiyle STM32'ye gönderir, STM32 de pan/tilt PID ile servoları sürer. Bu script aynı döngüyü **donanımsız** çalıştırır; böylece protokol ve PID, kartlar gelmeden test edilebilir.

```bash
python projeler/gimbal_takip_simulasyonu/gimbal_takip_sim.py
```

```
Kamera (160×120) → Tespit (x, y, güven) → CRC-8'li paket → [%3 bit hatası] → Paket çözme → Pan/Tilt PID → Gimbal hareketi
```

![Takip](ciktilar/takip.gif)

## Sonuçlar

| Ölçüm | Sadece P | PID |
|---|---|---|
| Ortalama takip hatası | 36 px | **12 px** |
| Maksimum takip hatası (ani manevra dahil) | 80 px | **23 px** |

![Takip hatası](ciktilar/takip_hatasi.png)

- Hatta %3 olasılıkla tek bit bozuldu; CRC-8 bozuk paketlerin **8'ini de** yakaladı, hiçbiri yanlış komuta dönüşmedi.
- Örnek paket: `AA 55 | 01 | 07 | 50 00 3C 00 E5 2A 00 | 74` → preamble, tip (0x01 hedef var, 0x02 hedef yok), uzunluk, x/y (int16), güven (uint8), kare sayacı (uint16), CRC-8 (poly 0x07).

## Protokol taslağındaki açık sorulara cevaplar
| Soru (`docs/protocol.md`) | Simülasyondaki seçim |
|---|---|
| CRC-8 mi CRC-16 mı? | 12 baytlık pakette CRC-8 tüm tek bit hatalarını yakalıyor; hat çok gürültülüyse CRC-16 |
| Koordinatların ölçeği ve tipi | Piksel, `int16` (negatif değer = hedef yok) |
| Hedef bulunamadığında? | Tip `0x02` paketi; gimbal yerinde kalır |

## Sonraki adım
`detect()` fonksiyonu şimdilik renk tabanlı. [06 · Nesne Tespiti](../../dersler/06_nesne_tespiti_yolo/) dersindeki YOLO modeli ya da Edge Impulse FOMO modeli ile değiştirilince sistemin geri kalanı aynen çalışır.
