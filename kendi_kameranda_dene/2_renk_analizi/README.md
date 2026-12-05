# 2 · Canlı renk analizi: kırmızı, yeşil, mavi

> [← Kendi kameranda dene](../README.md) · **Kod:** [`renk_analizi.py`](renk_analizi.py)

```bat
python kendi_kameranda_dene\2_renk_analizi\renk_analizi.py
python kendi_kameranda_dene\2_renk_analizi\renk_analizi.py --min-alan 800   :: daha küçük lekeleri de yakala
```

**Tuşlar:** `q` / ESC = çık · `m` = renk maskelerini alt tarafta göster/gizle

## Ne görüyorsun?

Kameranın gördüğü kırmızı, yeşil ve mavi nesneler kendi renklerinde kutu içine alınıyor ve üstüne adı yazılıyor. Üstteki şeritte her renkten kaç nesne bulunduğu ve o rengin görüntünün yüzde kaçını kapladığı var. `m` tuşuyla her rengin **maskesini** (beyaz = o renk bulundu) görebilirsin.

Denemek için kırmızı, yeşil, mavi renkli bir kalem, kitap ya da tişört tut.

## Nasıl çalışıyor?

Yapay zekâ yok; tamamen klasik görüntü işleme. Her kare için:

1. **BGR → HSV:** Kameradan gelen görüntü BGR (mavi-yeşil-kırmızı) formatında. Bunu HSV'ye çeviriyoruz:
   - **H (ton):** Rengin kendisi (0-179). Kırmızı ~0 ve ~179, yeşil ~60, mavi ~110.
   - **S (doygunluk):** Rengin ne kadar canlı olduğu. Gri, beyaz, siyahta düşük.
   - **V (parlaklık):** Ne kadar aydınlık olduğu.

   **Neden HSV?** BGR'de "kırmızı" ışığa göre çok değişir: gölgedeki kırmızı ile güneşteki kırmızının B, G, R sayıları çok farklıdır. HSV'de ise ton (H) neredeyse aynı kalır, sadece V değişir. Böylece rengi tek bir aralıkla tarif edebiliyoruz.
2. **Maske (`inRange`):** Her renk için "H şu aralıkta, S ve V yeterince yüksek" olan pikselleri beyaz, diğerlerini siyah yapıyoruz. Kırmızı, renk çemberinin iki ucunda olduğu için iki aralığın birleşimi.

   | Renk | H aralığı | S en az | V en az |
   |---|---|---|---|
   | Kırmızı | 0-10 ve 170-179 | 120 | 70 |
   | Yeşil | 40-85 | 80 | 60 |
   | Mavi | 95-130 | 120 | 60 |

3. **Temizlik (morfoloji):** *Açma* (open) maskedeki tek tük gürültü noktalarını siliyor, *kapama* (close) nesnelerin içindeki küçük delikleri dolduruyor.
4. **Lekeleri bul (`findContours`):** Maskedeki her beyaz bölgenin sınırını çiziyoruz.
5. **Kutu içine al (`boundingRect`):** `--min-alan`dan (varsayılan 1.500 piksel) büyük her bölgenin etrafına kutu çiziyoruz. Küçükler gürültü sayılıp atılıyor.

## Dene ve gözle

- **Işığı değiştir:** Çok karanlıkta (V düşük) ya da çok parlak beyaz ışıkta (S düşük) renkler kaybolabilir.
- **Ten rengi ve ahşap:** Kırmızıya yakın tonlar olduğu için bazen kırmızı sanılabilir.
- **Ayarları değiştir:** `renk_analizi.py` içindeki `RENKLER` sözlüğünden aralıkları değiştirip farklı renkler (ör. sarı: H 20-35) ekleyebilirsin.

Bu yöntem, [gimbal takip simülasyonundaki](../../projeler/gimbal_takip_simulasyonu/) `detect()` fonksiyonuyla aynı mantık: kırmızı hedefi renk maskesiyle bulup merkezini hesaplıyor.
