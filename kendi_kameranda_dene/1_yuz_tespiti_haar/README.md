# 1 · Haar Cascade ile canlı yüz tespiti

> [← Kendi kameranda dene](../README.md) · **Kod:** [`yuz_tespiti.py`](yuz_tespiti.py)

```bat
python kendi_kameranda_dene\1_yuz_tespiti_haar\yuz_tespiti.py
python kendi_kameranda_dene\1_yuz_tespiti_haar\yuz_tespiti.py --goz      :: gözleri de ara
```

**Tuşlar:** `q` / ESC = çık · `g` = göz tespitini aç/kapat

## Ne görüyorsun?

Kameradaki her yüz **yeşil** bir kutu içine alınıyor; göz tespiti açıksa gözler **mavi** kutuyla işaretleniyor. Üstte kaç yüz bulunduğu ve saniyedeki kare sayısı (FPS) yazıyor.

## Nasıl çalışıyor?

Haar Cascade, derin öğrenmeden önceki (2001, Viola-Jones) klasik bir yöntem. Yapay sinir ağı yok; ama OpenCV ile birlikte **önceden eğitilmiş** bir model dosyası geliyor (`haarcascade_frontalface_default.xml`). Biz sadece bu dosyayı yüklüyoruz.

Her kare için:
1. **Gri tona çevir:** Yöntem renge değil, açık-koyu farklarına bakıyor.
2. **Işığı dengele** (`equalizeHist`): Karanlık ya da çok aydınlık ortamda da kontrast yeterli olsun.
3. **Pencere kaydır:** Görüntünün üzerinde küçük bir pencere her konuma ve farklı boyutlara (`scaleFactor=1.1`: her seferinde %10 büyüt) kaydırılıyor.
4. **Haar öznitelikleri:** Her pencerede basit açık-koyu desenler kontrol ediliyor. Örneğin göz bölgesi yanağa göre daha koyu, burun köprüsü gözlerden daha açık.
5. **Kademeli eleme (cascade):** Önce çok basit testler yapılıyor; yüze benzemeyen pencereler hemen eleniyor. Sadece bütün aşamaları geçen pencereler "yüz" sayılıyor. Bu yüzden hızlı.
6. **Komşu kontrolü** (`minNeighbors=5`): Aynı yeri birbirine yakın en az 5 pencere "yüz" demeli. Bu, yanlış alarmları azaltıyor.

## Dene ve gözle

- **Başını yana çevir:** Model sadece **önden** bakan yüzler için eğitildi; profilde yüzü kaybeder.
- **Elini yüzüne kapat:** Kısmen kapanan yüzü bulamaz.
- **Işığı azalt:** Karanlıkta zorlanır.
- **Arka plana bak:** Bazen yüze benzeyen desenleri (perde, poster) yanlışlıkla yüz sanabilir.

Bu zayıflıklar, neden bugün yüz tespitinde de derin öğrenmeye (CNN, YOLO) geçildiğini gösteriyor. Karşılaştırma için: [06 · YOLO](../../dersler/06_nesne_tespiti_yolo/).
