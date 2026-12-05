"""Kendi kameranda dene 2: canlı renk analizi. Kırmızı, yeşil ve mavi bölgeleri kutu içine alır.

  python kendi_kameranda_dene/2_renk_analizi/renk_analizi.py
  python kendi_kameranda_dene/2_renk_analizi/renk_analizi.py --kamera 1 --min-alan 800

Tuşlar:  q / ESC = çık   m = maskeleri göster/gizle
"""
import argparse
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kamera import kamera_ac  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--kamera", type=int, default=0)
p.add_argument("--min-alan", type=int, default=1500, help="bundan küçük lekeler yok sayılır (piksel)")
a = p.parse_args()

# HSV aralıkları (OpenCV'de H: 0-179, S: 0-255, V: 0-255).
# Kırmızı, renk çemberinin iki ucunda olduğu için iki aralıktan oluşur.
RENKLER = {
    "kirmizi": {"araliklar": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))], "ciz": (0, 0, 255)},
    "yesil":   {"araliklar": [((40, 80, 60), (85, 255, 255))], "ciz": (0, 200, 0)},
    "mavi":    {"araliklar": [((95, 120, 60), (130, 255, 255))], "ciz": (255, 80, 0)},
}
cekirdek = np.ones((5, 5), np.uint8)
maske_goster = False

kam = kamera_ac(a.kamera)
print("Kamera açıldı. Çıkmak için pencere seçiliyken q'ya bas.")
while True:
    ok, kare = kam.read()
    if not ok:
        print("Kameradan görüntü alınamadı."); break
    kare = cv2.flip(kare, 1)
    hsv = cv2.cvtColor(cv2.GaussianBlur(kare, (5, 5), 0), cv2.COLOR_BGR2HSV)   # 1) BGR -> HSV
    maskeler, ozet = [], []
    for ad, r in RENKLER.items():
        maske = np.zeros(hsv.shape[:2], np.uint8)
        for alt, ust in r["araliklar"]:                                         # 2) renk aralığına göre maske
            maske |= cv2.inRange(hsv, alt, ust)
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)              # 3) küçük gürültüyü sil
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)             #    delikleri kapat
        konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # 4) lekeleri bul
        sayi = 0
        for k in konturlar:
            if cv2.contourArea(k) < a.min_alan:
                continue
            x, y, w, h = cv2.boundingRect(k)                                    # 5) lekeyi kutu içine al
            cv2.rectangle(kare, (x - 3, y - 3), (x + w + 3, y + h + 3), (255, 255, 255), 2)
            cv2.rectangle(kare, (x, y), (x + w, y + h), r["ciz"], 2)
            ty = y - 8 if y > 50 else y + h + 20                                # yazı üst şeridin altında kalmasın
            cv2.putText(kare, ad, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
            cv2.putText(kare, ad, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, r["ciz"], 2)
            sayi += 1
        oran = 100 * cv2.countNonZero(maske) / maske.size
        ozet.append(f"{ad}: {sayi} (%{oran:.0f})")
        maskeler.append(cv2.cvtColor(maske, cv2.COLOR_GRAY2BGR))

    cv2.rectangle(kare, (0, 0), (kare.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(kare, "   ".join(ozet) + "   maske [m]  cik [q]", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if maske_goster:
        kucuk = [cv2.resize(m, (kare.shape[1] // 3, kare.shape[0] // 3)) for m in maskeler]
        for m, ad in zip(kucuk, RENKLER):
            cv2.putText(m, ad, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        alt = np.hstack(kucuk)
        alt = cv2.resize(alt, (kare.shape[1], alt.shape[0]))
        goster = np.vstack([kare, alt])
    else:
        goster = kare
    cv2.imshow("Renk analizi - kirmizi / yesil / mavi", goster)

    tus = cv2.waitKey(1) & 0xFF
    if tus in (ord("q"), 27):
        break
    if tus == ord("m"):
        maske_goster = not maske_goster

kam.release()
cv2.destroyAllWindows()
