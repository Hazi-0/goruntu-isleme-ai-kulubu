"""Kendi kameranda dene 1: Haar Cascade ile canlı yüz (ve göz) tespiti.

  python kendi_kameranda_dene/1_yuz_tespiti_haar/yuz_tespiti.py
  python kendi_kameranda_dene/1_yuz_tespiti_haar/yuz_tespiti.py --kamera 1 --goz

Tuşlar:  q / ESC = çık   g = göz tespitini aç/kapat
"""
import argparse
import os
import sys
import time
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kamera import kamera_ac  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--kamera", type=int, default=0, help="kamera numarası (0 = varsayılan)")
p.add_argument("--goz", action="store_true", help="yüzün içinde gözleri de ara")
a = p.parse_args()

# OpenCV ile birlikte gelen, önceden eğitilmiş Haar Cascade dosyaları
yuz_modeli = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
goz_modeli = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
goz_acik = a.goz

kam = kamera_ac(a.kamera)
onceki = time.time()
print("Kamera açıldı. Çıkmak için pencere seçiliyken q'ya bas.")
while True:
    ok, kare = kam.read()
    if not ok:
        print("Kameradan görüntü alınamadı."); break
    kare = cv2.flip(kare, 1)                              # ayna görüntüsü: daha doğal hissettirir
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)          # Haar Cascade gri görüntüde çalışır
    gri = cv2.equalizeHist(gri)                           # ışık farklarını dengele

    yuzler = yuz_modeli.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    for (x, y, w, h) in yuzler:
        cv2.rectangle(kare, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(kare, "yuz", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if goz_acik:
            ust_yari = gri[y:y + h // 2, x:x + w]          # gözler yüzün üst yarısında
            for (gx, gy, gw, gh) in goz_modeli.detectMultiScale(ust_yari, 1.1, 8, minSize=(20, 20)):
                cv2.rectangle(kare, (x + gx, y + gy), (x + gx + gw, y + gy + gh), (255, 200, 0), 2)

    simdi = time.time(); fps = 1 / max(simdi - onceki, 1e-6); onceki = simdi
    cv2.putText(kare, f"yuz: {len(yuzler)}   FPS: {fps:.0f}   goz [g]: {'acik' if goz_acik else 'kapali'}   cik [q]",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.imshow("Haar Cascade - yuz tespiti", kare)

    tus = cv2.waitKey(1) & 0xFF
    if tus in (ord("q"), 27):
        break
    if tus == ord("g"):
        goz_acik = not goz_acik

kam.release()
cv2.destroyAllWindows()
