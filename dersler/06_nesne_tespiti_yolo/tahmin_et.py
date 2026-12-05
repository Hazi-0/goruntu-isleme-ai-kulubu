"""06 - Eğitilmiş YOLO modeliyle tahmin, ölçüm ve video (GIF) çıktısı.

  python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod sifirdan   -> a_sifirdan/ciktilar/
  python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod coco       -> b_transfer_coco/ciktilar/

Üretir (ilgili ciktilar/ klasörüne):
  ciktilar/tahminler.png       doğrulama görüntülerinde tespitler (güven skorlarıyla)
  ciktilar/egitim_egrileri.png kayıp ve mAP eğrileri (results.csv'den)
  ciktilar/sinif_basari.md     sınıf bazında precision / recall / mAP
  ciktilar/video_tespit.gif    hareket eden nesnelerde kare kare tespit (video akışı senaryosu)
  ciktilar/hiz.md              CPU'da kare başına çıkarım süresi
  ciktilar/karisiklik_matrisi.png, pr_egrisi.png, results.csv  (eğitim klasöründen kopya)
"""
import argparse
import shutil
import os
import sys
import time
import glob
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURASI)
from veri_uret import arka_plan, ciz, SINIFLAR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mod", choices=["sifirdan", "coco"], default="sifirdan")
MOD = ap.parse_args().mod
OUT = os.path.join(BURASI, "a_sifirdan" if MOD == "sifirdan" else "b_transfer_coco", "ciktilar"); os.makedirs(OUT, exist_ok=True)
RUN = os.path.join(BURASI, "calismalar", "sentetik" if MOD == "sifirdan" else "coco")
BASLIK = "sıfırdan eğitildi" if MOD == "sifirdan" else "COCO ağırlıklarından ince ayar"
if not os.path.exists(os.path.join(RUN, "weights", "best.pt")):
    raise SystemExit(f"Model yok: önce  python dersler/06_nesne_tespiti_yolo/egit.py --mod {MOD}")
for kaynak, hedef in [("results.csv", "results.csv"), ("confusion_matrix_normalized.png", "karisiklik_matrisi.png"),
                      ("BoxPR_curve.png", "pr_egrisi.png")]:
    if os.path.exists(os.path.join(RUN, kaynak)):
        shutil.copy(os.path.join(RUN, kaynak), os.path.join(OUT, hedef))
VERI = os.path.join(BURASI, "..", "..", "data", "sentetik_tespit")
model = YOLO(os.path.join(RUN, "weights", "best.pt"))
RENK = {0: (255, 140, 0), 1: (40, 170, 255), 2: (60, 220, 90)}


def ciz_kutular(img, res):
    out = img.copy()
    for b, c, s in zip(res.boxes.xyxy.numpy().astype(int), res.boxes.cls.numpy().astype(int), res.boxes.conf.numpy()):
        cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), RENK[c], 2)
        cv2.putText(out, f"{SINIFLAR[c]} {s:.2f}", (b[0], max(12, b[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RENK[c], 1, cv2.LINE_AA)
    return out


# 1) Doğrulama görüntülerinde tahminler
yollar = sorted(glob.glob(os.path.join(VERI, "images", "val", "*.jpg")))[:12]
fig, ax = plt.subplots(3, 4, figsize=(16, 12.4))
for a, yol in zip(ax.ravel(), yollar):
    img = cv2.cvtColor(cv2.imread(yol), cv2.COLOR_BGR2RGB)
    r = model.predict(img, imgsz=320, conf=0.35, verbose=False)[0]
    a.imshow(ciz_kutular(img, r)); a.axis("off")
plt.suptitle(f"YOLOv8n ({BASLIK}): hiç görmediği doğrulama görüntülerinde tespitler", fontsize=15)
plt.tight_layout(); plt.savefig(f"{OUT}/tahminler.png", dpi=90); plt.close()

# 2) Eğitim eğrileri
import csv
rows = list(csv.DictReader(open(os.path.join(RUN, "results.csv"))))
k = lambda name: [float(r[name]) for r in rows]
ep = k("epoch")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(ep, k("train/box_loss"), label="Kutu kaybı"); ax[0].plot(ep, k("train/cls_loss"), label="Sınıf kaybı")
ax[0].plot(ep, k("train/dfl_loss"), label="DFL kaybı"); ax[0].set_title("Eğitim kayıpları"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ep, k("metrics/mAP50(B)"), label="mAP@0.5", lw=2); ax[1].plot(ep, k("metrics/mAP50-95(B)"), label="mAP@0.5:0.95", lw=2)
ax[1].plot(ep, k("metrics/precision(B)"), "--", label="Precision"); ax[1].plot(ep, k("metrics/recall(B)"), "--", label="Recall")
ax[1].set_title("Doğrulama metrikleri"); ax[1].set_xlabel("Epoch"); ax[1].set_ylim(0, 1); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/egitim_egrileri.png", dpi=110); plt.close()

# 3) Sınıf bazında başarı
m = model.val(data=os.path.join(VERI, "data.yaml"), imgsz=320, device="cpu", verbose=False, plots=False, workers=0,
              project=os.path.join(BURASI, "calismalar"), name=f"val_{MOD}", exist_ok=True)
with open(f"{OUT}/sinif_basari.md", "w", encoding="utf-8") as f:
    f.write("| Sınıf | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |\n|---|---|---|---|---|\n")
    for i, c in enumerate(m.box.ap_class_index):
        p_, r_, a50, a = m.box.class_result(i)
        f.write(f"| {SINIFLAR[int(c)]} | {p_:.3f} | {r_:.3f} | {a50:.3f} | {a:.3f} |\n")
    f.write(f"| **Tümü** | {m.box.mp:.3f} | {m.box.mr:.3f} | {m.box.map50:.3f} | {m.box.map:.3f} |\n")
print(open(f"{OUT}/sinif_basari.md", encoding="utf-8").read())

# 4) Video: hareket eden üç nesne, kare kare tespit
rng = np.random.default_rng(7)
bg = arka_plan(rng, 320)
kareler, sureler = [], []
for t in range(60):
    img = bg.copy()
    ciz(img, 0, int(160 + 110 * np.sin(t / 9)), int(90 + 30 * np.cos(t / 7)), 70, t / 6, np.random.default_rng(1))
    ciz(img, 1, int(70 + 2 * t), 230, 60, 0, np.random.default_rng(2))
    ciz(img, 2, int(290 - 2.5 * t), int(250 - 1.2 * t), 80, 0.2 * np.sin(t / 5), np.random.default_rng(3))
    t0 = time.perf_counter(); r = model.predict(img, imgsz=320, conf=0.35, verbose=False)[0]; sureler.append(time.perf_counter() - t0)
    v = ciz_kutular(img, r)
    cv2.putText(v, f"kare {t}  {1000 * sureler[-1]:.0f} ms", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    kareler.append(Image.fromarray(v).quantize(96))
kareler[0].save(f"{OUT}/video_tespit.gif", save_all=True, append_images=kareler[1:], duration=90, loop=0)
kareler[30].convert("RGB").save(f"{OUT}/video_kare.png")
ms = 1000 * float(np.median(sureler[5:]))
with open(f"{OUT}/hiz.md", "w", encoding="utf-8") as f:
    f.write(f"CPU'da 320x320 görüntü başına medyan çıkarım süresi: **{ms:.0f} ms** (~{1000 / ms:.0f} FPS)\n")
print(open(f"{OUT}/hiz.md", encoding="utf-8").read())
