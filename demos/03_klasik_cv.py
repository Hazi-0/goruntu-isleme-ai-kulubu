"""03 - Klasik bilgisayarlı görü: eşikleme + morfoloji ile nesne sayma,
renk uzayı (HED) ile hücre segmentasyonu, Haar Cascade ile yüz tespiti, ORB ile özellik eşleme.
Derin öğrenme olmadan neler yapılabileceğini gösterir.
"""
import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT, exist_ok=True)

# 1) Bozuk para sayma: adaptif eşikleme + morfoloji + bağlantılı bileşenler
coins = data.coins()
blur = cv2.GaussianBlur(coins, (5, 5), 0)
th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -5)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
clean = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=2)
clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k, iterations=3)
from scipy import ndimage
clean = (ndimage.binary_fill_holes(clean > 0) * 255).astype(np.uint8)
n, lab, stats, cent = cv2.connectedComponentsWithStats(clean)
naive = sum(1 for i in range(1, n) if stats[i][4] >= 300)
print("Naif eşikleme ile bulunan bileşen:", naive, "(yapışık paralar birleşiyor)")

# Daha iyi yöntem: Hough Çember Dönüşümü (şekil bilgisini kullanır)
circles = cv2.HoughCircles(cv2.medianBlur(coins, 5), cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
                           param1=120, param2=26, minRadius=18, maxRadius=50)
vis = cv2.cvtColor(coins, cv2.COLOR_GRAY2RGB)
circles = np.round(circles[0]).astype(int)
for idx, (x, y, r) in enumerate(circles, 1):
    cv2.circle(vis, (x, y), r, (255, 60, 60), 2)
    cv2.putText(vis, str(idx), (x - 7, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
print("Hough ile bulunan bozuk para:", len(circles))
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].imshow(coins, cmap="gray"); ax[0].set_title("Giriş (gerçekte 24 para)")
ax[1].imshow(clean, cmap="gray"); ax[1].set_title(f"Naif eşikleme: {naive} bileşen (yapışanlar birleşti)")
ax[2].imshow(vis); ax[2].set_title(f"Hough çemberleri: {len(circles)} para")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/03_para_sayma.png", dpi=100); plt.close()

# 2) Renk uzayı ile segmentasyon: patoloji görüntüsünde kahverengi (DAB) boyalı hücreleri bulma
#    RGB -> HED (Hematoksilen-Eozin-DAB) dönüşümü, boyaları ayrı kanallara ayırır.
#    (dl4cv Ders 07'deki meme kanseri sınıflandırma projesine giriş niteliğinde.)
from skimage.color import rgb2hed
img = data.immunohistochemistry()
dab = rgb2hed(img)[..., 2]
lo, hi = np.percentile(dab, (1, 99.5))
dab_u8 = (np.clip((dab - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
_, mask = cv2.threshold(dab_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
n_cells, _, st, _ = cv2.connectedComponentsWithStats(mask)
n_cells = int((st[1:, 4] > 40).sum())
seg = img.copy()
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(seg, [c for c in cnts if cv2.contourArea(c) > 40], -1, (0, 255, 0), 2)
print("DAB pozitif bölge sayısı:", n_cells, "| kaplama oranı: %", round(100 * (mask > 0).mean(), 1))
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(img); ax[0].set_title("Giriş: immünohistokimya kesiti")
ax[1].imshow(dab_u8, cmap="gray"); ax[1].set_title("HED uzayı: DAB (kahverengi boya) kanalı")
ax[2].imshow(seg); ax[2].set_title(f"Otsu eşikleme: {n_cells} pozitif bölge (%{100 * (mask > 0).mean():.0f} alan)")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/03_renk_segmentasyonu.png", dpi=100); plt.close()

# 3) Haar Cascade ile yüz tespiti (Viola-Jones, 2001)
astro = data.astronaut()
casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = casc.detectMultiScale(cv2.cvtColor(astro, cv2.COLOR_RGB2GRAY), 1.1, 5, minSize=(40, 40))
det = astro.copy()
for (x, y, w, h) in faces:
    cv2.rectangle(det, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(det, "yuz", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
print("Bulunan yüz:", len(faces))
plt.figure(figsize=(6, 6)); plt.imshow(det); plt.title(f"Haar Cascade: {len(faces)} yüz"); plt.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/03_yuz_tespiti.png", dpi=100); plt.close()

# 4) ORB özellik eşleme: döndürülmüş + ölçeklenmiş görüntüde aynı noktaları bul
g1 = cv2.cvtColor(astro, cv2.COLOR_RGB2GRAY)
M = cv2.getRotationMatrix2D((256, 256), 25, 0.7)
g2 = cv2.warpAffine(g1, M, (512, 512))
orb = cv2.ORB_create(800)
k1, d1 = orb.detectAndCompute(g1, None); k2, d2 = orb.detectAndCompute(g2, None)
matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda m: m.distance)[:40]
mimg = cv2.drawMatches(g1, k1, g2, k2, matches, None, flags=2)
print("ORB eşleşme (ilk 40 gösterildi):", len(matches))
plt.figure(figsize=(14, 7)); plt.imshow(mimg); plt.title("ORB: 25° döndürülmüş ve %70 küçültülmüş görüntüde eşleşen noktalar"); plt.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/03_orb_eslesme.png", dpi=90); plt.close()
