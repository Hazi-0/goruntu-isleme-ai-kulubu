"""01 - Görüntü temelleri: piksel, kanal, renk uzayı, dtype, yeniden boyutlandırma.
Kaynak: aiengineeringfromscratch.com - Image Fundamentals
Çalıştır: python demos/01_goruntu_temelleri.py  -> outputs/ klasörüne PNG yazar.
"""
import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar")
os.makedirs(OUT, exist_ok=True)

img = data.astronaut()  # RGB, uint8, HWC
print("Şekil (H, W, C):", img.shape, "| dtype:", img.dtype, "| aralık:", img.min(), "-", img.max())
print("Sol üst 3x3 pikselin R kanalı:\n", img[:3, :3, 0])

# 1) Kanallar
fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
ax[0].imshow(img); ax[0].set_title("Orijinal (RGB)")
for i, (name, cmap) in enumerate([("R", "Reds"), ("G", "Greens"), ("B", "Blues")]):
    ax[i + 1].imshow(img[:, :, i], cmap=cmap); ax[i + 1].set_title(f"{name} kanalı")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/kanallar.png", dpi=110); plt.close()

# 2) Renk uzayları
gray_manual = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.uint8)
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
bgr_hata = img[..., ::-1]  # RGB/BGR karışıklığı: sessiz hata örneği
fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
ax[0].imshow(gray_manual, cmap="gray"); ax[0].set_title("Gri: .299R+.587G+.114B")
ax[1].imshow(hsv[..., 0], cmap="hsv"); ax[1].set_title("HSV - Ton (H)")
ax[2].imshow(hsv[..., 1], cmap="gray"); ax[2].set_title("HSV - Doygunluk (S)")
ax[3].imshow(ycc[..., 0], cmap="gray"); ax[3].set_title("YCbCr - Parlaklık (Y)")
ax[4].imshow(bgr_hata); ax[4].set_title("HATA: RGB↔BGR karıştı")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/renk_uzaylari.png", dpi=110); plt.close()

# 3) Yeniden boyutlandırma: nearest vs bilinear (küçült-büyüt)
crop = img[60:160, 170:270]
small = cv2.resize(crop, (25, 25), interpolation=cv2.INTER_AREA)
near = cv2.resize(small, (200, 200), interpolation=cv2.INTER_NEAREST)
bil = cv2.resize(small, (200, 200), interpolation=cv2.INTER_LINEAR)
cub = cv2.resize(small, (200, 200), interpolation=cv2.INTER_CUBIC)
fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
for a, im, t in zip(ax, [crop, near, bil, cub], ["Orijinal 100x100", "25px→200 Nearest", "25px→200 Bilinear", "25px→200 Bicubic"]):
    a.imshow(im); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/interpolasyon.png", dpi=110); plt.close()

# 4) HWC -> CHW, normalize, standardize (PyTorch'un beklediği biçim)
x = img.astype(np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
xs = (x - mean) / std
chw = xs.transpose(2, 0, 1)
back = ((chw.transpose(1, 2, 0) * std + mean) * 255).round().clip(0, 255).astype(np.uint8)
print("CHW şekli:", chw.shape, "| standardize aralık: %.2f..%.2f" % (xs.min(), xs.max()))
print("Gidiş-dönüş maks fark:", np.abs(back.astype(int) - img.astype(int)).max())
