"""02 - Konvolüsyon ve filtreler: sıfırdan konvolüsyon, bulanıklaştırma, keskinleştirme, Sobel, Canny.
CNN'lerin öğrendiği şey tam olarak bu çekirdeklerdir (dl4cv Ders 03).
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

gray = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY).astype(np.float32)


def conv2d(im, k):
    """Sıfırdan 2B korelasyon (CNN katmanlarının yaptığı işlem), 'same' padding."""
    kh, kw = k.shape
    p = np.pad(im, ((kh // 2,), (kw // 2,)), mode="edge")
    out = np.zeros_like(im)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * p[i:i + im.shape[0], j:j + im.shape[1]]
    return out


kernels = {
    "Kutu bulanıklaştırma 5x5": np.ones((5, 5), np.float32) / 25,
    "Keskinleştirme": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32),
    "Sobel X (dikey kenar)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
    "Sobel Y (yatay kenar)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32),
}
res = {n: conv2d(gray, k) for n, k in kernels.items()}

# Kendi konvolüsyonumuz OpenCV ile aynı mı?
ref = cv2.filter2D(gray, -1, kernels["Sobel X (dikey kenar)"], borderType=cv2.BORDER_REPLICATE)
print("Sıfırdan conv2d vs cv2.filter2D maks fark:", float(np.abs(ref - res["Sobel X (dikey kenar)"]).max()))

mag = np.hypot(res["Sobel X (dikey kenar)"], res["Sobel Y (yatay kenar)"])
canny = cv2.Canny(gray.astype(np.uint8), 80, 180)

fig, ax = plt.subplots(2, 4, figsize=(18, 9))
panels = [("Gri giriş", gray)] + list(res.items()) + [("Gradyan büyüklüğü", mag), ("Canny kenarları", canny)]
for a, (t, im) in zip(ax.ravel(), panels):
    a.imshow(np.abs(im) if "Sobel" in t else im, cmap="gray"); a.set_title(t); a.axis("off")
ax.ravel()[-1].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/filtreler.png", dpi=100); plt.close()

# Gürültü giderme: Gaussian vs Median
rng = np.random.default_rng(0)
noisy = gray.copy().astype(np.uint8)
m = rng.random(noisy.shape)
noisy[m < 0.04] = 0; noisy[m > 0.96] = 255  # tuz-biber gürültüsü
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a, im, t in zip(ax, [noisy, cv2.GaussianBlur(noisy, (5, 5), 0), cv2.medianBlur(noisy, 5)],
                    ["Tuz-biber gürültülü", "Gaussian 5x5", "Median 5x5 (kazanan)"]):
    a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/gurultu_giderme.png", dpi=100); plt.close()
print("Kaydedildi.")
