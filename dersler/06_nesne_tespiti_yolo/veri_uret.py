"""Sentetik nesne tespiti veri seti üretici (YOLO formatında).
Sınıflar: 0 drone, 1 hedef (nişan tahtası), 2 arac
Arka planlar scikit-image örnek görüntülerinden rastgele kesitler; nesneler rastgele boyut, renk, açı.
"""
import os, sys, math
import numpy as np
import cv2
from skimage import data

SINIFLAR = ["drone", "hedef", "arac"]
BG_SRC = [data.astronaut(), data.coffee(), data.chelsea(), data.rocket(),
          cv2.cvtColor(data.camera(), cv2.COLOR_GRAY2RGB), cv2.cvtColor(data.coins(), cv2.COLOR_GRAY2RGB),
          data.immunohistochemistry(), cv2.cvtColor(data.grass(), cv2.COLOR_GRAY2RGB),
          cv2.cvtColor(data.brick(), cv2.COLOR_GRAY2RGB), cv2.cvtColor(data.gravel(), cv2.COLOR_GRAY2RGB)]


def arka_plan(rng, S):
    src = BG_SRC[rng.integers(len(BG_SRC))]
    h, w = src.shape[:2]
    c = int(rng.integers(min(h, w) // 3, min(h, w)))
    y, x = rng.integers(0, h - c + 1), rng.integers(0, w - c + 1)
    bg = cv2.resize(src[y:y + c, x:x + c], (S, S))
    if rng.random() < 0.5:
        bg = bg[:, ::-1]
    bg = np.clip(bg.astype(np.float32) * rng.uniform(0.6, 1.2) + rng.uniform(-30, 30), 0, 255)
    return bg.astype(np.uint8).copy()


def renk(rng):
    return tuple(int(v) for v in rng.integers(0, 256, 3))


def ciz(img, cls, cx, cy, s, ang, rng):
    """Nesneyi (cx, cy) merkezli, yaklaşık s boyutunda çizer; sıkı kutuyu döndürür."""
    m = np.zeros(img.shape[:2], np.uint8)
    col = renk(rng)
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    P = lambda pts: (np.array(pts) @ R.T * s + [cx, cy]).astype(np.int32)
    t = max(1, int(s * 0.08))
    if cls == 0:  # drone: X gövde + 4 pervane
        for a, b in [((-.35, -.35), (.35, .35)), ((-.35, .35), (.35, -.35))]:
            p = P([a, b]); cv2.line(img, tuple(p[0]), tuple(p[1]), col, t * 2); cv2.line(m, tuple(p[0]), tuple(p[1]), 255, t * 2)
        for q in P([(-.35, -.35), (.35, .35), (-.35, .35), (.35, -.35)]):
            cv2.circle(img, tuple(q), int(s * .15), col, t); cv2.circle(m, tuple(q), int(s * .15), 255, t)
        cv2.circle(img, (cx, cy), int(s * .1), col, -1); cv2.circle(m, (cx, cy), int(s * .1), 255, -1)
    elif cls == 1:  # hedef: iç içe halkalar
        col2 = renk(rng)
        for k, r in enumerate([.5, .36, .22, .09]):
            cv2.circle(img, (cx, cy), int(s * r), col if k % 2 == 0 else col2, -1)
        cv2.circle(m, (cx, cy), int(s * .5), 255, -1)
    else:  # araç: gövde + kabin + 2 tekerlek
        body = P([(-.5, -.05), (.5, -.05), (.5, .2), (-.5, .2)])
        cab = P([(-.25, -.05), (-.15, -.3), (.2, -.3), (.3, -.05)])
        cv2.fillPoly(img, [body, cab], col); cv2.fillPoly(m, [body, cab], 255)
        for q in P([(-.3, .22), (.3, .22)]):
            cv2.circle(img, tuple(q), int(s * .12), (20, 20, 20), -1); cv2.circle(m, tuple(q), int(s * .12), 255, -1)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max(), ys.max()


def ornek(rng, S=320, nmax=4):
    img = arka_plan(rng, S)
    kutular = []
    for _ in range(rng.integers(1, nmax + 1)):
        cls = int(rng.integers(3)); s = int(rng.integers(28, 110))
        cx, cy = int(rng.integers(s // 2, S - s // 2)), int(rng.integers(s // 2, S - s // 2))
        b = ciz(img, cls, cx, cy, s, rng.uniform(0, 2 * math.pi), rng)
        if b is not None:
            kutular.append((cls, *b))
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (5, 5), rng.uniform(0.3, 1.5))
    if rng.random() < 0.4:
        img = np.clip(img + rng.normal(0, rng.uniform(3, 12), img.shape), 0, 255).astype(np.uint8)
    return img, kutular


def yaz(kok, bolum, n, seed, S=320):
    rng = np.random.default_rng(seed)
    os.makedirs(f"{kok}/images/{bolum}", exist_ok=True); os.makedirs(f"{kok}/labels/{bolum}", exist_ok=True)
    for i in range(n):
        img, kutular = ornek(rng, S)
        cv2.imwrite(f"{kok}/images/{bolum}/{i:05d}.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        with open(f"{kok}/labels/{bolum}/{i:05d}.txt", "w") as f:
            for c, x1, y1, x2, y2 in kutular:
                f.write(f"{c} {(x1 + x2) / 2 / S:.6f} {(y1 + y2) / 2 / S:.6f} {(x2 - x1) / S:.6f} {(y2 - y1) / S:.6f}\n")


def ornek_gorsel(cikti_klasoru, seed=42, S=320):
    """README için: bir sentetik görüntü, etiket dosyası ve YOLO ızgarası gösterimi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    img, kutular = ornek(rng, S)
    satirlar = [f"{c} {(x1 + x2) / 2 / S:.3f} {(y1 + y2) / 2 / S:.3f} {(x2 - x1) / S:.3f} {(y2 - y1) / S:.3f}"
                for c, x1, y1, x2, y2 in kutular]
    renkler = ["#FFD400", "#00E5FF", "#FF4FA3"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.3))
    axs[0].imshow(img); axs[0].set_title("1) Üretilen görüntü (320×320)")
    axs[1].imshow(img); axs[1].set_title("2) Otomatik yazılan etiketler (kutular)")
    for c, x1, y1, x2, y2 in kutular:
        axs[1].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=renkler[c], lw=2.5))
        axs[1].text(x1, y1 - 4 if y1 > 24 else y2 + 14, SINIFLAR[c], color="black", fontsize=10, backgroundcolor=renkler[c])
    axs[2].imshow(img); axs[2].set_title("3) YOLO'nun bakışı: ızgara + merkez hücreler")
    g = S / 10
    for k in range(11):
        axs[2].axhline(k * g, color="white", lw=0.6, alpha=0.7); axs[2].axvline(k * g, color="white", lw=0.6, alpha=0.7)
    for c, x1, y1, x2, y2 in kutular:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        axs[2].add_patch(plt.Rectangle((int(cx // g) * g, int(cy // g) * g), g, g, color=renkler[c], alpha=0.65))
        axs[2].plot(cx, cy, "o", color="black", ms=4)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, S); ax.set_ylim(S, 0)
    plt.tight_layout(); plt.savefig(os.path.join(cikti_klasoru, "sentetik_ornek.png"), dpi=100); plt.close()
    with open(os.path.join(cikti_klasoru, "sentetik_ornek_etiket.txt"), "w") as f:
        f.write("\n".join(satirlar) + "\n")
    return satirlar


if __name__ == "__main__":
    kok = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sentetik_tespit")
    yaz(kok, "train", 1200, 0); yaz(kok, "val", 200, 1)
    with open(f"{kok}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(kok)}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(SINIFLAR)))
    ornek_gorsel(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar"))
    print("Veri seti hazır:", kok)
