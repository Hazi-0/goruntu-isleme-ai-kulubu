"""Hedef takip gimbalı simülasyonu (ai-target-tracking-gimbal projesinin Python ikizi).

Gerçek projede (hâlâ geliştiriliyor): ESP32-CAM hedefi bulur -> (x, y, güven) CRC'li UART
paketiyle STM32'ye gider -> STM32 pan/tilt PID ile servoları sürer.
Burada aynı döngüyü TAMAMEN PYTHON'DA, donanımsız simüle ediyoruz:
  * "Dünya": yukarıdan bakılan, bilgisayarda üretilmiş bir arazi (tarlalar, yol, ağaçlar,
    binalar, dere). Gerçek bir İHA görüntüsü DEĞİL, temsili bir görüntü.
  * Hedef: yolda giden küçük kırmızı bir araç
  * "Kamera": araziden kesilen 160x120'lik pencere (gimbalın baktığı yer)
  * Tespit: HSV renk maskesi + ağırlık merkezi (FOMO da hedefin merkezini verir)
  * Haberleşme: protokol taslağına uygun CRC-8'li paket
  * Kontrol: pan ve tilt için ayrı PID; sadece P ile karşılaştırma
Çıktılar: ciktilar/takip.gif, ciktilar/takip_kare.png, ciktilar/takip_hatasi.png
"""
import os
import struct
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar")
os.makedirs(OUT, exist_ok=True)

W, H = 160, 120                      # ESP32-CAM düşük çözünürlük (QQVGA)
WW, WH = 900, 700                    # dünya boyutu (hesaplar bu ölçekte)
S = 2                                # görsel için dünya 2 kat detaylı çiziliyor
N = 240                              # kare sayısı (~8 sn @ 30 FPS)


def target_pos(t):
    """Araç arazide kıvrımlı bir yolda ilerliyor (kare 150'de ani manevra var)."""
    x = 450 + 300 * np.sin(2 * np.pi * t / 160)
    y = 350 + 220 * np.sin(2 * np.pi * t / 110 + 0.6)
    if t > 150:                      # ani manevra: araç birden yan yola kırıyor
        x += 45
    return x, y


def make_terrain(seed=3):
    """Yukarıdan bakılan temsili arazi: tarla parselleri, ağaç kümeleri, binalar, dere, yol."""
    rng = np.random.default_rng(seed)
    w, h = WW * S, WH * S
    img = np.zeros((h, w, 3), np.uint8)
    palet = [(96, 122, 62), (120, 138, 70), (142, 132, 88), (160, 148, 102), (84, 110, 58),
             (132, 120, 84), (108, 130, 74), (170, 160, 118)]
    # tarlalar: hafif döndürülmüş ızgara parseller, içlerinde sürüm çizgileri
    for gy in range(-200, h + 200, 85):
        for gx in range(-200, w + 200, 115):
            cx, cy = gx + rng.integers(-15, 15), gy + rng.integers(-15, 15)
            pw, ph = rng.integers(100, 145), rng.integers(75, 105)
            box = cv2.boxPoints(((float(cx), float(cy)), (float(pw), float(ph)), 12.0)).astype(np.int32)
            col = palet[rng.integers(len(palet))]
            cv2.fillPoly(img, [box], col)
            m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [box], 255)
            ac = np.deg2rad(12 + (90 if rng.random() < .5 else 0))
            img_b = img.copy()
            step = int(rng.integers(4, 7))
            d = np.array([np.cos(ac), np.sin(ac)])
            for k in range(-120, 120, step):
                p0 = (int(cx + k * -d[1] - 120 * d[0]), int(cy + k * d[0] - 120 * d[1]))
                p1 = (int(cx + k * -d[1] + 120 * d[0]), int(cy + k * d[0] + 120 * d[1]))
                cv2.line(img_b, p0, p1, tuple(int(c * .9) for c in col), 1)
            img[m > 0] = img_b[m > 0]
            cv2.polylines(img, [box], True, (88, 98, 60), 2)    # parsel sınırı (çit/toprak yol)
    # dere
    xs = np.arange(0, w, 10)
    ys = (h * .82 + 90 * np.sin(xs / 210) + 40 * np.sin(xs / 77)).astype(np.int32)
    cv2.polylines(img, [np.stack([xs, ys], 1)], False, (70, 92, 84), 20)
    cv2.polylines(img, [np.stack([xs, ys], 1)], False, (58, 86, 104), 13)
    # ağaç kümeleri
    for _ in range(90):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        for _ in range(rng.integers(8, 30)):
            px, py = cx + rng.normal(0, 16), cy + rng.normal(0, 16)
            r = int(rng.integers(3, 7))
            cv2.circle(img, (int(px) + 2, int(py) + 2), r, (40, 52, 30), -1)   # gölge
            cv2.circle(img, (int(px), int(py)), r, (int(rng.integers(45, 70)), int(rng.integers(80, 105)), 42), -1)
    # yol: aracın gideceği güzergah (gerçek çekimde araç zaten yolda olurdu)
    pts = np.array([[target_pos(t / 4)[0] * S, target_pos(t / 4)[1] * S] for t in range(N * 4 + 40)], np.int32)
    cv2.polylines(img, [pts], False, (150, 146, 136), 22, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (98, 98, 98), 18, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (200, 200, 190), 1, cv2.LINE_AA)  # orta şerit
    # binalar (yolun dışında kalanlar)
    road = np.zeros((h, w), np.uint8); cv2.polylines(road, [pts], False, 255, 50)
    for _ in range(260):
        cx, cy = int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40))
        if road[cy, cx]:
            continue
        bw, bh = int(rng.integers(14, 32)), int(rng.integers(12, 24))
        box = cv2.boxPoints(((cx, cy), (bw, bh), float(rng.choice([12, 102])))).astype(np.int32)
        cv2.fillPoly(img, [(box + [3, 4]).astype(np.int32)], (45, 50, 40))                     # gölge
        g = int(rng.integers(120, 190))
        cv2.fillPoly(img, [box], (g, g - 6, g - 16))                       # çatı (doygun kırmızı yok)
        cv2.line(img, tuple(((box[0] + box[1]) // 2).tolist()), tuple(((box[2] + box[3]) // 2).tolist()), (g - 30, g - 34, g - 40), 1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


world_hi = make_terrain()            # 1800x1400 (görsel için)


def render_world(t):
    """Araziye aracı çiz. Detaylı (hi) ve kamera ölçeğindeki dünya birlikte döner."""
    w = world_hi.copy()
    x, y = target_pos(t)
    x2, y2 = target_pos(t + 0.5)
    ang = float(np.degrees(np.arctan2(y2 - y, x2 - x)))
    c = (float(x * S), float(y * S))
    shadow = cv2.boxPoints(((c[0] + 3, c[1] + 4), (30, 14), ang)).astype(np.int32)
    cv2.fillPoly(w, [shadow], (35, 38, 32))
    body = cv2.boxPoints((c, (30, 14), ang)).astype(np.int32)
    cv2.fillPoly(w, [body], (215, 25, 25), cv2.LINE_AA)                # kırmızı araç
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    cam = cv2.boxPoints(((c[0] + 5 * d[0], c[1] + 5 * d[1]), (6, 12), ang)).astype(np.int32)
    cv2.fillPoly(w, [cam], (40, 40, 50))                                # ön cam
    return w


def detect(frame):
    """HSV ile kırmızı hedefi bul; (x, y, güven) döndür. Bulamazsa None."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (0, 150, 120), (8, 255, 255)) | cv2.inRange(hsv, (172, 150, 120), (180, 255, 255))
    M = cv2.moments(m)
    if M["m00"] < 255 * 15:
        return None
    conf = min(1.0, M["m00"] / (255 * 300))
    return M["m10"] / M["m00"], M["m01"] / M["m00"], conf


def crc8(data_bytes, poly=0x07):
    crc = 0
    for b in data_bytes:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def make_packet(frame_id, det):
    """Preamble(0xAA 0x55) | tip | uzunluk | x,y (int16) güven(uint8) kare(uint16) | CRC-8"""
    if det is None:
        payload = struct.pack("<hhBH", -1, -1, 0, frame_id)
        mtype = 0x02                 # hedef yok
    else:
        payload = struct.pack("<hhBH", int(det[0]), int(det[1]), int(det[2] * 255), frame_id)
        mtype = 0x01                 # hedef verisi
    body = bytes([mtype, len(payload)]) + payload
    return b"\xAA\x55" + body + bytes([crc8(body)])


def parse_packet(pkt):
    assert pkt[:2] == b"\xAA\x55", "preamble yok"
    body, crc = pkt[2:-1], pkt[-1]
    if crc8(body) != crc:
        return None                  # bozuk paket: at
    x, y, c, fid = struct.unpack("<hhBH", body[2:])
    return None if body[0] == 0x02 else (x, y, c / 255)


class PID:
    def __init__(self, kp, ki, kd, lim=40):
        self.kp, self.ki, self.kd, self.lim = kp, ki, kd, lim
        self.i = 0.0; self.prev = 0.0

    def step(self, e, dt=1 / 30):
        self.i = np.clip(self.i + e * dt, -200, 200)
        d = (e - self.prev) / dt; self.prev = e
        return float(np.clip(self.kp * e + self.ki * self.i + self.kd * d, -self.lim, self.lim))


def _font(size):
    for f in ("DejaVuSans.ttf", "arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


F_BIG, F_SM = _font(15), _font(12)
MINI = cv2.resize(world_hi, (180, 140), interpolation=cv2.INTER_AREA)


def hud(crop_hi, world, det, t, err, x0, y0):
    """GIF karesi: kamera görüntüsü + nişangâh, takip kutusu, bilgi yazıları ve mini harita."""
    v = cv2.resize(crop_hi, (480, 360), interpolation=cv2.INTER_LINEAR)
    v = cv2.convertScaleAbs(v, alpha=0.92, beta=6)
    g = (120, 255, 120)
    cx, cy = 240, 180
    cv2.line(v, (cx - 30, cy), (cx - 8, cy), g, 1); cv2.line(v, (cx + 8, cy), (cx + 30, cy), g, 1)
    cv2.line(v, (cx, cy - 30), (cx, cy - 8), g, 1); cv2.line(v, (cx, cy + 8), (cx, cy + 30), g, 1)
    for sx, sy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:              # görüş alanı köşeleri
        px, py = cx + sx * 200, cy + sy * 150
        cv2.line(v, (px, py), (px - sx * 22, py), g, 2); cv2.line(v, (px, py), (px, py - sy * 22), g, 2)
    if det is not None:
        bx, by = int(det[0] * 3), int(det[1] * 3)
        cv2.rectangle(v, (bx - 22, by - 22), (bx + 22, by + 22), (255, 230, 60), 2)
        cv2.line(v, (cx, cy), (bx, by), (255, 230, 60), 1)            # hata vektörü
    # mini harita: kameranın arazide nereye baktığı
    m = MINI.copy()
    sx = 180 / WW
    cv2.rectangle(m, (int(x0 * sx), int(y0 * sx)), (int((x0 + W) * sx), int((y0 + H) * sx)), (120, 255, 120), 1)
    tx, ty = target_pos(t)
    cv2.circle(m, (int(tx * sx), int(ty * sx)), 2, (255, 40, 40), -1)
    v[8:148, 292:472] = m
    cv2.rectangle(v, (291, 7), (472, 148), (230, 230, 230), 1)
    band = v[4:62, 4:200].astype(np.float32)
    v[4:62, 4:200] = (band * 0.45).astype(np.uint8)                     # yazılar okunsun diye koyu şerit
    img = Image.fromarray(v); d = ImageDraw.Draw(img)
    d.rectangle((0, 336, 480, 360), fill=(0, 0, 0))
    d.text((8, 340), "SİMÜLASYON · temsili İHA görüntüsü (gerçek çekim değil)", font=F_SM, fill=(255, 255, 255))
    durum = "HEDEF KİLİTLİ" if det is not None else "HEDEF ARANIYOR"
    d.text((8, 8), durum, font=F_BIG, fill=(255, 230, 60) if det is not None else (255, 120, 120))
    d.text((8, 28), f"kare {t:3d}   hata {err:4.0f} px", font=F_SM, fill=(220, 255, 220))
    d.text((8, 44), "ALT 120 m   KAMERA 160x120", font=F_SM, fill=(220, 255, 220))
    d.text((296, 150), "harita: kameranın baktığı yer", font=F_SM, fill=(255, 255, 255))
    return np.array(img)


def run(gains, record=False, noise_seed=0):
    rng = np.random.default_rng(noise_seed)
    cx, cy = target_pos(0)           # gimbal başlangıçta hedefe kilitli
    pan, tilt = PID(*gains), PID(*gains)
    errs, frames, lost, corrupted = [], [], 0, 0
    for t in range(N):
        world = render_world(t)
        x0, y0 = int(np.clip(cx - W / 2, 0, WW - W)), int(np.clip(cy - H / 2, 0, WH - H))
        crop_hi = world[y0 * S:(y0 + H) * S, x0 * S:(x0 + W) * S]
        frame = cv2.resize(crop_hi, (W, H), interpolation=cv2.INTER_AREA)   # kameranın gördüğü 160x120
        pkt = bytearray(make_packet(t, detect(frame)))
        if rng.random() < 0.03:      # hattaki gürültü: rastgele bir bit bozulur
            pkt[rng.integers(4, len(pkt) - 1)] ^= 0x10
        det = parse_packet(bytes(pkt))
        if det is None and detect(frame) is not None:
            corrupted += 1
        if det is None:
            lost += 1
            ex = ey = 0.0            # hedef yok / paket bozuk: yerinde kal
        else:
            ex, ey = det[0] - W / 2, det[1] - H / 2
        cx += pan.step(ex); cy += tilt.step(ey)
        tx, ty = target_pos(t)
        errs.append(np.hypot(tx - cx, ty - cy))
        if record and t % 3 == 0:
            frames.append(hud(crop_hi, world, det, t, errs[-1], x0, y0))
    return np.array(errs), frames, lost, corrupted


pid_gains = (0.5, 1.5, 0.002)
p_gains = (0.3, 0.0, 0.0)
e_pid, frames, lost, corr = run(pid_gains, record=True)
e_p, _, _, _ = run(p_gains)
print(f"PID   ort. takip hatası: {e_pid.mean():.1f}px | maks: {e_pid.max():.1f}px")
print(f"P-only ort. takip hatası: {e_p.mean():.1f}px | maks: {e_p.max():.1f}px")
print(f"CRC ile atılan bozuk paket: {corr} | hedefsiz/atılan toplam kare: {lost}")
ex = make_packet(42, (80.5, 60.2, 0.9))
print("Örnek paket (hex):", ex.hex(" "), "| çözüldü:", parse_packet(ex))

imgs = [Image.fromarray(f).quantize(80, dither=Image.Dither.NONE) for f in frames]
imgs[0].save(f"{OUT}/takip.gif", save_all=True, append_images=imgs[1:], duration=100, loop=0)
imgs[len(imgs) // 3].save(f"{OUT}/takip_kare.png")

plt.figure(figsize=(9, 4))
plt.plot(e_p, label=f"Sadece P (ort. {e_p.mean():.0f}px)", alpha=.85)
plt.plot(e_pid, label=f"PID (ort. {e_pid.mean():.0f}px)", lw=2)
plt.axvline(150, color="gray", ls="--"); plt.text(152, plt.ylim()[1] * .9, "ani manevra", color="gray")
plt.xlabel("Kare"); plt.ylabel("Hedef ile görüntü merkezi arası (px)")
plt.title("Gimbal takip hatası: P vs PID"); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/takip_hatasi.png", dpi=110); plt.close()
