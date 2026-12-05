"""05 - Hedef takip gimbalı simülasyonu (Hazal'ın ai-target-tracking-gimbal projesine köprü).

Gerçek projede: ESP32-CAM hedefi bulur -> (x, y, güven) CRC'li UART paketiyle STM32'ye gider
-> STM32 pan/tilt PID ile servoları sürer. Burada aynı döngüyü donanımsız simüle ediyoruz:
  * "Dünya": büyük bir görüntü, içinde hareket eden kırmızı bir hedef
  * "Kamera": dünyadan kesilen 160x120'lik pencere (gimbalın baktığı yer)
  * Tespit: HSV renk maskesi + ağırlık merkezi (FOMO da hedefin merkezini verir)
  * Haberleşme: protokol taslağına uygun CRC-8'li paket
  * Kontrol: pan ve tilt için ayrı PID; P-only ile karşılaştırma
Çıktılar: outputs/05_takip.gif, outputs/05_takip_hatasi.png
"""
import os
import struct
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from skimage import data

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar")
os.makedirs(OUT, exist_ok=True)

W, H = 160, 120                      # ESP32-CAM düşük çözünürlük (QQVGA)
world_bg = cv2.cvtColor(cv2.resize(cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY), (900, 700)), cv2.COLOR_GRAY2RGB)  # gri arka plan, kırmızı hedef
N = 240                              # kare sayısı (~8 sn @ 30 FPS)


def target_pos(t):
    """Hedef dünyada Lissajous eğrisi çizerek hareket ediyor (ortada bir ani sıçrama var)."""
    x = 450 + 300 * np.sin(2 * np.pi * t / 160)
    y = 350 + 220 * np.sin(2 * np.pi * t / 110 + 0.6)
    if t > 150:                      # ani manevra
        x += 45
    return x, y


def render_world(t):
    w = world_bg.copy()
    x, y = target_pos(t)
    cv2.circle(w, (int(x), int(y)), 14, (230, 20, 20), -1)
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


def run(gains, record=False, noise_seed=0):
    rng = np.random.default_rng(noise_seed)
    cx, cy = target_pos(0)           # gimbal başlangıçta hedefe kilitli
    pan, tilt = PID(*gains), PID(*gains)
    errs, frames, lost, corrupted = [], [], 0, 0
    for t in range(N):
        world = render_world(t)
        x0, y0 = int(np.clip(cx - W / 2, 0, 900 - W)), int(np.clip(cy - H / 2, 0, 700 - H))
        frame = world[y0:y0 + H, x0:x0 + W].copy()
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
            vis = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_NEAREST)
            cv2.drawMarker(vis, (160, 120), (255, 255, 255), cv2.MARKER_CROSS, 24, 1)
            if det is not None:
                cv2.circle(vis, (int(det[0] * 2), int(det[1] * 2)), 18, (0, 255, 0), 2)
            cv2.putText(vis, f"kare {t}  hata {errs[-1]:.0f}px", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            wv = cv2.resize(world, (320, 249))
            s = 320 / 900
            cv2.rectangle(wv, (int(x0 * s), int(y0 * s)), (int((x0 + W) * s), int((y0 + H) * s)), (0, 255, 0), 2)
            wv = cv2.resize(wv, (320, 240))
            frames.append(np.hstack([wv, vis]))
    return np.array(errs), frames, lost, corrupted


pid_gains = (0.5, 1.5, 0.002)
p_gains = (0.25, 0.0, 0.0)
e_pid, frames, lost, corr = run(pid_gains, record=True)
e_p, _, _, _ = run(p_gains)
print(f"PID   ort. takip hatası: {e_pid.mean():.1f}px | maks: {e_pid.max():.1f}px")
print(f"P-only ort. takip hatası: {e_p.mean():.1f}px | maks: {e_p.max():.1f}px")
print(f"CRC ile atılan bozuk paket: {corr} | hedefsiz/atılan toplam kare: {lost}")
ex = make_packet(42, (80.5, 60.2, 0.9))
print("Örnek paket (hex):", ex.hex(" "), "| çözüldü:", parse_packet(ex))

imgs = [Image.fromarray(f).quantize(64) for f in frames]
imgs[0].save(f"{OUT}/takip.gif", save_all=True, append_images=imgs[1:], duration=100, loop=0)
imgs[len(imgs) // 3].save(f"{OUT}/takip_kare.png")

plt.figure(figsize=(9, 4))
plt.plot(e_p, label=f"Sadece P (ort. {e_p.mean():.0f}px)", alpha=.85)
plt.plot(e_pid, label=f"PID (ort. {e_pid.mean():.0f}px)", lw=2)
plt.axvline(150, color="gray", ls="--"); plt.text(152, plt.ylim()[1] * .9, "ani manevra", color="gray")
plt.xlabel("Kare"); plt.ylabel("Hedef ile görüntü merkezi arası (px)")
plt.title("Gimbal takip hatası: P vs PID"); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/takip_hatasi.png", dpi=110); plt.close()
