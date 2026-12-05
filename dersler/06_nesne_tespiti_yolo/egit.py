"""06 - YOLOv8'i sıfırdan eğitmek (dl4cv Ders 10-11).

Bulut ortamımızda hazır (COCO) ağırlıklar indirilemediği için model rastgele ağırlıklarla
`yolov8n.yaml` mimarisinden başlıyor ve sentetik drone/hedef/araç veri setinde eğitiliyor.
Kendi bilgisayarınızda internet varsa `--hazir` ile COCO ağırlıklarından başlayabilirsiniz (çok daha hızlı öğrenir).

Kullanım:
  python dersler/06_nesne_tespiti_yolo/veri_uret.py          # 1.200 eğitim + 200 doğrulama görüntüsü
  python dersler/06_nesne_tespiti_yolo/egit.py --epochs 40   # CPU'da ~35 dk, GPU'da ~2 dk
"""
import argparse
import os
from ultralytics import YOLO

BURASI = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":  # Windows’ta veri yükleyici alt süreçleri için gerekli
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(BURASI, "..", "..", "data", "sentetik_tespit", "data.yaml"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--device", default="cpu", help="GPU varsa 0")
    p.add_argument("--hazir", action="store_true", help="COCO ön eğitimli yolov8n.pt ile başla (internet gerekir)")
    a = p.parse_args()

    model = YOLO("yolov8n.pt" if a.hazir else "yolov8n.yaml")
    model.train(data=os.path.abspath(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=32, device=a.device, workers=0 if os.name == "nt" else 3,
                project=os.path.join(BURASI, "calismalar"), name="sentetik", exist_ok=True,
                pretrained=a.hazir, amp=False, seed=0)
    print("En iyi ağırlıklar:", os.path.join(BURASI, "calismalar", "sentetik", "weights", "best.pt"))
