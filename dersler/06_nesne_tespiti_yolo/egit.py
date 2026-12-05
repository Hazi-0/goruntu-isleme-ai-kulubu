"""06 - YOLOv8 eğitimi: iki yol (dl4cv Ders 10-11).

  --mod sifirdan : model rastgele ağırlıklarla `yolov8n.yaml` mimarisinden başlar (Bölüm A)
  --mod coco     : COCO'da önceden eğitilmiş `yolov8n.pt` ile başlar = transfer learning (Bölüm B, internet gerekir)

Kullanım:
  python dersler/06_nesne_tespiti_yolo/veri_uret.py               # 1.200 eğitim + 200 doğrulama görüntüsü
  python dersler/06_nesne_tespiti_yolo/egit.py --mod sifirdan     # CPU'da ~45 dk
  python dersler/06_nesne_tespiti_yolo/egit.py --mod coco         # aynı ayarlar, hazır ağırlıklardan
"""
import argparse
import os
from ultralytics import YOLO

BURASI = os.path.dirname(os.path.abspath(__file__))
KOSU_ADI = {"sifirdan": "sentetik", "coco": "coco"}   # calismalar/<ad>/weights/best.pt

if __name__ == "__main__":  # Windows'ta veri yükleyici alt süreçleri için gerekli
    p = argparse.ArgumentParser()
    p.add_argument("--mod", choices=["sifirdan", "coco"], default="sifirdan")
    p.add_argument("--hazir", action="store_true", help="eski ad: --mod coco ile aynı")
    p.add_argument("--data", default=os.path.join(BURASI, "..", "..", "data", "sentetik_tespit", "data.yaml"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--device", default="cpu", help="GPU varsa 0")
    a = p.parse_args()
    if a.hazir:
        a.mod = "coco"
    coco = a.mod == "coco"

    model = YOLO("yolov8n.pt" if coco else "yolov8n.yaml")
    model.train(data=os.path.abspath(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=32, device=a.device,
                workers=0 if os.name == "nt" else 3,
                project=os.path.join(BURASI, "calismalar"), name=KOSU_ADI[a.mod], exist_ok=True,
                pretrained=coco, amp=False, seed=0)
    print("En iyi ağırlıklar:", os.path.join(BURASI, "calismalar", KOSU_ADI[a.mod], "weights", "best.pt"))
    print(f"Sonraki adım: python dersler/06_nesne_tespiti_yolo/tahmin_et.py --mod {a.mod}")
