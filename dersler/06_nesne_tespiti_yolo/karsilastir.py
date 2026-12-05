"""06 - Bölüm A (sıfırdan) ile Bölüm B (COCO'dan transfer learning) karşılaştırması.

Okur:   a_sifirdan/ciktilar/results.csv  ve  b_transfer_coco/ciktilar/results.csv
Üretir: b_transfer_coco/ciktilar/karsilastirma.png  ve  karsilastirma.md

  python dersler/06_nesne_tespiti_yolo/karsilastir.py
"""
import csv
import sys
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BURASI = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
A = os.path.join(BURASI, "a_sifirdan", "ciktilar", "results.csv")
B = os.path.join(BURASI, "b_transfer_coco", "ciktilar", "results.csv")
OUT = os.path.join(BURASI, "b_transfer_coco", "ciktilar")
if not os.path.exists(B):
    raise SystemExit("Önce Bölüm B'yi çalıştırın: egit.py --mod coco, sonra tahmin_et.py --mod coco")


def oku(yol):
    rows = list(csv.DictReader(open(yol)))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    return {k: [float(r[k]) for r in rows] for k in ("epoch", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
                                                     "metrics/precision(B)", "metrics/recall(B)", "train/box_loss")}


a, b = oku(A), oku(B)
AD = {"a": "A · Sıfırdan", "b": "B · COCO'dan transfer"}

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for d, ad, renk in [(a, AD["a"], "#8A94A6"), (b, AD["b"], "#E07B00")]:
    ax[0].plot(d["epoch"], d["metrics/mAP50(B)"], label=ad, color=renk, lw=2)
    ax[1].plot(d["epoch"], d["train/box_loss"], label=ad, color=renk, lw=2)
ax[0].set_title("Doğrulama mAP@0.5 (yüksek = iyi)"); ax[0].set_ylim(0, 1)
ax[1].set_title("Eğitim kutu kaybı (düşük = iyi)")
for x in ax:
    x.set_xlabel("Epoch"); x.grid(alpha=.3); x.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "karsilastirma.png"), dpi=110); plt.close()


def ilk_epoch(d, esik):
    for e, m in zip(d["epoch"], d["metrics/mAP50(B)"]):
        if m >= esik:
            return f"{int(e)}"
    return "ulaşamadı"


n = len(b["epoch"])                                   # B'nin ulaştığı epoch sayısı
ep_liste = sorted(set(range(1, min(n, 10) + 1)) | {e for e in (20, 30, 40) if e <= n})
satirlar = ["| Epoch | A · Sıfırdan mAP@0.5 | B · COCO'dan transfer mAP@0.5 |", "|---|---|---|"]
for e in ep_liste:
    if e <= len(a["epoch"]):
        satirlar.append(f"| {e} | {a['metrics/mAP50(B)'][e - 1]:.3f} | {b['metrics/mAP50(B)'][e - 1]:.3f} |")
son_a = len(a["epoch"])
satirlar += ["", f"| | A · Sıfırdan, {n}. epoch | B · COCO'dan transfer, {n}. epoch | A · Sıfırdan, {son_a}. epoch (tam eğitim) |",
             "|---|---|---|---|"]
for ad, k in [("mAP@0.5", "metrics/mAP50(B)"), ("mAP@0.5:0.95", "metrics/mAP50-95(B)"),
              ("Precision", "metrics/precision(B)"), ("Recall", "metrics/recall(B)")]:
    satirlar.append(f"| {ad} | {a[k][n - 1]:.3f} | {b[k][n - 1]:.3f} | {a[k][-1]:.3f} |")
satirlar += ["", "| | A · Sıfırdan | B · COCO'dan transfer |", "|---|---|---|",
             f"| mAP@0.5 ≥ 0,90 olduğu ilk epoch | {ilk_epoch(a, .9)} | {ilk_epoch(b, .9)} |",
             f"| mAP@0.5 ≥ 0,95 olduğu ilk epoch | {ilk_epoch(a, .95)} | {ilk_epoch(b, .95)} |"]
with open(os.path.join(OUT, "karsilastirma.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(satirlar) + "\n")
print("\n".join(satirlar))
