"""05 - Transfer learning (dl4cv Ders 06'nın PyTorch karşılığı).

Fikir: büyük bir veri setinde öğrenilmiş öznitelikleri, az etiketli yeni bir göreve taşımak.
Bulut ortamımızda ImageNet ağırlıkları indirilemediği için "ön eğitimi" kendimiz yapıyoruz ve
iki deney koşuyoruz:

  YAKIN ALAN: Kaynak = Fashion-MNIST'in 5 sınıfı (tişört, pantolon, kazak, elbise, mont)
              Hedef  = diğer 5 sınıf (sandalet, gömlek, spor ayakkabı, çanta, bot)
  UZAK ALAN : Kaynak = Fashion-MNIST'in 10 sınıfı (Ders 04'teki model)
              Hedef  = MNIST el yazısı rakamlar

Her deneyde hedef görevde sınıf başına sadece 5 / 20 / 100 etiketli örnek var ve üç strateji yarışıyor:
  1. Sıfırdan eğitim          (rastgele ağırlıklar)
  2. Öznitelik çıkarıcı       (gövde donduruldu, sadece son katman eğitiliyor)
  3. İnce ayar (fine-tuning)  (gövde küçük, kafa büyük öğrenme oranıyla birlikte eğitiliyor)

Çıktılar ciktilar/ klasöründe. CPU'da ~15-20 dakika.
"""
import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
BURASI = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BURASI, "ciktilar")
DATA = os.path.join(BURASI, "..", "..", "data")
DERS04_AGIRLIK = os.path.join(BURASI, "..", "04_ilk_cnn", "ciktilar", "kucuk_cnn.pt")
os.makedirs(OUT, exist_ok=True)


class KucukCNN(nn.Module):  # Ders 04'teki model ile birebir aynı
    def __init__(self, n_sinif=10):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1); self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1); self.b2 = nn.BatchNorm2d(64)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1); self.b3 = nn.BatchNorm2d(128)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, n_sinif)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)
        return F.relu(self.b3(self.c3(x)))

    def forward(self, x):
        return self.fc(self.drop(self.features(x).mean((2, 3))))


norm = T.Normalize((0.286,), (0.353,))
test_tf = T.Compose([T.ToTensor(), norm])
aug_tf = T.Compose([T.RandomAffine(10, translate=(0.1, 0.1), scale=(0.9, 1.1)), T.ToTensor(), norm])
fm_train = torchvision.datasets.FashionMNIST(DATA, train=True, download=True)
fm_test = torchvision.datasets.FashionMNIST(DATA, train=False, download=True)
mn_train = torchvision.datasets.MNIST(DATA, train=True, download=True)
mn_test = torchvision.datasets.MNIST(DATA, train=False, download=True)


class Alt(torch.utils.data.Dataset):
    """Bir veri setinden seçili indeksler; etiketleri 0..k-1'e yeniden numaralar."""
    def __init__(self, ds, idx, siniflar, tf):
        self.ds, self.idx, self.tf = ds, np.asarray(idx), tf
        self.harita = {c: i for i, c in enumerate(siniflar)}

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, y = self.ds[int(self.idx[i])]
        return self.tf(img), self.harita[int(y)]


def secim(ds, siniflar, n_sinif_basi=None, seed=0):
    y = ds.targets.numpy(); rng = np.random.default_rng(seed)
    if n_sinif_basi is None:
        return np.where(np.isin(y, siniflar))[0]
    return np.concatenate([rng.choice(np.where(y == c)[0], n_sinif_basi, replace=False) for c in siniflar])


def dogruluk(m, dl):
    m.eval(); c = n = 0
    with torch.no_grad():
        for x, y in dl:
            c += (m(x).argmax(1) == y).sum().item(); n += len(y)
    return c / n


def kaynak_yakin():
    """Fashion-MNIST'in ilk 5 sınıfında 2 epoch ön eğitim."""
    yol = os.path.join(OUT, "kaynak_fashion5.pt")
    m = KucukCNN(5)
    if os.path.exists(yol):
        m.load_state_dict(torch.load(yol, map_location="cpu")); return m
    print("Yakın alan kaynak modeli Fashion-MNIST'in 5 sınıfında eğitiliyor (2 epoch)...")
    ds = Alt(fm_train, secim(fm_train, [0, 1, 2, 3, 4]), [0, 1, 2, 3, 4], aug_tf)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(2):
        m.train()
        for x, y in dl:
            opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
    torch.save(m.state_dict(), yol)
    return m


def kaynak_uzak():
    """Ders 04'te Fashion-MNIST'in 10 sınıfında eğitilen model."""
    m = KucukCNN(10)
    if not os.path.exists(DERS04_AGIRLIK):
        raise SystemExit("Önce Ders 04'ü çalıştırın: python dersler/04_ilk_cnn/ilk_cnn.py")
    m.load_state_dict(torch.load(DERS04_AGIRLIK, map_location="cpu"))
    return m


def egit(strateji, kaynak, egitim_ds, n_cikis, ara_dl, test_dl, adim=400):
    m = KucukCNN(n_cikis) if strateji == "sifirdan" else copy.deepcopy(kaynak)
    m.fc = nn.Linear(128, n_cikis)  # yeni görev için yeni "kafa"
    govde = [p for ad, p in m.named_parameters() if not ad.startswith("fc.")]
    if strateji == "dondur":
        for p in govde:
            p.requires_grad_(False)
        gruplar = [{"params": m.fc.parameters(), "lr": 3e-3}]
    elif strateji == "ince_ayar":
        gruplar = [{"params": govde, "lr": 3e-4}, {"params": m.fc.parameters(), "lr": 3e-3}]
    else:
        gruplar = [{"params": m.parameters(), "lr": 3e-3}]
    opt = torch.optim.AdamW(gruplar, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(egitim_ds, batch_size=min(64, len(egitim_ds)), shuffle=True)
    egri, k = [], 0
    while k < adim:
        for x, y in dl:
            m.train()
            if strateji == "dondur":  # donmuş gövdede BatchNorm istatistikleri de sabit kalsın
                for mod in m.modules():
                    if isinstance(mod, nn.BatchNorm2d):
                        mod.eval()
            opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step(); k += 1
            if k % 50 == 0 and k < adim:
                egri.append((k, dogruluk(m, ara_dl)))
            if k >= adim:
                break
    egri.append((k, dogruluk(m, test_dl)))  # son nokta: hedef test setinin tamamı
    return m, egri


STRATEJI = {"sifirdan": "Sıfırdan", "dondur": "Öznitelik çıkarıcı (dondurulmuş)", "ince_ayar": "İnce ayar (fine-tune)"}
RENK = {"sifirdan": "#8A94A6", "dondur": "#2A6F97", "ince_ayar": "#E07B00"}
N_LIST = [5, 20, 100]

DENEYLER = {
    "yakin": dict(baslik="Yakın alan: Fashion 5 sınıf → diğer 5 sınıf", kaynak=kaynak_yakin,
                  egitim=fm_train, test=fm_test, siniflar=[5, 6, 7, 8, 9]),
    "uzak": dict(baslik="Uzak alan: Fashion-MNIST → MNIST rakamlar", kaynak=kaynak_uzak,
                 egitim=mn_train, test=mn_test, siniflar=list(range(10))),
}

tum = {}
for ad, d in DENEYLER.items():
    kaynak = d["kaynak"]()
    s = d["siniflar"]
    test_ds = Alt(d["test"], secim(d["test"], s), s, test_tf)
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=1000)
    ara_dl = torch.utils.data.DataLoader(torch.utils.data.Subset(test_ds, range(0, len(test_ds), 5)), batch_size=1000)
    sonuc, egriler, modeller = {}, {}, {}
    for n in N_LIST:
        eg = Alt(d["egitim"], secim(d["egitim"], s, n), s, aug_tf)
        for st in STRATEJI:
            m, e = egit(st, kaynak, eg, len(s), ara_dl, test_dl)
            sonuc[(st, n)] = e[-1][1]; egriler[(st, n)] = e; modeller[(st, n)] = m
            print(f"[{ad}] sınıf başı {n:>3} etiket | {STRATEJI[st]:<34} | test doğruluğu %{100 * e[-1][1]:.1f}", flush=True)
    tum[ad] = dict(sonuc=sonuc, egriler=egriler, modeller=modeller, test_ds=test_ds)

# 1) Etiket sayısı vs doğruluk, iki deney yan yana
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
for ax, (ad, d) in zip(axs, DENEYLER.items()):
    xs = np.arange(len(N_LIST)); w = 0.26
    for i, st in enumerate(STRATEJI):
        v = [100 * tum[ad]["sonuc"][(st, n)] for n in N_LIST]
        bars = ax.bar(xs + (i - 1) * w, v, w, label=STRATEJI[st], color=RENK[st])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 1, f"{val:.0f}", ha="center", fontsize=9)
    k = len(d["siniflar"])
    ax.set_xticks(xs, [f"{n} / sınıf\n({k * n} görüntü)" for n in N_LIST]); ax.set_ylim(0, 105)
    ax.set_title(d["baslik"]); ax.grid(axis="y", alpha=.3)
axs[0].set_ylabel("Hedef görev test doğruluğu (%)"); axs[1].legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{OUT}/etiket_sayisi_vs_dogruluk.png", dpi=120); plt.close()

# 2) Öğrenme eğrileri (sınıf başına 5 etiket)
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
for ax, (ad, d) in zip(axs, DENEYLER.items()):
    for st in STRATEJI:
        e = tum[ad]["egriler"][(st, 5)]
        ax.plot([a for a, _ in e], [100 * b for _, b in e], "o-", label=STRATEJI[st], color=RENK[st])
    ax.set_title(d["baslik"] + " (5 etiket / sınıf)"); ax.set_xlabel("Eğitim adımı"); ax.grid(alpha=.3)
axs[0].set_ylabel("Test doğruluğu (%)"); axs[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/ogrenme_egrileri.png", dpi=120); plt.close()

with open(f"{OUT}/sonuclar.md", "w", encoding="utf-8") as f:
    for ad, d in DENEYLER.items():
        f.write(f"**{d['baslik']}**\n\n| Sınıf başına etiket | " + " | ".join(STRATEJI.values()) + " |\n|---|---|---|---|\n")
        for n in N_LIST:
            f.write(f"| {n} | " + " | ".join(f"%{100 * tum[ad]['sonuc'][(st, n)]:.1f}" for st in STRATEJI) + " |\n")
        f.write("\n")
print(open(f"{OUT}/sonuclar.md").read())
