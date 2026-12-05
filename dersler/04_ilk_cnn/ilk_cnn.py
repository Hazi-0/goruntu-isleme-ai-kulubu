"""04 - İlk CNN'imiz (dl4cv Ders 03-04'ün PyTorch karşılığı).
Fashion-MNIST üzerinde küçük bir CNN eğitir, sonra modelin ne öğrendiğini inceler:
eğitim eğrisi, tahminler, karışıklık matrisi, öğrenilen filtreler, öznitelik haritaları, Grad-CAM.
CPU'da ~2-3 dakika sürer.
"""
import os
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
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")  # veri setleri repo kökünde, git dışında
os.makedirs(OUT, exist_ok=True)
SINIFLAR = ["Tişört", "Pantolon", "Kazak", "Elbise", "Mont", "Sandalet", "Gömlek", "Spor ayakkabı", "Çanta", "Bot"]

train_tf = T.Compose([T.RandomHorizontalFlip(), T.RandomAffine(8, translate=(0.08, 0.08)), T.ToTensor(), T.Normalize((0.286,), (0.353,))])
test_tf = T.Compose([T.ToTensor(), T.Normalize((0.286,), (0.353,))])
train = torchvision.datasets.FashionMNIST(DATA, train=True, download=True, transform=train_tf)
test = torchvision.datasets.FashionMNIST(DATA, train=False, download=True, transform=test_tf)
# Windows’ta alt süreçler scripti baştan çalıştırır; orada tek süreçle yükle
tl = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=0 if os.name == "nt" else 2)
vl = torch.utils.data.DataLoader(test, batch_size=512)


class KucukCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1); self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1); self.b2 = nn.BatchNorm2d(64)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1); self.b3 = nn.BatchNorm2d(128)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 10)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)   # 14 -> 7
        return F.relu(self.b3(self.c3(x)))                 # 7x7x128

    def forward(self, x):
        f = self.features(x)
        return self.fc(self.drop(f.mean((2, 3))))          # global average pooling


model = KucukCNN()
print("Parametre sayısı:", sum(p.numel() for p in model.parameters()))
EPOCHS = 4
opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EPOCHS * len(tl))
hist = {"train": [], "test": []}


def evaluate():
    model.eval(); preds, ys = [], []
    with torch.no_grad():
        for x, y in vl:
            preds.append(model(x).argmax(1)); ys.append(y)
    p, y = torch.cat(preds), torch.cat(ys)
    return (p == y).float().mean().item(), p, y


for ep in range(EPOCHS):
    model.train(); correct = total = 0
    for x, y in tl:
        opt.zero_grad(); out = model(x); loss = F.cross_entropy(out, y)
        loss.backward(); opt.step(); sched.step()
        correct += (out.argmax(1) == y).sum().item(); total += len(y)
    acc, p, y = evaluate()
    hist["train"].append(correct / total); hist["test"].append(acc)
    print(f"Epoch {ep + 1}: eğitim doğruluğu {correct / total:.3f} | test doğruluğu {acc:.3f}")
torch.save(model.state_dict(), os.path.join(OUT, "kucuk_cnn.pt"))

# 1) Eğitim eğrisi
plt.figure(figsize=(6, 4))
plt.plot(range(1, EPOCHS + 1), hist["train"], "o-", label="Eğitim")
plt.plot(range(1, EPOCHS + 1), hist["test"], "s-", label="Test")
plt.xlabel("Epoch"); plt.ylabel("Doğruluk"); plt.title("Eğitim eğrisi"); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/egitim_egrisi.png", dpi=110); plt.close()

# 2) Karışıklık matrisi
cm = np.zeros((10, 10), int)
for t, pr in zip(y.numpy(), p.numpy()):
    cm[t, pr] += 1
plt.figure(figsize=(8, 7)); plt.imshow(cm, cmap="Blues")
plt.xticks(range(10), SINIFLAR, rotation=45, ha="right"); plt.yticks(range(10), SINIFLAR)
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xlabel("Tahmin"); plt.ylabel("Gerçek"); plt.title(f"Karışıklık matrisi (test doğruluğu %{100 * hist['test'][-1]:.1f})")
plt.tight_layout(); plt.savefig(f"{OUT}/karisiklik_matrisi.png", dpi=110); plt.close()

# 3) Örnek tahminler (doğru = yeşil, yanlış = kırmızı)
raw = torchvision.datasets.FashionMNIST(DATA, train=False, download=True)
idx = list(range(12)) + [i for i in range(len(p)) if p[i] != y[i]][:6]
fig, ax = plt.subplots(3, 6, figsize=(14, 8))
for a, i in zip(ax.ravel(), idx):
    a.imshow(raw[i][0], cmap="gray"); a.axis("off")
    ok = p[i] == y[i]
    a.set_title(f"T: {SINIFLAR[p[i]]}\nG: {SINIFLAR[y[i]]}", color="green" if ok else "red", fontsize=10)
plt.suptitle("Tahminler (son satır: modelin yanıldığı örnekler)")
plt.tight_layout(); plt.savefig(f"{OUT}/tahminler.png", dpi=100); plt.close()

# 4) Öğrenilen ilk katman filtreleri ve öznitelik haritaları
w = model.c1.weight.detach()[:, 0]
fig, ax = plt.subplots(4, 8, figsize=(10, 5.5))
for a, k in zip(ax.ravel(), w):
    a.imshow(k, cmap="RdBu_r"); a.axis("off")
plt.suptitle("İlk katmanın öğrendiği 32 adet 3x3 filtre (kenar/doku dedektörleri)")
plt.tight_layout(); plt.savefig(f"{OUT}/filtreler.png", dpi=100); plt.close()

model.eval()
x0 = test[0][0][None]
with torch.no_grad():
    fm = F.relu(model.b1(model.c1(x0)))[0]
fig, ax = plt.subplots(3, 6, figsize=(12, 6.5))
ax[0, 0].imshow(raw[0][0], cmap="gray"); ax[0, 0].set_title("Giriş")
for a, f in zip(ax.ravel()[1:], fm[:17]):
    a.imshow(f, cmap="viridis")
for a in ax.ravel(): a.axis("off")
plt.suptitle("1. konvolüsyon katmanının çıktıları (öznitelik haritaları)")
plt.tight_layout(); plt.savefig(f"{OUT}/oznitelik_haritalari.png", dpi=100); plt.close()

# 5) Grad-CAM: model resmin neresine bakarak karar veriyor?
fig, ax = plt.subplots(2, 6, figsize=(14, 5.4))
for col, i in enumerate([0, 1, 2, 3, 8, 9]):
    x = test[i][0][None].requires_grad_(False)
    f = model.features(x); f.retain_grad()
    out = model.fc(f.mean((2, 3)))
    c = out.argmax(1).item()
    out[0, c].backward()
    wts = f.grad.mean((2, 3), keepdim=True)
    cam = F.relu((wts * f).sum(1))[0].detach()
    cam = F.interpolate(cam[None, None], size=(28, 28), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    ax[0, col].imshow(raw[i][0], cmap="gray"); ax[0, col].set_title(SINIFLAR[c]); ax[0, col].axis("off")
    ax[1, col].imshow(raw[i][0], cmap="gray"); ax[1, col].imshow(cam, cmap="jet", alpha=0.5); ax[1, col].axis("off")
plt.suptitle("Grad-CAM: modelin dikkat ettiği bölgeler (kırmızı = önemli)")
plt.tight_layout(); plt.savefig(f"{OUT}/gradcam.png", dpi=100); plt.close()
print("Kaydedildi.")
