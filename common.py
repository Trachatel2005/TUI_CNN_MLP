"""common.py - spoločné časti pre MLP aj CNN.

Obsahuje: načítanie a delenie dát, tréningovú slučku, vyhodnotenie na teste.
Obe siete (mlp.py, cnn.py) používajú presne tie isté dáta, seed a nastavenia
učenia, aby bolo porovnanie férové.
"""
import copy
import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

#Hyperparametre (rovnaké pre oba modely)
SEED = 42        # reprodukovateľnosť
EPOCHS = 15      # počet epóch
BATCH = 128      # veľkosť dávky
LR = 1e-3        # learning rate pre Adam
VAL_SIZE = 5000  # koľko obrázkov z trénovacej množiny ide na validáciu
OUT = "results"  # priečinok pre grafy a metriky

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    """Zafixuje náhodnosť, aby sa výsledky dali zopakovať."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model):
    """Počet trénovateľných parametrov (váhy + biasy)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 1) DÁTA
def load_data():
    """Stiahne MNIST a pripraví train / val / test.

    - train + val vznikajú z oficiálnej trénovacej množiny (60 000 -> 55 000 + 5 000)
    - test je oficiálna testovacia množina (10 000), používa sa až na konci
    - mean a std na normalizáciu sa počítajú LEN z trénovacej časti
    """
    train_full = datasets.MNIST("data", train=True, download=True)
    test_set = datasets.MNIST("data", train=False, download=True)

    # pixely 0..255 -> 0..1, tvar (N, 1, 28, 28) = 1 kanál (čiernobiele)
    X_full = train_full.data.float().div(255).unsqueeze(1)
    y_full = train_full.targets
    X_test = test_set.data.float().div(255).unsqueeze(1)
    y_test = test_set.targets

    # náhodné, ale reprodukovateľné rozdelenie na train a val
    perm = torch.randperm(len(X_full), generator=torch.Generator().manual_seed(SEED))
    val_idx, tr_idx = perm[:VAL_SIZE], perm[VAL_SIZE:]
    X_tr, y_tr = X_full[tr_idx], y_full[tr_idx]
    X_val, y_val = X_full[val_idx], y_full[val_idx]

    # normalizácia: (x - mean) / std, parametre iba z tréningu (žiadny únik z val/test)
    mean, std = X_tr.mean().item(), X_tr.std().item()
    print(f"Normalizácia: mean={mean:.4f}, std={std:.4f}")
    norm = lambda x: (x - mean) / std

    os.makedirs(OUT, exist_ok=True)
    _save_samples(X_full, y_full)

    return dict(
        train_loader=DataLoader(TensorDataset(norm(X_tr), y_tr), batch_size=BATCH, shuffle=True),
        val_loader=DataLoader(TensorDataset(norm(X_val), y_val), batch_size=1000),
        test_loader=DataLoader(TensorDataset(norm(X_test), y_test), batch_size=1000),
        X_test_raw=X_test,  # nenormalizované obrázky len na zobrazenie chýb
        y_test=y_test,
        n_train=len(X_tr), n_val=len(X_val), n_test=len(X_test),
    )


def _save_samples(X, y):
    """Ukážky obrázkov s ich triedami."""
    fig, axs = plt.subplots(2, 8, figsize=(12, 3.5))
    for i, ax in enumerate(axs.ravel()):
        ax.imshow(X[i, 0], cmap="gray")
        ax.set_title(int(y[i]))
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT}/samples.png", dpi=150)
    plt.close()


# 2) TRÉNOVANIE
def run_epoch(model, loader, loss_fn, opt=None):
    """Jedna epocha. Ak je zadaný optimizer -> trénuje, inak len vyhodnocuje.

    train(): zapnuté trénovacie správanie; eval(): vypnuté.
    torch.set_grad_enabled(False) pri validácii šetrí pamäť a čas.
    """
    training = opt is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)               # forward pass -> 10 logitov
            loss = loss_fn(logits, yb)       # CrossEntropyLoss (softmax je v nej)
            if training:
                opt.zero_grad()              # vynuluje staré gradienty
                loss.backward()              # backpropagation
                opt.step()                   # aktualizuj váhy
            total_loss += loss.item() * len(xb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(xb)
    return total_loss / n, correct / n


def fit(model, name, data):
    """Natrénuje model, vráti históriu kriviek a čas učenia.

    Najlepšia epocha sa vyberá podľa validačnej straty (nie podľa testu!).
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    hist = {"tr_loss": [], "tr_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_state = float("inf"), None

    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, data["train_loader"], loss_fn, opt)
        vl, va = run_epoch(model, data["val_loader"], loss_fn)
        for key, val in zip(hist, (tl, ta, vl, va)):
            hist[key].append(val)
        if vl < best_val:  # zapamätaj si najlepší stav modelu
            best_val, best_state = vl, copy.deepcopy(model.state_dict())
        print(f"[{name}] epocha {ep:2d} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}")
    train_time = time.time() - t0

    model.load_state_dict(best_state)  # vrátime sa k najlepšiemu modelu
    return hist, train_time


@torch.no_grad()
def predict(model, loader):
    """Predikované triedy pre celý loader (eval režim, bez gradientov)."""
    model.eval()
    return torch.cat([model(xb.to(device)).argmax(1).cpu() for xb, _ in loader])


# 3) VYHODNOTENIE NA TESTE + GRAFY
def evaluate(name, model, hist, train_time, data):
    """Test metriky, matica zámen, krivky učenia, chybné obrázky -> results/<name>/"""
    out = f"{OUT}/{name}"
    os.makedirs(out, exist_ok=True)
    y_test = data["y_test"]

    pred = predict(model, data["test_loader"])
    acc = (pred == y_test).float().mean().item()
    macro_f1 = f1_score(y_test, pred, average="macro")  # priemer F1 cez 10 tried
    print(f"\n[{name}] TEST: accuracy={acc:.4f}, macro F1={macro_f1:.4f}, čas={train_time:.1f}s")

    # krivky učenia
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, key, title in ((ax[0], "loss", "Loss"), (ax[1], "acc", "Accuracy")):
        a.plot(hist[f"tr_{key}"], label="train")
        a.plot(hist[f"val_{key}"], label="val")
        a.set_title(f"{name} - {title}")
        a.set_xlabel("epocha")
        a.legend()
    plt.tight_layout()
    plt.savefig(f"{out}/curves.png", dpi=150)
    plt.close()

    # matica zámen (riadok = skutočná číslica, stĺpec = predikovaná)
    cm = confusion_matrix(y_test, pred)
    ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(cmap="Blues", colorbar=False)
    plt.title(f"{name} - matica zámen")
    plt.savefig(f"{out}/confusion_matrix.png", dpi=150)
    plt.close()

    # najčastejšie zámeny (mimo diagonály)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top_idx = np.argsort(-off.ravel())[:5]
    top_conf = [(int(i // 10), int(i % 10), int(off.ravel()[i])) for i in top_idx]

    #chybné obrázky
    wrong = (pred != y_test).nonzero().squeeze(1)[:20]
    cols = 10
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.8), squeeze=False)
    for ax_ in axs.ravel():
        ax_.axis("off")
    for ax_, i in zip(axs.ravel(), wrong):
        ax_.imshow(data["X_test_raw"][i, 0], cmap="gray")
        ax_.set_title(f"S:{int(y_test[i])} P:{int(pred[i])}", fontsize=9)
    plt.suptitle(f"{name} - chybné obrázky (S = skutočná, P = predikovaná)")
    plt.tight_layout()
    plt.savefig(f"{out}/errors.png", dpi=150)
    plt.close()

    # uloženie metrík (číta ich compare.py)
    metrics = dict(
        name=name, params=count_params(model), train_time_s=round(train_time, 1),
        device=str(device), test_acc=acc, test_macro_f1=macro_f1,
        n_errors=int((pred != y_test).sum()), top_confusions=top_conf, history=hist,
    )
    with open(f"{out}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
