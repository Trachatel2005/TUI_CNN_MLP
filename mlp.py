"""mlp.py - MLP (viacvrstvový perceptrón) pre MNIST.

Spustenie:  python mlp.py

Myšlienka: obrázok 28x28 sa "rozvinie" (flatten) do vektora 784 čísel.
Sieť tak nevie, ktoré pixely sú vedľa seba - každý pixel je pre ňu len
nezávislé číslo. Preto potrebuje veľa parametrov v plne prepojených vrstvách.
"""
import torch.nn as nn

import common as c


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                # (B, 1, 28, 28) -> (B, 784)
            nn.Linear(784, 256),         # 1. skrytá vrstva: 784*256 + 256 = 200 960 parametrov
            nn.ReLU(),                   # nelinearita (bez nej by sieť bola len lineárna)
            nn.Linear(256, 128),         # 2. skrytá vrstva: 256*128 + 128 = 32 896 parametrov
            nn.ReLU(),
            nn.Linear(128, 10),          # výstup: 10 logitov (jeden na číslicu 0-9)
        )                                # softmax tu nie je - robí ho CrossEntropyLoss

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    c.set_seed()                         # rovnaký seed ako pri CNN
    data = c.load_data()                 # rovnaké dáta ako pri CNN
    model = MLP()
    print(model)
    print("Počet parametrov:", c.count_params(model))

    hist, train_time = c.fit(model, "MLP", data)       # tréning + výber najlepšej epochy podľa val
    c.evaluate("MLP", model, hist, train_time, data)   # test, grafy, chybné obrázky
