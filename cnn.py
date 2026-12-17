"""cnn.py - CNN (konvolučná neurónová sieť) pre MNIST.

Spustenie:  python cnn.py

Myšlienka: konvolučný filter 3x3 sa posúva po obrázku a hľadá lokálne vzory
(hrany, oblúky). Tie isté váhy sa používajú na celom obrázku (zdieľanie váh),
preto majú konvolučné vrstvy málo parametrov a sieť zachováva priestorovú susednosť
pixelov. (Celkovo má táto CNN viac parametrov ako MLP, lebo väčšinu z nich tvorí
plne prepojená vrstva 3136 -> 128.)
"""
import torch.nn as nn

import common as c


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        #extrakcia príznakov (konvolúcie)
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # (B,1,28,28) -> (B,32,28,28); padding=1 zachová rozmer
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> (B,32,14,14); pooling zmenší rozmer na polovicu
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # -> (B,64,14,14)
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> (B,64,7,7)
        )
        #klasifikácia (plne prepojené vrstvy)
        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # (B,64,7,7) -> (B,3136)
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),                           # 10 logitov
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    c.set_seed()                         # rovnaký seed ako pri MLP
    data = c.load_data()                 # rovnaké dáta ako pri MLP
    model = CNN()
    print(model)
    print("Počet parametrov:", c.count_params(model))

    hist, train_time = c.fit(model, "CNN", data)
    c.evaluate("CNN", model, hist, train_time, data)
