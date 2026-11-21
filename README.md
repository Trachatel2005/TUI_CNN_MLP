# Rozpoznávanie ručne písaných číslic (MNIST): MLP vs CNN

Semestrálny projekt z predmetu Techniky umelej inteligencie (TUKE), Zadanie 09.
Autori: <MENO 1>, <MENO 2>

## Cieľ projektu
Porovnať dva prístupy k rozpoznávaniu číslic 0 – 9:
- **MLP** – obrázok sa sploští na vektor 784 hodnôt a spracuje sa plne prepojenými vrstvami,
- **CNN** – konvolučná sieť, ktorá zachováva priestorové usporiadanie pixelov.

Implementácia je výlučne v PyTorch (`nn.Module`, `Dataset`/`DataLoader`, vlastná trénovacia a validačná slučka).

## Dáta
MNIST cez `torchvision.datasets.MNIST` (70 000 obrázkov 28 × 28, 1 kanál). Dáta sa stiahnu automaticky pri prvom spustení.
- trénovacia množina: 55 000 obrázkov
- validačná množina: 5 000 obrázkov (z oficiálnej trénovacej časti)
- testovacia množina: 10 000 obrázkov (oficiálna, použitá až na konci)

Priemer a smerodajná odchýlka na normalizáciu sa počítajú iba z trénovacej časti.

## Štruktúra projektu
| Súbor | Obsah |
|---|---|
| `common.py` | načítanie a delenie dát, tréningová slučka, vyhodnotenie na teste, grafy |
| `mlp.py` | architektúra MLP a jej spustenie |
| `cnn.py` | architektúra CNN a jej spustenie |
| `compare.py` | porovnávacia tabuľka a graf MLP vs CNN |
| `results/` | vygenerované grafy a metriky |

## Spustenie
Odporúčaný postup s Pythonom 3.12:

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python mlp.py
python cnn.py
python compare.py
```

Pri prvom spustení sa MNIST stiahne do priečinka `data/`. Výsledky sa uložia do priečinka
`results/` (`results/MLP/`, `results/CNN/`, `results/comparison.md`).

## Architektúry
- **MLP:** Flatten (784) → Linear 256 → ReLU → Linear 128 → ReLU → Linear 10
- **CNN:** Conv 1→32 (3×3) → ReLU → MaxPool → Conv 32→64 (3×3) → ReLU → MaxPool → Flatten (3136) → Linear 128 → ReLU → Linear 10

Strata: `CrossEntropyLoss` (bez softmax vo výstupe), optimalizátor Adam (lr = 1e-3), 15 epóch, batch 128, seed 42.
Najlepšia epocha sa vyberá podľa validačnej straty.

## Výsledky
Doplniť po spustení z `results/comparison.md`.

| Model | Parametre | Čas učenia [s] | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| MLP | 235 146 | 146,38 | 0,9793 | 0,9793 |
| CNN | 421 642 | 380,44 | 0,9916 | 0,9915 |

Najlepší stav sa podľa validačnej straty vybral pre MLP po 7. epoche a pre CNN po 6. epoche.
Počet chybných obrázkov testovacej množiny bol 207 pre MLP a 84 pre CNN.

CNN zachováva priestorové usporiadanie 28 × 28. Prvá konvolúcia vytvorí 32 máp
28 × 28, pooling ich zmenší na 14 × 14, druhá konvolúcia ich spracuje na 64 máp
14 × 14 a pooling ich zmenší na 7 × 7. Desať výstupných logitov vznikne lineárnou
vrstvou `64 × 7 × 7 → 128 → 10`.

CNN dosiahla vyššiu presnosť aj macro F1 a znížila počet chýb oproti MLP. Priestorová
lokalita pomohla, pretože konvolúcie spájajú susedné pixely do invariantnejších detektorov
čiark a oblúkov. Najčastejšie zámieny MLP boli 4→9, 3→8 a 9→4; CNN najčastejšie
zamieňala 7→2 a 9→4. Tieto dvojice sú si vizuálne podobné pri rôznych náklonoch či
nedokončených čiarach. Generované matice zámen, krivky a chybné obrázky sú v `results/`.

## Zdroje
- LeCun, Cortes, Burges: The MNIST database of handwritten digits
- PyTorch dokumentácia: https://pytorch.org/docs
- torchvision.datasets.MNIST: https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html