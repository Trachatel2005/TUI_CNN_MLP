# Rozpoznávanie ručne písaných číslic (MNIST): MLP vs CNN

Semestrálny projekt z predmetu Techniky umelej inteligencie (TUKE), Zadanie 09.
Autori: Mykhailo Pavlov, Ruslan Nurislamov

## Cieľ projektu
Porovnať dva prístupy k rozpoznávaniu číslic 0 – 9:
- **MLP** - obrázok sa sploští na vektor 784 hodnôt a spracuje sa plne prepojenými vrstvami,
- **CNN** - konvolučná sieť, ktorá zachováva priestorové usporiadanie pixelov.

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
```bash
pip install torch torchvision scikit-learn matplotlib
python mlp.py
python cnn.py
python compare.py
```
Výsledky sa uložia do priečinka `results/` (`results/MLP/`, `results/CNN/`, `results/comparison.md`).

## Architektúry
- **MLP:** Flatten (784) -> Linear 256 -> ReLU -> Linear 128 -> ReLU -> Linear 10
- **CNN:** Conv 1->32 (3×3) -> ReLU -> MaxPool -> Conv 32->64 (3×3) -> ReLU -> MaxPool -> Flatten (3136) -> Linear 128 -> ReLU -> Linear 10

Strata: `CrossEntropyLoss` (bez softmax vo výstupe), optimalizátor Adam (lr = 1e-3), 15 epóch, batch 128, seed 42.
Najlepšia epocha sa vyberá podľa validačnej straty.

## Výsledky
Výsledky z jedného behu (seed 42, CPU), podrobnosti v `results/comparison.md`.

| Model | Parametre | Čas učenia [s] | Test accuracy | Test macro F1 | Počet chýb |
|---|---|---|---|---|---|
| MLP | 235 146 | 10.0 | 0.9802 | 0.9800 | 198 |
| CNN | 421 642 | 128.0 | 0.9915 | 0.9914 | 85 |

## Zdroje
- LeCun, Cortes, Burges: The MNIST database of handwritten digits
- PyTorch dokumentácia: https://pytorch.org/docs
- torchvision.datasets.MNIST: https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html
