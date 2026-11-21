# Porovnanie MLP a CNN

| Model | Trénovateľné parametre | Čas učenia [s] | Test accuracy | Test macro F1 | Počet chýb |
|---|---:|---:|---:|---:|---:|
| MLP | 235,146 | 146.38 | 0.9793 | 0.9793 | 207 |
| CNN | 421,642 | 380.44 | 0.9916 | 0.9915 | 84 |

## Najčastejšie zámieny

- **MLP:** správne 4, predikované 9: 12
- **MLP:** správne 3, predikované 8: 10
- **MLP:** správne 9, predikované 4: 7
- **MLP:** správne 7, predikované 2: 7
- **MLP:** správne 3, predikované 9: 7
- **CNN:** správne 7, predikované 2: 8
- **CNN:** správne 9, predikované 4: 7
- **CNN:** správne 9, predikované 5: 5
- **CNN:** správne 9, predikované 8: 4
- **CNN:** správne 4, predikované 8: 4

## Výstupy

- Krivky učenia: `results/MLP/learning_curves.png`, `results/CNN/learning_curves.png`
- Matice zámen: `results/MLP/confusion_matrix.png`, `results/CNN/confusion_matrix.png`
- Chybné obrázky: `results/MLP/misclassified.png`, `results/CNN/misclassified.png`