import json
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")


def main():
    rows = []
    histories = {}
    for model_name in ("MLP", "CNN"):
        path = RESULTS_DIR / model_name / "metrics.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Chýba {path}. Najprv spustite python mlp.py a python cnn.py."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(payload)
        histories[model_name] = payload["history"]

    lines = [
        "# Porovnanie MLP a CNN",
        "",
        "| Model | Trénovateľné parametre | Čas učenia [s] | Test accuracy | Test macro F1 | Počet chýb |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['parameters']:,} | {row['training_seconds']:.2f} "
            f"| {row['accuracy']:.4f} | {row['macro_f1']:.4f} "
            f"| {row['misclassified_count']} |"
        )

    lines.extend([
        "",
        "## Najčastejšie zámieny",
        "",
    ])
    for row in rows:
        matrix = row["confusion_matrix"]
        pairs = []
        for true in range(10):
            for predicted in range(10):
                if true != predicted:
                    pairs.append((matrix[true][predicted], true, predicted))
        for count, true, predicted in sorted(pairs, reverse=True)[:5]:
            lines.append(f"- **{row['model']}:** správne {true}, predikované {predicted}: {count}")

    lines.extend([
        "",
        "## Výstupy",
        "",
        "- Krivky učenia: `results/MLP/learning_curves.png`, `results/CNN/learning_curves.png`",
        "- Matice zámen: `results/MLP/confusion_matrix.png`, `results/CNN/confusion_matrix.png`",
        "- Chybné obrázky: `results/MLP/misclassified.png`, `results/CNN/misclassified.png`",
    ])
    (RESULTS_DIR / "comparison.md").write_text("\n".join(lines), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(histories["MLP"]["train_loss"]) + 1)
    for name in ("MLP", "CNN"):
        history = histories[name]
        axes[0].plot(epochs, history["val_loss"], label=name)
        axes[1].plot(epochs, [value * 100 for value in history["val_acc"]], label=name)
    axes[0].set(title="Porovnanie validačnej straty", xlabel="Epocha", ylabel="Loss")
    axes[1].set(title="Porovnanie validačnej presnosti", xlabel="Epocha", ylabel="Accuracy [%]")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison_learning.png", dpi=150)
    plt.close(fig)
    print((RESULTS_DIR / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
