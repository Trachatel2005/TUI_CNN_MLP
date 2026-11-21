import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


SEED = 42
BATCH_SIZE = 128
EPOCHS = 15
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data():
    set_seed()
    tensor_only = transforms.ToTensor()
    official_train = datasets.MNIST(
        root=DATA_DIR, train=True, download=True, transform=tensor_only
    )
    train_subset, val_subset = random_split(
        official_train, [55_000, 5_000], generator=torch.Generator().manual_seed(SEED)
    )

    mean = 0.0
    squared = 0.0
    count = 0
    for index in train_subset.indices:
        image, _ = official_train[index]
        mean += image.sum().item()
        squared += (image * image).sum().item()
        count += image.numel()
    mean /= count
    std = (squared / count - mean * mean) ** 0.5
    mean_tensor, std_tensor = mean, std

    normalize = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((mean_tensor,), (std_tensor,))]
    )
    train_full = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=normalize)
    test_full = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=normalize)
    train_subset = Subset(train_full, train_subset.indices)
    val_subset = Subset(train_full, val_subset.indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
    )
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_full, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, mean_tensor, std_tensor


def train_model(model, train_loader, val_loader, model_name, epochs=EPOCHS):
    set_seed()
    device = get_device()
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = correct = total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = loss_sum / total
        train_acc = correct / total
        val_loss, val_acc = evaluate_loss(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"{model_name} epoch {epoch:02d}/{epochs}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    model = model.to(device)
    return model, history, elapsed


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device):
    model.eval()
    loss_sum = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate_model(model, test_loader, model_name):
    device = get_device()
    model.eval()
    all_labels, all_predictions = [], []
    misclassified = []
    offset = 0
    for images, labels in test_loader:
        logits = model(images.to(device))
        predictions = logits.argmax(dim=1).cpu()
        all_labels.extend(labels.tolist())
        all_predictions.extend(predictions.tolist())
        wrong = predictions.ne(labels)
        for local_index in wrong.nonzero(as_tuple=False).flatten().tolist():
            misclassified.append(
                {
                    "global_index": offset + local_index,
                    "true": int(labels[local_index]),
                    "predicted": int(predictions[local_index]),
                    "image": images[local_index].cpu(),
                }
            )
        offset += labels.size(0)

    labels = np.asarray(all_labels)
    predictions = np.asarray(all_predictions)
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    matrix = confusion_matrix(labels, predictions, labels=list(range(10)))
    output_dir = RESULTS_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "confusion_matrix.npy", matrix)

    plot_confusion_matrix(matrix, model_name, output_dir / "confusion_matrix.png")
    plot_misclassified(misclassified[:20], model_name, output_dir / "misclassified.png")
    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": matrix.tolist(),
        "misclassified_count": len(misclassified),
        "misclassified": [
            {"index": item["global_index"], "true": item["true"], "predicted": item["predicted"]}
            for item in misclassified[:20]
        ],
    }


def plot_history(history, model_name):
    output_dir = RESULTS_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="trénovanie")
    axes[0].plot(epochs, history["val_loss"], label="validácia")
    axes[0].set(title="Strata", xlabel="Epocha", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, np.asarray(history["train_acc"]) * 100, label="trénovanie")
    axes[1].plot(epochs, np.asarray(history["val_acc"]) * 100, label="validácia")
    axes[1].set(title="Presnosť", xlabel="Epocha", ylabel="Accuracy [%]")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def plot_samples(loader, model_name="samples"):
    images, labels = next(iter(loader))
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for image, label, axis in zip(images[:10], labels[:10], axes.flat):
        axis.imshow(image.squeeze(), cmap="gray")
        axis.set_title(str(label.item()))
        axis.axis("off")
    fig.suptitle("Ukážky MNIST")
    fig.tight_layout()
    output_dir = RESULTS_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "samples.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(matrix, model_name, path):
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(10), range(10))
    axis.set_yticks(range(10), range(10))
    axis.set_xlabel("Predikovaná trieda")
    axis.set_ylabel("Správna trieda")
    axis.set_title(f"Matica zámen — {model_name}")
    threshold = matrix.max() / 2
    for row in range(10):
        for column in range(10):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=7,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_misclassified(items, model_name, path):
    if not items:
        return
    count = len(items)
    columns = 5
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2, rows * 2))
    axes = np.asarray(axes).reshape(-1)
    for axis in axes:
        axis.axis("off")
    for axis, item in zip(axes, items):
        axis.imshow(item["image"].squeeze(), cmap="gray")
        axis.set_title(f"správne {item['true']}, predikované {item['predicted']}")
        axis.axis("on")
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(f"Chybné predikcie — {model_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def save_run(model_name, history, elapsed, metrics, parameter_count):
    output_dir = RESULTS_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_name,
        "parameters": parameter_count,
        "training_seconds": elapsed,
        "device": str(get_device()),
        "history": history,
        **metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
