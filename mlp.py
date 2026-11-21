from torch import nn

from common import (
    EPOCHS,
    count_parameters,
    evaluate_model,
    get_data,
    plot_history,
    plot_samples,
    save_run,
    train_model,
)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        return self.network(images)


if __name__ == "__main__":
    train_loader, val_loader, test_loader, mean, std = get_data()
    print(f"Normalizácia počítaná z trénovacej časti: mean={mean:.6f}, std={std:.6f}")
    plot_samples(train_loader)
    model = MLP()
    parameters = count_parameters(model)
    model, history, elapsed = train_model(model, train_loader, val_loader, "MLP", EPOCHS)
    plot_history(history, "MLP")
    metrics = evaluate_model(model, test_loader, "MLP")
    save_run("MLP", history, elapsed, metrics, parameters)
    print(
        f"MLP: parameters={parameters}, time={elapsed:.2f}s, "
        f"accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}"
    )
