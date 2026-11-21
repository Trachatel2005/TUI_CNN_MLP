from torch import nn

from common import (
    EPOCHS,
    count_parameters,
    evaluate_model,
    get_data,
    plot_history,
    save_run,
    train_model,
)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)


if __name__ == "__main__":
    train_loader, val_loader, test_loader, mean, std = get_data()
    model = CNN()
    parameters = count_parameters(model)
    model, history, elapsed = train_model(model, train_loader, val_loader, "CNN", EPOCHS)
    plot_history(history, "CNN")
    metrics = evaluate_model(model, test_loader, "CNN")
    save_run("CNN", history, elapsed, metrics, parameters)
    print(
        f"CNN: parameters={parameters}, time={elapsed:.2f}s, "
        f"accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}"
    )
