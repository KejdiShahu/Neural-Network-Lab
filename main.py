import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from itertools import product

# Create results folder if it doesn't exist
os.makedirs("results", exist_ok=True)

# DATA
df = pd.read_csv("Titanic-Dataset.csv")
df = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Survived"]].dropna()
df["Sex"] = (df["Sex"] == "male").astype(float)

X = df.drop(columns="Survived").values.astype("float32")
y = df["Survived"].values.astype("float32")

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Keep tensors for reuse
X_val_t = torch.tensor(X_val)
y_val_t = torch.tensor(y_val).unsqueeze(1)

input_dim = X_train.shape[1]


# MODELS
class BasicNN(nn.Module):
    """One hidden layer."""

    def __init__(self, weight_decay=0.0):  # weight_decay stored for reference only
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class DeepNN(nn.Module):
    """Four hidden layers with Dropout regularisation."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# TRAINING LOOP
def train_model(model, epochs=5, lr=1e-3, batch_size=32, weight_decay=0.0):
    """
    Trains model and records:
      - train loss per epoch
      - val loss per epoch
      - val accuracy per epoch
      - val AUC per epoch
    Returns the history dict and final val predictions (probabilities).
    """
    # Build DataLoader with the requested batch size
    ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train).unsqueeze(1))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    criterion = nn.BCELoss()
    # weight_decay adds L2 regularisation inside Adam
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": []}

    for epoch in range(1, epochs + 1):
        # Training step
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(X_batch)
        history["train_loss"].append(epoch_loss / len(ds))

        # Validation step
        model.eval()
        with torch.no_grad():
            val_probs = model(X_val_t)  # probabilities
            val_loss = criterion(val_probs, y_val_t).item()
            val_preds = (val_probs >= 0.5).float()
            val_acc = (val_preds == y_val_t).float().mean().item()
            val_auc = roc_auc_score(y_val, val_probs.numpy())  # sklearn AUC

        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

    return history, val_probs.numpy()


# VISUALISATION HELPERS
def plot_training_curves(histories: dict, title="Training Curves"):
    """
    Plots loss, accuracy, and AUC curves for each model in `histories`.
    histories = {"ModelName": history_dict, ...}
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title, fontsize=14)

    metrics = [
        ("train_loss", "val_loss", "Loss"),
        ("val_acc", None, "Validation Accuracy"),
        ("val_auc", None, "Validation AUC"),
    ]

    for ax, (m1, m2, ylabel) in zip(axes, metrics):
        for name, h in histories.items():
            ax.plot(h[m1], label=f"{name} train" if m2 else name)
            if m2:
                ax.plot(h[m2], linestyle="--", label=f"{name} val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=150)
    plt.show()
    print("Saved: results/training_curves.png")


def plot_roc_curves(models_probs: dict):
    """
    Plots ROC curve for each model.
    models_probs = {"ModelName": np.array of probabilities, ...}
    """
    plt.figure(figsize=(7, 6))
    for name, probs in models_probs.items():
        fpr, tpr, _ = roc_curve(y_val, probs)
        auc = roc_auc_score(y_val, probs)
        plt.plot(fpr, tpr, label=f"{name}  (AUC = {auc:.3f})")

    # Diagonal = random classifier
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/roc_curves.png", dpi=150)
    plt.show()
    print("Saved: results/roc_curves.png")


def plot_confusion_matrices(models_probs: dict):
    """
    Plots side-by-side confusion matrices for all models.
    """
    n = len(models_probs)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, probs) in zip(axes, models_probs.items()):
        preds = (probs >= 0.5).astype(int).flatten()
        cm = confusion_matrix(y_val.astype(int), preds)
        ConfusionMatrixDisplay(cm, display_labels=["Died", "Survived"]).plot(
            ax=ax, colorbar=False
        )
        auc = roc_auc_score(y_val, probs)
        acc = (preds == y_val.astype(int)).mean()
        ax.set_title(f"{name}\nAcc={acc:.3f}  AUC={auc:.3f}")

    plt.suptitle("Confusion Matrices", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/confusion_matrices.png", dpi=150)
    plt.show()
    print("Saved: results/confusion_matrices.png")


# HYPERPARAMETER SEARCH
def hyperparameter_search(model_cls, param_grid: dict, epochs=40):
    """
    Exhaustive grid search over param_grid.
    param_grid keys: lr, batch_size, weight_decay, dropout (optional)
    Returns a sorted DataFrame of results and plots a heatmap.
    """
    results = []

    # Build all combinations
    keys = list(param_grid.keys())
    combos = list(product(*param_grid.values()))

    print(
        f"\nRunning {len(combos)} hyperparameter combinations for {model_cls.__name__}..."
    )

    for combo in combos:
        params = dict(zip(keys, combo))

        # Instantiate model — pass dropout only if the model accepts it
        try:
            model = model_cls(dropout=params.get("dropout", 0.3))
        except TypeError:
            model = model_cls()

        history, _ = train_model(
            model,
            epochs=epochs,
            lr=params.get("lr", 1e-3),
            batch_size=params.get("batch_size", 32),
            weight_decay=params.get("weight_decay", 0.0),
        )

        best_auc = max(history["val_auc"])
        best_acc = max(history["val_acc"])
        results.append({**params, "best_val_auc": best_auc, "best_val_acc": best_acc})
        print(f"  {params}  →  AUC={best_auc:.4f}  ACC={best_acc:.4f}")

    df_res = pd.DataFrame(results).sort_values("best_val_auc", ascending=False)

    # Visualise: top-10 bar chart
    top10 = df_res.head(10).copy()
    top10["label"] = top10.apply(
        lambda r: f"lr={r['lr']} bs={int(r['batch_size'])} wd={r['weight_decay']}",
        axis=1,
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(top10["label"][::-1], top10["best_val_auc"][::-1], color="steelblue")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_xlabel("Best Validation AUC")
    ax.set_title(f"Hyperparameter Search — {model_cls.__name__} (Top 10)")
    ax.set_xlim(0.5, 1.0)
    plt.tight_layout()
    fname = f"results/hyperparam_{model_cls.__name__}.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")

    return df_res


# MAIN
if __name__ == "__main__":
    # 1. Train both models with default hyperparameters
    print("Training BasicNN...")
    basic_model = BasicNN()
    basic_history, basic_probs = train_model(
        basic_model, epochs=50, lr=1e-3, batch_size=32
    )

    print("Training DeepNN...")
    deep_model = DeepNN(dropout=0.3)
    deep_history, deep_probs = train_model(
        deep_model, epochs=50, lr=1e-3, batch_size=32
    )

    # 2. Training curves (loss / accuracy / AUC)
    plot_training_curves(
        {"BasicNN": basic_history, "DeepNN": deep_history},
        title="BasicNN vs DeepNN — Training Curves",
    )

    # 3. ROC curves
    plot_roc_curves({"BasicNN": basic_probs, "DeepNN": deep_probs})

    # 4. Confusion matrices
    plot_confusion_matrices({"BasicNN": basic_probs, "DeepNN": deep_probs})

    # 5. Hyperparameter search
    # Grid covers: learning rate, batch size, L2 weight decay
    param_grid = {
        "lr": [1e-2, 1e-3, 1e-4],
        "batch_size": [16, 32, 64],
        "weight_decay": [0.0, 1e-4, 1e-3],
    }

    # Search on BasicNN
    basic_results = hyperparameter_search(BasicNN, param_grid, epochs=40)
    print("\nTop 5 BasicNN configs:")
    print(basic_results.head(5).to_string(index=False))

    # Search on DeepNN (also varies dropout)
    deep_param_grid = {**param_grid, "dropout": [0.2, 0.4]}
    deep_results = hyperparameter_search(DeepNN, deep_param_grid, epochs=40)
    print("\nTop 5 DeepNN configs:")
    print(deep_results.head(5).to_string(index=False))
