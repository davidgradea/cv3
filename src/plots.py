"""Grafice pentru rezultatele antrenarii, validarii si testarii."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import CLASSES


def plot_history(history, path, test_metrics=None):
    """Evolutia loss / accuracy / F1 pe train si val per epoca.

    Daca se dau si metricile de test, sunt desenate ca linie orizontala punctata.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (key, title) in zip(axes, [("loss", "Loss"), ("acc", "Top-1 Accuracy"), ("f1", "Macro F1")]):
        ax.plot(epochs, history[f"train_{key}"], marker="o", ms=3, label="train")
        ax.plot(epochs, history[f"val_{key}"], marker="o", ms=3, label="val")
        if test_metrics is not None:
            ax.axhline(test_metrics[key], color="tab:red", ls="--", label=f"test ({test_metrics[key]:.3f})")
        ax.set(title=title, xlabel="Epoca")
        ax.grid(alpha=0.3)
        ax.legend()
    best = int(np.argmax(history["val_f1"])) + 1
    for ax in axes:
        ax.axvline(best, color="gray", ls=":", lw=1)
    fig.suptitle(f"Evolutia antrenarii (cel mai bun model: epoca {best})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, path, normalize=False):
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predictie")
    plt.ylabel("Adevar")
    plt.title("Matrice de confuzie (test)" + (" - normalizata" if normalize else ""))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_per_class(report_dict, path):
    """Precision / recall / F1 pe fiecare clasa (setul de test)."""
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(CLASSES))
    width = 0.27
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 1) * width, [report_dict[c][m] for c in CLASSES], width, label=m)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(min(0.5, min(report_dict[c]["f1-score"] for c in CLASSES) - 0.05), 1.0)
    ax.set_title("Metrici per clasa (test)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
