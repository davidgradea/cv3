"""Testarea celui mai bun model pe setul de test."""
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from checkpoint import load_checkpoint
from config import CHECKPOINTS_DIR, CLASSES, MODEL_NAME, OUTPUTS_DIR
from dataset import get_loader
from model import build_model
from plots import plot_confusion, plot_history, plot_per_class


@torch.no_grad()
def predict(model, loader, device):
    """Returneaza etichetele reale, predictiile si loss-ul mediu."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    preds, targets, total_loss = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        probs = torch.softmax(logits, dim=1)  # vectorul de probabilitati
        preds += probs.argmax(1).tolist()     # clasa cu probabilitatea maxima
        targets += y.tolist()
    return targets, preds, total_loss / len(targets)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(MODEL_NAME, pretrained=False).to(device)
    ckpt = load_checkpoint(CHECKPOINTS_DIR / f"{MODEL_NAME}_best.pt", model, device=device)
    print(f"Model incarcat din epoca {ckpt['epoch']} (val F1 = {ckpt['best_f1']:.4f})")

    y_true, y_pred, test_loss = predict(model, get_loader("test"), device)
    test_metrics = {
        "loss": test_loss,
        "acc": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro"),
    }

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    summary = (f"Test loss:      {test_metrics['loss']:.4f}\n"
               f"Top-1 Accuracy: {test_metrics['acc']:.4f}\n"
               f"Macro F1:       {test_metrics['f1']:.4f}\n\n{report}")
    print(summary)
    (OUTPUTS_DIR / f"{MODEL_NAME}_test_report.txt").write_text(summary)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, OUTPUTS_DIR / f"{MODEL_NAME}_confusion.png")
    plot_confusion(cm, OUTPUTS_DIR / f"{MODEL_NAME}_confusion_norm.png", normalize=True)
    plot_per_class(classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True),
                   OUTPUTS_DIR / f"{MODEL_NAME}_per_class.png")

    # Curbele train/val din checkpoint-ul final, cu rezultatele de test suprapuse
    history = torch.load(CHECKPOINTS_DIR / f"{MODEL_NAME}_last.pt", map_location="cpu",
                         weights_only=False)["history"]
    plot_history(history, OUTPUTS_DIR / f"{MODEL_NAME}_curves_test.png", test_metrics)


if __name__ == "__main__":
    main()
