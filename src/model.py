"""Crearea retelei neuronale (transfer learning pe ResNet-50 / EfficientNet-B0).

Arhitectura ResNet-50 (intrare 3 x 224 x 224):

  conv1    Conv2d 7x7, 64 filtre, stride 2      -> 64 x 112 x 112
           Extrage trasaturi de nivel jos (muchii, contururi, culori).
  bn1      BatchNorm2d - normalizeaza activarile pe batch (medie 0, varianta 1),
           stabilizeaza si accelereaza antrenarea.
  relu     ReLU: max(0, x) - introduce neliniaritatea.
  maxpool  MaxPool 3x3, stride 2                -> 64 x 56 x 56
           Reduce rezolutia, pastreaza raspunsul maxim din fiecare vecinatate.

  layer1   3 blocuri Bottleneck                 -> 256 x 56 x 56
  layer2   4 blocuri Bottleneck (stride 2)      -> 512 x 28 x 28
  layer3   6 blocuri Bottleneck (stride 2)      -> 1024 x 14 x 14
  layer4   3 blocuri Bottleneck (stride 2)      -> 2048 x 7 x 7
           Bloc Bottleneck: Conv 1x1 (reduce canalele) -> Conv 3x3 (trasaturi spatiale)
           -> Conv 1x1 (creste canalele), fiecare urmat de BatchNorm + ReLU.
           Conexiunea reziduala (skip connection) aduna intrarea blocului la iesire:
           y = F(x) + x. Gradientul trece direct prin "+ x", deci reteaua poate fi adanca
           fara ca gradientul sa dispara. Pe masura ce coboram in retea, trasaturile devin
           mai abstracte (granulatie citoplasma, forma nucleului, numar de lobi).

  avgpool  AdaptiveAvgPool 1x1                  -> 2048
           Media fiecarei harti de trasaturi -> un vector descriptor al imaginii.
  fc       Linear 2048 -> 6                     -> 6 logits (cate unul pe clasa)
           Singurul strat inlocuit fata de modelul ImageNet (care avea 1000 de iesiri).

  Softmax  transforma logits in probabilitati (suma = 1); clasa prezisa = argmax.
           Se aplica la testare; la antrenare CrossEntropyLoss contine deja log-softmax.

Transfer learning: greutatile convolutiilor vin din antrenarea pe ImageNet si sunt
ajustate (fine-tuning) pe imaginile de celule; doar stratul fc porneste aleator.

Afisarea arhitecturii:  python src/model.py
"""
import torch.nn as nn
from torchvision import models

from config import CLASSES, IMG_SIZE, MODEL_NAME


def build_model(name: str, num_classes: int = len(CLASSES), pretrained: bool = True):
    """Model preantrenat pe ImageNet cu ultimul strat inlocuit; returneaza logits."""
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Model necunoscut: {name}")
    return model


def describe(model, img_size=IMG_SIZE):
    """Afiseaza forma iesirii fiecarui strat principal si numarul de parametri."""
    import torch

    x = torch.zeros(1, 3, img_size, img_size)
    print(f"{'Strat':<10} {'Iesire':<22} {'Parametri':>12}")
    print(f"{'input':<10} {str(tuple(x.shape)):<22}")
    model.eval()
    with torch.no_grad():
        for name, layer in model.named_children():
            if name in ("fc", "classifier"):
                x = x.flatten(1)
            x = layer(x)
            n_params = sum(p.numel() for p in layer.parameters())
            print(f"{name:<10} {str(tuple(x.shape)):<22} {n_params:>12,}")
    total = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parametri: {total:,}")


if __name__ == "__main__":
    describe(build_model(MODEL_NAME, pretrained=False))
