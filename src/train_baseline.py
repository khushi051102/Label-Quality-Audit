"""
train_baseline.py

Produces `pred_probs`: an (N, 10) array of predicted class probabilities for
every training image, which is the ONLY input confident learning actually needs
(that, plus the noisy labels).

-----------------------------------------------------------------------------
Why K-FOLD cross-validation instead of just training once and predicting on the
same data it trained on? This is the single most important design decision in
this whole project, so it's worth spelling out:

If you train a model on all 10,000 images and then ask it "what do you think
the label is?" for those SAME 10,000 images, it has already memorized the
(possibly wrong) label for each one -- especially with enough training epochs.
Its predicted probability for the noisy label will be inflated toward 1.0
regardless of whether that label is actually correct. Confident learning works
by comparing the model's predicted probability for the GIVEN label against a
per-class confidence threshold; if the model is overconfident because it
memorized the label, genuinely wrong labels look "confidently correct" and
confident learning misses them entirely.

The fix: split the data into K folds. For each fold, train on the other K-1
folds and predict on the held-out fold. Every image gets a prediction from a
model that never saw its label during training -- an honest, out-of-sample
estimate of what the image actually looks like, uncontaminated by whatever
label (right or wrong) it was assigned. This is exactly what
sklearn.model_selection.cross_val_predict does for traditional classifiers,
and we're doing the same thing manually here for a PyTorch CNN.
-----------------------------------------------------------------------------
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


class SmallCNN(nn.Module):
    """Deliberately small: 3 conv blocks + 1 FC layer. This project is about
    label quality, not squeezing out state-of-the-art CIFAR-10 accuracy -- a
    bigger model just costs more time per fold for no analytical benefit."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16 -> 8x8

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # -> 128x1x1, robust to input-size changes
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def make_loaders(images, labels, train_idx, val_idx, batch_size):
    # images: (N, 32, 32, 3) uint8 -> normalize to [0,1] float, NCHW for PyTorch
    def to_tensor(idx):
        imgs = torch.from_numpy(images[idx]).float().permute(0, 3, 1, 2) / 255.0
        # standard CIFAR-10 per-channel normalization
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
        imgs = (imgs - mean) / std
        labs = torch.from_numpy(labels[idx]).long()
        return imgs, labs

    train_imgs, train_labs = to_tensor(train_idx)
    val_imgs, val_labs = to_tensor(val_idx)
    train_loader = DataLoader(TensorDataset(train_imgs, train_labs), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_imgs, val_labs), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


@torch.no_grad()
def _eval_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    n = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = F.cross_entropy(model(xb), yb, reduction="sum")
        total_loss += loss.item()
        n += xb.size(0)
    model.train()
    return total_loss / n


def train_one_fold(train_loader, es_loader, max_epochs, lr, weight_decay, device,
                    patience=4, num_classes=10):
    """Trains with early stopping instead of a fixed epoch count.

    Why: a fixed epoch count is a guess, and guessing wrong is expensive here
    in a specific way. Too few epochs -> underfit, noisy pred_probs. Too many
    epochs -> the model starts MEMORIZING individual training images
    (including their wrong labels), which drives train_loss down while
    actually making held-out predictions worse and more overconfident --
    exactly what confident learning is vulnerable to (see this file's module
    docstring). We hit that second failure mode directly: 25 epochs gave a
    lower train_loss than 8 epochs but WORSE held-out accuracy and WORSE
    detection precision, because the model had started parroting back
    memorized (noisy) training labels instead of learning generalizable
    features.

    `es_loader` is a small slice carved out of THIS FOLD's own training
    partition (never the CV held-out fold used for pred_probs) purely to
    monitor for that turning point. We stop once its loss stops improving for
    `patience` epochs in a row, and keep the weights from the best epoch --
    not whatever epoch we happened to stop at.
    """
    model = SmallCNN(num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_es_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    model.train()
    for epoch in range(max_epochs):
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        train_loss = total_loss / len(train_loader.dataset)

        es_loss = _eval_loss(model, es_loader, device)
        improved = es_loss < best_es_loss - 1e-4
        if improved:
            best_es_loss = es_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        flag = "*" if improved else ""
        print(f"    epoch {epoch + 1}/{max_epochs}  train_loss={train_loss:.4f}  "
              f"early_stop_loss={es_loss:.4f} {flag}")

        if epochs_without_improvement >= patience:
            print(f"    stopping early (no improvement in early-stop loss for {patience} epochs)")
            break

    model.load_state_dict(best_state)  # roll back to the best-generalizing epoch, not the last one
    return model


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    all_probs = []
    for xb, _ in loader:
        xb = xb.to(device)
        probs = F.softmax(model(xb), dim=1).cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def main():
    cfg = load_config()
    root = cfg["data"]["root"]
    n_folds = cfg["cross_val"]["n_folds"]
    max_epochs = cfg["train"].get("max_epochs", cfg["train"].get("epochs", 30))
    patience = cfg["train"].get("patience", 4)
    es_frac = cfg["train"].get("early_stop_frac", 0.1)
    batch_size = cfg["train"]["batch_size"]
    lr = cfg["train"]["lr"]
    weight_decay = cfg["train"]["weight_decay"]
    seed = cfg["train"]["seed"]

    device = cfg["train"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("[train_baseline] CUDA not available, falling back to CPU")
        device = "cpu"

    # Seeds torch's RNG too (controls SmallCNN's random weight init each
    # fold), not just the numpy rng used for the CV/early-stop splits below --
    # makes the whole pred_probs output reproducible run to run, not just the
    # data splits.
    torch.manual_seed(seed)

    images = np.load(os.path.join(root, "images.npy"))
    noisy = np.load(os.path.join(root, "noisy.npy"))
    n = len(images)
    num_classes = int(noisy.max()) + 1

    pred_probs = np.zeros((n, num_classes), dtype=np.float32)
    rng = np.random.default_rng(seed)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (train_idx, val_idx) in enumerate(skf.split(images, noisy)):
        print(f"[train_baseline] fold {fold + 1}/{n_folds}  (train={len(train_idx)}, held-out={len(val_idx)})")

        # Carve a small early-stopping slice OUT OF this fold's own training
        # partition -- NOT out of val_idx, which is the CV held-out fold we
        # need pred_probs for. Mixing the two would leak val_idx information
        # into training-time decisions.
        shuffled = train_idx.copy()
        rng.shuffle(shuffled)
        n_es = max(int(len(shuffled) * es_frac), batch_size)
        es_idx, fit_idx = shuffled[:n_es], shuffled[n_es:]

        fit_loader, es_loader = make_loaders(images, noisy, fit_idx, es_idx, batch_size)
        _, val_loader = make_loaders(images, noisy, fit_idx[:1], val_idx, batch_size)
        # ^ only val_loader is used from this second call; the throwaway
        #   fit_idx[:1] just satisfies make_loaders' signature cheaply.

        model = train_one_fold(fit_loader, es_loader, max_epochs, lr, weight_decay, device,
                                patience=patience, num_classes=num_classes)
        fold_probs = predict_probs(model, val_loader, device)
        pred_probs[val_idx] = fold_probs

    os.makedirs(os.path.dirname(cfg["paths"]["pred_probs"]), exist_ok=True)
    np.save(cfg["paths"]["pred_probs"], pred_probs)

    # quick sanity numbers: out-of-sample accuracy vs the (possibly wrong) noisy
    # labels, since we haven't touched the true clean labels for anything here
    acc_vs_noisy = (pred_probs.argmax(1) == noisy).mean()
    print(f"[train_baseline] done. out-of-sample accuracy vs NOISY labels: {acc_vs_noisy:.4f}")
    print(f"[train_baseline] saved pred_probs -> {cfg['paths']['pred_probs']}")


if __name__ == "__main__":
    main()
