"""
clean_and_retrain.py

The step that turns "I found some suspicious examples" into an actual result.
Without this, the project just shows a detector exists -- it doesn't show the
detector's output is WORTH ANYTHING for the thing you actually care about
(model performance). So:

  1. Train on the raw, noisy training subset -> measure test accuracy  (BEFORE)
  2. Clean the flagged examples (remove, or relabel to the model's own top
     prediction -- see config.yaml `retrain.strategy`)
  3. Retrain from scratch on the cleaned set -> measure test accuracy  (AFTER)
  4. Report the delta.

Test accuracy is measured on the REAL CIFAR-10 test set (10,000 images that
CIFAR-10N never touched -- their labels are the original, undisputed ground
truth), so this isn't circular: we're not evaluating against labels we just
finished arguing about.

Note this trains on a single split now, not k-fold -- once we're retraining
"for real" we want one final model, not five fold-models. The k-fold CV was
only a means to an end (honest pred_probs for detection), not the final model.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import yaml
from torch.utils.data import DataLoader, TensorDataset

from train_baseline import SmallCNN, make_loaders, train_one_fold, predict_probs


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_test_set(root):
    test_set = torchvision.datasets.CIFAR10(root=root, train=False, download=True)
    return test_set.data, np.array(test_set.targets, dtype=np.int64)


def train_and_eval(images, labels, test_images, test_labels, cfg, device, tag):
    n = len(images)
    seed = cfg["train"]["seed"]

    # Seed BOTH the data-split rng (already done below) and torch's own RNG,
    # which controls SmallCNN's random weight initialization. Without this,
    # "before" and "after" runs each start from different random weights, so
    # part of any before/after accuracy delta is just initialization noise,
    # not the effect of cleaning the labels. Using the SAME seed for both
    # calls to train_and_eval (before and after both pass the same cfg) means
    # both start from the identical initial weights -- the only thing that
    # differs between them is the label cleaning itself.
    torch.manual_seed(seed)

    max_epochs = cfg["train"].get("max_epochs", cfg["train"].get("epochs", 30))
    patience = cfg["train"].get("patience", 4)
    es_frac = cfg["train"].get("early_stop_frac", 0.1)
    batch_size = cfg["train"]["batch_size"]

    # Same early-stopping setup as train_baseline.py, for the same reason:
    # a fixed epoch count risks the model memorizing training labels
    # (including any that are still wrong post-cleaning) instead of learning
    # generalizable features. Carve a small internal slice to monitor for that.
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n)
    shuffled = all_idx.copy()
    rng.shuffle(shuffled)
    n_es = max(int(len(shuffled) * es_frac), batch_size)
    es_idx, fit_idx = shuffled[:n_es], shuffled[n_es:]

    fit_loader, es_loader = make_loaders(images, labels, fit_idx, es_idx, batch_size)

    print(f"[retrain:{tag}] training on {len(fit_idx)} examples "
          f"({n_es} held out internally for early stopping) ...")
    model = train_one_fold(
        fit_loader, es_loader, max_epochs=max_epochs, lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"], device=device,
        patience=patience, num_classes=10,
    )

    _, test_loader = make_loaders(test_images, test_labels, np.arange(1), np.arange(len(test_images)),
                                   cfg["train"]["batch_size"])
    test_probs = predict_probs(model, test_loader, device)
    acc = (test_probs.argmax(1) == test_labels).mean()
    print(f"[retrain:{tag}] test accuracy: {acc:.4f}")
    return acc


def main():
    cfg = load_config()
    root = cfg["data"]["root"]
    strategy = cfg["retrain"]["strategy"]

    device = cfg["train"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    images = np.load(os.path.join(root, "images.npy"))
    noisy = np.load(os.path.join(root, "noisy.npy"))
    pred_probs = np.load(cfg["paths"]["pred_probs"])
    cl_flagged = np.load(cfg["paths"]["flagged_cleanlab"])

    test_images, test_labels = load_test_set(root)

    # BEFORE: raw noisy labels, nothing removed
    acc_before = train_and_eval(images, noisy, test_images, test_labels, cfg, device, tag="before")

    # AFTER: clean the flagged examples
    if strategy == "remove":
        keep_mask = np.ones(len(images), dtype=bool)
        keep_mask[cl_flagged] = False
        images_clean = images[keep_mask]
        labels_clean = noisy[keep_mask]
        print(f"[retrain] strategy=remove: dropped {len(cl_flagged)} examples, "
              f"{len(images_clean)} remain")
    elif strategy == "relabel":
        labels_clean = noisy.copy()
        labels_clean[cl_flagged] = pred_probs[cl_flagged].argmax(axis=1)
        images_clean = images
        print(f"[retrain] strategy=relabel: relabeled {len(cl_flagged)} examples "
              "to the model's own top prediction")
    else:
        raise ValueError(f"unknown retrain.strategy: {strategy}")

    acc_after = train_and_eval(images_clean, labels_clean, test_images, test_labels, cfg, device, tag="after")

    delta = acc_after - acc_before
    print(f"\n[retrain] SUMMARY: before={acc_before:.4f}  after={acc_after:.4f}  "
          f"delta={delta:+.4f} ({delta / acc_before:+.1%} relative)")

    report = {
        "strategy": strategy,
        "n_flagged_and_cleaned": int(len(cl_flagged)),
        "test_accuracy_before": float(acc_before),
        "test_accuracy_after": float(acc_after),
        "delta": float(delta),
    }
    with open(cfg["paths"]["retrain_report"], "w") as f:
        json.dump(report, f, indent=2)
    print(f"[retrain] report -> {cfg['paths']['retrain_report']}")


if __name__ == "__main__":
    main()
