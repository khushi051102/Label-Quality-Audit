"""
prepare_data.py

Downloads:
  1. CIFAR-10 images (via torchvision — the actual photos, unchanged since 2009)
  2. CIFAR-10N labels (via UCSC-REAL/cifar-10-100n — real humans on Mechanical Turk
     re-labeled the *same* 50,000 training images, and researchers also kept the
     original clean labels for comparison)

Why CIFAR-10N and not synthetic noise (randomly flipping X% of labels)?
Synthetic noise is a strawman: it's usually uniform random flips, which is easier
to detect than real mistakes (a human mislabeling a "cat" as "dog" is not a random
event — it correlates with genuinely ambiguous/blurry images). CIFAR-10N gives us
*real* human error patterns, which is what actually shows up in production datasets,
and — critically — the paper also released the original clean labels for the same
images, so we can compute real precision/recall for our detector instead of just
"eyeballing" flagged examples.

Output: a subset of `subset_size` images saved as:
  data/images.npy   -> uint8 array, shape (N, 32, 32, 3)
  data/noisy.npy    -> the label set we PRETEND is our only ground truth (int array, shape (N,))
  data/clean.npy    -> the real ground truth, used ONLY for evaluation, never for training (shape (N,))
"""
import os
import subprocess
import sys

import numpy as np
import requests
import torch
import torchvision
import yaml

CIFAR10N_RAW_URL = (
    "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt"
)
CIFAR10N_REPO = "https://github.com/UCSC-REAL/cifar-10-100n.git"


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def _looks_like_lfs_pointer(path):
    """git-lfs stores a small text pointer instead of the real binary file when
    downloaded through a plain HTTP GET (raw.githubusercontent.com does NOT
    resolve LFS pointers). Detect that so we can fail loudly instead of trying
    to torch.load() a 130-byte text file and getting a cryptic error."""
    size = os.path.getsize(path)
    if size > 10_000:  # real CIFAR-10N label file is a few MB
        return False
    with open(path, "rb") as f:
        head = f.read(200)
    return b"git-lfs" in head or b"version https://git-lfs" in head


def download_cifar10n_labels(root):
    os.makedirs(root, exist_ok=True)
    dest = os.path.join(root, "CIFAR-10_human.pt")
    if os.path.exists(dest) and not _looks_like_lfs_pointer(dest):
        print(f"[prepare_data] {dest} already present, skipping download")
        return dest

    print("[prepare_data] downloading CIFAR-10N labels ...")
    r = requests.get(CIFAR10N_RAW_URL, timeout=30)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)

    if _looks_like_lfs_pointer(dest):
        # Fallback: raw.githubusercontent.com served an LFS pointer, not the
        # actual file. Cloning the (small) repo with git-lfs resolves this.
        print("[prepare_data] got an LFS pointer, not the real file -- cloning repo instead")
        clone_dir = os.path.join(root, "_cifar10n_repo")
        subprocess.run(["git", "clone", "--depth", "1", CIFAR10N_REPO, clone_dir], check=True)
        src = os.path.join(clone_dir, "data", "CIFAR-10_human.pt")
        if _looks_like_lfs_pointer(src):
            raise RuntimeError(
                "git clone also returned an LFS pointer. Run `git lfs pull` inside "
                f"{clone_dir} (git-lfs must be installed), then re-run this script."
            )
        os.replace(src, dest)
    return dest


def main():
    cfg = load_config()
    root = cfg["data"]["root"]
    subset_size = cfg["data"]["subset_size"]
    seed = cfg["data"]["seed"]
    noise_key = cfg["data"]["noise_type"]

    os.makedirs(root, exist_ok=True)

    # 1. Images + the dataset's original clean labels (torchvision's own train.label)
    print("[prepare_data] downloading CIFAR-10 images ...")
    train_set = torchvision.datasets.CIFAR10(root=root, train=True, download=True)
    images_all = train_set.data  # (50000, 32, 32, 3) uint8, torchvision/python order
    clean_all = np.array(train_set.targets, dtype=np.int64)

    # 2. CIFAR-10N human labels, index-aligned with the array above (see repo README --
    #    the .pt file, unlike the .npy variant, is already in this exact order; no
    #    realignment via image_order_c10.npy is needed for the PyTorch loader path)
    labels_path = download_cifar10n_labels(root)
    noise_file = torch.load(labels_path, weights_only=False)
    if noise_key not in noise_file:
        raise KeyError(f"{noise_key} not in CIFAR-10N file; available keys: {list(noise_file.keys())}")
    noisy_all = np.array(noise_file[noise_key], dtype=np.int64)
    clean_from_n = np.array(noise_file["clean_label"], dtype=np.int64)

    # sanity check: CIFAR-10N's own clean_label should exactly match torchvision's
    # targets for the same 50k images -- if it doesn't, the two sources are
    # misaligned and everything downstream is silently wrong.
    mismatch_rate = (clean_from_n != clean_all).mean()
    if mismatch_rate > 0.01:
        raise RuntimeError(
            f"CIFAR-10N clean_label mismatches torchvision targets on {mismatch_rate:.1%} "
            "of examples -- image ordering is misaligned, do not proceed."
        )
    print(f"[prepare_data] alignment check passed (mismatch rate {mismatch_rate:.4%})")

    # 3. Subsample for a laptop/Colab-friendly run
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(images_all), size=subset_size, replace=False)
    idx.sort()

    images = images_all[idx]
    noisy = noisy_all[idx]
    clean = clean_all[idx]

    actual_noise_rate = (noisy != clean).mean()
    print(
        f"[prepare_data] subset built: {subset_size} images, "
        f"noise_type={noise_key}, actual label-noise rate = {actual_noise_rate:.2%}"
    )

    np.save(os.path.join(root, "images.npy"), images)
    np.save(os.path.join(root, "noisy.npy"), noisy)
    np.save(os.path.join(root, "clean.npy"), clean)
    print(f"[prepare_data] saved images.npy / noisy.npy / clean.npy to {root}")


if __name__ == "__main__":
    sys.exit(main())
