"""
visualize_gallery.py

Renders a grid of the images cleanlab is MOST confident are mislabeled
(ranked by self-confidence, so index 0 is the single most likely error).
Each tile shows: the label the dataset gave it (wrong, presumably) vs what
the model actually thinks it is. This is the artifact that makes a README
memorable instead of just a metrics table -- a "cat" that's obviously a dog,
a blurry frog labeled "bird", etc.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import yaml


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def main(n_show=20):
    cfg = load_config()
    root = cfg["data"]["root"]
    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]

    images = np.load(os.path.join(root, "images.npy"))
    noisy = np.load(os.path.join(root, "noisy.npy"))
    pred_probs = np.load(cfg["paths"]["pred_probs"])
    # cleanlab's find_label_issues was run with return_indices_ranked_by=
    # "self_confidence", so flagged_cleanlab.npy is ALREADY sorted worst-first
    cl_flagged = np.load(cfg["paths"]["flagged_cleanlab"])

    n_show = min(n_show, len(cl_flagged))
    cols = 5
    rows = int(np.ceil(n_show / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7))
    axes = np.array(axes).reshape(-1)

    for ax_i, idx in enumerate(cl_flagged[:n_show]):
        ax = axes[ax_i]
        ax.imshow(images[idx])
        ax.axis("off")
        given = class_names[noisy[idx]]
        pred = class_names[pred_probs[idx].argmax()]
        ax.set_title(f"given: {given}\nmodel: {pred}", fontsize=9)

    for ax in axes[n_show:]:
        ax.axis("off")

    fig.suptitle("Most confidently mislabeled examples (worst first)", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(cfg["paths"]["gallery_image"]), exist_ok=True)
    fig.savefig(cfg["paths"]["gallery_image"], dpi=150, bbox_inches="tight")
    print(f"[gallery] saved -> {cfg['paths']['gallery_image']}")


if __name__ == "__main__":
    main()
