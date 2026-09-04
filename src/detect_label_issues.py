"""
detect_label_issues.py

Flags likely-mislabeled examples using TWO methods, so the writeup can show a
real comparison instead of just calling cleanlab and reporting a number:

1. Confident learning (cleanlab.filter.find_label_issues)
   Estimates, per class pair (i, j), how often examples truly of class i get
   confidently predicted as class j by the out-of-sample model -- this builds
   a full confusion/noise-transition estimate, then flags examples whose given
   label is inconsistent with that estimated noise pattern. It uses
   PER-CLASS adaptive thresholds (not one global cutoff), which matters
   because some classes (e.g. "cat") are just harder than others (e.g.
   "truck") and a single global confidence threshold would unfairly flag
   more examples from the hard classes regardless of whether they're
   mislabeled.

2. High-loss baseline ("flag the examples the model is most confidently wrong
   about", i.e. highest cross-entropy loss on the GIVEN label)
   This is the naive thing most people try first. It's simpler, but it
   conflates two very different situations that confident learning tells
   apart: (a) the label is wrong, vs (b) the label is right but the image is
   just genuinely hard/ambiguous (blurry, occluded, atypical pose). Both get
   high loss under the given label; confident learning only flags a case when
   the model is ALSO confidently predicting a specific different class.

We flag the same COUNT of examples under both methods (matched to whatever
confident learning selects) so the precision/recall comparison in
evaluate_detection.py isn't skewed by one method just flagging more examples.
"""
import json
import os

import numpy as np
import yaml
from cleanlab.filter import find_label_issues


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def high_loss_baseline(pred_probs, labels, k):
    """Flag the k examples with the highest cross-entropy loss on their given
    label -- i.e. the model is most surprised by / most confident against the
    label it was given. No per-class calibration, no confusion-matrix
    estimation: just "sort by how wrong the model thinks this is"."""
    eps = 1e-12
    given_label_probs = pred_probs[np.arange(len(labels)), labels]
    loss = -np.log(given_label_probs + eps)
    flagged_idx = np.argsort(loss)[::-1][:k]  # highest loss first
    return np.sort(flagged_idx)


def main():
    cfg = load_config()
    root = cfg["data"]["root"]

    noisy = np.load(os.path.join(root, "noisy.npy"))
    pred_probs = np.load(cfg["paths"]["pred_probs"])

    print("[detect] running cleanlab confident learning ...")
    cl_flagged = find_label_issues(
        labels=noisy,
        pred_probs=pred_probs,
        return_indices_ranked_by="self_confidence",  # most-likely-wrong first
        frac_noise=cfg["detection"]["cleanlab_frac_noise"],
    )
    print(f"[detect] cleanlab flagged {len(cl_flagged)} / {len(noisy)} examples "
          f"({len(cl_flagged) / len(noisy):.1%})")

    k = len(cl_flagged)
    print(f"[detect] running high-loss baseline, matched to k={k} ...")
    hl_flagged = high_loss_baseline(pred_probs, noisy, k)

    os.makedirs(os.path.dirname(cfg["paths"]["flagged_cleanlab"]), exist_ok=True)
    np.save(cfg["paths"]["flagged_cleanlab"], cl_flagged)
    np.save(cfg["paths"]["flagged_baseline"], hl_flagged)

    overlap = len(set(cl_flagged.tolist()) & set(hl_flagged.tolist()))
    print(f"[detect] overlap between the two methods: {overlap}/{k} "
          f"({overlap / k:.1%}) -- the disagreement is the interesting part, "
          "look at evaluate_detection.py for which method is actually right more often")

    summary = {
        "n_total": int(len(noisy)),
        "n_flagged_cleanlab": int(len(cl_flagged)),
        "n_flagged_high_loss": int(len(hl_flagged)),
        "overlap_count": int(overlap),
        "overlap_frac": float(overlap / k),
    }
    with open(cfg["paths"]["detection_report"], "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[detect] summary -> {cfg['paths']['detection_report']}")


if __name__ == "__main__":
    main()
