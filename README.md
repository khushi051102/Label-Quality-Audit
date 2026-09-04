# Label Quality Audit: Confident Learning on CIFAR-10N

Most ML projects ask "how do I make the model more accurate?" This one asks a
question underneath that: **is the training data itself trustworthy?** Public
benchmark datasets (and every real-world dataset, worse) contain mislabeled
examples. Confident learning (via the [cleanlab](https://github.com/cleanlab/cleanlab)
library) finds them systematically, without needing a second dataset or a
second human pass.

This project builds a full detect → validate → clean → retrain pipeline, and
validates it against a dataset where the *actual* label errors are known --
[CIFAR-10N](https://github.com/UCSC-REAL/cifar-10-100n), which re-annotated
CIFAR-10 through real Amazon Mechanical Turk workers and published the
original clean labels alongside the noisy ones. That means every claim below
is checked against ground truth, not eyeballed.

## Why this exists

The standard ML-interview question "how would you debug an underperforming
model?" has a senior-vs-junior tell: junior candidates reach for the
architecture or hyperparameters; senior candidates check the data first. This
project is that instinct, built out.

## Pipeline

```
prepare_data.py        -> download CIFAR-10 images + CIFAR-10N human labels, build a subset
train_baseline.py      -> k-fold CV, produces honest OUT-OF-SAMPLE predicted probabilities
detect_label_issues.py -> confident learning (cleanlab) + a high-loss baseline, for comparison
evaluate_detection.py  -> precision/recall of both methods against CIFAR-10N's real clean labels
visualize_gallery.py   -> image grid of the worst mislabeled examples
clean_and_retrain.py   -> remove/relabel flagged examples, retrain, before/after test accuracy
```

Run everything: `bash run_all.sh` (Colab GPU runtime recommended -- see
[Setup](#setup)).

## Why confident learning over just "flag high-loss examples"

The naive baseline everyone tries first: sort examples by cross-entropy loss
on their given label, flag the worst ones. The problem is it can't tell apart
two very different situations that both produce high loss:

- the label is genuinely **wrong**
- the label is right but the image is just **hard** (blurry, occluded, an
  atypical pose)

Confident learning tells them apart by requiring the model to be *confidently
predicting a specific different class* -- not just unconfident about the
given one -- and it calibrates that confidence threshold **per class**,
because some classes (e.g. "cat" vs "dog") are inherently harder than others
(e.g. "truck"), and a single global threshold would unfairly flag more of the
hard classes regardless of whether they're actually mislabeled.

This project runs both methods side by side and validates each against known
ground truth, rather than just asserting confident learning is better.

## Results

*(fill in after running `run_all.sh` -- numbers below are placeholders showing
the shape of the writeup)*

**Detection quality** (10,000-image subset, `worse_label` noise, true noise
rate ≈ XX%):

| Method               | Precision | Recall | F1    |
|----------------------|-----------|--------|-------|
| Confident learning    | 0.XX      | 0.XX   | 0.XX  |
| High-loss baseline    | 0.XX      | 0.XX   | 0.XX  |

**Before / after cleaning** (test accuracy on the real, untouched CIFAR-10
test set):

| | Test accuracy |
|---|---|
| Trained on raw (noisy) labels | 0.XXX |
| Trained after removing flagged examples | 0.XXX |
| **Delta** | **+0.0XX** |

**Manual audit**: of 15 randomly sampled cleanlab-flagged examples, XX were
genuinely mislabeled on inspection (see console output of
`evaluate_detection.py` for the full table with given/predicted/true labels).

**Gallery** of the most confidently mislabeled examples: `outputs/mislabeled_gallery.png`

## Setup

```bash
pip install -r requirements.txt
bash run_all.sh
```

Runs on CPU but is slow; a free Colab T4 GPU runtime handles the full 10k-image,
4-fold CV pipeline comfortably. All hyperparameters (subset size, folds,
epochs, which CIFAR-10N noise level to use) are in `config.yaml`.

## Design decisions worth knowing about

- **Out-of-sample predicted probabilities are non-negotiable.** Confident
  learning needs predictions from a model that never saw the label it's
  judging -- otherwise a memorized wrong label looks "confidently correct."
  `train_baseline.py` uses k-fold CV specifically for this; see its docstring.
- **Real noise, not synthetic.** CIFAR-10N's noise comes from real human
  annotators, not uniform random label flips, which is what a synthetic-noise
  project would test against. Real annotation errors correlate with genuinely
  ambiguous images -- a much harder and more realistic detection problem.
- **A held-out, untouched test set for the before/after comparison.** The
  real CIFAR-10 test set was never touched by CIFAR-10N, so the retrain
  accuracy delta isn't circular -- it's not measured against labels the
  project just finished arguing about.

## Honest limitations

- This is a smaller build than a from-scratch modeling project -- cleanlab
  does the heavy lifting of confident learning itself; the actual engineering
  effort here is in the out-of-sample CV setup, the baseline comparison, and
  validating against real ground truth rather than just calling
  `find_label_issues()` once.
- The `remove` retrain strategy discards flagged examples entirely; `relabel`
  (also implemented, toggle in `config.yaml`) keeps them but trusts the
  model's own top prediction, which is circular if the model is
  systematically biased on those examples. Worth trying both and comparing.
- Precision/recall numbers depend on which CIFAR-10N noise level is used
  (`aggre_label` ≈ 9% noise vs `worse_label` ≈ 40%) -- the noisier setting is
  more interesting to clean but also a harder detection problem; both are
  worth reporting if there's room.
