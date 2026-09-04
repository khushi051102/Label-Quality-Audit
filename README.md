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
original clean labels alongside the noisy ones. Every claim below is checked
against that ground truth, not eyeballed.

## Why this exists

The standard ML-interview question "how would you debug an underperforming
model?" has a senior-vs-junior tell: junior candidates reach for the
architecture or hyperparameters; senior candidates check the data first. This
project is that instinct, built out -- including the parts where the obvious
hypothesis turned out to be wrong (see [Results](#results) below).

## Pipeline

```
prepare_data.py        -> download CIFAR-10 images + CIFAR-10N human labels, build a subset
train_baseline.py      -> k-fold CV with early stopping, produces honest OUT-OF-SAMPLE predicted probabilities
detect_label_issues.py -> confident learning (cleanlab) + a high-loss baseline, for comparison
evaluate_detection.py  -> precision/recall of both methods against CIFAR-10N's real clean labels
visualize_gallery.py   -> image grid of the worst mislabeled examples
clean_and_retrain.py   -> clean flagged examples (remove or relabel), retrain, before/after test accuracy
```

Run everything: `bash run_all.sh` (Colab GPU runtime recommended -- see
[Setup](#setup)). Every hyperparameter lives in `config.yaml`, nothing is
hardcoded inside the scripts.

## Results

10,000-image subset of CIFAR-10, `worse_label` noise set (CIFAR-10N's
noisiest human-annotation variant), true noise rate confirmed at **40.46%**
(4,046 / 10,000 examples).

**Detection quality**, scored against CIFAR-10N's real clean labels:

| Method               | Flagged | Precision | Recall | F1    |
|----------------------|---------|-----------|--------|-------|
| Confident learning    | 4,581 (45.8%) | 0.598 | 0.677 | 0.635 |
| High-loss baseline    | 4,581 (45.8%) | 0.618 | 0.699 | 0.656 |

Methods agree on 78.8% of flagged examples (3,611 / 4,581). Evaluating both
against ground truth on the 21.2% they disagree on shows the naive baseline
is *slightly more* correct there, not less.

**Manual audit** of 15 randomly sampled cleanlab-flagged examples: 9/15 were
genuinely mislabeled on inspection (full given/predicted/true breakdown in
`outputs/detection_report_eval.json`).

**Before / after cleaning**, on the real, untouched CIFAR-10 test set, with
both models seeded to identical initial weights so the delta reflects the
label cleaning itself and not random initialization luck:

| Strategy | Train set size | Test accuracy (before) | Test accuracy (after) | Delta |
|---|---|---|---|---|
| `remove` (drop flagged examples) | 9,000 → 5,419 | 0.5251 | 0.5305 | **+1.0%** |
| `relabel` (auto-correct flagged examples) | 9,000 → 9,000 | 0.5258 | 0.5004 | **-4.8%** |

**Gallery** of the most confidently mislabeled examples: `outputs/mislabeled_gallery.png`

## Two findings that mattered more than any single number

**1. Confident learning underperformed a naive baseline at this noise level.**
Going in, the expectation was that confident learning would clearly beat
"sort examples by loss, flag the worst ones." It didn't -- the high-loss
baseline won on precision, recall, and F1, and held that lead across three
different training regimes tried along the way (underfit, overfit, and
properly early-stopped). That consistency across training setups rules out a
training artifact as the explanation -- it's a real property of this dataset
at this noise level.

The likely reason: confident learning's guarantees rely on each class's noisy
label staying the single most common label for that class -- i.e. per-class
noise under roughly 50%. At an *overall* rate of 40%, some individual class
pairs (CIFAR-10N's `worse_label` set is known to concentrate errors on
visually similar pairs like cat/dog) plausibly exceed that locally, degrading
the per-class calibration confident learning depends on -- while the simpler
baseline never relied on that assumption and has nothing to lose. **This
mechanism is a hypothesis, not confirmed** -- the direct test is rerunning
with `noise_type: aggre_label` (~9% noise) and checking whether confident
learning pulls ahead there. Documented as follow-up work below.

**2. Detector precision determines whether "cleaning" helps or hurts --
removing beat relabeling, and relabeling actively hurt.**
With 0.598 precision, roughly 40% of flagged examples were actually correctly
labeled to begin with. `relabel` overwrites *every* flagged label with the
model's own guess, no exceptions -- so it fixed the genuine errors but also
overwrote ~40% of already-correct labels with the model's guess, and that
damage outweighed the benefit (-4.8% net). `remove` simply drops flagged
examples instead of touching their labels -- it lost 45% of the training set,
and *still* came out ahead (+1.0%), because leaving mislabeled examples in
was hurting the raw-label baseline more than losing that much data hurt.
Practical takeaway: **at moderate detector precision, prefer removing
flagged examples over auto-relabeling them** -- auto-correction is only safe
once precision is high enough that the false positives it also touches are
rare.

## Why out-of-sample predicted probabilities are non-negotiable

Confident learning needs predictions from a model that never saw the label
it's judging -- otherwise a memorized wrong label looks "confidently
correct." `train_baseline.py` uses k-fold CV for exactly this reason.

This mattered in practice, not just in theory: an early version of this
pipeline trained each fold for a fixed 25 epochs, and detection quality got
*worse*, not better, despite training loss dropping much lower (2.0 -> 0.6).
Held-out accuracy also dropped over the same change (0.36 -> 0.29). That
combination -- lower training loss, worse held-out performance -- is
overfitting: with only 7,500 images per fold, 25 epochs was enough for the
CNN to start memorizing individual training images, including their wrong
labels, which made its predicted probabilities less honest, not more. Fixed
by switching to early stopping: each fold carves off an internal validation
slice, trains until that slice's loss stops improving for 4 epochs, then
rolls back to its best epoch rather than whatever epoch training happened to
stop at. Folds converged anywhere from epoch 8 to 14 -- confirming a single
fixed epoch count would have been wrong for at least some folds no matter
what number was picked.

A second, smaller fix in the same spirit: `SmallCNN`'s weight initialization
wasn't seeded in an earlier version of `clean_and_retrain.py`, so the
"before" and "after" runs started from different random weights -- an
initial before/after delta of +7.5% turned out to be mostly initialization
noise, and vanished (in fact reversed, for `relabel`) once both runs were
seeded identically. Worth calling out because it's an easy mistake to miss:
a before/after comparison is only trustworthy if the only thing that changed
between the two runs is the thing you're actually testing.

## Why confident learning over just "flag high-loss examples" (in principle)

The naive baseline can't tell apart two situations that both produce high
loss -- the label is genuinely **wrong**, versus the label is right but the
image is just **hard** (blurry, occluded, atypical pose) -- while confident
learning requires the model to be *confidently predicting a specific
different class*, calibrated **per class** since some classes are inherently
harder than others. That theoretical advantage is real, but as the results
above show, it isn't automatic -- it depends on noise levels staying within
the assumptions the method relies on.

## Setup

```bash
pip install -r requirements.txt
bash run_all.sh
```

CPU-only laptops will find the CNN training steps slow; a free Colab T4 GPU
runtime handles the full 10k-image, 4-fold CV pipeline comfortably. All
hyperparameters (subset size, folds, early-stopping patience, which CIFAR-10N
noise level to use, remove vs. relabel) are in `config.yaml`.

## Honest limitations / follow-up work

- The "confident learning loses to the naive baseline at 40% noise" finding
  is based on one noise level and one dataset. Rerunning with
  `noise_type: aggre_label` (~9% noise) would directly test the leading
  hypothesis (that confident learning's edge depends on per-class noise
  staying under ~50%) and either strengthen or overturn the finding above --
  not yet run.
- A small CNN (3 conv blocks) was used deliberately to keep iteration fast;
  a stronger base classifier would likely shift both methods' precision/recall
  and possibly the gap between them.
- The retrain comparison only tests the fixed detection threshold cleanlab's
  defaults produce. Sweeping `frac_noise` in `config.yaml` would trade
  precision for recall differently and could change which strategy
  (remove/relabel) comes out ahead.
- This is a smaller build than a from-scratch modeling project in terms of
  raw engineering surface area -- cleanlab does the heavy lifting of
  confident learning itself. The actual effort here went into the
  out-of-sample CV setup, early stopping, seeding the before/after
  comparison correctly, the baseline comparison, and validating every claim
  against real ground truth rather than reporting a single number.
