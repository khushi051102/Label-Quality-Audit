# Label Quality Audit: Detecting Errors in Human-Annotated Data

**Question:** if reviewers can check only a limited number of records, which method finds the most label errors, and does cleaning improve the model?

The data is [CIFAR-10N](https://github.com/UCSC-REAL/cifar-10-100n): CIFAR-10 images relabelled by human annotators, with the original labels available as ground truth.

## Key findings

- **Small review budget:** ranking by high loss reached 61–97% precision in the top 250 records, against 33–87% for Cleanlab's normalized-margin score.
- **At a fixed cutoff:** confident learning and the high-loss baseline performed almost the same.
- **Cleaning:** targeted removal beat random removal by 2–4 accuracy points on average, but did not reliably beat no cleaning.
- **Automatic relabelling** lowered average accuracy at every noise level.

**Recommendation:** when review time is limited, rank records by high loss and have a person check them. Do not relabel automatically.

![Review budget curve](results/budget_curve.png)

## Experiment design

- 10,000-image subset of the CIFAR-10 training set
- 3 noise levels: `aggre_label` (9%), `random_label1` (17%), `worse_label` (40%)
- 5 training seeds per noise level (the image subset stays fixed)
- 4-fold cross-validation with early stopping, so each record is scored by a model that did not train on it
- Clean labels are used only for evaluation and error analysis

## Results

### Detection at each method's cutoff (F1, mean ± std over 5 seeds)

Both methods flag the same number of records, chosen by cleanlab's estimate.

| Noise level | Confident learning | High-loss baseline |
|---|---|---|
| 9% | 0.304 ± 0.014 | 0.307 ± 0.017 |
| 17% | 0.470 ± 0.013 | 0.481 ± 0.011 |
| 40% | 0.645 ± 0.008 | 0.644 ± 0.016 |

The baseline was ahead in all 5 seeds at 17% noise, by about 0.01. The other two levels had mixed results.

### Precision in the top 250 records

| Noise level | High loss | Normalized margin | Random (approx.) |
|---|---|---|---|
| 9% | 0.61 | 0.33 | 0.09 |
| 17% | 0.88 | 0.67 | 0.17 |
| 40% | 0.97 | 0.87 | 0.40 |

cleanlab's default self-confidence score orders records the same way as the high-loss score, so the comparison above uses normalized margin.

### Where the errors are

Truck/automobile and cat/dog confusions make up about 25% of label errors at every noise level.

### Test accuracy after cleaning (mean over 5 seeds)

| Noise level | No cleaning | Remove flagged | Remove random | Relabel flagged |
|---|---|---|---|---|
| 9% | 59.1% | 59.4% | 57.1% | 53.7% |
| 17% | 57.3% | 56.8% | 53.0% | 55.4% |
| 40% | 54.1% | 51.5% | 47.2% | 50.5% |

Records were ranked by high loss, and the number removed or relabelled equals the number cleanlab flagged. Accuracy is measured on the official CIFAR-10 test set.

A likely reason removal does not help is that many correct records are removed along with the wrong ones. This has not been tested.

## Lessons from building it

- **Training longer hurt detection.** A fixed 25 epochs let the CNN memorise wrong labels, so early stopping was added.
- **One run was misleading.** A single run suggested the baseline clearly beat confident learning at 40% noise, and that removal improved accuracy. Neither held across 5 seeds.

## Repository

```
src/        data preparation, training, detection, evaluation, retraining
results/    results.csv, precision_at_k.csv, retrain.csv, budget_curve.png
config.yaml settings for a single run
```

## Running it

```bash
pip install -r requirements.txt
bash run_all.sh
```

This runs one noise level and one seed, as set in `config.yaml`. The multi-seed comparisons were run as separate experiments in Google Colab. A GPU is recommended.

## Limitations

- One image dataset and one small CNN, with low overall accuracy.
- Seeds vary training and fold assignment only, not the 10,000 images.
- Only one removal size was tested per run.
