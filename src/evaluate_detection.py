"""
evaluate_detection.py

This is the step that makes the project a real validation instead of "I found
some suspicious examples, trust me." CIFAR-10N shipped with the ORIGINAL clean
labels for the same images, so we know -- with certainty, not a guess -- exactly
which of our `noisy` labels are actually wrong: wherever noisy[i] != clean[i].

We treat that as ground truth and score both detectors against it like a
standard binary classification problem (positive class = "this label is
actually wrong"):
  precision = of the examples we flagged, what fraction were really mislabeled?
  recall    = of the examples that were really mislabeled, what fraction did we catch?

A detector that flags everything gets recall=1.0 but terrible precision.
A detector that flags nothing gets precision=undefined but recall=0. Neither
is useful on its own -- report both, plus F1 as the single-number summary.
"""
import json
import os

import numpy as np
import yaml


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def precision_recall_f1(flagged_idx, is_actually_wrong):
    n = len(is_actually_wrong)
    flagged_mask = np.zeros(n, dtype=bool)
    flagged_mask[flagged_idx] = True

    tp = int(np.sum(flagged_mask & is_actually_wrong))
    fp = int(np.sum(flagged_mask & ~is_actually_wrong))
    fn = int(np.sum(~flagged_mask & is_actually_wrong))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def audit_sample(flagged_idx, noisy, clean, pred_probs, class_names, n=15, seed=0):
    """Pull a random sample of flagged examples for a manual eyeball check --
    this is the piece that separates 'ran a function, got a number' from
    'actually looked at what the pipeline is doing'. Print noisy label vs
    model's top prediction vs the real clean label for each."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(flagged_idx, size=min(n, len(flagged_idx)), replace=False)
    rows = []
    for i in sample:
        pred = int(pred_probs[i].argmax())
        rows.append({
            "index": int(i),
            "noisy_label": class_names[noisy[i]],
            "model_prediction": class_names[pred],
            "true_clean_label": class_names[clean[i]],
            "confident_learning_was_right": bool(noisy[i] != clean[i]),
        })
    return rows


def main():
    cfg = load_config()
    root = cfg["data"]["root"]
    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]

    noisy = np.load(os.path.join(root, "noisy.npy"))
    clean = np.load(os.path.join(root, "clean.npy"))
    pred_probs = np.load(cfg["paths"]["pred_probs"])
    cl_flagged = np.load(cfg["paths"]["flagged_cleanlab"])
    hl_flagged = np.load(cfg["paths"]["flagged_baseline"])

    is_actually_wrong = noisy != clean
    print(f"[evaluate] true label-error rate in this subset: {is_actually_wrong.mean():.2%} "
          f"({is_actually_wrong.sum()} / {len(noisy)} examples)")

    cl_scores = precision_recall_f1(cl_flagged, is_actually_wrong)
    hl_scores = precision_recall_f1(hl_flagged, is_actually_wrong)

    print("\n[evaluate] confident learning (cleanlab):")
    print(f"    precision={cl_scores['precision']:.3f}  recall={cl_scores['recall']:.3f}  f1={cl_scores['f1']:.3f}")
    print("[evaluate] high-loss baseline:")
    print(f"    precision={hl_scores['precision']:.3f}  recall={hl_scores['recall']:.3f}  f1={hl_scores['f1']:.3f}")

    audit_rows = audit_sample(cl_flagged, noisy, clean, pred_probs, class_names)
    n_correct_in_sample = sum(r["confident_learning_was_right"] for r in audit_rows)
    print(f"\n[evaluate] manual audit of {len(audit_rows)} random cleanlab-flagged examples: "
          f"{n_correct_in_sample}/{len(audit_rows)} were genuinely mislabeled")
    for r in audit_rows:
        flag = "CORRECT FLAG" if r["confident_learning_was_right"] else "false positive"
        print(f"    idx={r['index']:>5}  noisy={r['noisy_label']:<10} "
              f"model_pred={r['model_prediction']:<10} true={r['true_clean_label']:<10}  [{flag}]")

    report = {
        "true_noise_rate": float(is_actually_wrong.mean()),
        "confident_learning": cl_scores,
        "high_loss_baseline": hl_scores,
        "manual_audit_sample": audit_rows,
    }
    with open(cfg["paths"]["detection_report"].replace(".json", "_eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[evaluate] full report -> {cfg['paths']['detection_report'].replace('.json', '_eval.json')}")


if __name__ == "__main__":
    main()
