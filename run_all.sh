#!/usr/bin/env bash
# Run the full pipeline end to end. Intended for a Colab GPU runtime --
# on CPU this will still work but the CNN training steps will be slow.
set -e
mkdir -p outputs
python src/prepare_data.py
python src/train_baseline.py
python src/detect_label_issues.py
python src/evaluate_detection.py
python src/visualize_gallery.py
python src/clean_and_retrain.py
echo "Done. See outputs/ for all reports and the mislabeled-examples gallery."
