#!/usr/bin/env bash
# Run the full pipeline end to end. Intended for a Colab GPU runtime --
# on CPU this will still work but the CNN training steps will be slow.
set -e
mkdir -p outputs
cd src
python prepare_data.py
python train_baseline.py
python detect_label_issues.py
python evaluate_detection.py
python visualize_gallery.py
python clean_and_retrain.py
cd ..
echo "Done. See outputs/ for all reports and the mislabeled-examples gallery."
