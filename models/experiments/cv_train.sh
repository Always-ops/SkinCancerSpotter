#!/bin/zsh
# 7-fold rotation of the PAD + MILK10k training run (fold 0 = run3_PAD_MILK). Each fold: test = fold k, validation = fold k+1.
# usage: models/experiments/cv_train.sh <data dir>   (missing datasets are downloaded there)
DATA=${1:?usage: cv_train.sh <data dir>}
HERE=${0:A:h}
for k in 1 2 3 4 5 6; do
  echo "=== fold $k $(date +%H:%M)"
  SKINCANCERSPOTTER_FOLD=$k SKINCANCERSPOTTER_DATA=$DATA SKINCANCERSPOTTER_OUT=$HERE/../results/cv/fold_$k MPLBACKEND=Agg \
    uv run -q --no-project --with torch --with torchvision --with scikit-learn==1.6.1 --with pandas --with pillow --with matplotlib --with joblib \
    python -u $HERE/cv_fold.py 2>&1 | grep -v -i warn | grep -E "epoch 12|balanced_acc|malignant_AUC|O1_|O2_|saved|Error|error"
done
echo "=== done $(date +%H:%M)"
