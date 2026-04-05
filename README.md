# House Recognition SuperAI

Binary image classification project for predicting whether an image contains a house.

## Contents

- `train_house.py`: training script
- `scripts/prepare_data.py`: dataset inspection and manifest preparation
- `train.csv` and `sample_submission.csv`: Kaggle metadata files
- `README_data_prep.md`: data preparation summary

## Data prep

```powershell
python scripts/prepare_data.py
```

This creates the manifests under `prepared/` and normalizes image paths for training.

## Training

```powershell
python train_house.py
```

The training script expects the prepared manifests in `prepared/`.
