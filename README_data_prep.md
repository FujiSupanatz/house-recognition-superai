# House Recognition Data Prep

Run the data preparation step with:

```powershell
python scripts/prepare_data.py
```

This creates a `prepared/` folder with:

- `all_train_manifest.csv`: all labeled rows with fold assignments
- `train_manifest.csv`: training rows with stratified folds and normalized image paths
- `valid_manifest.csv`: fold `0` validation rows
- `test_manifest.csv`: test rows aligned with `sample_submission.csv`
- `submission_template.csv`: copy of the Kaggle submission template
- `dataset_report.json`: dataset summary and quality checks
- `prepared/normalized/train/` and `prepared/normalized/test/`: training-ready image tree

Key findings from this dataset:

- `2953` labeled training images
- `1550` test images
- Class balance is close to even
- Test images are `640x640`
- Train images contain `2657` JPEGs at `640x640` and `296` PNGs at `1920x925`
- `296` training files contain PNG data but are named `.jpg`
- All mislabeled files come from the `MrtSutthisan` subset

Use `prepared_path` from the manifests for training. Those paths point to the normalized image tree, so your loader does not need to guess the real file format from the extension.
