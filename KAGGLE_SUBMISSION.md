Kaggle Submission Guide

This repository contains a full pipeline for the grammar-scoring task. The following steps produce a Kaggle-ready submission package containing `submission.csv` and the minimal model artifacts needed to reproduce predictions.

Recommended workflow

1. Run the full pipeline to extract features and (re)train models:

```bash
python run_pipeline.py
```

2. Optionally run model improvements/tuning (this will generate `_best_improved.pkl` artifacts and a `submission.csv`):

```bash
python tools/improve_models.py
```

3. Run sanity checks (this script has an option to expect only-best model artifacts):

```bash
python tools/sanity_check.py --expect-only-best
```

4. Create a Kaggle-ready package (by default it includes only best-performing models):

```bash
python tools/make_release.py
# or to archive non-best models into models/archive/ as part of release:
python tools/make_release.py --prune-nonbest
```

5. The package `submission_package.zip` is created in the repository root. You can unzip and inspect it to ensure `submission.csv` and `models/` contain only the relevant files.

Notes

- `tools/prepare_submission.py --only-best` will include only files matching `*_best_improved.pkl` and `scaler*.pkl` into `submission_package.zip`.
- `--prune-nonbest` (used from `make_release.py`) moves non-best model files to `models/archive/` rather than deleting them.
- `tools/cleanup_for_kaggle.py` will archive large data directories (e.g., `audio_files`, `dataset`) into `archive/data_archive.zip` and remove the originals. Run with `--dry-run` to preview.
- If you need to recreate `submission.csv`, run `tools/improve_models.py` or `run_pipeline.py` and ensure `submission.csv` is present in the repository root before packaging.
