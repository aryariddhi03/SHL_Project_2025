# Grammar Scoring Engine Project

This project implements a Grammar Scoring Engine for spoken data samples that predicts MOS (Mean Opinion Score) Likert Grammar Scores (0-5) from audio files.

## Project Structure

```
grammar_scoring_project/
├── grammar_scoring_engine.ipynb    # Main Jupyter notebook with complete solution
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── README_GRAMMAR_SCORING.md        # Detailed documentation
├── train.csv                        # Training data (to be added after download)
├── test.csv                         # Test data (to be added after download)
├── audio_files/                     # Directory for .wav audio files
├── outputs/                         # Generated visualizations and plots
└── models/                          # Saved model files
```
##Dataset
https://drive.google.com/drive/folders/1QRLJynsqysHOcQqSrcPr2IJtscPFunWg?usp=sharing

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the competition data from Kaggle and unzip it:
   ```bash
   kaggle competitions download -c shl-intern-hiring-assessment-2025
   unzip shl-intern-hiring-assessment-2025.zip
   ```

3. Organize your data:
   - Put all `.wav` audio files in the `audio_files/` directory.
   - Ensure `train.csv` and `test.csv` are in the project root directory.

4. Run the notebook:
   - Open `grammar_scoring_engine.ipynb` in Jupyter Notebook or JupyterLab and run the cells.
   - The notebook extracts features, trains models, evaluates them, and writes `submission.csv`.

## Features

Comprehensive feature extraction — over 200 audio features (MFCC, spectral, chroma, pitch, tempo, and more).
Ensemble learning that combines Random Forest, Gradient Boosting, and a simple neural network.
Evaluation is reported using RMSE and Pearson correlation (these align with leaderboard metrics).
Useful visualizations are saved automatically (predictions vs actual, residuals, distribution comparisons).
Training RMSE is computed and displayed as part of the required submission information.

## Output

- `submission.csv`: Predictions for test set (filename, label)
- `outputs/`: All generated visualizations
- `models/`: Saved model files for reproducibility

For detailed information, see `README_GRAMMAR_SCORING.md`.

## Final Submission Helpers

Use the lightweight tools to repair audio and create a final submission package:

- `tools/repair_and_rerun.py` — run the WAV header check, re-encode bad files with `ffmpeg`, and re-run the pipeline.
- `tools/prepare_submission.py` — create `submission_package.zip` containing the `submission.csv`, `REPORT.md`, and optionally `models/` and `outputs/`.
- `tools/sanity_check.py` — quick checks to ensure `submission.csv` shape, model artifacts and audio headers are OK.

See `KAGGLE_SUBMISSION.md` for concise, Kaggle-focused submission instructions and recommended packaging steps.

Follow `SETUP_INSTRUCTIONS.md` for detailed commands.
