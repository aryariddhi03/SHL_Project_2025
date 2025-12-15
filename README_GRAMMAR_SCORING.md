# Grammar Scoring Engine

This project implements a Grammar Scoring Engine for spoken data samples that predicts MOS (Mean Opinion Score) Likert Grammar Scores (0-5) from audio files.

## Project Structure

```
.
├── grammar_scoring_engine.ipynb    # Main Jupyter notebook with complete solution
├── requirements.txt                 # Python dependencies
├── train.csv                        # Training data (filename, label)
├── test.csv                         # Test data (filename)
├── audio_files/                     # Directory containing .wav audio files
├── outputs/                         # Generated visualizations and plots
├── models/                          # Saved model files
└── submission.csv                   # Final predictions for test set
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the dataset and unzip it:
   ```bash
   kaggle competitions download -c shl-intern-hiring-assessment-2025
   unzip shl-intern-hiring-assessment-2025.zip
   ```

3. Organize the files:
   - Put `.wav` audio files inside `audio_files/`.
   - Make sure `train.csv` and `test.csv` are in the repository root.

## Usage

1. Open `grammar_scoring_engine.ipynb` in Jupyter Notebook or JupyterLab.
2. If necessary, update the `CONFIG` dictionary (paths and basic parameters).
3. Run the notebook; it will load the data, extract audio features, train models (ensemble and neural net), evaluate performance, save visualizations, and write `submission.csv`.

## Features

### Audio feature extraction
- MFCC (Mel-frequency cepstral coefficients) and related statistics.
- Mel-spectrogram features and spectral statistics such as centroid, rolloff, and bandwidth.
- Chroma features that capture pitch class information.
- Tempo and rhythm information via beat tracking.
- Pitch estimations and basic pitch statistics.
- Energy measures including RMS and silence ratio.

### Models
- Random Forest (tree-based ensemble).
- Gradient Boosting (sequential boosting algorithm).
- A simple feedforward neural network (batch normalization and dropout where applicable).

### Evaluation metrics
- RMSE (root mean squared error) for absolute error assessment.
- Pearson correlation to measure linear agreement between predictions and targets.
- MAE (mean absolute error) as an additional reference.

## Output Files

The main outputs are:
- `submission.csv` containing test predictions.
- Saved plots in `outputs/` (validation and training predictions, distributions, training history).
- Trained model artifacts in `models/` for reproducibility.

## Notes

Notes:
- The notebook includes inline documentation and commentary to explain the steps.
- Training RMSE is computed and printed; include this in your final submission materials.
- Visualizations and model artifacts are saved automatically so you can inspect or reuse them.

## Requirements

- Python 3.7+
- CUDA-capable GPU (optional, for faster neural network training)
- Sufficient RAM for loading audio files (recommended: 8GB+)
