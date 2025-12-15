# Setup Instructions for Grammar Scoring Project

## Current Status

The project is fully set up and ready to use once the competition data is downloaded.

## Quick Start Guide

### Option 1: Automatic Download (Recommended)

1. Set up Kaggle API credentials:
   - Go to https://www.kaggle.com/ and sign in.
   - Click your profile picture and open Settings.
   - In the "API" section click "Create New Token" to download `kaggle.json`.
   - Put the `kaggle.json` file in `C:\Users\<YourUsername>\.kaggle\`.

2. Download and organize the data:

   This will:
   - Download the competition data from Kaggle
   - Extract and organize files automatically
   - Move audio files to `audio_files/` directory
   - Place CSV files in the project root

### Option 2: Manual Download

1. Download the data from Kaggle:
   - Visit the competition page and download the data zip from the "Data" tab.

2. Extract and organize the files:

   This will automatically:
   - Find and extract any zip files
   - Move CSV files to project root
   - Move audio files to `audio_files/` directory

## Project Structure

After data is organized, your project should look like:

```
grammar_scoring_project/
├── grammar_scoring_engine.ipynb    # Main notebook
├── train.csv                        # Training data (409 samples)
├── test.csv                         # Test data (197 samples)
├── sample_submission.csv            # Submission format example
├── audio_files/                     # All .wav audio files
│   ├── file1.wav
│   ├── file2.wav
│   └── ...
├── outputs/                         # Generated visualizations
├── models/                          # Saved models
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

## Running the Notebook

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Open the notebook:
   ```bash
   jupyter notebook grammar_scoring_engine.ipynb
   ```

3. Run all cells:
   - The notebook checks for data and will prompt if anything is missing.
   - Once data is available, run the cells in order.

## What the Notebook Does

1. Data loading: loads and explores the training and test data.
2. Feature extraction: pulls 200+ audio features from each file.
3. Model training: fits an ensemble (Random Forest, Gradient Boosting) and a neural network.
4. Evaluation: computes RMSE and Pearson correlation metrics.
5. Visualization: saves plots and charts to `outputs/`.
6. Submission: writes `submission.csv` for the competition.

## Key features

Comprehensive feature extraction (MFCC, spectral, chroma, pitch, tempo, energy features).
Ensemble learning combines multiple models for robust performance.
Evaluation uses RMSE and Pearson correlation to match leaderboard metrics.
Training RMSE is computed and reported as part of the submission requirements.
Visualizations (predictions, residuals, distributions) are saved for review.

## Troubleshooting

### "Kaggle credentials not found"
- Set up Kaggle API credentials as described above
- Or download data manually from Kaggle website

### "train.csv not found"
- Make sure you've downloaded the competition data
- Run `python organize_data.py` to organize files

### "Audio files not found"
- Check that audio files are in `audio_files/` directory
- Verify filenames match those in `train.csv`

### Import errors
- Install dependencies: `pip install -r requirements.txt`
- Make sure you're using Python 3.7+

### Corrupted / unreadable audio files (fix using ffmpeg)

Sometimes audio files may be packaged or encoded in a way that causes Python's `wave` or `librosa` to fail to read them (errors like "file does not start with RIFF id"). To attempt automated repairs:

1. Install ffmpeg and ensure it's on your PATH:
   - Windows: download a build from https://ffmpeg.org/download.html and add `ffmpeg.exe` to your PATH. If you prefer not to add it to your system PATH, this repo includes a pre-downloaded `ffmpeg.exe` in `tools/bin` and scripts will detect it automatically.
## Final packaging and checks

After running the pipeline and verifying `submission.csv`, you can use the provided tools to prepare a final package for submission and run a quick sanity check:

1) Prepare a submission package:

```powershell
python tools/prepare_submission.py
```

2) Run the sanity checks:

```powershell
python tools/sanity_check.py
```

The `prepare_submission.py` script creates `submission_package.zip` containing `submission.csv`, `REPORT.md`, and optionally `models/` and `outputs/`. The `sanity_check.py` script validates audio files and confirms that `submission.csv` matches the `test.csv` shape and model artifacts exist.


2. Run the automated repair wrapper (dry-run first):
   ```powershell
   cd d:\grammar_scoring_project
   python tools\repair_and_rerun.py --dry-run
   ```

3. If the dry-run looks good, run the actual repair:
   ```powershell
   python tools\repair_and_rerun.py
   ```

This will re-encode the listed bad files to canonical WAV (16 kHz, mono, PCM16) and re-run the pipeline. Logs are written to `outputs/reencode_log.txt` and `outputs/bad_audio_files.txt`.

## Next Steps

Once data is downloaded:
1. Run the notebook from start to finish
2. Review the visualizations in `outputs/` directory
3. Check the generated `submission.csv` file
4. Submit to the competition!

For detailed information, see `README_GRAMMAR_SCORING.md`.
