Grammar Scoring Engine - Final Submission Report

This repository contains a grammar scoring engine for scoring spoken audio samples (score range 0..5).

What's included:
- Notebook: `grammar_scoring_engine.ipynb` with training and evaluation pipeline.
- Pipeline: `run_pipeline.py` to run the full pipeline non-interactively.
- Tools: `tools/` contains diagnostics and repair scripts (check_audio_format.py, reencode_bad_audio.py, repair_and_rerun.py, install_ffmpeg_portable.py, smoke_extract.py).
- Models and outputs: `models/` and `outputs/` store saved models, logs, and outputs (not tracked by `.gitignore` for reproducibility unless otherwise noted).
- Data: `train.csv`, `test.csv` and the audio files under `audio_files/`.

Summary of repairs and validation:
- Some original audio files had invalid WAV headers and failed standard Python audio loaders.
- A portable `ffmpeg.exe` was included in `tools/bin` and used to re-encode corrupted files to canonical WAV (16kHz mono PCM16), with original backups saved as `<file>.wav.bak`.
- After the repair step, the pipeline was re-run and feature extraction validated on all files (409 train / 197 test).

Key metrics (post-repair):
- Training RMSE (ensemble): 0.4504
- Training Pearson: 0.8564
- Validation Ensemble RMSE: 0.8392

How to reproduce the final pipeline run (Windows PowerShell):

1) Optional: Add the `tools/bin` directory to your PATH for convenience:

```powershell
$env:PATH += ';' + (Resolve-Path .\tools\bin)
```

2) Run the repair-and-rerun script (this will automatically check audio headers, re-encode bad files, and re-run the pipeline):

```powershell
python tools/repair_and_rerun.py
```

3) Or run the pipeline directly:

```powershell
python run_pipeline.py
```

4) After successful run, `submission.csv` will be in the repo root and models will be in the `models/` directory.

Files to check:
- `outputs/reencode_log.txt` — detailed per-file results from the re-encode step.
- `outputs/bad_audio_files.txt` — WAV header scan results.

Notes and recommendations:
- Originals of re-encoded files were backed up with `.bak` — keep them until you're satisfied.
- For reproducibility and reproducible results, run the pipeline using the same Python environment as listed in `requirements.txt`.
- If you want to tune performance further, we recommend cross-validation, systematic hyperparameter tuning, and exploring alternative input features or data augmentation.

Contact:
- If you want any additional report items, plots, or packaging (tarball / zip file for submission), let me know and I'll add them.
