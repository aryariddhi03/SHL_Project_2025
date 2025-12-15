"""Sanity checks to validate repo readiness for final submission.

Checks performed:
- All audio files pass WAV header check.
- `submission.csv` exists and has expected number of rows (header + test rows from `test.csv`).
- Models directory exists with expected artifacts.
- `outputs/reencode_log.txt` exists when repairs have been made.

Usage:
  python tools/sanity_check.py
"""
from pathlib import Path
import sys
import csv

ROOT = Path(__file__).resolve().parent.parent


def check_audio_headers():
    import subprocess
    print('Running WAV header check (tools/check_audio_format.py) ...')
    try:
        subprocess.run(['python', 'tools/check_audio_format.py', '--limit', '1000', '--out', 'outputs/bad_audio_files.txt'], check=True)
    except subprocess.CalledProcessError:
        print('WARN: check_audio_format.py exited with error; check output for details')

    bad = ROOT.joinpath('outputs', 'bad_audio_files.txt')
    if bad.exists() and bad.stat().st_size == 0:
        print('OK: No bad audio files.')
    elif bad.exists():
        print('WARN: There are bad audio files listed in outputs/bad_audio_files.txt')
    else:
        print('WARN: outputs/bad_audio_files.txt not found')


def check_submission_shape():
    sub = ROOT / 'submission.csv'
    if not sub.exists():
        print('ERROR: submission.csv not found')
        return False
    # Count rows
    with sub.open('r', encoding='utf-8') as f:
        reader = csv.reader(f)
        rows = list(reader)
    nrows = len(rows) - 1
    test = [p for p in (ROOT / 'test.csv').read_text().splitlines() if p.strip()]
    expected = len(test) - 1
    if nrows == expected:
        print(f'OK: submission.csv has {nrows} rows as expected')
    else:
        print(f'WARN: submission.csv has {nrows} rows; expected {expected}')


def check_models():
    models = ROOT / 'models'
    ok = True
    if not models.exists():
        print('WARN: models/ directory not found')
        return False
    missing = []
    for m in ['rf_model.pkl', 'gbm_model.pkl', 'nn_model.pth', 'scaler.pkl']:
        if not (models / m).exists():
            missing.append(m)
            ok = False
    if ok:
        print('OK: model artifacts present')
    else:
        print('WARN: Missing model artifacts:', ', '.join(missing))
    return ok


def check_models_best_only():
    models = ROOT / 'models'
    ok = True
    if not models.exists():
        print('WARN: models/ directory not found')
        return False
    # Expect at least one *_best_improved.pkl and a scaler file
    bests = list(models.glob('*_best_improved.pkl'))
    scalers = list(models.glob('scaler*.pkl'))
    if not bests:
        print('WARN: No *_best_improved.pkl artifacts found in models/')
        ok = False
    if not scalers:
        print('WARN: No scaler*.pkl artifacts found in models/')
        ok = False
    if ok:
        print('OK: best model artifacts present')
    return ok


if __name__ == '__main__':
    ok = True
    check_audio_headers()
    check_submission_shape()
    # By default check legacy model names; allow overriding via CLI
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--expect-only-best', action='store_true', help='Expect only best-improved model artifacts (Kaggle submission style)')
    args, _ = parser.parse_known_args()
    if args.expect_only_best:
        ok &= check_models_best_only()
    else:
        ok &= check_models()
    if not ok:
        print('\nOne or more checks failed. See messages above.')
        sys.exit(2)
    print('\nAll sanity checks passed.')
    sys.exit(0)
