"""Quick smoke test for audio feature extraction (small subset).
This script loads a few files from `train.csv` and extracts a small set of features
to verify the feature extraction pipeline and filename handling (with/without .wav).
"""
import os
import sys
import pandas as pd
import numpy as np
import librosa


def extract_basic_features(audio_path, sr=16000, n_mfcc=13):
    y, sr = librosa.load(audio_path, sr=sr, duration=10)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return {
        'mfcc_mean': np.mean(mfccs, axis=1),
        'duration': len(y) / sr
    }


def main():
    if not os.path.exists('train.csv'):
        print('train.csv not found in project root. Exiting.')
        sys.exit(1)

    train = pd.read_csv('train.csv')
    sample = train['filename'].values[:5]
    audio_dir = 'audio_files'

    for fname in sample:
        # Try both with and without .wav
        candidates = [fname, f"{fname}.wav"]
        found = False
        for c in candidates:
            path = os.path.join(audio_dir, c)
            if os.path.exists(path):
                feats = extract_basic_features(path)
                print(f"OK: {c} -> duration={feats['duration']:.2f}s, mfcc_mean_shape={feats['mfcc_mean'].shape}")
                found = True
                break
        if not found:
            print(f"MISSING: {fname} (tried: {candidates})")


if __name__ == '__main__':
    main()
"""Quick smoke test for audio feature extraction (small subset).
This script loads a few files from `train.csv` and extracts a small set of features
to verify feature extraction pipeline and filename handling (with/without .wav).
"""
import os
import pandas as pd
import numpy as np
import librosa


def extract_basic_features(audio_path, sr=16000, n_mfcc=13):
    y, sr = librosa.load(audio_path, sr=sr, duration=10)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return {
        'mfcc_mean': np.mean(mfccs, axis=1),
        'duration': len(y) / sr
    }


def main():
    train = pd.read_csv('train.csv')
    sample = train['filename'].values[:5]
    audio_dir = 'audio_files'

    for fname in sample:
        # Test both with and without .wav
        candidates = [fname, f"{fname}.wav"]
        found = False
        for c in candidates:
            path = os.path.join(audio_dir, c)
            if os.path.exists(path):
                feats = extract_basic_features(path)
                print(f"OK: {c} -> duration={feats['duration']:.2f}s, mfcc_mean_shape={feats['mfcc_mean'].shape}")
                found = True
                break
        if not found:
            print(f"MISSING: {fname} (tried: {candidates})")


if __name__ == '__main__':
    main()
