"""
Script to organize downloaded competition data.
Run this after downloading the competition data from Kaggle.
"""
import os
import shutil
import zipfile
from pathlib import Path
import pandas as pd

def organize_competition_data(project_dir="."):
    """
    Organize the downloaded competition data into the correct structure.
    
    Expected structure after organization:
    grammar_scoring_project/
    ├── train.csv
    ├── test.csv
    ├── sample_submission.csv (if available)
    └── audio_files/
        ├── file1.wav
        ├── file2.wav
        ...
    """
    project_path = Path(project_dir)
    audio_dir = project_path / "audio_files"
    audio_dir.mkdir(exist_ok=True)
    
    print("Organizing competition data...")
    print(f"Project directory: {project_path.absolute()}")
    
    # Look for zip file
    zip_files = list(project_path.glob("*.zip"))
    if zip_files:
        print(f"\nFound zip file(s): {[f.name for f in zip_files]}")
        for zip_file in zip_files:
            print(f"Extracting {zip_file.name}...")
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(project_path)
            print(f"Extracted {zip_file.name}")
    
    # Move CSV files to root if they're in subdirectories
    csv_files = list(project_path.rglob("*.csv"))
    moved_csvs = []
    for csv_file in csv_files:
        if csv_file.parent != project_path:
            dest = project_path / csv_file.name
            if not dest.exists():
                print(f"Moving {csv_file.name} to project root...")
                shutil.move(str(csv_file), str(dest))
                moved_csvs.append(csv_file.name)
            else:
                print(f"{csv_file.name} already exists in root, skipping...")
    
    # Move audio files to audio_files directory
    audio_extensions = ['.wav', '.mp3', '.flac', '.m4a']
    audio_files_found = []
    
    for ext in audio_extensions:
        audio_files = list(project_path.rglob(f"*{ext}"))
        for audio_file in audio_files:
            if audio_file.parent != audio_dir:
                dest = audio_dir / audio_file.name
                if not dest.exists():
                    print(f"Moving {audio_file.name} to audio_files/...")
                    shutil.move(str(audio_file), str(dest))
                    audio_files_found.append(audio_file.name)
                else:
                    print(f"{audio_file.name} already exists in audio_files/, skipping...")
    
    # Verify structure
    print("\n" + "="*50)
    print("Data Organization Summary:")
    print("="*50)
    
    # Check CSV files
    train_csv = project_path / "train.csv"
    test_csv = project_path / "test.csv"
    
    if train_csv.exists():
        train_df = pd.read_csv(train_csv)
        print(f"[OK] train.csv found: {len(train_df)} samples")
        print(f"  Columns: {train_df.columns.tolist()}")
    else:
        print("[X] train.csv not found")
    
    if test_csv.exists():
        test_df = pd.read_csv(test_csv)
        print(f"[OK] test.csv found: {len(test_df)} samples")
        print(f"  Columns: {test_df.columns.tolist()}")
    else:
        print("[X] test.csv not found")
    
    # Check audio files
    audio_files = list(audio_dir.glob("*.wav"))
    print(f"[OK] Audio files in audio_files/: {len(audio_files)} files")
    
    if train_csv.exists() and audio_files:
        # Check if audio files match CSV
        train_df = pd.read_csv(train_csv)
        if 'filename' in train_df.columns:
            csv_filenames = set(train_df['filename'].values)
            audio_filenames = set([f.name for f in audio_files])
            missing = csv_filenames - audio_filenames
            if missing:
                print(f"\n[WARNING] {len(missing)} audio files from train.csv not found in audio_files/")
                if len(missing) <= 10:
                    print(f"  Missing files: {list(missing)[:10]}")
            else:
                print("[OK] All training audio files found!")
    
    print("\n" + "="*50)
    print("Organization complete!")
    print("="*50)
    
    return {
        'train_csv': train_csv.exists(),
        'test_csv': test_csv.exists(),
        'audio_count': len(audio_files),
        'moved_csvs': moved_csvs,
        'moved_audio': len(audio_files_found)
    }

if __name__ == "__main__":
    organize_competition_data()
