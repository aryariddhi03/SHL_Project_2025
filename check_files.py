import pandas as pd
import os

train = pd.read_csv('train.csv')
audio_dir = 'audio_files'

# Get filenames from CSV (without .wav extension)
csv_files = set(train['filename'].values)

# Get actual audio files (with .wav extension)
audio_files = set([f.replace('.wav', '') for f in os.listdir(audio_dir) if f.endswith('.wav')])

# Check matches
missing = csv_files - audio_files
extra = audio_files - csv_files

print(f"Files in train.csv: {len(csv_files)}")
print(f"Files in audio_files/ (without .wav): {len(audio_files)}")
print(f"Missing from audio_files/: {len(missing)}")
print(f"Extra in audio_files/: {len(extra)}")

if len(missing) > 0 and len(missing) <= 20:
    print(f"\nSample missing files: {list(missing)[:10]}")
    
if len(extra) > 0 and len(extra) <= 20:
    print(f"\nSample extra files: {list(extra)[:10]}")

# Check if we can find files by adding .wav
found_with_ext = 0
for f in csv_files:
    if f"{f}.wav" in os.listdir(audio_dir):
        found_with_ext += 1

print(f"\nFiles found when adding .wav extension: {found_with_ext}/{len(csv_files)}")
