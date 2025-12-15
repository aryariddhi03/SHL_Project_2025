"""Attempt to re-encode invalid/corrupt WAV files using ffmpeg.

This helper reads `outputs/bad_audio_files.txt` (created by `tools/check_audio_format.py`) and
attempts to re-encode listed files using `ffmpeg` to a temporary WAV file with standard
parameters (16kHz, mono, PCM s16) and replace the original if the operation succeeds.

If ffmpeg is not present, this script will print instructions and exit gracefully.
"""
import os
import subprocess
import sys
import shutil
from pathlib import Path


def ffmpeg_exists():
    # Prefer system ffmpeg, but fall back to repo-local tools/bin/ffmpeg.exe
    if shutil.which('ffmpeg'):
        return True
    local = os.path.join(os.getcwd(), 'tools', 'bin', 'ffmpeg.exe')
    return os.path.exists(local)


def read_bad_list(path='outputs/bad_audio_files.txt'):
    if not os.path.exists(path):
        return []
    files = []
    with open(path, 'r', encoding='utf-8') as fi:
        next(fi, None)  # skip header
        for line in fi:
            parts = line.strip().split(',', 1)
            if parts:
                files.append(parts[0])
    return files


def reencode_file(audio_dir, filename, force=False):
    input_path = os.path.join(audio_dir, filename)
    if not os.path.exists(input_path):
        print(f"Not found: {input_path}")
        return False, "not found"

    # Temporary output
    tmp_output = os.path.join(audio_dir, f'{filename}.tmp.wav')
    # Try to re-encode using ffmpeg to 16kHz mono PCM 16
    # Use system ffmpeg if available, otherwise use the local copy
    ffmpeg_cmd = shutil.which('ffmpeg') or os.path.join(os.getcwd(), 'tools', 'bin', 'ffmpeg.exe')
    cmd = [
        ffmpeg_cmd, '-y', '-hide_banner', '-loglevel', 'error',
        '-i', input_path,
        '-ar', '16000', '-ac', '1', '-sample_fmt', 's16',
        tmp_output
    ]
    try:
        subprocess.run(cmd, check=True)
        # Validate that tmp_output exists
        if os.path.exists(tmp_output):
            # Backup the original
            backup_path = os.path.join(audio_dir, f'{filename}.bak')
            os.replace(input_path, backup_path)
            os.replace(tmp_output, input_path)
            return True, 're-encoded and replaced, backup saved'
        else:
            return False, 'ffmpeg succeeded but tmp file missing'
    except subprocess.CalledProcessError as e:
        return False, f'ffmpeg error: {e}'
    except Exception as e:
        return False, str(e)


def main(dry_run=False):
    audio_dir = 'audio_files'
    bad_list_path = 'outputs/bad_audio_files.txt'

    if not os.path.exists(bad_list_path):
        print('Bad audio list not found. Run tools/check_audio_format.py first to generate it.')
        return 1

    files = read_bad_list(bad_list_path)
    if not files:
        print('No files to re-encode in the bad audio list.')
        return 0

    if not ffmpeg_exists():
        print('ffmpeg is not installed or not on PATH. Please install ffmpeg and re-run.')
        print('Download: https://ffmpeg.org/download.html')
        return 2

    os.makedirs('outputs', exist_ok=True)
    log_path = os.path.join('outputs', 'reencode_log.txt')
    results = []
    for filename in files:
        if not filename.lower().endswith('.wav'):
            filename_wav = f"{filename}.wav"
        else:
            filename_wav = filename
        print(f'Re-encoding {filename_wav}...')
        if dry_run:
            results.append((filename_wav, 'dry-run'))
            continue
        ok, message = reencode_file(audio_dir, filename_wav)
        print(f'  -> {ok}: {message}')
        results.append((filename_wav, ok, message))

    # Save a log
    with open(log_path, 'w', encoding='utf-8') as fo:
        fo.write('filename,ok,message\n')
        for r in results:
            if len(r) == 2:
                fo.write(f"{r[0]},{r[1]}\n")
            else:
                fo.write(f"{r[0]},{r[1]},{r[2]}\n")

    print(f'Re-encode log written to: {log_path}')
    return 0


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Show actions without re-encoding')
    args = parser.parse_args()
    sys.exit(main(dry_run=args.dry_run))
