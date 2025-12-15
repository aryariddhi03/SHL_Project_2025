"""Wrapper to attempt automated repairs of bad audio files and re-run the pipeline.

Usage:
  python tools/repair_and_rerun.py [--dry-run]

This will:
  1) Run the WAV header check to build outputs/bad_audio_files.txt (all files checked).
  2) If bad files exist and ffmpeg is available, run the re-encode helper to repair them.
  3) Re-run the header check to confirm
  4) Re-run the pipeline (run_pipeline.py) to extract features and retrain models

Note: ffmpeg must be installed and on PATH to perform re-encoding.
"""
import os
import subprocess
import sys
import shutil


def ffmpeg_exists():
    # Accept system ffmpeg or a repo-local tools/bin/ffmpeg.exe
    if shutil.which('ffmpeg'):
        return True
    return os.path.exists(os.path.join(os.getcwd(), 'tools', 'bin', 'ffmpeg.exe'))


def run_command(cmd, description, check=True):
    print(f'Running: {description}: {cmd}')
    try:
        subprocess.run(cmd, shell=False, check=check)
        return True
    except subprocess.CalledProcessError as e:
        print('Command failed:', e)
        return False


def main(dry_run=False):
    # 1) Check headers for all files
    print('Step 1: Running header check for all files')
    run_command(['python', 'tools/check_audio_format.py', '--limit', '1000', '--out', 'outputs/bad_audio_files.txt'], 'check_audio_format')

    # 2) Read results
    bad_path = 'outputs/bad_audio_files.txt'
    if not os.path.exists(bad_path):
        print('No bad file list found; header check must have failed.')
        return 2

    with open(bad_path, 'r', encoding='utf-8') as fi:
        lines = fi.readlines()[1:]  # skip header
    bad_files = [l.strip().split(',', 1)[0] for l in lines if l.strip()]
    if not bad_files:
        print('No bad files found. Skipping repair.')
        # Re-run pipeline anyway
        print('Re-running pipeline...')
        run_command(['python', 'run_pipeline.py'], 'run_pipeline')
        return 0

    print(f'Found {len(bad_files)} bad files')
    if dry_run:
        print('Dry-run mode: not re-encoding. Re-encoding would target these files:')
        for f in bad_files:
            print(' -', f)
        return 0

    # 3) If ffmpeg exists, perform re-encoding
    if not ffmpeg_exists():
        print('ffmpeg not found. To repair files, install ffmpeg and re-run this script.')
        print('Download: https://ffmpeg.org/download.html')
        return 3

    print('Attempting to re-encode bad files with ffmpeg')
    run_command(['python', 'tools/reencode_bad_audio.py'], 'reencode_bad_audio')

    # 4) Re-run header check to validate
    print('Re-checking headers after attempted re-encode')
    run_command(['python', 'tools/check_audio_format.py', '--limit', '1000', '--out', 'outputs/bad_audio_files.txt'], 'check_audio_format')

    # 5) Re-run pipeline if check finds no bad files
    with open(bad_path, 'r', encoding='utf-8') as fi:
        lines = fi.readlines()[1:]
    bad_files = [l.strip().split(',', 1)[0] for l in lines if l.strip()]
    if bad_files:
        print('Some files still invalid after attempted re-encode:')
        for f in bad_files:
            print(' -', f)
        print('Please inspect outputs/reencode_log.txt for details and consider manual repair.')
        return 4
    else:
        print('All files appear valid now. Re-running the pipeline...')
        run_command(['python', 'run_pipeline.py'], 'run_pipeline')
        return 0


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    sys.exit(main(dry_run=args.dry_run))
