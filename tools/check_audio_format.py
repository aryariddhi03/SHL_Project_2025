"""Check audio files for valid WAV headers and readable format using built-in wave module.
This script checks a sample (or all) audio files in `audio_files/` directory and reports unreadable files.
It doesn't rely on external backends (ffmpeg) so it can detect basic issues even on Windows without libs.
"""
import os
import wave
import contextlib


def check_wav_file(path):
    try:
        with contextlib.closing(wave.open(path, 'rb')) as wf:
            # Get some basic information
            frames = wf.getnframes()
            rate = wf.getframerate()
            duration = frames / float(rate) if rate else 0
            return True, duration
    except wave.Error as e:
        return False, str(e)
    except Exception as e:
        return False, str(e)


def main(sample_limit=50, out='outputs/bad_audio_files.txt'):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=sample_limit)
    parser.add_argument('--out', default=out)
    args = parser.parse_args()

    audio_dir = 'audio_files'
    if not os.path.exists(audio_dir):
        print('Audio directory missing:', audio_dir)
        return []

    files = [f for f in os.listdir(audio_dir) if f.lower().endswith('.wav')]
    print(f'Found {len(files)} .wav audio files. Checking up to {args.limit} files...')

    checked = 0
    invalid = []
    for fname in files:
        if checked >= args.limit:
            break
        path = os.path.join(audio_dir, fname)
        ok, info = check_wav_file(path)
        if not ok:
            invalid.append((fname, info))
        checked += 1

    print(f'Checked {checked} files, invalid: {len(invalid)}')
    # Ensure outputs dir exists
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    bad_path = args.out
    with open(bad_path, 'w', encoding='utf-8') as fo:
        if invalid:
            print('Invalid files (sample):')
            fo.write('filename,error\n')
            for f, msg in invalid:
                print(f' - {f}: {msg}')
                fo.write(f'{f},{msg}\n')
            print(f"Saved invalid file list to: {bad_path}")
        else:
            print('All checked .wav files appear valid.')
            fo.write('')

    # return invalid list for programmatic uses
    return invalid


if __name__ == '__main__':
    main()
