"""Download a portable ffmpeg build and extract `ffmpeg.exe` into `tools/bin`.

Attempts to download an FFmpeg build for Windows from a reliable host, extracts `ffmpeg.exe` to `tools/bin` and prints instructions on next steps.
"""
import os
import sys
import shutil
import zipfile
import tempfile
from pathlib import Path

try:
    from urllib.request import urlopen, urlretrieve
except Exception:
    urlopen = None
    urlretrieve = None


DOWNLOAD_URLS = [
    # Gyan builds (relatively stable)
    'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip',
    'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-full.zip',
]


def download_file(url, out_path):
    print(f'Downloading: {url}')
    try:
        if urlretrieve:
            urlretrieve(url, out_path)
        else:
            import requests
            r = requests.get(url, stream=True, timeout=60)
            r.raise_for_status()
            with open(out_path, 'wb') as fo:
                for chunk in r.iter_content(chunk_size=8192):
                    fo.write(chunk)
        return True
    except Exception as e:
        print('Download failed:', e)
        return False


def extract_ffmpeg(zip_path, output_dir):
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            # Try to find the ffmpeg binary under any folder
            candidates = [n for n in z.namelist() if n.lower().endswith('ffmpeg.exe')]
            if not candidates:
                print('ffmpeg.exe not found in archive')
                return False
            # Prefer a candidate from /ffmpeg-*/bin/ffmpeg.exe
            candidate = None
            for c in candidates:
                if '/bin/' in c.replace('\\', '/'):
                    candidate = c
                    break
            if candidate is None:
                candidate = candidates[0]
            # Ensure output dir exists
            os.makedirs(output_dir, exist_ok=True)
            target_path = os.path.join(output_dir, 'ffmpeg.exe')
            with z.open(candidate) as src, open(target_path, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            print(f'Extracted ffmpeg.exe to: {target_path}')
            return True
    except Exception as e:
        print('Extraction failed:', e)
        return False


def main():
    out_dir = os.path.join('tools', 'bin')
    os.makedirs(out_dir, exist_ok=True)

    # Try each URL until one succeeds
    tmp_dir = tempfile.mkdtemp(prefix='ffmpeg_dl_')
    try:
        for url in DOWNLOAD_URLS:
            tmp_zip = os.path.join(tmp_dir, 'ffmpeg.zip')
            ok = download_file(url, tmp_zip)
            if not ok:
                continue
            ok2 = extract_ffmpeg(tmp_zip, out_dir)
            if ok2:
                print('ffmpeg installed successfully to tools/bin')
                print('Add the following to your PATH for this session:')
                print(r"set PATH=%PATH%;%CD%\\tools\\bin")
                print('Or run:')
                print(r"$env:PATH = $env:PATH + ';' + (Convert-Path .\tools\bin)")
                return 0
        print('Failed to download or extract ffmpeg from known sources.')
        return 1
    finally:
        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass


if __name__ == '__main__':
    sys.exit(main())
