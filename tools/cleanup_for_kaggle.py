"""Archive large/unnecessary files and tidy the repo for Kaggle submission.

Usage:
    python tools/cleanup_for_kaggle.py [--paths audio_files dataset] [--dry-run]

By default this script will:
 - Create `archive/` at the project root
 - Zip `audio_files/` and `dataset/` to `archive/data_archive.zip`
 - Move `outputs/backups.zip` into `archive/` if present
 - Remove original directories/files after archiving (unless --dry-run)
 - Remove all `__pycache__` directories

This operation is reversible only if you keep the created archives; use `--dry-run` to preview.
"""

import argparse
import os
from pathlib import Path
import zipfile
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PATHS = [ROOT / 'audio_files', ROOT / 'dataset']
ARCHIVE_DIR = ROOT / 'archive'
ARCHIVE_PATH = ARCHIVE_DIR / 'data_archive.zip'


def add_to_zip(zf: zipfile.ZipFile, path: Path, arc_prefix: str):
    if path.is_file():
        zf.write(path, arcname=os.path.join(arc_prefix, path.name))
    else:
        for p in path.rglob('*'):
            if p.is_file():
                zf.write(p, arcname=os.path.join(arc_prefix, p.relative_to(path).as_posix()))


def find_pycache(root: Path):
    return [p for p in root.rglob('__pycache__') if p.is_dir()]


def human_readable(nbytes):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if nbytes < 1024.0:
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}TB"


def summarize_paths(paths):
    total = 0
    details = []
    for p in paths:
        if not p.exists():
            details.append((p, 0))
            continue
        if p.is_file():
            size = p.stat().st_size
        else:
            size = sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
        details.append((p, size))
        total += size
    return total, details


def main(paths, dry_run=False):
    os.makedirs(ARCHIVE_DIR, exist_ok=True)

    total, details = summarize_paths(paths)
    print(f"Archive target size: {human_readable(total)}")
    for p, s in details:
        print(f" - {p}: {human_readable(s)}")

    if dry_run:
        print("Dry run: no changes made.")
        return 0

    with zipfile.ZipFile(ARCHIVE_PATH, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            if not p.exists():
                continue
            print(f"Archiving {p}...")
            add_to_zip(zf, p, p.name)

    # Move outputs/backups.zip if exists
    b = ROOT / 'outputs' / 'backups.zip'
    if b.exists():
        print(f"Moving {b} to archive/...")
        shutil.move(str(b), str(ARCHIVE_DIR / b.name))

    # Remove original paths
    for p, s in details:
        if not p.exists():
            continue
        try:
            if p.is_file():
                p.unlink()
            else:
                shutil.rmtree(p)
            print(f"Removed {p}")
        except Exception as e:
            print(f"Could not remove {p}: {e}")

    # Remove __pycache__ dirs
    pyc = find_pycache(ROOT)
    for d in pyc:
        try:
            shutil.rmtree(d)
            print(f"Removed {d}")
        except Exception as e:
            print(f"Could not remove {d}: {e}")

    print(f"Archive created: {ARCHIVE_PATH}")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths', nargs='+', help='Paths to archive (relative to repo root)', default=['audio_files', 'dataset'])
    parser.add_argument('--dry-run', action='store_true', help='Do not modify files; only report sizes')
    args = parser.parse_args()
    paths = [ROOT / p for p in args.paths]
    sys.exit(main(paths, dry_run=args.dry_run))
