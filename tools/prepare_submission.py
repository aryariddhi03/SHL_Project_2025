"""Create a submission package containing `submission.csv`, `models/`, and `outputs/`.

This script will also compress original backups (`*.bak`) into `outputs/backups.zip` (so they are stored but removed from the working tree if desired).

Usage:
  python tools/prepare_submission.py [--include-models] [--include-outputs] [--keep-bak]

By default it creates `submission_package.zip` in the project root containing `submission.csv` and `README.md`.

New flags:
    --only-best         Include only best-performing model artifacts (files matching ``*_best_improved.pkl`` and ``scaler*``) in the package.
    --prune-nonbest     Move non-best model files into `models/archive/` (safer than permanent deletion).
"""
import os
import zipfile
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'submission_package.zip'
BACKUP_ARCHIVE = ROOT / 'outputs' / 'backups.zip'


def add_tree_to_zip(zf, base_path: Path, arc_prefix: str):
    for p in base_path.rglob('*'):
        if p.is_file():
            zf.write(p, arcname=os.path.join(arc_prefix, p.relative_to(base_path).as_posix()))


def main(include_models=True, include_outputs=True, keep_bak=False):
    print('Preparing submission package...')
    # Basic checks
    if not (ROOT / 'submission.csv').exists():
        print('Warning: submission.csv not found in repo root.')

    with zipfile.ZipFile(OUTPUT, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        # Add submission.csv
        if (ROOT / 'submission.csv').exists():
            zf.write(ROOT / 'submission.csv', arcname='submission.csv')
        # Add README and REPORT
        if (ROOT / 'README.md').exists():
            zf.write(ROOT / 'README.md', arcname='README.md')
        if (ROOT / 'REPORT.md').exists():
            zf.write(ROOT / 'REPORT.md', arcname='REPORT.md')
        # Optionally add models and outputs
        if include_models and (ROOT / 'models').exists():
            models_dir = ROOT / 'models'
            # By default, include whole models tree unless filtered by env flag set later
            add_tree_to_zip(zf, models_dir, 'models')
        if include_outputs and (ROOT / 'outputs').exists():
            add_tree_to_zip(zf, ROOT / 'outputs', 'outputs')

    # Archive .bak files from audio_files into a separate backups zip (and optionally remove them)
    bak_files = list((ROOT / 'audio_files').rglob('*.bak'))
    if bak_files:
        with zipfile.ZipFile(BACKUP_ARCHIVE, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for p in bak_files:
                zf.write(p, arcname=p.relative_to(ROOT).as_posix())
                if not keep_bak:
                    try:
                        p.unlink()
                    except Exception:
                        print(f'Could not remove {p}; leaving it in place.')
        print(f'Archived {len(bak_files)} backup files to {BACKUP_ARCHIVE}')

    print(f'Created submission package: {OUTPUT}')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-models', dest='include_models', action='store_false')
    parser.add_argument('--no-outputs', dest='include_outputs', action='store_false')
    parser.add_argument('--only-best', action='store_true', help='Only include best-performing model artifacts (e.g. *_best_improved.pkl and scaler files)')
    parser.add_argument('--prune-nonbest', action='store_true', help='Permanently remove non-best model files from models/ (use with caution)')
    parser.add_argument('--keep-bak', action='store_true', help='Keep .bak files in place (do not delete after archiving)')
    args = parser.parse_args()
    # If user requested only-best, perform selective zipping and optional pruning
    if args.only_best:
        # Re-run main but with include_models False so we can handle models selectively
        ret = main(include_models=False, include_outputs=args.include_outputs, keep_bak=args.keep_bak)
        models_dir = ROOT / 'models'
        if models_dir.exists():
            # Keep patterns: *_best_improved.pkl and scaler*.pkl
            keep_patterns = (lambda name: name.endswith('_best_improved.pkl') or name.startswith('scaler'))
            files = [p for p in models_dir.iterdir() if p.is_file()]
            # Add matching files into the already-created zip
            with zipfile.ZipFile(OUTPUT, 'a', compression=zipfile.ZIP_DEFLATED) as zf:
                for p in files:
                    if keep_patterns(p.name):
                        zf.write(p, arcname=os.path.join('models', p.name))
            if args.prune_nonbest:
                import shutil
                archive_dir = models_dir / 'archive'
                archive_dir.mkdir(exist_ok=True)
                for p in files:
                    if not keep_patterns(p.name):
                        try:
                            dst = archive_dir / p.name
                            shutil.move(str(p), str(dst))
                        except Exception:
                            print(f'Could not move {p}; leaving it in place.')
        raise SystemExit(ret)
    else:
        raise SystemExit(main(include_models=args.include_models, include_outputs=args.include_outputs, keep_bak=args.keep_bak))