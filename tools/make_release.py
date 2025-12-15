"""Create a final release package: run repairs, pipeline, sanity checks, and package submission.

Usage:
  python tools/make_release.py
"""
import subprocess
import sys
import os

def run(cmd, name):
    print(f"Running: {name}: {cmd}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Step failed ({name}):", e)
        sys.exit(1)

def main(only_best=True, prune_nonbest=False):
    # 1) Attempt repair and run pipeline (repair_and_rerun will run pipeline if no issues)
    run(['python', 'tools/repair_and_rerun.py'], 'repair_and_rerun')

    # 2) Sanity checks
    run(['python', 'tools/sanity_check.py'], 'sanity_check')

    # 3) Create package (use only-best by default for Kaggle submission)
    cmd = ['python', 'tools/prepare_submission.py']
    if only_best:
        cmd.append('--only-best')
    if prune_nonbest:
        cmd.append('--prune-nonbest')
    run(cmd, 'prepare_submission')

    # 4) Verify outputs
    run(['python', 'tools/verify_outputs.py'], 'verify_outputs')

    print('\nRelease package created: submission_package.zip')
    print('Backups archived to: outputs/backups.zip')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-only-best', dest='only_best', action='store_false', help='Do not limit models to best artifacts when preparing the package')
    parser.add_argument('--prune-nonbest', action='store_true', help='Move non-best models to models/archive/')
    args = parser.parse_args()
    main(only_best=args.only_best, prune_nonbest=args.prune_nonbest)
