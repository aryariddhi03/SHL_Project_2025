import os
import subprocess
import tempfile
import shutil
import zipfile


def run_in_tmp(cwd, cmd):
    proc = subprocess.run(cmd, cwd=cwd, shell=False)
    return proc.returncode


def test_prepare_only_best_and_prune():
    with tempfile.TemporaryDirectory() as td:
        # Create minimal repo layout
        os.makedirs(os.path.join(td, 'models'), exist_ok=True)
        # files: one best, one non-best, scaler
        open(os.path.join(td, 'models', 'a_best_improved.pkl'), 'wb').close()
        open(os.path.join(td, 'models', 'b.pkl'), 'wb').close()
        open(os.path.join(td, 'models', 'scaler.pkl'), 'wb').close()
        # submission.csv
        open(os.path.join(td, 'submission.csv'), 'w', encoding='utf-8').write('filename,label\n')

        # Run prepare_submission --only-best
        ret = run_in_tmp(td, ['python', os.path.join('tools', 'prepare_submission.py'), '--only-best', '--no-outputs'])
        assert ret == 0
        zf = zipfile.ZipFile(os.path.join(td, 'submission_package.zip'))
        names = zf.namelist()
        assert 'models/a_best_improved.pkl' in names
        assert 'models/scaler.pkl' in names
        assert 'models/b.pkl' not in names

        # Now run with prune option to move non-best into archive
        ret2 = run_in_tmp(td, ['python', os.path.join('tools', 'prepare_submission.py'), '--only-best', '--prune-nonbest', '--no-outputs'])
        assert ret2 == 0
        # Check archive moved file
        assert os.path.exists(os.path.join(td, 'models', 'archive', 'b.pkl'))
