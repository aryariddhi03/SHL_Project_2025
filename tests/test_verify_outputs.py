import os
import subprocess
import tempfile
import json


def test_verify_outputs_accepts_best_layout():
    with tempfile.TemporaryDirectory() as td:
        # Create submission.csv
        with open(os.path.join(td, 'submission.csv'), 'w', encoding='utf-8') as f:
            f.write('filename,label\nfile1,3\n')
        # Create models dir with best artifacts
        os.makedirs(os.path.join(td, 'models'), exist_ok=True)
        open(os.path.join(td, 'models', 'a_best_improved.pkl'), 'wb').close()
        open(os.path.join(td, 'models', 'scaler.pkl'), 'wb').close()
        # Create notebook with Training RMSE text
        nb = {'cells': [{'source': ['Training RMSE: 0.123']}], 'metadata': {}}
        with open(os.path.join(td, 'grammar_scoring_engine.ipynb'), 'w', encoding='utf-8') as f:
            json.dump(nb, f)
        # Create outputs plots
        os.makedirs(os.path.join(td, 'outputs'), exist_ok=True)
        for p in ['validation_predictions.png','training_predictions.png','training_history.png','distribution_comparison.png']:
            open(os.path.join(td, 'outputs', p), 'wb').close()

        # Run verify_outputs.py
        proc = subprocess.run(['python', os.path.join('tools', 'verify_outputs.py')], cwd=td)
        assert proc.returncode == 0
