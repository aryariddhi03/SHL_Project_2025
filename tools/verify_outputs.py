import pandas as pd
import json
import os

results = {}

# Check submission
sub_path = 'submission.csv'
if os.path.exists(sub_path):
    s = pd.read_csv(sub_path)
    results['submission_shape'] = s.shape
    results['submission_columns'] = list(s.columns)
    try:
        results['label_min'] = float(s['label'].min())
        results['label_max'] = float(s['label'].max())
    except Exception as e:
        results['label_min'] = 'error'
        results['label_max'] = 'error'
else:
    results['submission_missing'] = True

# Check notebook contains Training RMSE
nb_path = 'grammar_scoring_engine.ipynb'
results['notebook_exists'] = os.path.exists(nb_path)
results['training_rmse_in_notebook'] = False
if results['notebook_exists']:
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for cell in nb.get('cells', []):
        src = ''.join(cell.get('source', []))
        if 'Training RMSE' in src or 'Training RMSE:' in src:
            results['training_rmse_in_notebook'] = True
            break

# Check plots
plots = ['validation_predictions.png','training_predictions.png','training_history.png','distribution_comparison.png']
results['plots'] = {p: os.path.exists(os.path.join('outputs', p)) for p in plots}

# Check models: accept either standard artifacts or "best" artifacts
models_paths = {
    'standard': ['rf_model.pkl', 'gbm_model.pkl', 'nn_model.pth', 'scaler.pkl'],
    'best': None
}
std_ok = all(os.path.exists(os.path.join('models', m)) for m in models_paths['standard'])
best_files = [p for p in os.listdir('models') if p.endswith('_best_improved.pkl')] if os.path.exists('models') else []
scaler_files = [p for p in os.listdir('models') if p.startswith('scaler') and p.endswith('.pkl')] if os.path.exists('models') else []
results['models_standard_ok'] = std_ok
results['models_best_count'] = len(best_files)
results['models_scaler_count'] = len(scaler_files)

# Check bad audio file list
bad_path = 'outputs/bad_audio_files.txt'
results['bad_audio_exists'] = os.path.exists(bad_path)
results['bad_audio_size'] = os.path.getsize(bad_path) if results['bad_audio_exists'] else None

import sys

    
# Print results
print('VERIFICATION RESULTS:')
for k,v in results.items():
    print(f'- {k}: {v}')

# Simple pass/fail summary
ok = True
if results.get('submission_missing'):
    ok = False
if not (results.get('submission_columns') == ['filename','label']):
    ok = False
# Validate submission labels are integers in {1,2,3,4,5}
try:
    labels = pd.read_csv('submission.csv')['label']
    if not labels.dropna().apply(float.is_integer).all():
        ok = False
    if not labels.dropna().astype(int).isin([1,2,3,4,5]).all():
        ok = False
    results['submission_labels_integral'] = True
except Exception:
    results['submission_labels_integral'] = False
    ok = False
if not results.get('training_rmse_in_notebook'):
    ok = False
if not all(results['plots'].values()):
    ok = False
if not (results.get('models_standard_ok') or (results.get('models_best_count', 0) > 0 and results.get('models_scaler_count', 0) > 0)):
    ok = False
if results.get('bad_audio_size', 0) > 0:
    ok = False

print('\nOverall submission-ready:', ok)
if not ok:
    print('\nSuggested fixes:')
    sys.exit(1)
    if results.get('submission_missing'):
        print(' - Generate submission.csv (run the pipeline)')
    if results.get('submission_columns') and results.get('submission_columns') != ['filename','label']:
        print(" - Ensure submission.csv has exactly two columns: ['filename','label']")
    if not results.get('training_rmse_in_notebook'):
        print(' - Add Training RMSE prominently in the notebook (required)')
    missing_plots = [p for p,val in results['plots'].items() if not val]
    if missing_plots:
        print(' - Missing plots:', missing_plots)
    missing_models = [m for m,val in results['models'].items() if not val]
    if missing_models:
        print(' - Missing model artifacts:', missing_models)
    if results.get('bad_audio_size',0) > 0:
        print(' - Some audio files still invalid; run tools/repair_and_rerun.py')
else:
    sys.exit(0)
