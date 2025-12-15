"""
Check training and validation metrics for saved models.
Produces `outputs/train_vs_val_metrics.txt` with comparisons.
"""
import os
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict, KFold
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
CONFIG = {
    'audio_dir': ROOT / 'audio_files',
    'train_csv': ROOT / 'train.csv',
    'test_csv': ROOT / 'test.csv',
    'output_dir': ROOT / 'outputs',
    'model_dir': ROOT / 'models',
}

import sys
sys.path.insert(0, str(ROOT / 'tools'))
from improve_models import extract_all_features

# Load features
train_df = pd.read_csv(CONFIG['train_csv'])
X_train, y_train, _ = extract_all_features(train_df, CONFIG['audio_dir'], is_train=True)

models_dir = Path(CONFIG['model_dir'])
results = []
for model_file in models_dir.glob('*_best_improved.pkl'):
    name = model_file.name.replace('_best_improved.pkl','')
    with open(model_file,'rb') as f:
        model = pickle.load(f)
    # compute train predictions
    y_pred_train = model.predict(X_train)
    train_pear, _ = pearsonr(y_train, y_pred_train)
    train_rmse = mean_squared_error(y_train, y_pred_train, squared=False)
    # compute CV val predictions
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(model, X_train, y_train, cv=cv, n_jobs=-1)
    val_pear, _ = pearsonr(y_train, y_pred_cv)
    val_rmse = mean_squared_error(y_train, y_pred_cv, squared=False)
    results.append((name, train_pear, train_rmse, val_pear, val_rmse))

out_file = Path(CONFIG['output_dir']) / 'train_vs_val_metrics.txt'
with open(out_file, 'w', encoding='utf-8') as fo:
    fo.write('Model, TrainPearson, TrainRMSE, ValPearson, ValRMSE\n')
    for r in results:
        fo.write(','.join([r[0], f'{r[1]:.4f}', f'{r[2]:.4f}', f'{r[3]:.4f}', f'{r[4]:.4f}']) + '\n')

print('Saved', out_file)
