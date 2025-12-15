"""
Optuna tuning for LightGBM and RandomForest optimizing CV Pearson (primary) and RMSE (secondary).
Saves best params to outputs/optuna_results.json and fitted models to models/.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
import pickle
import optuna
from optuna.samplers import TPESampler

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'
MODELS = ROOT / 'models'
AUDIO = ROOT / 'audio_files'

# import feature extraction from improve_models
from improve_models import extract_all_features

# Load features
train_df = pd.read_csv(ROOT / 'train.csv')
X, y, _ = extract_all_features(train_df, AUDIO, is_train=True)

# simple preprocessing: impute medians
col_med = np.nanmedian(X, axis=0)
inds = np.where(np.isnan(X))
if inds[0].size:
    X[inds] = np.take(col_med, inds[1])

# clamp percentiles 1-99
low = np.percentile(X, 1, axis=0)
high = np.percentile(X, 99, axis=0)
X = np.clip(X, low, high)

cv = KFold(n_splits=5, shuffle=True, random_state=42)

def pearson_cv_score(model):
    preds = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
    r = pearsonr(y, preds)[0]
    rmse = mean_squared_error(y, preds, squared=False)
    return r, rmse

import argparse

# CLI
parser = argparse.ArgumentParser()
parser.add_argument('--n-trials', type=int, default=100, help='Number of Optuna trials per model')
args = parser.parse_args()

# LightGBM tuning
try:
    from lightgbm import LGBMRegressor
    has_lgbm = True
except Exception:
    has_lgbm = False

results = {}

if has_lgbm:
    def objective_lgb(trial):
        params = {
            'n_estimators': trial.suggest_categorical('n_estimators', [100, 200, 300]),
            'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.03, 0.05, 0.1]),
            'num_leaves': trial.suggest_int('num_leaves', 16, 256),
            'max_depth': trial.suggest_int('max_depth', -1, 12),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 50),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
            'lambda_l1': trial.suggest_float('lambda_l1', 0.0, 5.0),
            'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 5.0),
            'random_state': 42
        }
        model = LGBMRegressor(**params)
        r, rmse = pearson_cv_score(model)
        # We want to maximize Pearson -> minimize negative Pearson
        return -float(r)

    study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
    study.optimize(objective_lgb, n_trials=args.n_trials, n_jobs=1)
    best = study.best_params
    best_score = -study.best_value
    results['lgbm'] = {'best_params': best, 'best_pearson': float(best_score)}
    # fit final model
    best_lgb = LGBMRegressor(**best, random_state=42)
    best_lgb.fit(X, y)
    with open(MODELS / 'lgbm_optuna.pkl', 'wb') as f:
        pickle.dump(best_lgb, f)

# Random Forest tuning
from sklearn.ensemble import RandomForestRegressor

def objective_rf(trial):
    params = {
        'n_estimators': trial.suggest_categorical('n_estimators', [100, 200, 300]),
        'max_depth': trial.suggest_int('max_depth', 6, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 6),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'n_jobs': -1,
        'random_state': 42
    }
    model = RandomForestRegressor(**params)
    r, rmse = pearson_cv_score(model)
    return -float(r)

study_rf = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
study_rf.optimize(objective_rf, n_trials=args.n_trials, n_jobs=1)
best_rf = study_rf.best_params
best_rf_score = -study_rf.best_value
results['rf'] = {'best_params': best_rf, 'best_pearson': float(best_rf_score)}
# fit final RF
rf_model = RandomForestRegressor(**best_rf)
rf_model.fit(X, y)
with open(MODELS / 'rf_optuna.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

# Save results
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
with open(OUT / 'optuna_results.json', 'w', encoding='utf-8') as fo:
    json.dump(results, fo, indent=2)

print('Optuna tuning complete, results saved to outputs/optuna_results.json')
