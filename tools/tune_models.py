"""
Hyperparameter tuning for RandomForest and GradientBoosting, plus a simple search for NN.
This script runs a fast search using random/grid search with CV and writes best params to outputs/tuning_results.json.

Usage:
  python tools/tune_models.py

Notes:
- This is designed to be reasonably fast (reduced grid sizes). Increase n_jobs or search sizes if you have more time/compute.
"""
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.preprocessing import RobustScaler
import pickle
import time

# Basic config
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / 'outputs'
MODELS_DIR = ROOT / 'models'
AUDIO_DIR = ROOT / 'audio_files'

# Import feature extraction copied from pipeline (light copy to avoid import side effects)
import librosa

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Simple feature extractor (reduced for speed: uses mfcc + spectral centroid + rms + duration)
def extract_audio_features_simple(audio_path, sr=16000, n_mfcc=13):
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=60)
        features = {}
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroid)
        rms = librosa.feature.rms(y=y)[0]
        features['rms_mean'] = np.mean(rms)
        features['duration'] = len(y) / sr
        return features
    except Exception as e:
        print(f'Failed to extract {audio_path}: {e}')
        return None


def features_to_vector(features):
    vector = []
    for key in sorted(features.keys()):
        value = features[key]
        if isinstance(value, (list, np.ndarray)):
            vector.extend(value)
        else:
            vector.append(value)
    return np.array(vector)


def extract_all_features_simple(df, audio_dir, is_train=True):
    features_list = []
    labels = []
    filenames = []
    for idx, row in df.iterrows():
        filename = row['filename'] if 'filename' in row else row.iloc[0]
        if not filename.endswith('.wav'):
            filename = f"{filename}.wav"
        audio_path = os.path.join(audio_dir, filename)
        if not os.path.exists(audio_path):
            continue
        feat = extract_audio_features_simple(audio_path)
        if feat is None:
            continue
        vec = features_to_vector(feat)
        features_list.append(vec)
        filenames.append(filename.replace('.wav',''))
        if is_train:
            labels.append(row['label'] if 'label' in row else row.iloc[1])
    X = np.array(features_list)
    if is_train:
        return X, np.array(labels), filenames
    return X, filenames


def rmse_scorer(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def tune_rf_gbm(X, y):
    results = {}
    # Use KFold CV
    cv = 5
    scorer = make_scorer(mean_squared_error, greater_is_better=False)

    # RandomForest search (Randomized for speed)
    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    rf_dist = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 4, 6, 10],
        'min_samples_leaf': [1, 2, 4, 6],
        'max_features': ['sqrt', 'log2', None]
    }
    print('Starting Randomized search for RF...')
    rs_rf = RandomizedSearchCV(rf, rf_dist, n_iter=20, scoring='neg_mean_squared_error', cv=cv, random_state=RANDOM_STATE, n_jobs=-1)
    rs_rf.fit(X, y)
    best_rf = rs_rf.best_estimator_
    results['rf'] = {'best_params': rs_rf.best_params_, 'best_rmse': np.sqrt(-rs_rf.best_score_)}

    # GBM search (Grid for a few combos)
    gbm = GradientBoostingRegressor(random_state=RANDOM_STATE)
    gbm_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 6],
        'learning_rate': [0.01, 0.05, 0.1]
    }
    print('Starting Grid search for GBM...')
    gs_gbm = GridSearchCV(gbm, gbm_grid, scoring='neg_mean_squared_error', cv=cv, n_jobs=-1)
    gs_gbm.fit(X, y)
    best_gbm = gs_gbm.best_estimator_
    results['gbm'] = {'best_params': gs_gbm.best_params_, 'best_rmse': np.sqrt(-gs_gbm.best_score_)}

    # LightGBM tuning
    from sklearn.model_selection import GridSearchCV
    lgbm = LGBMRegressor(random_state=RANDOM_STATE)
    lgbm_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [-1, 3, 6],
        'learning_rate': [0.01, 0.05, 0.1]
    }
    print('Starting Grid search for LightGBM...')
    gs_lgbm = GridSearchCV(lgbm, lgbm_grid, scoring='neg_mean_squared_error', cv=cv, n_jobs=-1)
    gs_lgbm.fit(X, y)
    results['lgbm'] = {'best_params': gs_lgbm.best_params_, 'best_rmse': np.sqrt(-gs_lgbm.best_score_)}

    return results, best_rf, best_gbm, gs_lgbm.best_estimator_


def tune_nn_simple(X, y, n_splits=3):
    # Simple NN with two hyperparams: hidden sizes and lr; limited training for speed
    from sklearn.model_selection import KFold
    import torch
    import torch.nn as nn
    import torch.optim as optim

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    class SmallNN(nn.Module):
        def __init__(self, input_dim, hidden_dim=128, dropout=0.2):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )
        def forward(self, x):
            return self.net(x).squeeze()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    candidate = [{'hidden_dim': 64, 'lr': 1e-3}, {'hidden_dim': 128, 'lr': 1e-3}, {'hidden_dim': 128, 'lr': 5e-4}]
    best = None
    best_rmse = float('inf')
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)

    for c in candidate:
        rmses = []
        for train_idx, val_idx in kf.split(X):
            model = SmallNN(X.shape[1], hidden_dim=c['hidden_dim']).to(device)
            opt = optim.Adam(model.parameters(), lr=c['lr'])
            loss_fn = nn.MSELoss()
            # Lightweight training
            epochs = 30
            for epoch in range(epochs):
                model.train()
                opt.zero_grad()
                Xb = X_tensor[train_idx].to(device)
                yb = y_tensor[train_idx].to(device)
                pred = model(Xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            # eval
            model.eval()
            with torch.no_grad():
                Xv = X_tensor[val_idx].to(device)
                yv = y_tensor[val_idx].to(device)
                pred = model(Xv).cpu().numpy()
                rmse = np.sqrt(mean_squared_error(yv.cpu().numpy(), pred))
                rmses.append(rmse)
        mean_rmse = np.mean(rmses)
        print(f"NN candidate {c} mean RMSE: {mean_rmse}")
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best = c

    return {'nn_best': best, 'nn_best_rmse': best_rmse}


if __name__ == '__main__':
    start = time.time()
    print('Loading data...')
    train_df = pd.read_csv(ROOT / 'train.csv')
    test_df = pd.read_csv(ROOT / 'test.csv')

    # Extract simplified features for speed
    X_train, y_train, train_filenames = extract_all_features_simple(train_df, ROOT / 'audio_files')

    # Scale
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    print('Running tuning for RF and GBM...')
    results, best_rf, best_gbm, best_lgbm = tune_rf_gbm(X_train_scaled, y_train)

    # Save results
    os.makedirs(OUTPUTS, exist_ok=True)
    out_path = OUTPUTS / 'tuning_results.json'
    with open(out_path, 'w', encoding='utf-8') as fo:
        json.dump(results, fo, indent=2)

    # Normalize and tune NN
    print('Running NN tuning...')
    nn_results = tune_nn_simple(X_train_scaled, y_train)
    # Ensure values are JSON serializable
    nn_serializable = {k: (float(v) if isinstance(v, (np.floating, np.float32, np.float64)) else v) for k, v in nn_results.items()}
    with open(OUTPUTS / 'tuning_results.json', 'r+', encoding='utf-8') as fo:
        data = json.load(fo)
        data['nn'] = nn_serializable
        fo.seek(0)
        json.dump(data, fo, indent=2)
        fo.truncate()

    # Save the tuned models (train on full dataset)
    print('Training final models with best params...')
    final_rf = best_rf
    final_gbm = best_gbm
final_lgbm = best_lgbm
    final_rf.fit(X_train_scaled, y_train)
    final_gbm.fit(X_train_scaled, y_train)

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(MODELS_DIR / 'rf_model_tuned.pkl', 'wb') as f:
        pickle.dump(final_rf, f)
    with open(MODELS_DIR / 'gbm_model_tuned.pkl', 'wb') as f:
        pickle.dump(final_gbm, f)
    with open(MODELS_DIR / 'scaler_tuned.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open(MODELS_DIR / 'lgbm_model_tuned.pkl', 'wb') as f:
        pickle.dump(final_lgbm, f)

    elapsed = time.time() - start
    print(f"Tuning complete in {elapsed/60:.2f} minutes")
