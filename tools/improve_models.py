"""
Improve models script - implements data cleaning, feature selection, outlier handling, scaling,
target transformation, model tuning with cross-validation (Pearson primary, RMSE secondary),
and weighted ensembling. Saves best models and `submission.csv`.

Usage:
  python tools/improve_models.py

Produces:
  - outputs/improve_metrics.txt
  - submission.csv
  - models/*_improved.pkl and scaler

This script is self-contained and uses scikit-learn and lightgbm.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, cross_validate
from sklearn.metrics import make_scorer, mean_squared_error
from scipy.stats import pearsonr
import pickle
import argparse
import logging

# LightGBM
try:
    from lightgbm import LGBMRegressor
    has_lgbm = True
except Exception:
    has_lgbm = False

# Setup
ROOT = Path(__file__).resolve().parent.parent
CONFIG = {
    'audio_dir': ROOT / 'audio_files',
    'train_csv': ROOT / 'train.csv',
    'test_csv': ROOT / 'test.csv',
    'output_dir': ROOT / 'outputs',
    'model_dir': ROOT / 'models',
    'sr': 16000,
    'n_mfcc': 20,
    'n_fft': 2048,
    'hop_length': 512,
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)
os.makedirs(CONFIG['model_dir'], exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('improve_models')

# ------------------- Feature extraction (robust subset for speed) -------------------
import librosa

# Load optuna results if available
OPTUNA_RESULTS = {}
optuna_path = Path(CONFIG['output_dir']) / 'optuna_results.json'
if optuna_path.exists():
    try:
        with open(optuna_path, 'r', encoding='utf-8') as fo:
            OPTUNA_RESULTS = json.load(fo)
            logger.info(f"Loaded Optuna results from {optuna_path}")
    except Exception:
        logger.warning(f"Failed to read optuna results from {optuna_path}")

def extract_audio_features(audio_path, sr=16000, n_mfcc=13):
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=CONFIG.get('max_length', 60))
        features = {}
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        # basic mfcc stats
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        features['mfcc_25'] = np.percentile(mfccs, 25, axis=1)
        features['mfcc_75'] = np.percentile(mfccs, 75, axis=1)
        # deltas
        mfcc_delta = librosa.feature.delta(mfccs)
        mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
        features['mfcc_delta_mean'] = np.mean(mfcc_delta, axis=1)
        features['mfcc_delta_std'] = np.std(mfcc_delta, axis=1)
        features['mfcc_delta2_mean'] = np.mean(mfcc_delta2, axis=1)
        features['mfcc_delta2_std'] = np.std(mfcc_delta2, axis=1)
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroid)
        features['spectral_centroid_std'] = np.std(spectral_centroid)
        # spectral flatness
        try:
            flatness = librosa.feature.spectral_flatness(y=y)[0]
            features['spec_flatness_mean'] = np.mean(flatness)
            features['spec_flatness_std'] = np.std(flatness)
        except Exception:
            features['spec_flatness_mean'] = 0.0
            features['spec_flatness_std'] = 0.0
        rms = librosa.feature.rms(y=y)[0]
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['rolloff_mean'] = np.mean(rolloff)
        features['rolloff_std'] = np.std(rolloff)
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features['specbw_mean'] = np.mean(spec_bw)
        features['specbw_std'] = np.std(spec_bw)
        # spectral rolloff percentiles
        try:
            rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features['rolloff_25'] = np.percentile(rolloff, 25)
            features['rolloff_75'] = np.percentile(rolloff, 75)
        except Exception:
            features['rolloff_25'] = features.get('rolloff_mean', 0.0)
            features['rolloff_75'] = features.get('rolloff_mean', 0.0)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features['contrast_mean'] = np.mean(contrast, axis=1)
        features['contrast_std'] = np.std(contrast, axis=1)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features['chroma_mean'] = np.mean(chroma, axis=1)
        features['chroma_std'] = np.std(chroma, axis=1)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        features['mel_mean'] = np.mean(mel_spec)
        features['mel_25'] = np.percentile(mel_spec, 25)
        features['mel_75'] = np.percentile(mel_spec, 75)
        # Duration
        features['duration'] = len(y) / sr
        # Basic stats
        features['audio_mean'] = np.mean(np.abs(y))
        features['audio_std'] = np.std(y)
        # Tempo / rhythm
        try:
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            features['tempo'] = tempo
            features['n_beats'] = len(beats)
        except Exception:
            features['tempo'] = 0.0
            features['n_beats'] = 0
        # Pitch estimate (YIN) - may contain NaNs
        try:
            f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr)
            features['f0_mean'] = np.nanmean(f0)
            features['f0_std'] = np.nanstd(f0)
        except Exception:
            features['f0_mean'] = 0.0
            features['f0_std'] = 0.0
        # Harmonic / percussive energy ratio
        try:
            y_h, y_p = librosa.effects.hpss(y)
            h_energy = np.sum(np.abs(y_h))
            p_energy = np.sum(np.abs(y_p))
            features['harmonic_percussive_ratio'] = h_energy / (p_energy + 1e-9)
        except Exception:
            features['harmonic_percussive_ratio'] = 0.0
        # Voice activity ratio (VAD-like) using short energy threshold
        try:
            intervals = librosa.effects.split(y, top_db=30)
            voiced_len = sum((e - s) for s, e in intervals)
            features['voiced_ratio'] = voiced_len / max(1, len(y))
            # voiced-frame MFCC aggregations
            try:
                voiced_idx = np.concatenate([np.arange(s, e) for s, e in intervals])
                if len(voiced_idx) > 0:
                    # convert frame indices to mfcc frame indices (hop_length default used by mfcc)
                    # approximate: mfcc frames are shorter; map by ratio
                    n_frames = mfccs.shape[1]
                    samples_per_frame = max(1, len(y) // n_frames)
                    # compute boolean mask of frames considered voiced
                    frame_mask = []
                    for i in range(n_frames):
                        start = i * samples_per_frame
                        end = min(len(y), (i+1) * samples_per_frame)
                        frame_mask.append(np.any((voiced_idx >= start) & (voiced_idx < end)))
                    frame_mask = np.asarray(frame_mask, dtype=bool)
                    if frame_mask.sum() > 0:
                        vm = mfccs[:, frame_mask]
                        features['voiced_mfcc_mean'] = np.mean(vm, axis=1)
                        features['voiced_mfcc_std'] = np.std(vm, axis=1)
                        features['voiced_mfcc_25'] = np.percentile(vm, 25, axis=1)
                        features['voiced_mfcc_75'] = np.percentile(vm, 75, axis=1)
                    else:
                        features['voiced_mfcc_mean'] = np.mean(mfccs, axis=1)
                        features['voiced_mfcc_std'] = np.std(mfccs, axis=1)
                        features['voiced_mfcc_25'] = np.percentile(mfccs, 25, axis=1)
                        features['voiced_mfcc_75'] = np.percentile(mfccs, 75, axis=1)
                else:
                    features['voiced_mfcc_mean'] = np.mean(mfccs, axis=1)
                    features['voiced_mfcc_std'] = np.std(mfccs, axis=1)
                    features['voiced_mfcc_25'] = np.percentile(mfccs, 25, axis=1)
                    features['voiced_mfcc_75'] = np.percentile(mfccs, 75, axis=1)
            except Exception:
                features['voiced_mfcc_mean'] = np.mean(mfccs, axis=1)
                features['voiced_mfcc_std'] = np.std(mfccs, axis=1)
                features['voiced_mfcc_25'] = np.percentile(mfccs, 25, axis=1)
                features['voiced_mfcc_75'] = np.percentile(mfccs, 75, axis=1)
        except Exception:
            features['voiced_ratio'] = 0.0
        return features
    except Exception as e:
        logger.warning(f"Failed to extract {audio_path}: {e}")
        return None


def features_to_vector(features):
    vector = []
    for key in sorted(features.keys()):
        value = features[key]
        if isinstance(value, (list, np.ndarray)):
            vector.extend(np.asarray(value).ravel().tolist())
        else:
            vector.append(value)
    return np.array(vector)


def expand_feature_names_from_dict(features):
    names = []
    for key in sorted(features.keys()):
        value = features[key]
        if isinstance(value, (list, np.ndarray)):
            arr = np.asarray(value).ravel()
            if arr.ndim == 1 and arr.size > 1:
                for i in range(arr.size):
                    names.append(f"{key}_{i}")
            else:
                names.append(key)
        else:
            names.append(key)
    return names


def extract_all_features(df, audio_dir, is_train=True):
    feats = []
    labels = []
    filenames = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc='Extracting'):
        filename = row['filename'] if 'filename' in row else row.iloc[0]
        if not filename.endswith('.wav'):
            filename = f"{filename}.wav"
        path = os.path.join(audio_dir, filename)
        if not os.path.exists(path):
            logger.warning(f"Missing: {path}")
            continue
        f = extract_audio_features(path, sr=CONFIG['sr'], n_mfcc=CONFIG['n_mfcc'])
        if f is None:
            continue
        feats.append(features_to_vector(f))
        filenames.append(filename.replace('.wav',''))
        if is_train:
            labels.append(row['label'] if 'label' in row else row.iloc[1])
    X = np.array(feats)
    if is_train:
        y = np.array(labels)
        return X, y, filenames
    return X, filenames

# ------------------- Transformers -------------------
class PercentileCappingTransformer(BaseEstimator, TransformerMixin):
    """Clip features to [lower_q, upper_q] percentiles to reduce outlier impact."""
    def __init__(self, lower_q=1, upper_q=99):
        self.lower_q = lower_q
        self.upper_q = upper_q
    def fit(self, X, y=None):
        self.low_ = np.percentile(X, self.lower_q, axis=0)
        self.high_ = np.percentile(X, self.upper_q, axis=0)
        return self
    def transform(self, X):
        Xc = np.clip(X, self.low_, self.high_)
        return Xc


class CorrelationFeatureSelector(BaseEstimator, TransformerMixin):
    """Select features by correlation with the target variable.
    threshold: keep features with |corr| >= threshold. If threshold <= 1, it's treated as absolute value threshold; if >1, it's percentile (top k% by absolute correlation).
    You can alternatively set `k` to keep top-k features by absolute correlation.
    """
    def __init__(self, threshold=0.0, k=None):
        self.threshold = threshold
        self.k = k
    def fit(self, X, y=None):
        if y is None:
            raise ValueError('y is required for CorrelationFeatureSelector')
        # compute correlation per feature
        corrs = []
        for j in range(X.shape[1]):
            try:
                c = pearsonr(X[:, j], y)[0]
                if np.isnan(c):
                    c = 0.0
            except Exception:
                c = 0.0
            corrs.append(c)
        self.corrs_ = np.array(corrs)
        abs_corr = np.abs(self.corrs_)
        if self.k is not None and isinstance(self.k, int) and self.k > 0:
            order = np.argsort(-abs_corr)
            mask = np.zeros_like(abs_corr, dtype=bool)
            k_keep = min(self.k, X.shape[1])
            mask[order[:k_keep]] = True
            self.mask_ = mask
            return self
        if self.threshold > 1:  # percentile
            k = int(self.threshold)
            # threshold as number of features to keep
            # k is percentile e.g. 50 => top 50% of features
            pct = self.threshold if self.threshold <= 100 else 100
            cutoff = np.percentile(abs_corr, 100-pct)
            self.mask_ = abs_corr >= cutoff
        else:
            cutoff = self.threshold
            self.mask_ = abs_corr >= cutoff
        # avoid empty mask
        if np.sum(self.mask_) == 0:
            # keep top 20 features
            order = np.argsort(-abs_corr)
            k_keep = min(20, X.shape[1])
            mask = np.zeros_like(abs_corr, dtype=bool)
            mask[order[:k_keep]] = True
            self.mask_ = mask
        return self
    def transform(self, X):
        return X[:, self.mask_]
    def get_support(self):
        return self.mask_

# ------------------- Utilities -------------------

def pearson_scorer_func(y_true, y_pred):
    try:
        return pearsonr(y_true, y_pred)[0]
    except Exception:
        return 0.0

pearson_scorer = make_scorer(lambda y_true, y_pred: pearson_scorer_func(y_true, y_pred), greater_is_better=True)


def rmse_score(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

neg_rmse_scorer = make_scorer(lambda y_true, y_pred: -rmse_score(y_true, y_pred), greater_is_better=True)

# ------------------- Main tuned pipeline -------------------

def build_pipeline(estimator, corr_threshold=0.0, cap_lower=1, cap_upper=99):
    steps = []
    steps.append(('cap', PercentileCappingTransformer(lower_q=cap_lower, upper_q=cap_upper)))
    steps.append(('impute', 'passthrough'))
    steps.append(('scaler', RobustScaler()))
    steps.append(('corr_select', CorrelationFeatureSelector(threshold=corr_threshold)))
    steps.append(('model', estimator))
    return Pipeline(steps)


def tune_and_evaluate(X, y):
    # Setup CV
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    models = {}
    scoring = {'pearson': pearson_scorer, 'neg_rmse': neg_rmse_scorer}

    # Ridge
    ridge = Ridge(random_state=42)
    ridge_pipe = build_pipeline(ridge)
    ridge_params = {
        'corr_select__threshold': [0.01, 0.02, 0.05, 0.1],
        'corr_select__k': [20, 50, 100, None],
        'model__alpha': [0.1, 1.0, 10.0, 50.0]
    }
    gs_ridge = GridSearchCV(ridge_pipe, ridge_params, scoring=scoring, refit='pearson', cv=cv, n_jobs=-1, verbose=0)
    gs_ridge.fit(X, y)
    models['ridge'] = gs_ridge

    # ElasticNet
    enet = ElasticNet(random_state=42, max_iter=2000)
    enet_pipe = build_pipeline(enet)
    enet_params = {
        'corr_select__threshold': [0.01, 0.02, 0.05],
        'corr_select__k': [20, 50, 100, None],
        'model__alpha': [0.001, 0.01, 0.1, 1.0],
        'model__l1_ratio': [0.1, 0.5, 0.9]
    }
    gs_enet = GridSearchCV(enet_pipe, enet_params, scoring=scoring, refit='pearson', cv=cv, n_jobs=-1, verbose=0)
    gs_enet.fit(X, y)
    models['elasticnet'] = gs_enet

    # Random Forest
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    rf_pipe = build_pipeline(rf)
    # If Optuna results are present, use those as single-option grids
    if OPTUNA_RESULTS and OPTUNA_RESULTS.get('rf'):
        rp = OPTUNA_RESULTS['rf']['best_params']
        logger.info(f"Applying Optuna RF params: {rp}")
        rf_params = {
            'corr_select__threshold': [0.01, 0.02, 0.05],
            'corr_select__k': [20, 50, 100, None],
            'model__n_estimators': [rp.get('n_estimators', 100)],
            'model__max_depth': [rp.get('max_depth', None)],
            'model__min_samples_leaf': [rp.get('min_samples_leaf', 1)],
            'model__min_samples_split': [rp.get('min_samples_split', 2)],
            'model__max_features': [rp.get('max_features', None)]
        }
    else:
        rf_params = {
            'corr_select__threshold': [0.01, 0.02, 0.05],
            'corr_select__k': [20, 50, 100, None],
            'model__n_estimators': [100, 200],
            'model__max_depth': [6, 10, 20, None],
            'model__min_samples_leaf': [1, 2, 4]
        }
    gs_rf = GridSearchCV(rf_pipe, rf_params, scoring=scoring, refit='pearson', cv=cv, n_jobs=-1, verbose=0)
    gs_rf.fit(X, y)
    models['rf'] = gs_rf

    # LightGBM / GBM
    if has_lgbm:
        lgbm = LGBMRegressor(random_state=42)
        lgbm_pipe = build_pipeline(lgbm)
        if OPTUNA_RESULTS and OPTUNA_RESULTS.get('lgbm'):
            lp = OPTUNA_RESULTS['lgbm']['best_params']
            logger.info(f"Applying Optuna LGBM params: {lp}")
            lgbm_params = {
                'corr_select__threshold': [0.01, 0.02, 0.05],
                'corr_select__k': [20, 50, 100, None],
                'model__n_estimators': [lp.get('n_estimators', 100)],
                'model__learning_rate': [lp.get('learning_rate', 0.1)],
                'model__max_depth': [lp.get('max_depth', -1)],
                'model__num_leaves': [lp.get('num_leaves', 31)],
            }
        else:
            lgbm_params = {
                'corr_select__threshold': [0.01, 0.02, 0.05],
                'corr_select__k': [20, 50, 100, None],
                'model__n_estimators': [100, 200],
                'model__learning_rate': [0.01, 0.05, 0.1],
                'model__max_depth': [-1, 3, 6]
            }
        gs_lgbm = GridSearchCV(lgbm_pipe, lgbm_params, scoring=scoring, refit='pearson', cv=cv, n_jobs=-1, verbose=0)
        gs_lgbm.fit(X, y)
        models['lgbm'] = gs_lgbm

    # Evaluate CV predictive performance per model using cross_val_predict
    perf = {}
    for name, g in models.items():
        # cross-validated predictions with the best estimator
        best_est = g.best_estimator_
        y_pred_cv = cross_val_predict(best_est, X, y, cv=cv, n_jobs=-1)
        pear = pearsonr(y, y_pred_cv)[0]
        rmse = rmse_score(y, y_pred_cv)
        perf[name] = {'pearson': pear, 'rmse': rmse, 'best_params': (g.best_params_ if hasattr(g, 'best_params_') else {})}
        logger.info(f"Model {name} CV Pearson: {pear:.4f}, RMSE: {rmse:.4f}")

    return models, perf


def build_weighted_ensemble(models_perf, models_preds):
    # models_perf: dict of {name: {'pearson': r, 'rmse': rmse}}
    # models_preds: dict of {name: predictions array for test or val}
    # compute weights proportional to positive Pearson and inversely to rmse
    weights = {}
    for k, v in models_perf.items():
        r = max(0.0, v['pearson'])  # only positive correlations
        inv_rmse = 1.0 / (v['rmse'] + 1e-6)
        w = r * inv_rmse
        weights[k] = w
    # normalize
    total = sum(weights.values())
    if total <= 0:
        # fallback to equal weights
        n = len(weights)
        weights = {k: 1.0/n for k in weights}
    else:
        weights = {k: v/total for k, v in weights.items()}
    # weighted predictions
    keys = list(models_preds.keys())
    preds = None
    for k in keys:
        w = weights[k]
        p = models_preds[k]
        if preds is None:
            preds = w * p
        else:
            preds += w * p
    return preds, weights


def get_feature_names_from_example(audio_dir, sample_filename=None):
    # Attempt to infer feature names by extracting features from a single file
    files = []
    if sample_filename:
        files = [os.path.join(audio_dir, sample_filename)]
    else:
        for root, dirs, fnames in os.walk(audio_dir):
            for f in fnames:
                if f.lower().endswith('.wav'):
                    files.append(os.path.join(root, f))
                    break
            if files:
                break
    if not files:
        return None
    ex = extract_audio_features(files[0], sr=CONFIG['sr'], n_mfcc=CONFIG['n_mfcc'])
    if ex is None:
        return None
    # produce names in same sorted order as features_to_vector
    keys = sorted(ex.keys())
    names = []
    for k in keys:
        v = ex[k]
        if isinstance(v, (list, np.ndarray)):
            # expand as k_0, k_1, ...
            arr = np.asarray(v).ravel()
            for i in range(arr.size):
                names.append(f"{k}_{i}")
        else:
            names.append(k)
    return names


def analyze_feature_importances(X, y, feature_names, outpath):
    """Compute Pearson correlation per feature and model importances (RF/LGBM) and save CSV."""
    import pandas as pd
    # Pearson per feature
    pearsons = []
    for j in range(X.shape[1]):
        try:
            p = pearsonr(X[:, j], y)[0]
            if np.isnan(p):
                p = 0.0
        except Exception:
            p = 0.0
        pearsons.append(p)
    df = pd.DataFrame({'feature': feature_names, 'pearson': pearsons})
    # RandomForest importances
    try:
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        df['rf_importance'] = rf.feature_importances_
    except Exception:
        df['rf_importance'] = 0.0
    # LGBM importances
    if has_lgbm:
        try:
            lgb = LGBMRegressor(n_estimators=200, random_state=42)
            lgb.fit(X, y)
            df['lgbm_importance'] = lgb.feature_importances_
        except Exception:
            df['lgbm_importance'] = 0.0
    else:
        df['lgbm_importance'] = 0.0
    # rank and save
    df['avg_rank'] = df[['pearson', 'rf_importance', 'lgbm_importance']].rank(ascending=False).mean(axis=1)
    df = df.sort_values('avg_rank', ascending=False)
    df.to_csv(outpath, index=False)
    return df


def compute_thresholds_from_val(y_true, pred):
    # compute class-wise means and take midpoints as thresholds between consecutive classes
    class_means = {}
    for k in np.unique(y_true):
        class_means[int(k)] = np.mean(pred[y_true == k])
    # fill missing classes
    means = [class_means.get(i, np.nan) for i in range(1, 6)]
    # interpolate missing values
    for i in range(5):
        if np.isnan(means[i]):
            left = next((means[j] for j in range(i-1, -1, -1) if not np.isnan(means[j])), None)
            right = next((means[j] for j in range(i+1, 5) if not np.isnan(means[j])), None)
            if left is None:
                means[i] = right
            elif right is None:
                means[i] = left
            else:
                means[i] = (left + right) / 2.0
    thresholds = []
    for i in range(4):
        thresholds.append((means[i] + means[i+1]) / 2.0)
    return thresholds


def find_optimal_thresholds(ensemble_continuous_pred, y_true, cv=5):
    """Cross-validated search for optimal thresholds that convert continuous predictions
    to discrete labels {1,2,3,4,5}, optimizing Pearson correlation.
    Returns: best_thresholds, best_cv_pearson, best_cv_rmse, oof_predictions
    """
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    y_int = np.clip(np.rint(y_true).astype(int), 1, 5)
    oof_preds_full = np.zeros_like(y_int, dtype=int)
    fold_pearsons = []
    fold_thresholds = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(ensemble_continuous_pred)):
        # compute class means on training fold
        y_train = y_int[train_idx]
        pred_train = ensemble_continuous_pred[train_idx]
        class_means = {}
        for k in np.unique(y_train):
            class_means[int(k)] = np.mean(pred_train[y_train == k])
        # build thresholds from class means
        means = [class_means.get(i, np.nan) for i in range(1, 6)]
        for i in range(5):
            if np.isnan(means[i]):
                left = next((means[j] for j in range(i-1, -1, -1) if not np.isnan(means[j])), None)
                right = next((means[j] for j in range(i+1, 5) if not np.isnan(means[j])), None)
                if left is None:
                    means[i] = right if right is not None else np.mean(pred_train)
                elif right is None:
                    means[i] = left
                else:
                    means[i] = (left + right) / 2.0
        thresholds = [(means[i] + means[i+1]) / 2.0 for i in range(4)]
        fold_thresholds.append(thresholds)
        # apply to validation fold
        pred_val = ensemble_continuous_pred[val_idx]
        def apply_thresholds(preds, thresholds):
            out = np.ones_like(preds, dtype=int)
            t = thresholds
            out[preds > t[0]] = 2
            out[preds > t[1]] = 3
            out[preds > t[2]] = 4
            out[preds > t[3]] = 5
            return out
        y_val_pred = apply_thresholds(pred_val, thresholds)
        oof_preds_full[val_idx] = y_val_pred
        try:
            pear = pearsonr(y_int[val_idx], y_val_pred)[0]
        except Exception:
            pear = 0.0
        fold_pearsons.append(pear)
    # average thresholds across folds
    avg_thresholds = np.mean(fold_thresholds, axis=0)
    best_cv_pearson = np.mean(fold_pearsons)
    best_cv_rmse = rmse_score(y_int, oof_preds_full)
    return avg_thresholds, best_cv_pearson, best_cv_rmse, oof_preds_full


def main():
    parser = argparse.ArgumentParser(description='Improve regression models')
    parser.add_argument('--stack', action='store_true', help='Use stacking ensemble (StackingRegressor)')
    parser.add_argument('--ordinal', action='store_true', help='Use classifier-based ordinal/discrete mapping for final predictions')
    args = parser.parse_args()
    logger.info('Loading data and extracting features...')
    train_df = pd.read_csv(CONFIG['train_csv'])
    test_df = pd.read_csv(CONFIG['test_csv'])

    X_train, y_train, train_filenames = extract_all_features(train_df, CONFIG['audio_dir'], is_train=True)
    X_test, test_filenames = extract_all_features(test_df, CONFIG['audio_dir'], is_train=False)

    logger.info(f"Features shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Check for missing values
    if np.isnan(X_train).any():
        logger.info('Imputing missing values in X_train with column medians')
        col_med = np.nanmedian(X_train, axis=0)
        inds = np.where(np.isnan(X_train))
        X_train[inds] = np.take(col_med, inds[1])
    if np.isnan(X_test).any():
        logger.info('Imputing missing values in X_test with column medians')
        col_med = np.nanmedian(X_test, axis=0)
        inds = np.where(np.isnan(X_test))
        X_test[inds] = np.take(col_med, inds[1])

    # Target transformation if skewed
    from scipy.stats import skew
    t_skew = skew(y_train)
    transform_target = False
    if abs(t_skew) > 0.5:
        logger.info(f"Target skew detected: {t_skew:.3f}, applying log1p transform")
        y_train_trans = np.log1p(y_train)
        transform_target = True
    else:
        y_train_trans = y_train

    # Handle outliers (cap percentiles) via pipeline step
    # Feature selection and CV tuning
    models, perf = tune_and_evaluate(X_train, y_train_trans)

    # Save out best models
    for name, obj in models.items():
        best_est = obj.best_estimator_
        path = Path(CONFIG['model_dir']) / f"{name}_best_improved.pkl"
        with open(path, 'wb') as f:
            pickle.dump(best_est, f)
        logger.info(f"Saved model: {path}")

    # Infer feature names from a sample audio file (to map importances)
    feature_names = None
    try:
        sample_row = train_df.iloc[0]
        filename = sample_row['filename'] if 'filename' in sample_row else sample_row.iloc[0]
        if not filename.endswith('.wav'):
            filename = f"{filename}.wav"
        sample_path = os.path.join(CONFIG['audio_dir'], filename)
        sample_feat = extract_audio_features(sample_path, sr=CONFIG['sr'], n_mfcc=CONFIG['n_mfcc'])
        if sample_feat is not None:
            feature_names = expand_feature_names_from_dict(sample_feat)
            with open(Path(CONFIG['output_dir']) / 'feature_names.json', 'w', encoding='utf-8') as fnf:
                json.dump(feature_names, fnf)
            logger.info(f"Inferred and saved {len(feature_names)} feature names to outputs/feature_names.json")
    except Exception as e:
        logger.warning(f"Failed to infer feature names: {e}")

    # Get CV predictions for each best estimator on training set
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    preds_cv = {}
    for name, g in models.items():
        best_est = g.best_estimator_
        y_pred_cv = cross_val_predict(best_est, X_train, y_train_trans, cv=cv, n_jobs=-1)
        # invert target transform if needed
        if transform_target:
            # inverse of log1p is expm1
            y_pred_cv_inv = np.expm1(y_pred_cv)
            preds_cv[name] = y_pred_cv_inv
        else:
            preds_cv[name] = y_pred_cv

    # Compute metrics across models on original target scale
    results = {}
    for name, pred in preds_cv.items():
        r = pearsonr(y_train, pred)[0]
        rmse = rmse_score(y_train, pred)
        results[name] = {'pearson': r, 'rmse': rmse}
        logger.info(f"Final CV metrics for {name}: Pearson: {r:.4f}, RMSE: {rmse:.4f}")

    # Train models on full data and generate test predictions
    models_preds = {}
    train_preds_full = {}
    for name, g in models.items():
        best_est = g.best_estimator_
        # fit on full training data
        if transform_target:
            best_est.fit(X_train, y_train_trans)
            # predict and invert
            y_test_pred = best_est.predict(X_test)
            y_test_pred = np.expm1(y_test_pred)
            # compute train metrics
            y_train_pred_full = best_est.predict(X_train)
            y_train_pred_full = np.expm1(y_train_pred_full)
        else:
            best_est.fit(X_train, y_train)
            y_test_pred = best_est.predict(X_test)
            # compute train metrics
            y_train_pred_full = best_est.predict(X_train)
        models_preds[name] = y_test_pred
        train_preds_full[name] = y_train_pred_full
        # Save predictions for debugging
        with open(Path(CONFIG['output_dir'])/f"preds_{name}.npy", 'wb') as f:
            np.save(f, y_test_pred)

    # Weighted ensemble
    ensemble_pred, weights = build_weighted_ensemble(results, models_preds)
    logger.info(f"Ensemble weights: {weights}")

    # Feature importances: map back to original feature names where possible
    try:
        if feature_names is not None:
            for name, g in models.items():
                try:
                    est = g.best_estimator_
                    corr = est.named_steps.get('corr_select', None)
                    model_step = est.named_steps.get('model', None)
                    if corr is None or model_step is None:
                        continue
                    mask = corr.get_support()
                    selected_names = [n for n, m in zip(feature_names, mask) if m]
                    imp_vals = None
                    if hasattr(model_step, 'feature_importances_'):
                        imp_vals = model_step.feature_importances_
                    elif hasattr(model_step, 'coef_'):
                        coef = np.asarray(model_step.coef_).ravel()
                        imp_vals = np.abs(coef)
                    if imp_vals is not None and len(imp_vals) == len(selected_names):
                        df_imp = pd.DataFrame({'feature': selected_names, 'importance': imp_vals})
                        df_imp = df_imp.sort_values('importance', ascending=False)
                        outp = Path(CONFIG['output_dir']) / f'feature_importances_{name}.csv'
                        df_imp.to_csv(outp, index=False)
                        logger.info(f"Wrote feature importances to {outp}")
                except Exception:
                    continue
    except Exception as e:
        logger.warning(f"Feature importance extraction failed: {e}")

    # Optionally use stacking meta-learner
    if hasattr(args, 'stack') and args.stack:
        logger.info('Building StackingRegressor as an alternate ensemble')
        base_estimators = []
        for name, g in models.items():
            # use the fitted estimator as a pipeline (copy best_estimator_)
            est = g.best_estimator_
            # make tuple name
            base_estimators.append((name, est))
        # Meta learner
        from sklearn.linear_model import Ridge as RidgeMeta
        from sklearn.ensemble import StackingRegressor
        meta = RidgeMeta()
        stacking = StackingRegressor(estimators=base_estimators, final_estimator=meta, cv=5, n_jobs=-1, passthrough=False)
        # Tune the meta-learner alpha via GridSearchCV to avoid over/under-regularization
        from sklearn.model_selection import GridSearchCV
        gs = GridSearchCV(stacking, param_grid={'final_estimator__alpha': [0.01, 0.1, 1.0, 10.0]}, scoring=pearson_scorer, refit='pearson', cv=5, n_jobs=-1)
        if transform_target:
            gs.fit(X_train, y_train_trans)
            stacking_pred_test = gs.predict(X_test)
            stacking_pred_test = np.expm1(stacking_pred_test)
            stacking_cv_pred = cross_val_predict(gs.best_estimator_, X_train, y_train_trans, cv=5, n_jobs=-1)
            stacking_cv_pred = np.expm1(stacking_cv_pred)
        else:
            gs.fit(X_train, y_train)
            stacking_pred_test = gs.predict(X_test)
            stacking_cv_pred = cross_val_predict(gs.best_estimator_, X_train, y_train, cv=5, n_jobs=-1)
        stacking_pearson = pearsonr(y_train, stacking_cv_pred)[0]
        stacking_rmse = rmse_score(y_train, stacking_cv_pred)
        logger.info(f"Stacking CV metrics: Pearson={stacking_pearson:.4f}, RMSE={stacking_rmse:.4f}")
        # Also try an LGBM meta-learner (use Optuna params if available) and pick the better meta by CV
        stacking_candidates = {'ridge': {'estimator': gs.best_estimator_, 'pearson': stacking_pearson, 'rmse': stacking_rmse, 'test_pred': stacking_pred_test}}
        if has_lgbm:
            try:
                lp = OPTUNA_RESULTS.get('lgbm', {}).get('best_params', {})
                meta_lgbm = LGBMRegressor(random_state=42,
                                         n_estimators=lp.get('n_estimators', 100),
                                         learning_rate=lp.get('learning_rate', 0.1),
                                         num_leaves=lp.get('num_leaves', 31),
                                         max_depth=lp.get('max_depth', -1))
                stacking_lgbm = StackingRegressor(estimators=base_estimators, final_estimator=meta_lgbm, cv=5, n_jobs=-1, passthrough=False)
                # CV-pred for comparison
                if transform_target:
                    stacking_lgbm_cv = cross_val_predict(stacking_lgbm, X_train, y_train_trans, cv=5, n_jobs=-1)
                    stacking_lgbm_cv = np.expm1(stacking_lgbm_cv)
                else:
                    stacking_lgbm_cv = cross_val_predict(stacking_lgbm, X_train, y_train, cv=5, n_jobs=-1)
                lgbm_meta_pear = pearsonr(y_train, stacking_lgbm_cv)[0]
                lgbm_meta_rmse = rmse_score(y_train, stacking_lgbm_cv)
                # fit on full and predict test
                if transform_target:
                    stacking_lgbm.fit(X_train, y_train_trans)
                    stacking_lgbm_test_pred = stacking_lgbm.predict(X_test)
                    stacking_lgbm_test_pred = np.expm1(stacking_lgbm_test_pred)
                else:
                    stacking_lgbm.fit(X_train, y_train)
                    stacking_lgbm_test_pred = stacking_lgbm.predict(X_test)
                stacking_candidates['lgbm_meta'] = {'estimator': stacking_lgbm, 'pearson': lgbm_meta_pear, 'rmse': lgbm_meta_rmse, 'test_pred': stacking_lgbm_test_pred}
                logger.info(f"LGBM meta CV: Pearson={lgbm_meta_pear:.4f}, RMSE={lgbm_meta_rmse:.4f}")
            except Exception as e:
                logger.warning(f"LGBM meta fit failed: {e}")
        # choose best candidate by Pearson
        best_meta = max(stacking_candidates.items(), key=lambda x: x[1]['pearson'])[0]
        logger.info(f"Selected stacking meta: {best_meta} with Pearson={stacking_candidates[best_meta]['pearson']:.4f}")
        ensemble_pred = stacking_candidates[best_meta]['test_pred']

    # Build ensemble CV preds for threshold estimation
    # compute ensemble CV pred from preds_cv
    ensemble_cv_pred = None
    for k, v in preds_cv.items():
        w = weights.get(k, 0)
        if ensemble_cv_pred is None:
            ensemble_cv_pred = w * np.asarray(v)
        else:
            ensemble_cv_pred += w * np.asarray(v)

    # Compute thresholds using validation (ensemble_cv_pred) OR use ordinal-aware threshold optimization
    ensemble_pred_int = None
    if hasattr(args, 'ordinal') and args.ordinal:
        logger.info('Optimizing ordinal thresholds via cross-validation')
        # use ensemble CV predictions to find optimal threshold boundaries
        try:
            opt_thresholds, ord_pear, ord_rmse, ord_oof_preds = find_optimal_thresholds(ensemble_cv_pred, y_train, cv=5)
            logger.info(f"Ordinal threshold optimization CV: Pearson={ord_pear:.4f}, RMSE={ord_rmse:.4f}")
            # apply optimized thresholds to test predictions
            ensemble_pred_clipped = np.clip(ensemble_pred, 0, 5)
            def apply_thresholds(preds, thresholds):
                out = np.ones_like(preds, dtype=int)
                t = thresholds
                out[preds > t[0]] = 2
                out[preds > t[1]] = 3
                out[preds > t[2]] = 4
                out[preds > t[3]] = 5
                return out
            ensemble_pred_int = apply_thresholds(ensemble_pred_clipped, opt_thresholds)
            ensemble_pred_int = np.clip(ensemble_pred_int, 1, 5).astype(int)
        except Exception as e:
            logger.warning(f"Ordinal threshold optimization failed: {e}, falling back to simple approach")
            ensemble_pred_int = None
    else:
        # fallback: threshold midpoint approach
        thresholds = compute_thresholds_from_val(y_train, ensemble_cv_pred) if ensemble_cv_pred is not None else None
        # Quantize to {1..5}
        ensemble_pred_clipped = np.clip(ensemble_pred, 0, 5)
        if thresholds is None:
            ensemble_pred_int = np.rint(ensemble_pred_clipped)
        else:
            # apply thresholds vectorized
            def apply_thresholds(preds, thresholds):
                out = np.ones_like(preds, dtype=int)
                t = thresholds
                out[preds > t[0]] = 2
                out[preds > t[1]] = 3
                out[preds > t[2]] = 4
                out[preds > t[3]] = 5
                return out
            ensemble_pred_int = apply_thresholds(ensemble_pred_clipped, thresholds)
        ensemble_pred_int = np.clip(ensemble_pred_int, 1, 5).astype(int)

    # Create submission
    submission_df = pd.DataFrame({'filename': test_filenames})
    submission_df['label'] = ensemble_pred_int
    submission_df.to_csv(ROOT / 'submission.csv', index=False)
    logger.info('Saved submission.csv')

    # Report metrics
    with open(Path(CONFIG['output_dir']) / 'improve_metrics.txt', 'w', encoding='utf-8') as fo:
        fo.write('Model CV Metrics (Pearson & RMSE)\n')
        for name, v in results.items():
            fo.write(f"{name}: Pearson={v['pearson']:.4f}, RMSE={v['rmse']:.4f}\n")
            # write best params
            if name in perf:
                bp = perf[name].get('best_params', {})
                fo.write(f"{name} best_params: {bp}\n")
            # also write train metrics
            if name in train_preds_full:
                try:
                    train_pear = pearsonr(y_train, train_preds_full[name])[0]
                    train_rmse = rmse_score(y_train, train_preds_full[name])
                    fo.write(f"{name} TrainPearson={train_pear:.4f}, TrainRMSE={train_rmse:.4f}\n")
                except Exception:
                    pass
        fo.write('\nEnsemble Weights:\n')
        for k, w in weights.items():
            fo.write(f"{k}: {w:.4f}\n")
    logger.info('Saved metrics to outputs/improve_metrics.txt')
    # Save explanations of steps
    with open(Path(CONFIG['output_dir']) / 'improve_explanations.txt', 'w', encoding='utf-8') as fe:
        fe.write('Why each step helps improve generalization:\n')
        fe.write('- Data cleaning/imputation: removes corrupt or missing values that can bias models.\n')
        fe.write('- Percentile capping: reduces the influence of extreme outliers which can destabilize models.\n')
        fe.write('- Correlation-based feature selection: removes noisy features and focuses models on informative signals, reducing overfitting.\n')
        fe.write('- Robust scaling: reduces effect of outliers and places features on comparable scale for regularized models.\n')
        fe.write('- Target transformation: reduces skew to make regression targets more Gaussian-like, often improving linear models and stability.\n')
        fe.write('- Cross-validation: ensures model generalization is measured reliably and prevents leakage.\n')
        fe.write('- Regularized models & GBM: models with regularization constrain learned weights and reduce variance.\n')
        fe.write('- Weighted ensemble: combines strengths of several models and reduces variance in final predictions.\n')
    logger.info('Saved explanation to outputs/improve_explanations.txt')

if __name__ == '__main__':
    main()
