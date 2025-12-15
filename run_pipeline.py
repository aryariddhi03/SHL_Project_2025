"""
Main pipeline script to run the grammar scoring engine.
This script executes all the steps from the notebook.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pickle
import argparse
import json

# Audio processing
import librosa
import soundfile as sf

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr

# Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Visualization
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Set random seeds
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_STATE)
    torch.backends.cudnn.deterministic = True

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('grammar_scoring_engine')

logger.info("GRAMMAR SCORING ENGINE - PIPELINE EXECUTION")

# CLI arguments
parser = argparse.ArgumentParser(description='Run grammar scoring pipeline')
parser.add_argument('--tuned', action='store_true', help='Use tuned hyperparameters from outputs/tuning_results.json')
args = parser.parse_args()

# Configuration
CONFIG = {
    'audio_dir': 'audio_files',
    'train_csv': 'train.csv',
    'test_csv': 'test.csv',
    'output_dir': 'outputs',
    'model_dir': 'models',
    'sr': 16000,
    'n_mfcc': 13,
    'n_fft': 2048,
    'hop_length': 512,
    'n_mels': 128,
    'max_length': 60,
    'model_type': 'ensemble',
    'test_size': 0.2,
    'batch_size': 32,
    'epochs': 50,  # Reduced for faster execution
    'learning_rate': 0.001,
    'early_stopping_patience': 10
}

# Create directories
for dir_name in [CONFIG['output_dir'], CONFIG['model_dir']]:
    os.makedirs(dir_name, exist_ok=True)

logger.info("[1/8] Configuration set up successfully!")

# Load data
logger.info("[2/8] Loading data...")
train_df = pd.read_csv(CONFIG['train_csv'])
test_df = pd.read_csv(CONFIG['test_csv'])

logger.info(f"Training samples: {len(train_df)}")
logger.info(f"Test samples: {len(test_df)}")
logger.info(f"Training columns: {train_df.columns.tolist()}")

# Feature extraction functions (from notebook)
def extract_audio_features(audio_path, sr=16000, n_mfcc=13, n_fft=2048, hop_length=512, n_mels=128):
    """Extract comprehensive audio features."""
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=CONFIG['max_length'])
        features = {}
        
        # MFCC features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        features['mfcc_max'] = np.max(mfccs, axis=1)
        features['mfcc_min'] = np.min(mfccs, axis=1)
        
        # Mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        features['mel_mean'] = np.mean(mel_spec_db, axis=1)
        features['mel_std'] = np.std(mel_spec_db, axis=1)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length)[0]
        
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)
        features['zcr_mean'] = np.mean(zero_crossing_rate)
        features['zcr_std'] = np.std(zero_crossing_rate)
        
        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
        features['chroma_mean'] = np.mean(chroma, axis=1)
        features['chroma_std'] = np.std(chroma, axis=1)
        
        # Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
        features['tempo'] = tempo
        
        # Tonnetz
        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        features['tonnetz_mean'] = np.mean(tonnetz, axis=1)
        
        # RMS Energy
        rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)
        features['rms_max'] = np.max(rms)
        
        # Audio duration and basic stats
        features['duration'] = len(y) / sr
        features['audio_mean'] = np.mean(np.abs(y))
        features['audio_std'] = np.std(y)
        features['audio_max'] = np.max(np.abs(y))
        
        # Silence ratio
        frame_energy = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
        energy_threshold = np.percentile(frame_energy, 10)
        silence_ratio = np.sum(frame_energy < energy_threshold) / len(frame_energy)
        features['silence_ratio'] = silence_ratio
        
        # Pitch features
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if len(pitch_values) > 0:
            features['pitch_mean'] = np.mean(pitch_values)
            features['pitch_std'] = np.std(pitch_values)
            features['pitch_max'] = np.max(pitch_values)
            features['pitch_min'] = np.min(pitch_values)
        else:
            features['pitch_mean'] = 0
            features['pitch_std'] = 0
            features['pitch_max'] = 0
            features['pitch_min'] = 0
        
        return features
    except Exception as e:
        print(f"Error processing {audio_path}: {str(e)}")
        return None

def features_to_vector(features):
    """Convert features dictionary to flat numpy array."""
    vector = []
    for key in sorted(features.keys()):
        value = features[key]
        if isinstance(value, (list, np.ndarray)):
            vector.extend(value)
        else:
            vector.append(value)
    return np.array(vector)

def extract_all_features(df, audio_dir, label_col='label', is_train=True):
    """Extract features for all audio files."""
    features_list = []
    labels = []
    filenames = []
    
    print(f"Extracting features for {len(df)} files...")
    
    skipped_files = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
        filename = row['filename'] if 'filename' in row else row.iloc[0]
        # Add .wav extension if not present
        if not filename.endswith('.wav'):
            filename = f"{filename}.wav"
        audio_path = os.path.join(audio_dir, filename)
        
        if not os.path.exists(audio_path):
            print(f"Warning: {audio_path} not found!")
            skipped_files.append(filename)
            continue
        
        try:
            features = extract_audio_features(audio_path)
            
            if features is not None:
                feature_vector = features_to_vector(features)
                features_list.append(feature_vector)
                filenames.append(filename.replace('.wav', ''))
                
                if is_train:
                    label = row[label_col] if label_col in row else row.iloc[1]
                    labels.append(label)
        except Exception as e:
            logger.warning(f"Error processing {filename}: {str(e)}")
            skipped_files.append(filename)
            continue
    
    X = np.array(features_list)
    
    if is_train:
        y = np.array(labels)
        logger.info(f"Extraction complete: {len(features_list)} features extracted, {len(skipped_files)} skipped files.")
        return X, y, filenames
    else:
        logger.info(f"Extraction complete: {len(features_list)} features extracted, {len(skipped_files)} skipped files.")
        return X, filenames

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run grammar scoring pipeline')
    parser.add_argument('--tuned', action='store_true', help='Use tuned hyperparameters from outputs/tuning_results.json')
    args = parser.parse_args()

    # Extract features
    logger.info("[3/8] Extracting features from audio files...")
    X_train, y_train, train_filenames = extract_all_features(train_df, CONFIG['audio_dir'], is_train=True)
    logger.info(f"Training features shape: {X_train.shape}")
    logger.info(f"Training labels shape: {y_train.shape}")

    X_test, test_filenames = extract_all_features(test_df, CONFIG['audio_dir'], is_train=False)
    logger.info(f"Test features shape: {X_test.shape}")

    # Feature scaling
    logger.info("[4/8] Scaling features...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Split data
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train_scaled, y_train, test_size=CONFIG['test_size'], random_state=RANDOM_STATE, shuffle=True
    )

    logger.info(f"Training set: {X_train_split.shape[0]}, Validation set: {X_val_split.shape[0]}")

    # Define models
    class GrammarScoringModel(nn.Module):
        def __init__(self, input_dim, hidden_dims=[256, 128, 64], dropout_rate=0.3):
            super(GrammarScoringModel, self).__init__()
            layers = []
            prev_dim = input_dim
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout_rate))
                prev_dim = hidden_dim
            layers.append(nn.Linear(prev_dim, 1))
            self.model = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.model(x).squeeze()

    class AudioDataset(Dataset):
        def __init__(self, X, y=None):
            self.X = torch.FloatTensor(X)
            self.y = torch.FloatTensor(y) if y is not None else None
        
        def __len__(self):
            return len(self.X)
        
        def __getitem__(self, idx):
            if self.y is not None:
                return self.X[idx], self.y[idx]
            else:
                return self.X[idx]

    # Train models
    logger.info("[5/8] Training models...")

    # Random Forest
    logger.info("Training Random Forest...")
    # default params
    rf_params = dict(n_estimators=200, max_depth=20, min_samples_split=5, min_samples_leaf=2)
    if args.tuned:
        tune_path = os.path.join(CONFIG['output_dir'], 'tuning_results.json')
        if os.path.exists(tune_path):
            try:
                with open(tune_path, 'r', encoding='utf-8') as fi:
                    tune = json.load(fi)
                if 'rf' in tune and 'best_params' in tune['rf']:
                    rf_params.update(tune['rf']['best_params'])
                    logger.info(f"Using tuned RF params: {rf_params}")
            except Exception as e:
                logger.warning(f"Error reading tune file: {e}; falling back to defaults")
    rf_model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **rf_params)
    rf_model.fit(X_train_split, y_train_split)
    rf_pred = rf_model.predict(X_val_split)
    rf_rmse = np.sqrt(mean_squared_error(y_val_split, rf_pred))
    rf_pearson, _ = pearsonr(y_val_split, rf_pred)
    logger.info(f"RF - RMSE: {rf_rmse:.4f}, Pearson: {rf_pearson:.4f}")

    # Gradient Boosting
    logger.info("Training Gradient Boosting...")
    # default params
    gbm_params = dict(n_estimators=200, max_depth=6, learning_rate=0.05)
    if args.tuned:
        tune_path = os.path.join(CONFIG['output_dir'], 'tuning_results.json')
        if os.path.exists(tune_path):
            try:
                with open(tune_path, 'r', encoding='utf-8') as fi:
                    tune = json.load(fi)
                if 'gbm' in tune and 'best_params' in tune['gbm']:
                    gbm_params.update(tune['gbm']['best_params'])
                    logger.info(f"Using tuned GBM params: {gbm_params}")
            except Exception as e:
                logger.warning(f"Error reading tune file: {e}; falling back to defaults")
    gbm_model = GradientBoostingRegressor(random_state=RANDOM_STATE, **gbm_params)
    gbm_model.fit(X_train_split, y_train_split)
    gbm_pred = gbm_model.predict(X_val_split)
    gbm_rmse = np.sqrt(mean_squared_error(y_val_split, gbm_pred))
    gbm_pearson, _ = pearsonr(y_val_split, gbm_pred)
    logger.info(f"GBM - RMSE: {gbm_rmse:.4f}, Pearson: {gbm_pearson:.4f}")

    # Neural Network
    logger.info("Training Neural Network...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_dim = X_train_split.shape[1]
    # Default NN config
    nn_hidden = [256, 128, 64]
    nn_lr = CONFIG['learning_rate']
    if args.tuned:
        tune_path = os.path.join(CONFIG['output_dir'], 'tuning_results.json')
        if os.path.exists(tune_path):
            try:
                with open(tune_path, 'r', encoding='utf-8') as fi:
                    tune = json.load(fi)
                if 'nn' in tune and 'nn_best' in tune['nn']:
                    best = tune['nn']['nn_best']
                    hidden_dim = int(best.get('hidden_dim', 128))
                    nn_hidden = [hidden_dim, int(hidden_dim/2) if hidden_dim > 32 else 32]
                    nn_lr = float(best.get('lr', CONFIG['learning_rate']))
                    logger.info(f"Using tuned NN params: hidden={nn_hidden}, lr={nn_lr}")
            except Exception as e:
                logger.warning(f"Error reading NN tune params: {e}; using defaults")

    nn_model = GrammarScoringModel(input_dim, hidden_dims=nn_hidden).to(device)

    train_dataset = AudioDataset(X_train_split, y_train_split)
    val_dataset = AudioDataset(X_val_split, y_val_split)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(nn_model.parameters(), lr=nn_lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    # Track training history for plotting
    train_losses_history = []
    val_losses_history = []

    for epoch in range(CONFIG['epochs']):
        # Training
        nn_model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            predictions = nn_model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        train_losses_history.append(train_loss)
        
        # Validation
        nn_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                predictions = nn_model(batch_X)
                loss = criterion(predictions, batch_y)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_losses_history.append(val_loss)
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = nn_model.state_dict().copy()
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{CONFIG['epochs']} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_model_state is not None:
        nn_model.load_state_dict(best_model_state)

    nn_model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val_split).to(device)
        nn_pred = nn_model(X_val_tensor).cpu().numpy()
    nn_rmse = np.sqrt(mean_squared_error(y_val_split, nn_pred))
    nn_pearson, _ = pearsonr(y_val_split, nn_pred)
    print(f"NN - RMSE: {nn_rmse:.4f}, Pearson: {nn_pearson:.4f}")

    # Ensemble
    ensemble_pred = np.mean([rf_pred, gbm_pred, nn_pred], axis=0)
    ensemble_rmse = np.sqrt(mean_squared_error(y_val_split, ensemble_pred))
    ensemble_pearson, _ = pearsonr(y_val_split, ensemble_pred)
    print(f"\nEnsemble - RMSE: {ensemble_rmse:.4f}, Pearson: {ensemble_pearson:.4f}")

    models = {'rf': rf_model, 'gbm': gbm_model, 'nn': nn_model}

    # Evaluate on full training set
    logger.info("[6/8] Evaluating on full training set...")
    train_rf_pred = rf_model.predict(X_train_scaled)
    train_gbm_pred = gbm_model.predict(X_train_scaled)
    nn_model.eval()
    with torch.no_grad():
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
        train_nn_pred = nn_model(X_train_tensor).cpu().numpy()
    train_predictions = np.mean([train_rf_pred, train_gbm_pred, train_nn_pred], axis=0)

    train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
    train_pearson, _ = pearsonr(y_train, train_predictions)

    print("="*70)
    print("TRAINING DATA METRICS (REQUIRED FOR SUBMISSION)")
    print("="*70)
    print(f"Training RMSE: {train_rmse:.4f}")
    print(f"Training Pearson Correlation: {train_pearson:.4f}")
    print("="*70)

    # -----------------------------
    # Generate and save evaluation plots
    # -----------------------------
    print('\n[9/9] Generating evaluation plots...')
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    try:
        # Validation predictions plot
        plt.figure(figsize=(6,6))
        plt.scatter(y_val_split, ensemble_pred, alpha=0.6)
        mn, mx = min(y_val_split.min(), ensemble_pred.min()), max(y_val_split.max(), ensemble_pred.max())
        plt.plot([mn, mx], [mn, mx], color='k', linestyle='--')
        plt.xlabel('True')
        plt.ylabel('Predicted')
        plt.title(f'Validation Predictions (RMSE={ensemble_rmse:.3f})')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG['output_dir'], 'validation_predictions.png'), dpi=300, bbox_inches='tight')

        # Training predictions plot
        plt.figure(figsize=(6,6))
        plt.scatter(y_train, train_predictions, alpha=0.6)
        mn, mx = min(y_train.min(), train_predictions.min()), max(y_train.max(), train_predictions.max())
        plt.plot([mn, mx], [mn, mx], color='k', linestyle='--')
        plt.xlabel('True')
        plt.ylabel('Predicted')
        plt.title(f'Training Predictions (RMSE={train_rmse:.3f})')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG['output_dir'], 'training_predictions.png'), dpi=300, bbox_inches='tight')

        # Training history plot (if available)
        if train_losses_history and val_losses_history:
            plt.figure(figsize=(6,4))
            plt.plot(range(1, len(train_losses_history)+1), train_losses_history, label='Train Loss')
            plt.plot(range(1, len(val_losses_history)+1), val_losses_history, label='Val Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss (MSE)')
            plt.legend()
            plt.title('Neural Network Training History')
            plt.tight_layout()
            plt.savefig(os.path.join(CONFIG['output_dir'], 'training_history.png'), dpi=300, bbox_inches='tight')

        # Distribution comparison: true vs predicted on training set
        plt.figure(figsize=(6,4))
        sns.kdeplot(y_train, label='True', fill=True)
        sns.kdeplot(train_predictions, label='Predicted', fill=True)
        plt.legend()
        plt.title('Distribution Comparison (Train True vs Predicted)')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG['output_dir'], 'distribution_comparison.png'), dpi=300, bbox_inches='tight')
        print('Saved evaluation plots to outputs/')
    except Exception as e:
        print('Error saving plots:', e)

    # Generate test predictions
    logger.info("[7/8] Generating test predictions...")
    test_rf_pred = rf_model.predict(X_test_scaled)
    test_gbm_pred = gbm_model.predict(X_test_scaled)
    nn_model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
        test_nn_pred = nn_model(X_test_tensor).cpu().numpy()
    test_predictions = np.mean([test_rf_pred, test_gbm_pred, test_nn_pred], axis=0)
    test_predictions = np.clip(test_predictions, 0, 5)

    # Quantize predictions to discrete Likert labels {1,2,3,4,5} as required by the submission guidelines
    # Round to nearest integer and ensure values fall within 1..5
    test_predictions_int = np.rint(test_predictions)
    test_predictions_int = np.clip(test_predictions_int, 1, 5).astype(int)

    # Create submission safely (labels are integer 1..5 per guidelines)
    logger.info("[8/8] Creating submission file...")
    # Start with test_df as the base and merge integer predictions for processed files
    submission_df = pd.DataFrame({'filename': test_df['filename']})
    pred_df = pd.DataFrame({'filename': [f.replace('.wav', '') for f in test_filenames], 'label': test_predictions_int})

    # Merge predictions into submission dataframe
    submission_df = submission_df.merge(pred_df, on='filename', how='left')

    # Fill missing predictions with mean of training predictions as a fallback
    fallback = float(np.nanmean(train_predictions)) if np.any(~np.isnan(train_predictions)) else 0.0
    submission_df['label'] = submission_df['label'].fillna(fallback)

    submission_path = 'submission.csv'
    submission_df.to_csv(submission_path, index=False)

    logger.info(f"Submission file saved to: {submission_path}")
    logger.info(f"Submission shape: {submission_df.shape}")
    logger.info(f"Predictions range: [{submission_df['label'].min():.4f}, {submission_df['label'].max():.4f}]")

    # Save models
    logger.info("\nSaving models...")
    with open(os.path.join(CONFIG['model_dir'], 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    with open(os.path.join(CONFIG['model_dir'], 'rf_model.pkl'), 'wb') as f:
        pickle.dump(rf_model, f)
    with open(os.path.join(CONFIG['model_dir'], 'gbm_model.pkl'), 'wb') as f:
        pickle.dump(gbm_model, f)
    torch.save(nn_model.state_dict(), os.path.join(CONFIG['model_dir'], 'nn_model.pth'))

    print("\n" + "="*70)
    logger.info("PIPELINE EXECUTION COMPLETE!")
    print("="*70)
    print(f"Training RMSE: {train_rmse:.4f}")
    print(f"Training Pearson: {train_pearson:.4f}")
    print(f"Validation Ensemble RMSE: {ensemble_rmse:.4f}")
    print(f"Validation Ensemble Pearson: {ensemble_pearson:.4f}")
    print(f"Submission file: {submission_path}")
    print("="*70)
