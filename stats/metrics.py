import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
import os
import sys

BASE_PATH = '/home/csn801/MICCAI2025_benchmark/'
SAVE_PATH = '/home/csn801/MICCAI2025_benchmark/stats/'

# Task: 'reader', 'unseen' or 'error'
TASK = sys.argv[1] if len(sys.argv) > 1 else 'reader'

NAMES = [
    'imst_mst_features.csv',
    'ihmm_features.csv',
    'idt_features.csv',
    'tobii_ivt_features.csv',
    'sp_tool_features.csv',
    '1DCNNBLSTM_HDBSCAN_features.csv',
    'tcn_model_gazecom_HDBSCAN_fix_features.csv',
    'tcn_model_hmr_HDBSCAN_fix_features.csv',
    'cnn_lstm_model_hmr_HDBSCAN_fix_features.csv',
    'cnn_blstm_model_hmr_HDBSCAN_fix_features.csv',
]

# Prediction files of each model
PREDICTION_FILES = {
    'error': {
        'RF': 'mistake_prediction/rf_with_id/predict_rad_{name}',
        'SVM': 'mistake_prediction/svm_5kfold_final/predict_SVC_rbf_{name}',
        'LSTM': 'mistake_prediction/lstm_1/lstm_predictions_h128_100_{name}',
        'Transformer': 'mistake_prediction/transformer_new/predict_rad_{name}',
    },
    'expertise': {
        'RF': 'expertise_est/rf_5kfold_final/{task}/predict_rad_{name}',
        'SVM': 'expertise_est/svm_5kfold_final/{task}/predict_SVC_rbf_{name}',
        'LSTM': 'expertise_est/lstm_5kfolds/{task}/lstm_predictions_h128_100_{name}',
        'Transformer': 'expertise_est/transformer_5kfolds_new/{task}/predict_rad_{name}',
    },
}

N_BOOTSTRAP = 1000
N_COMPARISONS = 9


def get_image_id(path):
    """Get X-ray image identifier (case and file name) from a sample path."""
    parts = os.path.normpath(path).split(os.sep)
    i = parts.index('miccai2025') - 1 if 'miccai2025' in parts else len(parts) - 1
    return parts[i - 2] + '/' + parts[i]


def get_metrics(y_test, y_probs):
    """Calculate metrics at the optimal threshold of the ROC curve."""
    # ROC AUC
    roc_auc = roc_auc_score(y_test, y_probs)

    # Optimal threshold from ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_probs)
    optimal_threshold = thresholds[np.argmax(tpr - fpr)]
    prediction = (y_probs >= optimal_threshold).astype(int)

    tp = ((prediction == 1) & (y_test == 1)).sum()
    fp = ((prediction == 1) & (y_test == 0)).sum()
    fn = ((prediction == 0) & (y_test == 1)).sum()
    tn = ((prediction == 0) & (y_test == 0)).sum()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'roc_auc': roc_auc,
        'weighted_accuracy': (recall + specificity) / 2,
        'sensitivity': recall,
        'specificity': specificity,
        'precision': precision,
        'f1_score': f1
    }


def get_reader_metrics(y_test, y_probs):
    """Calculate metrics for reader recognition, averaged over the four readers."""
    prediction = y_probs.argmax(axis=1)
    recall, specificity, precision, f1 = [], [], [], []
    for k in range(4):
        tp = ((prediction == k) & (y_test == k)).sum()
        recall.append(tp / (y_test == k).sum())
        specificity.append(((prediction != k) & (y_test != k)).sum() / (y_test != k).sum())
        precision.append(tp / max((prediction == k).sum(), 1))
        f1.append(2 * precision[k] * recall[k] / (precision[k] + recall[k]) if (precision[k] + recall[k]) > 0 else 0)

    return {
        'roc_auc': roc_auc_score(y_test, y_probs, multi_class='ovr', average='macro'),
        'weighted_accuracy': balanced_accuracy_score(y_test, prediction),
        'sensitivity': np.mean(recall),
        'specificity': np.mean(specificity),
        'precision': np.mean(precision),
        'f1_score': np.mean(f1)
    }


def bootstrap_auc(y_test, y_probs, weights):
    """Calculate AUC for each bootstrap replicate (rows of the weight matrix)."""
    order = np.argsort(y_probs, kind='mergesort')
    y_test, y_probs, weights = y_test[order], y_probs[order], weights[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(y_probs)) + 1]
    pos = np.add.reduceat(weights * y_test, starts, axis=1)
    neg = np.add.reduceat(weights * (1 - y_test), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + 0.5 * neg)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def evaluate(df, weights):
    """Calculate metrics and bootstrap AUCs for one prediction file."""
    if TASK == 'reader':
        y_test = df['y'].values.astype(int)
        y_probs = df[['p_a', 'p_b', 'p_c', 'p_d']].values
        metrics = get_reader_metrics(y_test, y_probs)
        boot = np.mean([bootstrap_auc((y_test == k).astype(int), y_probs[:, k], weights) for k in range(4)], axis=0)
        return metrics, boot

    if TASK == 'error':
        y_test = df['y'].values.astype(int)
        return get_metrics(y_test, df['y_pred'].values), bootstrap_auc(y_test, df['y_pred'].values, weights)

    # Unseen readers: metrics for each excluded radiologist, then the mean of the three
    all_metrics, boots = [], []
    for held_out, group in df.groupby('held_out'):
        y_test = group['y'].values.astype(int)
        all_metrics.append(get_metrics(y_test, group['y_pred'].values))
        boots.append(bootstrap_auc(y_test, group['y_pred'].values, weights[:, group.index]))
    return pd.DataFrame(all_metrics).mean().to_dict(), np.mean(boots, axis=0)


def main():
    os.makedirs(SAVE_PATH, exist_ok=True)
    files = PREDICTION_FILES['error' if TASK == 'error' else 'expertise']

    print("\n" + "=" * 80)
    print(f"EVALUATION: {TASK}")
    print("=" * 80)

    # Load predictions
    predictions = {}
    for model_name, file_pattern in files.items():
        for name in NAMES:
            pred_file = os.path.join(BASE_PATH, file_pattern.format(task=TASK, name=name))
            if not os.path.exists(pred_file):
                print(f"File not found: {pred_file}")
                continue
            df = pd.read_csv(pred_file)
            df['image_id'] = df['sample_id'].map(get_image_id)
            predictions[(model_name, name)] = df

    # Bootstrap over X-ray images: all readings of an image are resampled together
    images = sorted(set().union(*[set(df['image_id']) for df in predictions.values()]))
    image_index = {image: i for i, image in enumerate(images)}
    rng = np.random.default_rng(0)
    counts = np.zeros((N_BOOTSTRAP, len(images)))
    for b in range(N_BOOTSTRAP):
        np.add.at(counts[b], rng.integers(0, len(images), len(images)), 1)

    all_results = []
    boots = {}
    for (model_name, name), df in predictions.items():
        weights = counts[:, df['image_id'].map(image_index).values]
        metrics, boot = evaluate(df, weights)
        metrics['auc_ci_low'], metrics['auc_ci_high'] = np.percentile(boot, [2.5, 97.5])
        metrics['model'] = model_name
        metrics['feature_file'] = name.replace('_features.csv', '')
        boots[(model_name, name)] = boot
        all_results.append(metrics)

    results_df = pd.DataFrame(all_results)

    # Comparison with the best method of each model (paired bootstrap, Bonferroni correction)
    alpha = 0.05 / N_COMPARISONS
    for model_name, group in results_df.groupby('model'):
        best = group.loc[group['roc_auc'].idxmax(), 'feature_file']
        for i, row in group.iterrows():
            diff = boots[(model_name, best + '_features.csv')] - boots[(model_name, row['feature_file'] + '_features.csv')]
            low, high = np.percentile(diff, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            results_df.loc[i, 'best'] = row['feature_file'] == best
            results_df.loc[i, 'not_different_from_best'] = low <= 0 <= high

        # Quality score: mean of Z-scores of weighted accuracy and AUC within the model
        z_acc = (group['weighted_accuracy'] - group['weighted_accuracy'].mean()) / group['weighted_accuracy'].std()
        z_auc = (group['roc_auc'] - group['roc_auc'].mean()) / group['roc_auc'].std()
        results_df.loc[group.index, 'quality_score'] = (z_acc + z_auc) / 2

    results_df.to_csv(os.path.join(SAVE_PATH, f'metrics_{TASK}.csv'), index=False)
    print(results_df.round(3).to_string(index=False))

    print("\nQuality score averaged over the models:")
    print(results_df.groupby('feature_file')['quality_score'].mean().sort_values(ascending=False).round(2).to_string())
    print(f"\nResults saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()
