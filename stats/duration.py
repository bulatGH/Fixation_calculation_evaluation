import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
import os

ROOT_PATHS = [
    "/home/csn801/EyeTrackProject/data/400/06.06.2021",
    "/home/csn801/EyeTrackProject/data/400/05.06.2021",
    "/home/csn801/EyeTrackProject/data/400/10.04.2021",
    "/home/csn801/EyeTrackProject/data/400/14.11.2021",
    "/home/csn801/EyeTrackProject/data/600/02.04.2022",
    "/home/csn801/EyeTrackProject/data/600/12.03.2022",
    "/home/csn801/EyeTrackProject/data/600/19.03.2022",
    "/home/csn801/EyeTrackProject/data/600/27.03.2022"
]

INPUT_NAME = 'tobii_ivt_features.csv'


def get_image_id(path):
    """Get X-ray image identifier (case and file name) from a sample path."""
    parts = os.path.normpath(path).split(os.sep)
    i = parts.index('miccai2025') - 1 if 'miccai2025' in parts else len(parts) - 1
    return parts[i - 2] + '/' + parts[i]


def load_dataset():
    """Load reading duration (first to last gaze sample, seconds), radiologist and label of each reading."""
    rows = []
    for root_path in ROOT_PATHS:
        if not os.path.isdir(root_path):
            continue
        for folder_name in os.listdir(root_path):
            case_folder = os.path.join(root_path, folder_name)
            input_path = os.path.join(case_folder, 'miccai2025', INPUT_NAME)
            if not os.path.exists(input_path):
                continue
            df = pd.read_csv(input_path).tail(1)
            if df.empty or (df['x'].isna().all() and df['y'].isna().all()):
                continue
            timestamps = pd.read_csv(os.path.join(case_folder, 'gaze.csv'))['timestamp'].dropna()
            rows.append({
                'sample_id': case_folder,
                'radiologist': df['radiologist'].iloc[0],
                'label': int(df['label'].iloc[0]),
                'duration': (timestamps.max() - timestamps.min()) / 1e6
            })
    dataset = pd.DataFrame(rows)
    return dataset[dataset['duration'] > 0].reset_index(drop=True)


def youden_accuracy(y_test, y_probs):
    """Balanced accuracy at the optimal threshold of the ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_test, y_probs)
    prediction = (y_probs >= thresholds[np.argmax(tpr - fpr)]).astype(int)
    return balanced_accuracy_score(y_test, prediction)


def predict(X, y, splits):
    """Logistic regression on the reading duration, out-of-fold probabilities."""
    probs = np.zeros((len(y), len(np.unique(y))))
    for train_index, test_index in splits:
        scaler = StandardScaler().fit(X[train_index])
        model = LogisticRegression().fit(scaler.transform(X[train_index]), y[train_index])
        probs[test_index] = model.predict_proba(scaler.transform(X[test_index]))
    return probs


def main():
    dataset = load_dataset()
    X = np.log(dataset[['duration']].values)
    radiologists = dataset['radiologist'].values
    groups = dataset['sample_id'].map(get_image_id).values
    kf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

    print("\n" + "=" * 70)
    print("READING DURATION AS THE ONLY FEATURE")
    print("=" * 70)
    print(f"Median duration: all {dataset['duration'].median():.1f} s, "
          f"errors {dataset.loc[dataset['label'] == 1, 'duration'].median():.1f} s, "
          f"correct {dataset.loc[dataset['label'] == 0, 'duration'].median():.1f} s")

    # Reader recognition
    y = dataset['radiologist'].map({'a': 0, 'b': 1, 'c': 2, 'd': 3}).values
    probs = predict(X, y, kf.split(X, y, groups))
    print(f"Reader recognition: AUC {roc_auc_score(y, probs, multi_class='ovr'):.3f}, "
          f"weighted accuracy {balanced_accuracy_score(y, probs.argmax(axis=1)):.3f}")

    # Diagnostic errors
    y = dataset['label'].values
    splits = list(kf.split(X, y, groups))
    probs = predict(X, y, splits)[:, 1]
    print(f"Diagnostic errors: AUC {roc_auc_score(y, probs):.3f}, weighted accuracy {youden_accuracy(y, probs):.3f}")

    # Senior vs unseen early-career radiologist
    y = (radiologists == 'd').astype(int)
    aucs, accuracies = [], []
    for held_out in ['a', 'b', 'c']:
        held_out_splits = []
        for train_index, test_index in splits:
            held_out_splits.append((train_index[radiologists[train_index] != held_out],
                                    test_index[np.isin(radiologists[test_index], [held_out, 'd'])]))
        probs = predict(X, y, held_out_splits)[:, 1]
        test_index = np.concatenate([test_index for _, test_index in held_out_splits])
        aucs.append(roc_auc_score(y[test_index], probs[test_index]))
        accuracies.append(youden_accuracy(y[test_index], probs[test_index]))
    print(f"Unseen readers: AUC {np.mean(aucs):.3f}, weighted accuracy {np.mean(accuracies):.3f}")


if __name__ == "__main__":
    main()
