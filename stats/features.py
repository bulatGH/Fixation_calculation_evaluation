import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, rankdata
import statsmodels.formula.api as smf
import os
import warnings

warnings.filterwarnings('ignore')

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

SAVE_PATH = '/home/csn801/MICCAI2025_benchmark/stats/'

# Feature importance of the random forest (error_pred/rf.py and expertise_est/rf.py senior)
IMPORTANCE_FILES = {
    'senior': '/home/csn801/MICCAI2025_benchmark/expertise_est/rf_5kfold_final/senior/feat_importance_{name}',
    'error': '/home/csn801/MICCAI2025_benchmark/mistake_prediction/rf_with_id/feat_importance_{name}',
}

COLUMNS_TO_DROP = [
    'acceleration_mean', 'acceleration_std', 'case', 'fname',
    'win_w', 'win_h', 'x', 'y', 'Unnamed: 0',
    'speed_mean', 'speed_std', 'steps_back',
    'timestamp', 'rad_name', 'gaze_path'
]

# Features analyzed with mixed-effects models
KEY_FEATURES = [
    'fixation_dist', 'fixation_dist_std',
    'info_gain_per_fixation_mean', 'info_gain_per_fixation_std',
    'gaze_coverage_L', 'gaze_coverage_R'
]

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


def load_dataset(input_name):
    """Load the last row (whole reading) of each feature file."""
    dataframes = []
    for root_path in ROOT_PATHS:
        if not os.path.isdir(root_path):
            continue
        for folder_name in os.listdir(root_path):
            input_path = os.path.join(root_path, folder_name, 'miccai2025', input_name)
            if os.path.exists(input_path):
                df = pd.read_csv(input_path).tail(1)
                if df.empty or (df['x'].isna().all() and df['y'].isna().all()):
                    continue
                dataframes.append(df.drop(columns=[col for col in COLUMNS_TO_DROP if col in df.columns]))
    return pd.concat(dataframes, ignore_index=True).dropna().reset_index(drop=True)


def main(input_name):
    """Feature importance, Mann-Whitney U tests and mixed-effects models for one method."""
    print(f"Processing: {input_name}")
    dataset = load_dataset(input_name)
    features = [col for col in dataset.columns if col not in ['radiologist', 'label']]
    results = []

    for task in ['senior', 'error']:
        if task == 'senior':
            dataset['group'] = (dataset['radiologist'] == 'd').astype(int)
        else:
            dataset['group'] = dataset['label'].astype(int)

        importance = pd.read_csv(IMPORTANCE_FILES[task].format(name=input_name)).set_index('feature')['importance']
        ranks = dict(zip(importance.index, rankdata(-importance.values, method='min')))

        for feature in features:
            group1 = dataset.loc[dataset['group'] == 1, feature]
            group0 = dataset.loc[dataset['group'] == 0, feature]
            result = {
                'feature_file': input_name.replace('_features.csv', ''),
                'task': task,
                'feature': feature,
                'importance': importance.get(feature, np.nan),
                'rank': ranks.get(feature),
                'mean_group1': group1.mean(),
                'mean_group0': group0.mean(),
                'mwu_p': mannwhitneyu(group1, group0).pvalue
            }

            # Mixed-effects model with a random intercept for each radiologist
            if feature in KEY_FEATURES:
                try:
                    data = dataset.rename(columns={feature: 'value'})
                    fit = smf.mixedlm('value ~ group', data, groups=data['radiologist']).fit(reml=True)
                    result['mixed_coef'] = fit.params['group']
                    result['mixed_p'] = fit.pvalues['group']
                except Exception as e:
                    print(f"  Mixed model failed for {feature}: {e}")
            results.append(result)

    return results


if __name__ == "__main__":
    os.makedirs(SAVE_PATH, exist_ok=True)

    all_results = []
    for input_name in NAMES:
        try:
            all_results.extend(main(input_name))
        except Exception as e:
            print(f"Error processing {input_name}: {e}\n")

    pd.DataFrame(all_results).to_csv(os.path.join(SAVE_PATH, 'feature_analysis.csv'), index=False)
    print(f"Results saved to {SAVE_PATH}")
