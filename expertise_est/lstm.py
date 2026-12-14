import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import os
import sys
import torch

root_paths = [
            "/home/csn801/EyeTrackProject/data/400/06.06.2021",
              "/home/csn801/EyeTrackProject/data/400/05.06.2021",
              "/home/csn801/EyeTrackProject/data/400/10.04.2021",
              "/home/csn801/EyeTrackProject/data/400/14.11.2021",
              "/home/csn801/EyeTrackProject/data/600/02.04.2022",
              "/home/csn801/EyeTrackProject/data/600/12.03.2022",
              "/home/csn801/EyeTrackProject/data/600/19.03.2022",
              "/home/csn801/EyeTrackProject/data/600/27.03.2022"
              ]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sample_paths = {}

# Task: 'reader' (four radiologists), 'unseen' (senior vs unseen early-career), 'senior' (senior vs early-career)
TASK = sys.argv[1] if len(sys.argv) > 1 else 'reader'
radiologist_mapping = {'a': 0, 'b': 1, 'c': 2, 'd': 3} if TASK == 'reader' else {'a': 0, 'b': 0, 'c': 0, 'd': 1}

def get_image_id(path):
    """Get X-ray image identifier (case and file name) from a sample path."""
    parts = os.path.normpath(path).split(os.sep)
    i = parts.index('miccai2025') - 1 if 'miccai2025' in parts else len(parts) - 1
    return parts[i - 2] + '/' + parts[i]

def loss_function(outputs, labels):
    """BCE loss for two classes, negative log-likelihood for four classes."""
    if TASK == 'reader':
        return torch.nn.functional.nll_loss(torch.log(outputs + 1e-9), labels.long())
    return torch.nn.functional.binary_cross_entropy(outputs, labels.float())

def prepr(df):
    columns_to_drop = [
        'acceleration_mean', 'acceleration_std',
        'case', 'fname', 
        'win_w', 'win_h', 'label', 'x', 'y'
    ]
    df = df.drop(columns_to_drop, axis=1)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(['Unnamed: 0'], axis=1)
    cols_to_drop = ['speed_mean', 'speed_std', 'steps_back', 
                'timestamp', 'rad_name', 'gaze_path']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
    return df

def create_dict_dataset(input_name):
    index_row = 0
    final_df = pd.DataFrame()
    for root_path in root_paths:
        folders = [name for name in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, name))]
        for folder_name in folders:
            input_path = os.path.join(root_path, folder_name, 'miccai2025', input_name)
            if os.path.exists(input_path):
                df = pd.read_csv(input_path).dropna().reset_index(drop=True)
                merged_df = df.copy()
                merged_df =  prepr(merged_df)
                merged_df['index_row'] = index_row
                sample_paths[index_row] = os.path.join(root_path, folder_name)
                final_df = pd.concat([final_df, merged_df], ignore_index=True)
                index_row+=1
    final_df = dict(list(final_df.groupby('index_row')))
    return final_df

def split_dataset_into_folds(dataset, n_splits=5):
    index_rows = list(dataset.keys())

    kf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)

    radiologists = np.array([dataset[index_row]['radiologist'].iloc[0] for index_row in index_rows])
    labels = [radiologist_mapping[r] for r in radiologists]
    groups = [get_image_id(sample_paths[index_row]) for index_row in index_rows]

    folds = {}
    fold_idx = 0
    for held_out in (['a', 'b', 'c'] if TASK == 'unseen' else [None]):
        for train_idx, val_idx in kf.split(index_rows, labels, groups):
            if held_out is not None:
                train_idx = train_idx[radiologists[train_idx] != held_out]
                val_idx = val_idx[np.isin(radiologists[val_idx], [held_out, 'd'])]
            train_index_rows = [index_rows[i] for i in train_idx]
            val_index_rows = [index_rows[i] for i in val_idx]

            folds[fold_idx] = {
                'train': {index_row: dataset[index_row] for index_row in train_index_rows},
                'val': {index_row: dataset[index_row] for index_row in val_index_rows},
                'held_out': held_out
            }
            fold_idx += 1

    return folds

def return_reading_seq(seq, sequence_length):
    if len(seq) < sequence_length:
        pad_length = sequence_length - len(seq)
        seq = torch.cat((seq, torch.full((pad_length, seq.shape[1]), -1, dtype=torch.float32)))
    elif len(seq) > sequence_length:
        seq = seq[-sequence_length:]
    return seq

class TDataset(torch.utils.data.Dataset):
    def __init__(self, grouped_data, sequence_length):
        self.sequences = []
        self.labels = []

        for i, (prefix, data) in enumerate(grouped_data.items()):
            data = data.reset_index(drop=True)
            data['label'] =  data['radiologist'].map(radiologist_mapping)
            seq = data.drop(['radiologist', 'label', 'index_row'], axis=1).values
            seq = return_reading_seq(torch.tensor(seq, dtype=torch.float32), sequence_length)
            self.sequences.append(seq)
            self.labels.append(data['label'].iloc[0])

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]
    
class Model(torch.nn.Module):
    def __init__(self, input_size, hidden_size=128, output_size=2):
        super(Model, self).__init__()
        self.lstm = torch.nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = torch.nn.Linear(hidden_size, output_size)
        self.sf = torch.nn.Softmax(dim=1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # Get the last time step
        out = self.fc(out)
        out = self.sf(out)
        if out.shape[1] > 2:
            return out  # Return probabilities for all classes
        return out[:, 1]  # Return probabilities for the positive class


def main(input_name):
    dataset = create_dict_dataset(input_name)
    folds = split_dataset_into_folds(dataset, n_splits=5)
    y_probs = []
    y_true = []
    sample_ids = []
    held_outs = []
    for fold_idx, fold in folds.items():
        train_dataset = TDataset(fold['train'], sequence_length=100)
        val_dataset = TDataset(fold['val'], sequence_length=100)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
        input_size = train_dataset.sequences[0].shape[1]

        model = Model(input_size, output_size=4 if TASK == 'reader' else 2)
        model = model.to(device)
        criterion = loss_function
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        num_epochs = 100
        for epoch in range(num_epochs):
            model.train()
            for sequences, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(sequences.to(device))
                loss = criterion(outputs.cpu().float(), labels)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            for sequences, labels in val_loader:
                outputs = model(sequences.to(device))
                y_probs.extend(outputs.cpu().numpy())
                y_true.extend(labels.cpu().numpy())
        sample_ids.extend([sample_paths[index_row] for index_row in fold['val']])
        held_outs.extend([fold['held_out']] * len(fold['val']))
    answers_df = pd.DataFrame({'sample_id': sample_ids, 'held_out': held_outs, 'y': y_true})
    if TASK == 'reader':
        answers_df[['p_a', 'p_b', 'p_c', 'p_d']] = np.array(y_probs)
    else:
        answers_df['y_pred'] = y_probs
    answers_df.to_csv(SAVE_PATH + 'lstm_predictions_h128_' + str(num_epochs) + '_' + input_name , index=False)

if __name__ == "__main__":
    names = [
          'imst_mst_features.csv',
            'ihmm_features.csv',
            'idt_features.csv',
            'tobii_ivt_features.csv',
            'sp_tool_features.csv',
            '1DCNNBLSTM_HDBSCAN_features.csv',
            'tcn_model_gazecom_HDBSCAN_fix_features.csv',
            'tcn_model_hmr_HDBSCAN_fix_features.csv',
            'cnn_lstm_model_hmr_HDBSCAN_fix_features.csv',
            'cnn_blstm_model_hmr_HDBSCAN_fix_features.csv',]
    SAVE_PATH = '/home/csn801/MICCAI2025_benchmark/expertise_est/lstm_5kfolds/' + TASK + '/'
    os.makedirs(SAVE_PATH, exist_ok=True)
    for input_name in names:
        main(input_name)



