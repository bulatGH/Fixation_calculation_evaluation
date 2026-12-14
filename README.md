This repository provides a comparison of various fixation detection algorithms in the context of three prediction tasks: reader recognition, radiologist expertise estimation, and diagnostic error prediction.

## Repository Structure

**fix_alg/** — Rule-based fixation detection methods, implemented following Salvucci and Goldberg (2000). This folder includes `I-VT.py`, which implements the velocity-threshold identification algorithm as described by Olsen (2012).

**1DCNN-BLSTM-GazeCom/, 1DCNN-BLSTM-HMR/, 1DCNN-LSTM-GazeCom/, 1DCNN-TCM-GazeCom/, 1DCNN-TCM-HMR/** — Deep learning approaches for fixation, saccade, and smooth pursuit classification. These implementations are based on Agtzidis et al. (2016), Startsev et al. (2018), and Elmadjian et al. (2023). The original code and evaluation results are available at http://www.michaeldorr.de/smoothpursuit. The code has been slightly modified to align with our dataset.

**expertise_est/** — Code for reader recognition and radiologist expertise estimation tasks.

**error_pred/** — Code for diagnostic error prediction task.

**stats/** — Code for metrics and statistical analysis of the results.

**utils/** — Utility scripts including `create_raw_data.py` for data preprocessing.

## Getting Started

Begin by running `utils/create_raw_data.py` to prepare the data. Note that this script was created specifically for our dataset and may require adaptation for other data sources.

## Results

### Reader Recognition

Performance metrics (weighted accuracy and AUC) for the reader recognition task, i.e., identifying which of the four radiologists performed a reading. Fixation points were extracted using ten different fixation identification algorithms, and features derived from these points were evaluated using four models commonly applied in gaze analysis. Quality columns represent Z-score-based rankings.

|                       | Random Forest |       |         | SVM   |       |         | LSTM      |       |         | Transformer |       |         |
|-----------------------|---------------|-------|---------|-------|-------|---------|-----------|-------|---------|-------------|-------|---------|
|                       | Acc           | AUC   | Quality | Acc   | AUC   | Quality | Acc       | AUC   | Quality | Acc         | AUC   | Quality |
| I-VT                  | **0.625** | **0.842** | **+2.00** | **0.638** | **0.855** | **+1.95** | **0.592** | **0.817** | **+1.59** | **0.611** | **0.838** | **+1.49** |
| I-DT                  | 0.565 | 0.803 | -0.21 | 0.569 | 0.809 | -0.52 | 0.535 | 0.783 | -0.22 | 0.561 | 0.811 | -0.20 |
| I-HMM                 | 0.598 | 0.825 | +1.03 | 0.595 | 0.829 | +0.47 | 0.575 | 0.815 | +1.24 | 0.599 | 0.834 | +1.15 |
| I-MST                 | 0.580 | 0.815 | +0.42 | 0.606 | 0.839 | +0.93 | 0.569 | 0.801 | +0.81 | 0.590 | 0.826 | +0.77 |
| SP Tool               | 0.532 | 0.780 | -1.45 | 0.541 | 0.789 | -1.56 | 0.493 | 0.749 | -1.75 | 0.526 | 0.778 | -1.83 |
| 1DCNN BLSTM: GazeCom  | 0.550 | 0.801 | -0.55 | 0.582 | 0.818 | -0.06 | 0.529 | 0.778 | -0.44 | 0.569 | 0.813 | -0.01 |
| 1DCNN BLSTM: HMR      | 0.554 | 0.796 | -0.59 | 0.568 | 0.804 | -0.67 | 0.530 | 0.772 | -0.55 | 0.553 | 0.804 | -0.56 |
| 1DCNN LSTM: HMR       | 0.548 | 0.790 | -0.86 | 0.561 | 0.801 | -0.88 | 0.525 | 0.779 | -0.47 | 0.553 | 0.799 | -0.71 |
| TCN: GazeCom          | 0.561 | 0.806 | -0.17 | 0.583 | 0.817 | -0.07 | 0.527 | 0.775 | -0.54 | 0.558 | 0.800 | -0.59 |
| TCN: HMR              | 0.579 | 0.815 | +0.38 | 0.594 | 0.828 | +0.42 | 0.552 | 0.793 | +0.32 | 0.582 | 0.822 | +0.49 |

### Expertise Estimation on Unseen Readers

Performance metrics (weighted accuracy and AUC) for distinguishing the readings of the senior radiologist from those of an early-career radiologist not seen during training. Each early-career radiologist was in turn excluded from training, and the metrics are averaged over the three excluded radiologists.

|                       | Random Forest |       |         | SVM   |       |         | LSTM      |       |         | Transformer |       |         |
|-----------------------|---------------|-------|---------|-------|-------|---------|-----------|-------|---------|-------------|-------|---------|
|                       | Acc           | AUC   | Quality | Acc   | AUC   | Quality | Acc       | AUC   | Quality | Acc         | AUC   | Quality |
| I-VT                  | 0.726 | 0.786 | -0.17 | 0.739 | 0.804 | +0.01 | 0.722 | 0.775 | -0.49 | 0.747 | 0.805 | -0.10 |
| I-DT                  | 0.728 | 0.777 | -0.27 | 0.723 | 0.768 | -0.70 | 0.738 | 0.804 | +0.20 | 0.740 | 0.810 | -0.13 |
| I-HMM                 | 0.767 | 0.830 | +1.07 | 0.780 | 0.839 | +1.06 | 0.761 | 0.825 | +0.86 | **0.796** | **0.855** | **+1.66** |
| I-MST                 | 0.778 | 0.831 | +1.24 | **0.789** | **0.850** | **+1.33** | 0.762 | 0.823 | +0.84 | 0.762 | 0.830 | +0.62 |
| SP Tool               | 0.685 | 0.746 | -1.36 | 0.682 | 0.730 | -1.77 | 0.680 | 0.745 | -1.58 | 0.704 | 0.769 | -1.49 |
| 1DCNN BLSTM: GazeCom  | 0.675 | 0.739 | -1.61 | 0.705 | 0.760 | -1.05 | 0.696 | 0.743 | -1.36 | 0.717 | 0.776 | -1.13 |
| 1DCNN BLSTM: HMR      | 0.723 | 0.789 | -0.18 | 0.739 | 0.797 | -0.08 | 0.715 | 0.787 | -0.40 | 0.720 | 0.795 | -0.74 |
| 1DCNN LSTM: HMR       | 0.711 | 0.786 | -0.38 | 0.735 | 0.794 | -0.18 | 0.727 | 0.800 | -0.05 | 0.740 | 0.818 | +0.01 |
| TCN: GazeCom          | 0.752 | 0.811 | +0.57 | 0.757 | 0.806 | +0.29 | 0.751 | 0.808 | +0.44 | 0.747 | 0.812 | +0.03 |
| TCN: HMR              | **0.766** | **0.832** | **+1.08** | 0.782 | 0.840 | +1.09 | **0.788** | **0.844** | **+1.55** | 0.781 | 0.848 | +1.28 |

### Diagnostic Error Prediction

Performance metrics (weighted accuracy and AUC) for the diagnostic error prediction task.

|                       | Random Forest |       |         | SVM   |       |         | LSTM      |       |         | Transformer |       |         |
|-----------------------|---------------|-------|---------|-------|-------|---------|-----------|-------|---------|-------------|-------|---------|
|                       | Acc           | AUC   | Quality | Acc   | AUC   | Quality | Acc       | AUC   | Quality | Acc         | AUC   | Quality |
| I-VT                  | **0.599** | **0.637** | **+1.47** | **0.579** | **0.597** | **+1.20** | **0.602** | **0.631** | **+1.20** | 0.606 | 0.641 | +0.98 |
| I-DT                  | 0.591 | 0.625 | +0.48 | 0.543 | 0.547 | -1.56 | 0.587 | 0.613 | +0.26 | 0.600 | 0.625 | -0.10 |
| I-HMM                 | 0.581 | 0.604 | -1.07 | 0.555 | 0.558 | -0.79 | 0.585 | 0.595 | -0.27 | 0.587 | 0.607 | -1.70 |
| I-MST                 | 0.596 | 0.633 | +1.10 | 0.574 | 0.592 | +0.89 | 0.593 | 0.616 | +0.52 | 0.606 | 0.628 | +0.41 |
| SP Tool               | 0.580 | 0.612 | -0.79 | 0.540 | 0.548 | -1.64 | 0.599 | 0.624 | +0.93 | **0.615** | **0.647** | **+1.84** |
| 1DCNN BLSTM: GazeCom  | 0.585 | 0.617 | -0.26 | 0.573 | 0.579 | +0.46 | 0.591 | 0.613 | +0.39 | 0.595 | 0.628 | -0.31 |
| 1DCNN BLSTM: HMR      | 0.588 | 0.616 | -0.11 | 0.571 | 0.583 | +0.53 | 0.560 | 0.580 | -1.50 | 0.591 | 0.619 | -0.98 |
| 1DCNN LSTM: HMR       | 0.597 | 0.623 | +0.75 | 0.568 | 0.587 | +0.50 | 0.598 | 0.625 | +0.89 | 0.597 | 0.627 | -0.24 |
| TCN: GazeCom          | 0.574 | 0.601 | -1.63 | 0.567 | 0.583 | +0.34 | 0.566 | 0.585 | -1.13 | 0.599 | 0.627 | -0.10 |
| TCN: HMR              | 0.587 | 0.621 | +0.05 | 0.565 | 0.576 | +0.07 | 0.566 | 0.580 | -1.29 | 0.600 | 0.632 | +0.21 |

## Contact

If you want to test your identification method on our data, please contact:
- bulat@di.ku.dk

## References

D. D. Salvucci and J. H. Goldberg. Identifying fixations and saccades in eye-tracking protocols. In *Proceedings of the 2000 Symposium on Eye Tracking Research & Applications*, ETRA '00, pages 71–78, New York, NY, USA, 2000. Association for Computing Machinery.

A. Olsen. The Tobii I-VT fixation filter algorithm description. *Tobii Technology*, 21:4–19, 2012.

I. Agtzidis, M. Startsev, and M. Dorr. Smooth pursuit detection based on multiple observers. In *Proceedings of the Ninth Biennial ACM Symposium on Eye Tracking Research & Applications*, pages 303–306. ACM, 2016.

M. Startsev, I. Agtzidis, and M. Dorr. 1D CNN with BLSTM for automated classification of fixations, saccades, and smooth pursuits. *Behavior Research Methods*, Nov 2018.

C. Elmadjian, C. Gonzales, R. L. d. Costa, et al. Online eye-movement classification with temporal convolutional networks. *Behavior Research Methods*, 55:3602–3620, 2023.
