import os
import sys
import json
import pandas as pd
from src.train import train_experiment

EXPERIMENTS = [
    'E1_Baseline',
    'E2_Architecture_Small',
    'E2_Architecture_Large',
    'E3_Activation_GELU',
    'E3_Activation_LeakyReLU',
    'E4_Optimizer_AdamW',
    'E4_Optimizer_SGD',
    'E5_Dropout_0.2',
    'E6_BatchNorm',
    'E7_LR_1e-4',
    'E7_Batch_256',
    'E_Best_Combined'
]

def main():
    print("=" * 80)
    print("STARTING CONTROLLED FINE-TUNING EXPERIMENTAL SUITE")
    print(f"Total experiments to execute: {len(EXPERIMENTS)}")
    print("=" * 80)

    summary_records = []

    for exp_id in EXPERIMENTS:
        res = train_experiment(exp_id, max_epochs=20, patience=4, verbose=True)
        summary_records.append({
            'Experiment': exp_id,
            'Params': res['total_params'],
            'Epochs': res['epochs_trained'],
            'Train_Time_s': round(res['total_train_time_sec'], 1),
            'Best_Val_Loss': round(res['best_val_loss'], 4),
            'Best_Val_Acc': round(res['best_val_acc'] * 100, 2),
            'Test_Loss': round(res['test_loss'], 4),
            'Test_Acc': round(res['test_acc'] * 100, 2),
            'Test_Macro_F1': round(res['test_macro_f1'], 4),
            'Test_Weighted_F1': round(res['test_weighted_f1'], 4)
        })

    df = pd.DataFrame(summary_records)
    summary_csv = "models/experiments_summary.csv"
    df.to_csv(summary_csv, index=False)
    print("\n" + "=" * 80)
    print("EXPERIMENTS COMPLETE - SUMMARY TABLE")
    print("=" * 80)
    print(df.to_string(index=False))

    summary_json = "models/experiments_summary.json"
    with open(summary_json, 'w') as f:
        json.dump(summary_records, f, indent=2)

if __name__ == '__main__':
    main()
