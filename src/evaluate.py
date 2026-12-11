import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import soundfile as sf
import librosa
from sklearn.metrics import confusion_matrix

from src.config import (
    CLASSES, NUM_CLASSES, FIGURES_DIR, MODELS_DIR, DATA_DIR,
    SAMPLE_RATE, TARGET_LENGTH, WORDS, SILENCE_LABEL
)
from src.features import extract_mfcc_cpu, load_and_preprocess_audio

# Set plot styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

def plot_dataset_distribution(output_path=os.path.join(FIGURES_DIR, "eda_class_distribution.png")):
    """Plots the distribution of sample counts across all 36 classes."""
    counts = {}
    for word in WORDS:
        wavs = glob.glob(os.path.join(DATA_DIR, word, "*.wav"))
        counts[word] = len(wavs)
    # Silence is ~3100
    counts[SILENCE_LABEL] = 3100

    sorted_classes = sorted(counts.keys())
    values = [counts[c] for c in sorted_classes]

    fig, ax = plt.subplots(figsize=(16, 6))
    bars = ax.bar(sorted_classes, values, color='#1f77b4', edgecolor='black', alpha=0.85)
    
    # Highlight silence
    silence_idx = sorted_classes.index(SILENCE_LABEL)
    bars[silence_idx].set_color('#ff7f0e')

    ax.set_title("Google Speech Commands v0.02 - 36 Class Sample Distribution", fontsize=15, pad=15, fontweight='bold')
    ax.set_xlabel("Class Name (35 Spoken Words + 1 Background/Silence)", fontsize=12, labelpad=10)
    ax.set_ylabel("Number of Audio Recordings", fontsize=12)
    ax.set_xticklabels(sorted_classes, rotation=90, fontsize=10)
    ax.axhline(np.mean(values), color='red', linestyle='--', linewidth=1.5, label=f"Average: {int(np.mean(values))} samples/class")
    ax.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved dataset distribution plot to: {output_path}")


def plot_waveforms_and_mfccs(sample_words=["yes", "no", "stop", "go", "down"], output_path=os.path.join(FIGURES_DIR, "eda_waveforms_and_mfccs.png")):
    """Plots side-by-side waveforms and MFCC heatmaps for representative words."""
    fig, axes = plt.subplots(len(sample_words), 2, figsize=(14, 2.5 * len(sample_words)))

    for i, word in enumerate(sample_words):
        # Find a clean sample
        wav_files = glob.glob(os.path.join(DATA_DIR, word, "*.wav"))
        wav_path = wav_files[0] if wav_files else None

        if wav_path:
            y, sr = sf.read(wav_path, dtype='float32')
            y = load_and_preprocess_audio(y)
            mfcc_mat, _ = extract_mfcc_cpu(y)

            # Waveform plot
            time_axis = np.linspace(0, 1.0, len(y))
            axes[i, 0].plot(time_axis, y, color='#2ca02c', linewidth=1)
            axes[i, 0].set_title(f'Waveform: "{word.upper()}" (16 kHz, 1.0s)', fontsize=11, fontweight='bold')
            axes[i, 0].set_ylabel('Amplitude')
            axes[i, 0].set_ylim(-1.1, 1.1)
            if i == len(sample_words) - 1:
                axes[i, 0].set_xlabel('Time (seconds)')

            # MFCC heatmap
            im = axes[i, 1].imshow(mfcc_mat, origin='lower', aspect='auto', cmap='magma', interpolation='nearest')
            axes[i, 1].set_title(f'MFCC Matrix: "{word.upper()}" (40 Coefficients × 101 Frames)', fontsize=11, fontweight='bold')
            axes[i, 1].set_ylabel('MFCC Coeff')
            if i == len(sample_words) - 1:
                axes[i, 1].set_xlabel('Time Frame (10ms steps)')
            plt.colorbar(im, ax=axes[i, 1], orientation='vertical', pad=0.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved waveforms and MFCCs plot to: {output_path}")


def plot_learning_curves(output_path=os.path.join(FIGURES_DIR, "experiments_learning_curves.png")):
    """Plots training and validation loss & accuracy curves for key fine-tuning experiments."""
    exp_keys = [
        ('E1_Baseline', 'E1: Baseline (512-256-128, ReLU, Adam)', '#1f77b4'),
        ('E2_Architecture_Large', 'E2: Large Architecture (1024-512-256)', '#9467bd'),
        ('E3_Activation_GELU', 'E3: GELU Activation', '#2ca02c'),
        ('E6_BatchNorm', 'E6: Batch Normalization', '#ff7f0e'),
        ('E7_LR_1e-4', 'E7: Fine-Tuned LR (1e-4)', '#8c564b'),
        ('E_Best_Combined', 'Best Combined: 1024-512-256 + BN + GELU + AdamW', '#d62728')
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    for exp_id, label, color in exp_keys:
        res_file = os.path.join(MODELS_DIR, f"{exp_id}_results.json")
        if os.path.exists(res_file):
            with open(res_file) as f:
                data = json.load(f)
            hist = data['history']
            epochs = hist['epoch']

            # Loss plot (Validation)
            ax1.plot(epochs, hist['val_loss'], label=label, color=color, linewidth=2, marker='o', markersize=4)

            # Accuracy plot (Validation)
            ax2.plot(epochs, [a * 100 for a in hist['val_acc']], label=label, color=color, linewidth=2, marker='s', markersize=4)

    ax1.set_title("Validation Loss Progression Across Epochs", fontsize=13, fontweight='bold')
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Validation Loss (CrossEntropy)", fontsize=11)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

    ax2.set_title("Validation Accuracy Progression Across Epochs (%)", fontsize=13, fontweight='bold')
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Validation Accuracy (%)", fontsize=11)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved learning curves plot to: {output_path}")


def plot_confusion_matrix_and_top_confusions(exp_id='E_Best_Combined', output_cm=os.path.join(FIGURES_DIR, "best_confusion_matrix.png"), output_conf=os.path.join(FIGURES_DIR, "top_confusions.png")):
    """Plots confusion matrix heatmap and bar chart of most common misclassifications."""
    res_file = os.path.join(MODELS_DIR, f"{exp_id}_results.json")
    if not os.path.exists(res_file):
        print(f"Result file {res_file} not found.")
        return

    with open(res_file) as f:
        data = json.load(f)

    cm = np.array(data['confusion_matrix'])
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # 1. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        cm_norm,
        annot=False,
        cmap='Blues',
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cbar_kws={'label': 'Normalized Accuracy (Recall)'},
        ax=ax
    )
    ax.set_title(f"Confusion Matrix - {exp_id} (Test Accuracy: {data['test_acc']*100:.2f}%)", fontsize=15, pad=15, fontweight='bold')
    ax.set_xlabel("Predicted Class", fontsize=12, labelpad=10)
    ax.set_ylabel("True Ground Truth Class", fontsize=12, labelpad=10)
    plt.xticks(rotation=90, fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_cm, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to: {output_cm}")

    # 2. Top Confused Word Pairs (Off-diagonal elements)
    confusions = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                confusions.append((CLASSES[i], CLASSES[j], int(cm[i, j]), float(cm_norm[i, j] * 100)))

    confusions.sort(key=lambda x: x[2], reverse=True)
    top_k = confusions[:15]

    fig, ax = plt.subplots(figsize=(12, 6))
    pair_labels = [f"True: '{t}' -> Pred: '{p}'" for t, p, _, _ in top_k]
    counts = [c for _, _, c, _ in top_k]

    bars = ax.barh(pair_labels[::-1], counts[::-1], color='#e377c2', edgecolor='black', alpha=0.85)
    ax.set_title(f"Top 15 Most Confused Word Pairs ({exp_id})", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Number of Test Misclassifications", fontsize=11)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1, bar.get_y() + bar.get_height() / 2, f"{int(w)} errors", va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_conf, dpi=300)
    plt.close()
    print(f"Saved top confusions plot to: {output_conf}")


def plot_per_class_f1(exp_id='E_Best_Combined', output_path=os.path.join(FIGURES_DIR, "per_class_f1_scores.png")):
    """Plots per-class F1-scores comparing Baseline vs Best Fine-Tuned Model."""
    base_file = os.path.join(MODELS_DIR, "E1_Baseline_results.json")
    best_file = os.path.join(MODELS_DIR, f"{exp_id}_results.json")

    with open(base_file) as f:
        base_data = json.load(f)
    with open(best_file) as f:
        best_data = json.load(f)

    classes_sorted = sorted(CLASSES)
    base_f1s = [base_data['per_class'][c]['f1'] * 100 for c in classes_sorted]
    best_f1s = [best_data['per_class'][c]['f1'] * 100 for c in classes_sorted]

    x = np.arange(len(classes_sorted))
    width = 0.38

    fig, ax = plt.subplots(figsize=(18, 6))
    ax.bar(x - width/2, base_f1s, width, label=f"E1 Baseline (Macro F1: {base_data['test_macro_f1']:.3f})", color='#7f7f7f', alpha=0.8)
    ax.bar(x + width/2, best_f1s, width, label=f"Best Combined Model (Macro F1: {best_data['test_macro_f1']:.3f})", color='#1f77b4', alpha=0.9)

    ax.set_title("Per-Class F1 Score Comparison: Baseline vs. Best Fine-Tuned MLP", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("F1 Score (%)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(classes_sorted, rotation=90, fontsize=10)
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved per-class F1 plot to: {output_path}")


def generate_all_plots():
    print("Generating comprehensive evaluation and EDA figures...")
    plot_dataset_distribution()
    plot_waveforms_and_mfccs()
    plot_learning_curves()
    plot_confusion_matrix_and_top_confusions()
    plot_per_class_f1()
    print("All figures successfully created in figures/ directory!")

if __name__ == '__main__':
    generate_all_plots()
