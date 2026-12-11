#  Speech Command Recognition Using a Fine-Tuned Multilayer Perceptron (MLP)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12+-ee4c2c.svg)](https://pytorch.org/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

An end-to-end deep learning acoustic classification system trained on the official **Google Speech Commands v0.02** benchmark (108,929 audio recordings across 36 categories). The project transforms 16 kHz raw waveforms into 40-band Mel-Frequency Cepstral Coefficients (MFCCs), establishes a baseline Multilayer Perceptron (MLP), performs 7 controlled fine-tuning experiments, and achieves **76.64% test accuracy** and **0.7616 macro F1-score**.

---

## Project Overview & Table of Contents

- [1. Real-World Motivation](#1-real-world-motivation)
- [2. Dataset Selection & Official Partitions](#2-dataset-selection--official-partitions)
- [3. Feature Engineering Pipeline (MFCC)](#3-feature-engineering-pipeline-mfcc)
- [4. Neural Network Architectures & Fine-Tuning Suite](#4-neural-network-architectures--fine-tuning-suite)
- [5. Experimental Results & Performance Comparison](#5-experimental-results--performance-comparison)
- [6. Phonetic Error Analysis](#6-phonetic-error-analysis)
- [7. Interactive Demonstration (Streamlit GUI)](#7-interactive-demonstration-streamlit-gui)
- [8. Repository Structure](#8-repository-structure)
- [9. Quickstart Guide](#9-quickstart-guide)

---

## 1. Real-World Motivation

Automatic Keyword Spotting (KWS) forms the foundational acoustic interface for:
- **Smart Home Automation:** Voice commands (`"on"`, `"off"`, `"stop"`, `"go"`, `"left"`, `"right"`).
- **Edge Voice Assistants:** Low-latency wake-word and command triggering.
- **Accessibility Tools:** Hands-free device interaction for individuals with motor impairments.
- **Embedded & Industrial Systems:** Noise-resilient verbal controls in safety-critical settings.

---

## 2. Dataset Selection & Official Partitions

We utilize the complete **Google Speech Commands v0.02** dataset:
- **Total Audio Recordings:** 105,829 spoken utterances + 3,100 background/silence slices = **108,929 recordings** (satisfies the >50,000 threshold).
- **Audio Specs:** 16 kHz sampling rate, 16-bit linear PCM WAV, single-channel mono, 1.0-second nominal length.
- **36 Categories:** 35 spoken English words (`backward`, `bed`, `bird`, `cat`, `dog`, `down`, `eight`, `five`, `follow`, `forward`, `four`, `go`, `happy`, `house`, `learn`, `left`, `marvin`, `nine`, `no`, `off`, `on`, `one`, `right`, `seven`, `sheila`, `six`, `stop`, `three`, `tree`, `two`, `up`, `visual`, `wow`, `yes`, `zero`) + `_silence_` (background ambient noise).
- **Partitions:** Official standard splits:
  - **Training Set:** 87,343 samples
  - **Validation Set:** 10,281 samples
  - **Testing Set:** 11,305 samples

---

## 3. Feature Engineering Pipeline (MFCC)

Raw audio signals are standardized and transformed into frequency-domain representations:
1. **Length Standardization:** Truncated or right-padded to exactly 16,000 samples ($1.0\\text{ s} \\times 16{,}000\\text{ Hz}$).
2. **Peak Amplitude Normalization:** $y_{\\text{norm}}[n] = y[n] / (\\max |y| + 10^{-6})$.
3. **STFT & Hann Windowing:** Frame length $N_{\\text{fft}} = 400$ (25 ms) with hop length $H = 160$ (10 ms).
4. **Mel-Scale Filterbank:** 40 triangular overlapping bandpass filters covering 0–8000 Hz.
5. **Logarithmic Energy Compression & Type-II DCT:** Orthogonal cepstral decorrelation yielding $40 \\times 101$ matrix.
6. **Feature Flattening:** $40 \\times 101 = 4{,}040$ numerical inputs per sample.

---

## 4. Neural Network Architectures & Fine-Tuning Suite

### Baseline MLP (E1)
$$\\text{Input}(4{,}040) \\to \\text{Linear}(512) + \\text{ReLU} \\to \\text{Linear}(256) + \\text{ReLU} \\to \\text{Linear}(128) + \\text{ReLU} \\to \\text{Linear}(36)$$
Trained with `nn.CrossEntropyLoss` and `Adam(lr=1e-3)`.

### 7 Controlled Fine-Tuning Dimensions
1. **E1:** Baseline (512–256–128, ReLU, Adam)
2. **E2:** Capacity Variation (Small: 256–128–64 vs. Large: 1024–512–256)
3. **E3:** Activation Functions (ReLU vs. GELU vs. LeakyReLU)
4. **E4:** Optimization Algorithms (Adam vs. AdamW vs. SGD with Momentum)
5. **E5:** Regularization (Dropout $p=0.2$)
6. **E6:** Normalization (Batch Normalization `BatchNorm1d`)
7. **E7:** Hyperparameters (Learning Rate $10^{-4}$ vs. Batch Size 256)
8. **Best Combined:** 1024–512–256 + BatchNorm + GELU + AdamW + Dropout ($p=0.2$)

---

## 5. Experimental Results & Performance Comparison

Evaluated on the **official unseen test set (11,305 samples)**:

| Experiment ID | Architecture / Configuration | Parameters | Epochs | Best Val Acc | Test Loss | Test Accuracy | Test Macro F1 | Test Weighted F1 |
|---|---|---|---|---|---|---|---|---|
| **E1_Baseline** | 512–256–128, ReLU, Adam | 2,237,860 | 11 | 74.77% | 1.0541 | 71.23% | 0.7025 | 0.7135 |
| **E2_Small** | 256–128–64, ReLU, Adam | 1,077,988 | 11 | 73.37% | 1.0739 | 70.24% | 0.6843 | 0.7007 |
| **E2_Large** | 1024–512–256, ReLU, Adam | 4,803,364 | 10 | 75.88% | 0.9903 | 72.53% | 0.7121 | 0.7254 |
| **E3_GELU** | 512–256–128, GELU, Adam | 2,237,860 | 15 | 76.58% | 1.0388 | 73.42% | 0.7231 | 0.7349 |
| **E3_LeakyReLU**| 512–256–128, LeakyReLU, Adam | 2,237,860 | 9 | 75.54% | 1.0795 | 70.36% | 0.6913 | 0.7033 |
| **E4_AdamW** | 512–256–128, ReLU, AdamW ($10^{-4}$)| 2,237,860 | 10 | 75.49% | 1.0273 | 70.99% | 0.6974 | 0.7108 |
| **E4_SGD** | 512–256–128, ReLU, SGD+Momentum | 2,237,860 | 20 | 2.92% | — | 2.65% | 0.0014 | 0.0014 |
| **E5_Dropout** | 512–256–128, ReLU, Dropout (0.2) | 2,237,860 | 19 | 69.80% | 1.1887 | 65.33% | 0.6406 | 0.6522 |
| **E6_BatchNorm**| 512–256–128, ReLU, BatchNorm | 2,238,756 | 8 | 78.81% | 0.9043 | 74.29% | 0.7284 | 0.7426 |
| **E7_LR_1e-4** | 512–256–128, ReLU, Adam (lr=1e-4) | 2,237,860 | 14 | 79.57% | 0.9022 | 75.75% | 0.7447 | 0.7564 |
| **E7_Batch_256**| 512–256–128, ReLU, Batch=256 | 2,237,860 | 11 | 74.94% | 1.0301 | 71.55% | 0.7025 | 0.7138 |
| **Best Combined**| **1024–512–256 + BN + GELU + AdamW**| **4,805,156** | **10** | **81.54%** | **0.8204** | **76.64%** | **0.7616** | **0.7715** |

---

## 6. Phonetic Error Analysis

Inspecting confusion patterns on the 11,305 test samples revealed consistent acoustic phenomena:
- **`three` vs. `tree` (72 errors):** Dental fricative /θ/ confused with voiceless alveolar plosive /t/ due to broadband high-frequency energy overlap within 10 ms STFT windowing.
- **`no` vs. `go` (64 errors):** Nasal consonant /n/ confused with voiced velar stop /g/ because both share the identical back rounded vowel formant (/oʊ/) which dominates the energy contour.
- **`_silence_` (99.7% F1):** Near-perfect detection due to the absence of human pitch harmonics ($F_0$) and vocal formants.

---

## 7. Interactive Demonstration (Streamlit GUI)

An interactive web application is provided in `app.py`. Features include:
- **Test Sample Audio Library:** One-click testing of pre-recorded keywords (`yes`, `no`, `stop`, `go`, `three`, `tree`, `silence`, etc.).
- **WAV Upload & Microphone Recording:** Real-time audio ingestion.
- **Acoustic Visualizers:** Interactive standardized waveform and 40x101 MFCC spectrogram display.
- **Real-Time Classification:** Instant inference latency (<10 ms), top prediction badge, and top-5 probability distribution.

```bash
streamlit run app.py
```

---

## 8. Repository Structure

```
speech-command/
├── Speech_Recognition_MLP.ipynb  # Executed master Jupyter notebook (Sections 01–14)
├── app.py                         # Streamlit interactive web application
├── run_experiments.py             # Automated training suite for E1–E7 & Best model
├── generate_notebook.py           # Notebook compilation script
├── requirements.txt               # Dependencies
├── README.md                      # Comprehensive project documentation
├── src/
│   ├── config.py                  # Global hyperparameters, paths, audio parameters
│   ├── features.py                # Audio loading, peak normalization, CPU/GPU MFCC
│   ├── data.py                    # Manifest building, silence slicing, DataLoaders
│   ├── models.py                  # Configurable PyTorch MLP architectures
│   ├── train.py                   # Early stopping, training engine, evaluation
│   └── evaluate.py                # Visualizations, confusion matrix, F1 comparisons
├── models/                        # Saved checkpoints (.pt) and JSON evaluation logs
├── figures/                       # High-resolution publication-quality PNG charts
├── samples/                       # Test WAV audio clips for demo
└── processed_data/                # Cached PyTorch tensor datasets (train, val, test)
```

---

## 9. Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive GUI
```bash
streamlit run app.py
```

### 3. Open the Jupyter Notebook
```bash
jupyter lab Speech_Recognition_MLP.ipynb
```
