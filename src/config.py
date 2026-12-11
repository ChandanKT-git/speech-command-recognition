import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "speech_commands_v0.02")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

# Audio Parameters
SAMPLE_RATE = 16000
AUDIO_DURATION = 1.0  # seconds
TARGET_LENGTH = int(SAMPLE_RATE * AUDIO_DURATION)  # 16000 samples

# MFCC Parameters
N_MFCC = 40
N_FFT = 400        # 25 ms window at 16 kHz
HOP_LENGTH = 160   # 10 ms step at 16 kHz
N_MELS = 40
N_FRAMES = 101     # 16000 / 160 + 1 = 101 frames
INPUT_DIM = N_MFCC * N_FRAMES  # 40 * 101 = 4,040 features

# Classes
# 35 spoken words + 1 silence/background class = 36 classes
WORDS = [
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five",
    "follow", "forward", "four", "go", "happy", "house", "learn", "left",
    "marvin", "nine", "no", "off", "on", "one", "right", "seven",
    "sheila", "six", "stop", "three", "tree", "two", "up", "visual",
    "wow", "yes", "zero"
]
SILENCE_LABEL = "_silence_"
CLASSES = [SILENCE_LABEL] + sorted(WORDS)
NUM_CLASSES = len(CLASSES)

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(CLASSES)}

# Device and Reproducibility
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEED = 42
