import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from src.config import (
    SAMPLE_RATE, TARGET_LENGTH, N_MFCC, N_FFT, HOP_LENGTH, N_MELS, N_FRAMES, DEVICE
)

def load_and_preprocess_audio(file_or_audio, target_length=TARGET_LENGTH, sr=SAMPLE_RATE):
    """
    Loads and standardizes an audio waveform:
    1. Loads from file path or processes existing array.
    2. Resamples to target sr if needed.
    3. Converts to mono if stereo.
    4. Pads or truncates to target_length.
    5. Normalizes amplitude to [-1, 1].
    """
    if isinstance(file_or_audio, str):
        audio, orig_sr = sf.read(file_or_audio, dtype='float32')
        if orig_sr != sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
    elif isinstance(file_or_audio, np.ndarray):
        audio = file_or_audio.astype(np.float32)
    elif isinstance(file_or_audio, torch.Tensor):
        audio = file_or_audio.cpu().numpy().astype(np.float32)
    else:
        raise ValueError("Unsupported audio input type")

    # Ensure mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)

    # Pad or truncate to target length
    length = len(audio)
    if length < target_length:
        pad_width = target_length - length
        # Pad with zeros
        audio = np.pad(audio, (0, pad_width), mode='constant')
    elif length > target_length:
        # Center-crop or start-crop (use start-crop for speech commands)
        audio = audio[:target_length]

    # Peak normalization
    max_val = np.max(np.abs(audio))
    if max_val > 1e-6:
        audio = audio / max_val

    return audio.astype(np.float32)


def extract_mfcc_cpu(audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """
    Extracts MFCC features using Librosa on CPU and returns (40, 101) matrix and flattened vector (4040,).
    """
    audio = load_and_preprocess_audio(audio, target_length=TARGET_LENGTH, sr=sr)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mfcc
    )
    # Ensure exact frame dimension (40, 101)
    if mfcc.shape[1] < N_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, N_FRAMES - mfcc.shape[1])), mode='constant')
    elif mfcc.shape[1] > N_FRAMES:
        mfcc = mfcc[:, :N_FRAMES]

    return mfcc.astype(np.float32), mfcc.flatten().astype(np.float32)


def get_dct_matrix(n_mfcc, n_mels):
    """
    Generates Type-II orthonormal Discrete Cosine Transform (DCT) matrix.
    """
    matrix = np.zeros((n_mfcc, n_mels), dtype=np.float32)
    for k in range(n_mfcc):
        for n in range(n_mels):
            if k == 0:
                matrix[k, n] = 1.0 / np.sqrt(n_mels)
            else:
                matrix[k, n] = np.sqrt(2.0 / n_mels) * np.cos(np.pi * k * (2 * n + 1) / (2.0 * n_mels))
    return matrix


class GPUMFCCExtractor(nn.Module):
    """
    Fast batched MFCC feature extractor running entirely on PyTorch GPU.
    Follows Librosa's standard STFT -> Mel-filterbank -> Log Power -> DCT-II pipeline.
    """
    def __init__(self, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS):
        super().__init__()
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

        # Hann window
        window = torch.hann_window(n_fft)
        self.register_buffer("window", window)

        # Mel filterbank
        mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
        self.register_buffer("mel_filter", torch.tensor(mel_basis, dtype=torch.float32))

        # DCT matrix
        dct_matrix = get_dct_matrix(n_mfcc, n_mels)
        self.register_buffer("dct_filter", torch.tensor(dct_matrix, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, x):
        """
        Input: x tensor of shape [Batch, 16000]
        Output: Flattened MFCC features of shape [Batch, 4040]
        """
        # STFT
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode='reflect',
            return_complex=True
        )
        # Power spectrogram [Batch, n_fft//2 + 1, frames]
        power_spec = torch.abs(stft) ** 2

        # Mel spectrogram [Batch, n_mels, frames]
        mel_spec = torch.matmul(self.mel_filter, power_spec)

        # Log power spectrogram (dB scale, clamped)
        log_mel = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
        ref_vals = torch.amax(log_mel, dim=(1, 2), keepdim=True)
        log_mel = torch.clamp(log_mel - ref_vals, min=-80.0)

        # DCT to produce MFCC [Batch, n_mfcc, frames]
        mfcc = torch.matmul(self.dct_filter, log_mel)

        # Truncate / pad to N_FRAMES (101)
        if mfcc.shape[-1] < N_FRAMES:
            pad_frames = N_FRAMES - mfcc.shape[-1]
            mfcc = torch.nn.functional.pad(mfcc, (0, pad_frames))
        elif mfcc.shape[-1] > N_FRAMES:
            mfcc = mfcc[..., :N_FRAMES]

        # Flatten to [Batch, 4040]
        flattened = mfcc.flatten(start_dim=1)
        return flattened
