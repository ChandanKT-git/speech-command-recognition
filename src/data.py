import os
import glob
import time
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import TensorDataset, DataLoader
from concurrent.futures import ThreadPoolExecutor

from src.config import (
    DATA_DIR, PROCESSED_DIR, WORDS, SILENCE_LABEL, CLASSES,
    CLASS_TO_IDX, SAMPLE_RATE, TARGET_LENGTH, DEVICE, RANDOM_SEED
)
from src.features import GPUMFCCExtractor, load_and_preprocess_audio

def extract_silence_samples(seed=RANDOM_SEED):
    """
    Extracts 1-second chunks from background noise files and generates
    silent/ambient samples for train, validation, and test splits.
    Returns:
        dict: {'train': list_of_arrays, 'val': list_of_arrays, 'test': list_of_arrays}
    """
    np.random.seed(seed)
    bg_dir = os.path.join(DATA_DIR, "_background_noise_")
    bg_files = sorted(glob.glob(os.path.join(bg_dir, "*.wav")))
    
    raw_chunks = []
    # Extract overlapping 1-second windows from background recordings
    for f in bg_files:
        data, sr = sf.read(f, dtype='float32')
        step = int(0.25 * SAMPLE_RATE)  # 250ms hop for dense coverage
        win = TARGET_LENGTH
        for i in range(0, len(data) - win, step):
            chunk = data[i:i + win]
            raw_chunks.append(chunk)

    # Augment with different gain levels + subtle noise to create ~3,100 samples
    all_silence = []
    gains = [0.1, 0.3, 0.6, 1.0]
    for chunk in raw_chunks:
        for g in gains:
            scaled = chunk * g
            all_silence.append(scaled.astype(np.float32))
            if len(all_silence) >= 3000:
                break
        if len(all_silence) >= 3000:
            break

    # Add 100 pure silence / low-dither clips
    for _ in range(100):
        low_noise = np.random.normal(0, 1e-4, TARGET_LENGTH).astype(np.float32)
        all_silence.append(low_noise)

    # Shuffle
    np.random.shuffle(all_silence)
    
    # Split: ~2500 train, ~300 val, ~300 test
    val_count = 300
    test_count = 300
    train_count = len(all_silence) - val_count - test_count

    splits = {
        'train': all_silence[:train_count],
        'val': all_silence[train_count:train_count + val_count],
        'test': all_silence[train_count + val_count:]
    }
    return splits


def build_manifests():
    """
    Builds the official train, validation, and testing manifests.
    Returns:
        train_manifest, val_manifest, test_manifest
        Each item is a tuple: (source, label_idx, class_name)
        where source is either a file path (str) or audio array (np.ndarray).
    """
    with open(os.path.join(DATA_DIR, "validation_list.txt")) as f:
        val_files = set(os.path.normpath(line.strip()) for line in f if line.strip())

    with open(os.path.join(DATA_DIR, "testing_list.txt")) as f:
        test_files = set(os.path.normpath(line.strip()) for line in f if line.strip())

    train_items = []
    val_items = []
    test_items = []

    for word in WORDS:
        word_dir = os.path.join(DATA_DIR, word)
        wav_files = glob.glob(os.path.join(word_dir, "*.wav"))
        label_idx = CLASS_TO_IDX[word]

        for w in wav_files:
            rel = os.path.normpath(os.path.relpath(w, DATA_DIR))
            if rel in val_files:
                val_items.append((w, label_idx, word))
            elif rel in test_files:
                test_items.append((w, label_idx, word))
            else:
                train_items.append((w, label_idx, word))

    # Add silence/background samples
    silence_splits = extract_silence_samples()
    silence_idx = CLASS_TO_IDX[SILENCE_LABEL]

    for arr in silence_splits['train']:
        train_items.append((arr, silence_idx, SILENCE_LABEL))
    for arr in silence_splits['val']:
        val_items.append((arr, silence_idx, SILENCE_LABEL))
    for arr in silence_splits['test']:
        test_items.append((arr, silence_idx, SILENCE_LABEL))

    return train_items, val_items, test_items


def process_manifest_to_features(manifest, batch_size=2048, num_workers=12):
    """
    Converts a manifest of audio files and arrays into pre-computed MFCC features [N, 4040]
    using threaded audio loading and GPU-accelerated batched MFCC extraction.
    """
    extractor = GPUMFCCExtractor().to(DEVICE)
    extractor.eval()

    total_samples = len(manifest)
    all_features = []
    all_labels = []

    print(f"Processing {total_samples} samples...")
    t0 = time.time()

    def load_one(item):
        source, label, _ = item
        audio = load_and_preprocess_audio(source, target_length=TARGET_LENGTH)
        return audio, label

    # Process in batches
    for i in range(0, total_samples, batch_size):
        chunk = manifest[i:i + batch_size]
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(load_one, chunk))

        audios, labels = zip(*results)
        audios_np = np.stack(audios)
        audios_t = torch.tensor(audios_np, device=DEVICE)

        with torch.no_grad():
            feats = extractor(audios_t).cpu()

        all_features.append(feats)
        all_labels.append(torch.tensor(labels, dtype=torch.long))

        elapsed = time.time() - t0
        processed = min(i + batch_size, total_samples)
        rate = processed / elapsed if elapsed > 0 else 0
        if (i // batch_size) % 5 == 0 or processed == total_samples:
            print(f"  [{processed}/{total_samples}] {rate:.1f} samples/sec (elapsed {elapsed:.1f}s)")

    features_tensor = torch.cat(all_features, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    print(f"Completed! Features shape: {features_tensor.shape}, Labels shape: {labels_tensor.shape}")
    return features_tensor, labels_tensor


def prepare_and_cache_dataset(force_recompute=False):
    """
    Extracts MFCC features for train, val, test and saves them as .pt files in processed_data/.
    """
    train_cache = os.path.join(PROCESSED_DIR, "train_data.pt")
    val_cache = os.path.join(PROCESSED_DIR, "val_data.pt")
    test_cache = os.path.join(PROCESSED_DIR, "test_data.pt")

    if not force_recompute and os.path.exists(train_cache) and os.path.exists(val_cache) and os.path.exists(test_cache):
        print("Precomputed dataset files found. Loading from cache...")
        train_data = torch.load(train_cache, weights_only=True)
        val_data = torch.load(val_cache, weights_only=True)
        test_data = torch.load(test_cache, weights_only=True)
        return train_data, val_data, test_data

    print("Building manifests for official splits and silence slices...")
    train_m, val_m, test_m = build_manifests()
    print(f"Manifest counts -> Train: {len(train_m)}, Val: {len(val_m)}, Test: {len(test_m)}")

    print("\nExtracting Validation features...")
    val_x, val_y = process_manifest_to_features(val_m)
    torch.save({'features': val_x, 'labels': val_y}, val_cache)

    print("\nExtracting Testing features...")
    test_x, test_y = process_manifest_to_features(test_m)
    torch.save({'features': test_x, 'labels': test_y}, test_cache)

    print("\nExtracting Training features...")
    train_x, train_y = process_manifest_to_features(train_m)
    torch.save({'features': train_x, 'labels': train_y}, train_cache)

    print("All dataset splits extracted and cached successfully!")
    return (
        {'features': train_x, 'labels': train_y},
        {'features': val_x, 'labels': val_y},
        {'features': test_x, 'labels': test_y}
    )


def get_dataloaders(batch_size=128, num_workers=0):
    """
    Loads precomputed datasets and returns DataLoader objects for train, val, and test.
    """
    train_data, val_data, test_data = prepare_and_cache_dataset()

    train_ds = TensorDataset(train_data['features'], train_data['labels'])
    val_ds = TensorDataset(val_data['features'], val_data['labels'])
    test_ds = TensorDataset(test_data['features'], test_data['labels'])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=True)

    return train_loader, val_loader, test_loader
