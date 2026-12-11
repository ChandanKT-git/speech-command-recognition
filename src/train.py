import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

from src.config import DEVICE, MODELS_DIR, NUM_CLASSES, CLASSES
from src.data import get_dataloaders
from src.models import create_model_for_experiment

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after given patience."""
    def __init__(self, patience=5, min_delta=1e-4, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_metric, model):
        score = -val_metric if self.mode == 'min' else val_metric

        if self.best_score is None:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0


def evaluate(model, data_loader, criterion, device=DEVICE):
    """
    Evaluates model on given data loader and returns:
    loss, accuracy, macro_f1, weighted_f1, all_preds, all_targets
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y.cpu().numpy())

    total_samples = len(all_targets)
    avg_loss = total_loss / total_samples
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)

    return avg_loss, acc, macro_f1, weighted_f1, all_preds, all_targets


def train_experiment(exp_id, max_epochs=25, patience=5, verbose=True):
    """
    Trains a model for a specific experiment configuration with early stopping and evaluation.
    """
    if verbose:
        print("=" * 70)
        print(f"Starting Experiment: {exp_id}")
        print("=" * 70)

    model, cfg = create_model_for_experiment(exp_id)
    model = model.to(DEVICE)
    total_params, _ = model.count_parameters()

    # Load dataloaders with experiment's batch size
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=cfg['batch_size'])

    # Loss criterion
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    opt_name = cfg['optimizer'].lower()
    lr = cfg['lr']
    wd = cfg['weight_decay']

    if opt_name == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    early_stopping = EarlyStopping(patience=patience, mode='min')

    history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_macro_f1': [],
        'val_weighted_f1': [],
        'epoch_time': []
    }

    start_train_time = time.time()

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == y).sum().item()
            train_total += len(y)

        train_epoch_loss = train_loss / train_total
        train_epoch_acc = train_correct / train_total
        epoch_sec = time.time() - t0

        # Validation evaluation
        val_loss, val_acc, val_macro_f1, val_weighted_f1, _, _ = evaluate(model, val_loader, criterion, DEVICE)

        history['epoch'].append(epoch)
        history['train_loss'].append(float(train_epoch_loss))
        history['train_acc'].append(float(train_epoch_acc))
        history['val_loss'].append(float(val_loss))
        history['val_acc'].append(float(val_acc))
        history['val_macro_f1'].append(float(val_macro_f1))
        history['val_weighted_f1'].append(float(val_weighted_f1))
        history['epoch_time'].append(float(epoch_sec))

        if verbose:
            print(f"Epoch {epoch:02d}/{max_epochs:02d} [{epoch_sec:.1f}s] - "
                  f"Train Loss: {train_epoch_loss:.4f} Acc: {train_epoch_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} Macro-F1: {val_macro_f1:.4f}")

        # Check early stopping
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            if verbose:
                print(f"Early stopping triggered at epoch {epoch}.")
            break

    total_train_time = time.time() - start_train_time

    # Load best weights
    if early_stopping.best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in early_stopping.best_state.items()})

    # Evaluate best model on official Test set
    test_loss, test_acc, test_macro_f1, test_weighted_f1, test_preds, test_targets = evaluate(
        model, test_loader, criterion, DEVICE
    )

    # Calculate per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        test_targets, test_preds, labels=list(range(NUM_CLASSES)), zero_division=0
    )

    cm = confusion_matrix(test_targets, test_preds, labels=list(range(NUM_CLASSES)))

    # Save model checkpoint
    model_save_path = os.path.join(MODELS_DIR, f"{exp_id}_best.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'exp_id': exp_id,
        'total_params': total_params,
        'best_val_loss': min(history['val_loss']),
        'best_val_acc': max(history['val_acc']),
        'test_acc': test_acc,
        'test_macro_f1': test_macro_f1,
        'test_weighted_f1': test_weighted_f1
    }, model_save_path)

    # Save history and results
    results = {
        'exp_id': exp_id,
        'config': cfg,
        'total_params': total_params,
        'total_train_time_sec': float(total_train_time),
        'epochs_trained': len(history['epoch']),
        'best_val_loss': float(min(history['val_loss'])),
        'best_val_acc': float(max(history['val_acc'])),
        'best_val_macro_f1': float(max(history['val_macro_f1'])),
        'best_val_weighted_f1': float(max(history['val_weighted_f1'])),
        'test_loss': float(test_loss),
        'test_acc': float(test_acc),
        'test_macro_f1': float(test_macro_f1),
        'test_weighted_f1': float(test_weighted_f1),
        'per_class': {
            CLASSES[i]: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i])
            }
            for i in range(NUM_CLASSES)
        },
        'confusion_matrix': cm.tolist(),
        'history': history
    }

    results_path = os.path.join(MODELS_DIR, f"{exp_id}_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    if verbose:
        print("-" * 70)
        print(f"Results for {exp_id}:")
        print(f"  Test Accuracy:    {test_acc * 100:.2f}%")
        print(f"  Test Macro F1:    {test_macro_f1:.4f}")
        print(f"  Test Weighted F1: {test_weighted_f1:.4f}")
        print(f"  Total Train Time: {total_train_time:.1f}s ({len(history['epoch'])} epochs)")
        print("=" * 70 + "\n")

    return results
