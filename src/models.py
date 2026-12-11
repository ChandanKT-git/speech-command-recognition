import torch
import torch.nn as nn
from src.config import INPUT_DIM, NUM_CLASSES

def get_activation_fn(name):
    """Factory for activation functions."""
    name = name.lower()
    if name == 'relu':
        return nn.ReLU()
    elif name == 'gelu':
        return nn.GELU()
    elif name == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=0.1)
    else:
        raise ValueError(f"Unsupported activation: {name}")

class SpeechCommandMLP(nn.Module):
    """
    Configurable Multilayer Perceptron for Speech Command Classification.
    Supports variable hidden layers, activations, dropout, and batch normalization.
    """
    def __init__(
        self,
        input_dim=INPUT_DIM,
        hidden_dims=[512, 256, 128],
        num_classes=NUM_CLASSES,
        activation='relu',
        dropout_rate=0.0,
        use_batch_norm=False
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.activation_name = activation
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm

        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            # Linear transformation
            layers.append(nn.Linear(prev_dim, hidden_dim, bias=not use_batch_norm))
            
            # Batch Normalization (before activation)
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Non-linear activation
            layers.append(get_activation_fn(activation))
            
            # Regularization (Dropout)
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(p=dropout_rate))
                
            prev_dim = hidden_dim

        # Final linear classification layer (outputs raw logits)
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def count_parameters(self):
        """Returns total and trainable parameter count."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def create_model_for_experiment(exp_id):
    """
    Creates model and training hyperparameter dictionary for a given experiment ID.
    """
    defaults = {
        'hidden_dims': [512, 256, 128],
        'activation': 'relu',
        'dropout_rate': 0.0,
        'use_batch_norm': False,
        'optimizer': 'adam',
        'lr': 1e-3,
        'weight_decay': 0.0,
        'batch_size': 128
    }

    if exp_id == 'E1_Baseline':
        # Baseline: 512-256-128, ReLU, Adam, lr=1e-3, batch=128
        cfg = defaults.copy()

    elif exp_id == 'E2_Architecture_Small':
        # Smaller architecture: 256-128-64
        cfg = defaults.copy()
        cfg['hidden_dims'] = [256, 128, 64]

    elif exp_id == 'E2_Architecture_Large':
        # Larger architecture: 1024-512-256
        cfg = defaults.copy()
        cfg['hidden_dims'] = [1024, 512, 256]

    elif exp_id == 'E3_Activation_GELU':
        # GELU activation
        cfg = defaults.copy()
        cfg['activation'] = 'gelu'

    elif exp_id == 'E3_Activation_LeakyReLU':
        # LeakyReLU activation
        cfg = defaults.copy()
        cfg['activation'] = 'leaky_relu'

    elif exp_id == 'E4_Optimizer_AdamW':
        # AdamW optimizer with weight decay 1e-4
        cfg = defaults.copy()
        cfg['optimizer'] = 'adamw'
        cfg['weight_decay'] = 1e-4

    elif exp_id == 'E4_Optimizer_SGD':
        # SGD with momentum 0.9 and lr=1e-2
        cfg = defaults.copy()
        cfg['optimizer'] = 'sgd'
        cfg['lr'] = 1e-2

    elif exp_id == 'E5_Dropout_0.2':
        # Dropout rate = 0.2
        cfg = defaults.copy()
        cfg['dropout_rate'] = 0.2

    elif exp_id == 'E5_Dropout_0.4':
        # Dropout rate = 0.4
        cfg = defaults.copy()
        cfg['dropout_rate'] = 0.4

    elif exp_id == 'E6_BatchNorm':
        # Batch Normalization
        cfg = defaults.copy()
        cfg['use_batch_norm'] = True

    elif exp_id == 'E7_LR_1e-4':
        # Lower learning rate
        cfg = defaults.copy()
        cfg['lr'] = 1e-4

    elif exp_id == 'E7_Batch_256':
        # Larger batch size 256
        cfg = defaults.copy()
        cfg['batch_size'] = 256

    elif exp_id == 'E_Best_Combined':
        # Best combination: 1024-512-256 with BatchNorm + GELU + AdamW + moderate Dropout
        cfg = defaults.copy()
        cfg['hidden_dims'] = [1024, 512, 256]
        cfg['activation'] = 'gelu'
        cfg['use_batch_norm'] = True
        cfg['dropout_rate'] = 0.2
        cfg['optimizer'] = 'adamw'
        cfg['weight_decay'] = 1e-4
        cfg['lr'] = 1e-3
        cfg['batch_size'] = 128

    else:
        raise ValueError(f"Unknown experiment ID: {exp_id}")

    model = SpeechCommandMLP(
        input_dim=INPUT_DIM,
        hidden_dims=cfg['hidden_dims'],
        num_classes=NUM_CLASSES,
        activation=cfg['activation'],
        dropout_rate=cfg['dropout_rate'],
        use_batch_norm=cfg['use_batch_norm']
    )

    return model, cfg
