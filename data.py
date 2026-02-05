"""Data loading, preprocessing, and dataset classes."""

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


def load_names(filepath='names.txt'):
    """Load names from a text file."""
    names = []
    with open(filepath, 'r') as f:
        for line in f:
            names.append(line.strip())
    return names


def train_val_test_split(names, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Split names into train, validation, and test sets."""
    train_names, temp_names = train_test_split(
        names, train_size=train_ratio, random_state=seed
    )
    val_ratio_adjusted = val_ratio / (1 - train_ratio)
    val_names, test_names = train_test_split(
        temp_names, train_size=val_ratio_adjusted, random_state=seed
    )
    return train_names, val_names, test_names


def build_dataset(names, block_size):
    """Build character-level dataset from names.

    Args:
        names: List of name strings
        block_size: Context window size

    Returns:
        X: Input tensor of shape (N, block_size)
        Y: Target tensor of shape (N,)
        stoi: Character to index mapping
        itos: Index to character mapping
    """
    chars = sorted(list(set(''.join(names))))
    stoi = {s: i+1 for i, s in enumerate(chars)}
    stoi['.'] = 0  # End-of-name token
    itos = {i: s for s, i in stoi.items()}

    X, Y = [], []
    for name in names:
        context = [0] * block_size
        for ch in name + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y, stoi, itos


class MakemoreDataset(Dataset):
    """PyTorch Dataset for character-level name generation."""

    def __init__(self, names, block_size, transform=None, target_transform=None):
        self.X, self.Y, self.stoi, self.itos = build_dataset(names, block_size)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
