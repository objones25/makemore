"""Model I/O and hyperparameter search utilities."""

import os
from itertools import product

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import DEVICE
from model import MakemoreNeuralNetwork
from data import MakemoreDataset
from training import train, evaluate, calculate_initial_loss


def save_model(model, filepath, hyperparameters, vocab, itos, test_loss=None, train_loss=None):
    """Save model checkpoint with all necessary information."""
    try:
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'hyperparameters': hyperparameters,
            'vocab': vocab,
            'itos': itos,
            'vocab_size': model.vocab_size,
            'embedding_dim': model.embedding_dim,
            'hidden_dim': model.hidden_dim,
            'test_loss': test_loss,
            'train_loss': train_loss,
        }
        torch.save(checkpoint, filepath)

        # VERIFY the file was actually created
        if os.path.exists(filepath):
            file_size = os.path.getsize(filepath)
            print(f'Model saved to {filepath} (size: {file_size:,} bytes)')
        else:
            print(f'ERROR: Model file was not created at {filepath}')
    except Exception as e:
        print(f'ERROR saving model: {e}')


def load_model(filepath, device=DEVICE):
    """Load model from checkpoint.

    Args:
        filepath: Path to the saved model checkpoint
        device: Device to load model onto

    Returns:
        model: Loaded model
        vocab: Character to index mapping (stoi)
        itos: Index to character mapping
        hyperparameters: Training hyperparameters
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")

    checkpoint = torch.load(filepath, map_location=device)

    # Recreate model architecture
    model = MakemoreNeuralNetwork(
        vocab_size=checkpoint['vocab_size'],
        embedding_dim=checkpoint['embedding_dim'],
        hidden_dim=checkpoint['hidden_dim']
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f'Model loaded from {filepath}')
    print(f"Hyperparameters: {checkpoint['hyperparameters']}")
    if checkpoint['test_loss'] is not None:
        print(f"Test loss: {checkpoint['test_loss']:.4f}")

    return model, checkpoint['vocab'], checkpoint['itos'], checkpoint['hyperparameters']


def hyperparameter_search(train_names, val_names, block_sizes, hidden_dims, learning_rates,
                          epochs=30, patience=5, batch_size=128):
    """Search over hyperparameter combinations and return best config.

    Args:
        train_names: List of training names
        val_names: List of validation names
        block_sizes: List of block sizes to try
        hidden_dims: List of hidden dimensions to try
        learning_rates: List of learning rates to try
        epochs: Maximum epochs per trial
        patience: Early stopping patience
        batch_size: Batch size for training

    Returns:
        best_params: Dictionary of best hyperparameters
        results: List of all trial results
    """
    best_val_loss = float('inf')
    best_params = None
    results = []

    total_combos = len(block_sizes) * len(hidden_dims) * len(learning_rates)
    combo_num = 0

    for block_size, hidden_dim, lr in product(block_sizes, hidden_dims, learning_rates):
        combo_num += 1
        embed_dim = max(16, hidden_dim // 4)

        print(f'\n[{combo_num}/{total_combos}] Testing: block_size={block_size}, '
              f'hidden_dim={hidden_dim}, embed_dim={embed_dim}, lr={lr}')

        train_dataset = MakemoreDataset(train_names, block_size)
        val_dataset = MakemoreDataset(val_names, block_size)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False)

        model = MakemoreNeuralNetwork(len(train_dataset.stoi), embed_dim, hidden_dim)

        # Check initial loss
        initial_loss = calculate_initial_loss(model, train_loader)
        expected_initial_loss = np.log(len(train_dataset.stoi))
        print(f'  Initial loss: {initial_loss:.4f} (expected: ~{expected_initial_loss:.2f})')

        trained_model, _, epochs_trained = train(
            model, train_loader, lr, epochs, val_loader=val_loader,
            patience=patience, verbose=False
        )

        val_loss = evaluate(trained_model, val_loader)
        print(f'  Trained for {epochs_trained} epochs -> Validation loss: {val_loss:.4f}')

        results.append({
            'block_size': block_size,
            'embed_dim': embed_dim,
            'hidden_dim': hidden_dim,
            'lr': lr,
            'epochs_trained': epochs_trained,
            'val_loss': val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = {
                'block_size': block_size,
                'embed_dim': embed_dim,
                'hidden_dim': hidden_dim,
                'lr': lr,
                'epochs_trained': epochs_trained
            }

    return best_params, results
